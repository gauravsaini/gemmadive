package com.gemmadive.app

import android.app.ActivityManager
import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.ExperimentalApi
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.MessageCallback
import com.google.ai.edge.litertlm.SamplerConfig
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withTimeoutOrNull

private const val TAG = "GemmaEngine"

/**
 * Persistent LiteRT-LM GPU runtime with:
 * - Strictly <= 2 warm GPU Conversation slots (`visionPrefaceSlot` + `workSlot`).
 * - Background pre-warming of a clean `SYSTEM_TEXT_LANE` workSlot between tasks so cold
 *   multilingual turns skip Conversation creation + system-prompt prefill (~300-500ms saved).
 * - Eager streaming action output (`ActionParser.tryParseCompletePrefix`) firing actions
 *   BEFORE `\n` or EOS arrives, plus immediate <25ms native cancellation on terminal actions.
 */
class GemmaEngine(context: Context, private val modelFile: File) {
  private val appContext = context.applicationContext
  private val bgScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
  private var contextTokens = if (
    (appContext.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager)?.isLowRamDevice == true
  ) 4096 else 8192
  private var warmTokenLimit = if (contextTokens >= 8192) 6000 else 2800
  private var engine: Engine? = null
  private val turnLock = Mutex()
  // Pin the Vision SYSTEM preface in VRAM while capping total open Conversations at 2
  // (`visionPrefaceSlot` + `workSlot`) so Adreno GPU KV memory never spills or throttles tok/s.
  private var visionPrefaceSlot: Conversation? = null
  private var visionPrefaceSystem: String? = null
  private var workSlot: Conversation? = null
  private var workSystem: String? = null
  private var workDirty: Boolean = false
  @Volatile private var idlePrefilledPkg: String = ""
  @Volatile private var idlePrefilledScreenHash: Long = 0L
  @Volatile var idlePrefilledIndices: Set<Int> = emptySet()
    private set
  private val workEpochCounter = AtomicLong(0L)
  private var activeTaskId: Long = 0
  private var taskSeq: Long = 0

  @Volatile private var activeStreamingConv: Conversation? = null
  @Volatile private var activeStopFlag: AtomicBoolean? = null
  @Volatile private var activeLineChannel: Channel<String>? = null

  /** Monotonic epoch of the active `workSlot` KV cache (used by IncrementalContextTracker). */
  val currentWorkEpoch: Long
    get() = workEpochCounter.get()

  /**
   * Immediately halts any in-flight native GPU decode (`conv.cancelProcess()`) without waiting
   * for `turnLock` or the next token callback, so `Stop` completes in <50ms instead of ~3s.
   */
  fun cancelActiveTurn() {
    activeStopFlag?.set(true)
    val conv = activeStreamingConv
    val ch = activeLineChannel
    activeStreamingConv = null
    activeLineChannel = null
    try { conv?.cancelProcess() } catch (_: Exception) {}
    try { ch?.close() } catch (_: Exception) {}
  }

  @OptIn(ExperimentalApi::class)
  fun load() {
    try {
      val started = SystemClock.elapsedRealtimeNanos()
      engine = createEngine(contextTokens)
      Log.i(TAG, "engine initialized: ${modelFile.name} (context=$contextTokens load=${elapsedMs(started).toInt()}ms)")
    } catch (e: Exception) {
      if (contextTokens <= 4096) throw e
      Log.w(TAG, "context=$contextTokens init failed (${e.message}); falling back to 4096")
      contextTokens = 4096
      warmTokenLimit = 2800
      engine = createEngine(contextTokens)
      Log.i(TAG, "engine initialized: ${modelFile.name} (context=$contextTokens fallback)")
    }
  }

  @OptIn(ExperimentalApi::class)
  private fun createEngine(maxTokens: Int): Engine {
    val cacheDir = File(appContext.cacheDir, "litertlm").apply { mkdirs() }
    val cfg = EngineConfig(
      modelPath = modelFile.absolutePath,
      backend = Backend.GPU(),
      visionBackend = Backend.GPU(),
      audioBackend = null,
      maxNumTokens = maxTokens,
      cacheDir = cacheDir.absolutePath,
    )
    return Engine(cfg).also { it.initialize() }
  }

  /**
   * Pre-warm Slot 1 (`visionPrefaceSlot`) or a clean Slot 2 (`workSlot` for `SYSTEM_TEXT_LANE`)
   * while strictly maintaining <= 2 open Conversations in GPU VRAM.
   */
  suspend fun prewarm(system: String) {
    turnLock.withLock {
      val eng = engine ?: return@withLock
      val isTextLane = system === SYSTEM_TEXT_LANE || system == SYSTEM_TEXT_LANE || system.startsWith(SYSTEM_TEXT_LANE)
      if (!isTextLane) {
        ensureVisionPreface(eng, system)
      } else {
        val cur = workSlot
        if (cur != null && cur.isAlive && !workDirty && workSystem == system) return@withLock
        closeWork()
        workSlot = createConversation(eng, system)
        workSystem = system
        workDirty = false
        workEpochCounter.incrementAndGet()
        Log.i(TAG, "text workSlot pre-warmed (${try { workSlot?.getTokenCount() } catch (_: Exception) { -1 }} tokens)")
      }
    }
  }

  /** Returns the prefilled system prompt if `workSlot` is clean and matches `(pkg, screenHash)`. */
  fun getIdlePrefilledSystemIfMatch(pkg: String, screenHash: Long): String? {
    if (screenHash == 0L || pkg.isEmpty()) return null
    val cur = workSlot
    val sys = workSystem
    return if (cur != null && cur.isAlive && !workDirty && sys != null &&
      idlePrefilledScreenHash == screenHash && idlePrefilledPkg == pkg.lowercase()
    ) sys else null
  }

  /**
   * Non-blocking idle-time screen prefill (`turnLock.tryLock()`): pre-populates `workSlot` with
   * `SYSTEM_TEXT_LANE` + Top-14 controls while strictly preserving `<= 2` open GPU Conversations.
   */
  fun tryPrewarmIdleScreen(prepared: IdleScreenPrefiller.PreparedIdlePreface): Boolean {
    if (!turnLock.tryLock()) return false
    try {
      if (VoiceBus.busy || CommandChainRunner.queuedCount() > 0) return false
      val eng = engine ?: return false
      val cur = workSlot
      if (cur != null && cur.isAlive && !workDirty &&
        idlePrefilledPkg == prepared.pkg &&
        idlePrefilledScreenHash == prepared.screenHash &&
        workSystem == prepared.systemPrompt
      ) {
        return true
      }
      closeWork()
      workSlot = createConversation(eng, prepared.systemPrompt)
      workSystem = prepared.systemPrompt
      workDirty = false
      idlePrefilledPkg = prepared.pkg
      idlePrefilledScreenHash = prepared.screenHash
      idlePrefilledIndices = prepared.includedIndices
      workEpochCounter.incrementAndGet()
      Log.i(
        TAG,
        "idle screen prefilled (${prepared.pkg}, controls=${prepared.includedIndices.size}, " +
          "tokens=${try { workSlot?.getTokenCount() } catch (_: Exception) { -1 }})"
      )
      return true
    } catch (e: Exception) {
      Log.w(TAG, "idle screen prefill skipped: ${e.message}")
      return false
    } finally {
      turnLock.unlock()
    }
  }

  /**
   * Pre-clone the Vision KV `workSlot` while `takeScreenshot()` is in flight on Lane C
   * so GPU prompt prefill starts immediately once the Set-of-Mark JPEG arrives.
   */
  suspend fun prepareWorkSlot(system: String) {
    turnLock.withLock {
      val eng = engine ?: return@withLock
      val cur = workSlot
      if (cur != null && cur.isAlive && workSystem == system) return@withLock
      closeWork()
      val isTextLane = system === SYSTEM_TEXT_LANE || system == SYSTEM_TEXT_LANE || system.startsWith(SYSTEM_TEXT_LANE)
      workSlot = if (isTextLane) {
        createConversation(eng, system)
      } else {
        val preface = ensureVisionPreface(eng, system)
        cloneOrCreate(eng, preface, system)
      }
      workSystem = system
      workDirty = false
      workEpochCounter.incrementAndGet()
    }
  }

  suspend fun beginTask(): Long = turnLock.withLock {
    // Persistent runtime: keep a clean pre-warmed `workSlot` hot across idle gaps!
    if (workDirty || workSlot?.isAlive != true) {
      closeWork()
    }
    activeTaskId = ++taskSeq
    activeTaskId
  }

  suspend fun endTask(taskId: Long? = null) {
    var shouldRewarmText = false
    withTimeoutOrNull(300L) {
      turnLock.withLock {
        if (taskId == null || taskId == activeTaskId) {
          if (workDirty || workSlot?.isAlive != true) {
            closeWork()
            shouldRewarmText = engine != null
          }
        }
      }
    }
    // Re-warm clean `SYSTEM_TEXT_LANE` Slot 2 in background so the next cold turn has 0ms setup!
    if (shouldRewarmText) {
      bgScope.launch {
        try { prewarm(SYSTEM_TEXT_LANE) } catch (_: Exception) {}
      }
    }
  }

  suspend fun runTurn(system: String, text: String, image: Bitmap?, maxTokens: Int = 800): String =
    streamTurn(system = system, text = text, image = image, maxTokens = maxTokens) { true }

  /**
   * Stream complete actions to `onLine` as tokens arrive from the GPU decoder.
   * On Lane B (`SYSTEM_TEXT_LANE`), uses eager prefix completion (`ActionParser.tryParseCompletePrefix`)
   * so actions fire BEFORE `\n` or EOS arrives. Returning `false` from `onLine` cancels remaining
   * GPU generation immediately.
   */
  @OptIn(ExperimentalApi::class)
  suspend fun streamTurn(
    system: String,
    text: String,
    image: Bitmap?,
    maxTokens: Int = 640,
    onLine: suspend (String) -> Boolean,
  ): String = turnLock.withLock {
    val eng = engine ?: throw IllegalStateException("engine not loaded")
    val contents = mutableListOf<Content>()
    val encodeStart = SystemClock.elapsedRealtimeNanos()
    val imageBytes = image?.let { encodeImage(it) }
    val encodeMs = elapsedMs(encodeStart)
    if (imageBytes != null) contents.add(Content.ImageBytes(imageBytes))
    contents.add(Content.Text(text))

    val isTextLane = system === SYSTEM_TEXT_LANE || system == SYSTEM_TEXT_LANE || system.startsWith(SYSTEM_TEXT_LANE)
    var overflowRetries = 0
    while (true) {
      var conv = workSlot
      val currentTokens = try { conv?.getTokenCount() } catch (_: Exception) { null }
      if (conv != null && (!conv.isAlive || workSystem != system || (currentTokens ?: 0) > warmTokenLimit)) {
        Log.i(TAG, "work cache slot reset (tokens=${currentTokens ?: -1})")
        closeWork()
        conv = null
      }
      if (conv == null) {
        // Lane B never evicts `visionPrefaceSlot` and never allocates a 3rd 8192-token KV buffer:
        // `workSlot` is closed above first, so at most 2 Conversations ever coexist in GPU VRAM.
        conv = if (isTextLane) {
          createConversation(eng, system)
        } else {
          val preface = ensureVisionPreface(eng, system)
          cloneOrCreate(eng, preface, system)
        }
        workSlot = conv
        workSystem = system
        workDirty = false
        workEpochCounter.incrementAndGet()
      }
      val before = try { conv.getTokenCount() } catch (_: Exception) { -1 }
      workDirty = true
      idlePrefilledPkg = ""
      idlePrefilledScreenHash = 0L
      idlePrefilledIndices = emptySet()
      var emittedAnyLine = false
      try {
        val inferStart = SystemClock.elapsedRealtimeNanos()
        val streamed = streamOnce(
          conv = conv,
          contents = contents,
          maxTokens = maxTokens,
          inferStartNs = inferStart,
          eagerPrefixEmit = isTextLane,
        ) { line ->
          emittedAnyLine = true
          onLine(line)
        }
        val wallMs = elapsedMs(inferStart)
        val netInferMs = (wallMs - streamed.handlerMs).coerceAtLeast(1.0)
        val firstLineMs = if (streamed.firstLineMs > 0.0) streamed.firstLineMs else netInferMs
        val after = try { conv.getTokenCount() } catch (_: Exception) { -1 }
        PerfAnalytics.current()?.addModel(
          inferMs = netInferMs,
          imageEncodeMs = encodeMs,
          beforeTokens = before,
          afterTokens = after,
          promptChars = text.length,
          replyChars = streamed.fullReply.length,
          imageBytes = imageBytes?.size ?: 0,
          width = image?.width ?: 0,
          height = image?.height ?: 0,
          firstLineMs = firstLineMs,
        )
        Log.i(
          TAG,
          "stream turn ok (tokens=$before->$after, infer=${netInferMs.toInt()}ms, " +
            "firstLine=${firstLineMs.toInt()}ms, overlapped=${streamed.handlerMs.toInt()}ms, " +
            "earlyStop=${streamed.cancelledEarly}, image=${imageBytes?.size ?: 0}B)"
        )
        if (streamed.cancelledEarly) {
          closeWork()
        }
        return@withLock streamed.fullReply
      } catch (e: CancellationException) {
        closeWork()
        throw e
      } catch (e: Exception) {
        closeWork()
        if (!emittedAnyLine && overflowRetries < 1 && isContextOverflow(e)) {
          overflowRetries++
          Log.i(TAG, "context full — reset work slot and retrying turn")
          continue
        }
        throw e
      }
    }
    throw IllegalStateException("unreachable")
  }

  private data class StreamResult(
    val fullReply: String,
    val firstLineMs: Double,
    val handlerMs: Double,
    val cancelledEarly: Boolean,
  )

  private suspend fun streamOnce(
    conv: Conversation,
    contents: List<Content>,
    maxTokens: Int,
    inferStartNs: Long,
    eagerPrefixEmit: Boolean,
    onLine: suspend (String) -> Boolean,
  ): StreamResult {
    val lineChannel = Channel<String>(Channel.UNLIMITED)
    val doneSignal = CompletableDeferred<Throwable?>()
    val fullSb = StringBuilder()
    val lineBuf = StringBuilder()
    val cbLock = Any()
    val firstLineBits = AtomicLong(0L)
    val stopRequested = AtomicBoolean(false)

    activeStreamingConv = conv
    activeStopFlag = stopRequested
    activeLineChannel = lineChannel

    conv.sendMessageAsync(
      Contents.of(contents),
      object : MessageCallback {
        override fun onMessage(message: Message) {
          if (stopRequested.get()) return
          synchronized(cbLock) {
            if (fullSb.length >= 16_000) return
            for (part in message.contents.contents) {
              val chunk = (part as? Content.Text)?.text ?: continue
              val room = 16_000 - fullSb.length
              if (room <= 0) break
              val slice = if (chunk.length > room) chunk.substring(0, room) else chunk
              fullSb.append(slice)
              lineBuf.append(slice)
              while (true) {
                val nl = lineBuf.indexOf("\n")
                if (nl >= 0) {
                  val line = lineBuf.substring(0, nl).trim()
                  lineBuf.delete(0, nl + 1)
                  if (line.isNotEmpty()) {
                    firstLineBits.compareAndSet(0L, elapsedMs(inferStartNs).toRawBits())
                    lineChannel.trySend(line)
                  }
                  continue
                }
                if (eagerPrefixEmit && lineBuf.isNotEmpty()) {
                  val bufStr = lineBuf.toString()
                  val eager = ActionParser.tryParseCompletePrefix(bufStr)
                  if (eager != null) {
                    val consumed = eager.second.coerceIn(1, lineBuf.length)
                    val rawAction = lineBuf.substring(0, consumed).trim()
                    lineBuf.delete(0, consumed)
                    if (rawAction.isNotEmpty()) {
                      firstLineBits.compareAndSet(0L, elapsedMs(inferStartNs).toRawBits())
                      lineChannel.trySend(rawAction)
                    }
                    continue
                  }
                }
                break
              }
            }
          }
        }

        override fun onDone() {
          synchronized(cbLock) {
            val tail = lineBuf.toString().trim()
            lineBuf.setLength(0)
            if (!stopRequested.get() && tail.isNotEmpty()) {
              firstLineBits.compareAndSet(0L, elapsedMs(inferStartNs).toRawBits())
              lineChannel.trySend(tail)
            }
          }
          lineChannel.close()
          doneSignal.complete(null)
        }

        override fun onError(throwable: Throwable) {
          lineChannel.close()
          doneSignal.complete(throwable)
        }
      },
      emptyMap<String, Any>(),
      maxOutputToken = maxTokens,
    )

    var handlerMs = 0.0
    var cancelledEarly = false
    try {
      for (line in lineChannel) {
        if (stopRequested.get()) {
          cancelledEarly = true
          break
        }
        val hStart = SystemClock.elapsedRealtimeNanos()
        val keepGoing = try {
          onLine(line)
        } finally {
          handlerMs += elapsedMs(hStart)
        }
        if (!keepGoing || stopRequested.get()) {
          stopRequested.set(true)
          cancelledEarly = true
          try { conv.cancelProcess() } catch (_: Exception) {}
          break
        }
      }
      if (stopRequested.get()) cancelledEarly = true
      val err = withTimeoutOrNull(if (cancelledEarly) 25L else 60_000L) {
        doneSignal.await()
      }
      if (err != null && !cancelledEarly) {
        throw err
      }
    } catch (e: CancellationException) {
      stopRequested.set(true)
      try { conv.cancelProcess() } catch (_: Exception) {}
      throw e
    } finally {
      if (activeStreamingConv === conv) activeStreamingConv = null
      if (activeStopFlag === stopRequested) activeStopFlag = null
      if (activeLineChannel === lineChannel) activeLineChannel = null
    }

    val reply = synchronized(cbLock) { fullSb.toString() }
    val firstLineMs = firstLineBits.get().let { if (it == 0L) 0.0 else Double.fromBits(it) }
    return StreamResult(
      fullReply = reply,
      firstLineMs = firstLineMs,
      handlerMs = handlerMs,
      cancelledEarly = cancelledEarly,
    )
  }

  private fun isContextOverflow(e: Exception): Boolean {
    val m = (e.message ?: "").lowercase()
    return "context window" in m || "not enough space" in m || "max number of tokens" in m
  }

  private fun elapsedMs(startNs: Long): Double =
    (SystemClock.elapsedRealtimeNanos() - startNs) / 1_000_000.0

  private fun encodeImage(bmp: Bitmap): ByteArray {
    return try {
      val out = ByteArrayOutputStream(64 * 1024)
      val shortEdge = minOf(bmp.width, bmp.height)
      val quality = if (shortEdge <= 720) 42 else 33
      if (bmp.compress(Bitmap.CompressFormat.JPEG, quality, out)) out.toByteArray()
      else ImageUtils.encodeTga(bmp)
    } catch (_: Exception) {
      ImageUtils.encodeTga(bmp)
    }
  }

  private fun ensureVisionPreface(eng: Engine, system: String): Conversation {
    val current = visionPrefaceSlot
    if (current != null && current.isAlive && visionPrefaceSystem == system) return current
    try { current?.close() } catch (_: Exception) {}
    visionPrefaceSlot = null
    visionPrefaceSystem = null
    val conv = createConversation(eng, system)
    visionPrefaceSlot = conv
    visionPrefaceSystem = system
    Log.i(TAG, "visionPrefaceSlot warm (${try { conv.getTokenCount() } catch (_: Exception) { -1 }} tokens)")
    return conv
  }

  private fun cloneOrCreate(eng: Engine, preface: Conversation, system: String): Conversation {
    try {
      val clone = preface.clone()
      if (clone.isAlive) {
        Log.i(TAG, "work cache slot cloned from warm preface (${try { clone.getTokenCount() } catch (_: Exception) { -1 }} tokens)")
        return clone
      }
      try { clone.close() } catch (_: Exception) {}
    } catch (e: Exception) {
      Log.w(TAG, "preface clone failed: ${e.message}; recreating warm slot")
    }
    val conv = createConversation(eng, system)
    Log.i(TAG, "work cache slot recreated with warm preface (${try { conv.getTokenCount() } catch (_: Exception) { -1 }} tokens)")
    return conv
  }

  private fun createConversation(eng: Engine, system: String): Conversation {
    return try {
      eng.createConversation(
        ConversationConfig(
          samplerConfig = SamplerConfig(topK = 64, topP = 0.95, temperature = 0.1),
          systemInstruction = Contents.of(listOf(Content.Text(system))),
          prefillPrefaceOnInit = true,
        )
      )
    } catch (e: Exception) {
      Log.w(TAG, "prefill preface init failed: ${e.message}; using plain warm slot")
      eng.createConversation(
        ConversationConfig(
          samplerConfig = SamplerConfig(topK = 64, topP = 0.95, temperature = 0.1),
          systemInstruction = Contents.of(listOf(Content.Text(system))),
        )
      )
    }
  }

  private fun closeWork() {
    idlePrefilledPkg = ""
    idlePrefilledScreenHash = 0L
    idlePrefilledIndices = emptySet()
    val conv = workSlot ?: return
    workSlot = null
    workSystem = null
    workDirty = false
    workEpochCounter.incrementAndGet()
    try { conv.close() } catch (_: Exception) {}
  }

  fun close() {
    cancelActiveTurn()
    closeWork()
    try { visionPrefaceSlot?.close() } catch (_: Exception) {}
    visionPrefaceSlot = null
    visionPrefaceSystem = null
    try { engine?.close() } catch (_: Exception) {}
    engine = null
  }

  suspend fun closeSafely() {
    cancelActiveTurn()
    turnLock.withLock { close() }
  }
}

/** Process-scoped model handle so the background voice service reuses the loaded engine. */
object EngineHolder {
  @Volatile var engine: GemmaEngine? = null
}
