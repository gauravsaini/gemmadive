package com.gemmadive.app

import android.content.Context
import android.os.SystemClock
import android.util.Log
import java.io.File
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.roundToInt
import org.json.JSONArray
import org.json.JSONObject

/**
 * Six-Clocks + First-Principles Turing Ledger Telemetry Loop (v1.7.0):
 * - Guarantees non-overlapping exclusive sub-clocks (`observe`, `encode`, `prefill`, `decode`,
 *   `pure_dispatch`, `settle`, `parse`, `overhead`) whose sum equals 100% of `total_ms`
 *   (eliminating nested `startAndSettle` double-counting inside `action_ms`).
 * - Separates true `prefill_tok_per_sec` from `decode_tok_per_sec` and preserves per-call
 *   `calls_detail` history instead of overwriting multi-call turns.
 * - Tracks `contradictions` (post-condition violations), `cycle_breaks` (state-graph oscillations),
 *   and `parallel_slack_ms` (critical-path slack across parallel screenshot / KV / route branches).
 */
object PerfAnalytics {
  private const val TAG = "PerfAnalytics"
  private const val FILE_NAME = "analytics.jsonl"
  private const val MAX_LINES = 320
  private const val COMPACT_INTERVAL = 64
  private val lock = Any()
  private val fileLock = Any()
  private val seq = AtomicLong(0)
  private val appendCounter = AtomicLong(0)
  @Volatile private var appContext: Context? = null
  @Volatile var onStepTelemetrySample: ((observeMs: Long, settleMs: Long) -> Unit)? = null
  private var current: TaskTrace? = null

  fun init(context: Context) {
    appContext = context.applicationContext
  }

  fun begin(instruction: String, queueWaitMs: Double = 0.0): TaskTrace {
    val trace = TaskTrace(seq.incrementAndGet(), instruction, queueWaitMs)
    synchronized(lock) { current = trace }
    return trace
  }

  fun current(): TaskTrace? = synchronized(lock) { current }

  fun addSettle(ms: Double) {
    current()?.addSettle(ms)
  }

  fun finish(trace: TaskTrace, success: Boolean, reason: String) {
    synchronized(lock) { if (current === trace) current = null }
    trace.finish(success, reason)
    val obsSample = trace.recordedObserveMsLong()
    val setSample = trace.recordedSettleMsLong()
    try {
      onStepTelemetrySample?.invoke(obsSample, setSample)
    } catch (_: Throwable) {}
    // Principle #6 (Strict Core Scheduling): never block active control thread on JSON serialization or flash I/O.
    CoreScheduler.submitBackgroundIo {
      Log.i(TAG, trace.summary())
      persistAsyncOnBgThread(trace.toJson())
    }
  }

  internal fun persistLineToFile(
    file: File,
    line: String,
    forceCompact: Boolean = false,
  ) {
    synchronized(fileLock) {
      file.parentFile?.mkdirs()
      val count = appendCounter.incrementAndGet()
      val shouldCompact = forceCompact || (count % COMPACT_INTERVAL == 0L)
      if (!shouldCompact) {
        java.io.FileOutputStream(file, true).use { fos ->
          fos.write((line + "\n").toByteArray(Charsets.UTF_8))
        }
      } else {
        val existing = if (file.exists()) file.readLines() else emptyList()
        val trimmed = (existing + line).takeLast(MAX_LINES)
        file.writeText(trimmed.joinToString("\n", postfix = "\n"))
      }
    }
  }

  private fun persistAsyncOnBgThread(line: String) {
    val ctx = appContext ?: return
    try {
      val file = File(ctx.filesDir, FILE_NAME)
      persistLineToFile(file, line, forceCompact = false)
    } catch (e: Exception) {
      Log.w(TAG, "persist failed: ${e.message}")
    }
  }

  internal fun flushForTest(timeoutMs: Long = 1_000L): Boolean =
    CoreScheduler.awaitBackgroundIdle(timeoutMs)

  class TaskTrace internal constructor(
    val id: Long,
    private val instruction: String,
    private val queueWaitMs: Double = 0.0,
  ) {
    @Volatile var mode: String = "fast"
    private val startedNs = SystemClock.elapsedRealtimeNanos()
    private var modelCalls = 0
    private var visionTurns = 0
    private var textTurns = 0
    private var engramReflexHits = 0
    private var macroReflexHits = 0
    private var speculativeObsHits = 0
    private var instantHits = 0
    private var engramWrites = 0
    private var engramRouteCalls = 0
    private var engramRouteUsTotal = 0.0
    private var actions = 0
    private var skipped = 0
    private var stuck = 0
    private var contradictions = 0
    private var cycleBreaks = 0
    private var modelErrors = 0
    private var noActionReplies = 0
    private var modelMs = 0.0
    private var prefillTotalMs = 0.0
    private var decodeTotalMs = 0.0
    private var firstLineTotalMs = 0.0
    private var firstLineCount = 0
    private var encodeMs = 0.0
    private var observeMs = 0.0
    private var rawActionMs = 0.0
    private var nestedSettleInsideActionMs = 0.0
    private var settleMs = 0.0
    private var parseMs = 0.0
    private var maxModelMs = 0.0
    private var visualDiffPct = 0.0
    private var contextDeltaTokens = 0
    private var estInputTokensTotal = 0
    private var estImageTokensTotal = 0
    private var estOutputTokensTotal = 0
    private var promptChars = 0
    private var replyChars = 0
    private var imageBytes = 0
    private var width = 0
    private var height = 0
    private var parallelCriticalBranch = ""
    private var parallelSlackMs = 0.0
    private val callHistory = ArrayList<TuringMachineOracle.ModelCallPhysics>(4)
    private var exclusiveClocks: TuringMachineOracle.ExclusiveClockBreakdown? = null
    private var success = false
    private var reason = "running"
    private var totalMs = 0.0
    private var bottleneck = "unknown"
    private var bottleneckPct = 0.0
    private var hint = ""

    @Synchronized fun addObserve(ms: Double) { observeMs += ms.coerceAtLeast(0.0) }
    @Synchronized fun recordedSettleMs(): Double = settleMs
    @Synchronized fun recordedContextDeltaTokens(): Int = contextDeltaTokens
    @Synchronized fun recordedEncodeMs(): Double = encodeMs

    @Synchronized fun addAction(ms: Double, nestedSettleMs: Double = 0.0) {
      rawActionMs += ms.coerceAtLeast(0.0)
      nestedSettleInsideActionMs += nestedSettleMs.coerceAtLeast(0.0)
      actions++
    }

    @Synchronized fun addSettle(ms: Double) { settleMs += ms.coerceAtLeast(0.0) }
    @Synchronized fun addParse(ms: Double) { parseMs += ms.coerceAtLeast(0.0) }
    @Synchronized fun recordedObserveMsLong(): Long = observeMs.roundToInt().toLong().coerceAtLeast(0L)
    @Synchronized fun recordedSettleMsLong(): Long = settleMs.roundToInt().toLong().coerceAtLeast(0L)
    @Synchronized fun addEngramRouteUs(us: Double) { engramRouteUsTotal += us; engramRouteCalls++ }
    @Synchronized fun addSkipped() { skipped++ }
    @Synchronized fun addStuck() { stuck++ }
    @Synchronized fun addContradiction() { contradictions++ }
    @Synchronized fun addCycleBreak() { cycleBreaks++ }
    @Synchronized fun addModelError() { modelErrors++ }
    @Synchronized fun addNoAction() { noActionReplies++ }
    @Synchronized fun addEngramReflex() { engramReflexHits++ }
    @Synchronized fun addMacroReflexHit() { macroReflexHits++ }
    @Synchronized fun addSpeculativeObsHit() { speculativeObsHits++ }
    @Synchronized fun addInstantHit() { instantHits++ }
    @Synchronized fun addEngramWrite() { engramWrites++ }
    @Synchronized fun setVisualDiff(pct: Float) { visualDiffPct = pct.toDouble() }

    @Synchronized fun recordParallelOverlap(sample: TuringMachineOracle.ParallelOverlapSample) {
      parallelCriticalBranch = sample.criticalBranch
      parallelSlackMs = sample.criticalSlackMs
    }

    @Synchronized fun addModel(
      inferMs: Double,
      imageEncodeMs: Double,
      beforeTokens: Int,
      afterTokens: Int,
      promptChars: Int,
      replyChars: Int,
      imageBytes: Int,
      width: Int,
      height: Int,
      firstLineMs: Double = inferMs,
      actionableCount: Int = 16,
    ) {
      modelCalls++
      val isVis = imageBytes > 0
      if (isVis) visionTurns++ else textTurns++
      val safeInfer = inferMs.coerceAtLeast(1.0)
      val safeTtft = firstLineMs.coerceIn(0.5, safeInfer)
      val safeDecode = (safeInfer - safeTtft).coerceAtLeast(0.0)
      modelMs += safeInfer
      prefillTotalMs += safeTtft
      decodeTotalMs += safeDecode
      encodeMs += imageEncodeMs.coerceAtLeast(0.0)
      if (firstLineMs > 0.0) {
        firstLineTotalMs += safeTtft
        firstLineCount++
      }
      if (safeInfer > maxModelMs) maxModelMs = safeInfer
      if (afterTokens > beforeTokens) contextDeltaTokens += afterTokens - beforeTokens

      val physics = TuringMachineOracle.ModelCallPhysics(
        callIndex = modelCalls,
        lane = if (isVis) "VISION" else "TEXT",
        width = width,
        height = height,
        imageBytes = imageBytes,
        encodeMs = imageEncodeMs,
        prefillTtftMs = safeTtft,
        decodeMs = safeDecode,
        totalInferMs = safeInfer,
        beforeTokens = beforeTokens,
        afterTokens = afterTokens,
        promptChars = promptChars,
        replyChars = replyChars,
        actionableCount = actionableCount,
      )
      callHistory.add(physics)
      estInputTokensTotal += physics.estInputTokens
      estImageTokensTotal += physics.estImageTokens
      estOutputTokensTotal += physics.estOutputTokens

      this.promptChars += promptChars
      this.replyChars += replyChars
      if (imageBytes > 0) {
        this.imageBytes = imageBytes
        this.width = width
        this.height = height
      }
      Log.d(
        TAG,
        "call#$modelCalls infer=${safeInfer.roundToInt()}ms ttft=${safeTtft.roundToInt()}ms dec=${safeDecode.roundToInt()}ms " +
          "encode=${imageEncodeMs.roundToInt()}ms ctx=$beforeTokens->$afterTokens " +
          "inTok~${physics.estInputTokens}(img~${physics.estImageTokens}) outTok~${physics.estOutputTokens} img=${imageBytes}B"
      )
    }

    @Synchronized fun finish(success: Boolean, reason: String, explicitTotalMs: Double? = null) {
      this.success = success
      this.reason = reason
      totalMs = (explicitTotalMs ?: ((SystemClock.elapsedRealtimeNanos() - startedNs) / 1_000_000.0))
        .coerceAtLeast(1.0)
      val excl = TuringMachineOracle.computeExclusiveClocks(
        totalMs = totalMs,
        observeMs = observeMs,
        encodeMs = encodeMs,
        prefillMs = prefillTotalMs,
        decodeMs = decodeTotalMs,
        rawActionMs = rawActionMs,
        settleMs = settleMs,
        nestedSettleInsideActionMs = nestedSettleInsideActionMs,
        parseMs = parseMs,
      )
      exclusiveClocks = excl
      val parts = listOf(
        "prefill" to excl.prefillMs,
        "decode" to excl.decodeMs,
        "encode" to excl.encodeMs,
        "observe" to excl.observeMs,
        "action" to excl.pureDispatchMs,
        "settle" to excl.settleMs,
        "parse" to excl.parseMs,
        "overhead" to excl.schedulingOverheadMs,
      )
      val top = parts.maxByOrNull { it.second } ?: ("unknown" to 0.0)
      bottleneck = top.first
      bottleneckPct = ((top.second / totalMs) * 1000.0).roundToInt() / 10.0
      hint = when (bottleneck) {
        "prefill" -> "GPU prompt/image prefill dominates; lower resolution to verified Turing cliff or route via Lane B/Engram"
        "decode" -> "token generation dominates; emit single-line actions with eager prefix stop"
        "encode" -> "image compression dominates; prefer UI-Engram text/reflex lanes when tree suffices"
        "observe" -> "screenshot/tree snapshot dominates; inspect parallel critical branch ($parallelCriticalBranch)"
        "action" -> "pure dispatch dominates; prefer Accessibility ACTION_CLICK over 50ms touch gestures"
        "settle" -> "OS UI transition settle dominates; check SettleSignal early-exit stability"
        "parse" -> "action parsing dominates; inspect parser"
        else -> "scheduling/IPC overhead; inspect coroutine hops and binder calls"
      }
    }

    @Synchronized fun exclusiveBreakdown(): TuringMachineOracle.ExclusiveClockBreakdown =
      exclusiveClocks ?: TuringMachineOracle.computeExclusiveClocks(
        totalMs = totalMs.coerceAtLeast(1.0),
        observeMs = observeMs,
        encodeMs = encodeMs,
        prefillMs = prefillTotalMs,
        decodeMs = decodeTotalMs,
        rawActionMs = rawActionMs,
        settleMs = settleMs,
        nestedSettleInsideActionMs = nestedSettleInsideActionMs,
        parseMs = parseMs,
      )

    @Synchronized fun clocksDebugLine(): String {
      val ex = exclusiveBreakdown()
      return "tot=${ex.totalMs.roundToInt()}ms q=${queueWaitMs.roundToInt()}ms obs=${ex.observeMs.roundToInt()}ms " +
        "enc=${ex.encodeMs.roundToInt()}ms pre=${ex.prefillMs.roundToInt()}ms dec=${ex.decodeMs.roundToInt()}ms " +
        "act=${ex.pureDispatchMs.roundToInt()}ms set=${ex.settleMs.roundToInt()}ms ovh=${ex.schedulingOverheadMs.roundToInt()}ms " +
        "calls=$modelCalls(v=$visionTurns,t=$textTurns) acts=$actions contra=$contradictions cyc=$cycleBreaks"
    }

    @Synchronized fun summary(): String {
      val ex = exclusiveBreakdown()
      val avgModel = if (modelCalls > 0) modelMs / modelCalls else 0.0
      val avgFirstLine = if (firstLineCount > 0) firstLineTotalMs / firstLineCount else 0.0
      val avgRouteUs = if (engramRouteCalls > 0) engramRouteUsTotal / engramRouteCalls else 0.0
      val prefillTokSec = if (prefillTotalMs >= 1.0) (estInputTokensTotal * 1000.0 / prefillTotalMs) else 0.0
      val decodeTokSec = if (decodeTotalMs >= 1.0) (estOutputTokensTotal * 1000.0 / decodeTotalMs) else 0.0
      return "task#$id mode=$mode success=$success reason=$reason total=${ex.totalMs.roundToInt()}ms " +
        "qWait=${queueWaitMs.roundToInt()}ms prefill=${ex.prefillMs.roundToInt()}ms decode=${ex.decodeMs.roundToInt()}ms " +
        "firstLine=${avgFirstLine.roundToInt()}ms encode=${ex.encodeMs.roundToInt()}ms observe=${ex.observeMs.roundToInt()}ms " +
        "dispatch=${ex.pureDispatchMs.roundToInt()}ms settle=${ex.settleMs.roundToInt()}ms overhead=${ex.schedulingOverheadMs.roundToInt()}ms " +
        "routeUs=${avgRouteUs.roundToInt()} calls=$modelCalls(vis=$visionTurns,txt=$textTurns) " +
        "instant=$instantHits reflex=$engramReflexHits macro=$macroReflexHits specObs=$speculativeObsHits writes=$engramWrites " +
        "contra=$contradictions cycles=$cycleBreaks crit=$parallelCriticalBranch(slack=${parallelSlackMs.roundToInt()}ms) " +
        "prefillTok/s=${(prefillTokSec * 10).roundToInt() / 10.0} decodeTok/s=${(decodeTokSec * 10).roundToInt() / 10.0} " +
        "avgModel=${avgModel.roundToInt()}ms bottleneck=$bottleneck(${bottleneckPct}%)"
    }

    @Synchronized fun toJson(): String {
      val ex = exclusiveBreakdown()
      val avgModel = if (modelCalls > 0) modelMs / modelCalls else 0.0
      val avgFirstLine = if (firstLineCount > 0) firstLineTotalMs / firstLineCount else 0.0
      val avgRouteUs = if (engramRouteCalls > 0) engramRouteUsTotal / engramRouteCalls else 0.0
      val prefillTokSec = if (prefillTotalMs >= 1.0) (estInputTokensTotal * 1000.0 / prefillTotalMs) else 0.0
      val decodeTokSec = if (decodeTotalMs >= 1.0) (estOutputTokensTotal * 1000.0 / decodeTotalMs) else 0.0
      // Keep tok_per_sec backward-compatible for scripts, prioritizing real decode speed when >0, else prefill
      val primaryTokSec = if (decodeTokSec > 0.0) decodeTokSec else prefillTokSec
      val callsArr = JSONArray()
      for (c in callHistory) {
        callsArr.put(
          JSONObject().apply {
            put("call", c.callIndex)
            put("lane", c.lane)
            put("dims", "${c.width}x${c.height}")
            put("img_bytes", c.imageBytes)
            put("ttft_ms", c.prefillTtftMs.roundToInt())
            put("decode_ms", c.decodeMs.roundToInt())
            put("in_tok", c.estInputTokens)
            put("img_tok", c.estImageTokens)
            put("out_tok", c.estOutputTokens)
            put("prefill_tps", (c.prefillTokPerSec * 10).roundToInt() / 10.0)
            put("decode_tps", (c.decodeTokPerSec * 10).roundToInt() / 10.0)
            put("decision_bits", (c.decisionBits * 100).roundToInt() / 100.0)
            put("tok_per_bit", (c.tokensPerBit * 10).roundToInt() / 10.0)
          },
        )
      }
      return JSONObject().apply {
        put("ts", System.currentTimeMillis())
        put("id", id)
        put("task", instruction.take(240))
        put("mode", mode)
        put("success", success)
        put("reason", reason)
        put("total_ms", ex.totalMs.roundToInt())
        put("queue_wait_ms", queueWaitMs.roundToInt())
        put("model_ms", (ex.prefillMs + ex.decodeMs).roundToInt())
        put("prefill_ms", ex.prefillMs.roundToInt())
        put("decode_ms", ex.decodeMs.roundToInt())
        put("avg_first_line_ms", avgFirstLine.roundToInt())
        put("encode_ms", ex.encodeMs.roundToInt())
        put("observe_ms", ex.observeMs.roundToInt())
        put("action_ms", ex.pureDispatchMs.roundToInt())
        put("raw_action_ms", rawActionMs.roundToInt())
        put("settle_ms", ex.settleMs.roundToInt())
        put("parse_ms", ex.parseMs.roundToInt())
        put("overhead_ms", ex.schedulingOverheadMs.roundToInt())
        put("engram_route_us", avgRouteUs.roundToInt())
        put("model_calls", modelCalls)
        put("vision_turns", visionTurns)
        put("text_turns", textTurns)
        put("instant_hits", instantHits)
        put("engram_reflex_hits", engramReflexHits)
        put("macro_reflex_hits", macroReflexHits)
        put("speculative_obs_hits", speculativeObsHits)
        put("engram_writes", engramWrites)
        put("visual_diff_pct", (visualDiffPct * 10).roundToInt() / 10.0)
        put("actions", actions)
        put("skipped", skipped)
        put("stuck", stuck)
        put("contradictions", contradictions)
        put("cycle_breaks", cycleBreaks)
        put("parallel_critical_branch", parallelCriticalBranch)
        put("parallel_slack_ms", (parallelSlackMs * 10).roundToInt() / 10.0)
        put("model_errors", modelErrors)
        put("no_action_replies", noActionReplies)
        put("avg_model_ms", avgModel.roundToInt())
        put("max_model_ms", maxModelMs.roundToInt())
        put("est_input_tokens", estInputTokensTotal)
        put("est_image_tokens", estImageTokensTotal)
        put("est_output_tokens", estOutputTokensTotal)
        put("prefill_tok_per_sec", (prefillTokSec * 10).roundToInt() / 10.0)
        put("decode_tok_per_sec", (decodeTokSec * 10).roundToInt() / 10.0)
        put("tok_per_sec", (primaryTokSec * 10).roundToInt() / 10.0)
        put("prompt_chars", promptChars)
        put("reply_chars", replyChars)
        put("image_bytes", imageBytes)
        put("width", width)
        put("height", height)
        put("bottleneck", bottleneck)
        put("bottleneck_pct", bottleneckPct)
        put("hint", hint)
        put("calls_detail", callsArr)
      }.toString()
    }
  }
}
