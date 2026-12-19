package com.gemmadive.app

import android.content.Context
import android.os.SystemClock
import android.util.Log
import java.io.File
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.roundToInt
import org.json.JSONObject

/**
 * Freefall Six-Clocks + UI-Engram Baseline Telemetry Loop:
 * Records all 6 execution clocks (`queue_wait`, `observe`, `encode`, `model` + `first_line`,
 * `action`, `settle`), `engram_route_us` (microsecond mmap lookup latency), 1ms instant-grammar hits,
 * UI-Engram lane breakdown (`reflex`, `text_turns`, `vision_turns`, `writes`), and 96x60 visual diff.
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
    private var modelErrors = 0
    private var noActionReplies = 0
    private var modelMs = 0.0
    private var firstLineTotalMs = 0.0
    private var firstLineCount = 0
    private var encodeMs = 0.0
    private var observeMs = 0.0
    private var actionMs = 0.0
    private var settleMs = 0.0
    private var parseMs = 0.0
    private var maxModelMs = 0.0
    private var visualDiffPct = 0.0
    private var contextDeltaTokens = 0
    private var promptChars = 0
    private var replyChars = 0
    private var imageBytes = 0
    private var width = 0
    private var height = 0
    private var success = false
    private var reason = "running"
    private var totalMs = 0.0
    private var bottleneck = "unknown"
    private var bottleneckPct = 0.0
    private var hint = ""

    @Synchronized fun addObserve(ms: Double) { observeMs += ms }
    @Synchronized fun addAction(ms: Double) { actionMs += ms; actions++ }
    @Synchronized fun addSettle(ms: Double) { settleMs += ms }
    @Synchronized fun addParse(ms: Double) { parseMs += ms }
    @Synchronized fun recordedObserveMsLong(): Long = observeMs.roundToInt().toLong().coerceAtLeast(0L)
    @Synchronized fun recordedSettleMsLong(): Long = settleMs.roundToInt().toLong().coerceAtLeast(0L)
    @Synchronized fun addEngramRouteUs(us: Double) { engramRouteUsTotal += us; engramRouteCalls++ }
    @Synchronized fun addSkipped() { skipped++ }
    @Synchronized fun addStuck() { stuck++ }
    @Synchronized fun addModelError() { modelErrors++ }
    @Synchronized fun addNoAction() { noActionReplies++ }
    @Synchronized fun addEngramReflex() { engramReflexHits++ }
    @Synchronized fun addMacroReflexHit() { macroReflexHits++ }
    @Synchronized fun addSpeculativeObsHit() { speculativeObsHits++ }
    @Synchronized fun addInstantHit() { instantHits++ }
    @Synchronized fun addEngramWrite() { engramWrites++ }
    @Synchronized fun setVisualDiff(pct: Float) { visualDiffPct = pct.toDouble() }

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
    ) {
      modelCalls++
      if (imageBytes > 0) visionTurns++ else textTurns++
      modelMs += inferMs
      encodeMs += imageEncodeMs
      if (firstLineMs > 0.0) {
        firstLineTotalMs += firstLineMs
        firstLineCount++
      }
      if (inferMs > maxModelMs) maxModelMs = inferMs
      if (afterTokens > beforeTokens) contextDeltaTokens += afterTokens - beforeTokens
      this.promptChars = promptChars
      this.replyChars = replyChars
      this.imageBytes = imageBytes
      this.width = width
      this.height = height
      Log.d(
        TAG,
        "call#$modelCalls infer=${inferMs.roundToInt()}ms firstLine=${firstLineMs.roundToInt()}ms " +
          "encode=${imageEncodeMs.roundToInt()}ms ctx=$beforeTokens->$afterTokens " +
          "prompt=$promptChars reply=$replyChars img=${imageBytes}B"
      )
    }

    @Synchronized fun finish(success: Boolean, reason: String) {
      this.success = success
      this.reason = reason
      totalMs = ((SystemClock.elapsedRealtimeNanos() - startedNs) / 1_000_000.0).coerceAtLeast(1.0)
      val overhead = (totalMs - modelMs - encodeMs - observeMs - actionMs - settleMs - parseMs)
        .coerceAtLeast(0.0)
      val parts = listOf(
        "model" to modelMs,
        "encode" to encodeMs,
        "observe" to observeMs,
        "action" to actionMs,
        "settle" to settleMs,
        "parse" to parseMs,
        "overhead" to overhead,
      )
      val top = parts.maxByOrNull { it.second } ?: ("unknown" to 0.0)
      bottleneck = top.first
      bottleneckPct = ((top.second / totalMs) * 1000.0).roundToInt() / 10.0
      hint = when (bottleneck) {
        "model" -> "promote recurring screens to InstantGrammar/UI-Engram lanes; keep streamed lines short"
        "encode" -> "image compression dominates; prefer UI-Engram text/reflex lanes when tree suffices"
        "observe" -> "screenshot/tree snapshot dominates; reuse FrameRing and skip shots on lanes A/B"
        "action" -> "dispatch dominates; prefer Accessibility ACTION_CLICK over coordinate gestures"
        "settle" -> "UI settle wait dominates; tune polling interval and early exit"
        "parse" -> "action parsing dominates; inspect parser"
        else -> "unaccounted overhead; inspect scheduling, GC, logging"
      }
    }

    @Synchronized fun clocksDebugLine(): String =
      "tot=${totalMs.roundToInt()}ms q=${queueWaitMs.roundToInt()}ms obs=${observeMs.roundToInt()}ms " +
        "enc=${encodeMs.roundToInt()}ms mod=${modelMs.roundToInt()}ms act=${actionMs.roundToInt()}ms " +
        "set=${settleMs.roundToInt()}ms calls=$modelCalls(v=$visionTurns,t=$textTurns) acts=$actions"

    @Synchronized fun summary(): String {
      val avgModel = if (modelCalls > 0) modelMs / modelCalls else 0.0
      val avgFirstLine = if (firstLineCount > 0) firstLineTotalMs / firstLineCount else 0.0
      val avgRouteUs = if (engramRouteCalls > 0) engramRouteUsTotal / engramRouteCalls else 0.0
      val sec = modelMs / 1000.0
      val tokSec = if (sec > 0.001) contextDeltaTokens / sec else 0.0
      return "task#$id mode=$mode success=$success reason=$reason total=${totalMs.roundToInt()}ms " +
        "qWait=${queueWaitMs.roundToInt()}ms model=${modelMs.roundToInt()}ms firstLine=${avgFirstLine.roundToInt()}ms " +
        "encode=${encodeMs.roundToInt()}ms observe=${observeMs.roundToInt()}ms " +
        "action=${actionMs.roundToInt()}ms settle=${settleMs.roundToInt()}ms parse=${parseMs.roundToInt()}ms " +
        "routeUs=${avgRouteUs.roundToInt()} calls=$modelCalls(vis=$visionTurns,txt=$textTurns) " +
        "instant=$instantHits reflex=$engramReflexHits macro=$macroReflexHits specObs=$speculativeObsHits writes=$engramWrites " +
        "diff=${(visualDiffPct * 10).roundToInt() / 10.0}% actions=$actions avgModel=${avgModel.roundToInt()}ms " +
        "tok/s=${(tokSec * 10).roundToInt() / 10.0} bottleneck=$bottleneck(${bottleneckPct}%)"
    }

    @Synchronized fun toJson(): String {
      val avgModel = if (modelCalls > 0) modelMs / modelCalls else 0.0
      val avgFirstLine = if (firstLineCount > 0) firstLineTotalMs / firstLineCount else 0.0
      val avgRouteUs = if (engramRouteCalls > 0) engramRouteUsTotal / engramRouteCalls else 0.0
      val sec = modelMs / 1000.0
      val tokSec = if (sec > 0.001) contextDeltaTokens / sec else 0.0
      return JSONObject().apply {
        put("ts", System.currentTimeMillis())
        put("id", id)
        put("task", instruction.take(240))
        put("mode", mode)
        put("success", success)
        put("reason", reason)
        put("total_ms", totalMs.roundToInt())
        put("queue_wait_ms", queueWaitMs.roundToInt())
        put("model_ms", modelMs.roundToInt())
        put("avg_first_line_ms", avgFirstLine.roundToInt())
        put("encode_ms", encodeMs.roundToInt())
        put("observe_ms", observeMs.roundToInt())
        put("action_ms", actionMs.roundToInt())
        put("settle_ms", settleMs.roundToInt())
        put("parse_ms", parseMs.roundToInt())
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
        put("model_errors", modelErrors)
        put("no_action_replies", noActionReplies)
        put("avg_model_ms", avgModel.roundToInt())
        put("max_model_ms", maxModelMs.roundToInt())
        put("tok_per_sec", (tokSec * 10).roundToInt() / 10.0)
        put("prompt_chars", promptChars)
        put("reply_chars", replyChars)
        put("image_bytes", imageBytes)
        put("width", width)
        put("height", height)
        put("bottleneck", bottleneck)
        put("bottleneck_pct", bottleneckPct)
        put("hint", hint)
      }.toString()
    }
  }
}
