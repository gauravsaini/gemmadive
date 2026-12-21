package com.gemmadive.app

import android.content.Context
import android.os.SystemClock
import android.util.Log
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.roundToInt

/**
 * Pure-Debug Command Lifecycle Flight Recorder (`DiveLifecycle` + `files/flight_recorder.jsonl`):
 * Captures an end-to-end, correlated 4-stage debug trace for every spoken or typed input:
 *   1. HEARD       — raw ASR candidates, wake/chain gate state, pause window, early/final/rescued source
 *   2. INTERPRETED — workflow split steps, TaskMemory merge, goals, screen state, Tier-0/Engram/Lane-B/Lane-C routing & raw model reply
 *   3. ACTIONED    — every concrete OS/UI action, resolved element bounds/id, skip/drop reason, and before->after UI signature/focus diff
 *   4. OUTCOME     — exact completion or failure diagnosis (including takeover event timings, stuck/no-progress details, and six clocks)
 *
 * Uses zero `org.json` Android stubs so 100% of formatting and JSONL serialization is pure-JVM testable.
 */
object LifecycleFlightRecorder {
  private const val TAG = "DiveLifecycle"
  const val FILE_NAME = "flight_recorder.jsonl"
  const val PREF_INSPECTOR_ENABLED = "debug_flight_recorder_on"
  private const val MAX_IN_MEMORY_UTTERANCES = 16
  private const val MAX_DISK_LINES = 240
  private const val COMPACT_INTERVAL = 48L

  internal var clockElapsedMs: () -> Long = {
    try {
      SystemClock.elapsedRealtime()
    } catch (_: Throwable) {
      System.nanoTime() / 1_000_000L
    }
  }
  internal var wallClockMs: () -> Long = { System.currentTimeMillis() }

  private val lock = Any()
  private val fileLock = Any()
  private val utteranceSeq = AtomicLong(0L)
  private val stepSeq = AtomicLong(0L)
  private val diskAppendCount = AtomicLong(0L)

  @Volatile private var appContext: Context? = null
  @Volatile var onUpdated: (() -> Unit)? = null

  private val utterances = ArrayDeque<UtteranceRecord>()
  @Volatile private var activeStep: StepRecord? = null
  @Volatile private var lastTakeoverDiagnostic: String = ""

  data class DecisionTrace(
    val callIndex: Int,
    val tier: String,
    val detail: String,
    val rawOutput: String = "",
    val firstLineMs: Int = 0,
    val inferMs: Int = 0,
  )

  data class ActionTrace(
    val seq: Int,
    val command: String,
    val resolvedTarget: String,
    val status: String,
    val actionMs: Int = 0,
    val settleMs: Int = 0,
    val uiDiff: String = "",
  )

  class StepRecord internal constructor(
    val stepUid: Long,
    val utteranceId: Long,
    val stepIndex: Int,
    val totalSteps: Int,
    val rawStep: String,
    val enqueuedAtElapsed: Long,
  ) {
    var startedAtElapsed: Long = 0L
    var finishedAtElapsed: Long = 0L
    var queueWaitMs: Int = 0
    var effectiveInstruction: String = rawStep
    var isCorrectionMerge: Boolean = false
    var goalsSummary: String = ""
    var initialScreenSummary: String = ""
    val decisions = ArrayList<DecisionTrace>(4)
    val actions = ArrayList<ActionTrace>(6)
    var status: String = "QUEUED"
    var why: String = ""
    var clocksSummary: String = ""
  }

  class UtteranceRecord internal constructor(
    val id: Long,
    val wallTimeMs: Long,
    val startedAtElapsed: Long,
    var source: String,
    val candidates: List<String>,
    var chosenRaw: String,
    var wakeMatched: Boolean,
    var wakeScorePct: Int,
    var chainOpen: Boolean,
    var chainRemainingMs: Long,
    var pauseMs: Long,
    var routeOutcome: String,
    var routeReason: String,
  ) {
    var supersedeInfo: String = ""
    var splitSteps: List<String> = emptyList()
    var preemptedInfo: String = ""
    val steps = ArrayList<StepRecord>(4)
    var finalVerdict: String = routeOutcome
    var finalSummary: String = routeReason
    var finishedAtElapsed: Long = startedAtElapsed
  }

  fun init(context: Context) {
    appContext = context.applicationContext
  }

  fun isInspectorVisible(context: Context): Boolean =
    context.applicationContext
      .getSharedPreferences(VoiceService.PREFS, 0)
      .getBoolean(PREF_INSPECTOR_ENABLED, true)

  fun setInspectorVisible(context: Context, visible: Boolean) {
    context.applicationContext
      .getSharedPreferences(VoiceService.PREFS, 0)
      .edit()
      .putBoolean(PREF_INSPECTOR_ENABLED, visible)
      .apply()
    notifyChanged()
  }

  fun clearInMemory() {
    synchronized(lock) {
      utterances.clear()
      activeStep = null
      lastTakeoverDiagnostic = ""
    }
    notifyChanged()
  }

  internal fun resetForTest() {
    synchronized(lock) {
      utterances.clear()
      activeStep = null
      lastTakeoverDiagnostic = ""
      utteranceSeq.set(0L)
      stepSeq.set(0L)
    }
  }

  /** Return all raw ASR candidates captured for the currently executing step (for phonetic/spelling fallback). */
  fun activeUtteranceCandidates(): List<String> = synchronized(lock) {
    val step = activeStep ?: return@synchronized emptyList()
    findUtteranceLocked(step.utteranceId)?.candidates.orEmpty()
  }

  private fun notifyChanged() {
    try {
      onUpdated?.invoke()
    } catch (_: Throwable) {}
  }

  /** Stage 1 (HEARD): Record an incoming voice/typed/intent utterance and how the wake/chain router classified it. */
  fun recordHeard(
    source: String,
    candidates: List<String>,
    chosenRaw: String,
    wakeMatched: Boolean = false,
    wakeScorePct: Int = 0,
    chainOpen: Boolean = false,
    chainRemainingMs: Long = 0L,
    pauseMs: Long = 0L,
    routeOutcome: String,
    routeReason: String = "",
  ): Long {
    val nowEl = clockElapsedMs()
    val nowWall = wallClockMs()
    val id = utteranceSeq.incrementAndGet()
    val rec = UtteranceRecord(
      id = id,
      wallTimeMs = nowWall,
      startedAtElapsed = nowEl,
      source = source,
      candidates = candidates.take(3).map { sanitize(it, 120) },
      chosenRaw = sanitize(chosenRaw, 160),
      wakeMatched = wakeMatched,
      wakeScorePct = wakeScorePct,
      chainOpen = chainOpen,
      chainRemainingMs = chainRemainingMs.coerceAtLeast(0L),
      pauseMs = pauseMs.coerceAtLeast(0L),
      routeOutcome = routeOutcome,
      routeReason = sanitize(routeReason, 160),
    )
    val persistImmediately = routeOutcome != "ACCEPTED"
    synchronized(lock) {
      utterances.addLast(rec)
      while (utterances.size > MAX_IN_MEMORY_UTTERANCES) {
        utterances.removeFirst()
      }
    }
    safeLogInfo(
      "UTT#$id HEARD [$source] raw=\"${rec.chosenRaw}\" outcome=$routeOutcome " +
        "wake=$wakeMatched(${wakeScorePct}%) chain=$chainOpen(${rec.chainRemainingMs}ms) reason=\"${rec.routeReason}\""
    )
    if (persistImmediately) {
      persistUtteranceAsync(rec)
    }
    notifyChanged()
    return id
  }

  /**
   * Merge final SpeechRecognizer confirmation into an already-dispatched `VOICE_EARLY` utterance
   * so we NEVER create a duplicate orphan card at the top with `3. ACTIONED (none)`.
   */
  fun confirmEarlyUtterance(earlyNorm: String, finalCandidates: List<String>): Boolean {
    if (earlyNorm.isBlank()) return false
    var matched: UtteranceRecord? = null
    synchronized(lock) {
      for (i in utterances.size - 1 downTo 0) {
        val u = utterances[i]
        if (u.source.startsWith("VOICE_EARLY") && CommandChainRunner.normalizePhrase(u.chosenRaw) == earlyNorm) {
          u.source = "VOICE_EARLY+FINAL"
          if (u.routeReason.isNotEmpty() && !u.routeReason.contains("confirmed")) {
            u.routeReason = sanitize("${u.routeReason} · final ASR confirmed", 160)
          }
          matched = u
          break
        }
      }
    }
    val hit = matched ?: return false
    safeLogInfo("UTT#${hit.id} EARLY_CONFIRMED raw=\"${hit.chosenRaw}\" alts=${finalCandidates.take(2)}")
    if (hit.steps.isNotEmpty() && hit.steps.all { it.status != "QUEUED" && it.status != "RUNNING" }) {
      persistUtteranceAsync(hit)
    }
    notifyChanged()
    return true
  }

  /** Stage 2a (INTERPRETED - WORKFLOW): Record step splitting, early-pass continuation, dedup, or preemption. */
  fun recordWorkflowInterpreted(
    utteranceId: Long,
    effectiveRaw: String,
    splitSteps: List<String>,
    enqueuedAtElapsed: Long = clockElapsedMs(),
    supersedeInfo: String = "",
    preemptedInfo: String = "",
    droppedOutcome: String? = null,
    droppedReason: String = "",
  ): List<StepRecord> {
    val createdSteps = ArrayList<StepRecord>(splitSteps.size)
    var toPersist: UtteranceRecord? = null
    synchronized(lock) {
      val utt = findUtteranceLocked(utteranceId) ?: run {
        val fallbackId = if (utteranceId > 0L) utteranceId else utteranceSeq.incrementAndGet()
        UtteranceRecord(
          id = fallbackId,
          wallTimeMs = wallClockMs(),
          startedAtElapsed = enqueuedAtElapsed,
          source = "SUBMIT",
          candidates = listOf(sanitize(effectiveRaw, 120)),
          chosenRaw = sanitize(effectiveRaw, 160),
          wakeMatched = false,
          wakeScorePct = 0,
          chainOpen = true,
          chainRemainingMs = 0L,
          pauseMs = 0L,
          routeOutcome = "ACCEPTED",
          routeReason = "",
        ).also {
          utterances.addLast(it)
          while (utterances.size > MAX_IN_MEMORY_UTTERANCES) utterances.removeFirst()
        }
      }
      if (effectiveRaw.isNotBlank()) utt.chosenRaw = sanitize(effectiveRaw, 160)
      if (supersedeInfo.isNotBlank()) utt.supersedeInfo = sanitize(supersedeInfo, 120)
      if (preemptedInfo.isNotBlank()) utt.preemptedInfo = sanitize(preemptedInfo, 120)
      if (droppedOutcome != null) {
        utt.routeOutcome = droppedOutcome
        utt.finalVerdict = droppedOutcome
        utt.finalSummary = sanitize(droppedReason, 160)
        utt.finishedAtElapsed = clockElapsedMs()
        toPersist = utt
      } else {
        utt.splitSteps = splitSteps.map { sanitize(it, 120) }
        utt.steps.clear()
        val total = splitSteps.size.coerceAtLeast(1)
        for (i in splitSteps.indices) {
          val sr = StepRecord(
            stepUid = stepSeq.incrementAndGet(),
            utteranceId = utt.id,
            stepIndex = i + 1,
            totalSteps = total,
            rawStep = sanitize(splitSteps[i], 120),
            enqueuedAtElapsed = enqueuedAtElapsed,
          )
          utt.steps.add(sr)
          createdSteps.add(sr)
        }
        utt.finalVerdict = "RUNNING"
        utt.finalSummary = if (splitSteps.size > 1) {
          "Split into ${splitSteps.size} FIFO steps"
        } else {
          "1 atomic step queued"
        }
      }
    }
    if (createdSteps.isNotEmpty()) {
      safeLogInfo(
        "UTT#$utteranceId INTERPRETED split=${createdSteps.size} steps=${createdSteps.map { "[${it.stepIndex}/${it.totalSteps}] ${it.rawStep}" }}"
      )
    }
    toPersist?.let { persistUtteranceAsync(it) }
    notifyChanged()
    return createdSteps
  }

  /** Bind a step when `CommandChainRunner.drainQueue` starts executing it. */
  fun beginStepExecution(stepUid: Long, queueWaitMs: Double) {
    synchronized(lock) {
      val step = findStepLocked(stepUid) ?: return
      step.startedAtElapsed = clockElapsedMs()
      step.queueWaitMs = queueWaitMs.roundToInt().coerceAtLeast(0)
      step.status = "RUNNING"
      activeStep = step
      findUtteranceLocked(step.utteranceId)?.let {
        it.finalVerdict = "RUNNING [${step.stepIndex}/${step.totalSteps}]"
      }
    }
    notifyChanged()
  }

  /** Stage 2b (INTERPRETED - SCREEN & GOALS): Record what `AgentLoop` saw and extracted at step start. */
  fun recordStepContext(
    effectiveInstruction: String,
    isCorrectionMerge: Boolean,
    goalsSummary: String,
    pkg: String,
    appLabel: String,
    onHome: Boolean,
    screenHash: Long,
    elementCount: Int,
    actionableCount: Int,
    labeledCount: Int,
    focusedLabel: String?,
    focusedHasValue: Boolean,
    fromSpeculativeCache: Boolean,
  ) {
    val hashHex = if (screenHash == 0L) "0" else java.lang.Long.toUnsignedString(screenHash, 16).take(10)
    val focusStr = when {
      focusedLabel == null -> "none"
      focusedHasValue -> "\"${sanitize(focusedLabel, 28)}\"(hasText)"
      else -> "\"${sanitize(focusedLabel, 28)}\"(empty)"
    }
    val screenSummary = "app=${sanitize(appLabel.ifBlank { pkg }, 28)} pkg=${sanitize(pkg, 36)} " +
      "home=$onHome els=$elementCount(act=$actionableCount,lbl=$labeledCount) " +
      "focus=$focusStr hash=$hashHex cache=${if (fromSpeculativeCache) "warm" else "live"}"
    synchronized(lock) {
      val step = activeStep ?: return
      step.effectiveInstruction = sanitize(effectiveInstruction, 160)
      step.isCorrectionMerge = isCorrectionMerge
      step.goalsSummary = sanitize(goalsSummary, 140)
      step.initialScreenSummary = screenSummary
    }
    notifyChanged()
  }

  /** Stage 2c (INTERPRETED - ROUTING / MODEL CALL): Record Tier-0, Reflex, Lane-B, or Lane-C decision & raw model text. */
  fun recordDecision(
    callIndex: Int,
    tier: String,
    detail: String,
    rawOutput: String = "",
    firstLineMs: Double = 0.0,
    inferMs: Double = 0.0,
  ) {
    val trace = DecisionTrace(
      callIndex = callIndex,
      tier = tier,
      detail = sanitize(detail, 180),
      rawOutput = sanitize(rawOutput.replace('\n', ';'), 180),
      firstLineMs = firstLineMs.roundToInt().coerceAtLeast(0),
      inferMs = inferMs.roundToInt().coerceAtLeast(0),
    )
    var stepLabel = ""
    synchronized(lock) {
      val step = activeStep ?: return
      step.decisions.add(trace)
      stepLabel = "UTT#${step.utteranceId}[${step.stepIndex}/${step.totalSteps}]"
    }
    safeLogInfo(
      "$stepLabel DECIDE[$tier#${trace.callIndex}] ${trace.detail}" +
        (if (trace.rawOutput.isNotEmpty()) " -> raw=\"${trace.rawOutput}\"" else "") +
        (if (trace.inferMs > 0) " (first=${trace.firstLineMs}ms total=${trace.inferMs}ms)" else "")
    )
    notifyChanged()
  }

  /** Update the most recent model DecisionTrace with raw model reply and latency once `streamTurn` finishes. */
  fun completeLatestModelDecision(
    rawOutput: String,
    firstLineMs: Double = 0.0,
    inferMs: Double = 0.0,
  ) {
    synchronized(lock) {
      val step = activeStep ?: return
      val idx = step.decisions.indexOfLast { it.tier == "LANE_B_TEXT" || it.tier == "LANE_C_VISION" }
      if (idx < 0) return
      val prev = step.decisions[idx]
      step.decisions[idx] = prev.copy(
        rawOutput = sanitize(rawOutput.replace('\n', ';'), 180),
        firstLineMs = if (firstLineMs > 0.0) firstLineMs.roundToInt() else prev.firstLineMs,
        inferMs = if (inferMs > 0.0) inferMs.roundToInt() else prev.inferMs,
      )
    }
    notifyChanged()
  }

  /** Stage 3 (ACTIONED): Record every concrete action attempted or skipped, plus resolved element/target & UI diff. */
  fun recordAction(
    command: String,
    resolvedElement: DiveElement? = null,
    status: String,
    actionMs: Double = 0.0,
    settleMs: Double = 0.0,
    uiDiff: String = "",
    targetDetail: String = "",
  ) {
    val targetSummary = when {
      resolvedElement != null -> {
        val lbl = sanitize(resolvedElement.label.ifBlank { resolvedElement.kind }, 34)
        val idPart = if (resolvedElement.identifier.isNotBlank()) " id=${sanitize(resolvedElement.identifier, 24)}" else ""
        "#${resolvedElement.index} \"$lbl\" [${resolvedElement.kind}$idPart @${resolvedElement.cx},${resolvedElement.cy}]"
      }
      targetDetail.isNotBlank() -> sanitize(targetDetail, 72)
      else -> "-"
    }
    var logPrefix = ""
    var seqNum = 0
    synchronized(lock) {
      val step = activeStep ?: return
      seqNum = step.actions.size + 1
      step.actions.add(
        ActionTrace(
          seq = seqNum,
          command = sanitize(command, 100),
          resolvedTarget = targetSummary,
          status = status,
          actionMs = actionMs.roundToInt().coerceAtLeast(0),
          settleMs = settleMs.roundToInt().coerceAtLeast(0),
          uiDiff = sanitize(uiDiff, 120),
        ),
      )
      logPrefix = "UTT#${step.utteranceId}[${step.stepIndex}/${step.totalSteps}]"
    }
    safeLogInfo(
      "$logPrefix ACTION#$seqNum cmd=\"${sanitize(command, 80)}\" target=$targetSummary status=$status" +
        (if (uiDiff.isNotEmpty()) " diff=($uiDiff)" else "")
    )
    notifyChanged()
  }

  /** Append post-settle UI transition telemetry onto the latest action(s) in the active step. */
  fun annotateLatestActionDiff(uiDiff: String, settleMs: Double = 0.0) {
    synchronized(lock) {
      val step = activeStep ?: return
      val lastIdx = step.actions.lastIndex
      if (lastIdx < 0) return
      val prev = step.actions[lastIdx]
      step.actions[lastIdx] = prev.copy(
        settleMs = if (settleMs > 0.0) settleMs.roundToInt() else prev.settleMs,
        uiDiff = if (prev.uiDiff.isEmpty()) sanitize(uiDiff, 120) else "${prev.uiDiff}; ${sanitize(uiDiff, 80)}",
      )
    }
    notifyChanged()
  }

  /** Capture exact AccessibilityEvent diagnostic whenever `UserInterventionDetector` triggers a takeover stop. */
  fun recordTakeoverEvent(
    reason: String,
    eventType: Int,
    eventPkg: String?,
    sinceGestureMs: Long,
    sinceClickMs: Long,
    sinceTypeMs: Long,
    ownActionDepth: Int,
  ) {
    val eventName = when (eventType) {
      UserInterventionDetector.EVENT_TOUCH_START -> "TOUCH_START"
      UserInterventionDetector.EVENT_VIEW_CLICKED -> "VIEW_CLICKED"
      UserInterventionDetector.EVENT_VIEW_TEXT_CHANGED -> "VIEW_TEXT_CHANGED"
      else -> "EVENT_$eventType"
    }
    val diag = "$reason [event=$eventName pkg=${eventPkg ?: "?"} " +
      "sinceTouch=${sinceGestureMs}ms sinceClick=${sinceClickMs}ms sinceType=${sinceTypeMs}ms ownDepth=$ownActionDepth]"
    synchronized(lock) {
      lastTakeoverDiagnostic = diag
      activeStep?.let { step ->
        step.why = diag
      }
    }
    safeLogInfo("TAKEOVER $diag")
    notifyChanged()
  }

  /** Stage 4 (OUTCOME): Finalize a step with its terminal status, root-cause explanation, and 6-clock breakdown. */
  fun finishStep(
    stepUid: Long,
    outcomeStatus: String,
    why: String,
    clocksSummary: String = "",
  ) {
    var persistUtt: UtteranceRecord? = null
    var logLine = ""
    synchronized(lock) {
      val step = findStepLocked(stepUid) ?: activeStep ?: return
      step.finishedAtElapsed = clockElapsedMs()
      step.status = outcomeStatus
      if (step.why.isEmpty() || !step.why.contains("event=")) {
        val withTakeover = if (outcomeStatus.contains("TAKEOVER") && lastTakeoverDiagnostic.isNotEmpty()) {
          lastTakeoverDiagnostic
        } else {
          why
        }
        step.why = sanitize(withTakeover, 200)
      }
      if (clocksSummary.isNotBlank()) {
        step.clocksSummary = sanitize(clocksSummary, 140)
      }
      if (activeStep?.stepUid == step.stepUid) {
        activeStep = null
      }
      val utt = findUtteranceLocked(step.utteranceId)
      if (utt != null) {
        val allDone = utt.steps.all { it.status != "QUEUED" && it.status != "RUNNING" }
        if (allDone) {
          val okCount = utt.steps.count { it.status == "COMPLETED" }
          val allOk = okCount == utt.steps.size && utt.steps.isNotEmpty()
          utt.finishedAtElapsed = step.finishedAtElapsed
          utt.finalVerdict = if (allOk) "COMPLETED" else outcomeStatus
          utt.finalSummary = if (allOk) {
            "$okCount/${utt.steps.size} step(s) completed (${(utt.finishedAtElapsed - utt.startedAtElapsed).coerceAtLeast(0L)}ms)"
          } else {
            "$okCount/${utt.steps.size} completed · halted at [${step.stepIndex}/${step.totalSteps}]: ${step.why}"
          }
          persistUtt = utt
        }
      }
      logLine = "UTT#${step.utteranceId}[${step.stepIndex}/${step.totalSteps}] OUTCOME status=$outcomeStatus why=\"${step.why}\" ${step.clocksSummary}"
    }
    if (logLine.isNotEmpty()) safeLogInfo(logLine)
    persistUtt?.let { persistUtteranceAsync(it) }
    notifyChanged()
  }

  /** Mark queued steps that were flushed because an upstream step failed or `stopAll()` was called. */
  fun markFlushedSteps(stepUids: List<Long>, status: String, why: String) {
    if (stepUids.isEmpty()) return
    val toPersist = LinkedHashSet<UtteranceRecord>()
    synchronized(lock) {
      val now = clockElapsedMs()
      for (uid in stepUids) {
        val step = findStepLocked(uid) ?: continue
        if (step.status == "QUEUED" || step.status == "RUNNING") {
          step.finishedAtElapsed = now
          step.status = status
          step.why = sanitize(why, 180)
          findUtteranceLocked(step.utteranceId)?.let { utt ->
            if (utt.steps.all { it.status != "QUEUED" && it.status != "RUNNING" }) {
              val okCount = utt.steps.count { it.status == "COMPLETED" }
              utt.finishedAtElapsed = now
              utt.finalVerdict = status
              utt.finalSummary = "$okCount/${utt.steps.size} completed · ${step.why}"
              toPersist.add(utt)
            }
          }
        }
      }
    }
    for (utt in toPersist) {
      persistUtteranceAsync(utt)
    }
    notifyChanged()
  }

  /** Format the human-readable 4-stage debug inspector dump for `MainActivity` and clipboard export. */
  fun formatInspectorReport(maxUtterances: Int = 8): String {
    val snapshot: List<UtteranceRecord> = synchronized(lock) {
      if (utterances.isEmpty()) return "No lifecycle traces recorded yet.\nSpeak or run a command to inspect:\n1. HEARD -> 2. INTERPRETED -> 3. ACTIONED -> 4. OUTCOME"
      utterances.toList().takeLast(maxUtterances).asReversed()
    }
    val timeFmt = SimpleDateFormat("HH:mm:ss.SSS", Locale.US)
    val sb = StringBuilder(snapshot.size * 512)
    for ((idx, utt) in snapshot.withIndex()) {
      if (idx > 0) sb.append("\n\n")
      val ts = try { timeFmt.format(Date(utt.wallTimeMs)) } catch (_: Throwable) { utt.wallTimeMs.toString() }
      val durMs = (utt.finishedAtElapsed - utt.startedAtElapsed).coerceAtLeast(0L)
      val badge = when {
        utt.finalVerdict == "COMPLETED" -> "OK"
        utt.finalVerdict.startsWith("RUNNING") -> "RUN"
        utt.finalVerdict.startsWith("IGNORED") -> "IGN"
        else -> "FAIL"
      }
      sb.append("== UTT #").append(utt.id)
        .append(" [").append(badge).append(": ").append(utt.finalVerdict).append("] ")
        .append(ts).append(" (").append(durMs).append("ms) ==\n")

      // 1. HEARD
      sb.append("1. HEARD       [").append(utt.source).append("] \"")
        .append(utt.chosenRaw).append("\"")
      if (utt.candidates.size > 1) {
        sb.append(" (alts: ").append(utt.candidates.drop(1).joinToString(" | ") { "\"$it\"" }).append(")")
      }
      sb.append("\n               gate: wake=").append(utt.wakeMatched)
      if (utt.wakeMatched) sb.append("(").append(utt.wakeScorePct).append("%)")
      sb.append(" chain=").append(if (utt.chainOpen) "open(${utt.chainRemainingMs / 1000}s)" else "closed")
      if (utt.pauseMs > 0L) sb.append(" pause=").append(utt.pauseMs).append("ms")
      if (utt.routeReason.isNotEmpty()) sb.append(" · ").append(utt.routeReason)
      if (utt.supersedeInfo.isNotEmpty()) sb.append(" · ").append(utt.supersedeInfo)
      if (utt.preemptedInfo.isNotEmpty()) sb.append(" · ").append(utt.preemptedInfo)
      sb.append('\n')

      if (utt.steps.isEmpty()) {
        sb.append("2. INTERPRETED (not dispatched)\n")
        sb.append("3. ACTIONED    (none)\n")
        sb.append("4. OUTCOME     ").append(utt.finalVerdict)
        if (utt.finalSummary.isNotEmpty()) sb.append(" — ").append(utt.finalSummary)
        continue
      }

      // 2. INTERPRETED
      sb.append("2. INTERPRETED ")
      if (utt.splitSteps.size > 1) {
        sb.append("Split -> ").append(utt.splitSteps.size).append(" steps: ")
        sb.append(utt.splitSteps.mapIndexed { i, s -> "[${i + 1}/${utt.splitSteps.size}] \"$s\"" }.joinToString(" -> "))
      } else {
        sb.append("1 atomic step: \"").append(utt.steps.first().rawStep).append("\"")
      }
      sb.append('\n')
      for (step in utt.steps) {
        val prefix = "   [${step.stepIndex}/${step.totalSteps}] "
        if (step.initialScreenSummary.isNotEmpty()) {
          sb.append(prefix).append("screen: ").append(step.initialScreenSummary).append('\n')
        }
        if (step.goalsSummary.isNotEmpty()) {
          sb.append(prefix).append("goals:  ").append(step.goalsSummary)
          if (step.isCorrectionMerge) sb.append(" (merged correction)")
          sb.append('\n')
        }
        if (step.decisions.isEmpty()) {
          sb.append(prefix).append("route:  (").append(step.status.lowercase()).append(")\n")
        } else {
          for (d in step.decisions) {
            sb.append(prefix).append(d.tier)
            if (d.callIndex > 0) sb.append("#").append(d.callIndex)
            sb.append(": ").append(d.detail)
            if (d.inferMs > 0) sb.append(" [1st=").append(d.firstLineMs).append("ms, tot=").append(d.inferMs).append("ms]")
            if (d.rawOutput.isNotEmpty()) sb.append(" => `").append(d.rawOutput).append("`")
            sb.append('\n')
          }
        }
      }

      // 3. ACTIONED
      sb.append("3. ACTIONED\n")
      var anyActions = false
      for (step in utt.steps) {
        for (a in step.actions) {
          anyActions = true
          sb.append("   [").append(step.stepIndex).append('/').append(step.totalSteps)
            .append(" #").append(a.seq).append("] ")
            .append(a.command).append(" -> ").append(a.status)
          if (a.resolvedTarget != "-") sb.append(" on ").append(a.resolvedTarget)
          if (a.actionMs > 0 || a.settleMs > 0) {
            sb.append(" (act=").append(a.actionMs).append("ms, set=").append(a.settleMs).append("ms)")
          }
          if (a.uiDiff.isNotEmpty()) sb.append(" {").append(a.uiDiff).append("}")
          sb.append('\n')
        }
      }
      if (!anyActions) {
        sb.append("   (zero OS/UI actions executed)\n")
      }

      // 4. OUTCOME
      sb.append("4. OUTCOME     ").append(utt.finalVerdict).append(" — ").append(utt.finalSummary)
      for (step in utt.steps) {
        if (step.why.isNotEmpty() || step.clocksSummary.isNotEmpty()) {
          sb.append("\n   [").append(step.stepIndex).append('/').append(step.totalSteps).append("] ")
            .append(step.status)
          if (step.why.isNotEmpty()) sb.append(": ").append(step.why)
          if (step.clocksSummary.isNotEmpty()) sb.append(" | ").append(step.clocksSummary)
        }
      }
    }
    return sb.toString()
  }

  /** Serialize one `UtteranceRecord` to a single pure-Kotlin JSONL row (zero `org.json` dependency). */
  internal fun toJsonLine(utt: UtteranceRecord): String = buildString(640) {
    append('{')
    append("\"utt_id\":").append(utt.id).append(',')
    append("\"ts\":").append(utt.wallTimeMs).append(',')
    append("\"dur_ms\":").append((utt.finishedAtElapsed - utt.startedAtElapsed).coerceAtLeast(0L)).append(',')
    append("\"source\":\"").append(jsonEsc(utt.source)).append("\",")
    append("\"heard\":\"").append(jsonEsc(utt.chosenRaw)).append("\",")
    append("\"candidates\":[")
    utt.candidates.forEachIndexed { i, c ->
      if (i > 0) append(',')
      append('"').append(jsonEsc(c)).append('"')
    }
    append("],")
    append("\"wake\":").append(utt.wakeMatched).append(',')
    append("\"wake_score\":").append(utt.wakeScorePct).append(',')
    append("\"chain_open\":").append(utt.chainOpen).append(',')
    append("\"chain_rem_ms\":").append(utt.chainRemainingMs).append(',')
    append("\"pause_ms\":").append(utt.pauseMs).append(',')
    append("\"route_outcome\":\"").append(jsonEsc(utt.routeOutcome)).append("\",")
    append("\"route_reason\":\"").append(jsonEsc(utt.routeReason)).append("\",")
    append("\"verdict\":\"").append(jsonEsc(utt.finalVerdict)).append("\",")
    append("\"summary\":\"").append(jsonEsc(utt.finalSummary)).append("\",")
    append("\"split_steps\":[")
    utt.splitSteps.forEachIndexed { i, s ->
      if (i > 0) append(',')
      append('"').append(jsonEsc(s)).append('"')
    }
    append("],")
    append("\"steps\":[")
    utt.steps.forEachIndexed { si, step ->
      if (si > 0) append(',')
      append('{')
      append("\"idx\":").append(step.stepIndex).append(',')
      append("\"total\":").append(step.totalSteps).append(',')
      append("\"raw\":\"").append(jsonEsc(step.rawStep)).append("\",")
      append("\"effective\":\"").append(jsonEsc(step.effectiveInstruction)).append("\",")
      append("\"q_wait_ms\":").append(step.queueWaitMs).append(',')
      append("\"screen\":\"").append(jsonEsc(step.initialScreenSummary)).append("\",")
      append("\"goals\":\"").append(jsonEsc(step.goalsSummary)).append("\",")
      append("\"status\":\"").append(jsonEsc(step.status)).append("\",")
      append("\"why\":\"").append(jsonEsc(step.why)).append("\",")
      append("\"clocks\":\"").append(jsonEsc(step.clocksSummary)).append("\",")
      append("\"decisions\":[")
      step.decisions.forEachIndexed { di, d ->
        if (di > 0) append(',')
        append('{')
        append("\"call\":").append(d.callIndex).append(',')
        append("\"tier\":\"").append(jsonEsc(d.tier)).append("\",")
        append("\"detail\":\"").append(jsonEsc(d.detail)).append("\",")
        append("\"raw_out\":\"").append(jsonEsc(d.rawOutput)).append("\",")
        append("\"first_ms\":").append(d.firstLineMs).append(',')
        append("\"infer_ms\":").append(d.inferMs)
        append('}')
      }
      append("],\"actions\":[")
      step.actions.forEachIndexed { ai, a ->
        if (ai > 0) append(',')
        append('{')
        append("\"seq\":").append(a.seq).append(',')
        append("\"cmd\":\"").append(jsonEsc(a.command)).append("\",")
        append("\"target\":\"").append(jsonEsc(a.resolvedTarget)).append("\",")
        append("\"status\":\"").append(jsonEsc(a.status)).append("\",")
        append("\"act_ms\":").append(a.actionMs).append(',')
        append("\"settle_ms\":").append(a.settleMs).append(',')
        append("\"diff\":\"").append(jsonEsc(a.uiDiff)).append('"')
        append('}')
      }
      append("]}")
    }
    append("]}")
  }

  private fun persistUtteranceAsync(utt: UtteranceRecord) {
    val line = synchronized(lock) { toJsonLine(utt) }
    CoreScheduler.submitBackgroundIo {
      val ctx = appContext ?: return@submitBackgroundIo
      try {
        persistLineToFile(File(ctx.filesDir, FILE_NAME), line)
      } catch (_: Throwable) {}
    }
  }

  internal fun persistLineToFile(file: File, line: String, forceCompact: Boolean = false) {
    synchronized(fileLock) {
      file.parentFile?.mkdirs()
      val n = diskAppendCount.incrementAndGet()
      if (!forceCompact && n % COMPACT_INTERVAL != 0L) {
        FileOutputStream(file, true).use { fos ->
          fos.write((line + "\n").toByteArray(Charsets.UTF_8))
        }
      } else {
        val prev = if (file.exists()) file.readLines() else emptyList()
        val kept = (prev + line).filter { it.isNotBlank() }.takeLast(MAX_DISK_LINES)
        file.writeText(kept.joinToString("\n", postfix = "\n"))
      }
    }
  }

  private fun findUtteranceLocked(id: Long): UtteranceRecord? {
    for (i in utterances.size - 1 downTo 0) {
      val u = utterances[i]
      if (u.id == id) return u
    }
    return null
  }

  private fun findStepLocked(stepUid: Long): StepRecord? {
    if (stepUid <= 0L) return null
    for (i in utterances.size - 1 downTo 0) {
      val u = utterances[i]
      for (s in u.steps) {
        if (s.stepUid == stepUid) return s
      }
    }
    return null
  }

  private fun sanitize(raw: String, maxLen: Int): String {
    if (raw.isEmpty()) return ""
    val single = raw.replace('\r', ' ').replace('\n', ' ').trim()
    return if (single.length <= maxLen) single else single.take(maxLen - 1) + "\u2026"
  }

  private fun jsonEsc(s: String): String {
    if (s.isEmpty()) return ""
    val sb = StringBuilder(s.length + 8)
    for (ch in s) {
      when (ch) {
        '"' -> sb.append("\\\"")
        '\\' -> sb.append("\\\\")
        '\n' -> sb.append("\\n")
        '\r' -> sb.append("\\r")
        '\t' -> sb.append("\\t")
        else -> if (ch.code < 0x20) sb.append(' ') else sb.append(ch)
      }
    }
    return sb.toString()
  }

  private fun safeLogInfo(msg: String) {
    try {
      Log.i(TAG, msg)
    } catch (_: Throwable) {
      // Pure JVM JUnit tests without Android Looper/Log mocks ignore android.util.Log stubs safely.
    }
  }
}
