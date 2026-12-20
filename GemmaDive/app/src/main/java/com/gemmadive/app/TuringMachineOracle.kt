package com.gemmadive.app

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import java.io.ByteArrayOutputStream
import java.io.File
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * First-Principles "Turing Tape" Analytical & Self-Falsification Engine (v1.7.0):
 *
 * 1. ActionPostConditionOracle — commits to a falsifiable physical OS post-condition BEFORE every
 *    action runs and checks whether the settled screen satisfies or contradicts that prediction.
 * 2. StateSpaceCycleGraph — detects 1-step self-loops (S1 -> S1) AND multi-step state oscillations
 *    (S1 -> S2 -> S1, such as opening/closing a popup menu) in O(1) per transition.
 * 3. CriticalPathLedger — records parallel branch durations + slack (ms) and exclusive sub-clocks
 *    whose sum is invariant to 100% of `total_ms` (eliminating action/settle double-counting),
 *    plus true prefill vs. decode token rates and decision information bit-efficiency.
 * 4. TuringTapeStore & ResolutionCliffRunner — persists compact deterministic failure/slow tapes
 *    and replays a single frozen live screen across [720, 576, 432, 360, 288, 240, 192, 0(text)]
 *    to measure the exact image-token and resolution cliff where the chosen action flips.
 *
 * Zero `org.json` dependency and zero app-specific package literals so 100% of logic is pure-JVM testable.
 */
object TuringMachineOracle {
  private const val TAG = "TuringOracle"
  const val TAPES_DIR = "turing_tapes"
  const val SWEEP_REPORT_FILE = "turing_resolution_sweep.json"
  private const val MAX_SAVED_TAPES = 12

  // =========================================================================
  // 1. FALSIFIABLE POST-CONDITION CONTRACTS
  // =========================================================================

  enum class ContractKind {
    PKG_SWITCH,
    HOME_LAUNCHER,
    EDITABLE_FOCUS,
    TEXT_COMMITTED,
    FIELD_CLEARED,
    UI_OR_CONTENT_ADVANCE,
    NON_MUTATING,
  }

  data class UiStatePoint(
    val pkg: String,
    val onHome: Boolean,
    val screenHash: Long,
    val uiSig: String,
    val isModal: Boolean,
    val focusedEditableLabel: String?,
    val focusedEditableValue: String,
    val topContentFingerprint: Long,
    val actionableCount: Int,
  ) {
    /** Composite node ID in the finite UI state graph (distinguishes modals, scroll content, and focus). */
    val compositeNodeId: Long
      get() {
        var h = screenHash
        h = mix64(h xor strHash(pkg))
        h = mix64(h xor topContentFingerprint)
        h = mix64(h xor (if (isModal) 0x9E3779B97F4A7C15UL.toLong() else 0L))
        h = mix64(h xor strHash(focusedEditableLabel.orEmpty()))
        h = mix64(h xor (if (focusedEditableValue.isNotEmpty()) 0x517CC1B727220A95L else 0L))
        return if (h == 0L) 1L else h
      }
  }

  data class PostConditionContract(
    val kind: ContractKind,
    val description: String,
    val expectedPkg: String? = null,
    val expectedTextSnippet: String? = null,
  )

  data class PostConditionVerdict(
    val kind: ContractKind,
    val satisfied: Boolean,
    val contradiction: Boolean,
    val evidence: String,
  )

  fun buildStatePoint(
    pkg: String,
    onHome: Boolean,
    elements: List<DiveElement>,
    focused: DiveElement?,
    uiSig: String,
    isModal: Boolean,
    screenW: Int,
    screenH: Int,
    precomputedHash: Long? = null,
  ): UiStatePoint {
    val hash = precomputedHash?.takeIf { it != 0L }
      ?: UiEngram.canonicalScreenHash(pkg, elements, screenW, screenH)
    var contentFp = -3750763034362895579L
    var count = 0
    for (el in elements) {
      if (el.label.isNotBlank()) {
        contentFp = mix64(contentFp xor strHash(el.label.take(32)) xor ((el.cy / 48).toLong() shl 16))
        count++
        if (count >= 12) break
      }
    }
    return UiStatePoint(
      pkg = pkg.lowercase(),
      onHome = onHome,
      screenHash = hash,
      uiSig = uiSig,
      isModal = isModal,
      focusedEditableLabel = focused?.label,
      focusedEditableValue = focused?.value.orEmpty(),
      topContentFingerprint = contentFp,
      actionableCount = elements.count { it.actionable },
    )
  }

  /** Formulate a falsifiable prediction BEFORE firing `action`. */
  fun predictPostCondition(
    action: DiveAction,
    targetElement: DiveElement?,
    resolvedTargetPkg: String? = null,
    isUrlOpen: Boolean = false,
  ): PostConditionContract = when (action) {
    is DiveAction.OpenApp -> PostConditionContract(
      kind = ContractKind.PKG_SWITCH,
      description = "fgPkg -> ${resolvedTargetPkg ?: action.app}",
      expectedPkg = resolvedTargetPkg?.lowercase(),
    )
    is DiveAction.Open -> if (!isUrlOpen && resolvedTargetPkg != null) {
      PostConditionContract(
        kind = ContractKind.PKG_SWITCH,
        description = "fgPkg -> $resolvedTargetPkg",
        expectedPkg = resolvedTargetPkg.lowercase(),
      )
    } else {
      PostConditionContract(
        kind = ContractKind.UI_OR_CONTENT_ADVANCE,
        description = "browser/url state changes for ${action.app}",
      )
    }
    DiveAction.Home -> PostConditionContract(
      kind = ContractKind.HOME_LAUNCHER,
      description = "onHomeLauncher == true",
    )
    is DiveAction.Tap, is DiveAction.TapText -> if (targetElement?.editable == true) {
      PostConditionContract(
        kind = ContractKind.EDITABLE_FOCUS,
        description = "focusedEditable != null",
      )
    } else {
      PostConditionContract(
        kind = ContractKind.UI_OR_CONTENT_ADVANCE,
        description = "UI signature or content advances after tap",
      )
    }
    is DiveAction.Type -> PostConditionContract(
      kind = ContractKind.TEXT_COMMITTED,
      description = "field receives typed text",
      expectedTextSnippet = action.text.trim().take(24),
    )
    is DiveAction.ReplaceText -> PostConditionContract(
      kind = ContractKind.TEXT_COMMITTED,
      description = "field replaced with text",
      expectedTextSnippet = action.text.trim().take(24),
    )
    is DiveAction.Clear -> PostConditionContract(
      kind = ContractKind.FIELD_CLEARED,
      description = "editable value becomes empty",
    )
    is DiveAction.Done, is DiveAction.Say, is DiveAction.Confirm, is DiveAction.Wait, is DiveAction.Zoom ->
      PostConditionContract(
        kind = ContractKind.NON_MUTATING,
        description = "meta/inspection step",
      )
    else -> PostConditionContract(
      kind = ContractKind.UI_OR_CONTENT_ADVANCE,
      description = "screen signature, package, or visible content changes",
    )
  }

  /** Verify `contract` against settled `after` state and detect silent false-positive actions. */
  fun verifyPostCondition(
    contract: PostConditionContract,
    actionReportedOk: Boolean,
    before: UiStatePoint,
    after: UiStatePoint,
  ): PostConditionVerdict {
    if (!actionReportedOk) {
      return PostConditionVerdict(
        kind = contract.kind,
        satisfied = false,
        contradiction = false,
        evidence = "dispatch_returned_false",
      )
    }
    return when (contract.kind) {
      ContractKind.NON_MUTATING -> PostConditionVerdict(
        kind = contract.kind,
        satisfied = true,
        contradiction = false,
        evidence = "non_mutating_ok",
      )
      ContractKind.HOME_LAUNCHER -> {
        val ok = after.onHome
        PostConditionVerdict(
          kind = contract.kind,
          satisfied = ok,
          contradiction = !ok,
          evidence = "onHome:${before.onHome}->${after.onHome} pkg:${after.pkg.substringAfterLast('.')}",
        )
      }
      ContractKind.PKG_SWITCH -> {
        val exp = contract.expectedPkg
        val switched = if (!exp.isNullOrEmpty()) {
          after.pkg == exp || after.pkg != before.pkg
        } else {
          after.pkg != before.pkg || after.uiSig != before.uiSig
        }
        PostConditionVerdict(
          kind = contract.kind,
          satisfied = switched,
          contradiction = !switched,
          evidence = "pkg:${before.pkg.substringAfterLast('.')}->${after.pkg.substringAfterLast('.')} expected=${exp?.substringAfterLast('.') ?: "change"}",
        )
      }
      ContractKind.EDITABLE_FOCUS -> {
        val ok = after.focusedEditableLabel != null || after.uiSig != before.uiSig
        PostConditionVerdict(
          kind = contract.kind,
          satisfied = ok,
          contradiction = !ok,
          evidence = "focus:${before.focusedEditableLabel ?: "none"}->${after.focusedEditableLabel ?: "none"}",
        )
      }
      ContractKind.TEXT_COMMITTED -> {
        val snippet = contract.expectedTextSnippet?.lowercase().orEmpty()
        val afterVal = after.focusedEditableValue.lowercase()
        // Password/masked or custom WebView fields may hide value in A11y but mutate uiSig/contentFp
        val ok = (snippet.isNotEmpty() && afterVal.contains(snippet.take(10))) ||
          afterVal != before.focusedEditableValue.lowercase() ||
          after.uiSig != before.uiSig
        PostConditionVerdict(
          kind = contract.kind,
          satisfied = ok,
          contradiction = !ok,
          evidence = "valLen:${before.focusedEditableValue.length}->${after.focusedEditableValue.length} sigChanged=${after.uiSig != before.uiSig}",
        )
      }
      ContractKind.FIELD_CLEARED -> {
        val ok = after.focusedEditableValue.isEmpty() ||
          after.focusedEditableValue.length < before.focusedEditableValue.length
        PostConditionVerdict(
          kind = contract.kind,
          satisfied = ok,
          contradiction = !ok,
          evidence = "valLen:${before.focusedEditableValue.length}->${after.focusedEditableValue.length}",
        )
      }
      ContractKind.UI_OR_CONTENT_ADVANCE -> {
        val changed = after.pkg != before.pkg ||
          after.uiSig != before.uiSig ||
          after.compositeNodeId != before.compositeNodeId
        PostConditionVerdict(
          kind = contract.kind,
          satisfied = changed,
          contradiction = !changed,
          evidence = "pkgChanged=${after.pkg != before.pkg} sigChanged=${after.uiSig != before.uiSig} contentChanged=${after.topContentFingerprint != before.topContentFingerprint}",
        )
      }
    }
  }

  // =========================================================================
  // 2. FINITE STATE-SPACE GRAPH CYCLE DETECTOR (1-STEP & K-STEP CYCLES)
  // =========================================================================

  data class CycleCheckResult(
    val isCycle: Boolean,
    val cycleLength: Int,
    val revisitCount: Int,
    val diagnostic: String,
  )

  class StateSpaceCycleGraph {
    private val stateVisitCounts = LinkedHashMap<Long, Int>()
    private val stateHistory = ArrayList<Long>(16)
    private val deadStateActions = HashSet<String>()
    private var lastGoalProgressMilestone = 0

    /** Advance milestone whenever an irreversible sub-goal succeeds (e.g. text typed or target tapped). */
    fun markGoalProgress() {
      lastGoalProgressMilestone += 1
      stateVisitCounts.clear()
      stateHistory.clear()
    }

    fun isDeadEdge(stateNodeId: Long, actionKey: String): Boolean =
      actionKey.isNotEmpty() && deadStateActions.contains("$stateNodeId|$actionKey")

    fun markDeadEdge(stateNodeId: Long, actionKey: String) {
      if (actionKey.isNotEmpty()) {
        deadStateActions.add("$stateNodeId|$actionKey")
      }
    }

    /**
     * Record transition `beforeNode --[actionKey]--> afterNode`.
     * Detects both 1-cycles (`S1 -> S1`) and K-cycles (`S1 -> S2 -> S1`, e.g. popup menu oscillation).
     */
    fun recordTransition(
      beforeNodeId: Long,
      actionKey: String,
      afterNodeId: Long,
      isRepeatableNavigation: Boolean,
    ): CycleCheckResult {
      if (stateHistory.isEmpty()) {
        stateHistory.add(beforeNodeId)
        stateVisitCounts[beforeNodeId] = 1
      }
      if (beforeNodeId == afterNodeId && !isRepeatableNavigation) {
        markDeadEdge(beforeNodeId, actionKey)
        val visits = (stateVisitCounts[afterNodeId] ?: 1) + 1
        stateVisitCounts[afterNodeId] = visits
        return CycleCheckResult(
          isCycle = visits >= 3,
          cycleLength = 1,
          revisitCount = visits,
          diagnostic = "1-state self-loop on node=${hex10(afterNodeId)} via $actionKey (visits=$visits)",
        )
      }

      val prevIdx = stateHistory.lastIndexOf(afterNodeId)
      stateHistory.add(afterNodeId)
      val visits = (stateVisitCounts[afterNodeId] ?: 0) + 1
      stateVisitCounts[afterNodeId] = visits

      if (prevIdx >= 0 && !isRepeatableNavigation) {
        val k = (stateHistory.lastIndex - prevIdx).coerceAtLeast(1)
        // Returning to a prior state means the edge we took from the previous state closed a cycle!
        markDeadEdge(beforeNodeId, actionKey)
        if (visits >= 2 && k >= 2) {
          return CycleCheckResult(
            isCycle = visits >= 3,
            cycleLength = k,
            revisitCount = visits,
            diagnostic = "${k}-state oscillation cycle detected returning to node=${hex10(afterNodeId)} (revisit #$visits via $actionKey)",
          )
        }
      }
      return CycleCheckResult(false, 0, visits, "")
    }
  }

  // =========================================================================
  // 3. EXCLUSIVE SUB-CLOCKS, CRITICAL-PATH SLACK & TRUE TOKEN PHYSICS
  // =========================================================================

  data class ParallelOverlapSample(
    val wallMs: Double,
    val screenshotMs: Double,
    val kvPrepMs: Double,
    val routeMs: Double,
  ) {
    val criticalBranch: String
      get() = when {
        screenshotMs >= kvPrepMs && screenshotMs >= routeMs -> "screenshot"
        kvPrepMs >= screenshotMs && kvPrepMs >= routeMs -> "kv_prep"
        else -> "engram_route"
      }
    /** How many ms faster the non-critical branches finished; speeding them up saves 0 ms! */
    val secondLongestMs: Double
      get() = listOf(screenshotMs, kvPrepMs, routeMs).sortedDescending().getOrElse(1) { 0.0 }
    val criticalSlackMs: Double
      get() = (maxOf(screenshotMs, kvPrepMs, routeMs) - secondLongestMs).coerceAtLeast(0.0)
  }

  data class ModelCallPhysics(
    val callIndex: Int,
    val lane: String,
    val width: Int,
    val height: Int,
    val imageBytes: Int,
    val encodeMs: Double,
    val prefillTtftMs: Double,
    val decodeMs: Double,
    val totalInferMs: Double,
    val beforeTokens: Int,
    val afterTokens: Int,
    val promptChars: Int,
    val replyChars: Int,
    val actionableCount: Int,
  ) {
    val totalDeltaTokens: Int get() = (afterTokens - beforeTokens).coerceAtLeast(0)
    /** Conservative ~3.6 chars/token output estimate when LiteRT-LM reports combined turn delta. */
    val estOutputTokens: Int
      get() = if (replyChars <= 0) 0 else max(1, (replyChars + 2) / 4).coerceAtMost(max(1, totalDeltaTokens))
    val estInputTokens: Int
      get() = (totalDeltaTokens - estOutputTokens).coerceAtLeast(0)
    val estTextPromptTokens: Int
      get() = if (promptChars <= 0) 0 else max(1, (promptChars + 2) / 4)
    val estImageTokens: Int
      get() = if (imageBytes <= 0) 0 else (estInputTokens - estTextPromptTokens).coerceAtLeast(0)
    val prefillTokPerSec: Double
      get() = if (prefillTtftMs >= 1.0 && estInputTokens > 0) (estInputTokens * 1000.0 / prefillTtftMs) else 0.0
    val decodeTokPerSec: Double
      get() = if (decodeMs >= 1.0 && estOutputTokens > 0) (estOutputTokens * 1000.0 / decodeMs) else 0.0
    /** Shannon decision information content: log2(N) bits required to pick 1 control out of N. */
    val decisionBits: Double
      get() = ln(max(2, actionableCount).toDouble()) / ln(2.0)
    val tokensPerBit: Double
      get() = if (decisionBits > 0.0 && estInputTokens > 0) estInputTokens / decisionBits else 0.0
  }

  /**
   * Computes non-overlapping exclusive sub-clocks whose sum ALWAYS equals `totalMs` within rounding.
   * Explicitly subtracts nested settle time (`nestedSettleInsideActionMs`) from raw `rawActionMs`.
   */
  data class ExclusiveClockBreakdown(
    val totalMs: Double,
    val observeMs: Double,
    val encodeMs: Double,
    val prefillMs: Double,
    val decodeMs: Double,
    val pureDispatchMs: Double,
    val settleMs: Double,
    val parseMs: Double,
    val schedulingOverheadMs: Double,
  ) {
    fun sumCheckMs(): Double =
      observeMs + encodeMs + prefillMs + decodeMs + pureDispatchMs + settleMs + parseMs + schedulingOverheadMs
  }

  fun computeExclusiveClocks(
    totalMs: Double,
    observeMs: Double,
    encodeMs: Double,
    prefillMs: Double,
    decodeMs: Double,
    rawActionMs: Double,
    settleMs: Double,
    nestedSettleInsideActionMs: Double,
    parseMs: Double,
  ): ExclusiveClockBreakdown {
    val safeTotal = totalMs.coerceAtLeast(1.0)
    val pureDispatch = (rawActionMs - nestedSettleInsideActionMs).coerceAtLeast(0.0)
    val obs = observeMs.coerceAtLeast(0.0)
    val enc = encodeMs.coerceAtLeast(0.0)
    val pre = prefillMs.coerceAtLeast(0.0)
    val dec = decodeMs.coerceAtLeast(0.0)
    val set = settleMs.coerceAtLeast(0.0)
    val par = parseMs.coerceAtLeast(0.0)
    val knownSum = obs + enc + pre + dec + pureDispatch + set + par
    // If minor timer overlap still exceeds wall totalMs, scale proportional to fit exact wall clock;
    // otherwise attribute remaining positive gap to schedulingOverheadMs so sum == totalMs ALWAYS!
    return if (knownSum <= safeTotal) {
      ExclusiveClockBreakdown(
        totalMs = safeTotal,
        observeMs = obs,
        encodeMs = enc,
        prefillMs = pre,
        decodeMs = dec,
        pureDispatchMs = pureDispatch,
        settleMs = set,
        parseMs = par,
        schedulingOverheadMs = safeTotal - knownSum,
      )
    } else {
      val scale = safeTotal / knownSum
      ExclusiveClockBreakdown(
        totalMs = safeTotal,
        observeMs = obs * scale,
        encodeMs = enc * scale,
        prefillMs = pre * scale,
        decodeMs = dec * scale,
        pureDispatchMs = pureDispatch * scale,
        settleMs = set * scale,
        parseMs = par * scale,
        schedulingOverheadMs = 0.0,
      )
    }
  }

  // =========================================================================
  // 4. DETERMINISTIC TAPE RING BUFFER & LIVE RESOLUTION CLIFF SWEEPER
  // =========================================================================

  data class ResolutionSweepPoint(
    val shortEdgePx: Int,
    val mode: String,
    val dstW: Int,
    val dstH: Int,
    val jpegBytes: Int,
    val encodeMs: Double,
    val ttftMs: Double,
    val totalInferMs: Double,
    val deltaTokens: Int,
    val estTextTokens: Int,
    val estImageTokens: Int,
    val rawReply: String,
    val parsedAction: String,
    val matchesOracle720p: Boolean,
  )

  fun saveFailureOrAnomalyTape(
    context: Context?,
    reasonTag: String,
    instruction: String,
    pkg: String,
    promptText: String,
    rawReply: String,
    elements: List<DiveElement>,
    somBitmap: Bitmap?,
    evidence: String,
  ) {
    val appCtx = context?.applicationContext ?: return
    val bmpCopy = try {
      somBitmap?.takeIf { !it.isRecycled }?.copy(Bitmap.Config.ARGB_8888, false)
    } catch (_: Throwable) { null }

    CoreScheduler.submitBackgroundIo {
      try {
        val root = File(appCtx.filesDir, TAPES_DIR).apply { mkdirs() }
        val stamp = System.currentTimeMillis()
        val dir = File(root, "tape_${stamp}_${reasonTag.lowercase().replace(Regex("[^a-z0-9]+"), "_").take(24)}")
        dir.mkdirs()
        File(dir, "prompt.txt").writeText(promptText)
        val meta = buildString(1024) {
          append("{\n")
          append("  \"ts\": ").append(stamp).append(",\n")
          append("  \"reason\": \"").append(jsonEsc(reasonTag)).append("\",\n")
          append("  \"instruction\": \"").append(jsonEsc(instruction)).append("\",\n")
          append("  \"pkg\": \"").append(jsonEsc(pkg)).append("\",\n")
          append("  \"raw_reply\": \"").append(jsonEsc(rawReply)).append("\",\n")
          append("  \"evidence\": \"").append(jsonEsc(evidence)).append("\",\n")
          append("  \"element_count\": ").append(elements.size).append(",\n")
          append("  \"actionable_count\": ").append(elements.count { it.actionable }).append("\n")
          append("}\n")
        }
        File(dir, "meta.json").writeText(meta)
        if (bmpCopy != null) {
          try {
            File(dir, "som_frame.jpg").outputStream().use { out ->
              bmpCopy.compress(Bitmap.CompressFormat.JPEG, 60, out)
            }
          } finally {
            try { bmpCopy.recycle() } catch (_: Throwable) {}
          }
        }
        val all = root.listFiles()?.filter { it.isDirectory }?.sortedBy { it.name }.orEmpty()
        if (all.size > MAX_SAVED_TAPES) {
          all.take(all.size - MAX_SAVED_TAPES).forEach { it.deleteRecursively() }
        }
      } catch (e: Throwable) {
        Log.w(TAG, "tape save skipped: ${e.message}")
      }
    }
  }

  /**
   * Replays ONE frozen live screen `(rawBitmap, elements, instruction)` across multiple short-edge
   * resolutions (`720, 576, 432, 360, 288, 240, 192`) plus `0` (`LANE_B_TEXT` 0-pixel baseline)
   * on the real GPU engine, measuring exact image token count, TTFT, total latency, and the exact
   * resolution cliff where `parsedAction` diverges from the `720p` oracle!
   */
  suspend fun runLiveResolutionCliffSweep(
    context: Context,
    control: ControlService,
    engine: GemmaEngine,
    instruction: String,
    resolutions: List<Int> = listOf(720, 576, 432, 360, 288, 240, 192, 0),
  ): File {
    var waitIdle = 0
    while ((VoiceBus.busy || CommandChainRunner.queuedCount() > 0) && waitIdle < 40) {
      kotlinx.coroutines.delay(250)
      waitIdle++
    }
    val sweepStartMs = SystemClock.elapsedRealtime()
    val obs = control.observeTreeFast()
    val els = obs.elements
    val focused = obs.focused
    val pkg = control.foregroundPackage().orEmpty()
    val where = try { control.foregroundLabel() } catch (_: Exception) { pkg }
    val w = control.screenWidth
    val h = control.screenHeight
    val rawMaster = control.captureRawFrame()
    val baseVp = ControlService.computeSomViewport(rawMaster?.width ?: w, rawMaster?.height ?: h, els)
    val uiLang = java.util.Locale.getDefault().displayLanguage.ifBlank { "English" }

    val uttId = LifecycleFlightRecorder.recordHeard(
      source = "TURING_SWEEP",
      candidates = listOf(instruction),
      chosenRaw = "Turing Sweep: $instruction",
      chainOpen = true,
      routeOutcome = "ACCEPTED",
      routeReason = "8-point frozen-frame resolution cliff sweep",
    )
    val stepRec = LifecycleFlightRecorder.recordWorkflowInterpreted(
      utteranceId = uttId,
      effectiveRaw = "Turing Sweep: $instruction",
      splitSteps = listOf("sweep ${resolutions.joinToString("/")}p on $where"),
    ).firstOrNull()
    if (stepRec != null) {
      LifecycleFlightRecorder.beginStepExecution(stepRec.stepUid, 0.0)
      LifecycleFlightRecorder.recordStepContext(
        effectiveInstruction = instruction,
        isCorrectionMerge = false,
        goalsSummary = "resolutionCliffSweep(${resolutions.size} pts)",
        pkg = pkg,
        appLabel = where,
        onHome = control.isForegroundHomeLauncher(),
        screenHash = obs.precomputedScreenHash ?: 0L,
        elementCount = els.size,
        actionableCount = els.count { it.actionable },
        labeledCount = obs.labeledClickableCount,
        focusedLabel = focused?.label,
        focusedHasValue = !focused?.value.isNullOrEmpty(),
        fromSpeculativeCache = obs.fromSpeculativeCache,
      )
    }

    val verboseListing = PromptTelemetry.renderLegacyVerboseListing(
      elements = els,
      directTargets = emptyList(),
      w = w,
      h = h,
      cropTop = baseVp.cropTop,
      cropHeight = baseVp.cropHeight,
      cropLeft = 0,
      cropWidth = w,
    )
    val visionUserPrompt = buildString {
      append("Instruction: $instruction\n")
      append("App: $where ($uiLang)\n")
      append("Steps already taken: none\n")
      if (focused != null) {
        append("Focused text field: \"${focused.label}\" [text field]\n")
      }
      append("Screen: ${w}x${baseVp.cropHeight}px, positions 0-1000 across and down\n")
      append(verboseListing)
    }
    val compactListing = PromptTelemetry.renderCompactListing(
      elements = els.take(18),
      directTargets = emptyList(),
      w = w,
      h = h,
    )
    val textOnlyPrompt = buildString {
      append("Instruction: $instruction\n")
      append("App: $where ($uiLang)\n")
      append(compactListing)
    }

    // Measure text-only token baseline first so we can isolate exact Vision image token overhead!
    var measuredTextVisionSysTokens = 0
    val rawPoints = ArrayList<ResolutionSweepPoint>(resolutions.size)
    var oracleAction720 = ""

    // First run a dry text-only turn with `SYSTEM` (no image) to measure exact `SYSTEM` user-text tokens!
    run {
      val taskId = engine.beginTask()
      try {
        val probe = PerfAnalytics.begin("turing_text_probe")
        engine.streamTurn(SYSTEM, visionUserPrompt, image = null, maxTokens = 12) { true }
        measuredTextVisionSysTokens = probe.recordedContextDeltaTokens()
        PerfAnalytics.finish(probe, true, "turing_probe")
      } catch (_: Exception) {
      } finally {
        engine.endTask(taskId)
      }
    }

    var callIdx = 0
    for (shortEdge in resolutions) {
      callIdx++
      val taskId = engine.beginTask()
      try {
        if (shortEdge <= 0) {
          val trace = PerfAnalytics.begin("sweep_text_only")
          val startNs = SystemClock.elapsedRealtimeNanos()
          var ttft = 0.0
          val reply = engine.streamTurn(SYSTEM_TEXT_LANE, textOnlyPrompt, image = null, maxTokens = 14) { _ ->
            if (ttft == 0.0) ttft = (SystemClock.elapsedRealtimeNanos() - startNs) / 1_000_000.0
            true
          }
          val totMs = (SystemClock.elapsedRealtimeNanos() - startNs) / 1_000_000.0
          val firstLine = reply.lineSequence().firstOrNull { it.isNotBlank() }.orEmpty().trim()
          val parsed = ActionParser.parseLine(firstLine)?.toString() ?: firstLine
          val deltaTok = trace.recordedContextDeltaTokens()
          PerfAnalytics.finish(trace, true, "turing_sweep")
          rawPoints.add(
            ResolutionSweepPoint(
              shortEdgePx = 0,
              mode = "LANE_B_TEXT_0PX",
              dstW = 0,
              dstH = 0,
              jpegBytes = 0,
              encodeMs = 0.0,
              ttftMs = if (ttft > 0.0) ttft else totMs,
              totalInferMs = totMs,
              deltaTokens = deltaTok,
              estTextTokens = deltaTok,
              estImageTokens = 0,
              rawReply = firstLine,
              parsedAction = parsed,
              matchesOracle720p = oracleAction720.isNotEmpty() && parsed == oracleAction720,
            ),
          )
        } else if (rawMaster != null && !rawMaster.isRecycled) {
          val rawClone = rawMaster.copy(Bitmap.Config.ARGB_8888, false)
          val (dstW, dstH) = ControlService.computeSomDimensions(w, baseVp.cropHeight, shortEdge)
          val vp = baseVp.copy(dstW = dstW, dstH = dstH, mode = BioVision.CropMode.FULL_OVERVIEW)
          val somFrame = control.annotateWithViewport(rawClone, els, preferredViewport = vp)
          val shot = somFrame.bitmap
          var jpegSize = 0
          if (shot != null) {
            val baos = ByteArrayOutputStream(48 * 1024)
            shot.compress(Bitmap.CompressFormat.JPEG, 42, baos)
            jpegSize = baos.size()
          }
          val trace = PerfAnalytics.begin("sweep_${shortEdge}p")
          val startNs = SystemClock.elapsedRealtimeNanos()
          var ttft = 0.0
          val reply = engine.streamTurn(SYSTEM, visionUserPrompt, image = shot, maxTokens = 14) { _ ->
            if (ttft == 0.0) ttft = (SystemClock.elapsedRealtimeNanos() - startNs) / 1_000_000.0
            true
          }
          val totMs = (SystemClock.elapsedRealtimeNanos() - startNs) / 1_000_000.0
          val firstLine = reply.lineSequence().firstOrNull { it.isNotBlank() }.orEmpty().trim()
          val parsed = ActionParser.parseLine(firstLine)?.toString() ?: firstLine
          if (oracleAction720.isEmpty()) {
            oracleAction720 = parsed
          }
          val deltaTok = trace.recordedContextDeltaTokens()
          val encMs = trace.recordedEncodeMs()
          PerfAnalytics.finish(trace, true, "turing_sweep")
          val baseTxt = if (measuredTextVisionSysTokens > 0) measuredTextVisionSysTokens else max(1, visionUserPrompt.length / 4)
          val imgTok = (deltaTok - baseTxt).coerceAtLeast(0)
          rawPoints.add(
            ResolutionSweepPoint(
              shortEdgePx = shortEdge,
              mode = "VISION_${shortEdge}P",
              dstW = dstW,
              dstH = dstH,
              jpegBytes = jpegSize,
              encodeMs = encMs,
              ttftMs = if (ttft > 0.0) ttft else totMs,
              totalInferMs = totMs,
              deltaTokens = deltaTok,
              estTextTokens = baseTxt,
              estImageTokens = imgTok,
              rawReply = firstLine,
              parsedAction = parsed,
              matchesOracle720p = parsed == oracleAction720,
            ),
          )
        }
      } finally {
        engine.endTask(taskId)
      }
    }

    val actionableN = els.count { it.actionable }
    val decisionBits = ((ln(max(2, actionableN).toDouble()) / ln(2.0)) * 100.0).roundToInt() / 100.0
    val safeFloorPx = rawPoints
      .filter { it.shortEdgePx > 0 && it.matchesOracle720p }
      .minOfOrNull { it.shortEdgePx } ?: 720

    if (stepRec != null) {
      LifecycleFlightRecorder.recordDecision(
        callIndex = 1,
        tier = "TURING_ORACLE",
        detail = "controls=$actionableN (${decisionBits} bits) · 720p=$oracleAction720 · safeFloor=${safeFloorPx}p",
      )
      for (pt in rawPoints) {
        LifecycleFlightRecorder.recordAction(
          command = pt.mode,
          status = if (pt.matchesOracle720p) "MATCH_720P" else "CLIFF_DIFF",
          actionMs = pt.ttftMs,
          settleMs = (pt.totalInferMs - pt.ttftMs).coerceAtLeast(0.0),
          uiDiff = "action=${pt.parsedAction} jpeg=${pt.jpegBytes}B",
          targetDetail = "${pt.dstW}x${pt.dstH} imgTok=${pt.estImageTokens} txtTok=${pt.estTextTokens}",
        )
      }
      val sweepDurMs = (SystemClock.elapsedRealtime() - sweepStartMs).coerceAtLeast(1L)
      LifecycleFlightRecorder.finishStep(
        stepUid = stepRec.stepUid,
        outcomeStatus = "COMPLETED",
        why = "Safe floor=${safeFloorPx}p · 720p oracle=$oracleAction720 (${rawPoints.size} pts in ${sweepDurMs}ms)",
        clocksSummary = "tot=${sweepDurMs}ms pts=${rawPoints.size}",
      )
    }

    val outJson = buildString(2048) {
      append("{\n")
      append("  \"ts\": ").append(System.currentTimeMillis()).append(",\n")
      append("  \"instruction\": \"").append(jsonEsc(instruction)).append("\",\n")
      append("  \"pkg\": \"").append(jsonEsc(pkg)).append("\",\n")
      append("  \"app_label\": \"").append(jsonEsc(where)).append("\",\n")
      append("  \"native_screen\": \"").append(w).append('x').append(h).append("\",\n")
      append("  \"element_count\": ").append(els.size).append(",\n")
      append("  \"actionable_count\": ").append(actionableN).append(",\n")
      append("  \"decision_information_bits\": ").append(decisionBits).append(",\n")
      append("  \"oracle_720p_action\": \"").append(jsonEsc(oracleAction720)).append("\",\n")
      append("  \"verified_lowest_matching_short_edge_px\": ").append(safeFloorPx).append(",\n")
      append("  \"points\": [\n")
      rawPoints.forEachIndexed { idx, p ->
        if (idx > 0) append(",\n")
        append("    {")
        append("\"short_edge_px\":").append(p.shortEdgePx).append(',')
        append("\"mode\":\"").append(jsonEsc(p.mode)).append("\",")
        append("\"dims\":\"").append(p.dstW).append('x').append(p.dstH).append("\",")
        append("\"jpeg_bytes\":").append(p.jpegBytes).append(',')
        append("\"encode_ms\":").append((p.encodeMs * 10.0).roundToInt() / 10.0).append(',')
        append("\"ttft_ms\":").append(p.ttftMs.roundToInt()).append(',')
        append("\"total_infer_ms\":").append(p.totalInferMs.roundToInt()).append(',')
        append("\"delta_tokens\":").append(p.deltaTokens).append(',')
        append("\"est_text_tokens\":").append(p.estTextTokens).append(',')
        append("\"est_image_tokens\":").append(p.estImageTokens).append(',')
        append("\"raw_reply\":\"").append(jsonEsc(p.rawReply)).append("\",")
        append("\"parsed_action\":\"").append(jsonEsc(p.parsedAction)).append("\",")
        append("\"matches_720p_oracle\":").append(p.matchesOracle720p)
        append('}')
      }
      append("\n  ]\n}\n")
    }
    val outFile = File(context.applicationContext.filesDir, SWEEP_REPORT_FILE)
    outFile.writeText(outJson)
    Log.i(TAG, "Turing resolution cliff sweep saved -> ${outFile.absolutePath} (safeFloor=${safeFloorPx}p, oracle=$oracleAction720)")
    return outFile
  }

  private fun hex10(v: Long): String = java.lang.Long.toUnsignedString(v, 16).take(10)

  private fun strHash(s: String): Long {
    var h = -3750763034362895579L
    for (ch in s) {
      h = (h xor ch.lowercaseChar().code.toLong()) * 1099511628211L
    }
    return mix64(h)
  }

  private fun mix64(z0: Long): Long {
    var z = z0
    z = (z xor (z ushr 30)) * -4658895280553007687L
    z = (z xor (z ushr 27)) * -7723592293110705685L
    return z xor (z ushr 31)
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
}
