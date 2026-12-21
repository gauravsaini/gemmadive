package com.gemmadive.app

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.AccessibilityServiceInfo
import android.accessibilityservice.GestureDescription
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Typeface
import android.os.Build
import android.os.SystemClock
import android.util.Log
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityManager
import android.view.accessibility.AccessibilityNodeInfo
import android.view.accessibility.AccessibilityWindowInfo
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

private const val TAG = "ControlService"

data class DiveElement(
  val index: Int,
  val kind: String,
  val label: String,
  val cx: Int,
  val cy: Int,
  val editable: Boolean = false,
  val clickable: Boolean = false,
  val scrollable: Boolean = false,
  val checked: Boolean? = null,
  val enabled: Boolean = true,
  val value: String = "",
  val left: Int = cx,
  val top: Int = cy,
  val right: Int = cx,
  val bottom: Int = cy,
  val identifier: String = "",
) {
  val actionable: Boolean get() = editable || clickable || checked != null
  val area: Long
    get() = (right - left + 1).coerceAtLeast(1).toLong() *
      (bottom - top + 1).coerceAtLeast(1).toLong()
}

/**
 * Thread-safe, unit-testable AccessibilityEvent settle notifier.
 * Increments a monotonic sequence counter on every external window/content change.
 * Callers suspend via `awaitChangeAfter(seq, timeoutMs)` instead of fixed polling sleeps.
 */
class SettleSignal {
  private val counter = java.util.concurrent.atomic.AtomicLong(0L)
  private val lock = Any()
  private var waiters = mutableListOf<kotlinx.coroutines.CompletableDeferred<Long>>()

  fun seq(): Long = counter.get()

  fun notifyEvent(): Long {
    val next = counter.incrementAndGet()
    val toComplete: List<kotlinx.coroutines.CompletableDeferred<Long>>
    synchronized(lock) {
      if (waiters.isEmpty()) return next
      toComplete = waiters
      waiters = mutableListOf()
    }
    for (w in toComplete) w.complete(next)
    return next
  }

  suspend fun awaitChangeAfter(afterSeq: Long, timeoutMs: Long): Long? {
    val cur = counter.get()
    if (cur > afterSeq) return cur
    if (timeoutMs <= 0L) return null
    val deferred = kotlinx.coroutines.CompletableDeferred<Long>()
    synchronized(lock) {
      val now = counter.get()
      if (now > afterSeq) return now
      waiters.add(deferred)
    }
    return try {
      kotlinx.coroutines.withTimeoutOrNull(timeoutMs) { deferred.await() }
    } finally {
      synchronized(lock) { waiters.remove(deferred) }
    }
  }
}

/**
 * Pure, unit-testable detector for real user takeover (any tap or keyboard input).
 * Filters out our own injected actions/gestures/text commits using per-type grace windows.
 */
object UserInterventionDetector {
  const val OWN_TOUCH_GRACE_MS = 260L
  const val OWN_CLICK_GRACE_MS = 380L
  const val OWN_TYPE_GRACE_MS = 450L

  // Mirror AccessibilityEvent constants so pure JVM unit tests need no Android stub.
  const val EVENT_TOUCH_START = 0x00200000
  const val EVENT_VIEW_CLICKED = 0x00000001
  const val EVENT_VIEW_TEXT_CHANGED = 0x00000010

  fun shouldStopChainForEvent(
    eventType: Int,
    nowElapsed: Long,
    lastOwnGestureElapsed: Long,
    lastOwnActionElapsed: Long,
    lastOwnTypeElapsed: Long,
    isOwnPackage: Boolean,
    isChainActive: Boolean,
    isOwnActionInFlight: Boolean = false,
  ): Boolean {
    if (!isChainActive) return false
    if (isOwnActionInFlight && eventType != EVENT_TOUCH_START) return false
    return when (eventType) {
      EVENT_TOUCH_START -> nowElapsed - lastOwnGestureElapsed > OWN_TOUCH_GRACE_MS
      EVENT_VIEW_CLICKED -> !isOwnPackage && (nowElapsed - lastOwnActionElapsed > OWN_CLICK_GRACE_MS)
      EVENT_VIEW_TEXT_CHANGED -> !isOwnPackage && (nowElapsed - lastOwnTypeElapsed > OWN_TYPE_GRACE_MS)
      else -> false
    }
  }
}

/** On-device phone control: screenshot + element tree (observe), A11y actions + gestures (perform). */
class ControlService : AccessibilityService() {

  private val settleSignal = SettleSignal()
  private var touchIndicator: TouchIndicator? = null
  private var statusPill: StatusPillOverlay? = null
  private val prefetchExecutor = java.util.concurrent.Executors.newSingleThreadExecutor { r ->
    Thread(r, "DiveSpeculativeTree").apply { isDaemon = true }
  }
  private val ownActionDepth = java.util.concurrent.atomic.AtomicInteger(0)
  @Volatile private var lastOwnActionElapsed = 0L
  @Volatile private var lastOwnTypeElapsed = 0L
  @Volatile private var lastGestureDispatchElapsed = 0L
  @Volatile private var lastManualUserClickElapsed = 0L

  private val recentPkgs = ArrayDeque<String>()
  private fun noteOpened(pkg: String) {
    recentPkgs.remove(pkg)
    recentPkgs.addFirst(pkg)
    while (recentPkgs.size > 8) recentPkgs.removeLast()
  }

  private fun markOwnAction() {
    lastOwnActionElapsed = SystemClock.elapsedRealtime()
    IdleScreenPrefiller.cancelPending()
    SpeculativeTreeCache.invalidate()
    FrameRing.invalidateOnUiChange()
  }

  private fun markOwnType() {
    lastOwnTypeElapsed = SystemClock.elapsedRealtime()
  }

  private inline fun <T> withOwnAction(alsoTypes: Boolean = false, block: () -> T): T {
    ownActionDepth.incrementAndGet()
    markOwnAction()
    if (alsoTypes) markOwnType()
    return try {
      block()
    } finally {
      markOwnAction()
      if (alsoTypes) markOwnType()
      ownActionDepth.decrementAndGet()
    }
  }

  /** Fast O(1) active window token (<0.05ms, zero A11y subtree walk) for speculative cache hits. */
  fun quickWindowToken(): String {
    val root = rootInActiveWindow ?: return ""
    val pkg = root.packageName?.toString().orEmpty()
    if (pkg.isEmpty() || pkg == packageName) return ""
    return "$pkg|${root.windowId}"
  }

  /** Pre-compute A11y tree + canonical screen hash asynchronously while user is still speaking. */
  fun prefetchSpeculativeAsync() {
    val epoch = SpeculativeTreeCache.tryAcquirePrefetchSlot() ?: return
    try {
      prefetchExecutor.execute {
        try {
          if (SpeculativeTreeCache.currentEpoch != epoch) return@execute
          val tok = quickWindowToken()
          if (tok.isEmpty()) return@execute
          val pkg = tok.substringBefore('|')
          val w = screenWidth
          val h = screenHeight
          val els = collectElements()
          if (els.isEmpty() || SpeculativeTreeCache.currentEpoch != epoch) return@execute
          val focused = focusedEditable()
          val tokAfter = quickWindowToken()
          if (tokAfter != tok) return@execute
          val hash = UiEngram.canonicalScreenHash(pkg, els, w, h)
          SpeculativeTreeCache.storeIfEpochMatches(
            expectedEpoch = epoch,
            snapshot = SpeculativeSnapshot(
              pkg = pkg,
              windowToken = tok,
              elements = els,
              focused = focused,
              screenHash = hash,
              screenW = w,
              screenH = h,
              capturedAtMs = SystemClock.elapsedRealtime(),
            ),
          )
        } catch (_: Exception) {}
      }
    } catch (_: Exception) {}
  }

  data class ObservedTree(
    val elements: List<DiveElement>,
    val focused: DiveElement?,
    val precomputedScreenHash: Long?,
    val fromSpeculativeCache: Boolean,
    val labeledClickableCount: Int = countLabeledClickableControls(elements),
  )

  /** Consume speculative or settled warm tree snapshot if valid, otherwise walk live A11y tree. */
  fun observeTreeFast(): ObservedTree {
    val tok = quickWindowToken()
    val hit = if (tok.isNotEmpty()) SpeculativeTreeCache.consumeIfFresh(tok) else null
    if (hit != null) {
      return ObservedTree(
        elements = hit.elements,
        focused = hit.focused,
        precomputedScreenHash = hit.screenHash,
        fromSpeculativeCache = true,
        labeledClickableCount = hit.labeledClickableCount,
      )
    }
    val els = treeSnapshot()
    return ObservedTree(
      elements = els,
      focused = focusedEditable(),
      precomputedScreenHash = null,
      fromSpeculativeCache = false,
      labeledClickableCount = countLabeledClickableControls(els),
    )
  }

  /**
   * Capture and store a warm post-settle screen snapshot so the next chained command,
   * macro step, or postHash computation reads the settled window in ~0.1ms.
   */
  private fun cacheSettledWindowSnapshot(expectedEpoch: Long = -1L): SpeculativeSnapshot? {
    return try {
      if (expectedEpoch >= 0L && SpeculativeTreeCache.currentEpoch != expectedEpoch) return null
      val tok = quickWindowToken()
      if (tok.isEmpty()) return null
      val pkg = tok.substringBefore('|')
      val w = screenWidth
      val h = screenHeight
      val els = collectElements()
      if (els.isEmpty()) return null
      if (expectedEpoch >= 0L && SpeculativeTreeCache.currentEpoch != expectedEpoch) return null
      val focused = focusedEditable()
      if (quickWindowToken() != tok) return null
      val hash = UiEngram.canonicalScreenHash(pkg, els, w, h)
      val snap = SpeculativeSnapshot(
        pkg = pkg,
        windowToken = tok,
        elements = els,
        focused = focused,
        screenHash = hash,
        screenW = w,
        screenH = h,
        capturedAtMs = SystemClock.elapsedRealtime(),
        fromSettled = true,
        labeledClickableCount = countLabeledClickableControls(els),
      )
      val stored = if (expectedEpoch >= 0L) {
        SpeculativeTreeCache.storeSettledIfEpochMatches(expectedEpoch, snap)
      } else {
        SpeculativeTreeCache.storeSettled(snap)
      }
      if (stored) {
        if (!VoiceBus.busy && CommandChainRunner.queuedCount() == 0) {
          IdleScreenPrefiller.scheduleIfIdle(
            snapshot = snap,
            whereProvider = ::foregroundLabel,
            installedAppsProvider = { if (isForegroundHomeLauncher()) installedAppLabelsCsv(55) else "" },
          )
        }
        snap
      } else null
    } catch (_: Exception) {
      null
    }
  }

  /** Warm the settled screen snapshot asynchronously on `prefetchExecutor` (0ms added to settle_ms). */
  private fun prefetchSettledWindowAsync() {
    val epoch = SpeculativeTreeCache.currentEpoch
    try {
      prefetchExecutor.execute {
        cacheSettledWindowSnapshot(expectedEpoch = epoch)
      }
    } catch (_: Exception) {}
  }

  /**
   * Non-destructive read of the warm settled snapshot (leaving it cached for the next command
   * or loop iteration), falling back to a single walk + store if the cache was cold.
   */
  fun peekSettledOrSnapshot(): ObservedTree {
    val tok = quickWindowToken()
    val hit = if (tok.isNotEmpty()) SpeculativeTreeCache.peekIfFresh(tok) else null
    if (hit != null) {
      return ObservedTree(
        elements = hit.elements,
        focused = hit.focused,
        precomputedScreenHash = hit.screenHash,
        fromSpeculativeCache = true,
        labeledClickableCount = hit.labeledClickableCount,
      )
    }
    val fresh = cacheSettledWindowSnapshot()
    if (fresh != null) {
      return ObservedTree(
        elements = fresh.elements,
        focused = fresh.focused,
        precomputedScreenHash = fresh.screenHash,
        fromSpeculativeCache = false,
        labeledClickableCount = fresh.labeledClickableCount,
      )
    }
    val els = treeSnapshot()
    return ObservedTree(
      elements = els,
      focused = focusedEditable(),
      precomputedScreenHash = null,
      fromSpeculativeCache = false,
      labeledClickableCount = countLabeledClickableControls(els),
    )
  }

  /** Joyride + Freefall "Your input wins": true if a real physical touch started since `sinceElapsed`. */
  fun didUserInterveneSince(sinceElapsed: Long): Boolean =
    lastManualUserClickElapsed > sinceElapsed

  override fun onServiceConnected() {
    instance = this
    touchIndicator = TouchIndicator(this)
    statusPill = StatusPillOverlay(this).also { it.start() }
    DiveWidgetProvider.refresh(this)
    Log.i(TAG, "connected")
    Thread { try { appIndex = buildAppIndex() } catch (_: Exception) {} }.start()
  }

  override fun onUnbind(intent: Intent?): Boolean {
    Log.i(TAG, "unbound")
    touchIndicator?.destroy()
    touchIndicator = null
    statusPill?.destroy()
    statusPill = null
    if (instance === this) instance = null
    DiveWidgetProvider.refresh(this)
    return super.onUnbind(intent)
  }

  override fun onDestroy() {
    Log.i(TAG, "destroyed")
    SpeculativeTreeCache.invalidate()
    try { prefetchExecutor.shutdownNow() } catch (_: Exception) {}
    touchIndicator?.destroy()
    touchIndicator = null
    statusPill?.destroy()
    statusPill = null
    if (instance === this) instance = null
    DiveWidgetProvider.refresh(this)
    super.onDestroy()
  }

  override fun onAccessibilityEvent(event: AccessibilityEvent?) {
    if (event == null) return
    val eventType = event.eventType
    val eventPkg = event.packageName?.toString()
    val isOwnPkg = eventPkg == packageName
    val now = SystemClock.elapsedRealtime()
    val chainActive = VoiceBus.busy || CommandChainRunner.queuedCount() > 0

    val inFlightDepth = ownActionDepth.get()
    val isSyntheticSysUiClick = eventPkg == "com.android.systemui" &&
      eventType == AccessibilityEvent.TYPE_VIEW_CLICKED
    if (!isSyntheticSysUiClick && UserInterventionDetector.shouldStopChainForEvent(
        eventType = eventType,
        nowElapsed = now,
        lastOwnGestureElapsed = lastGestureDispatchElapsed,
        lastOwnActionElapsed = lastOwnActionElapsed,
        lastOwnTypeElapsed = lastOwnTypeElapsed,
        isOwnPackage = isOwnPkg,
        isChainActive = chainActive,
        isOwnActionInFlight = inFlightDepth > 0,
      )
    ) {
      lastManualUserClickElapsed = now
      IdleScreenPrefiller.cancelPending()
      SpeculativeTreeCache.invalidate()
      FrameRing.invalidateOnUiChange()
      val reason = if (eventType == AccessibilityEvent.TYPE_VIEW_TEXT_CHANGED) {
        "stopped (keyboard takeover)"
      } else {
        "stopped (user tap takeover)"
      }
      LifecycleFlightRecorder.recordTakeoverEvent(
        reason = reason,
        eventType = eventType,
        eventPkg = eventPkg,
        sinceGestureMs = now - lastGestureDispatchElapsed,
        sinceClickMs = now - lastOwnActionElapsed,
        sinceTypeMs = now - lastOwnTypeElapsed,
        ownActionDepth = inFlightDepth,
      )
      Log.i(TAG, "$reason event=$eventType pkg=${eventPkg ?: "?"}")
      CommandChainRunner.stopAll(reason)
      return
    }

    when (eventType) {
      AccessibilityEvent.TYPE_TOUCH_INTERACTION_START -> {
        // Ignore our own injected dispatchGesture strokes; real finger touch yields control immediately.
        if (now - lastGestureDispatchElapsed > UserInterventionDetector.OWN_TOUCH_GRACE_MS) {
          lastManualUserClickElapsed = now
          IdleScreenPrefiller.cancelPending()
          SpeculativeTreeCache.invalidate()
          FrameRing.invalidateOnUiChange()
        }
      }
      AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED,
      AccessibilityEvent.TYPE_WINDOW_CONTENT_CHANGED,
      AccessibilityEvent.TYPE_VIEW_SCROLLED -> {
        if (eventPkg != null && !isOwnPkg) {
          IdleScreenPrefiller.cancelPending()
          if (eventType != AccessibilityEvent.TYPE_VIEW_SCROLLED) {
            settleSignal.notifyEvent()
          }
          if (!chainActive && eventType == AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED) {
            prefetchSettledWindowAsync()
          }
        }
      }
    }
  }

  override fun onInterrupt() {}

  @Volatile private var lastShotFailureCode = 0

  /** Fast CPU-only accessibility tree observation (~5ms, zero screenshot) for UI-Engram lanes A/B & InstantGrammar. */
  fun treeSnapshot(): List<DiveElement> = collectElements()

  data class SomViewport(
    val cropTop: Int,
    val cropHeight: Int,
    val dstW: Int,
    val dstH: Int,
    val cropLeft: Int = 0,
    val cropWidth: Int = 0,
    val mode: BioVision.CropMode = BioVision.CropMode.FULL_OVERVIEW,
  )

  data class CapturedSomFrame(
    val bitmap: Bitmap?,
    val viewport: SomViewport,
  )

  /**
   * Capture raw unannotated frame via FrameRing 96x60 ChangeGate. Safe to launch in parallel
   * on an `UiEngram` L1/route miss while CPU builds prompts and clones the Vision KV slot.
   */
  suspend fun captureRawFrame(knownSig: String? = null): Bitmap? {
    touchIndicator?.setHiddenForCapture(true)
    statusPill?.setHiddenForCapture(true)
    try {
      val sig = knownSig?.takeIf { it.isNotEmpty() } ?: uiSignature()
      FrameRing.reuseIfFresh(sig)?.let { cached ->
        lastShotW = cached.width
        lastShotH = cached.height
        return cached
      }
      var captureEpoch = FrameRing.beginCaptureEpoch()
      var bmp = takeShot()
      if (bmp == null && lastShotFailureCode == 3) {
        kotlinx.coroutines.delay(280)
        captureEpoch = FrameRing.beginCaptureEpoch()
        bmp = takeShot()
      }
      if (bmp != null) {
        val accepted = FrameRing.pushIfLatest(bmp, sig, captureEpoch)
        if (accepted == null) {
          // Stale frame dropped because UI changed while takeScreenshot was in flight; re-grab latest.
          val freshEpoch = FrameRing.beginCaptureEpoch()
          val freshSig = uiSignature()
          bmp = takeShot()
          if (bmp != null) {
            lastShotW = bmp.width
            lastShotH = bmp.height
            FrameRing.pushAndClone(bmp, freshSig, freshEpoch)
            PerfAnalytics.current()?.setVisualDiff(FrameRing.lastVisualDiffPct)
          }
        } else {
          lastShotW = accepted.width
          lastShotH = accepted.height
          PerfAnalytics.current()?.setVisualDiff(FrameRing.lastVisualDiffPct)
          bmp = accepted
        }
      }
      return bmp
    } finally {
      touchIndicator?.setHiddenForCapture(false)
      statusPill?.setHiddenForCapture(false)
    }
  }

  /** Returns [left, top, right, bottom] when the active window is a modal dialog or bottom sheet. */
  fun activeModalBoundsPx(): IntArray? {
    val root = rootInActiveWindow ?: return null
    val pkg = root.packageName?.toString()
    if (pkg == packageName) return null
    val r = Rect()
    root.getBoundsInScreen(r)
    return if (BioVision.isModalWindowBounds(r.left, r.top, r.right, r.bottom, screenWidth, screenHeight)) {
      intArrayOf(r.left, r.top, r.right, r.bottom)
    } else null
  }

  /** Crop dead margins or foveated ROI, downscale to 432p/576p/720p, and draw Set-of-Mark badges. */
  fun annotateWithViewport(
    raw: Bitmap,
    els: List<DiveElement>,
    preferredViewport: SomViewport? = null,
    targetCandidates: List<DiveElement> = emptyList(),
    preferScout: Boolean = false,
  ): CapturedSomFrame {
    val vp = preferredViewport ?: BioVision.selectFoveatedViewport(
      srcW = raw.width,
      srcH = raw.height,
      elements = els,
      changedBoxNorm = FrameRing.lastChangedBox,
      modalBoundsPx = activeModalBoundsPx(),
      unlabeledElements = els.filter { it.actionable && it.enabled && it.label.isBlank() },
      targetCandidates = targetCandidates,
      preferScout = preferScout,
    )
    val annotated = annotate(raw, els, vp, sourceIsAlreadyCropped = false)
    return CapturedSomFrame(annotated, vp)
  }

  /**
   * 2-Stage Satellite Optical Zoom (Stage 2):
   * Extracts a 1:1 native full-resolution patch directly from FrameRing's 2-second raw frame in RAM
   * (0ms screenshot capture, zero downscale blur) and renders crisp Set-of-Mark badges on the zoomed zone.
   */
  suspend fun annotateOpticalZoomFromRaw(
    els: List<DiveElement>,
    centerXNorm: Double,
    centerYNorm: Double,
    patchPx: Int = BioVision.OPTICAL_PATCH_PX,
  ): CapturedSomFrame {
    val dims = FrameRing.opticalRawDimensions()
    val fullW = dims?.first ?: screenWidth
    val fullH = dims?.second ?: screenHeight
    val vp = BioVision.computeOpticalZoomViewport(fullW, fullH, centerXNorm, centerYNorm, patchPx)
    val preCropped = FrameRing.cropOpticalRaw(vp.cropLeft, vp.cropTop, vp.cropWidth, vp.cropHeight)
    if (preCropped != null) {
      val annotated = annotate(preCropped, els, vp, sourceIsAlreadyCropped = true)
      return CapturedSomFrame(annotated, vp)
    }
    val raw = captureRawFrame() ?: return CapturedSomFrame(null, vp)
    val vpFresh = BioVision.computeOpticalZoomViewport(raw.width, raw.height, centerXNorm, centerYNorm, patchPx)
    return CapturedSomFrame(annotate(raw, els, vpFresh, sourceIsAlreadyCropped = false), vpFresh)
  }

  /** Capture screenshot via FrameRing 96x60 ChangeGate and draw Set-of-Mark yellow badges matching `els`. */
  suspend fun captureAnnotated(els: List<DiveElement>): Bitmap? {
    val raw = captureRawFrame() ?: return null
    return annotateWithViewport(raw, els).bitmap
  }

  suspend fun snapshot(): Pair<Bitmap?, List<DiveElement>> {
    val els = treeSnapshot()
    val marked = captureAnnotated(els)
    Log.d(TAG, "snapshot: ${els.size} elements (${els.count { it.actionable }} actionable)")
    return marked to els
  }

  val screenWidth: Int
    get() = getSystemService(android.view.WindowManager::class.java)
      ?.maximumWindowMetrics?.bounds?.width()?.takeIf { it > 0 }
      ?: lastShotW.takeIf { it > 0 }
      ?: resources.displayMetrics.widthPixels.takeIf { it > 0 } ?: 1080
  val screenHeight: Int
    get() = getSystemService(android.view.WindowManager::class.java)
      ?.maximumWindowMetrics?.bounds?.height()?.takeIf { it > 0 }
      ?: lastShotH.takeIf { it > 0 }
      ?: resources.displayMetrics.heightPixels.takeIf { it > 0 } ?: 2400

  private suspend fun takeShot(): Bitmap? {
    if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return null
    return kotlinx.coroutines.suspendCancellableCoroutine { cont ->
      takeScreenshot(
        android.view.Display.DEFAULT_DISPLAY,
        mainExecutor,
        object : TakeScreenshotCallback {
          override fun onSuccess(result: ScreenshotResult) {
            lastShotFailureCode = 0
            val bmp = Bitmap.wrapHardwareBuffer(result.hardwareBuffer, result.colorSpace)
              ?.copy(Bitmap.Config.ARGB_8888, false)
            result.hardwareBuffer.close()
            if (bmp != null && isBlank(bmp)) {
              Log.w(TAG, "screenshot blank (secure window?) — sending null")
              cont.resume(null, null)
            } else cont.resume(bmp, null)
          }
          override fun onFailure(code: Int) {
            lastShotFailureCode = code
            Log.w(TAG, "screenshot failed: $code")
            cont.resume(null, null)
          }
        },
      )
    }
  }

  private fun isBlank(bmp: Bitmap): Boolean {
    var brightest = 0
    val w = bmp.width; val h = bmp.height
    var y = 0
    while (y < h) {
      var x = 0
      while (x < w) {
        val px = bmp.getPixel(x, y)
        val b = maxOf(px shr 16 and 0xFF, px shr 8 and 0xFF, px and 0xFF)
        if (b > brightest) brightest = b
        if (brightest > 12) return false
        x += maxOf(1, w / 24)
      }
      y += maxOf(1, h / 24)
    }
    return true
  }

  private val appLabelCache = java.util.concurrent.ConcurrentHashMap<String, String>()

  fun foregroundLabel(): String {
    val root = rootInActiveWindow ?: return "unknown"
    val pkg = root.packageName?.toString() ?: return "unknown"
    appLabelCache[pkg]?.let { return it }
    val resolved = try {
      val pm = packageManager
      pm.getApplicationLabel(pm.getApplicationInfo(pkg, 0)).toString()
    } catch (_: Exception) { pkg }
    if (resolved.isNotBlank()) appLabelCache[pkg] = resolved
    return resolved
  }

  private val actionableKinds = setOf(
    "button", "imagebutton", "materialbutton", "checkbox", "switch",
    "radiobutton", "togglebutton", "tab", "edittext", "autocompletetextview",
    "multiautocompletetextview", "searchview", "seekbar", "spinner",
  )

  private fun cleanText(raw: String?, maxLen: Int): String {
    val oneLine = raw?.replace('\n', ' ')?.replace(Regex("\\s+"), " ")?.trim().orEmpty()
    return if (oneLine.length <= maxLen) oneLine
    else oneLine.take(maxLen - 1).trimEnd() + "\u2026"
  }

  private fun firstNonBlank(vararg values: String): String =
    values.firstOrNull { it.isNotBlank() }.orEmpty()

  private fun normalizeMatch(raw: String): String =
    raw.lowercase().replace(Regex("[^\\p{L}\\p{N}]+"), " ").trim()

  private val timestampLike = Regex("^\\d{1,2}:\\d{2}(?:\\s*[ap]m)?$", RegexOption.IGNORE_CASE)

  private fun descendantSummary(node: AccessibilityNodeInfo): String {
    val parts = mutableListOf<String>()
    fun walk(cur: AccessibilityNodeInfo, depth: Int) {
      if (depth >= 4 || parts.size >= 3) return
      for (i in 0 until cur.childCount) {
        if (parts.size >= 3) break
        val child = cur.getChild(i) ?: continue
        if (!child.isVisibleToUser) continue
        if (!child.isEditable) {
          val t = cleanText((child.text ?: child.contentDescription)?.toString(), 48)
          if (t.isNotEmpty() && !timestampLike.matches(t) &&
            parts.none { it.equals(t, ignoreCase = true) }
          ) {
            parts.add(t)
          }
        }
        walk(child, depth + 1)
      }
    }
    walk(node, 0)
    if (parts.isEmpty()) return ""
    val primary = parts.firstOrNull { it.length >= 3 && it.any(Char::isLetter) } ?: parts.first()
    val secondary = parts.firstOrNull { it !== primary && it.length >= 2 }
    return cleanText(if (secondary != null) "$primary \u00B7 $secondary" else primary, 68)
  }

  private fun isDeviceInteractiveAndUnlocked(): Boolean {
    val km = getSystemService(android.app.KeyguardManager::class.java)
    val pm = getSystemService(android.os.PowerManager::class.java)
    if (km?.isKeyguardLocked == true) return false
    if (pm?.isInteractive == false) return false
    return true
  }

  private fun activeRoots(): List<AccessibilityNodeInfo> {
    if (!isDeviceInteractiveAndUnlocked()) return emptyList()
    val roots = mutableListOf<AccessibilityNodeInfo>()
    val seen = mutableSetOf<Int>()
    fun add(node: AccessibilityNodeInfo?, windowType: Int = AccessibilityWindowInfo.TYPE_APPLICATION) {
      if (node == null) return
      val pkg = node.packageName?.toString()
      val isSysPanel = pkg == "com.android.systemui" && NavigationGuard.isSystemNavigationPanel(node)
      if (!NavigationGuard.isWindowAllowed(windowType, pkg, packageName, isSysPanel)) return
      val id = node.windowId
      if (id >= 0 && !seen.add(id)) return
      roots.add(node)
    }
    var activeIsModal = false
    rootInActiveWindow?.let { active ->
      val activePkg = active.packageName?.toString()
      val type = if (activePkg == "com.android.systemui") AccessibilityWindowInfo.TYPE_SYSTEM
      else AccessibilityWindowInfo.TYPE_APPLICATION
      add(active, type)
      if (roots.isNotEmpty()) {
        val r = Rect()
        active.getBoundsInScreen(r)
        activeIsModal = BioVision.isModalWindowBounds(r.left, r.top, r.right, r.bottom, screenWidth, screenHeight)
      }
    }
    // Principle 3 (Figure-Ground Separation): when a modal dialog/sheet is open, drop background windows.
    if (activeIsModal) return roots
    try {
      for (window in windows) {
        if (window.type == AccessibilityWindowInfo.TYPE_INPUT_METHOD) continue
        if (window.id in seen) continue
        val root = window.root ?: continue
        add(root, window.type)
      }
    } catch (_: Exception) {}
    return roots
  }

  private fun collectElements(limit: Int = 96, includeText: Boolean = true): List<DiveElement> {
    val interactive = mutableListOf<DiveElement>()
    val textOnly = mutableListOf<DiveElement>()
    val seen = mutableSetOf<String>()
    val visited = intArrayOf(0)
    val sw = screenWidth
    val sh = screenHeight
    val screenArea = sw.toLong().coerceAtLeast(1L) * sh.toLong().coerceAtLeast(1L)

    for (root in activeRoots()) {
      walkNode(root, interactive, textOnly, seen, false, visited, includeText, sw, sh, screenArea)
      if (visited[0] >= 900) break
    }

    val chosen = mutableListOf<DiveElement>()
    chosen += interactive.take(limit)
    if (includeText && chosen.size < limit) {
      val room = limit - chosen.size
      chosen += if (textOnly.size > room) textOnly.takeLast(room) else textOnly
    }
    return chosen
      .sortedWith(compareBy<DiveElement> { it.top / 28 }.thenBy { it.left })
      .take(limit)
      .mapIndexed { i, element -> element.copy(index = i + 1) }
  }

  private fun walkNode(
    node: AccessibilityNodeInfo,
    interactive: MutableList<DiveElement>,
    textOnly: MutableList<DiveElement>,
    seen: MutableSet<String>,
    insideActionable: Boolean,
    visited: IntArray,
    includeText: Boolean,
    sw: Int,
    sh: Int,
    screenArea: Long,
  ) {
    if (visited[0]++ >= 900) return
    if (node.packageName?.toString() == packageName) return
    if (!node.isVisibleToUser) return

    val rawBounds = Rect()
    node.getBoundsInScreen(rawBounds)
    val clamped = clampVisibleBounds(rawBounds.left, rawBounds.top, rawBounds.right, rawBounds.bottom, sw, sh)
      ?: return
    val left = clamped[0]
    val top = clamped[1]
    val right = clamped[2]
    val bottom = clamped[3]

    val kind = (node.className?.toString() ?: "").substringAfterLast('.').ifEmpty { "View" }
    val editable = node.isEditable
    val clickable = node.isClickable || editable || node.isCheckable ||
      kind.lowercase() in actionableKinds
    val scrollable = node.isScrollable
    val checked = if (node.isCheckable) node.isChecked else null
    val showingHint = editable && node.isShowingHintText
    val rawNodeText = node.text?.toString()
    val text = if (showingHint) "" else cleanText(rawNodeText, 64)
    val desc = cleanText(node.contentDescription?.toString(), 48)
    val hint = cleanText((node.hintText ?: if (showingHint) rawNodeText else null)?.toString(), 48)
    val state = if (Build.VERSION.SDK_INT >= 30) {
      cleanText(node.stateDescription?.toString(), 24)
    } else ""
    val identifier = (node.viewIdResourceName ?: "").substringAfterLast('/').take(32)

    if (clickable) {
      val base = if (editable) {
        firstNonBlank(hint, desc, state, "Text field")
      } else {
        firstNonBlank(desc, text, descendantSummary(node), state)
      }
      val shown = when {
        checked == null -> base
        base.isEmpty() -> "Toggle (${if (checked) "on" else "off"})"
        base.endsWith("(on)") || base.endsWith("(off)") -> base
        else -> "$base (${if (checked) "on" else "off"})"
      }
      val isSensitive = editable && DiveInputEditor.isSensitiveNode(node)
      val value = if (editable && !isSensitive && text.isNotEmpty() && !text.equals(hint, ignoreCase = true) && !text.equals(desc, ignoreCase = true)) text else ""
      val element = DiveElement(
        index = 0,
        kind = kind,
        label = shown,
        cx = (left + right) / 2,
        cy = (top + bottom) / 2,
        editable = editable,
        clickable = clickable,
        scrollable = scrollable,
        checked = checked,
        enabled = node.isEnabled,
        value = value,
        left = left,
        top = top,
        right = right,
        bottom = bottom,
        identifier = identifier,
      )
      val fullScreenBlank = shown.isBlank() && element.area * 100 > screenArea * 85
      val key = "a|${kind.lowercase()}|${normalizeMatch(shown)}|" +
        "${left / 10}|${top / 10}|${right / 10}|${bottom / 10}"
      if (!fullScreenBlank && seen.add(key)) interactive.add(element)
    } else if (includeText && !insideActionable) {
      val shown = firstNonBlank(text, desc, state)
      if (shown.isNotEmpty()) {
        val key = "t|${normalizeMatch(shown)}|${left / 10}|${top / 10}|${right / 10}|${bottom / 10}"
        if (seen.add(key)) {
          textOnly.add(
            DiveElement(
              index = 0,
              kind = kind,
              label = shown,
              cx = (left + right) / 2,
              cy = (top + bottom) / 2,
              scrollable = scrollable,
              enabled = node.isEnabled,
              left = left,
              top = top,
              right = right,
              bottom = bottom,
              identifier = identifier,
            )
          )
        }
      }
    }

    val childInside = insideActionable || clickable
    for (i in 0 until node.childCount) {
      if (visited[0] >= 900) break
      node.getChild(i)?.let {
        walkNode(it, interactive, textOnly, seen, childInside, visited, includeText, sw, sh, screenArea)
      }
    }
  }

  /**
   * 720p Downscaled Set-of-Mark Annotation (Lane C -40% ViT Prefill & -65% JPEG bytes):
   * Scales high-DPI native captures (e.g. 1440x3120 -> 720x1560) BEFORE drawing crisp
   * cyan boxes and yellow numbered badges so badge digits remain sharp without downscale blur.
   */
  private fun annotate(
    source: Bitmap,
    els: List<DiveElement>,
    viewport: SomViewport = computeSomViewport(source.width, source.height, els),
    sourceIsAlreadyCropped: Boolean = false,
  ): Bitmap {
    val srcW = source.width.coerceAtLeast(1)
    val srcH = source.height.coerceAtLeast(1)
    val cropLeft = viewport.cropLeft.coerceAtLeast(0)
    val cropW = if (sourceIsAlreadyCropped) srcW else (if (viewport.cropWidth > 0) viewport.cropWidth else srcW).coerceIn(1, (srcW - cropLeft).coerceAtLeast(1))
    val cropTop = viewport.cropTop.coerceAtLeast(0)
    val cropH = if (sourceIsAlreadyCropped) srcH else viewport.cropHeight.coerceIn(1, (srcH - cropTop).coerceAtLeast(1))
    val dstW = viewport.dstW.coerceAtLeast(1)
    val dstH = viewport.dstH.coerceAtLeast(1)
    val copy = try {
      if (sourceIsAlreadyCropped && dstW == srcW && dstH == srcH) {
        if (source.isMutable) source else source.copy(Bitmap.Config.ARGB_8888, true)
      } else if (!sourceIsAlreadyCropped && cropLeft == 0 && cropW == srcW && cropTop == 0 && cropH == srcH && dstW == srcW && dstH == srcH) {
        source.copy(Bitmap.Config.ARGB_8888, true)
      } else {
        val target = Bitmap.createBitmap(dstW, dstH, Bitmap.Config.ARGB_8888)
        val scaleCanvas = Canvas(target)
        val filterPaint = Paint(Paint.FILTER_BITMAP_FLAG)
        val srcRect = if (sourceIsAlreadyCropped) {
          Rect(0, 0, srcW, srcH)
        } else {
          val safeL = cropLeft.coerceIn(0, (srcW - 1).coerceAtLeast(0))
          val safeT = cropTop.coerceIn(0, (srcH - 1).coerceAtLeast(0))
          Rect(safeL, safeT, (safeL + cropW).coerceAtMost(srcW), (safeT + cropH).coerceAtMost(srcH))
        }
        scaleCanvas.drawBitmap(
          source,
          srcRect,
          Rect(0, 0, dstW, dstH),
          filterPaint,
        )
        target
      }
    } catch (_: Exception) {
      null
    } ?: return source
    if (copy !== source) {
      try { source.recycle() } catch (_: Exception) {}
    }
    val sx = dstW.toFloat() / cropW.toFloat()
    val sy = dstH.toFloat() / cropH.toFloat()
    val canvas = Canvas(copy)
    val actionableCount = els.count { it.actionable }
    // Principle 3 (Figure-Ground Separation): subtle dim veil on dense screens so active controls pop.
    if (actionableCount > 18 && viewport.mode == BioVision.CropMode.FULL_OVERVIEW) {
      val dimPaint = Paint().apply { color = Color.argb(34, 0, 0, 0) }
      canvas.drawRect(0f, 0f, dstW.toFloat(), dstH.toFloat(), dimPaint)
    }
    val outline = Paint(Paint.ANTI_ALIAS_FLAG).apply {
      style = Paint.Style.STROKE
      strokeWidth = (dstW / 260f).coerceIn(2.0f, 4.0f)
      color = Color.rgb(0, 229, 255)
    }
    val badgeFill = Paint(Paint.ANTI_ALIAS_FLAG).apply {
      style = Paint.Style.FILL
      color = Color.rgb(255, 214, 0)
    }
    val badgeStroke = Paint(Paint.ANTI_ALIAS_FLAG).apply {
      style = Paint.Style.STROKE
      strokeWidth = 2.0f
      color = Color.BLACK
    }
    val numberPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
      color = Color.BLACK
      textSize = (dstW / 32f).coerceIn(20f, 34f)
      typeface = Typeface.DEFAULT_BOLD
    }
    val fm = numberPaint.fontMetrics
    val badgeHeight = fm.descent - fm.ascent + 9f
    for (el in els) {
      if (!el.actionable) continue
      if (el.right < cropLeft || el.left > cropLeft + cropW || el.bottom < cropTop || el.top > cropTop + cropH) continue
      val l = ((el.left - cropLeft) * sx).coerceIn(0f, (dstW - 1).toFloat())
      val t = ((el.top - cropTop) * sy).coerceIn(0f, (dstH - 1).toFloat())
      val r = ((el.right - cropLeft) * sx).coerceIn(0f, dstW.toFloat())
      val b = ((el.bottom - cropTop) * sy).coerceIn(0f, dstH.toFloat())
      canvas.drawRect(l, t, r, b, outline)
      val label = el.index.toString()
      val badgeWidth = numberPaint.measureText(label) + 11f
      val bx = min(l, (dstW - badgeWidth).coerceAtLeast(0f))
      val by = if (t - badgeHeight >= 0f) t - badgeHeight else t + 2f
      val rect = RectF(bx, by, bx + badgeWidth, by + badgeHeight)
      canvas.drawRoundRect(rect, 6f, 6f, badgeFill)
      canvas.drawRoundRect(rect, 6f, 6f, badgeStroke)
      canvas.drawText(label, bx + 5.5f, by - fm.ascent + 4.5f, numberPaint)
    }
    return copy
  }

  /**
   * Freefall Background-Mode Accessibility-First Click:
   * Tries direct `AccessibilityNodeInfo.ACTION_CLICK` (0ms, immune to coordinate drift)
   * on the matched live node first, falling back to `tap(cx, cy)` 50ms screen gesture.
   */
  fun clickElement(el: DiveElement): Boolean = withOwnAction(alsoTypes = el.editable) {
    val display = el.label.substringBefore(" \u00B7 ").ifBlank { el.identifier.ifBlank { el.kind } }
    CompanionStatus.reportAction("Tap \"$display\"")
    val sw = screenWidth
    val sh = screenHeight
    val node = findLiveNodeForElement(el)
    var tapX = el.cx.coerceIn(1, (sw - 1).coerceAtLeast(1)).toFloat()
    var tapY = el.cy.coerceIn(1, (sh - 1).coerceAtLeast(1)).toFloat()
    if (node != null) {
      val nr = Rect()
      node.getBoundsInScreen(nr)
      clampVisibleBounds(nr.left, nr.top, nr.right, nr.bottom, sw, sh)?.let { c ->
        tapX = ((c[0] + c[2]) / 2f).coerceIn(1f, (sw - 1).coerceAtLeast(1).toFloat())
        tapY = ((c[1] + c[3]) / 2f).coerceIn(1f, (sh - 1).coerceAtLeast(1).toFloat())
      }
      // Web browsers (GeckoView / WebView) frequently return true for ACTION_CLICK without activating
      // DOM links; use a real touch gesture at the verified live node center inside web browsers.
      val preferTouchGesture = !el.editable && foregroundHandlesWebLinks()
      if (!preferTouchGesture) {
        touchIndicator?.tap(tapX, tapY)
        if (el.editable) {
          node.performAction(AccessibilityNodeInfo.ACTION_FOCUS)
          val clicked = node.performAction(AccessibilityNodeInfo.ACTION_CLICK)
          if (clicked && awaitFocusedEditable(DeviceTimerCalibrator.editableFocusWaitMs()) != null) return@withOwnAction true
        } else if (node.performAction(AccessibilityNodeInfo.ACTION_CLICK)) {
          return@withOwnAction true
        }
      }
    }
    tap(tapX, tapY)
  }

  private fun findLiveNodeForElement(el: DiveElement): AccessibilityNodeInfo? {
    var best: AccessibilityNodeInfo? = null
    var bestScore = 0
    val targetTitle = el.label.substringBefore(" \u00B7 ").trim().lowercase()
    for (root in activeRoots()) {
      val stack = ArrayDeque<AccessibilityNodeInfo>()
      stack.add(root)
      var visited = 0
      while (stack.isNotEmpty() && visited++ < 700) {
        val n = stack.removeLast()
        if (!n.isVisibleToUser || !n.isEnabled) continue
        if (n.isClickable || n.isEditable || n.isCheckable) {
          val r = Rect()
          n.getBoundsInScreen(r)
          val containsCenter = el.cx in r.left..r.right && el.cy in r.top..r.bottom
          val id = (n.viewIdResourceName ?: "").substringAfterLast('/')
          val idHit = el.identifier.isNotEmpty() && id.equals(el.identifier, ignoreCase = true)
          val rawText = cleanText((n.contentDescription ?: n.text)?.toString(), 64).lowercase()
          val textHit = targetTitle.isNotEmpty() &&
            (rawText == targetTitle || rawText.contains(targetTitle) ||
              descendantSummary(n).lowercase().startsWith(targetTitle))
          val dist = abs(r.centerX() - el.cx) + abs(r.centerY() - el.cy)
          if (containsCenter || (idHit && dist < 120) || (textHit && dist < 110)) {
            val score = (if (idHit) 400 else 0) +
              (if (textHit) 350 else 0) +
              (if (containsCenter) 250 else 0) -
              (dist / 2)
            if (score > bestScore) {
              bestScore = score
              best = n
            }
          }
        }
        for (i in 0 until n.childCount) n.getChild(i)?.let { stack.add(it) }
      }
    }
    return best
  }

  fun tap(x: Float, y: Float): Boolean {
    markOwnAction()
    touchIndicator?.tap(x, y)
    return gesture(path(x, y, x, y), 50)
  }

  fun swipe(dir: String, w: Int, h: Int, fraction: Float = 1.0f): Boolean {
    markOwnAction()
    val cx = w / 2f
    val cy = h / 2f
    val span = (0.30f * fraction.coerceIn(0.25f, 1.0f))
    val (sx, sy, ex, ey) = when (dir) {
      "up" -> listOf(cx, h * (0.5f + span), cx, h * (0.5f - span))
      "down" -> listOf(cx, h * (0.5f - span), cx, h * (0.5f + span))
      "left" -> listOf(w * (0.5f + span), cy, w * (0.5f - span), cy)
      else -> listOf(w * (0.5f - span), cy, w * (0.5f + span), cy)
    }
    touchIndicator?.swipe(sx, sy, ex, ey)
    val durationMs = (150L * fraction.coerceIn(0.45f, 1.0f)).toLong().coerceAtLeast(80L)
    return gesture(path(sx, sy, ex, ey), durationMs)
  }

  fun typeText(text: String): Boolean = withOwnAction(alsoTypes = true) {
    if (!isDeviceInteractiveAndUnlocked()) return@withOwnAction false
    val root = rootInActiveWindow
    val pkg = root?.packageName?.toString()
    if (NavigationGuard.isBlockedSecurityPackage(pkg)) return@withOwnAction false
    val target = root?.let { findFocusedEditable(it) ?: findEditable(it) }
    if (target != null && DiveInputEditor.isSensitiveNode(target)) {
      Log.w(TAG, "refusing to type into password/sensitive field")
      return@withOwnAction false
    }
    var ok = DiveInputEditor.commitText(this, target, text)
    if (!ok && target != null && !DiveInputEditor.isSensitiveNode(target)) {
      Log.w(TAG, "direct commit/setText failed on ${target.className}; trying paste fallback")
      try {
        val cm = getSystemService(android.content.ClipboardManager::class.java)
        cm?.setPrimaryClip(android.content.ClipData.newPlainText("GemmaDive", text))
        ok = target.performAction(AccessibilityNodeInfo.ACTION_PASTE)
      } catch (e: Exception) {
        Log.w(TAG, "paste fallback failed: ${e.message}")
      }
    }
    if (ok) {
      markOwnType()
      try { Thread.sleep(65) } catch (_: InterruptedException) {}
    }
    ok
  }

  fun pressEnter(): Boolean = withOwnAction(alsoTypes = true) {
    if (!isDeviceInteractiveAndUnlocked()) return@withOwnAction false
    val root = rootInActiveWindow ?: return@withOwnAction false
    if (NavigationGuard.isBlockedSecurityPackage(root.packageName?.toString())) return@withOwnAction false
    val focused = findFocusedEditable(root) ?: findEditable(root)
    val beforeSig = quickSignature(root)
    val beforeFocus = focusedEditable()
    val hadFocus = beforeFocus != null
    val beforeValue = beforeFocus?.value?.trim().orEmpty()
    if (DiveInputEditor.performImeEnter(this, focused)) {
      if (awaitSubmitEffect(beforeSig, beforeValue, hadFocus, 260)) return@withOwnAction true
    }
    if (focused != null && focused.performAction(
        AccessibilityNodeInfo.AccessibilityAction.ACTION_IME_ENTER.id
      )
    ) {
      Log.d(TAG, "enter via ACTION_IME_ENTER")
      if (awaitSubmitEffect(beforeSig, beforeValue, hadFocus, 260)) return@withOwnAction true
      Log.d(TAG, "ACTION_IME_ENTER had no submit effect; trying nearby/IME submit control")
    }
    val currentRoot = rootInActiveWindow ?: root
    val fieldNode = findFocusedEditable(currentRoot) ?: findEditable(currentRoot)
    if (fieldNode != null) {
      val button = findNearbyActionButton(currentRoot, fieldNode)
      if (button != null) {
        val r = Rect()
        button.getBoundsInScreen(r)
        val label = (button.contentDescription ?: button.text ?: button.viewIdResourceName ?: "action")
          .toString().substringAfterLast('/').trim()
        markOwnAction()
        markOwnType()
        var clicked = button.performAction(AccessibilityNodeInfo.ACTION_CLICK)
        var changed = if (clicked) awaitSubmitEffect(beforeSig, beforeValue, hadFocus, 220) else false
        if (!changed && r.width() > 0 && r.height() > 0) {
          clicked = tap(r.exactCenterX(), r.exactCenterY())
          changed = if (clicked) awaitSubmitEffect(beforeSig, beforeValue, hadFocus, 240) else false
        }
        Log.d(TAG, "enter via nearby action \"$label\" (clicked=$clicked changed=$changed)")
        if (changed || clicked) return@withOwnAction true
      }
    }
    try {
      for (w in windows) {
        if (w.type == AccessibilityWindowInfo.TYPE_INPUT_METHOD) {
          val key = w.root?.let { findImeAction(it) }
          if (key != null) {
            markOwnAction()
            markOwnType()
            if (key.performAction(AccessibilityNodeInfo.ACTION_CLICK)) {
              val changed = awaitSubmitEffect(beforeSig, beforeValue, hadFocus, 220)
              Log.d(TAG, "enter via IME key click (changed=$changed)")
              if (changed) return@withOwnAction true
            }
          }
        }
      }
    } catch (_: Exception) {}
    Log.d(TAG, "enter found no submit effect")
    false
  }

  private fun awaitSubmitEffect(
    beforeSig: String,
    beforeValue: String,
    hadFocus: Boolean,
    maxMs: Long,
  ): Boolean {
    val deadline = System.currentTimeMillis() + maxMs
    while (true) {
      val root = rootInActiveWindow
      if (root != null) {
        val nowFocus = focusedEditable()
        if (hadFocus && nowFocus == null) return true
        val nowVal = nowFocus?.value?.trim().orEmpty()
        if (beforeValue.isNotEmpty() && nowVal.isEmpty()) return true
        val sig = quickSignature(root)
        if (sig.isNotEmpty() && sig != beforeSig && nowVal != beforeValue) return true
        if (sig.isNotEmpty() && sig != beforeSig && beforeValue.isEmpty()) return true
      } else if (hadFocus) {
        return true
      }
      if (System.currentTimeMillis() >= deadline) return false
      try { Thread.sleep(20) } catch (_: InterruptedException) { return false }
    }
  }

  private val imeSubmitWords = setOf(
    "search", "go", "send", "done", "submit", "next", "join", "ok"
  )

  private fun findImeAction(node: AccessibilityNodeInfo): AccessibilityNodeInfo? {
    val text = (node.text ?: node.contentDescription)?.toString()?.trim()?.lowercase() ?: ""
    val words = text.split(Regex("[^a-z]+")).filter { it.isNotEmpty() }
    if (node.isClickable && node.isVisibleToUser && words.any { it in imeSubmitWords }) {
      return node
    }
    for (i in 0 until node.childCount) {
      val found = node.getChild(i)?.let { findImeAction(it) }
      if (found != null) return found
    }
    return null
  }

  private val nearbySubmitWords = setOf(
    "send", "search", "go", "submit", "done", "ok", "post", "reply", "next", "join"
  )
  private val nonSubmitWords = setOf(
    "voice", "mic", "microphone", "audio", "record", "attach", "camera", "emoji", "sticker", "gif"
  )

  private fun findNearbyActionButton(
    root: AccessibilityNodeInfo,
    field: AccessibilityNodeInfo,
  ): AccessibilityNodeInfo? {
    val fr = Rect()
    field.getBoundsInScreen(fr)
    var best: AccessibilityNodeInfo? = null
    var bestScore = 0
    val stack = ArrayDeque<AccessibilityNodeInfo>()
    stack.add(root)
    while (stack.isNotEmpty()) {
      val n = stack.removeLast()
      if (n.isVisibleToUser && n.isClickable && !n.isEditable && n.isEnabled) {
        val r = Rect()
        n.getBoundsInScreen(r)
        if (r.width() in 1..1000 && r.height() in 1..500) {
          val dx = maxOf(0, fr.left - r.right, r.left - fr.right)
          val dy = maxOf(0, fr.top - r.bottom, r.top - fr.bottom)
          if (dx <= 640 && dy <= 420) {
            val viewId = (n.viewIdResourceName ?: "").substringAfterLast('/').lowercase()
            val visibleLabel = listOfNotNull(n.text, n.contentDescription)
              .map { it.toString().trim() }
              .filter { it.isNotEmpty() }
              .joinToString(" ")
              .lowercase()
            val candidateSource = if (visibleLabel.isNotEmpty()) visibleLabel else viewId
            val words = candidateSource.split(Regex("[^a-z]+")).filter { it.isNotEmpty() }
            if (words.none { it in nonSubmitWords } && words.any { it in nearbySubmitWords }) {
              val rightBonus = if (r.centerX() >= fr.right - 24) 120 else 0
              val score = 1000 + rightBonus - dx - dy * 2 - (r.width() + r.height()) / 20
              if (score > bestScore) {
                bestScore = score
                best = n
              }
            }
          }
        }
      }
      for (i in 0 until n.childCount) n.getChild(i)?.let { stack.add(it) }
    }
    return best
  }

  fun awaitFocusedEditable(maxMs: Long = 500): DiveElement? {
    val deadline = System.currentTimeMillis() + maxMs
    while (true) {
      focusedEditable()?.let {
        markOwnType()
        return it
      }
      if (System.currentTimeMillis() >= deadline) return null
      try { Thread.sleep(25) } catch (_: InterruptedException) { return null }
    }
  }

  fun awaitEditableClosed(maxMs: Long = 600) {
    val deadline = System.currentTimeMillis() + maxMs
    while (System.currentTimeMillis() < deadline) {
      if (focusedEditable() == null) return
      try { Thread.sleep(25) } catch (_: InterruptedException) { return }
    }
  }

  fun goHome(): Boolean {
    markOwnAction()
    CompanionStatus.reportAction("Home", "1ms")
    return performGlobalAction(GLOBAL_ACTION_HOME)
  }

  fun goBack(): Boolean {
    markOwnAction()
    CompanionStatus.reportAction("Back", "1ms")
    return performGlobalAction(GLOBAL_ACTION_BACK)
  }

  fun openRecents(): Boolean {
    markOwnAction()
    CompanionStatus.reportAction("Recents", "1ms")
    return performGlobalAction(GLOBAL_ACTION_RECENTS)
  }

  /**
   * Rapid multi-fling scroll to the bottom or top of a browser page or list.
   * Stops immediately on `shouldStop()`, user touch takeover, or when both the Accessibility
   * tree signature and FrameRing 96x60 visual diff converge (< 1.1% change).
   */
  suspend fun scrollToEdge(
    toBottom: Boolean,
    maxSwipes: Int = 8,
    sinceElapsed: Long = SystemClock.elapsedRealtime(),
    shouldStop: () -> Boolean = { false },
  ): Boolean {
    markOwnAction()
    val w = screenWidth
    val h = screenHeight
    val swipeDir = if (toBottom) "up" else "down"
    val label = if (toBottom) "Scroll to bottom" else "Scroll to top"
    CompanionStatus.reportAction(label, "1ms")

    var anyOk = false
    var unchangedStreak = 0
    var prevSig = uiSignature()

    for (step in 1..maxSwipes) {
      if (shouldStop() || didUserInterveneSince(sinceElapsed)) break
      val cx = w / 2f
      val (sy, ey) = if (toBottom) {
        (h * 0.80f) to (h * 0.18f)
      } else {
        (h * 0.22f) to (h * 0.82f)
      }
      touchIndicator?.swipe(cx, sy, cx, ey, durationMs = 115L)
      val ok = gesture(path(cx, sy, cx, ey), 115L)
      if (!ok) break
      anyOk = true
      kotlinx.coroutines.delay(135L)

      if (shouldStop() || didUserInterveneSince(sinceElapsed)) break
      val nowSig = uiSignature()
      if (nowSig == prevSig) {
        // In WebViews/browsers, A11y tree may stay static while pixels scroll; check visual diff!
        touchIndicator?.setHiddenForCapture(true)
        statusPill?.setHiddenForCapture(true)
        val settledVisually = try {
          val shot = takeShot()
          if (shot != null) {
            FrameRing.pushAndClone(shot, nowSig).recycle()
            val flowStatic = FrameRing.lastMotionFlow.direction == FrameRing.MotionDirection.STATIC
            step >= 2 && (flowStatic || FrameRing.lastVisualDiffPct < 1.1f)
          } else {
            unchangedStreak >= 1
          }
        } finally {
          touchIndicator?.setHiddenForCapture(false)
          statusPill?.setHiddenForCapture(false)
        }
        if (settledVisually) break
        unchangedStreak++
        if (unchangedStreak >= 2) break
      } else {
        unchangedStreak = 0
        prevSig = nowSig
      }
    }
    return anyOk
  }

  fun focusedEditable(): DiveElement? {
    val root = rootInActiveWindow ?: return null
    val pkg = root.packageName?.toString()
    if (pkg == packageName || NavigationGuard.isBlockedSecurityPackage(pkg)) return null
    val target = findFocusedEditable(root) ?: return null
    if (DiveInputEditor.isSensitiveNode(target)) return null
    val r = Rect()
    target.getBoundsInScreen(r)
    val cls = (target.className?.toString() ?: "").substringAfterLast('.')
    val showingHint = target.isShowingHintText
    val rawTargetText = target.text?.toString()
    val hint = cleanText((target.hintText ?: if (showingHint) rawTargetText else null)?.toString(), 48)
    val desc = cleanText(target.contentDescription?.toString(), 48)
    val text = if (showingHint) "" else cleanText(rawTargetText, 60)
    val label = firstNonBlank(hint, desc, text, "Text field")
    val value = text.takeIf { it.isNotEmpty() && !it.equals(hint, ignoreCase = true) && !it.equals(desc, ignoreCase = true) }.orEmpty()
    val sw = screenWidth
    val sh = screenHeight
    val clamped = clampVisibleBounds(r.left, r.top, r.right, r.bottom, sw, sh, minVisiblePct = 20)
      ?: return null
    val left = clamped[0]
    val top = clamped[1]
    val right = clamped[2]
    val bottom = clamped[3]
    return DiveElement(
      index = -1,
      kind = cls.ifEmpty { "EditText" },
      label = label,
      cx = (left + right) / 2,
      cy = (top + bottom) / 2,
      editable = true,
      clickable = true,
      enabled = target.isEnabled,
      value = value,
      left = left,
      top = top,
      right = right,
      bottom = bottom,
      identifier = (target.viewIdResourceName ?: "").substringAfterLast('/').take(32),
    )
  }

  fun uiSignature(): String {
    val root = rootInActiveWindow ?: return "none"
    val pkg = root.packageName?.toString().orEmpty()
    if (pkg == packageName) return "self:${root.windowId}"
    val state = quickState(root)
    val focus = focusedEditable()
    val winCount = try {
      windows.count { it.type != AccessibilityWindowInfo.TYPE_INPUT_METHOD }
    } catch (_: Exception) { 0 }
    return "$pkg|${root.windowId}|${state.sig}|${state.nodes}|${focus?.label}|${focus?.value}|$winCount"
  }

  suspend fun awaitSettled(
    beforeSig: String,
    minWaitMs: Long = DeviceTimerCalibrator.settleMinWaitMs(),
    maxWaitMs: Long = 420,
  ) {
    val started = System.currentTimeMillis()
    val deadline = started + maxWaitMs
    var seenSeq = settleSignal.seq()
    var prev = uiSignature()
    var changed = prev != beforeSig
    if (!changed) {
      val waitMs = (deadline - System.currentTimeMillis()).coerceAtLeast(0L)
      val firstHit = settleSignal.awaitChangeAfter(
        afterSeq = seenSeq,
        timeoutMs = waitMs.coerceAtMost(minWaitMs.coerceAtLeast(DeviceTimerCalibrator.MIN_SETTLE_POLL_MS)),
      )
      if (firstHit != null) {
        seenSeq = firstHit
        prev = uiSignature()
        changed = prev != beforeSig
      }
    }
    var stable = if (changed) 0 else 1
    while (System.currentTimeMillis() < deadline) {
      val remaining = (deadline - System.currentTimeMillis()).coerceAtLeast(0L)
      if (remaining == 0L) break
      val nextHit = settleSignal.awaitChangeAfter(seenSeq, remaining.coerceAtMost(32L))
      val cur = uiSignature()
      if (cur != beforeSig) changed = true
      if (nextHit != null) {
        seenSeq = nextHit
        if (cur == prev) stable++ else stable = 0
        prev = cur
        if (changed && stable >= 1) break
      } else {
        if (cur == prev) break
        prev = cur
        stable = 0
      }
    }
    PerfAnalytics.addSettle((System.currentTimeMillis() - started).toDouble())
    prefetchSettledWindowAsync()
  }

  private val linkHandlerCache = mutableMapOf<String, Boolean>()

  fun foregroundPackage(): String? = rootInActiveWindow?.packageName?.toString()

  fun handlesWebLinks(pkg: String): Boolean {
    linkHandlerCache[pkg]?.let { return it }
    val result = try {
      val view = Intent(Intent.ACTION_VIEW, android.net.Uri.parse("https://example.com")).apply {
        addCategory(Intent.CATEGORY_BROWSABLE)
        addCategory(Intent.CATEGORY_DEFAULT)
        setPackage(pkg)
      }
      packageManager.queryIntentActivities(view, PackageManager.MATCH_ALL).any {
        it.activityInfo?.packageName == pkg
      }
    } catch (_: Exception) { false }
    linkHandlerCache[pkg] = result
    Log.d(TAG, "link handler $pkg -> $result")
    return result
  }

  fun foregroundHandlesWebLinks(): Boolean = foregroundPackage()?.let(::handlesWebLinks) == true

  fun findElementByLabel(query: String): DiveElement? {
    val q = normalizeMatch(query)
    if (q.isEmpty()) return null
    var best: DiveElement? = null
    var bestScore = 0
    for (el in collectElements(limit = 180, includeText = true)) {
      val label = normalizeMatch(el.label)
      if (label.isEmpty()) continue
      val score = when {
        label == q -> 120
        label.startsWith(q) || q.startsWith(label) -> 92
        label.contains(q) -> 68
        else -> {
          val words = q.split(' ').filter { it.length > 2 }
          if (words.isNotEmpty() && words.any { label.contains(it) }) 40 else 0
        }
      }
      if (score <= 0) continue
      val total = score + (if (el.actionable) 18 else 0) + (if (el.enabled) 2 else -10)
      if (total > bestScore) {
        bestScore = total
        best = el
      }
    }
    return best?.copy(index = -1)
  }

  fun tapElementByLabel(query: String): Boolean {
    val el = findElementByLabel(query) ?: return false
    return clickElement(el)
  }

  fun elementNear(
    els: List<DiveElement>,
    x: Double,
    y: Double,
    tol: Int = 80,
    cropTop: Int = 0,
    cropHeight: Int = 0,
    cropLeft: Int = 0,
    cropWidth: Int = 0,
  ): DiveElement? {
    val sw = screenWidth
    val sh = screenHeight
    val (pxF, pyF) = unprojectSomPoint(
      normX = x,
      normY = y,
      fullW = sw,
      fullH = sh,
      cropTop = cropTop,
      cropHeight = if (cropHeight > 0) cropHeight else sh,
      cropLeft = cropLeft,
      cropWidth = if (cropWidth > 0) cropWidth else sw,
    )
    val px = pxF.toDouble()
    val py = pyF.toDouble()
    val actionable = els.filter { it.actionable }
    val inside = actionable
      .filter { px >= it.left && px <= it.right && py >= it.top && py <= it.bottom }
      .minByOrNull { it.area }
    if (inside != null) return inside
    val radius = tol * max(sw, sh) / 1000.0
    return actionable.minByOrNull {
      val dx = it.cx - px
      val dy = it.cy - py
      dx * dx + dy * dy
    }?.takeIf {
      val dx = it.cx - px
      val dy = it.cy - py
      dx * dx + dy * dy <= radius * radius
    }
  }

  @Volatile var lastShotW = 0
    private set
  @Volatile var lastShotH = 0
    private set

  private data class LauncherApp(val pkg: String, val label: String, val intent: Intent)
  @Volatile private var appIndex: List<LauncherApp>? = null

  private fun buildAppIndex(): List<LauncherApp> {
    val launcher = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER)
    val seen = mutableSetOf<String>()
    val out = mutableListOf<LauncherApp>()
    for (ri in packageManager.queryIntentActivities(launcher, 0)) {
      val pkg = ri.activityInfo?.packageName ?: continue
      if (!seen.add(pkg)) continue
      val label = ri.loadLabel(packageManager).toString().trim()
      if (label.isEmpty()) continue
      val launch = packageManager.getLaunchIntentForPackage(pkg)
        ?: Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER).setPackage(pkg)
      out.add(LauncherApp(pkg, label, launch))
    }
    return out
  }

  private fun startAndSettle(intent: Intent) = withOwnAction(alsoTypes = false) {
    val expectedPkg = resolveExpectedPackage(intent)
    val beforeRoot = rootInActiveWindow
    val beforePkg = beforeRoot?.packageName?.toString()
    val beforeWin = beforeRoot?.windowId ?: -1
    val beforeSig = quickSignature(beforeRoot)
    val startedAt = System.currentTimeMillis()
    startActivity(intent)
    val deadline = startedAt + 1200
    var targetSeen = false
    var seenAt = 0L
    var lastSig = ""
    var stable = 0
    while (System.currentTimeMillis() < deadline) {
      val r = rootInActiveWindow
      if (r != null) {
        val pkg = r.packageName?.toString()
        val state = quickState(r)
        val samePlace = pkg == beforePkg && (beforeWin == -1 || r.windowId == beforeWin)
        val changed = !samePlace || (state.sig.isNotEmpty() && state.sig != beforeSig)
        val sameLauncher = intent.action == Intent.ACTION_MAIN && pkg == beforePkg
        val targetHere = when {
          expectedPkg != null -> pkg == expectedPkg && (changed || sameLauncher)
          else -> changed
        }
        if (targetHere) {
          if (!targetSeen) {
            targetSeen = true
            seenAt = System.currentTimeMillis()
          }
          val now = System.currentTimeMillis()
          if (state.sig.isNotEmpty()) {
            if (state.sig == lastSig) stable++ else { lastSig = state.sig; stable = 0 }
            val enough = if (state.texts >= 2) stable >= 2 else stable >= 4
            if (enough && now - seenAt >= 40) {
              markOwnAction()
              PerfAnalytics.addSettle((now - startedAt).toDouble())
              prefetchSettledWindowAsync()
              Log.d(TAG, "settled in ${now - startedAt}ms pkg=${pkg ?: "?"} texts=${state.texts} nodes=${state.nodes}")
              return@withOwnAction
            }
          } else {
            stable = 0
            if (now - seenAt >= 180) {
              markOwnAction()
              PerfAnalytics.addSettle((now - startedAt).toDouble())
              Log.d(TAG, "settled (empty tree) in ${now - startedAt}ms pkg=${pkg ?: "?"} nodes=${state.nodes}")
              return@withOwnAction
            }
          }
        }
      }
      try { Thread.sleep(20) } catch (_: InterruptedException) { return@withOwnAction }
    }
    markOwnAction()
    val elapsed = System.currentTimeMillis() - startedAt
    PerfAnalytics.addSettle(elapsed.toDouble())
    Log.w(TAG, "settle timeout in ${elapsed}ms expected=${expectedPkg ?: "?"} root=${rootInActiveWindow?.packageName}")
  }

  private fun resolveExpectedPackage(intent: Intent): String? {
    intent.component?.packageName?.let { return it }
    intent.`package`?.let { return it }
    val resolved = try {
      packageManager.resolveActivity(intent, PackageManager.MATCH_DEFAULT_ONLY)
        ?: packageManager.resolveActivity(intent, 0)
    } catch (_: Exception) { null }
    val pkg = resolved?.activityInfo?.packageName ?: return null
    if (pkg.contains("resolver", ignoreCase = true) || pkg.contains("chooser", ignoreCase = true)) return null
    return pkg
  }

  private data class QuickState(val sig: String, val texts: Int, val nodes: Int)

  private fun quickState(root: AccessibilityNodeInfo?): QuickState {
    if (root == null) return QuickState("", 0, 0)
    val sb = StringBuilder()
    var texts = 0
    var nodes = 0
    fun walk(n: AccessibilityNodeInfo) {
      nodes++
      if (texts < 12) {
        val t = (n.text ?: n.contentDescription)?.toString()?.trim()
        if (!t.isNullOrEmpty()) { sb.append(t).append('|'); texts++ }
      }
      for (i in 0 until n.childCount) {
        if (nodes >= 160) break
        n.getChild(i)?.let { walk(it) }
      }
    }
    walk(root)
    return QuickState(sb.toString(), texts, nodes)
  }

  private fun quickSignature(root: AccessibilityNodeInfo?): String = quickState(root).sig

  private fun looksLikeUrl(q: String): Boolean {
    if (q.any { it.isWhitespace() }) return false
    if (q.startsWith("http://", true) || q.startsWith("https://", true) || q.startsWith("www.", true)) return true
    return Regex(
      "^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)+(?::\\d+)?(?:/\\S*)?$",
      RegexOption.IGNORE_CASE
    ).matches(q)
  }

  fun openUrl(raw: String, preferredPackage: String? = null): Boolean {
    markOwnAction()
    val q = raw.trim().removeSurrounding("\"").trim()
    if (q.isEmpty()) return false
    val url = if (q.startsWith("http://", true) || q.startsWith("https://", true)) q else "https://$q"
    val base = Intent(Intent.ACTION_VIEW, android.net.Uri.parse(url)).apply {
      addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
      addCategory(Intent.CATEGORY_BROWSABLE)
      addCategory(Intent.CATEGORY_DEFAULT)
    }
    val candidates = mutableListOf<Intent>()
    fun addPackage(pkg: String?) {
      if (pkg == null || pkg.contains("resolver", true) || pkg.contains("chooser", true)) return
      if (candidates.none { it.`package` == pkg }) candidates.add(Intent(base).setPackage(pkg))
    }
    addPackage(preferredPackage?.takeIf { handlesWebLinks(it) })
    val defaultPkg = try {
      packageManager.resolveActivity(Intent(base), PackageManager.MATCH_DEFAULT_ONLY)
        ?.activityInfo?.packageName
    } catch (_: Exception) { null }
    addPackage(defaultPkg)
    val resolved = try {
      packageManager.queryIntentActivities(Intent(base), PackageManager.MATCH_DEFAULT_ONLY)
        .mapNotNull { it.activityInfo }
        .firstOrNull {
          !it.packageName.contains("resolver", true) && !it.packageName.contains("chooser", true)
        }
    } catch (_: Exception) { null }
    if (resolved != null) {
      candidates.add(Intent(base).setComponent(
        android.content.ComponentName(resolved.packageName, resolved.name)
      ))
    }
    candidates.add(Intent(base))
    for (candidate in candidates) {
      try {
        startAndSettle(candidate)
        val opened = candidate.component?.packageName ?: candidate.`package` ?: defaultPkg
        if (opened != null) noteOpened(opened)
        Log.d(TAG, "openUrl $url pkg=${opened ?: "resolver"} explicit=${candidate.component != null}")
        return true
      } catch (e: Exception) {
        val who = candidate.component?.packageName ?: candidate.`package` ?: "implicit"
        Log.w(TAG, "openUrl attempt failed ($who): ${e.message}")
      }
    }
    Log.w(TAG, "openUrl failed for $url")
    return false
  }

  private val homeLauncherPkgs: Set<String> by lazy { resolveHomeLauncherPackages() }

  private fun resolveHomeLauncherPackages(): Set<String> {
    val pkgs = LinkedHashSet<String>()
    pkgs += DEFAULT_HOME_LAUNCHER_PKGS
    try {
      val home = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_HOME)
      for (ri in packageManager.queryIntentActivities(home, 0)) {
        val pkg = ri.activityInfo?.packageName
        if (!pkg.isNullOrBlank()) pkgs.add(pkg)
      }
    } catch (_: Exception) {}
    return pkgs
  }

  fun isForegroundHomeLauncher(): Boolean =
    isHomeLauncherPackage(foregroundPackage(), homeLauncherPkgs)

  fun findLauncherAppPackage(query: String): String? {
    val q = cleanAppQuery(query)
    if (q.isEmpty()) return null
    if (q.contains('.') && !q.contains(' ')) {
      try {
        if (packageManager.getLaunchIntentForPackage(q) != null) return q
      } catch (_: Exception) {}
    }
    return try {
      val apps = appIndex ?: buildAppIndex().also { appIndex = it }
      var bestPkg: String? = null
      var bestScore = 0
      for (app in apps) {
        val baseScore = scoreLauncherAppMatch(q, app.label, app.pkg)
        if (baseScore < MIN_APP_MATCH_SCORE) continue
        val recency = recentPkgs.indexOf(app.pkg).let { if (it < 0) 0 else (recentPkgs.size - it) * 5 }
        if (baseScore + recency > bestScore) {
          bestScore = baseScore + recency
          bestPkg = app.pkg
        }
      }
      bestPkg
    } catch (_: Exception) {
      null
    }
  }

  fun isKnownLauncherApp(query: String): Boolean {
    val q = cleanAppQuery(query)
    if (q.isEmpty()) return false
    return findLauncherAppPackage(q) != null || matchesSettingsPage(q) != null
  }

  /**
   * Compact, dynamically queried list of installed launcher app labels (recent first, then alphabetical)
   * so Gemma 4 can map any spoken language/script to the exact launcher label in the device UI language.
   */
  fun installedAppLabelsCsv(maxApps: Int = 80, excludePkg: String? = null): String {
    return try {
      val apps = appIndex ?: buildAppIndex().also { appIndex = it }
      if (apps.isEmpty()) return ""
      val recentOrder = recentPkgs.withIndex().associate { it.value to it.index }
      apps.asSequence()
        .filter { excludePkg == null || it.pkg != excludePkg }
        .sortedWith(
          compareBy<LauncherApp> { recentOrder[it.pkg] ?: Int.MAX_VALUE }
            .thenBy { it.label.lowercase() }
        )
        .map { it.label.trim() }
        .filter { it.isNotEmpty() }
        .distinctBy { it.lowercase() }
        .take(maxApps)
        .joinToString(", ")
    } catch (_: Exception) {
      ""
    }
  }

  fun openApp(query: String): Boolean {
    markOwnAction()
    val pm = packageManager
    val raw = query.trim().removeSurrounding("\"").trim()
    if (raw.isEmpty()) return false
    if (raw.contains('.') && !raw.contains(' ')) {
      try {
        pm.getLaunchIntentForPackage(raw)?.let {
          if (foregroundPackage() == raw) {
            noteOpened(raw)
            return true
          }
          it.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
          startAndSettle(it)
          noteOpened(raw)
          return true
        }
      } catch (_: Exception) {}
    }
    if (looksLikeUrl(raw) && openUrl(raw, preferredPackage = foregroundPackage()?.takeIf { handlesWebLinks(it) })) return true

    val q = cleanAppQuery(raw)
    if (q.isEmpty()) return false

    val apps = try {
      appIndex ?: buildAppIndex().also { appIndex = it }
    } catch (_: Exception) {
      emptyList()
    }

    // 1. Highest-scoring exact launcher label match (with generic package-segment affinity tie-breaker)
    //    wins before generic Android Settings deep-link keywords (e.g. SoundCloud vs Sound Settings).
    val exactApp = apps
      .map { app -> app to scoreLauncherAppMatch(q, app.label, app.pkg) }
      .filter { it.second >= 100 }
      .maxByOrNull { (app, score) ->
        val recency = recentPkgs.indexOf(app.pkg).let { if (it < 0) 0 else (recentPkgs.size - it) * 2 }
        score + recency
      }?.first
    if (exactApp != null && launchResolvedApp(exactApp)) return true

    // 2. Word-aligned Android Settings deep-link pages ("wifi settings", "bluetooth", "battery").
    val settingsAction = matchesSettingsPage(q)
    if (settingsAction != null) {
      try {
        startAndSettle(Intent(settingsAction).apply { addFlags(Intent.FLAG_ACTIVITY_NEW_TASK) })
        return true
      } catch (_: Exception) {}
    }

    // 3. Strict launcher app match (baseScore >= 60 required; recency NEVER promotes score == 0).
    var bestApp: LauncherApp? = null
    var bestScore = 0
    for (app in apps) {
      val baseScore = scoreLauncherAppMatch(q, app.label, app.pkg)
      if (baseScore < MIN_APP_MATCH_SCORE) continue
      val recency = recentPkgs.indexOf(app.pkg).let { if (it < 0) 0 else (recentPkgs.size - it) * 5 }
      if (baseScore + recency > bestScore) {
        bestScore = baseScore + recency
        bestApp = app
      }
    }
    if (bestApp != null && launchResolvedApp(bestApp)) return true
    return false
  }

  private fun launchResolvedApp(chosen: LauncherApp): Boolean {
    return try {
      CompanionStatus.reportAction("Open \"${chosen.label}\"")
      if (foregroundPackage() == chosen.pkg) {
        noteOpened(chosen.pkg)
        return true
      }
      val intent = Intent(chosen.intent).apply {
        addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
      }
      startAndSettle(intent)
      noteOpened(chosen.pkg)
      true
    } catch (_: Exception) {
      false
    }
  }

  private fun collectLiveNonSensitiveTexts(targetEl: DiveElement? = null): List<String> {
    val out = ArrayList<String>(32)
    if (targetEl != null) {
      val node = findLiveNodeForElement(targetEl)
      if (node != null && !DiveInputEditor.isSensitiveNode(node)) {
        val fullText = node.text?.toString()?.trim().orEmpty()
        val fullDesc = node.contentDescription?.toString()?.trim().orEmpty()
        if (fullText.isNotEmpty() && !node.isShowingHintText) out.add(fullText)
        if (fullDesc.isNotEmpty() && fullDesc != fullText) out.add(fullDesc)
      }
      return out
    }
    for (root in activeRoots()) {
      val stack = ArrayDeque<AccessibilityNodeInfo>()
      stack.add(root)
      var visited = 0
      while (stack.isNotEmpty() && visited++ < 320) {
        val n = stack.removeLast()
        if (!n.isVisibleToUser || DiveInputEditor.isSensitiveNode(n)) continue
        val t = if (n.isShowingHintText) "" else n.text?.toString()?.trim().orEmpty()
        val d = n.contentDescription?.toString()?.trim().orEmpty()
        if (t.isNotEmpty() && !timestampLike.matches(t)) out.add(t)
        if (d.isNotEmpty() && d != t && !timestampLike.matches(d)) out.add(d)
        for (i in n.childCount - 1 downTo 0) n.getChild(i)?.let { stack.add(it) }
      }
    }
    return out
  }

  /**
   * Issue 2 Atomic OS Copy (1ms, zero pixel long-press or selection handles):
   * Reads directly from `ObservedTree` / live non-sensitive Accessibility nodes and stores
   * into both the 120-second volatile RAM `Scratchpad` and Android's `ClipboardManager`.
   */
  fun copyFromScreen(
    elements: List<DiveElement>,
    focusedField: DiveElement?,
    index: Int? = null,
    pattern: Scratchpad.CopyPattern = Scratchpad.CopyPattern.ALL,
  ): String? {
    markOwnAction()
    if (!isDeviceInteractiveAndUnlocked()) return null
    if (NavigationGuard.isBlockedSecurityPackage(foregroundPackage())) return null

    val targetEl = if (index != null) elements.firstOrNull { it.index == index } else null
    val liveTexts = collectLiveNonSensitiveTexts(targetEl)
    val copied = when {
      index != null && liveTexts.isNotEmpty() -> {
        if (pattern == Scratchpad.CopyPattern.ALL) liveTexts.first()
        else Scratchpad.extractPatternFromTexts(pattern, liveTexts)
      }
      index == null && pattern != Scratchpad.CopyPattern.ALL && liveTexts.isNotEmpty() -> {
        Scratchpad.extractPatternFromTexts(pattern, liveTexts)
          ?: Scratchpad.extractFromElements(pattern, elements, focusedField, null)
      }
      else -> Scratchpad.extractFromElements(pattern, elements, focusedField, index)
    }?.trim()?.takeIf { it.isNotEmpty() } ?: return null

    Scratchpad.write(copied, pattern)
    try {
      val cm = getSystemService(android.content.ClipboardManager::class.java)
      cm?.setPrimaryClip(android.content.ClipData.newPlainText("GemmaDive", copied))
    } catch (e: Exception) {
      Log.w(TAG, "system clipboard write failed (Scratchpad still holds text): ${e.message}")
    }
    CompanionStatus.reportAction("Copy", "1ms")
    return copied
  }

  /**
   * Issue 2 Atomic OS Paste (1ms):
   * Focuses target field if needed and commits `Scratchpad` RAM text directly via `DiveInputEditor`
   * (bypassing Android 10+ background clipboard read blocks), falling back to IME/A11y paste.
   */
  fun pasteText(
    elements: List<DiveElement> = emptyList(),
    targetIndex: Int? = null,
  ): Boolean = withOwnAction(alsoTypes = true) {
    if (!isDeviceInteractiveAndUnlocked()) return@withOwnAction false
    if (NavigationGuard.isBlockedSecurityPackage(foregroundPackage())) return@withOwnAction false

    if (targetIndex != null) {
      val el = elements.firstOrNull { it.index == targetIndex } ?: return@withOwnAction false
      clickElement(el)
      awaitFocusedEditable(180)
    } else if (focusedEditable() == null) {
      val singleField = elements.firstOrNull { it.editable && it.enabled }
      if (singleField != null) {
        clickElement(singleField)
        awaitFocusedEditable(160)
      }
    }

    val root = rootInActiveWindow
    val targetNode = root?.let { findFocusedEditable(it) ?: findEditable(it) }
    if (targetNode != null && DiveInputEditor.isSensitiveNode(targetNode)) {
      Log.w(TAG, "blocked pasting into sensitive/password field")
      return@withOwnAction false
    }

    val scratchText = Scratchpad.readIfFresh()
    if (!scratchText.isNullOrEmpty()) {
      if (DiveInputEditor.commitText(this, targetNode, scratchText)) {
        CompanionStatus.reportAction("Paste", "1ms")
        return@withOwnAction true
      }
    }

    val sysClip = try {
      val cm = getSystemService(android.content.ClipboardManager::class.java)
      val item = cm?.primaryClip?.takeIf { it.itemCount > 0 }?.getItemAt(0)
      item?.coerceToText(this)?.toString()?.takeIf { it.isNotEmpty() }
    } catch (_: Exception) {
      null
    }
    if (!sysClip.isNullOrEmpty() && DiveInputEditor.commitText(this, targetNode, sysClip)) {
      Scratchpad.write(sysClip)
      CompanionStatus.reportAction("Paste", "1ms")
      return@withOwnAction true
    }

    if (DiveInputEditor.performImePaste(this, targetNode)) {
      CompanionStatus.reportAction("Paste", "1ms")
      return@withOwnAction true
    }
    if (targetNode != null && targetNode.performAction(AccessibilityNodeInfo.ACTION_PASTE)) {
      CompanionStatus.reportAction("Paste", "1ms")
      return@withOwnAction true
    }
    false
  }

  /** Issue 2 Atomic OS Clear (1ms, zero backspace loops). */
  fun clearFieldText(
    elements: List<DiveElement> = emptyList(),
    targetIndex: Int? = null,
  ): Boolean = withOwnAction(alsoTypes = true) {
    if (!isDeviceInteractiveAndUnlocked()) return@withOwnAction false
    if (NavigationGuard.isBlockedSecurityPackage(foregroundPackage())) return@withOwnAction false

    if (targetIndex != null) {
      val el = elements.firstOrNull { it.index == targetIndex } ?: return@withOwnAction false
      clickElement(el)
      awaitFocusedEditable(160)
    }
    val root = rootInActiveWindow
    val targetNode = root?.let { findFocusedEditable(it) ?: findEditable(it) }
    val ok = DiveInputEditor.clearText(this, targetNode)
    if (ok) CompanionStatus.reportAction("Clear text", "1ms")
    ok
  }

  /** Issue 2 Atomic OS Replace (1ms selectAll + commitText). */
  fun replaceFieldText(
    newText: String,
    elements: List<DiveElement> = emptyList(),
    targetIndex: Int? = null,
  ): Boolean = withOwnAction(alsoTypes = true) {
    if (!isDeviceInteractiveAndUnlocked()) return@withOwnAction false
    if (NavigationGuard.isBlockedSecurityPackage(foregroundPackage())) return@withOwnAction false

    if (targetIndex != null) {
      val el = elements.firstOrNull { it.index == targetIndex } ?: return@withOwnAction false
      clickElement(el)
      awaitFocusedEditable(160)
    } else if (focusedEditable() == null) {
      elements.firstOrNull { it.editable && it.enabled }?.let {
        clickElement(it)
        awaitFocusedEditable(160)
      }
    }
    val root = rootInActiveWindow
    val targetNode = root?.let { findFocusedEditable(it) ?: findEditable(it) }
    val ok = DiveInputEditor.replaceAllText(this, targetNode, newText)
    if (ok) CompanionStatus.reportAction("Replace text", "1ms")
    ok
  }

  /** Issue 2 Atomic Long-Press: direct `ACTION_LONG_CLICK` (0ms) with 620ms touch-hold fallback. */
  fun longPressElement(el: DiveElement): Boolean {
    markOwnAction()
    val display = el.label.substringBefore(" \u00B7 ").ifBlank { el.identifier.ifBlank { el.kind } }
    CompanionStatus.reportAction("Hold \"$display\"")
    val node = findLiveNodeForElement(el)
    if (node != null && node.isLongClickable) {
      touchIndicator?.tap(el.cx.toFloat(), el.cy.toFloat())
      if (node.performAction(AccessibilityNodeInfo.ACTION_LONG_CLICK)) return true
    } else if (node != null && node.performAction(AccessibilityNodeInfo.ACTION_LONG_CLICK)) {
      touchIndicator?.tap(el.cx.toFloat(), el.cy.toFloat())
      return true
    }
    touchIndicator?.tap(el.cx.toFloat(), el.cy.toFloat())
    return gesture(path(el.cx.toFloat(), el.cy.toFloat(), el.cx.toFloat(), el.cy.toFloat()), 620L)
  }

  /** Issue 2 Atomic Share: direct `Intent.ACTION_SEND` (targeted or chooser) or visible Share button. */
  fun shareCurrentContent(
    elements: List<DiveElement>,
    focusedField: DiveElement?,
    targetApp: String? = null,
  ): Boolean {
    markOwnAction()
    val scratch = Scratchpad.readIfFresh()
    val linkOnScreen = Scratchpad.extractFromElements(Scratchpad.CopyPattern.LINK, elements, focusedField)
    val payload = scratch ?: linkOnScreen
    val targetPkg = targetApp?.takeIf { it.isNotBlank() }?.let(::findLauncherAppPackage)

    if (!targetApp.isNullOrBlank() && !payload.isNullOrBlank()) {
      try {
        val send = Intent(Intent.ACTION_SEND).apply {
          type = "text/plain"
          putExtra(Intent.EXTRA_TEXT, payload)
          addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
          if (targetPkg != null) setPackage(targetPkg)
        }
        val launch = if (targetPkg != null) {
          send
        } else {
          Intent.createChooser(send, "Share").addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        CompanionStatus.reportAction("Share")
        startAndSettle(launch)
        if (targetPkg != null) noteOpened(targetPkg)
        return true
      } catch (e: Exception) {
        Log.w(TAG, "targeted share failed: ${e.message}")
      }
    }

    val shareBtn = elements.firstOrNull { el ->
      el.actionable && el.enabled &&
        Regex("\\bshare\\b", RegexOption.IGNORE_CASE).containsMatchIn("${el.label} ${el.identifier}")
    }
    if (shareBtn != null && scratch == null) {
      return clickElement(shareBtn)
    }

    if (!payload.isNullOrBlank()) {
      return try {
        val send = Intent(Intent.ACTION_SEND).apply {
          type = "text/plain"
          putExtra(Intent.EXTRA_TEXT, payload)
        }
        val chooser = Intent.createChooser(send, "Share").apply {
          addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        CompanionStatus.reportAction("Share")
        startAndSettle(chooser)
        true
      } catch (_: Exception) {
        shareBtn?.let(::clickElement) ?: false
      }
    }

    return shareBtn?.let(::clickElement) ?: false
  }

  /**
   * Issue 2 Compound Search (`search QUERY` in ~160ms):
   * Focuses/taps the search bar or search icon, waits up to 180ms for focus, replaces/commits
   * `query`, and triggers IME Search / Enter in a single turn.
   */
  /**
   * Submit IME Search/Go action strictly via Editor/IME keyboard action without clicking
   * arbitrary nearby app buttons (such as filter chips like "Links" or chat "Send" buttons).
   */
  private fun submitSearchImeOnly(targetNode: AccessibilityNodeInfo?): Boolean {
    val root = rootInActiveWindow ?: return false
    val beforeSig = quickSignature(root)
    val beforeFocus = focusedEditable()
    val hadFocus = beforeFocus != null
    val beforeValue = beforeFocus?.value?.trim().orEmpty()
    if (DiveInputEditor.performImeEnter(this, targetNode)) {
      if (awaitSubmitEffect(beforeSig, beforeValue, hadFocus, 220)) return true
    }
    if (targetNode != null && targetNode.performAction(
        AccessibilityNodeInfo.AccessibilityAction.ACTION_IME_ENTER.id
      )
    ) {
      Log.d(TAG, "search submit via ACTION_IME_ENTER")
      if (awaitSubmitEffect(beforeSig, beforeValue, hadFocus, 220)) return true
    }
    val searchImeWords = setOf("search", "go", "done", "enter")
    try {
      for (w in windows) {
        if (w.type == AccessibilityWindowInfo.TYPE_INPUT_METHOD) {
          val key = w.root?.let { imeRoot ->
            val stack = ArrayDeque<AccessibilityNodeInfo>()
            stack.add(imeRoot)
            var hit: AccessibilityNodeInfo? = null
            while (stack.isNotEmpty() && hit == null) {
              val n = stack.removeLast()
              val txt = (n.text ?: n.contentDescription)?.toString()?.trim()?.lowercase().orEmpty()
              val toks = txt.split(Regex("[^a-z]+")).filter { it.isNotEmpty() }
              if (n.isClickable && n.isVisibleToUser && toks.any { it in searchImeWords }) {
                hit = n
              } else {
                for (i in 0 until n.childCount) n.getChild(i)?.let { stack.add(it) }
              }
            }
            hit
          }
          if (key != null) {
            markOwnAction()
            markOwnType()
            if (key.performAction(AccessibilityNodeInfo.ACTION_CLICK)) return true
          }
        }
      }
    } catch (_: Exception) {}
    return false
  }

  fun executeCompoundSearch(
    query: String,
    elements: List<DiveElement>,
    focusedField: DiveElement?,
    submitIme: Boolean = true,
  ): Boolean = withOwnAction(alsoTypes = true) {
    val q = query.trim()
    if (q.isEmpty()) return@withOwnAction false
    if (!isDeviceInteractiveAndUnlocked()) return@withOwnAction false
    if (NavigationGuard.isBlockedSecurityPackage(foregroundPackage())) return@withOwnAction false

    var readyFocus = (focusedField ?: focusedEditable())?.takeIf { isSearchOrAddressField(it) }
    var clickedSearchControl: DiveElement? = null
    if (readyFocus == null) {
      val searchControl = (findBestSearchControl(elements)
        ?: InAppTabResolver.findBestInAppControl("search", elements, foregroundLabel())?.first)
        ?.takeIf { !isComposeOrMessageField(it) }
        ?: return@withOwnAction false
      clickedSearchControl = searchControl
      clickElement(searchControl)
      readyFocus = awaitFocusedEditable(240) ?: awaitFocusedEditable(180)
      if (readyFocus == null && searchControl.editable) {
        readyFocus = searchControl
      }
    }
    if (readyFocus == null || isComposeOrMessageField(readyFocus)) {
      return@withOwnAction false
    }

    markOwnType()
    val root = rootInActiveWindow ?: return@withOwnAction false
    val targetNode = findFocusedEditable(root)
      ?: clickedSearchControl?.takeIf { it.editable }?.let { findLiveNodeForElement(it) }
      ?: findLiveNodeForElement(readyFocus)
      ?: return@withOwnAction false
    if (DiveInputEditor.isSensitiveNode(targetNode)) return@withOwnAction false

    val typedOk = DiveInputEditor.replaceAllText(this, targetNode, q) ||
      DiveInputEditor.commitText(this, targetNode, q)
    if (!typedOk) return@withOwnAction false

    CompanionStatus.reportAction("Search \"$q\"")
    if (submitIme) {
      submitSearchImeOnly(targetNode)
    }
    true
  }

  companion object {
    const val SOM_MAX_SHORT_EDGE = 720
    const val SOM_FAST_SHORT_EDGE = 576
    const val SOM_FAST_MAX_ACTIONABLE = 36
    const val RICH_WEB_CONTROL_THRESHOLD = 8
    const val MIN_APP_MATCH_SCORE = 60

    private val DEFAULT_HOME_LAUNCHER_PKGS = setOf(
      "com.sec.android.app.launcher",
      "com.google.android.apps.nexuslauncher",
      "com.android.launcher",
      "com.android.launcher3",
      "com.miui.home",
      "com.oppo.launcher",
      "net.oneplus.launcher",
    )

    @Volatile var instance: ControlService? = null
      private set

    fun countLabeledClickableControls(elements: List<DiveElement>): Int =
      elements.count { it.clickable && it.enabled && it.label.isNotBlank() }

    fun cleanAppQuery(raw: String): String =
      raw.trim().removeSurrounding("\"").trim('"', '\'', '\u201c', '\u201d')
        .replace(Regex("^(?:the|a|an)\\s+", RegexOption.IGNORE_CASE), "")
        .replace(Regex("\\s+(?:app|application)$", RegexOption.IGNORE_CASE), "")
        .replace(Regex("\\s+"), " ")
        .trim()

    fun isHomeLauncherPackage(pkg: String?, knownHomePkgs: Set<String> = emptySet()): Boolean {
      val p = pkg?.trim()?.lowercase().orEmpty()
      if (p.isEmpty()) return false
      if (p in DEFAULT_HOME_LAUNCHER_PKGS || knownHomePkgs.any { it.equals(p, ignoreCase = true) }) {
        return true
      }
      return p.endsWith(".launcher") || p.endsWith(".launcher3") || p.contains(".launcher.")
    }

    /**
     * Pure, unit-testable launcher app scorer (0..100).
     * Requires >= `MIN_APP_MATCH_SCORE` (60) to launch an app so non-app names like
     * `"bapu zimidar"` score 0 and are NEVER promoted by `recentPkgs` recency bonuses.
     */
    fun scoreLauncherAppMatch(query: String, appLabel: String, appPkg: String): Int {
      val q = cleanAppQuery(query).lowercase()
      val l = appLabel.trim().lowercase().replace(Regex("\\s+"), " ")
      if (q.length < 2 || l.isEmpty()) return 0
      if (l == q) {
        val compact = q.replace(" ", "")
        val segs = appPkg.lowercase().split('.')
        val pkgAffinity = when {
          segs.any { it == compact || it == compact.removeSuffix("s") } -> 10
          compact.length >= 4 && segs.any { it.contains(compact) } -> 4
          else -> 0
        }
        return 100 + pkgAffinity
      }

      val lWords = l.split(' ').filter { it.isNotEmpty() }
      val qWords = q.split(' ').filter { it.isNotEmpty() }

      // Query is a whole word inside a multi-word app label (e.g. "messages" -> "Samsung Messages", "chrome" -> "Google Chrome")
      if (qWords.size == 1 && q.length >= 3 && lWords.any { it == q }) return 82

      // Label starts with query word/prefix ("whatsapp" -> "WhatsApp Business")
      if (q.length >= 4 && (l.startsWith("$q ") || l.startsWith(q))) return 74

      // Multi-word query where EVERY word matches the app label ("google maps", "samsung messages", "play store")
      if (qWords.size >= 2 && qWords.all { qw ->
          qw.length >= 2 && lWords.any { lw -> lw == qw || (qw.length >= 4 && lw.startsWith(qw)) }
        }
      ) {
        return 78
      }

      // Single-token exact package segment match (only when >= 4 chars, e.g. "whatsapp" -> com.whatsapp)
      if (qWords.size == 1 && q.length >= 4) {
        val pkgSegments = appPkg.lowercase().split('.')
        if (pkgSegments.any { it == q }) return 64
      }

      return 0
    }

    fun matchesSettingsPage(query: String): String? {
      val q = query.trim().lowercase()
      if (q.isEmpty()) return null
      for ((keys, action) in SETTINGS_PAGES) {
        val matched = keys.any { key ->
          Regex("(?<![a-z0-9])${Regex.escape(key.lowercase())}(?:s)?(?![a-z0-9])").containsMatchIn(q)
        }
        if (matched) return action
      }
      return null
    }

    private val COMPOSE_FIELD_REGEX = Regex(
      "(?:^|[\\s_/.-])(?:message|messages|msg|reply|comment|comments|compose|caption|chat_input|chat_text_edit|entry|post_text|tweet|mail_body)(?:$|[\\s_/.-])",
      RegexOption.IGNORE_CASE,
    )
    private val SEARCH_OR_URL_FIELD_REGEX = Regex(
      "(?:^|[\\s_/.-])(?:search|menuitem_search|search_bar|search_box|search_input|search_src_text|find|filter|query|lookup|url|url_bar|address|omnibox|explore)(?:$|[\\s_/.-])",
      RegexOption.IGNORE_CASE,
    )

    /** True when an editable or control is a message/comment/reply compose box (never a Search bar). */
    fun isComposeOrMessageField(el: DiveElement?): Boolean {
      if (el == null) return false
      val combined = "${el.label} ${el.identifier}"
      return COMPOSE_FIELD_REGEX.containsMatchIn(combined) &&
        !SEARCH_OR_URL_FIELD_REGEX.containsMatchIn(combined)
    }

    /** True only when `el` is an editable Search, Filter, or URL/Address input (never a chat compose field). */
    fun isSearchOrAddressField(el: DiveElement?): Boolean {
      if (el == null || !el.editable) return false
      if (isComposeOrMessageField(el)) return false
      return findBestSearchControl(listOf(el)) != null ||
        SEARCH_OR_URL_FIELD_REGEX.containsMatchIn("${el.label} ${el.identifier}")
    }

    private val SEARCH_ID_REGEX = Regex(
      "(?:^|_)(?:search|menuitem_search|search_bar|search_box|search_input|search_src_text|url_bar|omnibox)(?:_|$)",
      RegexOption.IGNORE_CASE,
    )
    private val SEARCH_LABEL_REGEX = Regex(
      "\\b(?:search|find|type\\s+url|enter\\s+address|ask\\s+meta\\s+ai\\s+or\\s+search)\\b",
      RegexOption.IGNORE_CASE,
    )
    private val FILTER_CHIP_WORDS = setOf(
      "links", "photos", "videos", "unread", "audio", "documents", "gifs", "stickers", "polls",
    )

    fun findBestSearchControl(elements: List<DiveElement>): DiveElement? {
      var bestEl: DiveElement? = null
      var bestScore = 0
      for (i in elements.indices) {
        val el = elements[i]
        if (!el.enabled || !el.actionable || isComposeOrMessageField(el)) continue
        if (!el.editable && el.label.trim().lowercase() in FILTER_CHIP_WORDS) continue
        val idHit = el.identifier.isNotEmpty() && SEARCH_ID_REGEX.containsMatchIn(el.identifier)
        val labelHit = el.label.isNotEmpty() && SEARCH_LABEL_REGEX.containsMatchIn(el.label)
        if (!idHit && !labelHit) continue
        val score = (if (idHit) 70 else 0) +
          (if (labelHit) 60 else 0) +
          (if (el.editable) 25 else 0)
        if (score > bestScore) {
          bestScore = score
          bestEl = el
        }
      }
      return bestEl
    }

    /**
     * Compute safe top/bottom dead-margin crop (trimming static portrait status/navigation bars
     * without clipping any actionable control or its yellow Set-of-Mark badge) and select 576p
     * short-edge width when numbered yellow badges (>= 20px bold font) stay clean and uncrowded,
     * stepping up to 720p only on ultra-dense pages (> 36 actionable controls).
     */
    fun computeSomViewport(
      srcW: Int,
      srcH: Int,
      elements: List<DiveElement>,
    ): SomViewport {
      val w = srcW.coerceAtLeast(1)
      val h = srcH.coerceAtLeast(1)
      val actionable = elements.filter { it.actionable }
      val portrait = h > w && h >= 1200
      val defaultTopCrop = if (portrait) (h * 32) / 1000 else 0
      val defaultBottomCrop = if (portrait) (h * 38) / 1000 else 0
      val badgeHeadroom = (h * 28) / 1000
      val bottomPad = (h * 24) / 1000

      val safeTop = if (actionable.isEmpty()) {
        defaultTopCrop
      } else {
        val minTop = actionable.minOf { it.top }
        min(defaultTopCrop, (minTop - badgeHeadroom).coerceAtLeast(0))
      }
      val safeBottom = if (actionable.isEmpty()) {
        defaultBottomCrop
      } else {
        val maxBottom = actionable.maxOf { it.bottom }
        min(defaultBottomCrop, (h - maxBottom - bottomPad).coerceAtLeast(0))
      }
      val cropHeight = (h - safeTop - safeBottom).coerceIn(max(1, h / 2), h - safeTop)

      // Yellow Set-of-Mark badges enforce a crisp >= 20px bold font floor (`badgeHeight ~ 29px`)
      // even at 576p width; only step up to 720p when > 36 controls crowd the viewport.
      val targetShortEdge = if (actionable.size <= SOM_FAST_MAX_ACTIONABLE) {
        SOM_FAST_SHORT_EDGE
      } else {
        SOM_MAX_SHORT_EDGE
      }
      val (dstW, dstH) = computeSomDimensions(w, cropHeight, targetShortEdge)
      return SomViewport(
        cropTop = safeTop,
        cropHeight = cropHeight,
        dstW = dstW,
        dstH = dstH,
      )
    }

    /** Unproject 0..1000 Set-of-Mark coordinates from a cropped viewport back to native screen px. */
    /**
     * Clamp raw Accessibility bounds to the visible screen `[0..sw, 0..sh]`, rejecting
     * inverted/off-screen ViewPager ghost nodes and thin edge slivers (`< minVisiblePct%` visible).
     */
    fun clampVisibleBounds(
      rawLeft: Int,
      rawTop: Int,
      rawRight: Int,
      rawBottom: Int,
      screenW: Int,
      screenH: Int,
      minVisiblePct: Int = 35,
    ): IntArray? {
      val sw = screenW.coerceAtLeast(1)
      val sh = screenH.coerceAtLeast(1)
      val rawW = rawRight - rawLeft
      val rawH = rawBottom - rawTop
      if (rawW < 4 || rawH < 4) return null
      if (rawRight <= 0 || rawLeft >= sw || rawBottom <= 0 || rawTop >= sh) return null
      val left = rawLeft.coerceIn(0, sw)
      val top = rawTop.coerceIn(0, sh)
      val right = rawRight.coerceIn(0, sw)
      val bottom = rawBottom.coerceIn(0, sh)
      val visW = right - left
      val visH = bottom - top
      if (visW < 6 || visH < 6) return null
      if (visW * 100 < rawW * minVisiblePct || visH * 100 < rawH * minVisiblePct) return null
      return intArrayOf(left, top, right, bottom)
    }

    fun unprojectSomPoint(
      normX: Double,
      normY: Double,
      fullW: Int,
      fullH: Int,
      cropTop: Int = 0,
      cropHeight: Int = fullH,
      cropLeft: Int = 0,
      cropWidth: Int = fullW,
    ): Pair<Float, Float> {
      val w = fullW.coerceAtLeast(1)
      val h = fullH.coerceAtLeast(1)
      val effLeft = cropLeft.coerceIn(0, w - 1)
      val effW = cropWidth.takeIf { it > 0 }?.coerceIn(1, w - effLeft) ?: (w - effLeft)
      val effTop = cropTop.coerceIn(0, h - 1)
      val effH = cropHeight.takeIf { it > 0 }?.coerceIn(1, h - effTop) ?: (h - effTop)
      val px = (effLeft + normX * effW / 1000.0).toFloat().coerceIn(0f, (w - 1).coerceAtLeast(0).toFloat())
      val py = (effTop + normY * effH / 1000.0).toFloat().coerceIn(0f, (h - 1).coerceAtLeast(0).toFloat())
      return px to py
    }

    /**
     * Pure downscale geometry for Lane C Set-of-Mark frames (e.g. 1440x3120 -> 720x1560).
     * Never upscales frames whose short edge is already <= `maxShortEdge`.
     */
    fun computeSomDimensions(
      srcW: Int,
      srcH: Int,
      maxShortEdge: Int = SOM_MAX_SHORT_EDGE,
    ): Pair<Int, Int> {
      val w = srcW.coerceAtLeast(1)
      val h = srcH.coerceAtLeast(1)
      val shortEdge = min(w, h)
      if (shortEdge <= maxShortEdge) return w to h
      val scale = maxShortEdge.toFloat() / shortEdge.toFloat()
      val dstW = (w * scale + 0.5f).toInt().coerceAtLeast(1)
      val dstH = (h * scale + 0.5f).toInt().coerceAtLeast(1)
      return dstW to dstH
    }

    fun isEnabled(context: Context): Boolean {
      val manager = context.getSystemService(Context.ACCESSIBILITY_SERVICE) as? AccessibilityManager
        ?: return false
      val expected = ComponentName(context, ControlService::class.java)
      return manager.getEnabledAccessibilityServiceList(AccessibilityServiceInfo.FEEDBACK_ALL_MASK)
        .any { info ->
          val service = info.resolveInfo?.serviceInfo ?: return@any false
          service.packageName == expected.packageName && service.name == expected.className
        }
    }

    private val SETTINGS_PAGES = listOf(
      listOf("developer") to android.provider.Settings.ACTION_APPLICATION_DEVELOPMENT_SETTINGS,
      listOf("about phone", "device info", "android build", "build number") to android.provider.Settings.ACTION_DEVICE_INFO_SETTINGS,
      listOf("wifi", "wi-fi", "wlan") to android.provider.Settings.ACTION_WIFI_SETTINGS,
      listOf("bluetooth") to android.provider.Settings.ACTION_BLUETOOTH_SETTINGS,
      listOf("airplane", "flight mode") to android.provider.Settings.ACTION_AIRPLANE_MODE_SETTINGS,
      listOf("location", "gps") to android.provider.Settings.ACTION_LOCATION_SOURCE_SETTINGS,
      listOf("language", "locale") to android.provider.Settings.ACTION_LOCALE_SETTINGS,
      listOf("date", "time zone") to android.provider.Settings.ACTION_DATE_SETTINGS,
      listOf("display", "brightness", "screen timeout") to android.provider.Settings.ACTION_DISPLAY_SETTINGS,
      listOf("sound", "volume") to android.provider.Settings.ACTION_SOUND_SETTINGS,
      listOf("battery") to android.provider.Settings.ACTION_BATTERY_SAVER_SETTINGS,
      listOf("data usage", "mobile data", "network") to android.provider.Settings.ACTION_WIRELESS_SETTINGS,
      listOf("setting") to android.provider.Settings.ACTION_SETTINGS,
    )
  }

  private fun findEditable(node: AccessibilityNodeInfo): AccessibilityNodeInfo? {
    if (node.isEditable && node.isVisibleToUser) return node
    for (i in 0 until node.childCount) {
      val c = node.getChild(i) ?: continue
      val found = findEditable(c)
      if (found != null) return found
    }
    return null
  }

  private fun findFocusedEditable(node: AccessibilityNodeInfo): AccessibilityNodeInfo? {
    if (node.isFocused) {
      if (node.isEditable && node.isVisibleToUser) return node
      findEditable(node)?.let { return it }
    }
    for (i in 0 until node.childCount) {
      val found = node.getChild(i)?.let { findFocusedEditable(it) }
      if (found != null) return found
    }
    return null
  }

  private fun path(x1: Float, y1: Float, x2: Float, y2: Float): android.graphics.Path =
    android.graphics.Path().apply { moveTo(x1, y1); lineTo(x2, y2) }

  private fun gesture(path: android.graphics.Path, ms: Long): Boolean {
    val now = SystemClock.elapsedRealtime()
    lastOwnActionElapsed = now
    lastGestureDispatchElapsed = now
    val latch = CountDownLatch(1)
    var ok = false
    dispatchGesture(
      GestureDescription.Builder()
        .addStroke(GestureDescription.StrokeDescription(path, 0, ms))
        .build(),
      object : GestureResultCallback() {
        override fun onCompleted(gestureDescription: GestureDescription?) {
          markOwnAction()
          ok = true
          latch.countDown()
        }
        override fun onCancelled(gestureDescription: GestureDescription?) {
          latch.countDown()
        }
      },
      null,
    )
    latch.await(5, TimeUnit.SECONDS)
    return ok
  }
}
