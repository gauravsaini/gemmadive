package com.gemmadive.app

import android.graphics.Bitmap
import android.os.SystemClock
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Latest-Frame Selection + 96x60 Change-Only Bounding Box + Optical Motion Flow:
 * - Tracks monotonic `frameSeq` and `uiEpoch` (`invalidateOnUiChange()`), dropping stale
 *   in-flight screenshots if the screen mutated during `takeScreenshot()`.
 * - Computes 96x60 luma diff (`lastVisualDiffPct`) AND the tight normalized bounding box
 *   of changed pixels (`lastChangedBox`) for Change-Only Foveated Vision crops.
 * - Estimates cheap 2D shift vector (`lastMotionFlow`: `STATIC`, `SCROLLED_UP`, `SCROLLED_DOWN`,
 *   `SLID_LEFT`, `SLID_RIGHT`, `SCENE_CUT`) in <0.15ms so scroll-to-edge stops immediately at
 *   list boundaries and the agent knows motion direction without re-reading text.
 */
object FrameRing {
  const val THUMB_W = 96
  const val THUMB_H = 60
  private const val FRESH_MS = 450L
  private const val STATIC_FRESH_MS = 900L
  /** 2-Stage Satellite Optical Zoom: keep single latest raw full-res frame in RAM for 2 seconds. */
  const val OPTICAL_ZOOM_TTL_MS = 2_000L
  /** Mean pixel luma delta >= 1.8% counts as a genuine visual change on screen. */
  const val CHANGE_THRESHOLD_PCT = 1.8f
  /** Per-pixel luma delta >= 14/255 (~5.5%) marks an event-driven changed pixel. */
  const val PIXEL_CHANGE_THRESHOLD = 14

  data class NormalizedBox(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
  ) {
    val width: Float get() = (right - left).coerceIn(0f, 1f)
    val height: Float get() = (bottom - top).coerceIn(0f, 1f)
    val areaRatio: Float get() = (width * height).coerceIn(0f, 1f)
  }

  enum class MotionDirection {
    STATIC,
    SCROLLED_UP,
    SCROLLED_DOWN,
    SLID_LEFT,
    SLID_RIGHT,
    SCENE_CUT,
  }

  data class MotionFlow(
    val dx: Int,
    val dy: Int,
    val direction: MotionDirection,
    val matchErrorPct: Float,
  )

  data class RingEntry(
    val seq: Long,
    val epoch: Long,
    val bitmap: Bitmap,
    val luma: ByteArray,
    val uiSig: String,
    val capturedAtElapsed: Long,
    val diffFromPrevPct: Float,
    val changedBox: NormalizedBox?,
    val motionFlow: MotionFlow,
  )

  internal var clockMs: () -> Long = { SystemClock.elapsedRealtime() }

  private val lock = Any()
  private val seqCounter = AtomicLong(0L)
  private val epochCounter = AtomicLong(0L)
  private val staleDropCounter = AtomicLong(0L)

  private var latest: RingEntry? = null
  @Volatile var lastVisualDiffPct: Float = 100f
    private set
  @Volatile var lastChangedBox: NormalizedBox? = null
    private set
  @Volatile var lastMotionFlow: MotionFlow = MotionFlow(0, 0, MotionDirection.SCENE_CUT, 100f)
    private set

  val currentEpoch: Long
    get() = epochCounter.get()

  val latestSeq: Long
    get() = synchronized(lock) { latest?.seq ?: 0L }

  val droppedStaleFrames: Long
    get() = staleDropCounter.get()

  /** Call immediately whenever an action mutates the UI or the user touches the screen. */
  fun invalidateOnUiChange(): Long = epochCounter.incrementAndGet()

  /** Capture current UI epoch before starting an async `takeScreenshot()` call. */
  fun beginCaptureEpoch(): Long = epochCounter.get()

  /** Return a fresh cached copy if UI signature and epoch are unchanged within the reuse window. */
  fun reuseIfFresh(currentSig: String): Bitmap? = synchronized(lock) {
    val cur = latest ?: return null
    val age = clockMs() - cur.capturedAtElapsed
    if (age > OPTICAL_ZOOM_TTL_MS) {
      evictLatestLocked()
      return null
    }
    if (cur.epoch != epochCounter.get()) return null
    val maxAge = if (cur.diffFromPrevPct < CHANGE_THRESHOLD_PCT) STATIC_FRESH_MS else FRESH_MS
    if (age < 0L || age > maxAge || cur.uiSig != currentSig || cur.bitmap.isRecycled) return null
    try {
      cur.bitmap.copy(Bitmap.Config.ARGB_8888, true)
    } catch (_: Exception) {
      null
    }
  }

  /** True when the 2-second full-resolution raw frame is still available in RAM for Stage-2 Optical Zoom. */
  fun hasFreshOpticalRaw(nowMs: Long = clockMs()): Boolean = synchronized(lock) {
    val cur = latest ?: return@synchronized false
    val age = nowMs - cur.capturedAtElapsed
    if (age > OPTICAL_ZOOM_TTL_MS) {
      evictLatestLocked()
      return@synchronized false
    }
    age >= 0L && cur.epoch == epochCounter.get() && !cur.bitmap.isRecycled
  }

  /** Returns `(width, height)` of the retained 2-second raw frame if still valid. */
  fun opticalRawDimensions(nowMs: Long = clockMs()): Pair<Int, Int>? = synchronized(lock) {
    val cur = latest ?: return@synchronized null
    val age = nowMs - cur.capturedAtElapsed
    if (age < 0L || age > OPTICAL_ZOOM_TTL_MS || cur.epoch != epochCounter.get() || cur.bitmap.isRecycled) {
      if (age > OPTICAL_ZOOM_TTL_MS) evictLatestLocked()
      return@synchronized null
    }
    cur.bitmap.width to cur.bitmap.height
  }

  /**
   * 2-Stage Satellite Optical Zoom:
   * Extracts a 1:1 native full-resolution pixel patch straight from the 2-second raw frame in RAM
   * (0ms screenshot capture, 0 downscale blur, preserving crisp tiny text and small icons).
   */
  fun cropOpticalRaw(
    cropLeft: Int,
    cropTop: Int,
    cropWidth: Int,
    cropHeight: Int,
    nowMs: Long = clockMs(),
  ): Bitmap? = synchronized(lock) {
    val cur = latest ?: return@synchronized null
    val age = nowMs - cur.capturedAtElapsed
    if (age < 0L || age > OPTICAL_ZOOM_TTL_MS || cur.epoch != epochCounter.get() || cur.bitmap.isRecycled) {
      if (age > OPTICAL_ZOOM_TTL_MS) evictLatestLocked()
      return@synchronized null
    }
    val srcW = cur.bitmap.width.coerceAtLeast(1)
    val srcH = cur.bitmap.height.coerceAtLeast(1)
    val cl = cropLeft.coerceIn(0, (srcW - 1).coerceAtLeast(0))
    val ct = cropTop.coerceIn(0, (srcH - 1).coerceAtLeast(0))
    val cw = cropWidth.coerceIn(1, srcW - cl)
    val ch = cropHeight.coerceIn(1, srcH - ct)
    try {
      Bitmap.createBitmap(cur.bitmap, cl, ct, cw, ch).copy(Bitmap.Config.ARGB_8888, true)
    } catch (_: Exception) {
      null
    }
  }

  /** Release retained raw Bitmap once the 2-second Optical Zoom window expires. */
  fun evictExpiredOpticalRaw(nowMs: Long = clockMs()): Boolean = synchronized(lock) {
    val cur = latest ?: return@synchronized false
    if (nowMs - cur.capturedAtElapsed > OPTICAL_ZOOM_TTL_MS) {
      evictLatestLocked()
      true
    } else false
  }

  private fun evictLatestLocked() {
    try { latest?.bitmap?.recycle() } catch (_: Exception) {}
    latest = null
  }

  /**
   * Latest-frame selection: accepts `raw` only if `captureEpoch` still matches `currentEpoch`.
   * If a UI mutation happened while `takeScreenshot` was in flight, drops and recycles `raw`
   * immediately and returns `null`.
   */
  fun pushIfLatest(raw: Bitmap, uiSig: String, captureEpoch: Long): Bitmap? {
    if (captureEpoch != epochCounter.get()) {
      staleDropCounter.incrementAndGet()
      try { raw.recycle() } catch (_: Exception) {}
      return null
    }
    return pushAndClone(raw, uiSig, captureEpoch)
  }

  /** Record a fresh raw frame, compute ChangeGate diff, changed bbox, and 2D motion flow. */
  fun pushAndClone(raw: Bitmap, uiSig: String, captureEpoch: Long = epochCounter.get()): Bitmap {
    val luma = computeLuma96x60(raw)
    synchronized(lock) {
      val prev = latest
      val diff = if (prev != null) meanAbsDiffPct(prev.luma, luma) else 100f
      val changedBox = if (prev != null) computeChangedBox(prev.luma, luma) else null
      val flow = if (prev != null) estimateMotionFlow(prev.luma, luma) else MotionFlow(0, 0, MotionDirection.SCENE_CUT, 100f)
      lastVisualDiffPct = diff
      lastChangedBox = changedBox
      lastMotionFlow = flow
      val stored = try {
        raw.copy(Bitmap.Config.ARGB_8888, false)
      } catch (_: Exception) {
        null
      }
      if (stored != null) {
        try { prev?.bitmap?.recycle() } catch (_: Exception) {}
        latest = RingEntry(
          seq = seqCounter.incrementAndGet(),
          epoch = captureEpoch,
          bitmap = stored,
          luma = luma,
          uiSig = uiSig,
          capturedAtElapsed = clockMs(),
          diffFromPrevPct = diff,
          changedBox = changedBox,
          motionFlow = flow,
        )
      }
    }
    return raw
  }

  /**
   * Principle 2 (Change-Only Vision):
   * Compute tight normalized bounding box [0..1] of pixels whose luma changed by >= 14/255.
   * Returns `null` when fewer than 8 pixels changed (noise floor).
   */
  fun computeChangedBox(
    prev: ByteArray,
    curr: ByteArray,
    w: Int = THUMB_W,
    h: Int = THUMB_H,
  ): NormalizedBox? {
    if (prev.size != w * h || curr.size != w * h) return null
    var minX = w
    var minY = h
    var maxX = -1
    var maxY = -1
    var count = 0
    for (y in 0 until h) {
      val row = y * w
      for (x in 0 until w) {
        val d = abs((prev[row + x].toInt() and 0xFF) - (curr[row + x].toInt() and 0xFF))
        if (d >= PIXEL_CHANGE_THRESHOLD) {
          count++
          if (x < minX) minX = x
          if (x > maxX) maxX = x
          if (y < minY) minY = y
          if (y > maxY) maxY = y
        }
      }
    }
    if (count < 8 || maxX < minX || maxY < minY) return null
    return NormalizedBox(
      left = minX.toFloat() / w.toFloat(),
      top = minY.toFloat() / h.toFloat(),
      right = (maxX + 1).toFloat() / w.toFloat(),
      bottom = (maxY + 1).toFloat() / h.toFloat(),
    )
  }

  // Satellite Principle #4: Pre-allocated static shift tables + pooled pixel row buffer (zero GC churn)
  private val Y_SHIFTS = intArrayOf(-12, -10, -8, -6, -4, -2, 2, 4, 6, 8, 10, 12)
  private val X_SHIFTS = intArrayOf(-14, -10, -6, -3, 3, 6, 10, 14)
  private val rowBufLock = Any()
  private var pooledRowBuf = IntArray(0)

  /**
   * Principle 6 (Motion & Flow Cues) + Satellite Principle #4 (Integer-Only Hot Loop):
   * Pure integer 1D vertical + horizontal shift search on the center 64x36 region of the 96x60 grid.
   * Zero floating-point math inside the 21-shift inner loops; converts to Float percentage once at exit.
   */
  fun estimateMotionFlow(
    prev: ByteArray,
    curr: ByteArray,
    w: Int = THUMB_W,
    h: Int = THUMB_H,
  ): MotionFlow {
    if (prev.size != w * h || curr.size != w * h) {
      return MotionFlow(0, 0, MotionDirection.SCENE_CUT, 100f)
    }
    val marginX = 16
    val marginY = 12
    val x0 = marginX
    val x1 = w - marginX
    val y0 = marginY
    val y1 = h - marginY
    val count = ((x1 - x0) * (y1 - y0)).coerceAtLeast(1)
    val maxPossibleSum = count * 255

    fun shiftErrorSum(dx: Int, dy: Int): Int {
      var sum = 0
      for (y in y0 until y1) {
        val pRow = y * w
        val cRow = (y + dy) * w + dx
        for (x in x0 until x1) {
          val pv = prev[pRow + x].toInt() and 0xFF
          val cv = curr[cRow + x].toInt() and 0xFF
          val diff = pv - cv
          sum += if (diff >= 0) diff else -diff
        }
      }
      return sum
    }

    val zeroSum = shiftErrorSum(0, 0)
    // CHANGE_THRESHOLD_PCT = 1.8% -> zeroSum * 1000 < maxPossibleSum * 18
    if (zeroSum.toLong() * 1000L < maxPossibleSum.toLong() * 18L) {
      val zeroPct = (zeroSum * 100f) / maxPossibleSum.toFloat()
      return MotionFlow(0, 0, MotionDirection.STATIC, zeroPct)
    }

    var bestDx = 0
    var bestDy = 0
    var bestSum = zeroSum

    for (i in Y_SHIFTS.indices) {
      val dy = Y_SHIFTS[i]
      val s = shiftErrorSum(0, dy)
      if (s < bestSum) {
        bestSum = s
        bestDx = 0
        bestDy = dy
      }
    }

    for (i in X_SHIFTS.indices) {
      val dx = X_SHIFTS[i]
      val s = shiftErrorSum(dx, 0)
      if (s < bestSum) {
        bestSum = s
        bestDx = dx
        bestDy = 0
      }
    }

    // Coherent motion requires >= 25% integer error reduction (bestSum * 4 <= zeroSum * 3)
    val coherent = (bestDx != 0 || bestDy != 0) && (bestSum.toLong() * 4L <= zeroSum.toLong() * 3L)
    val dir = when {
      !coherent -> MotionDirection.SCENE_CUT
      bestDy < 0 -> MotionDirection.SCROLLED_UP
      bestDy > 0 -> MotionDirection.SCROLLED_DOWN
      bestDx < 0 -> MotionDirection.SLID_LEFT
      else -> MotionDirection.SLID_RIGHT
    }
    val bestErrPct = (bestSum * 100f) / maxPossibleSum.toFloat()
    return MotionFlow(
      dx = if (coherent) bestDx else 0,
      dy = if (coherent) bestDy else 0,
      direction = dir,
      matchErrorPct = bestErrPct,
    )
  }

  /** Pure metadata test helper for JVM unit tests without Android Bitmap graphics allocation. */
  internal fun isEpochFresh(captureEpoch: Long): Boolean = captureEpoch == epochCounter.get()

  internal fun clearForTest() = synchronized(lock) {
    try { latest?.bitmap?.recycle() } catch (_: Exception) {}
    latest = null
    lastVisualDiffPct = 100f
    lastChangedBox = null
    lastMotionFlow = MotionFlow(0, 0, MotionDirection.SCENE_CUT, 100f)
    staleDropCounter.set(0L)
  }

  fun hasVisualChangeSinceLastShot(): Boolean =
    lastVisualDiffPct >= CHANGE_THRESHOLD_PCT

  fun computeLuma96x60(bmp: Bitmap): ByteArray {
    val out = ByteArray(THUMB_W * THUMB_H)
    val w = max(1, bmp.width)
    val h = max(1, bmp.height)
    synchronized(rowBufLock) {
      var rowBuf = pooledRowBuf
      if (rowBuf.size < w) {
        rowBuf = IntArray(w)
        pooledRowBuf = rowBuf
      }
      var idx = 0
      for (ty in 0 until THUMB_H) {
        val sy = ((ty * h) + h / 2) / THUMB_H
        val y = if (sy < 0) 0 else if (sy >= h) h - 1 else sy
        bmp.getPixels(rowBuf, 0, w, 0, y, w, 1)
        for (tx in 0 until THUMB_W) {
          val sx = ((tx * w) + w / 2) / THUMB_W
          val x = if (sx < 0) 0 else if (sx >= w) w - 1 else sx
          val px = rowBuf[x]
          val r = (px ushr 16) and 0xFF
          val g = (px ushr 8) and 0xFF
          val b = px and 0xFF
          val yLuma = (r * 77 + g * 150 + b * 29) ushr 8
          out[idx++] = (if (yLuma > 255) 255 else yLuma).toByte()
        }
      }
    }
    return out
  }

  fun meanAbsDiffPct(a: ByteArray, b: ByteArray): Float {
    val n = a.size
    if (n != b.size || n == 0) return 100f
    var sum = 0
    for (i in 0 until n) {
      val diff = (a[i].toInt() and 0xFF) - (b[i].toInt() and 0xFF)
      sum += if (diff >= 0) diff else -diff
    }
    return (sum * 100f) / (n * 255).toFloat()
  }
}
