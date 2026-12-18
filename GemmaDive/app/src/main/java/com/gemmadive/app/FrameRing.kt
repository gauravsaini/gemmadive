package com.gemmadive.app

import android.graphics.Bitmap
import android.os.SystemClock
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs
import kotlin.math.max

/**
 * Latest-Frame Selection + 96x60 Grayscale ChangeGate:
 * - Tracks monotonic `frameSeq` and `uiEpoch` (`invalidateOnUiChange()`).
 * - Drops stale in-flight screenshots whose `captureEpoch != uiEpoch` so the VLM never acts
 *   on a superseded frame after a tap/scroll/app switch.
 * - Computes 96x60 luma diff (0..100%) to detect visual movement (including WebViews/canvases).
 * - Adaptively reuses the latest unannotated Bitmap for 450ms (or 900ms when ChangeGate
 *   confirms a static screen) to stay well under Android's `takeScreenshot` rate limiter.
 */
object FrameRing {
  private const val THUMB_W = 96
  private const val THUMB_H = 60
  private const val FRESH_MS = 450L
  private const val STATIC_FRESH_MS = 900L
  /** Mean pixel luma delta >= 1.8% counts as a genuine visual change on screen. */
  const val CHANGE_THRESHOLD_PCT = 1.8f

  data class RingEntry(
    val seq: Long,
    val epoch: Long,
    val bitmap: Bitmap,
    val luma: ByteArray,
    val uiSig: String,
    val capturedAtElapsed: Long,
    val diffFromPrevPct: Float,
  )

  internal var clockMs: () -> Long = { SystemClock.elapsedRealtime() }

  private val lock = Any()
  private val seqCounter = AtomicLong(0L)
  private val epochCounter = AtomicLong(0L)
  private val staleDropCounter = AtomicLong(0L)

  private var latest: RingEntry? = null
  @Volatile var lastVisualDiffPct: Float = 100f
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
    if (cur.epoch != epochCounter.get()) return null
    val maxAge = if (cur.diffFromPrevPct < CHANGE_THRESHOLD_PCT) STATIC_FRESH_MS else FRESH_MS
    val age = clockMs() - cur.capturedAtElapsed
    if (age < 0L || age > maxAge || cur.uiSig != currentSig || cur.bitmap.isRecycled) return null
    try {
      cur.bitmap.copy(Bitmap.Config.ARGB_8888, true)
    } catch (_: Exception) {
      null
    }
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

  /** Record a fresh raw frame, compute 96x60 ChangeGate delta, and return the frame to annotate. */
  fun pushAndClone(raw: Bitmap, uiSig: String, captureEpoch: Long = epochCounter.get()): Bitmap {
    val luma = computeLuma96x60(raw)
    synchronized(lock) {
      val prev = latest
      val diff = if (prev != null) meanAbsDiffPct(prev.luma, luma) else 100f
      lastVisualDiffPct = diff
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
        )
      }
    }
    return raw
  }

  /** Pure metadata test helper for JVM unit tests without Android Bitmap graphics allocation. */
  internal fun isEpochFresh(captureEpoch: Long): Boolean = captureEpoch == epochCounter.get()

  internal fun clearForTest() = synchronized(lock) {
    try { latest?.bitmap?.recycle() } catch (_: Exception) {}
    latest = null
    lastVisualDiffPct = 100f
    staleDropCounter.set(0L)
  }

  fun hasVisualChangeSinceLastShot(): Boolean =
    lastVisualDiffPct >= CHANGE_THRESHOLD_PCT

  fun computeLuma96x60(bmp: Bitmap): ByteArray {
    val out = ByteArray(THUMB_W * THUMB_H)
    val w = max(1, bmp.width)
    val h = max(1, bmp.height)
    val rowBuf = IntArray(w)
    var idx = 0
    for (ty in 0 until THUMB_H) {
      val sy = ((ty * h) + h / 2) / THUMB_H
      val y = sy.coerceIn(0, h - 1)
      bmp.getPixels(rowBuf, 0, w, 0, y, w, 1)
      for (tx in 0 until THUMB_W) {
        val sx = ((tx * w) + w / 2) / THUMB_W
        val x = sx.coerceIn(0, w - 1)
        val px = rowBuf[x]
        val r = (px shr 16) and 0xFF
        val g = (px shr 8) and 0xFF
        val b = px and 0xFF
        val yLuma = ((r * 77 + g * 150 + b * 29) shr 8).coerceIn(0, 255)
        out[idx++] = yLuma.toByte()
      }
    }
    return out
  }

  fun meanAbsDiffPct(a: ByteArray, b: ByteArray): Float {
    if (a.size != b.size || a.isEmpty()) return 100f
    var sum = 0L
    for (i in a.indices) {
      val av = a[i].toInt() and 0xFF
      val bv = b[i].toInt() and 0xFF
      sum += abs(av - bv)
    }
    return ((sum.toDouble() / (a.size * 255.0)) * 100.0).toFloat()
  }
}
