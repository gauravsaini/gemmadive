package com.gemmadive.app

import android.graphics.Bitmap
import android.os.SystemClock
import kotlin.math.abs
import kotlin.math.max

/**
 * Freefall-inspired 96x60 Grayscale ChangeGate + 2-slot FrameRing:
 * - Downsamples raw screen captures into a 96x60 luma thumbnail (5,760 bytes).
 * - Computes mean absolute luma difference (0..100%) to detect real visual movement
 *   (including WebViews, canvases, and video surfaces invisible to Accessibility).
 * - Caches the latest unannotated Bitmap for 450ms when `uiSignature` has not changed,
 *   avoiding Android's `takeScreenshot` rate-limiter on fast chained commands.
 */
object FrameRing {
  private const val THUMB_W = 96
  private const val THUMB_H = 60
  private const val FRESH_MS = 450L
  /** Mean pixel luma delta >= 1.8% counts as a genuine visual change on screen. */
  const val CHANGE_THRESHOLD_PCT = 1.8f

  data class RingEntry(
    val bitmap: Bitmap,
    val luma: ByteArray,
    val uiSig: String,
    val capturedAtElapsed: Long,
    val diffFromPrevPct: Float,
  )

  private val lock = Any()
  private var latest: RingEntry? = null
  @Volatile var lastVisualDiffPct: Float = 100f
    private set

  /** Return a fresh cached copy if the UI signature is unchanged within FRESH_MS. */
  fun reuseIfFresh(currentSig: String): Bitmap? = synchronized(lock) {
    val cur = latest ?: return null
    val age = SystemClock.elapsedRealtime() - cur.capturedAtElapsed
    if (age > FRESH_MS || cur.uiSig != currentSig || cur.bitmap.isRecycled) return null
    try {
      cur.bitmap.copy(Bitmap.Config.ARGB_8888, true)
    } catch (_: Exception) {
      null
    }
  }

  /** Record a fresh raw frame, compute 96x60 ChangeGate delta, and return a mutable copy to annotate. */
  fun pushAndClone(raw: Bitmap, uiSig: String): Bitmap {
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
          bitmap = stored,
          luma = luma,
          uiSig = uiSig,
          capturedAtElapsed = SystemClock.elapsedRealtime(),
          diffFromPrevPct = diff,
        )
      }
    }
    return raw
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
