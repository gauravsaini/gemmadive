package com.gemmadive.app

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.os.SystemClock
import android.view.View
import kotlin.math.abs
import kotlin.math.exp

/**
 * Critically-damped 5-band speech meter adapted from Joyride's VoiceBars.
 * Advances analytically via exp(-dt) so rise/fall cover 90% in ~200ms and stops
 * requesting frames completely when resting at zero.
 */
class VoiceBars {
  companion object {
    const val BANDS = 5
    private const val SPRING_TIME_MS = 52f
    private val BAND_WEIGHTS = floatArrayOf(0.58f, 0.86f, 1.00f, 0.82f, 0.54f)
  }

  val heights = FloatArray(BANDS)
  private val targets = FloatArray(BANDS)
  private val velocities = FloatArray(BANDS)
  private var lastUpdate = -1L

  /** Convert Android SpeechRecognizer RMS dB (-2..10 dB typical) into 5 band targets [0..1]. */
  fun onRmsDb(rmsdB: Float, nowMs: Long): Boolean {
    val normalized = ((rmsdB - 0.5f) / 8.5f).coerceIn(0f, 1f)
    if (normalized < 0.03f) {
      return level(FloatArray(BANDS), nowMs)
    }
    val wobble = ((nowMs / 45L) % 5L).toInt()
    val bands = FloatArray(BANDS) { idx ->
      val ripple = if (idx == wobble) 1.12f else if ((idx + 2) % BANDS == wobble) 0.88f else 1.0f
      (normalized * BAND_WEIGHTS[idx] * ripple).coerceIn(0f, 1f)
    }
    return level(bands, nowMs)
  }

  fun silence(nowMs: Long): Boolean = level(FloatArray(BANDS), nowMs)

  /** Returns true when a resting meter needs to schedule its first animation frame. */
  fun level(bands: FloatArray, nowMs: Long): Boolean {
    advance(nowMs)
    var changed = false
    for (i in targets.indices) {
      val next = bands.getOrElse(i) { 0f }.coerceIn(0f, 1f)
      if (abs(next - targets[i]) >= 0.04f || (next == 0f && targets[i] != 0f)) {
        targets[i] = next
        changed = true
      }
    }
    if (!changed || lastUpdate >= 0L) return false
    lastUpdate = nowMs
    return true
  }

  /** Advances spring physics to `nowMs`; returns true while another display frame is needed. */
  fun advance(nowMs: Long): Boolean {
    if (lastUpdate < 0L) return false
    if (nowMs <= lastUpdate) return true
    val dt = (nowMs - lastUpdate) / SPRING_TIME_MS
    val decay = exp(-dt)
    var moving = false
    for (i in heights.indices) {
      val offset = heights[i] - targets[i]
      val step = (velocities[i] + offset) * dt
      val next = (offset + step) * decay
      val velocity = (velocities[i] - step) * decay
      if (abs(next) < 0.005f && abs(velocity) < 0.005f) {
        heights[i] = targets[i]
        velocities[i] = 0f
      } else {
        heights[i] = (targets[i] + next).coerceIn(0f, 1f)
        velocities[i] = velocity
        moving = true
      }
    }
    lastUpdate = if (moving) nowMs else -1L
    return moving
  }

  val isMoving: Boolean get() = lastUpdate >= 0L
}

/** Lightweight custom view rendering the 5 critically-damped voice bars inside StatusPillOverlay. */
class VoiceBarsView(context: Context) : View(context) {
  private val density = resources.displayMetrics.density
  private val bars = VoiceBars()
  private val rect = RectF()
  private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
    style = Paint.Style.FILL
    color = Color.parseColor("#10B981")
  }

  fun setTint(color: Int) {
    if (paint.color != color) {
      paint.color = color
      invalidate()
    }
  }

  fun updateRms(rmsdB: Float) {
    if (bars.onRmsDb(rmsdB, SystemClock.uptimeMillis())) {
      postInvalidateOnAnimation()
    }
  }

  fun clearLevel() {
    if (bars.silence(SystemClock.uptimeMillis())) {
      postInvalidateOnAnimation()
    }
  }

  override fun onDraw(canvas: Canvas) {
    val more = bars.advance(SystemClock.uptimeMillis())
    val w = width.toFloat()
    val h = height.toFloat()
    if (w <= 0f || h <= 0f) return
    val barW = (2.4f * density).coerceAtLeast(2f)
    val gap = (2.0f * density).coerceAtLeast(1.5f)
    val totalW = VoiceBars.BANDS * barW + (VoiceBars.BANDS - 1) * gap
    var x = ((w - totalW) / 2f).coerceAtLeast(0f)
    val minH = (3.2f * density).coerceAtLeast(2.5f)
    val maxH = (h - 2f * density).coerceAtLeast(minH)
    val radius = barW / 2f

    for (i in 0 until VoiceBars.BANDS) {
      val level = bars.heights[i].coerceIn(0f, 1f)
      val barH = minH + (maxH - minH) * level
      val top = (h - barH) / 2f
      rect.set(x, top, x + barW, top + barH)
      canvas.drawRoundRect(rect, radius, radius, paint)
      x += barW + gap
    }
    if (more) postInvalidateOnAnimation()
  }
}
