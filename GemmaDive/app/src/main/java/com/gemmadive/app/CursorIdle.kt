package com.gemmadive.app

import kotlin.math.PI
import kotlin.math.sin

/**
 * Phase-continuous idle cursor rocking adapted from Joyride's CursorIdle:
 * maintains one smooth sinusoidal phase across glides, presses, and rapid target changes.
 */
class CursorIdle {
  companion object {
    const val PERIOD_MS = 4_800L
    private const val FADE_OUT_MS = 150f
    private const val REST_MS = 240L
    private const val FADE_IN_MS = 480f
    private const val MAX_DEGREES = 3.2f
  }

  private var riseAt = 0L
  private var fallAt = 0L
  private var resumeAt = 0L

  fun reset() {
    riseAt = 0L
    fallAt = 0L
    resumeAt = 0L
  }

  fun move(nowMs: Long, durationMs: Long) {
    if (nowMs >= resumeAt) {
      riseAt = resumeAt
      fallAt = nowMs
    }
    resumeAt = maxOf(resumeAt, nowMs + durationMs + REST_MS)
  }

  fun angle(nowMs: Long): Float {
    val strength = if (nowMs >= resumeAt) {
      ease((nowMs - resumeAt) / FADE_IN_MS)
    } else {
      ease((nowMs - riseAt) / FADE_IN_MS) * (1f - ease((nowMs - fallAt) / FADE_OUT_MS))
    }
    val phase = (nowMs % PERIOD_MS) * (2.0 * PI / PERIOD_MS)
    return (sin(phase) * MAX_DEGREES * strength).toFloat()
  }

  private fun ease(t: Float): Float {
    val x = t.coerceIn(0f, 1f)
    return x * x * (3f - 2f * x)
  }
}
