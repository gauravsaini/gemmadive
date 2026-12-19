package com.gemmadive.app

import android.accessibilityservice.AccessibilityService
import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.PixelFormat
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.view.animation.OvershootInterpolator
import android.view.animation.PathInterpolator
import android.widget.FrameLayout
import android.widget.ImageView
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.math.roundToInt

/**
 * Non-blocking gliding pointer + concentric press pulse inspired by Joyride's SkydivePointer:
 * - Cursor tip, pulse ring, and injected touch share the exact same screen coordinate.
 * - Gesture delivery NEVER waits for cursor glide or press animations.
 * - Maintains phase-continuous CursorIdle rocking between taps, flips cleanly near right/bottom
 *   edges, auto-fades when idle, and hides instantaneously during screenshot capture.
 */
class TouchIndicator(private val service: AccessibilityService) {
  private val main = Handler(Looper.getMainLooper())
  private val wm = service.getSystemService(WindowManager::class.java)
  private val density = service.resources.displayMetrics.density
  private val glide = PathInterpolator(0.2f, 0f, 0.15f, 1f)
  private val pressSpring = OvershootInterpolator(2f)
  private val idle = CursorIdle()

  private var layer: PointerLayer? = null
  private var attached = false
  @Volatile private var hiddenForCapture = false
  private var destroyed = false

  private val idleFadeRunnable = Runnable { fadeToRest() }

  fun tap(x: Float, y: Float) {
    main.post {
      if (destroyed || wm == null) return@post
      ensureAttached()?.moveTo(x, y, press = true, travelMs = 105L)
      scheduleIdleFade()
    }
  }

  fun swipe(startX: Float, startY: Float, endX: Float, endY: Float, durationMs: Long = 150L) {
    main.post {
      if (destroyed || wm == null) return@post
      val p = ensureAttached() ?: return@post
      p.moveTo(startX, startY, press = true, travelMs = 45L)
      main.postDelayed({
        if (!destroyed) {
          p.moveTo(endX, endY, press = false, travelMs = durationMs.coerceAtLeast(80L))
          scheduleIdleFade()
        }
      }, 35L)
    }
  }

  fun setHiddenForCapture(hidden: Boolean) {
    hiddenForCapture = hidden
    if (Looper.myLooper() == Looper.getMainLooper()) {
      layer?.visibility = if (hidden) View.INVISIBLE else View.VISIBLE
    } else {
      val latch = CountDownLatch(1)
      main.post {
        layer?.visibility = if (hidden) View.INVISIBLE else View.VISIBLE
        latch.countDown()
      }
      try { latch.await(60, TimeUnit.MILLISECONDS) } catch (_: InterruptedException) {}
    }
  }

  fun clear() {
    main.removeCallbacks(idleFadeRunnable)
    if (Looper.myLooper() == Looper.getMainLooper()) {
      detach()
    } else {
      val latch = CountDownLatch(1)
      main.post {
        detach()
        latch.countDown()
      }
      try { latch.await(80, TimeUnit.MILLISECONDS) } catch (_: InterruptedException) {}
    }
  }

  fun destroy() {
    destroyed = true
    clear()
  }

  private fun scheduleIdleFade() {
    main.removeCallbacks(idleFadeRunnable)
    main.postDelayed(idleFadeRunnable, IDLE_HIDE_MS)
  }

  private fun fadeToRest() {
    layer?.fadeOut()
  }

  private fun ensureAttached(): PointerLayer? {
    if (attached && layer != null) return layer
    val manager = wm ?: return null
    val view = PointerLayer(service)
    val params = WindowManager.LayoutParams(
      WindowManager.LayoutParams.MATCH_PARENT,
      WindowManager.LayoutParams.MATCH_PARENT,
      WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
      WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
        WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
        WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
        WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
      PixelFormat.TRANSLUCENT,
    ).apply {
      gravity = Gravity.TOP or Gravity.START
      if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.R) {
        layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS
        fitInsetsTypes = 0
      } else if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.P) {
        layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
      }
    }
    return try {
      manager.addView(view, params)
      view.visibility = if (hiddenForCapture) View.INVISIBLE else View.VISIBLE
      layer = view
      attached = true
      view
    } catch (e: Exception) {
      Log.w(TAG, "pointer attach failed: ${e.message}")
      null
    }
  }

  private fun detach() {
    val v = layer ?: return
    v.stopAnimations()
    try { wm?.removeViewImmediate(v) } catch (_: Exception) {}
    layer = null
    attached = false
  }

  private fun dp(v: Float): Float = v * density

  private inner class PointerLayer(context: Context) : FrameLayout(context) {
    private val cursorBox = dp(38f).roundToInt()
    private val pulseBox = dp(58f).roundToInt()
    private val tipPivot = dp(3.5f)

    private var hasPosition = false
    private var lastX = 0f
    private var lastY = 0f
    private val winLoc = IntArray(2)

    private val pulse = object : View(context) {
      private val outer = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(4.5f)
        color = 0xAA0A0F1A.toInt()
      }
      private val inner = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(2.6f)
        color = Color.parseColor("#38BDF8")
      }
      override fun onDraw(canvas: Canvas) {
        val r = minOf(width, height) / 2f - dp(4f)
        canvas.drawCircle(width / 2f, height / 2f, r, outer)
        canvas.drawCircle(width / 2f, height / 2f, r, inner)
      }
    }.apply {
      alpha = 0f
    }

    private val cursor = ImageView(context).apply {
      setImageResource(R.drawable.ic_qs_gemmadive)
      setColorFilter(Color.parseColor("#38BDF8"))
      pivotX = tipPivot
      pivotY = tipPivot
      alpha = 0f
      elevation = dp(6f)
    }

    private val rocking = ValueAnimator.ofFloat(0f, 1f).apply {
      duration = CursorIdle.PERIOD_MS
      repeatCount = ValueAnimator.INFINITE
      addUpdateListener {
        cursor.rotation = idle.angle(it.currentPlayTime)
      }
    }

    init {
      clipChildren = false
      layoutDirection = LAYOUT_DIRECTION_LTR
      importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO_HIDE_DESCENDANTS
      addView(pulse, LayoutParams(pulseBox, pulseBox))
      addView(cursor, LayoutParams(cursorBox, cursorBox))
    }

    fun moveTo(x: Float, y: Float, press: Boolean, travelMs: Long) {
      val moved = !hasPosition || lastX != x || lastY != y
      lastX = x
      lastY = y
      hasPosition = true

      if (!rocking.isStarted && ValueAnimator.areAnimatorsEnabled()) {
        rocking.start()
      }
      if (rocking.isStarted && (moved || press)) {
        idle.move(rocking.currentPlayTime, if (press) maxOf(travelMs, PRESS_MS) else travelMs)
      }

      getLocationOnScreen(winLoc)
      val localX = x - winLoc[0].toFloat()
      val localY = y - winLoc[1].toFloat()
      val w = width.takeIf { it > 0 } ?: service.resources.displayMetrics.widthPixels
      val h = height.takeIf { it > 0 } ?: service.resources.displayMetrics.heightPixels
      val sx = if (localX + dp(36f) > w) -1f else 1f
      val sy = if (localY + dp(36f) > h) -1f else 1f
      val targetLeft = localX - tipPivot
      val targetTop = localY - tipPivot

      cursor.animate().cancel()
      if (cursor.alpha < 0.15f) {
        cursor.translationX = targetLeft
        cursor.translationY = targetTop
        cursor.scaleX = sx
        cursor.scaleY = sy
        cursor.alpha = 1f
      } else if (moved) {
        cursor.alpha = 1f
        cursor.animate()
          .translationX(targetLeft)
          .translationY(targetTop)
          .setDuration(travelMs)
          .setInterpolator(glide)
          .start()
      }

      if (press) {
        pulse.animate().cancel()
        pulse.translationX = localX - pulseBox / 2f
        pulse.translationY = localY - pulseBox / 2f
        pulse.alpha = 1f
        pulse.scaleX = 0.25f
        pulse.scaleY = 0.25f
        pulse.animate()
          .scaleX(1f)
          .scaleY(1f)
          .alpha(0f)
          .setDuration(300L)
          .start()

        cursor.scaleX = sx * 0.82f
        cursor.scaleY = sy * 0.74f
        cursor.animate()
          .scaleX(sx)
          .scaleY(sy)
          .setDuration(PRESS_MS)
          .setInterpolator(pressSpring)
          .start()
      }
    }

    fun fadeOut() {
      cursor.animate()
        .alpha(0f)
        .setDuration(220L)
        .withEndAction {
          rocking.cancel()
          cursor.rotation = 0f
          idle.reset()
        }
        .start()
    }

    fun stopAnimations() {
      pulse.animate().cancel()
      cursor.animate().cancel()
      rocking.cancel()
      idle.reset()
    }
  }

  companion object {
    private const val TAG = "TouchIndicator"
    private const val PRESS_MS = 185L
    private const val IDLE_HIDE_MS = 2_200L
  }
}
