package com.gemmadive.app

import android.accessibilityservice.AccessibilityService
import android.content.Context
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Handler
import android.os.Looper
import android.text.TextUtils
import android.util.Log
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.view.animation.AlphaAnimation
import android.view.animation.Animation
import android.widget.LinearLayout
import android.widget.TextView
import kotlin.math.roundToInt

private const val TAG = "StatusPill"

/** Lightweight process-scoped state bus for the floating companion pill + live VoiceBars meter. */
object CompanionStatus {
  const val PREFS = "gemmadive"
  const val KEY_PILL = "floating_pill_on"

  @Volatile var actionLabel: String = ""
    private set
  @Volatile var laneLabel: String = ""
    private set
  @Volatile var actionAtMs: Long = 0L
    private set
  @Volatile var listener: (() -> Unit)? = null
  @Volatile var rmsListener: ((Float) -> Unit)? = null

  fun isEnabled(context: Context): Boolean =
    context.applicationContext.getSharedPreferences(PREFS, 0).getBoolean(KEY_PILL, true)

  fun setEnabled(context: Context, enabled: Boolean) {
    context.applicationContext.getSharedPreferences(PREFS, 0)
      .edit().putBoolean(KEY_PILL, enabled).apply()
    listener?.invoke()
  }

  fun reportAction(label: String, lane: String = "") {
    actionLabel = label.trim().take(36)
    if (lane.isNotBlank()) laneLabel = lane.trim().take(10)
    actionAtMs = System.currentTimeMillis()
    listener?.invoke()
  }

  fun reportRms(rmsdB: Float) {
    rmsListener?.invoke(rmsdB)
  }

  fun clearAction() {
    actionLabel = ""
    laneLabel = ""
    actionAtMs = 0L
    listener?.invoke()
  }

  fun notifyChanged() {
    listener?.invoke()
  }
}

/**
 * Freefall + Joyride floating companion status pill rendered via TYPE_ACCESSIBILITY_OVERLAY:
 * - Animated live dot (emerald=listening, cyan=chain awake, amber=working/clicking, slate=idle)
 * - Critically-damped 5-band `VoiceBarsView` equalizer driven live by microphone RMS speech energy
 * - Short status or live click target ("Tap \"Connections\"", "Scroll down", etc.)
 * - Queue badge ("+3") when chained commands are waiting
 * - Tiny lane chip ("1ms", "Engram", "Text", "Vision") while acting
 */
class StatusPillOverlay(private val service: AccessibilityService) {
  private val main = Handler(Looper.getMainLooper())
  private val wm = service.getSystemService(WindowManager::class.java)
  private val density = service.resources.displayMetrics.density

  private var root: LinearLayout? = null
  private var dotView: View? = null
  private var voiceBarsView: VoiceBarsView? = null
  private var textView: TextView? = null
  private var laneBadge: TextView? = null
  private var queueBadge: TextView? = null
  private var dotBg: GradientDrawable? = null
  private var pillBg: GradientDrawable? = null

  private var attached = false
  @Volatile private var hiddenForCapture = false
  private var pulsing = false
  private var destroyed = false

  private val fadeRunnable = Runnable { refresh() }

  fun start() {
    CompanionStatus.listener = { main.post { refresh() } }
    CompanionStatus.rmsListener = { rms ->
      main.post {
        if (!destroyed && attached && !hiddenForCapture) {
          voiceBarsView?.updateRms(rms)
        }
      }
    }
    main.post { refresh() }
  }

  fun setHiddenForCapture(hidden: Boolean) {
    hiddenForCapture = hidden
    val v = root ?: return
    if (Looper.myLooper() == Looper.getMainLooper()) {
      v.visibility = if (hidden) View.INVISIBLE else View.VISIBLE
    } else {
      main.post { root?.visibility = if (hidden) View.INVISIBLE else View.VISIBLE }
    }
  }

  fun destroy() {
    destroyed = true
    CompanionStatus.listener = null
    CompanionStatus.rmsListener = null
    main.removeCallbacks(fadeRunnable)
    main.post { detach() }
  }

  private fun ensureAttached(): Boolean {
    if (attached && root != null) return true
    if (wm == null || destroyed) return false

    val padH = dp(12).roundToInt()
    val padV = dp(7).roundToInt()

    val container = LinearLayout(service).apply {
      orientation = LinearLayout.HORIZONTAL
      gravity = Gravity.CENTER_VERTICAL
      setPadding(padH, padV, padH, padV)
      elevation = dp(8)
      importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO_HIDE_DESCENDANTS
      val bg = GradientDrawable().apply {
        shape = GradientDrawable.RECTANGLE
        cornerRadius = dp(999)
        setColor(0xE80D1422.toInt())
        setStroke(dp(1).roundToInt().coerceAtLeast(1), 0x6638BDF8)
      }
      pillBg = bg
      background = bg
    }

    val dot = View(service).apply {
      val size = dp(8).roundToInt()
      layoutParams = LinearLayout.LayoutParams(size, size).apply {
        marginEnd = dp(6).roundToInt()
      }
      val bg = GradientDrawable().apply {
        shape = GradientDrawable.OVAL
        setColor(Color.parseColor("#10B981"))
      }
      dotBg = bg
      background = bg
    }

    val bars = VoiceBarsView(service).apply {
      layoutParams = LinearLayout.LayoutParams(dp(22).roundToInt(), dp(15).roundToInt()).apply {
        marginEnd = dp(7).roundToInt()
      }
      visibility = View.GONE
    }

    val statusLabel = TextView(service).apply {
      setTextColor(Color.parseColor("#F8FAFC"))
      setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
      typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
      maxLines = 1
      ellipsize = TextUtils.TruncateAt.END
      maxWidth = dp(200).roundToInt()
      text = "GemmaDive"
    }

    val lane = TextView(service).apply {
      setTextColor(Color.parseColor("#CBD5E1"))
      setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
      typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
      setPadding(dp(6).roundToInt(), dp(2).roundToInt(), dp(6).roundToInt(), dp(2).roundToInt())
      layoutParams = LinearLayout.LayoutParams(
        LinearLayout.LayoutParams.WRAP_CONTENT,
        LinearLayout.LayoutParams.WRAP_CONTENT,
      ).apply {
        marginStart = dp(7).roundToInt()
      }
      background = GradientDrawable().apply {
        shape = GradientDrawable.RECTANGLE
        cornerRadius = dp(999)
        setColor(0x33FFFFFF)
      }
      visibility = View.GONE
    }

    val queue = TextView(service).apply {
      setTextColor(Color.parseColor("#0A0F1A"))
      setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
      typeface = Typeface.DEFAULT_BOLD
      setPadding(dp(6).roundToInt(), dp(2).roundToInt(), dp(6).roundToInt(), dp(2).roundToInt())
      layoutParams = LinearLayout.LayoutParams(
        LinearLayout.LayoutParams.WRAP_CONTENT,
        LinearLayout.LayoutParams.WRAP_CONTENT,
      ).apply {
        marginStart = dp(6).roundToInt()
      }
      background = GradientDrawable().apply {
        shape = GradientDrawable.RECTANGLE
        cornerRadius = dp(999)
        setColor(Color.parseColor("#38BDF8"))
      }
      visibility = View.GONE
    }

    container.addView(dot)
    container.addView(bars)
    container.addView(statusLabel)
    container.addView(lane)
    container.addView(queue)

    val params = WindowManager.LayoutParams(
      WindowManager.LayoutParams.WRAP_CONTENT,
      WindowManager.LayoutParams.WRAP_CONTENT,
      WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
      WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
        WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
        WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
      PixelFormat.TRANSLUCENT,
    ).apply {
      gravity = Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
      y = dp(64).roundToInt()
    }

    return try {
      wm.addView(container, params)
      root = container
      dotView = dot
      voiceBarsView = bars
      textView = statusLabel
      laneBadge = lane
      queueBadge = queue
      attached = true
      true
    } catch (e: Exception) {
      Log.w(TAG, "pill attach failed: ${e.message}")
      false
    }
  }

  private fun detach() {
    val v = root ?: return
    dotView?.clearAnimation()
    pulsing = false
    try { wm?.removeViewImmediate(v) } catch (_: Exception) {}
    root = null
    dotView = null
    voiceBarsView = null
    textView = null
    laneBadge = null
    queueBadge = null
    attached = false
  }

  fun refresh() {
    if (destroyed) return
    if (!CompanionStatus.isEnabled(service)) {
      detach()
      return
    }
    val voiceState = VoiceBus.state
    val busy = VoiceBus.busy
    val queued = CommandChainRunner.queuedCount()
    val awake = CommandChainRunner.isChainWindowOpen()
    val now = System.currentTimeMillis()
    val actionFresh = CompanionStatus.actionLabel.isNotBlank() &&
      (now - CompanionStatus.actionAtMs <= ACTION_HOLD_MS)
    val micLive = voiceState == VoiceState.LISTENING ||
      voiceState == VoiceState.RESTARTING ||
      voiceState == VoiceState.WORKING

    val shouldShow = busy || queued > 0 || awake || actionFresh ||
      voiceState == VoiceState.LISTENING || voiceState == VoiceState.RESTARTING

    if (!shouldShow) {
      detach()
      return
    }
    if (!ensureAttached()) return

    val dotColor: Int
    val strokeColor: Int
    val label: String
    val shouldPulse: Boolean

    when {
      actionFresh -> {
        dotColor = Color.parseColor("#F59E0B")
        strokeColor = 0x88F59E0B.toInt()
        label = CompanionStatus.actionLabel
        shouldPulse = true
      }
      busy -> {
        dotColor = Color.parseColor("#F59E0B")
        strokeColor = 0x88F59E0B.toInt()
        label = if (queued > 0) "Working + listening" else "Working…"
        shouldPulse = true
      }
      awake -> {
        dotColor = Color.parseColor("#38BDF8")
        strokeColor = 0x8838BDF8.toInt()
        label = "Awake · keep talking"
        shouldPulse = true
      }
      voiceState == VoiceState.LISTENING || voiceState == VoiceState.RESTARTING -> {
        dotColor = Color.parseColor("#10B981")
        strokeColor = 0x6610B981
        label = "Listening"
        shouldPulse = true
      }
      else -> {
        dotColor = Color.parseColor("#64748B")
        strokeColor = 0x5564748B
        label = "Ready"
        shouldPulse = false
      }
    }

    dotBg?.setColor(dotColor)
    pillBg?.setStroke(dp(1).roundToInt().coerceAtLeast(1), strokeColor)
    textView?.text = label

    voiceBarsView?.apply {
      setTint(dotColor)
      visibility = if (micLive) View.VISIBLE else View.GONE
      if (!micLive) clearLevel()
    }

    val showLane = actionFresh && CompanionStatus.laneLabel.isNotBlank()
    laneBadge?.apply {
      visibility = if (showLane) View.VISIBLE else View.GONE
      if (showLane) text = CompanionStatus.laneLabel
    }

    queueBadge?.apply {
      visibility = if (queued > 0) View.VISIBLE else View.GONE
      if (queued > 0) text = "+$queued"
    }

    root?.visibility = if (hiddenForCapture) View.INVISIBLE else View.VISIBLE

    if (shouldPulse && !pulsing) {
      val anim = AlphaAnimation(1f, 0.35f).apply {
        duration = 650L
        repeatMode = Animation.REVERSE
        repeatCount = Animation.INFINITE
      }
      dotView?.startAnimation(anim)
      pulsing = true
    } else if (!shouldPulse && pulsing) {
      dotView?.clearAnimation()
      pulsing = false
    }

    main.removeCallbacks(fadeRunnable)
    if (actionFresh) {
      val waitLeft = (ACTION_HOLD_MS - (now - CompanionStatus.actionAtMs) + 40L).coerceAtLeast(120L)
      main.postDelayed(fadeRunnable, waitLeft)
    }
  }

  private fun dp(value: Int): Float = value * density

  companion object {
    private const val ACTION_HOLD_MS = 2_400L
  }
}
