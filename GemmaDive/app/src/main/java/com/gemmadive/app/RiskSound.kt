package com.gemmadive.app

import android.content.Context
import android.media.AudioManager
import android.media.ToneGenerator
import android.util.Log

/** Warning beep before risky actions (send/post/pay/buy/delete). Default ON,
    user can turn it off. The action always proceeds — sound is advisory only. */
object RiskSound {
  private const val PREFS = "gemmadive"
  private const val KEY = "risk_sound"

  fun isEnabled(ctx: Context): Boolean =
    ctx.getSharedPreferences(PREFS, 0).getBoolean(KEY, true)

  fun setEnabled(ctx: Context, on: Boolean) {
    ctx.getSharedPreferences(PREFS, 0).edit().putBoolean(KEY, on).apply()
  }

  fun play(ctx: Context) {
    if (!isEnabled(ctx)) return
    if (ModelStore.engine == null || ModelStore.loadedModel?.key != ModelStore.selectedModel(ctx).key) return
    Thread {
      try {
        val tone = ToneGenerator(AudioManager.STREAM_NOTIFICATION, 80)
        tone.startTone(ToneGenerator.TONE_PROP_BEEP, 300)
        Thread.sleep(350)
        tone.release()
      } catch (e: Exception) {
        Log.w("RiskSound", "beep failed: ${e.message}")
      }
    }.start()
  }
}
