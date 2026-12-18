package com.gemmadive.app

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.os.Build

/** Restarts the persistent voice listener after reboot when the user left it on. */
class BootReceiver : BroadcastReceiver() {
  override fun onReceive(context: Context, intent: Intent) {
    if (intent.action != Intent.ACTION_BOOT_COMPLETED) return
    val on = context.getSharedPreferences(VoiceService.PREFS, 0).getBoolean(VoiceService.KEY_VOICE, false)
    if (!on) return
    try {
      val svc = Intent(context, VoiceService::class.java)
      if (Build.VERSION.SDK_INT >= 26) context.startForegroundService(svc)
      else context.startService(svc)
    } catch (e: Exception) {
      android.util.Log.w("BootReceiver", "voice restart skipped: ${e.message}")
    }
  }
}
