package com.gemmadive.app

import android.app.PendingIntent
import android.appwidget.AppWidgetManager
import android.appwidget.AppWidgetProvider
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.os.Build
import android.util.Log
import android.widget.RemoteViews

/**
 * Home Screen launch & status widget inspired by Joyride's StartWidget:
 * - Supports 1-tap pinning from inside GemmaDive (`requestPin`).
 * - Wakes the 30-second voice chain window directly (or opens setup if Accessibility/Model isn't ready).
 * - Auto-refreshes live state ("Awake · keep talking", "Working…", "Tap to speak").
 */
class DiveWidgetProvider : AppWidgetProvider() {

  override fun onUpdate(context: Context, manager: AppWidgetManager, appWidgetIds: IntArray) {
    manager.updateAppWidget(appWidgetIds, buildViews(context))
  }

  companion object {
    private const val TAG = "DiveWidget"

    fun requestPin(context: Context): Boolean {
      val manager = AppWidgetManager.getInstance(context)
      if (!manager.isRequestPinAppWidgetSupported) return false
      return manager.requestPinAppWidget(
        ComponentName(context, DiveWidgetProvider::class.java),
        null,
        null,
      )
    }

    fun refresh(context: Context) {
      try {
        val appCtx = context.applicationContext
        val manager = AppWidgetManager.getInstance(appCtx)
        val provider = ComponentName(appCtx, DiveWidgetProvider::class.java)
        val ids = manager.getAppWidgetIds(provider)
        if (ids.isNotEmpty()) {
          manager.updateAppWidget(ids, buildViews(appCtx))
        }
      } catch (e: RuntimeException) {
        Log.w(TAG, "widget refresh skipped: ${e.message}")
      }
    }

    private fun buildViews(context: Context): RemoteViews {
      val modelReady = ModelStore.engine != null &&
        ModelStore.loadedModel?.key == ModelStore.selectedModel(context).key
      val controlReady = ControlService.instance != null
      val voiceWanted = context.getSharedPreferences(VoiceService.PREFS, 0)
        .getBoolean(VoiceService.KEY_VOICE, false)
      val busy = VoiceBus.busy
      val awake = CommandChainRunner.isChainWindowOpen()
      val queued = CommandChainRunner.queuedCount()
      val listening = voiceWanted &&
        (VoiceBus.state == VoiceState.LISTENING || VoiceBus.state == VoiceState.RESTARTING)

      val subtitle = when {
        busy -> if (queued > 0) "Working (+$queued) · tap to stop" else "Working · tap to stop"
        awake -> "Awake · keep talking"
        listening -> "Listening · tap to wake"
        !modelReady || !controlReady -> "Tap to open GemmaDive"
        else -> "Tap to speak"
      }
      val tint = when {
        busy -> Color.parseColor("#F59E0B")
        awake -> Color.parseColor("#38BDF8")
        listening -> Color.parseColor("#10B981")
        else -> Color.parseColor("#94A3B8")
      }

      val pending = if (modelReady && controlReady) {
        val svc = Intent(context, VoiceService::class.java).setAction(VoiceService.ACTION_QUICK_WAKE)
        if (Build.VERSION.SDK_INT >= 26) {
          PendingIntent.getForegroundService(
            context,
            201,
            svc,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
          )
        } else {
          PendingIntent.getService(
            context,
            201,
            svc,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
          )
        }
      } else {
        val act = Intent(context, MainActivity::class.java).apply {
          action = MainActivity.ACTION_WIDGET_WAKE
          addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
        }
        PendingIntent.getActivity(
          context,
          202,
          act,
          PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
      }

      return RemoteViews(context.packageName, R.layout.dive_widget).apply {
        setTextViewText(R.id.widget_subtitle, subtitle)
        setTextColor(R.id.widget_subtitle, tint)
        setOnClickPendingIntent(R.id.widget_root, pending)
      }
    }
  }
}
