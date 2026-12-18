package com.gemmadive.app

import android.app.PendingIntent
import android.content.Intent
import android.os.Build
import android.service.quicksettings.Tile
import android.service.quicksettings.TileService

/**
 * Quick Settings Tile inspired by Joyride's StartTile:
 * - Tapping wakes persistent voice listening + opens the 30s chain window in place without
 *   leaving the current app (or stops an active task if currently busy).
 * - If Accessibility or the model is not ready yet, launches MainActivity cleanly.
 */
class DiveTileService : TileService() {

  private val busListener: () -> Unit = { refreshTile() }

  override fun onStartListening() {
    super.onStartListening()
    VoiceBus.addTileObserver(busListener)
    refreshTile()
  }

  override fun onStopListening() {
    VoiceBus.removeTileObserver(busListener)
    super.onStopListening()
  }

  override fun onClick() {
    super.onClick()
    if (isLocked) {
      unlockAndRun { performToggle() }
    } else {
      performToggle()
    }
  }

  private fun performToggle() {
    val modelReady = ModelStore.engine != null &&
      ModelStore.loadedModel?.key == ModelStore.selectedModel(this).key
    val controlReady = ControlService.instance != null

    if (!modelReady || !controlReady) {
      val open = Intent(this, MainActivity::class.java).apply {
        action = MainActivity.ACTION_WIDGET_WAKE
        addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
      }
      if (Build.VERSION.SDK_INT >= 34) {
        val pi = PendingIntent.getActivity(
          this,
          101,
          open,
          PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        startActivityAndCollapse(pi)
      } else {
        @Suppress("DEPRECATION")
        startActivityAndCollapse(open)
      }
      return
    }

    val svc = Intent(this, VoiceService::class.java).setAction(VoiceService.ACTION_QUICK_WAKE)
    try {
      if (Build.VERSION.SDK_INT >= 26) startForegroundService(svc) else startService(svc)
    } catch (_: Exception) {}
    refreshTile()
  }

  private fun refreshTile() {
    val tile = qsTile ?: return
    val voiceWanted = getSharedPreferences(VoiceService.PREFS, 0)
      .getBoolean(VoiceService.KEY_VOICE, false)
    val state = VoiceBus.state
    val busy = VoiceBus.busy
    val awake = CommandChainRunner.isChainWindowOpen()
    val queued = CommandChainRunner.queuedCount()

    val active = voiceWanted &&
      (busy || awake || state == VoiceState.LISTENING || state == VoiceState.RESTARTING)
    tile.state = if (active) Tile.STATE_ACTIVE else Tile.STATE_INACTIVE
    tile.label = getString(R.string.app_name)
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
      tile.subtitle = when {
        busy -> if (queued > 0) "Chaining (+$queued)" else "Working…"
        awake -> "Awake · speak"
        active -> "Listening"
        else -> "Tap to wake"
      }
    }
    tile.updateTile()
  }
}
