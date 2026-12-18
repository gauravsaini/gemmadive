package com.gemmadive.app

import android.view.accessibility.AccessibilityNodeInfo
import android.view.accessibility.AccessibilityWindowInfo

/**
 * Stock-Android window safety & Accessibility reconnect policies inspired by Joyride:
 * 1. Blocks autonomous touch/edit inside OS permission controllers and package installers.
 * 2. Allows SystemUI only when a user-facing navigation panel (Quick Settings, Notifications,
 *    or Volume panel) is open.
 * 3. Provides deterministic `ControlsWait` state machine while Android rebinds ControlService.
 */
object NavigationGuard {
  private val blockedSecurityPackages = setOf(
    "com.android.permissioncontroller",
    "com.google.android.permissioncontroller",
    "com.samsung.android.permissioncontroller",
    "com.android.packageinstaller",
    "com.google.android.packageinstaller",
  )

  private val systemPanelIds = listOf(
    "notification_stack_scroller",
    "qs_panel",
    "quick_settings_panel",
    "volume_panel_expand_view_contents",
  )

  fun isBlockedSecurityPackage(pkg: String?): Boolean =
    pkg != null && pkg in blockedSecurityPackages

  fun isWindowAllowed(
    windowType: Int,
    pkg: String?,
    selfPackage: String,
    isSystemNavigationPanel: Boolean,
  ): Boolean {
    if (pkg.isNullOrBlank() || pkg == selfPackage) return false
    if (pkg in blockedSecurityPackages) return false
    if (windowType != AccessibilityWindowInfo.TYPE_APPLICATION &&
      windowType != AccessibilityWindowInfo.TYPE_SYSTEM &&
      windowType != AccessibilityWindowInfo.TYPE_ACCESSIBILITY_OVERLAY
    ) return false
    return when (pkg) {
      "com.android.systemui" -> isSystemNavigationPanel
      else -> windowType == AccessibilityWindowInfo.TYPE_APPLICATION ||
        windowType == AccessibilityWindowInfo.TYPE_ACCESSIBILITY_OVERLAY
    }
  }

  fun isSystemNavigationPanel(root: AccessibilityNodeInfo?): Boolean {
    if (root == null) return false
    try {
      if (systemPanelIds.any {
          root.findAccessibilityNodeInfosByViewId("com.android.systemui:id/$it").isNotEmpty()
        }
      ) return true
      val queue = ArrayDeque<AccessibilityNodeInfo>()
      queue.add(root)
      var remaining = 24
      while (queue.isNotEmpty()) {
        val node = queue.removeFirst()
        if (node.viewIdResourceName == "com.android.systemui:id/VolumePanel") return true
        for (i in 0 until minOf(node.childCount, remaining)) {
          remaining--
          node.getChild(i)?.let(queue::addLast)
        }
      }
    } catch (_: Exception) {}
    return false
  }
}

/** Deterministic 5-second grace window when waiting for Android to rebind AccessibilityService. */
class ControlsWait(var deadlineMs: Long = 0L) {
  enum class Result { IDLE, ENABLE, WAIT, READY, TIMEOUT }

  fun begin(nowMs: Long) {
    deadlineMs = nowMs + RECONNECT_MS
  }

  fun advance(nowMs: Long, connected: Boolean, enabledInSettings: Boolean): Result {
    val result = when {
      deadlineMs == 0L -> Result.IDLE
      !enabledInSettings -> Result.ENABLE
      connected -> Result.READY
      nowMs >= deadlineMs -> Result.TIMEOUT
      else -> Result.WAIT
    }
    if (result != Result.WAIT) deadlineMs = 0L
    return result
  }

  companion object {
    const val RECONNECT_MS = 5_000L
  }
}
