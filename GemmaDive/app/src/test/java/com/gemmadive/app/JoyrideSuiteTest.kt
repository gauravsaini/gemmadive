package com.gemmadive.app

import android.view.accessibility.AccessibilityWindowInfo
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class JoyrideSuiteTest {

  @Test
  fun voiceBarsSpringRisesAndSettlesCleanlyToZero() {
    val bars = VoiceBars()
    assertFalse(bars.isMoving)

    assertTrue(bars.onRmsDb(8.5f, 100L))
    assertTrue(bars.advance(160L))
    assertTrue(bars.heights[2] > 0.25f)
    assertTrue(bars.advance(300L))
    assertTrue(bars.heights[2] > 0.80f)

    bars.silence(320L)
    var t = 360L
    while (t <= 1_400L && bars.advance(t)) {
      t += 40L
    }
    assertFalse(bars.isMoving)
    for (h in bars.heights) {
      assertEquals(0f, h, 0.006f)
    }
  }

  @Test
  fun cursorIdleMaintainsContinuousPhaseAcrossMoves() {
    val idle = CursorIdle()
    val a1 = idle.angle(1_200L)
    assertTrue(abs(a1) > 0.5f)

    idle.move(1_200L, 120L)
    val duringPause = idle.angle(1_300L)
    assertTrue(abs(duringPause) < abs(a1))

    val afterResume = idle.angle(2_400L)
    assertTrue(abs(afterResume) <= 3.3f)
  }

  @Test
  fun navigationGuardBlocksSecurityDialogsAndAllowsSystemPanels() {
    assertFalse(
      NavigationGuard.isWindowAllowed(
        AccessibilityWindowInfo.TYPE_APPLICATION,
        "com.google.android.permissioncontroller",
        "com.gemmadive.app",
        isSystemNavigationPanel = false,
      )
    )
    assertFalse(
      NavigationGuard.isWindowAllowed(
        AccessibilityWindowInfo.TYPE_APPLICATION,
        "com.android.packageinstaller",
        "com.gemmadive.app",
        isSystemNavigationPanel = false,
      )
    )
    assertFalse(
      NavigationGuard.isWindowAllowed(
        AccessibilityWindowInfo.TYPE_SYSTEM,
        "com.android.systemui",
        "com.gemmadive.app",
        isSystemNavigationPanel = false,
      )
    )
    assertTrue(
      NavigationGuard.isWindowAllowed(
        AccessibilityWindowInfo.TYPE_SYSTEM,
        "com.android.systemui",
        "com.gemmadive.app",
        isSystemNavigationPanel = true,
      )
    )
    assertTrue(
      NavigationGuard.isWindowAllowed(
        AccessibilityWindowInfo.TYPE_APPLICATION,
        "com.android.settings",
        "com.gemmadive.app",
        isSystemNavigationPanel = false,
      )
    )
  }

  @Test
  fun controlsWaitTransitionsThroughReconnectGraceWindow() {
    val wait = ControlsWait()
    assertEquals(ControlsWait.Result.IDLE, wait.advance(100L, connected = false, enabledInSettings = false))

    wait.begin(1_000L)
    assertEquals(ControlsWait.Result.WAIT, wait.advance(2_000L, connected = false, enabledInSettings = true))
    assertEquals(ControlsWait.Result.READY, wait.advance(3_000L, connected = true, enabledInSettings = true))

    wait.begin(5_000L)
    assertEquals(ControlsWait.Result.TIMEOUT, wait.advance(10_500L, connected = false, enabledInSettings = true))
  }

  @Test
  fun diveInputEditorFlagsPasswordInputTypes() {
    assertTrue(DiveInputEditor.isSensitiveInputType(0x81)) // textPassword
    assertTrue(DiveInputEditor.isSensitiveInputType(0x91)) // textVisiblePassword
    assertTrue(DiveInputEditor.isSensitiveInputType(0xe1)) // textWebPassword
    assertTrue(DiveInputEditor.isSensitiveInputType(0x12)) // numberPassword
    assertFalse(DiveInputEditor.isSensitiveInputType(0x01)) // normal text
  }
}
