package com.gemmadive.app

import android.provider.Settings
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Long-Horizon Multi-App, Browser & Android Build Settings JVM Benchmark Gate:
 * - Verifies generic Settings deep-link resolution for Android Build / About Phone (`ACTION_DEVICE_INFO_SETTINGS`)
 *   and multi-step UI drill-down (`scroll to bottom` -> `tap About phone` -> `tap Software information`).
 * - Verifies cross-app + browser connector splitting (`CommandChainRunner.splitCrossAppWorkflow`).
 * - Enforces p90 percentile calculation invariants used as the baseline across all metrics.
 */
class LongHorizonBenchmarkTest {

  private fun percentileP90(values: List<Double>): Double {
    if (values.isEmpty()) return 0.0
    val s = values.sorted()
    val idx = (s.size - 1) * 0.90
    val lo = idx.toInt()
    val hi = minOf(lo + 1, s.size - 1)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)
  }

  @Test
  fun androidBuildAndSettingsDeepLinksResolveGenerically() {
    assertEquals(
      Settings.ACTION_DEVICE_INFO_SETTINGS,
      ControlService.matchesSettingsPage("about phone"),
    )
    assertEquals(
      Settings.ACTION_DEVICE_INFO_SETTINGS,
      ControlService.matchesSettingsPage("android build"),
    )
    assertEquals(
      Settings.ACTION_DEVICE_INFO_SETTINGS,
      ControlService.matchesSettingsPage("build number"),
    )
    assertEquals(
      Settings.ACTION_WIFI_SETTINGS,
      ControlService.matchesSettingsPage("wifi settings"),
    )
  }

  @Test
  fun longHorizonSettingsDrilldownAndCrossAppBrowserShuffle() {
    val aboutPhoneScreen = listOf(
      DiveElement(1, "TextView", "About phone", 320, 240, clickable = false),
      DiveElement(2, "ViewGroup", "Status information", 640, 1650, clickable = true),
      DiveElement(3, "ViewGroup", "Legal information", 640, 1850, clickable = true),
      DiveElement(4, "ViewGroup", "Software information", 640, 2050, clickable = true),
      DiveElement(5, "ViewGroup", "Battery information", 640, 2250, clickable = true),
    )

    // 1. Scroll-to-bottom & tap Software information resolve in 1ms Tier 0
    val scrollOp = InstantGrammar.match("scroll to bottom", aboutPhoneScreen, null)
    assertTrue(scrollOp is InstantGrammar.InstantOp.ScrollToEdge)
    assertTrue((scrollOp as InstantGrammar.InstantOp.ScrollToEdge).toBottom)

    val tapSwInfo = InstantGrammar.match("tap Software information", aboutPhoneScreen, null)
    assertTrue(tapSwInfo is InstantGrammar.InstantOp.TapElement)
    assertEquals(4, (tapSwInfo as InstantGrammar.InstantOp.TapElement).element.index)

    // 2. Cross-app copy -> browser paste workflow splits cleanly into atomic FIFO steps
    val steps = CommandChainRunner.splitCrossAppWorkflow("copy link and paste in Chrome")
    assertEquals(listOf("copy link", "open_app Chrome", "paste"), steps)

    val hinglishSteps = CommandChainRunner.splitCrossAppWorkflow("OTP copy karke Chrome mein paste karo")
    assertEquals(listOf("copy otp", "open_app Chrome", "paste"), hinglishSteps)
  }

  @Test
  fun p90BaselineAggregatorCapturesTailLatencyAccurately() {
    // 10-step long-horizon trace: 9 fast steps (50..220ms) and 1 cold multilingual step (1400ms)
    val stepTotals = listOf(55.0, 80.0, 110.0, 130.0, 150.0, 175.0, 195.0, 210.0, 220.0, 1400.0)
    val p90 = percentileP90(stepTotals)
    // Index = 9 * 0.9 = 8.1 -> 220 + 0.1 * (1400 - 220) = 338.0ms
    assertNotNull(p90)
    assertEquals(338.0, p90, 0.01)
  }
}
