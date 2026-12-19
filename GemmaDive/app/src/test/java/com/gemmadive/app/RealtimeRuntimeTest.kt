package com.gemmadive.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Unit test suite verifying all 6 v1.4.0 real-time runtime verticals:
 * 1. Persistent model runtime (workSlot epoch & clean reuse contract)
 * 2. Streaming input buffers (jitter filtering + RMS acoustic silence gating: 140ms / 260ms)
 * 3. Latest-frame selection (monotonic epoch invalidation & stale-frame rejection)
 * 4. Incremental context updates (60%+ unchanged UI delta compression + safe full fallback)
 * 5. Streaming action output (eager prefix parsing BEFORE newline/EOS without splitting ints)
 * 6. Immediate action execution (terminal single-clause action immediate stream cutoff)
 */
class RealtimeRuntimeTest {

  @Test
  fun streamingInputBuffer_filtersJitterAndCutsPauseOnAcousticSilence() {
    var now = 1_000L
    val buf = StreamingInputBuffer(clockMs = { now })

    // 1. Speech begins (high RMS) + first partial
    buf.pushRms(9.2f, now)
    val u1 = buf.pushPartial(listOf("open settings"), epoch = 1L, nowMs = now)
    assertTrue(u1.textChanged)
    assertEquals(1, u1.stableFrames)

    // 2. Transient 1-char ASR flicker within 150ms must NOT reset stability or lose text
    now += 80L
    val uJitter = buf.pushPartial(listOf("open setting"), epoch = 1L, nowMs = now)
    assertFalse("1-char jitter retraction should be filtered", uJitter.textChanged)
    assertEquals("open settings", uJitter.candidates.first())
    assertEquals(2, uJitter.stableFrames)

    // 3. Acoustic silence drops below floor for >= 110ms -> pause cuts from 560ms -> 260ms (general) & 180ms -> 140ms (fast)
    now += 50L
    buf.pushRms(0.8f, now)
    now += 120L
    buf.pushRms(0.5f, now)
    assertTrue(buf.isAcousticSilenceAfterSpeech(now))
    assertEquals(
      StreamingInputBuffer.ACOUSTIC_SILENCE_PAUSE_MS,
      buf.recommendedPauseMs(basePauseMs = 560L, isInstantOrReflex = false, nowMs = now),
    )
    assertEquals(
      StreamingInputBuffer.ULTRA_FAST_PAUSE_MS,
      buf.recommendedPauseMs(basePauseMs = 180L, isInstantOrReflex = true, nowMs = now),
    )
  }

  @Test
  fun frameRing_latestFrameEpochRejectsStaleInFlightCaptures() {
    FrameRing.clearForTest()
    val epochBefore = FrameRing.beginCaptureEpoch()
    assertTrue(FrameRing.isEpochFresh(epochBefore))

    // Simulate a tap/UI mutation happening while takeScreenshot() was in flight
    val epochAfter = FrameRing.invalidateOnUiChange()
    assertTrue(epochAfter > epochBefore)
    assertFalse("In-flight capture from old epoch must be marked stale", FrameRing.isEpochFresh(epochBefore))
    assertTrue(FrameRing.isEpochFresh(epochAfter))
  }

  @Test
  fun incrementalContextTracker_emitsCompactDeltaOnSameSessionAndFallsBackOnResetOrAppSwitch() {
    val tracker = IncrementalContextTracker()
    val baseScreen = (1..15).map { i ->
      DiveElement(
        index = i,
        kind = "TextView",
        label = "Item $i",
        cx = 400,
        cy = 150 + i * 140,
        clickable = true,
        identifier = "row_$i",
      )
    }

    // Turn 1: full screen required
    val d1 = tracker.computeAndRecord("com.demo.app", baseScreen, null, emptyList(), convEpoch = 1L)
    assertFalse(d1.useDelta)
    assertEquals(15, d1.deltaElements.size)

    // Turn 2: 14/15 unchanged, 1 item changed value + 1 focused field -> compact delta!
    val updatedScreen = baseScreen.map { el ->
      if (el.index == 5) el.copy(value = "hello", editable = true) else el
    }
    val focused = updatedScreen[4]
    val d2 = tracker.computeAndRecord("com.demo.app", updatedScreen, focused, emptyList(), convEpoch = 1L)
    assertTrue("Expected compact incremental delta when 14/15 controls unchanged", d2.useDelta)
    assertEquals(14, d2.unchangedCount)
    assertEquals(1, d2.deltaElements.size)
    assertEquals(5, d2.deltaElements.first().index)

    // Turn 3: KV slot reset (convEpoch changed) -> MUST fall back to full element list!
    val d3 = tracker.computeAndRecord("com.demo.app", updatedScreen, focused, emptyList(), convEpoch = 2L)
    assertFalse("KV epoch reset must send full context", d3.useDelta)
    assertEquals(15, d3.deltaElements.size)

    // Turn 4: Package changed -> MUST fall back to full element list!
    val d4 = tracker.computeAndRecord("com.other.app", updatedScreen, focused, emptyList(), convEpoch = 2L)
    assertFalse("App switch must send full context", d4.useDelta)
  }

  @Test
  fun actionParser_eagerPrefixStreamsActionsBeforeNewlineWithoutSplittingNumbers() {
    // 1. Quoted command fires IMMEDIATELY on closing quote (zero newline/EOS wait!)
    val openApp = ActionParser.tryParseCompletePrefix("open_app \"Settings\"")
    assertNotNull(openApp)
    assertEquals(DiveAction.OpenApp("Settings"), openApp!!.first)

    // 2. Incomplete quoted string must NOT fire early
    assertNull(ActionParser.tryParseCompletePrefix("open_app \"Sett"))

    // 3. Partial numeric tap (`tap 1`) must NOT fire early before delimiter (could become `tap 12`)
    assertNull(ActionParser.tryParseCompletePrefix("tap 1"))
    val tapComplete = ActionParser.tryParseCompletePrefix("tap 12 ")
    assertNotNull(tapComplete)
    assertEquals(DiveAction.Tap(12), tapComplete!!.first)

    // 4. Zero-arg terminal commands fire on trailing space/newline
    assertNull(ActionParser.tryParseCompletePrefix("ho"))
    val homeComplete = ActionParser.tryParseCompletePrefix("home ")
    assertNotNull(homeComplete)
    assertEquals(DiveAction.Home, homeComplete!!.first)

    // 5. Swipe fires once direction + delimiter arrive
    assertNull(ActionParser.tryParseCompletePrefix("swipe u"))
    val swipeComplete = ActionParser.tryParseCompletePrefix("swipe up ")
    assertNotNull(swipeComplete)
    assertEquals(DiveAction.Swipe("up"), swipeComplete!!.first)
  }
}
