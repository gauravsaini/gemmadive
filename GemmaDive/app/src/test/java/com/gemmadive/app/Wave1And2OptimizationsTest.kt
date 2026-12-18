package com.gemmadive.app

import java.io.File
import java.nio.file.Files
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

class Wave1And2OptimizationsTest {

  private lateinit var tempDir: File
  private lateinit var engramFile: File
  private var fakeNow = 80_000L

  @Before
  fun setUp() {
    tempDir = Files.createTempDirectory("wave12_opt_test").toFile()
    engramFile = File(tempDir, "ui_engram_wave12.bin")
    UiEngram.initWithFile(engramFile, forceRebind = true)
    fakeNow = 80_000L
    SpeculativeTreeCache.clockMs = { fakeNow }
    SpeculativeTreeCache.clearForTest()
  }

  @After
  fun tearDown() {
    SpeculativeTreeCache.clockMs = { android.os.SystemClock.elapsedRealtime() }
    SpeculativeTreeCache.clearForTest()
    tempDir.deleteRecursively()
  }

  @Test
  fun wave1_1_richWebBrowserPageUnlocksFastLanesWhileBlankCanvasKeepsVisionGuard() {
    val pkg = "org.mozilla.firefox"
    val w = 1440
    val h = 3120

    // Label-only web link (no viewId -> liveScore = 0.92 < 0.95)
    val targetLink = DiveElement(
      index = 5,
      kind = "View",
      label = "Documentation",
      cx = 400,
      cy = 900,
      clickable = true,
      identifier = "",
    )
    val richDomElements = (1..8).map { i ->
      if (i == 5) targetLink
      else DiveElement(
        index = i,
        kind = "View",
        label = "Nav Item $i",
        cx = 200 + i * 80,
        cy = 500 + i * 90,
        clickable = true,
      )
    }

    // Train twice on rich DOM page so slot reaches hits=2, liveScore=0.92
    val richCtx = UiEngram.buildContext(pkg, richDomElements, w, h, emptyList(), "open documentation section")
    repeat(2) {
      UiEngram.recordTransition(richCtx, DiveAction.Tap(5), targetLink, emptyList(), w, h, 1234L)
    }
    assertTrue(UiEngram.isRichWebPage(richDomElements, emptyList()))

    val richDecision = UiEngram.route(
      pkg = pkg,
      elements = richDomElements,
      focusedField = null,
      directTargets = emptyList(),
      screenW = w,
      screenH = h,
      prevActions = emptyList(),
      instruction = "open documentation section",
      isWebBrowser = true,
      labeledClickableCount = ControlService.countLabeledClickableControls(richDomElements),
    )
    assertTrue(
      "Expected rich web page (>=8 labeled controls) to unlock fast lane, got ${richDecision.lane}",
      richDecision.lane == EngramLane.REFLEX || richDecision.lane == EngramLane.TEXT_LLM,
    )

    // Sparse canvas page (<8 labeled controls, no exact directTargets, liveScore=0.92 < 0.95) -> stays VISION_VLM
    val sparseCanvasElements = listOf(
      DiveElement(index = 1, kind = "EditText", label = "Search or enter address", cx = 500, cy = 150, clickable = true, editable = true),
      targetLink.copy(index = 2),
    )
    val sparseCtx = UiEngram.buildContext(pkg, sparseCanvasElements, w, h, emptyList(), "open documentation section")
    repeat(2) {
      UiEngram.recordTransition(sparseCtx, DiveAction.Tap(2), sparseCanvasElements[1], emptyList(), w, h, 5678L)
    }
    assertFalse(UiEngram.isRichWebPage(sparseCanvasElements, emptyList()))
    val sparseDecision = UiEngram.route(
      pkg = pkg,
      elements = sparseCanvasElements,
      focusedField = null,
      directTargets = emptyList(),
      screenW = w,
      screenH = h,
      prevActions = emptyList(),
      instruction = "open documentation section",
      isWebBrowser = true,
      labeledClickableCount = ControlService.countLabeledClickableControls(sparseCanvasElements),
    )
    assertEquals(EngramLane.VISION_VLM, sparseDecision.lane)
  }

  @Test
  fun wave1_2_settledScreenSnapshotSupportsPeekAndWarmNextStepReuse() {
    val els = listOf(
      DiveElement(index = 1, kind = "Button", label = "Connections", cx = 540, cy = 480, clickable = true),
      DiveElement(index = 2, kind = "Button", label = "Display", cx = 540, cy = 680, clickable = true),
    )
    val snap = SpeculativeSnapshot(
      pkg = "com.android.settings",
      windowToken = "com.android.settings|99",
      elements = els,
      focused = null,
      screenHash = 424242L,
      screenW = 1440,
      screenH = 3120,
      capturedAtMs = fakeNow,
    )
    assertTrue(SpeculativeTreeCache.storeSettled(snap))

    // Post-settle hash computation peeks without evicting the cached snapshot
    fakeNow += 40L
    val peeked = SpeculativeTreeCache.peekIfFresh("com.android.settings|99")
    assertNotNull(peeked)
    assertTrue(peeked!!.fromSettled)
    assertEquals(2, peeked.labeledClickableCount)

    // Next chained command arrives 750ms after settle (> 450ms speech TTL, <= 1200ms settled TTL) -> warm hit!
    fakeNow += 710L
    val consumed = SpeculativeTreeCache.consumeIfFresh("com.android.settings|99")
    assertNotNull(consumed)
    assertEquals(424242L, consumed!!.screenHash)

    // Once consumed (or invalidated), cache is empty
    assertNull(SpeculativeTreeCache.consumeIfFresh("com.android.settings|99"))
  }

  @Test
  fun wave1_3_secondVisitExactUiChromeUnlocksLaneAReflexWhileDynamicAndPartialKeepTwoHitRule() {
    val pkg = "com.android.settings"
    val w = 1440
    val h = 3120
    val chromeBtn = DiveElement(
      index = 1,
      kind = "ImageButton",
      label = "Search settings",
      cx = 1320,
      cy = 180,
      clickable = true,
      identifier = "search_action_bar",
    )
    val labelOnlyBtn = DiveElement(
      index = 2,
      kind = "ViewGroup",
      label = "Advanced features",
      cx = 540,
      cy = 980,
      clickable = true,
      identifier = "",
    )
    val dynamicContact = DiveElement(
      index = 3,
      kind = "ViewGroup",
      label = "Alex",
      cx = 540,
      cy = 1280,
      clickable = true,
      identifier = "contact_row",
    )
    val screen = listOf(chromeBtn, labelOnlyBtn, dynamicContact)

    // 1. Exact UI chrome (both selectorId & selectorLabel present, KIND_TAP_CHROME, 1 hit, 0 failures)
    val chromeCtx = UiEngram.buildContext(pkg, screen, w, h, emptyList(), "search for \"wifi\"")
    assertTrue(UiEngram.recordTransition(chromeCtx, DiveAction.Tap(1), chromeBtn, emptyList(), w, h, 111L))

    // Very second visit ("search for \"bluetooth\"") MUST fire 0-GPU Lane A REFLEX immediately!
    val secondVisitChrome = UiEngram.route(
      pkg = pkg,
      elements = screen,
      focusedField = null,
      directTargets = emptyList(),
      screenW = w,
      screenH = h,
      prevActions = emptyList(),
      instruction = "search for \"bluetooth\"",
      isWebBrowser = false,
    )
    assertEquals(EngramLane.REFLEX, secondVisitChrome.lane)
    assertEquals(DiveAction.Tap(1), secondVisitChrome.action)

    // 2. Dynamic target (KIND_TAP_TARGET) with 1 hit MUST keep the 2-hit rule (TEXT_LLM on 2nd visit)
    val dynCtx = UiEngram.buildContext("org.telegram.messenger", screen, w, h, emptyList(), "tap Alex")
    assertTrue(
      UiEngram.recordTransition(
        ctx = dynCtx,
        action = DiveAction.Tap(3),
        targetElement = dynamicContact,
        directTargets = listOf(dynamicContact),
        screenW = w,
        screenH = h,
        postScreenHash = 222L,
      )
    )
    val secondVisitDynamic = UiEngram.route(
      pkg = "org.telegram.messenger",
      elements = screen,
      focusedField = null,
      directTargets = listOf(dynamicContact),
      screenW = w,
      screenH = h,
      prevActions = emptyList(),
      instruction = "tap Alex",
      isWebBrowser = false,
    )
    assertEquals(EngramLane.TEXT_LLM, secondVisitDynamic.lane)

    // 3. Label-only chrome (missing selectorId) with 1 hit MUST also keep the 2-hit rule
    val partialCtx = UiEngram.buildContext("com.example.partial", screen, w, h, emptyList(), "open advanced section")
    assertTrue(
      UiEngram.recordTransition(
        ctx = partialCtx,
        action = DiveAction.Tap(2),
        targetElement = labelOnlyBtn,
        directTargets = emptyList(),
        screenW = w,
        screenH = h,
        postScreenHash = 333L,
      )
    )
    val secondVisitPartial = UiEngram.route(
      pkg = "com.example.partial",
      elements = screen,
      focusedField = null,
      directTargets = emptyList(),
      screenW = w,
      screenH = h,
      prevActions = emptyList(),
      instruction = "open advanced section",
      isWebBrowser = false,
    )
    assertEquals(EngramLane.TEXT_LLM, secondVisitPartial.lane)
  }
}
