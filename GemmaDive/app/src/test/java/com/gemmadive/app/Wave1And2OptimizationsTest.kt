package com.gemmadive.app

import java.io.File
import java.nio.file.Files
import kotlin.math.abs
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

  @Test
  fun wave2_4_partialSpeechShortensPauseTo180msOnClearButtonOrL1ReflexHit() {
    val pkg = "com.android.settings"
    val w = 1440
    val h = 3120
    val els = listOf(
      DiveElement(
        index = 1,
        kind = "ImageButton",
        label = "Search settings",
        cx = 1320,
        cy = 180,
        clickable = true,
        identifier = "search_action_bar",
      ),
      DiveElement(
        index = 2,
        kind = "ViewGroup",
        label = "Connections",
        cx = 540,
        cy = 480,
        clickable = true,
        identifier = "connections_row",
      ),
      DiveElement(
        index = 3,
        kind = "ViewGroup",
        label = "Connected devices",
        cx = 540,
        cy = 680,
        clickable = true,
        identifier = "connected_devices_row",
      ),
    )
    val hash = UiEngram.canonicalScreenHash(pkg, els, w, h)
    val snap = SpeculativeSnapshot(
      pkg = pkg,
      windowToken = "$pkg|1",
      elements = els,
      focused = null,
      screenHash = hash,
      screenW = w,
      screenH = h,
      capturedAtMs = fakeNow,
    )

    // Clear single-button Tier 0 match (score 140 >= 120) -> 180ms fast silence pause!
    assertTrue(InstantGrammar.previewConfidenceScore("tap Connections", els, null) >= 120)
    assertEquals(180L, CommandChainRunner.computePartialPauseMs("tap Connections", snap))
    assertEquals(180L, CommandChainRunner.computePartialPauseMs("go back", snap))

    // Unfinished tail word -> must stay at 560ms default pause
    assertEquals(560L, CommandChainRunner.computePartialPauseMs("tap the", snap))
    assertEquals(560L, CommandChainRunner.computePartialPauseMs("search for", snap))

    // Ambiguous partial prefix ("tap Connect" matches both Connections & Connected devices at 115 < 120) -> 560ms
    assertEquals(0, InstantGrammar.previewConfidenceScore("tap Connect", els, null))
    assertEquals(560L, CommandChainRunner.computePartialPauseMs("tap Connect", snap))

    // L1 Engram Reflex hit ("search for \"bluetooth\"" after 1 exact-chrome hit) -> 180ms fast pause!
    val ctx = UiEngram.buildContext(pkg, els, w, h, emptyList(), "search for \"wifi\"", hash)
    UiEngram.recordTransition(ctx, DiveAction.Tap(1), els[0], emptyList(), w, h, 999L)
    assertEquals(180L, CommandChainRunner.computePartialPauseMs("search for \"bluetooth\"", snap))
  }

  @Test
  fun wave2_5_clearLaneBTrimsPromptToTop8ControlsAnd16TokenBudgetSafely() {
    val pkg = "com.example.densesettings"
    val w = 1440
    val h = 3120
    val denseElements = (1..24).map { i ->
      DiveElement(
        index = i,
        kind = "ViewGroup",
        label = if (i == 19) "Advanced privacy" else "Menu row $i",
        cx = 540,
        cy = 200 + i * 100,
        clickable = true,
        identifier = "", // label-only so 1 hit stays in Lane B TEXT_LLM with alpha >= 0.55
      )
    }

    val ctx = UiEngram.buildContext(pkg, denseElements, w, h, emptyList(), "open advanced privacy")
    UiEngram.recordTransition(ctx, DiveAction.Tap(19), denseElements[18], emptyList(), w, h, 888L)

    val decision = UiEngram.route(
      pkg = pkg,
      elements = denseElements,
      focusedField = null,
      directTargets = emptyList(),
      screenW = w,
      screenH = h,
      prevActions = emptyList(),
      instruction = "open advanced privacy",
      isWebBrowser = false,
    )
    assertEquals(EngramLane.TEXT_LLM, decision.lane)
    assertTrue("Expected gate >= 0.55 for clear Lane B, got ${decision.gate}", decision.gate >= 0.55f)
    assertEquals(8, decision.prunedElements.size)
    assertTrue(decision.prunedElements.any { it.index == 19 })

    // Clear tap/menu turn -> 16-token fast cap; long typed payload or sendGoal -> safe 48-token cap
    assertEquals(16, AgentLoop.laneBMaxTokens(hasDirectTarget = false, engramGate = 0.68f, payloadSlot = "", hasSendGoal = false))
    assertEquals(16, AgentLoop.laneBMaxTokens(hasDirectTarget = true, engramGate = 0.42f, payloadSlot = "", hasSendGoal = false))
    assertEquals(48, AgentLoop.laneBMaxTokens(hasDirectTarget = true, engramGate = 0.72f, payloadSlot = "hi this is a multi word automated message", hasSendGoal = false))
    assertEquals(48, AgentLoop.laneBMaxTokens(hasDirectTarget = false, engramGate = 0.72f, payloadSlot = "ok", hasSendGoal = true))
    assertEquals(48, AgentLoop.laneBMaxTokens(hasDirectTarget = false, engramGate = 0.45f, payloadSlot = "", hasSendGoal = false))
  }

  @Test
  fun wave2_6_somViewportCropsDeadStatusNavMarginsStepsDownTo576pAndUnprojectsTapXy() {
    val w = 1440
    val h = 3120
    val standardControls = (1..12).map { i ->
      val cy = 320 + i * 180
      DiveElement(
        index = i,
        kind = "Button",
        label = "Control $i",
        cx = 720,
        cy = cy,
        left = 120,
        top = cy - 48,
        right = 1320,
        bottom = cy + 48,
        clickable = true,
      )
    }

    val vp = ControlService.computeSomViewport(w, h, standardControls)
    assertTrue("Expected top status bar crop > 0, got ${vp.cropTop}", vp.cropTop > 0)
    assertTrue("Expected cropped height < 3120, got ${vp.cropHeight}", vp.cropHeight < h)
    assertEquals(576, vp.dstW)
    assertTrue(
      "Expected >38% pixel reduction vs 720x1560, got ${vp.dstW}x${vp.dstH}",
      vp.dstW * vp.dstH < 720 * 1560 * 62 / 100,
    )

    // Verify tap_xy unprojection maps normalized cropped coordinates back to exact native pixel center
    val target = standardControls[5]
    val normX = target.cx * 1000.0 / w
    val normY = (target.cy - vp.cropTop) * 1000.0 / vp.cropHeight
    val (px, py) = ControlService.unprojectSomPoint(normX, normY, w, h, vp.cropTop, vp.cropHeight)
    assertTrue("Expected unprojected X within 2px, got $px vs ${target.cx}", abs(px - target.cx) <= 2f)
    assertTrue("Expected unprojected Y within 2px, got $py vs ${target.cy}", abs(py - target.cy) <= 2f)

    // Actionable button near very top edge (top = 24px) must NOT have its badge clipped!
    val topEdgeBtn = standardControls.first().copy(top = 24, cy = 60, bottom = 96)
    val vpTopEdge = ControlService.computeSomViewport(w, h, listOf(topEdgeBtn))
    assertEquals(0, vpTopEdge.cropTop)

    // Dense screen (> 36 actionable controls) keeps full 720p short edge so badges stay legible
    val denseControls = (1..40).map { i ->
      val cy = 240 + i * 65
      DiveElement(
        index = i,
        kind = "Button",
        label = "Item $i",
        cx = 720,
        cy = cy,
        left = 100,
        top = cy - 28,
        right = 1340,
        bottom = cy + 28,
        clickable = true,
      )
    }
    val vpDense = ControlService.computeSomViewport(w, h, denseControls)
    assertEquals(720, vpDense.dstW)
  }
}
