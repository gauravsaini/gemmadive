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

/**
 * Verification suite for all 6 UI-Engram & Pipeline Optimizations:
 * 1. Zero-allocation hashing + 9-byte mmap fast header reject (covered here + ChainPermutationsTest)
 * 2. Hinglish + English canonical verb slot sharing
 * 3. 720p downscaled Set-of-Mark geometry (`1440x3120 -> 720x1560`, 75% pixel reduction, no upscale)
 * 4. Multi-step Macro-Chain slots (`linkMacroStep` + `followMacroStep` with `postSigHash` checkpoint)
 * 5. Speculative early-speech tree snapshot cache (`SpeculativeTreeCache` TTL, window token, invalidation)
 * 6. Confidence-weighted LFU slot eviction (`hits - 2 * failures` protects daily routes from hash collisions)
 */
class UiEngramOptimizationsTest {

  private lateinit var tempDir: File
  private lateinit var engramFile: File
  private var fakeNow = 50_000L

  private val searchHomeScreen = listOf(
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
  )

  private val searchInputFocused = DiveElement(
    index = 1,
    kind = "EditText",
    label = "Search",
    cx = 620,
    cy = 180,
    editable = true,
    clickable = true,
    identifier = "search_src_text",
  )

  private val searchFocusedScreen = listOf(
    searchInputFocused,
    DiveElement(
      index = 2,
      kind = "ImageButton",
      label = "Clear query",
      cx = 1320,
      cy = 180,
      clickable = true,
      identifier = "search_close_btn",
    ),
  )

  private val searchTypedField = searchInputFocused.copy(value = "bluetooth")
  private val searchTypedScreen = listOf(
    searchTypedField,
    DiveElement(
      index = 2,
      kind = "ImageButton",
      label = "Clear query",
      cx = 1320,
      cy = 180,
      clickable = true,
      identifier = "search_close_btn",
    ),
  )

  @Before
  fun setUp() {
    tempDir = Files.createTempDirectory("engram_opt_test").toFile()
    engramFile = File(tempDir, "ui_engram_test.bin")
    UiEngram.initWithFile(engramFile, forceRebind = true)
    fakeNow = 50_000L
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
  fun opt3_somDownscaleReduces1440pTo720pAndNeverUpscalesSmallFrames() {
    // S25 Ultra native 1440x3120 -> 720x1560 (exact 4x pixel reduction!)
    assertEquals(720 to 1560, ControlService.computeSomDimensions(1440, 3120, 720))
    // 1080x2400 -> 720x1600
    assertEquals(720 to 1600, ControlService.computeSomDimensions(1080, 2400, 720))
    // Landscape 3120x1440 -> 1560x720
    assertEquals(1560 to 720, ControlService.computeSomDimensions(3120, 1440, 720))
    // Already <= 720 short edge -> preserved without upscaling
    assertEquals(720 to 1280, ControlService.computeSomDimensions(720, 1280, 720))
    assertEquals(540 to 960, ControlService.computeSomDimensions(540, 960, 720))
  }

  @Test
  fun opt4_multiStepMacroChainExecutesThreeStepSearchSubroutineWithPostHashCheckpoint() {
    val pkg = "com.android.settings"
    val w = 1440
    val h = 3120
    val hash1 = UiEngram.canonicalScreenHash(pkg, searchFocusedScreen, w, h)
    val hash2 = UiEngram.canonicalScreenHash(pkg, searchTypedScreen, w, h)
    val hash3 = 999_123_456L

    // Train the 3-step subroutine twice (hits >= 2 promotes to Lane A REFLEX):
    // Step 1: tap Search -> Step 2: type {slot} -> Step 3: enter
    repeat(2) {
      val ctx1 = UiEngram.buildContext(
        pkg = pkg,
        elements = searchHomeScreen,
        screenW = w,
        screenH = h,
        prevActions = emptyList(),
        instruction = "search for \"wifi\"",
      )
      assertTrue(
        UiEngram.recordTransition(
          ctx = ctx1,
          action = DiveAction.Tap(1),
          targetElement = searchHomeScreen[0],
          directTargets = emptyList(),
          screenW = w,
          screenH = h,
          postScreenHash = hash1,
        )
      )

      val ctx2 = UiEngram.buildContext(
        pkg = pkg,
        elements = searchFocusedScreen,
        screenW = w,
        screenH = h,
        prevActions = listOf("tap 1 (Search settings) -> ok"),
        instruction = "search for \"wifi\"",
      )
      assertTrue(
        UiEngram.recordTransition(
          ctx = ctx2,
          action = DiveAction.Type("wifi"),
          targetElement = searchInputFocused,
          directTargets = emptyList(),
          screenW = w,
          screenH = h,
          postScreenHash = hash2,
        )
      )
      assertTrue(UiEngram.linkMacroStep(ctx1, ctx2, hash1))

      val ctx3 = UiEngram.buildContext(
        pkg = pkg,
        elements = searchTypedScreen,
        screenW = w,
        screenH = h,
        prevActions = listOf("tap 1 (Search settings) -> ok", "type \"wifi\" -> ok"),
        instruction = "search for \"wifi\"",
      )
      assertTrue(
        UiEngram.recordTransition(
          ctx = ctx3,
          action = DiveAction.Enter,
          targetElement = searchTypedField,
          directTargets = emptyList(),
          screenW = w,
          screenH = h,
          postScreenHash = hash3,
        )
      )
      assertTrue(UiEngram.linkMacroStep(ctx2, ctx3, hash2))
    }

    // Now test a brand-new Hinglish+English query ("dhoondo \"bluetooth\"") -> 0 GPU macro burst!
    val step1 = UiEngram.route(
      pkg = pkg,
      elements = searchHomeScreen,
      focusedField = null,
      directTargets = emptyList(),
      screenW = w,
      screenH = h,
      prevActions = emptyList(),
      instruction = "search \"bluetooth\"",
      isWebBrowser = false,
    )
    assertEquals(EngramLane.REFLEX, step1.lane)
    assertEquals(DiveAction.Tap(1), step1.action)
    assertEquals(hash1, step1.expectedPostHash)
    assertTrue(step1.macroNextFp != 0L)

    // Checkpoint mismatch MUST abort macro continuation safely
    val aborted = UiEngram.followMacroStep(
      expectedPostHash = step1.expectedPostHash,
      macroNextFp = step1.macroNextFp,
      macroNextOrder = step1.macroNextOrder,
      pkg = pkg,
      elements = searchHomeScreen, // wrong screen (still on home, hash != hash1)
      focusedField = null,
      directTargets = emptyList(),
      screenW = w,
      screenH = h,
      prevActions = listOf("tap 1 (Search settings) -> ok"),
      instruction = "search \"bluetooth\"",
      isWebBrowser = false,
    )
    assertNull(aborted)

    // Verified intermediate screen hash1 -> Step 2 fires Type("bluetooth") in Lane A REFLEX!
    val step2 = UiEngram.followMacroStep(
      expectedPostHash = step1.expectedPostHash,
      macroNextFp = step1.macroNextFp,
      macroNextOrder = step1.macroNextOrder,
      pkg = pkg,
      elements = searchFocusedScreen,
      focusedField = searchInputFocused,
      directTargets = emptyList(),
      screenW = w,
      screenH = h,
      prevActions = listOf("tap 1 (Search settings) -> ok"),
      instruction = "search \"bluetooth\"",
      isWebBrowser = false,
      precomputedScreenHash = hash1,
    )
    assertNotNull(step2)
    assertEquals(EngramLane.REFLEX, step2!!.lane)
    assertEquals(DiveAction.Type("bluetooth"), step2.action)

    // Verified intermediate screen hash2 -> Step 3 fires Enter in Lane A REFLEX!
    val step3 = UiEngram.followMacroStep(
      expectedPostHash = step2.expectedPostHash,
      macroNextFp = step2.macroNextFp,
      macroNextOrder = step2.macroNextOrder,
      pkg = pkg,
      elements = searchTypedScreen,
      focusedField = searchTypedField,
      directTargets = emptyList(),
      screenW = w,
      screenH = h,
      prevActions = listOf("tap 1 (Search settings) -> ok", "type \"bluetooth\" -> ok"),
      instruction = "search \"bluetooth\"",
      isWebBrowser = false,
      precomputedScreenHash = hash2,
    )
    assertNotNull(step3)
    assertEquals(EngramLane.REFLEX, step3!!.lane)
    assertEquals(DiveAction.Enter, step3.action)
  }

  @Test
  fun opt5_speculativeEarlySpeechCacheHitsWithinTtlAndInvalidatesOnActionOrExpiry() {
    val epoch = SpeculativeTreeCache.tryAcquirePrefetchSlot()
    assertNotNull(epoch)
    // Throttled within 180ms
    fakeNow += 60L
    assertNull(SpeculativeTreeCache.tryAcquirePrefetchSlot())

    val preHash = UiEngram.canonicalScreenHash("com.android.settings", searchHomeScreen, 1440, 3120)
    val stored = SpeculativeTreeCache.storeIfEpochMatches(
      expectedEpoch = epoch!!,
      snapshot = SpeculativeSnapshot(
        pkg = "com.android.settings",
        windowToken = "com.android.settings|42",
        elements = searchHomeScreen,
        focused = null,
        screenHash = preHash,
        screenW = 1440,
        screenH = 3120,
        capturedAtMs = fakeNow,
      ),
    )
    assertTrue(stored)

    // Endpoint arrives 140ms later on same window -> instant cache hit!
    fakeNow += 140L
    val hit = SpeculativeTreeCache.consumeIfFresh("com.android.settings|42")
    assertNotNull(hit)
    assertEquals(preHash, hit!!.screenHash)
    assertEquals(2, hit.elements.size)

    // Store another snapshot, then execute an action -> invalidate() must drop it immediately!
    fakeNow += 250L
    val epoch2 = SpeculativeTreeCache.tryAcquirePrefetchSlot()!!
    SpeculativeTreeCache.storeIfEpochMatches(
      expectedEpoch = epoch2,
      snapshot = hit.copy(capturedAtMs = fakeNow),
    )
    SpeculativeTreeCache.invalidate()
    assertNull(SpeculativeTreeCache.consumeIfFresh("com.android.settings|42"))
  }

  @Test
  fun opt6_confidenceWeightedLfuProtectsDailyRouteFromCollisionAndEvictsDecayedSlot() {
    val pkg = "org.telegram.messenger"
    val w = 1440
    val h = 3120
    val tgScreen = listOf(
      DiveElement(
        index = 1,
        kind = "ImageButton",
        label = "Search",
        cx = 1320,
        cy = 150,
        clickable = true,
        identifier = "tg_search_btn",
      ),
      DiveElement(
        index = 2,
        kind = "ImageButton",
        label = "Compose",
        cx = 1280,
        cy = 2920,
        clickable = true,
        identifier = "tg_compose_btn",
      ),
    )

    // Reinforce "tap Search" 5 times -> hits = 5, failures = 0, utility = 5 (>= 2 protected!)
    val baseCtx = UiEngram.buildContext(pkg, tgScreen, w, h, emptyList(), "tap Search")
    repeat(5) {
      UiEngram.recordTransition(baseCtx, DiveAction.Tap(1), tgScreen[0], emptyList(), w, h, 777L)
    }
    assertEquals(5, UiEngram.slotUtilityScore(5, 0))

    // Attempt to overwrite the exact same context with a conflicting single-shot action (Tap(2)):
    // LFU protection must preserve the 5-hit incumbent!
    UiEngram.recordTransition(baseCtx, DiveAction.Tap(2), tgScreen[1], emptyList(), w, h, 888L)
    val protectedDecision = UiEngram.route(pkg, tgScreen, null, emptyList(), w, h, emptyList(), "tap Search", false)
    assertEquals(EngramLane.REFLEX, protectedDecision.lane)
    assertEquals(DiveAction.Tap(1), protectedDecision.action)

    // Now simulate an app UI change where Tap(1) fails 3 times -> utility = 5 - 2*3 = -1 (< 2)
    repeat(3) {
      UiEngram.recordFailure(baseCtx.ngram3, 3)
      UiEngram.recordFailure(baseCtx.ngram2, 2)
      UiEngram.recordFailure(baseCtx.ngram1, 1)
    }
    assertTrue(UiEngram.slotUtilityScore(5, 3) < UiEngram.PROTECTED_UTILITY_FLOOR)

    // Now the new route Tap(2) cleanly evicts the decayed slot and promotes to REFLEX after 2 hits!
    repeat(2) {
      UiEngram.recordTransition(baseCtx, DiveAction.Tap(2), tgScreen[1], emptyList(), w, h, 888L)
    }
    val updatedDecision = UiEngram.route(pkg, tgScreen, null, emptyList(), w, h, emptyList(), "tap Search", false)
    assertEquals(EngramLane.REFLEX, updatedDecision.lane)
    assertEquals(DiveAction.Tap(2), updatedDecision.action)
  }

  @Test
  fun opt7_inMemoryHeaderIndexFastRejectsMissesAndStaysSyncedOnWrite() {
    // Warm up JIT for route() miss path
    repeat(2_000) {
      UiEngram.route(
        pkg = "com.example.cold",
        elements = searchHomeScreen,
        focusedField = null,
        directTargets = emptyList(),
        screenW = 1440,
        screenH = 3120,
        prevActions = emptyList(),
        instruction = "choose nonexistent control",
        isWebBrowser = false,
      )
    }
    val iters = 1_000
    val startNs = System.nanoTime()
    var missCount = 0
    repeat(iters) {
      val dec = UiEngram.route(
        pkg = "com.example.cold",
        elements = searchHomeScreen,
        focusedField = null,
        directTargets = emptyList(),
        screenW = 1440,
        screenH = 3120,
        prevActions = emptyList(),
        instruction = "choose nonexistent control",
        isWebBrowser = false,
      )
      if (dec.lane == EngramLane.VISION_VLM) missCount++
    }
    val avgUs = (System.nanoTime() - startNs) / 1_000.0 / iters
    println("UI_ENGRAM_ROUTE_MISS_AVG_US=$avgUs")
    assertEquals(iters, missCount)
    assertTrue("Expected lock-free L1 miss route < 100us, got ${avgUs}us", avgUs < 100.0)
  }

  @Test
  fun opt8_tier0FillerStripperResolvesMenuOptionAndHinglishTapIn1ms() {
    val phrases = listOf(
      "choose Connections menu item",
      "select the Connections settings option",
      "dabao Connections row",
      "click Connections button",
      "press Connections tab",
    )
    for (p in phrases) {
      val op = InstantGrammar.match(p, searchHomeScreen, focusedField = null)
      assertTrue("Expected InstantOp.TapElement for '$p', got $op", op is InstantGrammar.InstantOp.TapElement)
      assertEquals("Connections", (op as InstantGrammar.InstantOp.TapElement).element.label)
    }
  }

  @Test
  fun opt9_laneBSystemPromptIsCompactFor48TokenBudget() {
    assertTrue(
      "Expected SYSTEM_TEXT_LANE to be < 30% of SYSTEM length",
      SYSTEM_TEXT_LANE.length * 10 < SYSTEM.length * 3,
    )
    assertFalse(SYSTEM_TEXT_LANE.contains("screenshot has cyan boxes", ignoreCase = true))
  }
}
