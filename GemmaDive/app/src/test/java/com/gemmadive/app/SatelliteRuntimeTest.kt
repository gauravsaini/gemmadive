package com.gemmadive.app

import java.io.File
import java.nio.file.Files
import kotlin.math.abs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Verification suite for Wave 1 Satellite Runtime Improvements:
 * - #6 Strict Core Scheduling (real-time control boost + background append-only PerfAnalytics I/O)
 * - #2 Prompt Telemetry Compression (>= 42% prompt listing size reduction + 1-byte role encoding)
 * - #5 Coarse-to-Fine Vision Crop + 2-Stage Optical Zoom (432p Scout, ~384px Target Patch, 1:1 native Zoom)
 */
class SatelliteRuntimeTest {

  @Test
  fun wave1_6_coreSchedulerSeparatesRealtimeControlAndBackgroundAppendPersistence() {
    val tempDir = Files.createTempDirectory("core_sched_test").toFile()
    try {
      val logFile = File(tempDir, "analytics.jsonl")
      val beforeBoosts = CoreScheduler.totalRealtimeBoosts
      val res = CoreScheduler.runRealtimeControl { 42 }
      assertEquals(42, res)
      assertTrue(CoreScheduler.totalRealtimeBoosts > beforeBoosts)

      // Background I/O queue executes off-thread and appends lines in O(1), compacting at 320 cap
      CoreScheduler.submitBackgroundIo {
        for (i in 1..340) {
          PerfAnalytics.persistLineToFile(
            file = logFile,
            line = """{"id":$i,"ok":true}""",
            forceCompact = (i == 340),
          )
        }
      }
      assertTrue(PerfAnalytics.flushForTest(2_000L))
      assertTrue(logFile.exists())
      val lines = logFile.readLines().filter { it.isNotBlank() }
      assertEquals("Compaction must bound analytics.jsonl to 320 lines", 320, lines.size)
      assertTrue(lines.first().contains("\"id\":21"))
      assertTrue(lines.last().contains("\"id\":340"))
    } finally {
      tempDir.deleteRecursively()
    }
  }

  @Test
  fun wave1_2_promptTelemetryCompressesControlsOver42PctWhilePreservingRolesAndIds() {
    val w = 1440
    val h = 3120
    val sampleScreen = listOf(
      DiveElement(1, "ImageButton", "", 1320, 160, clickable = true, identifier = "toolbar_more_menu"),
      DiveElement(2, "EditText", "Search settings", 640, 280, editable = true, clickable = true, value = "build", identifier = "search_src_text"),
      DiveElement(3, "Switch", "Wi-Fi", 1240, 520, clickable = true, checked = true, identifier = "switch_widget"),
      DiveElement(4, "Switch", "Bluetooth", 1240, 720, clickable = true, checked = false, identifier = "bt_switch"),
      DiveElement(5, "ViewGroup", "Connections \u00B7 Wi-Fi, Bluetooth", 620, 960, clickable = true, identifier = "row_connections"),
      DiveElement(6, "ViewGroup", "Connected devices", 620, 1180, clickable = true, identifier = "row_devices"),
      DiveElement(7, "ViewGroup", "Display", 620, 1400, clickable = true, identifier = "row_display"),
      DiveElement(8, "ViewGroup", "Battery", 620, 1620, clickable = true, identifier = "row_battery"),
      DiveElement(9, "ViewGroup", "General management", 620, 1840, clickable = true, identifier = "row_general"),
      DiveElement(10, "ViewGroup", "Software update", 620, 2060, clickable = true, enabled = false, identifier = "row_update"),
      DiveElement(11, "ViewGroup", "About phone \u00B7 Status, Legal, Build", 620, 2320, clickable = true, identifier = "row_about_phone"),
      DiveElement(12, "TextView", "Looking for something else?", 480, 2600, clickable = false, identifier = "footer_hint"),
    )
    val direct = listOf(sampleScreen[10]) // #11 About phone

    val legacy = PromptTelemetry.renderLegacyVerboseListing(sampleScreen, direct, w, h)
    val compact = PromptTelemetry.renderCompactListing(sampleScreen, direct, w, h)

    val savingsPct = 100.0 * (legacy.length - compact.length).toDouble() / legacy.length.toDouble()
    assertTrue(
      "Expected >= 42% prompt telemetry compression, got ${"%.1f".format(savingsPct)}% (legacy=${legacy.length}, compact=${compact.length})",
      savingsPct >= 42.0,
    )

    // Verify unlabeled icon preserves #identifier, editable preserves value, switches preserve S1/S0, direct target gets *, disabled gets !
    assertTrue(compact.contains("1:#toolbar_more_menu|B@"))
    assertTrue(compact.contains("2:Search settings|E@") && compact.contains("=\"build\""))
    assertTrue(compact.contains("3:Wi-Fi|S1@"))
    assertTrue(compact.contains("4:Bluetooth|S0@"))
    assertTrue(compact.contains("10:Software update|B@") && compact.contains("!"))
    assertTrue(compact.contains("11:About phone \u00B7 Status, Legal, Build|B@") && compact.contains("*"))
    assertTrue(compact.contains("12:Looking for something else?|T@"))
  }

  @Test
  fun wave1_5_twoStageOpticalZoomAndCoarseToFineTargetPatchPreserve1To1SharpnessAndCoordinates() {
    val w = 1440
    val h = 3120
    val elements = (1..12).map { i ->
      val cy = 300 + i * 200
      DiveElement(
        index = i,
        kind = "Button",
        label = "Row $i",
        cx = 720,
        cy = cy,
        left = 120,
        top = cy - 45,
        right = 1320,
        bottom = cy + 45,
        clickable = true,
      )
    }

    // 1. Stage-1 wide Scout overview downscales to 432p short edge (~44% fewer pixels than 576p)
    val scoutVp = BioVision.selectFoveatedViewport(
      srcW = w,
      srcH = h,
      elements = elements,
      preferScout = true,
    )
    assertEquals(BioVision.CropMode.SCOUT_OVERVIEW, scoutVp.mode)
    assertEquals(BioVision.SCOUT_SHORT_EDGE, scoutVp.dstW)

    // 2. Coarse-to-fine localized target patch crops tightly around target bounds (~384..448px)
    val smallBtn = DiveElement(
      index = 13,
      kind = "ImageButton",
      label = "Build info",
      cx = 1220,
      cy = 2480,
      left = 1160,
      top = 2420,
      right = 1280,
      bottom = 2540,
      clickable = true,
    )
    val patchVp = BioVision.selectFoveatedViewport(
      srcW = w,
      srcH = h,
      elements = elements + smallBtn,
      targetCandidates = listOf(smallBtn),
      preferScout = true,
    )
    assertEquals(BioVision.CropMode.TARGET_PATCH_FOVEA, patchVp.mode)
    assertTrue("Target patch pixels must be >=60% smaller than 576x1161", patchVp.dstW * patchVp.dstH < 576 * 1161 * 40 / 100)

    // 3. Stage-2 1:1 Native Optical Zoom keeps dstW == cropWidth and dstH == cropHeight (zero downscale!)
    val centerXNorm = smallBtn.cx * 1000.0 / w
    val centerYNorm = smallBtn.cy * 1000.0 / h
    val zoomVp = BioVision.computeOpticalZoomViewport(w, h, centerXNorm, centerYNorm)
    assertEquals(BioVision.CropMode.OPTICAL_ZOOM_1TO1, zoomVp.mode)
    assertEquals(BioVision.OPTICAL_PATCH_PX, zoomVp.cropWidth)
    assertEquals(BioVision.OPTICAL_PATCH_PX, zoomVp.dstW)
    assertEquals(BioVision.OPTICAL_PATCH_PX, zoomVp.dstH)

    // Edge-clamped target's crop-relative coordinates unproject back to exact native (1220, 2480)
    val relNormX = (smallBtn.cx - zoomVp.cropLeft) * 1000.0 / zoomVp.cropWidth
    val relNormY = (smallBtn.cy - zoomVp.cropTop) * 1000.0 / zoomVp.cropHeight
    val (ux, uy) = ControlService.unprojectSomPoint(
      normX = relNormX,
      normY = relNormY,
      fullW = w,
      fullH = h,
      cropTop = zoomVp.cropTop,
      cropHeight = zoomVp.cropHeight,
      cropLeft = zoomVp.cropLeft,
      cropWidth = zoomVp.cropWidth,
    )
    assertTrue("Expected unprojected X near 1220, got $ux", abs(ux - 1220f) <= 1f)
    assertTrue("Expected unprojected Y near 2480, got $uy", abs(uy - 2480f) <= 1f)

    // 4. ActionParser parses `zoom <number>` and `zoom <x> <y>` (including eager streaming prefix)
    assertEquals(DiveAction.Zoom(index = 7), ActionParser.parseLine("zoom 7"))
    assertEquals(DiveAction.Zoom(index = null, x = 845.0, y = 790.0), ActionParser.parseLine("zoom 845 790"))
    val eagerZoom = ActionParser.tryParseCompletePrefix("zoom 7 ")
    assertNotNull(eagerZoom)
    assertEquals(DiveAction.Zoom(index = 7), eagerZoom!!.first)
  }

  @Test
  fun wave2_4_integerOnlyHotLoopsMatchCosineGateAndInstantGrammarZeroRegex() {
    // 1. Exact integer Newton square root
    assertEquals(0L, UiEngram.isqrtLong(0L))
    assertEquals(1L, UiEngram.isqrtLong(1L))
    assertEquals(100L, UiEngram.isqrtLong(10_000L))
    assertEquals(123_456_789L, UiEngram.isqrtLong(123_456_789L * 123_456_789L))

    // 2. Pure Int8 trigram embedding + Q16 LUT cosine gate
    val qSameA = UiEngram.embedTextInt8("tap software information")
    val qSameB = UiEngram.embedTextInt8("tap software information")
    val qRelated = UiEngram.embedTextInt8("tap software update")
    val qUnrelated = UiEngram.embedTextInt8("swipe left on camera gallery")

    val gateIdentical = UiEngram.int8CosineGate(qSameA, qSameB)
    val gateRelated = UiEngram.int8CosineGate(qSameA, qRelated)
    val gateUnrelated = UiEngram.int8CosineGate(qSameA, qUnrelated)
    assertTrue("Identical query gate must exceed 0.99, got $gateIdentical", gateIdentical > 0.99f)
    assertTrue("Related query gate ($gateRelated) must exceed unrelated ($gateUnrelated)", gateRelated > gateUnrelated)
    assertEquals(0.5f, UiEngram.int8CosineGate(ByteArray(16), qSameA), 0.001f)

    // 3. Zero-regex ASCII word normalization + allocation-free top-1/runner-up InstantGrammar
    assertEquals("tap software information", InstantGrammar.normalizeAsciiWordsFast("  Tap   \"Software-Information!\" "))
    val controls = listOf(
      DiveElement(1, "ViewGroup", "Connections \u00B7 Wi-Fi, Bluetooth", 540, 600, clickable = true),
      DiveElement(2, "ViewGroup", "Software update", 540, 1200, clickable = true),
      DiveElement(3, "ViewGroup", "Software information \u00B7 Android version, Build", 540, 1480, clickable = true),
    )
    val hit = InstantGrammar.match("tap software information", controls, focusedField = null)
    assertTrue("Expected TapElement #3, got $hit", hit is InstantGrammar.InstantOp.TapElement)
    assertEquals(3, (hit as InstantGrammar.InstantOp.TapElement).element.index)
  }

  @Test
  fun wave2_7_selfCalibratingDeviceTimersComputeRollingP90WithinSafetyRails() {
    DeviceTimerCalibrator.resetForTest()
    try {
      // Below 4 samples -> exact baseline defaults preserved
      assertEquals(DeviceTimerCalibrator.DEFAULT_ULTRA_FAST_SPEECH_PAUSE_MS, DeviceTimerCalibrator.ultraFastSpeechPauseMs())
      assertEquals(DeviceTimerCalibrator.DEFAULT_SETTLED_CACHE_TTL_MS, DeviceTimerCalibrator.settledCacheTtlMs())
      assertEquals(DeviceTimerCalibrator.DEFAULT_EDITABLE_FOCUS_WAIT_MS, DeviceTimerCalibrator.editableFocusWaitMs())
      assertEquals(DeviceTimerCalibrator.DEFAULT_SETTLE_MIN_WAIT_MS, DeviceTimerCalibrator.settleMinWaitMs())

      // Fast flagship samples -> timers tighten smoothly above safety floor
      repeat(10) {
        DeviceTimerCalibrator.recordStepSample(observeMs = 6L, settleMs = 80L)
        DeviceTimerCalibrator.recordAsrJitterSample(deltaMs = 60L)
      }
      assertTrue(DeviceTimerCalibrator.ultraFastSpeechPauseMs() in DeviceTimerCalibrator.MIN_SPEECH_PAUSE_MS..130L)
      assertTrue(DeviceTimerCalibrator.settleMinWaitMs() in DeviceTimerCalibrator.MIN_SETTLE_POLL_MS..30L)
      assertTrue(DeviceTimerCalibrator.editableFocusWaitMs() in DeviceTimerCalibrator.MIN_FOCUS_WAIT_MS..130L)

      // Slow budget phone samples -> p90 auto-expands up to hard safety ceilings, never exceeding max rails
      DeviceTimerCalibrator.resetForTest()
      repeat(20) { idx ->
        val slowObs = if (idx >= 17) 350L else 110L
        val slowSettle = if (idx >= 17) 900L else 480L
        val slowJitter = if (idx >= 17) 380L else 260L
        DeviceTimerCalibrator.recordStepSample(observeMs = slowObs, settleMs = slowSettle)
        DeviceTimerCalibrator.recordAsrJitterSample(deltaMs = slowJitter)
      }
      assertTrue(DeviceTimerCalibrator.p90ObserveMs() >= 110L)
      assertTrue(DeviceTimerCalibrator.p90SettleMs() >= 480L)
      assertEquals(DeviceTimerCalibrator.MAX_SPEECH_PAUSE_MS, DeviceTimerCalibrator.ultraFastSpeechPauseMs())
      assertEquals(DeviceTimerCalibrator.MAX_SETTLED_CACHE_TTL_MS, DeviceTimerCalibrator.settledCacheTtlMs())
      assertEquals(DeviceTimerCalibrator.MAX_FOCUS_WAIT_MS, DeviceTimerCalibrator.editableFocusWaitMs())
      assertEquals(DeviceTimerCalibrator.MAX_SETTLE_POLL_MS, DeviceTimerCalibrator.settleMinWaitMs())
    } finally {
      DeviceTimerCalibrator.resetForTest()
    }
  }

  @Test
  fun wave2_1_idleScreenPrefillerBuildsCompactTop14PrefaceAndUltraShortDeltaTurn() {
    val elements = (1..22).map { i ->
      DiveElement(
        index = i,
        kind = if (i == 2) "EditText" else "ViewGroup",
        label = "Setting option $i",
        cx = 540,
        cy = 120 * i,
        editable = (i == 2),
        clickable = true,
        identifier = "row_$i",
      )
    }
    val prepared = IdleScreenPrefiller.buildIdlePreface(
      pkg = "com.android.settings",
      screenHash = 987654321L,
      where = "Settings",
      elements = elements,
      screenW = 1440,
      screenH = 3120,
      installedAppsCsv = "",
      uiLang = "English",
    )
    assertEquals("com.android.settings", prepared.pkg)
    assertEquals(IdleScreenPrefiller.MAX_IDLE_CONTROLS, prepared.includedIndices.size)
    assertTrue("Editable field #2 must be prioritized in Top-14 preface", 2 in prepared.includedIndices)
    assertTrue(prepared.systemPrompt.startsWith(SYSTEM_TEXT_LANE))
    assertTrue(prepared.systemPrompt.contains("2:Setting option 2|E@"))

    val deltaTurn = IdleScreenPrefiller.buildDeltaUserTurnForPrefilledScreen(
      effective = "tap Setting option 5",
      directTargets = listOf(elements[4]),
      alreadyTapped = emptySet(),
      engramHint = "",
      engramGate = 0f,
      focusedField = null,
      note = "",
    )
    assertTrue(
      "Delta user turn (${deltaTurn.length} chars) must save >65% vs prefilled screen preface (${prepared.systemPrompt.length} chars)",
      deltaTurn.length * 100 < prepared.systemPrompt.length * 35,
    )
    assertTrue(deltaTurn.contains("Instruction: tap Setting option 5"))
    assertTrue(deltaTurn.contains("-> tap 5"))
  }

  @Test
  fun wave2_p90HotLoopLatencyGate() {
    val tempDir = Files.createTempDirectory("engram_p90_gate").toFile()
    try {
      UiEngram.initWithFile(File(tempDir, "ui_engram.bin"), forceRebind = true)
      val elements = (1..24).map { i ->
        DiveElement(
          index = i,
          kind = "ViewGroup",
          label = if (i == 18) "Software information \u00B7 Android version, Build" else "Row item $i",
          cx = 540,
          cy = 110 * i,
          clickable = true,
          identifier = "item_$i",
        )
      }
      val target = elements[17]
      val ctx = UiEngram.buildContext("com.android.settings", elements, 1440, 3120, emptyList(), "tap Software information")
      UiEngram.recordTransition(ctx, DiveAction.Tap(target.index), target, listOf(target), 1440, 3120, 424242L)
      UiEngram.recordTransition(ctx, DiveAction.Tap(target.index), target, listOf(target), 1440, 3120, 424242L)

      // Warm JIT
      repeat(50) {
        InstantGrammar.match("tap software information", elements, null)
        UiEngram.route("com.android.settings", elements, null, listOf(target), 1440, 3120, emptyList(), "tap Software information", false)
      }

      val grammarUs = DoubleArray(100)
      val engramUs = DoubleArray(100)
      for (i in 0 until 100) {
        val t0 = System.nanoTime()
        val gHit = InstantGrammar.match("tap software information", elements, null)
        val t1 = System.nanoTime()
        val eHit = UiEngram.route("com.android.settings", elements, null, listOf(target), 1440, 3120, emptyList(), "tap Software information", false)
        val t2 = System.nanoTime()
        assertNotNull(gHit)
        assertEquals(EngramLane.REFLEX, eHit.lane)
        grammarUs[i] = (t1 - t0) / 1_000.0
        engramUs[i] = (t2 - t1) / 1_000.0
      }
      grammarUs.sort()
      engramUs.sort()
      val p90GrammarUs = grammarUs[89]
      val p90EngramUs = engramUs[89]
      assertTrue("Expected InstantGrammar p90 < 250us, got ${"%.1f".format(p90GrammarUs)}us", p90GrammarUs < 250.0)
      assertTrue("Expected UiEngram Int8 route p90 < 350us, got ${"%.1f".format(p90EngramUs)}us", p90EngramUs < 350.0)
    } finally {
      tempDir.deleteRecursively()
    }
  }
}
