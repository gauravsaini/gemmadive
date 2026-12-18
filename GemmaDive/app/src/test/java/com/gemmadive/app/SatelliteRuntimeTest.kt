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
}
