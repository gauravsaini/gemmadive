package com.gemmadive.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Unit test suite verifying all 6 v1.5.0 bio-inspired vision principles:
 * 1. Foveated Vision (modal/unlabeled sharp crop + exact coordinate unprojection)
 * 2. Change-Only Vision (96x60 changed-pixel bounding box -> tight CHANGE_STRIP crop)
 * 3. Figure-Ground Separation (modal window isolation drops background windows)
 * 4. Two-Stream Vision ("Where" A11y bounds skip heavy Vision "What" when all controls are labeled)
 * 5. Visual Permanence (12s RAM cache recalls recent screen summaries across popups/keyboards)
 * 6. Motion & Flow Cues (96x60 2D shift vector detects STATIC, SCROLLED_UP, SCROLLED_DOWN, SLID_LEFT)
 */
class BioVisionTest {

  private fun makeSyntheticLuma(w: Int = FrameRing.THUMB_W, h: Int = FrameRing.THUMB_H, shiftX: Int = 0, shiftY: Int = 0): ByteArray {
    val out = ByteArray(w * h)
    for (y in 0 until h) {
      for (x in 0 until w) {
        val sx = (x - shiftX).coerceIn(0, w - 1)
        val sy = (y - shiftY).coerceIn(0, h - 1)
        // Non-periodic deterministic texture (unique per row/col, no period-12 aliasing)
        val v = ((sx * 7 + sy * 13 + (sx * sy) / 9) * 31) and 0xFF
        out[y * w + x] = v.toByte()
      }
    }
    return out
  }

  @Test
  fun principle1And3_foveatedModalCropAndUnprojection() {
    val els = listOf(
      DiveElement(1, "Button", "Allow", 720, 1700, clickable = true, left = 540, top = 1620, right = 900, bottom = 1780),
      DiveElement(2, "Button", "Deny", 720, 1900, clickable = true, left = 540, top = 1820, right = 900, bottom = 1980),
    )
    // Active centered modal dialog (200..1240 x 1400..2100 on 1440x3120 screen)
    assertTrue(BioVision.isModalWindowBounds(200, 1400, 1240, 2100, 1440, 3120))
    assertFalse(BioVision.isModalWindowBounds(0, 0, 1440, 3120, 1440, 3120))

    val vp = BioVision.selectFoveatedViewport(
      srcW = 1440,
      srcH = 3120,
      elements = els,
      modalBoundsPx = intArrayOf(200, 1400, 1240, 2100),
    )
    assertEquals(BioVision.CropMode.MODAL_FOVEA, vp.mode)
    assertTrue("Modal foveated crop height should be much smaller than full screen", vp.cropHeight < 1100)

    // Center of crop (500, 500 in 0..1000 space) must unproject back to exact modal center (720, 1750)
    val (px, py) = ControlService.unprojectSomPoint(
      normX = 500.0,
      normY = 500.0,
      fullW = 1440,
      fullH = 3120,
      cropTop = vp.cropTop,
      cropHeight = vp.cropHeight,
      cropLeft = vp.cropLeft,
      cropWidth = vp.cropWidth,
    )
    assertTrue("Expected px near 720, got $px", kotlin.math.abs(px - 720f) < 12f)
    assertTrue("Expected py near 1750, got $py", kotlin.math.abs(py - 1750f) < 12f)
  }

  @Test
  fun principle2_changeOnlyVisionDetectsChangedRegionAndCropsTightly() {
    val prev = ByteArray(FrameRing.THUMB_W * FrameRing.THUMB_H) { 100.toByte() }
    val curr = prev.copyOf()
    // Simulate a popup toast / bottom bar changing only rows 44..54, cols 20..76
    for (y in 44..54) {
      for (x in 20..76) {
        curr[y * FrameRing.THUMB_W + x] = 220.toByte()
      }
    }
    val box = FrameRing.computeChangedBox(prev, curr)
    assertNotNull(box)
    assertTrue("Changed box area should be small (< 25%)", box!!.areaRatio < 0.25f)

    val vp = BioVision.selectFoveatedViewport(
      srcW = 1440,
      srcH = 3120,
      elements = emptyList(),
      changedBoxNorm = box,
    )
    assertEquals(BioVision.CropMode.CHANGE_STRIP, vp.mode)
    assertTrue("Change strip must stay much smaller than full screen", vp.cropHeight < 1800)
  }

  @Test
  fun principle4_twoStreamVisionSkipsGpuWhenAllControlsAreLabeledAndFoveatesUnlabeledToolbar() {
    val fullyLabeled = listOf(
      DiveElement(1, "Button", "Wi-Fi", 500, 400, clickable = true),
      DiveElement(2, "Button", "Bluetooth", 500, 600, clickable = true),
      DiveElement(3, "Button", "Display", 500, 800, clickable = true),
    )
    val a1 = BioVision.classifyTwoStream(fullyLabeled, isWebBrowser = false, directTargets = emptyList())
    assertTrue("All-labeled native screen should skip Vision 'What' encoder", a1.canSkipVisionWhat)

    val withUnlabeledToolbar = fullyLabeled + listOf(
      DiveElement(4, "ImageButton", "", 1200, 140, clickable = true, left = 1140, top = 80, right = 1260, bottom = 200),
      DiveElement(5, "ImageButton", "", 1340, 140, clickable = true, left = 1280, top = 80, right = 1400, bottom = 200),
    )
    val a2 = BioVision.classifyTwoStream(withUnlabeledToolbar, isWebBrowser = false, directTargets = emptyList())
    assertFalse("Unlabeled icon cluster needs Vision 'What' encoder", a2.canSkipVisionWhat)
    assertEquals(2, a2.unlabeledActionableCount)

    val vp = BioVision.selectFoveatedViewport(
      srcW = 1440,
      srcH = 3120,
      elements = withUnlabeledToolbar,
      unlabeledElements = a2.unlabeledElements,
    )
    assertEquals(BioVision.CropMode.UNLABELED_CLUSTER_FOVEA, vp.mode)
    assertTrue("Unlabeled toolbar fovea should crop only top band", vp.cropHeight < 1000)
  }

  @Test
  fun principle5_visualPermanenceRecallsWithinTtlAndExpiresCleanly() {
    var now = 50_000L
    VisualPermanenceCache.clockMs = { now }
    VisualPermanenceCache.clear()

    VisualPermanenceCache.remember("com.demo.app", 12345L, "Settings list with Wi-Fi and Battery", 12, now)
    val hit = VisualPermanenceCache.recallIfFresh("com.demo.app", 12345L, now + 5_000L)
    assertNotNull(hit)
    assertEquals("Settings list with Wi-Fi and Battery", hit!!.summary)

    // After 12s TTL -> expires cleanly
    val expired = VisualPermanenceCache.recallIfFresh("com.demo.app", 12345L, now + VisualPermanenceCache.TTL_MS + 1L)
    assertNull(expired)
    VisualPermanenceCache.clear()
  }

  @Test
  fun principle6_motionFlowDetectsStaticScrollUpScrollDownAndHorizontalSlide() {
    val base = makeSyntheticLuma(shiftX = 0, shiftY = 0)
    // Identical frame -> STATIC (scroll reached end)
    assertEquals(FrameRing.MotionDirection.STATIC, FrameRing.estimateMotionFlow(base, base).direction)

    // Content shifted UP by 6 grid rows (user swiped up / scrolled down)
    val scrolledUp = makeSyntheticLuma(shiftX = 0, shiftY = -6)
    val fUp = FrameRing.estimateMotionFlow(base, scrolledUp)
    assertEquals(FrameRing.MotionDirection.SCROLLED_UP, fUp.direction)
    assertTrue(fUp.dy < 0)

    // Content shifted DOWN by 6 grid rows (user swiped down / scrolled up)
    val scrolledDown = makeSyntheticLuma(shiftX = 0, shiftY = 6)
    val fDown = FrameRing.estimateMotionFlow(base, scrolledDown)
    assertEquals(FrameRing.MotionDirection.SCROLLED_DOWN, fDown.direction)
    assertTrue(fDown.dy > 0)

    // Content slid LEFT by 10 grid cols (carousel / tab switch)
    val slidLeft = makeSyntheticLuma(shiftX = -10, shiftY = 0)
    val fLeft = FrameRing.estimateMotionFlow(base, slidLeft)
    assertEquals(FrameRing.MotionDirection.SLID_LEFT, fLeft.direction)
    assertTrue(fLeft.dx < 0)
  }
}
