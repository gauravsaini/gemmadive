package com.gemmadive.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelPartsTest {
  @Test
  fun customModelPartsCoverWholeFile() {
    val m = ModelCatalog.E2B_CUSTOM
    assertEquals(5, m.partUrls.size)
    assertEquals(m.approxBytes, m.partSizes.sum())
    assertTrue(m.partUrls.all { it.startsWith("https://github.com/gauravsaini/gemmadive-model/releases/download/model-step250-2026-12-28/") })
    assertEquals("1ec81da04eae39eb4807b5883e8ba8ee8c23cca264fe3f05b412cce6741b02e4", m.sha256)
    assertEquals(m, ModelCatalog.detectFromName("gemma-4-E2B-dive-step250.litertlm"))
  }

  @Test
  fun segmentMappingAcrossParts() {
    val m = ModelCatalog.E2B_CUSTOM
    val first = ModelDownloader.segmentFor(m, 0)
    assertTrue(first.url.endsWith("part00"))
    assertEquals(0L, first.offsetInSegment)
    val boundary = ModelDownloader.segmentFor(m, 536_870_912L)
    assertTrue(boundary.url.endsWith("part01"))
    assertEquals(0L, boundary.offsetInSegment)
    val mid = ModelDownloader.segmentFor(m, 536_870_912L + 100L)
    assertTrue(mid.url.endsWith("part01"))
    assertEquals(100L, mid.offsetInSegment)
    val last = ModelDownloader.segmentFor(m, m.approxBytes - 1)
    assertTrue(last.url.endsWith("part04"))
    assertEquals(m.approxBytes, last.segmentEnd)
  }

  @Test
  fun singleFileModelIsOneSegment() {
    val seg = ModelDownloader.segmentFor(ModelCatalog.E2B, 123L)
    assertEquals(ModelCatalog.E2B.url, seg.url)
    assertEquals(123L, seg.offsetInSegment)
  }
}
