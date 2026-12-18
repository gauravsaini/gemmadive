package com.gemmadive.app

import android.os.SystemClock
import kotlin.math.max
import kotlin.math.min

/**
 * Six Bio-Inspired Vision Primitives for GemmaDive Lane C:
 * 1. Foveated Vision (sharp crop around modal/target/unlabeled region instead of flat full screen)
 * 2. Change-Only Vision (tight crop around FrameRing changed-pixel bounding box)
 * 3. Figure-Ground Separation (modal foreground isolation + background dimming on dense screens)
 * 4. Two-Stream Vision ("Where" via fast A11y bounds vs. "What" GPU Vision only for unlabeled regions)
 * 5. Visual Permanence (12s volatile RAM cache of recent screen descriptions across popups/keyboards)
 * 6. Motion & Flow Cues (96x60 shift vector from FrameRing for scroll-end and slide direction)
 */
object BioVision {
  enum class CropMode {
    FULL_OVERVIEW,
    MODAL_FOVEA,
    CHANGE_STRIP,
    UNLABELED_CLUSTER_FOVEA,
  }

  data class TwoStreamAssessment(
    val labeledActionableCount: Int,
    val unlabeledActionableCount: Int,
    val unlabeledElements: List<DiveElement>,
    val canSkipVisionWhat: Boolean,
  )

  /**
   * Principle 4 (Two-Stream Vision):
   * Fast Accessibility bounds serve as the "Where" stream. When every actionable control
   * already carries a clear text label (`unlabeledActionableCount == 0`) on a native screen,
   * Lane B Text-Only handles it directly without invoking the heavy Vision "What" encoder.
   */
  fun classifyTwoStream(
    elements: List<DiveElement>,
    isWebBrowser: Boolean,
    directTargets: List<DiveElement>,
  ): TwoStreamAssessment {
    var labeled = 0
    val unlabeled = ArrayList<DiveElement>()
    for (el in elements) {
      if (!el.actionable || !el.enabled) continue
      if (el.label.isNotBlank()) labeled += 1 else unlabeled.add(el)
    }
    val canSkipVision = !isWebBrowser &&
      labeled >= 3 &&
      (unlabeled.isEmpty() || directTargets.any { it.actionable && it.enabled })
    return TwoStreamAssessment(
      labeledActionableCount = labeled,
      unlabeledActionableCount = unlabeled.size,
      unlabeledElements = unlabeled,
      canSkipVisionWhat = canSkipVision,
    )
  }

  /**
   * Principle 1 (Foveated Vision) + Principle 2 (Change-Only Vision) + Principle 4 (Unlabeled Fovea):
   * Selects the tightest safe viewport crop so the GPU encodes sharp detail only where needed.
   */
  fun selectFoveatedViewport(
    srcW: Int,
    srcH: Int,
    elements: List<DiveElement>,
    changedBoxNorm: FrameRing.NormalizedBox? = null,
    modalBoundsPx: IntArray? = null, // [left, top, right, bottom] when a modal/sheet is active
    unlabeledElements: List<DiveElement> = emptyList(),
  ): ControlService.SomViewport {
    val w = srcW.coerceAtLeast(1)
    val h = srcH.coerceAtLeast(1)

    // 1. Figure-Ground Modal Fovea: tight sharp crop around active modal dialog / bottom sheet.
    if (modalBoundsPx != null && modalBoundsPx.size == 4) {
      val padX = (w * 0.03f).toInt()
      val padY = (h * 0.03f).toInt()
      val cl = (modalBoundsPx[0] - padX).coerceIn(0, w - 1)
      val ct = (modalBoundsPx[1] - padY).coerceIn(0, h - 1)
      val cr = (modalBoundsPx[2] + padX).coerceIn(cl + 1, w)
      val cb = (modalBoundsPx[3] + padY).coerceIn(ct + 1, h)
      val cw = cr - cl
      val ch = cb - ct
      val areaRatio = (cw.toFloat() * ch.toFloat()) / (w.toFloat() * h.toFloat())
      if (areaRatio in 0.06f..0.78f && cw >= w / 3 && ch >= h / 8) {
        val (dstW, dstH) = ControlService.computeSomDimensions(cw, ch, ControlService.SOM_FAST_SHORT_EDGE)
        return ControlService.SomViewport(
          cropLeft = cl,
          cropTop = ct,
          cropWidth = cw,
          cropHeight = ch,
          dstW = dstW,
          dstH = dstH,
          mode = CropMode.MODAL_FOVEA,
        )
      }
    }

    // 2. Change-Only Strip: tight crop around changed pixels (dialog, toast, dropdown, keyboard).
    if (changedBoxNorm != null && changedBoxNorm.areaRatio in 0.02f..0.52f) {
      val padX = (w * 0.06f).toInt()
      val padY = (h * 0.05f).toInt()
      val cl = (changedBoxNorm.left * w).toInt().minus(padX).coerceIn(0, w - 1)
      val ct = (changedBoxNorm.top * h).toInt().minus(padY).coerceIn(0, h - 1)
      val cr = (changedBoxNorm.right * w).toInt().plus(padX).coerceIn(cl + 1, w)
      val cb = (changedBoxNorm.bottom * h).toInt().plus(padY).coerceIn(ct + 1, h)
      val cw = (cr - cl).coerceAtLeast(min(w, w / 2))
      val ch = (cb - ct).coerceAtLeast(min(h, h / 5))
      val effL = cl.coerceIn(0, (w - cw).coerceAtLeast(0))
      val effT = ct.coerceIn(0, (h - ch).coerceAtLeast(0))
      val effArea = (cw.toFloat() * ch.toFloat()) / (w.toFloat() * h.toFloat())
      if (effArea <= 0.68f) {
        val (dstW, dstH) = ControlService.computeSomDimensions(cw, ch, ControlService.SOM_FAST_SHORT_EDGE)
        return ControlService.SomViewport(
          cropLeft = effL,
          cropTop = effT,
          cropWidth = cw,
          cropHeight = ch,
          dstW = dstW,
          dstH = dstH,
          mode = CropMode.CHANGE_STRIP,
        )
      }
    }

    // 3. Two-Stream Unlabeled-Icon Fovea: when unlabeled icon buttons cluster in <= 45% of screen height.
    if (unlabeledElements.isNotEmpty() && unlabeledElements.size <= 10) {
      val minT = unlabeledElements.minOf { it.top }
      val maxB = unlabeledElements.maxOf { it.bottom }
      val padY = (h * 0.05f).toInt()
      val ct = (minT - padY).coerceIn(0, h - 1)
      val cb = (maxB + padY).coerceIn(ct + 1, h)
      val ch = (cb - ct).coerceAtLeast(min(h, h / 5))
      val effT = ct.coerceIn(0, (h - ch).coerceAtLeast(0))
      if (ch.toFloat() / h.toFloat() <= 0.48f) {
        val (dstW, dstH) = ControlService.computeSomDimensions(w, ch, ControlService.SOM_FAST_SHORT_EDGE)
        return ControlService.SomViewport(
          cropLeft = 0,
          cropTop = effT,
          cropWidth = w,
          cropHeight = ch,
          dstW = dstW,
          dstH = dstH,
          mode = CropMode.UNLABELED_CLUSTER_FOVEA,
        )
      }
    }

    return ControlService.computeSomViewport(w, h, elements)
  }

  /**
   * Principle 3 (Figure-Ground Separation):
   * True when the active foreground window bounds cover significantly less than the full screen
   * (modal dialog, alert, dropdown, or bottom sheet), so background windows can be dropped.
   */
  fun isModalWindowBounds(
    left: Int,
    top: Int,
    right: Int,
    bottom: Int,
    screenW: Int,
    screenH: Int,
  ): Boolean {
    val sw = screenW.coerceAtLeast(1)
    val sh = screenH.coerceAtLeast(1)
    val w = (right - left).coerceAtLeast(0)
    val h = (bottom - top).coerceAtLeast(0)
    if (w < sw / 4 || h < sh / 10) return false
    val areaRatio = (w.toFloat() * h.toFloat()) / (sw.toFloat() * sh.toFloat())
    return areaRatio < 0.78f
  }
}

/**
 * Principle 5 (Visual Permanence):
 * Short-lived (12s) volatile RAM LRU cache of recent screen summaries keyed by `(pkg, screenHash)`.
 * When a transient popup, toast, or keyboard closes and the previous screen reappears,
 * GemmaDive recalls what it just saw instead of paying another full 1.4s Vision prefill.
 */
object VisualPermanenceCache {
  const val TTL_MS = 12_000L
  const val MAX_ENTRIES = 8

  data class Entry(
    val pkg: String,
    val screenHash: Long,
    val summary: String,
    val controlCount: Int,
    val savedAtMs: Long,
  )

  internal var clockMs: () -> Long = { SystemClock.elapsedRealtime() }

  private val lock = Any()
  private val lru = LinkedHashMap<String, Entry>(MAX_ENTRIES + 2, 0.75f, true)

  private fun key(pkg: String, screenHash: Long): String = "${pkg.lowercase()}|$screenHash"

  fun remember(
    pkg: String,
    screenHash: Long,
    summary: String,
    controlCount: Int,
    nowMs: Long = clockMs(),
  ) = synchronized(lock) {
    if (pkg.isBlank() || screenHash == 0L || summary.isBlank()) return@synchronized
    val k = key(pkg, screenHash)
    lru[k] = Entry(
      pkg = pkg.lowercase(),
      screenHash = screenHash,
      summary = summary.take(220),
      controlCount = controlCount,
      savedAtMs = nowMs,
    )
    while (lru.size > MAX_ENTRIES) {
      val oldest = lru.entries.iterator().next().key
      lru.remove(oldest)
    }
  }

  fun recallIfFresh(
    pkg: String,
    screenHash: Long,
    nowMs: Long = clockMs(),
  ): Entry? = synchronized(lock) {
    if (pkg.isBlank() || screenHash == 0L) return@synchronized null
    val k = key(pkg, screenHash)
    val entry = lru[k] ?: return@synchronized null
    val age = nowMs - entry.savedAtMs
    if (age < 0L || age > TTL_MS) {
      lru.remove(k)
      return@synchronized null
    }
    entry
  }

  fun clear() = synchronized(lock) {
    lru.clear()
  }
}
