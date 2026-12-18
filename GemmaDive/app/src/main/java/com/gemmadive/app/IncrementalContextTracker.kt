package com.gemmadive.app

/**
 * Incremental UI context differ for multi-turn AgentLoop conversations.
 *
 * When a multi-step task stays in the same app and the same continuous LLM KV slot
 * (`convEpoch` unchanged) with >= 60% of UI elements unchanged, emits only the changed,
 * newly added, focused, and direct-target controls instead of re-sending all 30-60 nodes.
 */
class IncrementalContextTracker {
  data class ContextDelta(
    val useDelta: Boolean,
    val unchangedCount: Int,
    val deltaElements: List<DiveElement>,
    val removedCount: Int,
    val unchangedRatio: Float,
  )

  private var lastPkg: String = ""
  private var lastConvEpoch: Long = -1L
  private var lastFingerprints: Map<String, ElementSig> = emptyMap()

  private data class ElementSig(
    val key: String,
    val value: String,
    val checked: Boolean?,
    val enabled: Boolean,
    val editable: Boolean,
    val gx: Int,
    val gy: Int,
  )

  fun reset() {
    lastPkg = ""
    lastConvEpoch = -1L
    lastFingerprints = emptyMap()
  }

  fun computeAndRecord(
    pkg: String,
    elements: List<DiveElement>,
    focused: DiveElement?,
    directTargets: List<DiveElement>,
    convEpoch: Long,
  ): ContextDelta {
    val currMap = LinkedHashMap<String, Pair<ElementSig, DiveElement>>(elements.size)
    for (el in elements) {
      val sig = signatureOf(el)
      currMap[sig.key] = sig to el
    }

    val sameSession = pkg.isNotEmpty() &&
      pkg == lastPkg &&
      convEpoch == lastConvEpoch &&
      lastFingerprints.isNotEmpty()

    if (!sameSession || elements.size < MIN_ELEMENTS_FOR_DELTA) {
      save(pkg, convEpoch, currMap)
      return ContextDelta(
        useDelta = false,
        unchangedCount = 0,
        deltaElements = elements,
        removedCount = 0,
        unchangedRatio = 0f,
      )
    }

    val directIndices = directTargets.map { it.index }.toHashSet()
    val focusedIndex = focused?.index ?: -1
    var unchanged = 0
    val changedOrImportant = ArrayList<DiveElement>()

    for ((key, pair) in currMap) {
      val (sig, el) = pair
      val prev = lastFingerprints[key]
      val isSame = prev != null && prev == sig
      if (isSame) {
        unchanged += 1
        if (el.index == focusedIndex || el.index in directIndices) {
          changedOrImportant.add(el)
        }
      } else {
        changedOrImportant.add(el)
      }
    }

    var removed = 0
    for (oldKey in lastFingerprints.keys) {
      if (oldKey !in currMap) removed += 1
    }

    val ratio = if (elements.isEmpty()) 0f else unchanged.toFloat() / elements.size.toFloat()
    val useDelta = ratio >= MIN_UNCHANGED_RATIO && changedOrImportant.size < elements.size

    save(pkg, convEpoch, currMap)
    return ContextDelta(
      useDelta = useDelta,
      unchangedCount = unchanged,
      deltaElements = if (useDelta) changedOrImportant else elements,
      removedCount = removed,
      unchangedRatio = ratio,
    )
  }

  private fun save(
    pkg: String,
    convEpoch: Long,
    currMap: Map<String, Pair<ElementSig, DiveElement>>,
  ) {
    lastPkg = pkg
    lastConvEpoch = convEpoch
    val next = LinkedHashMap<String, ElementSig>(currMap.size)
    for ((k, v) in currMap) next[k] = v.first
    lastFingerprints = next
  }

  private fun signatureOf(el: DiveElement): ElementSig {
    val idPart = el.identifier.lowercase().take(24)
    val labelPart = el.label.lowercase().take(48)
    val gx = el.cx / 80
    val gy = el.cy / 80
    val key = "${el.kind.lowercase()}|$idPart|$labelPart|$gx,$gy"
    return ElementSig(
      key = key,
      value = el.value,
      checked = el.checked,
      enabled = el.enabled,
      editable = el.editable,
      gx = gx,
      gy = gy,
    )
  }

  companion object {
    const val MIN_ELEMENTS_FOR_DELTA = 10
    const val MIN_UNCHANGED_RATIO = 0.60f
  }
}
