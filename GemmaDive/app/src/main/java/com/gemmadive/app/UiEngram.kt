package com.gemmadive.app

import android.content.Context
import android.util.Log
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

private const val TAG = "UiEngram"

enum class EngramLane {
  REFLEX,
  TEXT_LLM,
  VISION_VLM,
}

data class EngramContext(
  val pkg: String,
  val screenHash: Long,
  val prev1: String,
  val prev2: String,
  val verb: String,
  val payloadSlot: String,
  val queryVec: FloatArray,
  val ngram1: Long,
  val ngram2: Long,
  val ngram3: Long,
  val globalFp: Long = 0L,
  val queryVecInt8: ByteArray = ByteArray(0),
)

data class EngramDecision(
  val lane: EngramLane,
  val gate: Float,
  val context: EngramContext,
  val action: DiveAction? = null,
  val targetElement: DiveElement? = null,
  val expectedPostHash: Long = 0L,
  val priorHint: String = "",
  val prunedElements: List<DiveElement> = emptyList(),
  val matchedFingerprint: Long = 0L,
  val matchedOrder: Int = 0,
  val macroNextFp: Long = 0L,
  val macroNextOrder: Int = 0,
)

/**
 * UI-Engram: DeepSeek Engram-inspired Conditional Action Memory for mobile UI control.
 *
 * - Offloads static UI N-gram pattern memory to an O(1) memory-mapped file on UFS flash
 *   (`ui_engram.bin`, zero GPU VRAM).
 * - Compresses volatile Accessibility trees + user utterances into canonical UI N-grams
 *   (N in {1, 2, 3}) hashed across K = 4 prime-modulus heads.
 * - Supports Multi-Step Macro-Chain continuations (`macroNextFp` + `postSigHash` checkpoints)
 *   and Confidence-Weighted LFU Slot Eviction (`hits - 2 * failures`) so high-value daily routes
 *   (Telegram, Chrome, Settings) are never overwritten by transient hash collisions.
 */
object UiEngram {
  private const val FILE_NAME = "ui_engram.bin"
  private const val MAGIC = 0x5549454E4752414DL // "UIENGRAM"
  private const val VERSION = 1
  private const val HEADER_BYTES = 64
  private const val SLOT_BYTES = 256
  private const val VEC_DIM = 16

  private val HEAD_MODS = intArrayOf(1021, 1031, 1033, 1039)
  private val HEAD_OFFSETS = IntArray(HEAD_MODS.size).also { offsets ->
    var acc = 0
    for (i in HEAD_MODS.indices) {
      offsets[i] = acc
      acc += HEAD_MODS[i]
    }
  }
  private val TOTAL_SLOTS = HEAD_MODS.sum()
  private val TOTAL_BYTES = HEADER_BYTES + TOTAL_SLOTS * SLOT_BYTES

  private val HASH_MULTS = arrayOf(
    longArrayOf(-7046029254386353131L, -4417276706812531889L, 1609587929392839161L, -8796714831421723037L),
    longArrayOf(6364136223846793005L, 1442695040888963407L, -5435081209227447693L, 2862933555777941757L),
    longArrayOf(-7766419124234389259L, 3935559000370003845L, -2270495763042885877L, 7046029288634856825L),
  )

  private const val GLOBAL_COMMAND_SALT = -3170147964102348909L

  private const val KIND_NONE: Byte = 0
  private const val KIND_TAP_CHROME: Byte = 1
  private const val KIND_TAP_TARGET: Byte = 2
  private const val KIND_TYPE_SLOT: Byte = 3
  private const val KIND_ENTER: Byte = 4
  private const val KIND_SWIPE: Byte = 5
  private const val KIND_BACK: Byte = 6
  private const val KIND_OPEN_APP: Byte = 7
  private const val KIND_HOME: Byte = 8
  private const val KIND_RECENTS: Byte = 9

  const val GATE_REFLEX = 0.85f
  const val GATE_CLEAR_TEXT_LANE = 0.55f
  const val GATE_TEXT_LLM = 0.40f
  const val LANE_B_DEFAULT_CONTROLS = 18
  const val LANE_B_CLEAR_CONTROLS = 8
  const val PROTECTED_UTILITY_FLOOR = 2
  const val RICH_WEB_LABELED_CONTROLS = 8

  /**
   * True when a browser page exposes rich labeled Accessibility controls (>= 8 clickable labeled
   * nodes) or an exact visible text target, unlocking Tier 0, Lane A, and Lane B while keeping
   * the strict Vision VLM guard for blank canvas pages and unlabeled web icons.
   */
  fun isRichWebPage(
    elements: List<DiveElement>,
    directTargets: List<DiveElement>,
    labeledClickableCount: Int = -1,
  ): Boolean {
    if (directTargets.any { it.enabled && it.label.isNotBlank() }) return true
    val count = if (labeledClickableCount >= 0) {
      labeledClickableCount
    } else {
      elements.count { it.clickable && it.enabled && it.label.isNotBlank() }
    }
    return count >= RICH_WEB_LABELED_CONTROLS
  }

  private val RE_VERB_SEND = Regex("\\b(?:send|message|text|reply|post|tweet|submit|bhej|bhejo)\\b")
  private val RE_VERB_SEARCH = Regex("\\b(?:search|find|look up|lookup|dhoond|dhoondo|khojo)\\b")
  private val RE_VERB_NAV = Regex("\\b(?:visit|browse|navigate|url|http|www\\.)\\b")
  private val RE_VERB_TYPE = Regex("\\b(?:type|write|enter|input|likh|likho)\\b")
  private val RE_VERB_TOGGLE = Regex("\\b(?:turn on|turn off|enable|disable|toggle|switch|chalu|band)\\b")
  private val RE_VERB_BACK = Regex("\\b(?:back|return|wapas|peeche)\\b")
  private val RE_VERB_SCROLL = Regex("\\b(?:scroll|swipe|neeche|upar)\\b")
  private val RE_VERB_TAP = Regex("\\b(?:tap|click|select|choose|press|daba|dabao)\\b")
  private val RE_VERB_OPEN = Regex("\\b(?:open|launch|start|khol|kholo)\\b")
  private val RE_QUOTED_SLOT = Regex("[\"'\u201c\u201d]([^\"'\u201c\u201d]{1,120})[\"'\u201c\u201d]")
  private val RE_SAYING_SLOT = Regex(
    "\\b(?:saying|type|write|likho|search(?:\\s+for)?|message|send|bhejo)\\s+(.+)$",
    RegexOption.IGNORE_CASE,
  )
  private val RE_SLOT_PRONOUN_PREFIX = Regex(
    "^(?:him|her|them|me|us|a\\s+message)\\s+",
    RegexOption.IGNORE_CASE,
  )

  private val lock = Any()
  @Volatile private var mmap: MappedByteBuffer? = null
  private val bgFlushScheduled = java.util.concurrent.atomic.AtomicBoolean(false)
  // ~37 KB L1-resident header & write-through SlotRecord mirror: zero UFS mmap page/UTF-8 reads on route().
  private val headerFps = LongArray(TOTAL_SLOTS)
  private val headerOrders = ByteArray(TOTAL_SLOTS)
  private val ramSlots = arrayOfNulls<SlotRecord>(TOTAL_SLOTS)

  fun init(context: Context) {
    if (mmap != null) return
    initWithFile(File(context.applicationContext.filesDir, FILE_NAME), forceRebind = false)
  }

  internal fun initWithFile(file: File, forceRebind: Boolean = true) {
    synchronized(lock) {
      if (!forceRebind && mmap != null) return
      try {
        file.parentFile?.mkdirs()
        RandomAccessFile(file, "rw").use { raf ->
          if (raf.length() != TOTAL_BYTES.toLong()) {
            raf.setLength(TOTAL_BYTES.toLong())
          }
          val buf = raf.channel.map(FileChannel.MapMode.READ_WRITE, 0L, TOTAL_BYTES.toLong())
          buf.order(ByteOrder.LITTLE_ENDIAN)
          val magic = buf.getLong(0)
          val ver = buf.getInt(8)
          if (magic != MAGIC || ver != VERSION) {
            val zero = ByteArray(4096)
            buf.position(0)
            var left = TOTAL_BYTES
            while (left > 0) {
              val n = min(left, zero.size)
              buf.put(zero, 0, n)
              left -= n
            }
            buf.putLong(0, MAGIC)
            buf.putInt(8, VERSION)
            buf.force()
          }
          for (i in 0 until TOTAL_SLOTS) {
            val base = HEADER_BYTES + i * SLOT_BYTES
            val fp = buf.getLong(base)
            val ord = buf.get(base + 8)
            headerFps[i] = fp
            headerOrders[i] = ord
            ramSlots[i] = if (fp != 0L) decodeSlotBody(buf, base, fp, ord.toInt()) else null
          }
          mmap = buf
          if (!forceRebind) {
            Log.i(TAG, "mmap initialized (${TOTAL_BYTES / 1024}KB, $TOTAL_SLOTS slots across ${HEAD_MODS.size} prime heads, L1 header index warm)")
          }
        }
      } catch (e: Exception) {
        if (!forceRebind) Log.w(TAG, "mmap init failed: ${e.message}")
      }
    }
  }

  /** Touch mapped header in background during wake-word partial speech so OS pages stay hot. */
  fun prefetchAsync() {
    val buf = mmap ?: return
    try {
      buf.getLong(0)
    } catch (_: Exception) {}
  }

  /** Confidence-weighted LFU utility score: protects verified daily routes while decaying broken ones. */
  fun slotUtilityScore(hits: Int, failures: Int): Int = hits - 2 * failures

  fun buildContext(
    pkg: String,
    elements: List<DiveElement>,
    screenW: Int,
    screenH: Int,
    prevActions: List<String>,
    instruction: String,
    precomputedScreenHash: Long = 0L,
  ): EngramContext {
    val normPkg = pkg.trim().lowercase().ifEmpty { "unknown" }
    val screenHash = if (precomputedScreenHash != 0L) {
      precomputedScreenHash
    } else {
      canonicalScreenHash(normPkg, elements, screenW, screenH)
    }
    val prev1 = prevActions.lastOrNull()?.let(::canonicalHistoryToken) ?: "start"
    val prev2 = if (prevActions.size >= 2) canonicalHistoryToken(prevActions[prevActions.size - 2]) else "none"
    val (verb, slot) = extractVerbAndSlot(instruction)
    val stripped = stripSlotPayload(instruction, slot)
    val normStripped = stripped.trim()
    val qInt8 = embedTextInt8("$verb $stripped")
    // For non-English/unclassified verbs ("act"), mix the Unicode instruction stem so distinct
    // multilingual commands on the same screen (e.g. Spanish/Hindi/Arabic/Japanese) never collide.
    val verbKey = if (verb == "act") strHash64(stripped) else strHash64(verb)
    val h1 = mix64(strHash64(normPkg) xor (screenHash * -7046029254386353131L) xor verbKey)
    val h2 = mix64(h1 xor (strHash64(prev1) * 3935559000370003845L))
    val h3 = mix64(h2 xor (strHash64(prev2) * -4417276706812531889L))
    val gFp = if (normStripped.isNotEmpty()) {
      val h = mix64(GLOBAL_COMMAND_SALT xor strHash64(normStripped))
      if (h == 0L) 4L else h
    } else 0L
    return EngramContext(
      pkg = normPkg,
      screenHash = screenHash,
      prev1 = prev1,
      prev2 = prev2,
      verb = verb,
      payloadSlot = slot,
      queryVec = EMPTY_FLOAT_VEC,
      ngram1 = if (h1 == 0L) 1L else h1,
      ngram2 = if (h2 == 0L) 2L else h2,
      ngram3 = if (h3 == 0L) 3L else h3,
      globalFp = gFp,
      queryVecInt8 = qInt8,
    )
  }

  fun canonicalScreenHash(
    pkg: String,
    elements: List<DiveElement>,
    screenW: Int,
    screenH: Int,
  ): Long {
    val w = screenW.coerceAtLeast(1)
    val h = screenH.coerceAtLeast(1)
    var acc = strHash64Lower(pkg, pkg.length)
    var taken = 0
    for (i in elements.indices) {
      val el = elements[i]
      if (!el.actionable) continue
      val gx = (el.cx * 4 / w).coerceIn(0, 3)
      val gy = (el.cy * 6 / h).coerceIn(0, 5)
      val role = (if (el.editable) 1 else 0) or
        (if (el.checked != null) 2 else 0) or
        (if (el.editable && el.value.isNotBlank()) 4 else 0)
      var th = strHash64Lower(el.kind, el.kind.length)
      th = mix64(th * 31L + strHash64Lower(el.identifier, min(24, el.identifier.length)))
      th = mix64(th * 31L + ((role shl 8) or (gx shl 4) or gy).toLong())
      acc = mix64(acc * 31L + th)
      taken += 1
      if (taken >= 24) break
    }
    return if (acc == 0L) 1L else acc
  }

  /**
   * Probe K=4 prime-modulus heads across N in {3, 2, 1}, compute context-aware gate alpha,
   * and select REFLEX (0 GPU), TEXT_LLM (no Vision ViT), or VISION_VLM (full Set-of-Mark).
   */
  /**
   * Ultra-fast (~10us) lock-free L1 header probe. Returns false immediately when no N-gram
   * matches in L1 RAM, allowing Lane C to start `takeScreenshot()` in parallel right away.
   */
  fun hasAnyL1Hit(
    pkg: String,
    elements: List<DiveElement>,
    screenW: Int,
    screenH: Int,
    prevActions: List<String>,
    instruction: String,
    precomputedScreenHash: Long = 0L,
  ): Boolean {
    if (mmap == null || elements.isEmpty()) return false
    val ctx = buildContext(pkg, elements, screenW, screenH, prevActions, instruction, precomputedScreenHash)
    val ngrams = longArrayOf(ctx.ngram1, ctx.ngram2, ctx.ngram3)
    for (orderIdx in 2 downTo 0) {
      val order = orderIdx + 1
      val fp = ngrams[orderIdx]
      for (head in HEAD_MODS.indices) {
        val slotIdx = slotIndex(fp, order, head)
        if (headerFps[slotIdx] == fp && headerOrders[slotIdx].toInt() == order) return true
      }
    }
    if (ctx.globalFp != 0L) {
      for (head in HEAD_MODS.indices) {
        val slotIdx = slotIndex(ctx.globalFp, 1, head)
        if (headerFps[slotIdx] == ctx.globalFp && headerOrders[slotIdx].toInt() == 1) return true
      }
    }
    return false
  }

  /**
   * Read-only partial-speech Reflex check against the warm screen cache.
   * Returns true only when L1 + live screen match resolves to a verified `REFLEX` button/action.
   */
  fun hasHighConfidencePartialHit(
    pkg: String,
    elements: List<DiveElement>,
    focusedField: DiveElement?,
    screenW: Int,
    screenH: Int,
    instruction: String,
    precomputedScreenHash: Long = 0L,
  ): Boolean {
    if (!hasAnyL1Hit(pkg, elements, screenW, screenH, emptyList(), instruction, precomputedScreenHash)) {
      return false
    }
    val dec = route(
      pkg = pkg,
      elements = elements,
      focusedField = focusedField,
      directTargets = emptyList(),
      screenW = screenW,
      screenH = screenH,
      prevActions = emptyList(),
      instruction = instruction,
      isWebBrowser = false,
      precomputedScreenHash = precomputedScreenHash,
    )
    return dec.lane == EngramLane.REFLEX && dec.gate >= GATE_REFLEX && dec.action != null
  }

  fun route(
    pkg: String,
    elements: List<DiveElement>,
    focusedField: DiveElement?,
    directTargets: List<DiveElement>,
    screenW: Int,
    screenH: Int,
    prevActions: List<String>,
    instruction: String,
    isWebBrowser: Boolean,
    precomputedScreenHash: Long = 0L,
    labeledClickableCount: Int = -1,
  ): EngramDecision {
    val ctx = buildContext(pkg, elements, screenW, screenH, prevActions, instruction, precomputedScreenHash)
    val buf = mmap ?: return EngramDecision(EngramLane.VISION_VLM, 0f, ctx)
    if (elements.isEmpty()) return EngramDecision(EngramLane.VISION_VLM, 0f, ctx)
    val probes = if (ctx.globalFp != 0L) {
      listOf(3 to ctx.ngram3, 2 to ctx.ngram2, 1 to ctx.ngram1, 1 to ctx.globalFp)
    } else {
      listOf(3 to ctx.ngram3, 2 to ctx.ngram2, 1 to ctx.ngram1)
    }
    return probeCandidates(
      buf = buf,
      ctx = ctx,
      ngrams = probes,
      elements = elements,
      focusedField = focusedField,
      directTargets = directTargets,
      screenW = screenW,
      screenH = screenH,
      isWebBrowser = isWebBrowser,
      labeledClickableCount = labeledClickableCount,
    ) ?: EngramDecision(EngramLane.VISION_VLM, 0f, ctx)
  }

  /**
   * Follow a Multi-Step Macro-Chain continuation in Lane A after verifying that the live
   * intermediate screen hash matches `expectedPostHash`. Returns `null` immediately on
   * screen divergence or if confidence drops below `GATE_REFLEX`.
   */
  fun followMacroStep(
    expectedPostHash: Long,
    macroNextFp: Long,
    macroNextOrder: Int,
    pkg: String,
    elements: List<DiveElement>,
    focusedField: DiveElement?,
    directTargets: List<DiveElement>,
    screenW: Int,
    screenH: Int,
    prevActions: List<String>,
    instruction: String,
    isWebBrowser: Boolean,
    precomputedScreenHash: Long = 0L,
    labeledClickableCount: Int = -1,
  ): EngramDecision? {
    val buf = mmap ?: return null
    if (elements.isEmpty()) return null
    val liveHash = if (precomputedScreenHash != 0L) {
      precomputedScreenHash
    } else {
      canonicalScreenHash(pkg, elements, screenW, screenH)
    }
    if (expectedPostHash != 0L && liveHash != expectedPostHash) {
      return null
    }
    val ctx = buildContext(pkg, elements, screenW, screenH, prevActions, instruction, liveHash)
    val probes = ArrayList<Pair<Int, Long>>(4)
    if (macroNextFp != 0L && macroNextOrder in 1..3) {
      probes.add(macroNextOrder to macroNextFp)
    }
    for (p in listOf(3 to ctx.ngram3, 2 to ctx.ngram2, 1 to ctx.ngram1)) {
      if (p !in probes) probes.add(p)
    }
    val decision = probeCandidates(
      buf = buf,
      ctx = ctx,
      ngrams = probes,
      elements = elements,
      focusedField = focusedField,
      directTargets = directTargets,
      screenW = screenW,
      screenH = screenH,
      isWebBrowser = isWebBrowser,
      labeledClickableCount = labeledClickableCount,
    ) ?: return null
    return if (decision.lane == EngramLane.REFLEX && decision.action != null) decision else null
  }

  private fun probeCandidates(
    buf: MappedByteBuffer,
    ctx: EngramContext,
    ngrams: List<Pair<Int, Long>>,
    elements: List<DiveElement>,
    focusedField: DiveElement?,
    directTargets: List<DiveElement>,
    screenW: Int,
    screenH: Int,
    isWebBrowser: Boolean,
    labeledClickableCount: Int = -1,
  ): EngramDecision? {
    data class CandidateGroup(
      val rec: SlotRecord,
      var headVotes: Int,
      var maxDot: Float,
    )

    var hitsFound = false
    // Lock-free L1 pre-filter: skip synchronized(lock) and MappedByteBuffer entirely on misses.
    for (nIdx in ngrams.indices) {
      val (order, fp) = ngrams[nIdx]
      for (head in HEAD_MODS.indices) {
        val slotIdx = slotIndex(fp, order, head)
        if (headerFps[slotIdx] == fp && headerOrders[slotIdx].toInt() == order) {
          hitsFound = true
          break
        }
      }
      if (hitsFound) break
    }
    if (!hitsFound) return null

    val groups = ArrayList<CandidateGroup>(4)
    val qInt8 = if (ctx.queryVecInt8.size == VEC_DIM) ctx.queryVecInt8 else quantizeVec(ctx.queryVec)
    synchronized(lock) {
      for (nIdx in ngrams.indices) {
        val (order, fp) = ngrams[nIdx]
        for (head in HEAD_MODS.indices) {
          val slotIdx = slotIndex(fp, order, head)
          if (headerFps[slotIdx] != fp || headerOrders[slotIdx].toInt() != order) continue
          val rec = readSlotMatching(buf, slotIdx, fp, order) ?: continue
          var existing: CandidateGroup? = null
          for (gIdx in groups.indices) {
            val g = groups[gIdx]
            val gr = g.rec
            if (gr.order == rec.order &&
              gr.actionKind == rec.actionKind &&
              gr.selectorId == rec.selectorId &&
              gr.selectorKind == rec.selectorKind &&
              gr.selectorLabel == rec.selectorLabel &&
              gr.extra == rec.extra
            ) {
              existing = g
              break
            }
          }
          if (existing == null) {
            val dot = int8CosineGate(qInt8, rec.keyVec)
            groups.add(CandidateGroup(rec, 1, dot))
          } else {
            existing.headVotes += 1
            if (existing.rec.keyVec !== rec.keyVec) {
              val dot = int8CosineGate(qInt8, rec.keyVec)
              if (dot > existing.maxDot) existing.maxDot = dot
            }
          }
        }
        // If order-3 achieved unanimous 4-head consensus with >= 2 hits and >= 0.98 gate, lower orders cannot beat it unless a lower order has strictly more hits.
        if (order == 3 && groups.size == 1) {
          val top3 = groups[0]
          if (top3.headVotes == HEAD_MODS.size && top3.rec.hits >= 2 && top3.rec.failures == 0 && top3.maxDot >= 0.98f) {
            var lowerHasHigherHits = false
            for (mIdx in (nIdx + 1) until ngrams.size) {
              val (loOrd, loFp) = ngrams[mIdx]
              val s0 = slotIndex(loFp, loOrd, 0)
              val loRec = ramSlots[s0]
              if (loRec != null && loRec.fingerprint == loFp && loRec.hits > top3.rec.hits) {
                lowerHasHigherHits = true
                break
              }
            }
            if (!lowerHasHigherHits) break
          }
        }
      }
    }

    val richWeb = isWebBrowser && isRichWebPage(elements, directTargets, labeledClickableCount)
    var bestDecision: EngramDecision? = null
    for (gIdx in groups.indices) {
      val group = groups[gIdx]
      val rec = group.rec
      val resolved = resolveLiveAction(
        rec = rec,
        ctx = ctx,
        elements = elements,
        focusedField = focusedField,
        directTargets = directTargets,
        screenW = screenW,
        screenH = screenH,
      ) ?: continue

      val exactSecondVisitChrome = rec.hits == 1 &&
        rec.failures == 0 &&
        group.headVotes == HEAD_MODS.size &&
        rec.actionKind == KIND_TAP_CHROME &&
        resolved.exactChromeIdAndLabel &&
        resolved.liveScore >= 0.98f &&
        group.maxDot >= 0.92f &&
        (directTargets.isEmpty() || directTargets.any { it.index == resolved.target?.index })

      val exactSecondVisitUniversal = rec.hits == 1 &&
        rec.failures == 0 &&
        group.headVotes == HEAD_MODS.size &&
        (rec.actionKind == KIND_OPEN_APP || rec.actionKind == KIND_HOME || rec.actionKind == KIND_RECENTS) &&
        resolved.liveScore >= 0.98f &&
        group.maxDot >= 0.92f

      val headAgreement = (group.headVotes.toFloat() / HEAD_MODS.size.toFloat()).coerceIn(0.25f, 1f)
      val baseReliability = (rec.hits.toFloat() / (rec.hits.toFloat() + 2.0f * rec.failures.toFloat() + 0.30f))
        .coerceIn(0f, 1f)
      val reliability = when {
        exactSecondVisitUniversal -> max(baseReliability, 0.94f)
        exactSecondVisitChrome -> max(baseReliability, 0.90f)
        else -> baseReliability
      }
      val orderBoost = when (rec.order) {
        3 -> 1.08f
        2 -> 1.03f
        else -> 0.97f
      }
      val rawAlpha = resolved.liveScore *
        (0.55f * group.maxDot + 0.45f * headAgreement) *
        reliability *
        orderBoost
      val alpha = rawAlpha.coerceIn(0f, 0.99f)

      val unlabeledWebIcon = isWebBrowser &&
        resolved.target != null &&
        resolved.target.label.isBlank() &&
        resolved.liveScore < 0.95f
      val blockedByBrowserGuard = isWebBrowser &&
        (!richWeb || unlabeledWebIcon) &&
        resolved.liveScore < 0.95f
      val canPromoteReflex = rec.hits >= 2 || exactSecondVisitChrome || exactSecondVisitUniversal

      val lane = when {
        blockedByBrowserGuard -> EngramLane.VISION_VLM
        alpha >= GATE_REFLEX && canPromoteReflex -> EngramLane.REFLEX
        alpha >= GATE_TEXT_LLM && elements.count { it.actionable } >= 2 -> EngramLane.TEXT_LLM
        else -> EngramLane.VISION_VLM
      }
      val maxLaneBControls = if (directTargets.isNotEmpty() || alpha >= GATE_CLEAR_TEXT_LANE) {
        LANE_B_CLEAR_CONTROLS
      } else {
        LANE_B_DEFAULT_CONTROLS
      }
      val pruned = if (lane == EngramLane.TEXT_LLM) {
        pruneElementsForTextLane(
          elements = elements,
          priorTarget = resolved.target,
          directTargets = directTargets,
          focusedField = focusedField,
          queryVec = ctx.queryVec,
          maxControls = maxLaneBControls,
          queryVecInt8 = ctx.queryVecInt8,
        )
      } else emptyList()

      val candidate = EngramDecision(
        lane = lane,
        gate = alpha,
        context = ctx,
        action = resolved.action,
        targetElement = resolved.target,
        expectedPostHash = rec.postSigHash,
        priorHint = resolved.hint,
        prunedElements = pruned,
        matchedFingerprint = rec.fingerprint,
        matchedOrder = rec.order,
        macroNextFp = rec.macroNextFp,
        macroNextOrder = rec.macroNextOrder,
      )
      if (bestDecision == null || candidate.gate > bestDecision.gate) {
        bestDecision = candidate
      }
    }
    return bestDecision
  }

  /**
   * Link two consecutive verified transitions within the same task into a Multi-Step Macro-Chain
   * (`parentCtx --[verifiedMidScreenHash]--> childCtx.ngram3`), enabling 0-GPU multi-step Reflex bursts.
   */
  fun linkMacroStep(
    parentCtx: EngramContext,
    childCtx: EngramContext,
    verifiedMidScreenHash: Long,
  ): Boolean {
    val buf = mmap ?: return false
    if (parentCtx.screenHash == childCtx.screenHash) return false
    var linkedAny = false
    val parentOrders = listOf(1 to parentCtx.ngram1, 2 to parentCtx.ngram2, 3 to parentCtx.ngram3)
    synchronized(lock) {
      for ((order, fp) in parentOrders) {
        for (head in HEAD_MODS.indices) {
          val idx = slotIndex(fp, order, head)
          val prev = readSlotMatching(buf, idx, fp, order) ?: continue
          writeSlot(
            buf = buf,
            slotIdx = idx,
            rec = prev.copy(
              postSigHash = if (verifiedMidScreenHash != 0L) verifiedMidScreenHash else prev.postSigHash,
              macroNextFp = childCtx.ngram3,
              macroNextOrder = 3,
            ),
          )
          linkedAny = true
        }
      }
    }
    return linkedAny
  }

  /**
   * Online self-distillation with Confidence-Weighted LFU Slot Eviction (`hits - 2 * failures`):
   * - Reinforces matching slots (`hits + 1`, halves `failures`, preserves macro links).
   * - Never overwrites a colliding incumbent slot whose utility score >= `PROTECTED_UTILITY_FLOOR` (2).
   * - If all 4 prime heads collide with protected routes, gently ages only the single weakest head.
   */
  fun recordTransition(
    ctx: EngramContext,
    action: DiveAction,
    targetElement: DiveElement?,
    directTargets: List<DiveElement>,
    screenW: Int,
    screenH: Int,
    postScreenHash: Long,
  ): Boolean {
    val buf = mmap ?: return false
    val w = screenW.coerceAtLeast(1)
    val h = screenH.coerceAtLeast(1)

    val actionKind: Byte
    var selectorId = ""
    var selectorKind = ""
    var selectorLabel = ""
    var qx = 500
    var qy = 500
    var extra = ""

    when (action) {
      is DiveAction.Tap, is DiveAction.TapText -> {
        val el = targetElement ?: return false
        val isDynamicTarget = directTargets.any {
          it.index == el.index || (el.label.isNotBlank() && it.label.equals(el.label, ignoreCase = true))
        }
        actionKind = if (isDynamicTarget) KIND_TAP_TARGET else KIND_TAP_CHROME
        selectorId = el.identifier.take(44)
        selectorKind = el.kind.take(22)
        // Never persist dynamic person/contact targets in chrome label; keep static chrome labels only.
        selectorLabel = if (isDynamicTarget) "" else el.label.substringBefore(" \u00B7 ").take(52)
        qx = (el.cx * 1000 / w).coerceIn(0, 1000)
        qy = (el.cy * 1000 / h).coerceIn(0, 1000)
      }
      is DiveAction.Type -> {
        // Only distill parameterized slot typing so private literal messages are never replayed.
        if (ctx.payloadSlot.isBlank()) return false
        val normTyped = action.text.trim().lowercase()
        val normSlot = ctx.payloadSlot.trim().lowercase()
        if (normTyped != normSlot && !normSlot.contains(normTyped) && !normTyped.contains(normSlot)) {
          return false
        }
        actionKind = KIND_TYPE_SLOT
        selectorId = targetElement?.identifier?.take(44).orEmpty()
        selectorKind = targetElement?.kind?.take(22).orEmpty()
      }
      DiveAction.Enter -> {
        actionKind = KIND_ENTER
      }
      is DiveAction.Swipe -> {
        actionKind = KIND_SWIPE
        extra = action.dir.take(12)
      }
      DiveAction.Back -> {
        actionKind = KIND_BACK
      }
      DiveAction.Home -> {
        actionKind = KIND_HOME
      }
      DiveAction.Recents -> {
        actionKind = KIND_RECENTS
      }
      is DiveAction.OpenApp -> {
        val appName = ControlService.cleanAppQuery(action.app).take(52)
        if (appName.isEmpty() || appName.contains('.')) return false
        actionKind = KIND_OPEN_APP
        selectorLabel = appName
      }
      is DiveAction.Open -> {
        val appName = ControlService.cleanAppQuery(action.app).take(52)
        if (appName.isEmpty() || appName.contains('.') || appName.contains('/')) return false
        actionKind = KIND_OPEN_APP
        selectorLabel = appName
      }
      else -> return false
    }

    val qKey = if (ctx.queryVecInt8.size == VEC_DIM) ctx.queryVecInt8 else quantizeVec(ctx.queryVec)
    val isGlobalAction = actionKind == KIND_OPEN_APP || actionKind == KIND_HOME || actionKind == KIND_RECENTS
    val orders = if (isGlobalAction && ctx.globalFp != 0L) {
      listOf(1 to ctx.ngram1, 2 to ctx.ngram2, 3 to ctx.ngram3, 1 to ctx.globalFp)
    } else {
      listOf(1 to ctx.ngram1, 2 to ctx.ngram2, 3 to ctx.ngram3)
    }
    var wroteAny = false

    synchronized(lock) {
      for ((order, fp) in orders) {
        var wroteInOrder = false
        var weakestProtectedIdx = -1
        var weakestProtectedRec: SlotRecord? = null
        var weakestProtectedScore = Int.MAX_VALUE

        for (head in HEAD_MODS.indices) {
          val idx = slotIndex(fp, order, head)
          val prev = readSlot(buf, idx)
          val sameContext = prev != null && prev.fingerprint == fp && prev.order == order
          val sameAction = sameContext &&
            prev.actionKind == actionKind &&
            prev.selectorId == selectorId &&
            prev.selectorLabel == selectorLabel

          if (sameAction) {
            writeSlot(
              buf = buf,
              slotIdx = idx,
              rec = SlotRecord(
                fingerprint = fp,
                order = order,
                hits = min(30_000, prev.hits + 1),
                failures = prev.failures / 2,
                actionKind = actionKind,
                postSigHash = if (postScreenHash != 0L) postScreenHash else prev.postSigHash,
                qx = qx,
                qy = qy,
                keyVec = qKey,
                selectorId = selectorId,
                selectorKind = selectorKind,
                selectorLabel = selectorLabel,
                extra = extra,
                macroNextFp = prev.macroNextFp,
                macroNextOrder = prev.macroNextOrder,
              ),
            )
            wroteInOrder = true
            wroteAny = true
            continue
          }

          val incumbentScore = if (prev == null) Int.MIN_VALUE else slotUtilityScore(prev.hits, prev.failures)
          if (prev == null || incumbentScore < PROTECTED_UTILITY_FLOOR) {
            writeSlot(
              buf = buf,
              slotIdx = idx,
              rec = SlotRecord(
                fingerprint = fp,
                order = order,
                hits = 1,
                failures = 0,
                actionKind = actionKind,
                postSigHash = postScreenHash,
                qx = qx,
                qy = qy,
                keyVec = qKey,
                selectorId = selectorId,
                selectorKind = selectorKind,
                selectorLabel = selectorLabel,
                extra = extra,
                macroNextFp = 0L,
                macroNextOrder = 0,
              ),
            )
            wroteInOrder = true
            wroteAny = true
          } else if (!sameContext && incumbentScore < weakestProtectedScore) {
            weakestProtectedScore = incumbentScore
            weakestProtectedIdx = idx
            weakestProtectedRec = prev
          }
        }

        // TinyLFU gentle aging only when all 4 heads collided with protected routes
        if (!wroteInOrder && weakestProtectedIdx >= 0 && weakestProtectedRec != null) {
          writeSlot(
            buf = buf,
            slotIdx = weakestProtectedIdx,
            rec = weakestProtectedRec.copy(hits = max(1, weakestProtectedRec.hits - 1)),
          )
        }
      }
    }
    return wroteAny
  }

  /** Decay confidence when a Reflex or Text-Lane prediction fails to advance the UI. */
  fun recordFailure(fp: Long, order: Int) {
    if (fp == 0L || order !in 1..3) return
    val buf = mmap ?: return
    synchronized(lock) {
      for (head in HEAD_MODS.indices) {
        val idx = slotIndex(fp, order, head)
        val prev = readSlotMatching(buf, idx, fp, order) ?: continue
        writeSlot(
          buf,
          idx,
          prev.copy(failures = min(30_000, prev.failures + 1)),
        )
      }
    }
  }

  private data class LiveResolution(
    val action: DiveAction,
    val target: DiveElement?,
    val liveScore: Float,
    val hint: String,
    val exactChromeIdAndLabel: Boolean = false,
  )

  private fun resolveLiveAction(
    rec: SlotRecord,
    ctx: EngramContext,
    elements: List<DiveElement>,
    focusedField: DiveElement?,
    directTargets: List<DiveElement>,
    screenW: Int,
    screenH: Int,
  ): LiveResolution? {
    val w = screenW.coerceAtLeast(1)
    val h = screenH.coerceAtLeast(1)
    return when (rec.actionKind) {
      KIND_TAP_TARGET -> {
        val hit = directTargets.firstOrNull { it.enabled && it.actionable }
          ?: directTargets.firstOrNull { it.enabled }
          ?: return null
        val kindBonus = if (rec.selectorKind.isEmpty() || hit.kind.equals(rec.selectorKind, true)) 1.0f else 0.88f
        LiveResolution(
          action = DiveAction.Tap(hit.index),
          target = hit,
          liveScore = kindBonus,
          hint = "tap ${hit.index} (\"${hit.label}\")",
        )
      }
      KIND_TAP_CHROME -> {
        var best: DiveElement? = null
        var bestScore = 0f
        var bestExactBoth = false
        for (el in elements) {
          if (!el.actionable || !el.enabled) continue
          val idMatch = rec.selectorId.isNotEmpty() && el.identifier.equals(rec.selectorId, true)
          val baseLabel = el.label.substringBefore(" \u00B7 ").trim()
          val labelMatch = rec.selectorLabel.isNotEmpty() &&
            (baseLabel.equals(rec.selectorLabel, true) || el.label.equals(rec.selectorLabel, true))
          if (!idMatch && !labelMatch) continue
          val kindMatch = rec.selectorKind.isEmpty() || el.kind.equals(rec.selectorKind, true)
          val ex = el.cx * 1000 / w
          val ey = el.cy * 1000 / h
          val dist = (abs(ex - rec.qx) + abs(ey - rec.qy)).toFloat()
          val spatial = (1f - (dist / 1200f)).coerceIn(0.65f, 1f)
          val score = when {
            idMatch && labelMatch -> 1.0f
            idMatch && kindMatch -> 0.96f
            labelMatch && kindMatch -> 0.92f
            else -> 0.80f
          } * spatial
          if (score > bestScore) {
            bestScore = score
            best = el
            bestExactBoth = idMatch && labelMatch
          }
        }
        val chosen = best ?: return null
        val shown = chosen.label.ifBlank { chosen.identifier.ifBlank { chosen.kind } }
        LiveResolution(
          action = DiveAction.Tap(chosen.index),
          target = chosen,
          liveScore = bestScore,
          hint = "tap ${chosen.index} (\"$shown\")",
          exactChromeIdAndLabel = bestExactBoth,
        )
      }
      KIND_TYPE_SLOT -> {
        val field = focusedField ?: elements.firstOrNull { it.editable && it.enabled } ?: return null
        if (ctx.payloadSlot.isBlank()) return null
        if (field.value.trim().equals(ctx.payloadSlot.trim(), ignoreCase = true)) return null
        val focusScore = if (focusedField != null) 0.98f else 0.72f
        LiveResolution(
          action = if (focusedField != null) DiveAction.Type(ctx.payloadSlot) else DiveAction.Tap(field.index),
          target = field,
          liveScore = focusScore,
          hint = if (focusedField != null) "type \"${ctx.payloadSlot}\"" else "tap ${field.index} then type",
        )
      }
      KIND_ENTER -> {
        if (focusedField == null) return null
        LiveResolution(
          action = DiveAction.Enter,
          target = focusedField,
          liveScore = 0.96f,
          hint = "enter",
        )
      }
      KIND_SWIPE -> {
        val dir = rec.extra.ifBlank { "up" }
        LiveResolution(
          action = DiveAction.Swipe(dir),
          target = null,
          liveScore = 0.88f,
          hint = "swipe $dir",
        )
      }
      KIND_BACK -> LiveResolution(
        action = DiveAction.Back,
        target = null,
        liveScore = 0.90f,
        hint = "back",
      )
      KIND_OPEN_APP -> {
        // Issue 1: Current screen always wins over external app launch if a matching control is visible.
        if (directTargets.any { it.actionable && it.enabled }) return null
        val appName = rec.selectorLabel.trim()
        if (appName.isEmpty()) return null
        LiveResolution(
          action = DiveAction.OpenApp(appName),
          target = null,
          liveScore = 0.99f,
          hint = "open_app \"$appName\"",
        )
      }
      KIND_HOME -> LiveResolution(
        action = DiveAction.Home,
        target = null,
        liveScore = 0.99f,
        hint = "home",
      )
      KIND_RECENTS -> LiveResolution(
        action = DiveAction.Recents,
        target = null,
        liveScore = 0.99f,
        hint = "recents",
      )
      else -> null
    }
  }

  /**
   * Keep top-8 salient controls on clear Lane B turns (`alpha >= 0.55` or visible directTarget),
   * or top-18 controls on exploratory Lane B turns.
   */
  internal fun pruneElementsForTextLane(
    elements: List<DiveElement>,
    priorTarget: DiveElement?,
    directTargets: List<DiveElement>,
    focusedField: DiveElement?,
    queryVec: FloatArray,
    maxControls: Int = LANE_B_DEFAULT_CONTROLS,
    queryVecInt8: ByteArray = ByteArray(0),
  ): List<DiveElement> {
    val cap = maxControls.coerceAtLeast(4)
    if (elements.size <= cap) return elements
    val compact = cap <= LANE_B_CLEAR_CONTROLS
    val mustKeep = LinkedHashSet<Int>()
    priorTarget?.let { mustKeep.add(it.index) }
    directTargets.take(if (compact) 3 else 4).forEach {
      if (mustKeep.size < cap) mustKeep.add(it.index)
    }
    focusedField?.takeIf { it.index > 0 }?.let {
      if (mustKeep.size < cap) mustKeep.add(it.index)
    }
    elements.filter { it.editable }.take(if (compact) 2 else 3).forEach {
      if (mustKeep.size < cap) mustKeep.add(it.index)
    }
    ControlService.findBestSearchControl(elements)?.let { searchEl ->
      if (mustKeep.size < cap) mustKeep.add(searchEl.index)
    }
    if (focusedField != null) {
      elements.filter {
        val words = "${it.label} ${it.identifier}".lowercase()
        "send" in words || "search" in words || "submit" in words || "go" in words || "done" in words
      }.take(if (compact) 2 else 3).forEach {
        if (mustKeep.size < cap) mustKeep.add(it.index)
      }
    }

    val qQuant = if (queryVecInt8.size == VEC_DIM) queryVecInt8 else quantizeVec(queryVec)
    val scratchAcc = IntArray(VEC_DIM)
    val scratchBytes = ByteArray(VEC_DIM)
    val candidates = ArrayList<DiveElement>(elements.size)
    val candidateScores = IntArray(elements.size)
    for (i in elements.indices) {
      val el = elements[i]
      if (el.index in mustKeep) continue
      embedTextInt8Into(scratchAcc, scratchBytes, "${el.label} ${el.identifier} ${el.kind}")
      var dotSum = 0
      for (k in 0 until VEC_DIM) {
        dotSum += qQuant[k].toInt() * scratchBytes[k].toInt()
      }
      // 0.25f bonus in scaled Int8^2 space (~42^2 * 16 * 0.25 = 7056)
      val score = dotSum + (if (el.actionable) 7056 else 0)
      val pos = candidates.size
      candidates.add(el)
      candidateScores[pos] = score
    }

    val picked = LinkedHashSet<Int>(cap)
    picked.addAll(mustKeep)
    val used = BooleanArray(candidates.size)
    while (picked.size < cap) {
      var bestIdx = -1
      var bestScore = Int.MIN_VALUE
      for (i in candidates.indices) {
        if (!used[i] && candidateScores[i] > bestScore) {
          bestScore = candidateScores[i]
          bestIdx = i
        }
      }
      if (bestIdx < 0) break
      used[bestIdx] = true
      picked.add(candidates[bestIdx].index)
    }
    return elements.filter { it.index in picked }
  }

  private fun hasNoSlotOrHigherPriorityVerb(lower: String): Boolean {
    return '"' !in lower && '\'' !in lower && '\u201c' !in lower && '\u201d' !in lower &&
      !lower.contains("send") && !lower.contains("message") && !lower.contains("reply") &&
      !lower.contains("bhej") && !lower.contains("search") && !lower.contains("find") &&
      !lower.contains("khoj") && !lower.contains("dhoond") && !lower.contains("visit") &&
      !lower.contains("http") && !lower.contains("www.") && !lower.contains("type") &&
      !lower.contains("write") && !lower.contains("likh") && !lower.contains("saying") &&
      !lower.contains("toggle") && !lower.contains("turn ") && !lower.contains("enable") &&
      !lower.contains("disable")
  }

  private fun extractVerbAndSlot(instruction: String): Pair<String, String> {
    val clean = instruction.trim()
    val lower = clean.lowercase()
    if (hasNoSlotOrHigherPriorityVerb(lower)) {
      when {
        lower.startsWith("tap ") || lower.startsWith("click ") || lower.startsWith("select ") || lower.startsWith("press ") ->
          return "tap" to ""
        lower.startsWith("open ") || lower.startsWith("launch ") ->
          return "open" to ""
        lower.startsWith("scroll ") || lower.startsWith("swipe ") ->
          return "scroll" to ""
        lower == "back" || lower.startsWith("go back") ->
          return "back" to ""
      }
    }
    val verb = when {
      RE_VERB_SEND.containsMatchIn(lower) -> "send"
      RE_VERB_SEARCH.containsMatchIn(lower) -> "search"
      RE_VERB_NAV.containsMatchIn(lower) -> "navigate"
      RE_VERB_TYPE.containsMatchIn(lower) -> "type"
      RE_VERB_TOGGLE.containsMatchIn(lower) -> "toggle"
      RE_VERB_BACK.containsMatchIn(lower) -> "back"
      RE_VERB_SCROLL.containsMatchIn(lower) -> "scroll"
      RE_VERB_TAP.containsMatchIn(lower) -> "tap"
      RE_VERB_OPEN.containsMatchIn(lower) -> "open"
      else -> "act"
    }

    val quoted = RE_QUOTED_SLOT.find(clean)
      ?.groupValues?.getOrNull(1)?.trim().orEmpty()
    if (quoted.isNotEmpty()) return verb to quoted

    val saying = RE_SAYING_SLOT
      .find(clean)?.groupValues?.getOrNull(1)?.trim()?.trimEnd('.', '!', '?').orEmpty()
    val stripped = if (saying.isEmpty()) "" else saying
      .replace(RE_SLOT_PRONOUN_PREFIX, "")
      .trim()
    return verb to stripped
  }

  private fun stripSlotPayload(instruction: String, slot: String): String {
    if (slot.isBlank()) return instruction.lowercase()
    return instruction.replace(slot, "{slot}", ignoreCase = true).lowercase()
  }

  private fun canonicalHistoryToken(entry: String): String {
    val head = entry.substringBefore("->").trim().lowercase()
    return when {
      head.startsWith("open ") -> "open"
      head.startsWith("tap ") || head.startsWith("tap_text ") -> "tap"
      head.startsWith("tap_xy ") -> "tap_xy"
      head.startsWith("type ") -> "type"
      head.startsWith("enter") -> "enter"
      head.startsWith("swipe ") -> head.take(10)
      head.startsWith("back") -> "back"
      else -> "other"
    }
  }

  // Precomputed 257-entry Q16 sigmoid lookup table for 1 / (1 + exp(-7.2 * cos)) across cos in [-1..+1].
  private val SIGMOID_COS_LUT_Q16: IntArray = IntArray(257) { idx ->
    val cos = (idx - 128) / 128.0
    val s = 1.0 / (1.0 + exp(-7.2 * cos))
    (s * 65536.0 + 0.5).toInt().coerceIn(0, 65536)
  }

  /** Integer Newton square root for non-negative Long values (zero floating-point ops). */
  internal fun isqrtLong(n: Long): Long {
    if (n <= 0L) return 0L
    if (n <= 3L) return 1L
    var x = 1L shl ((64 - java.lang.Long.numberOfLeadingZeros(n) + 1) ushr 1)
    while (true) {
      val next = (x + n / x) ushr 1
      if (next >= x) return x
      x = next
    }
  }

  private val EMPTY_FLOAT_VEC = FloatArray(0)
  private val tlEmbedAcc = ThreadLocal.withInitial { IntArray(VEC_DIM) }

  /** Pure integer trigram embedding -> Int8 [-127..127] without intermediate StringBuilder or FloatArray. */
  internal fun embedTextInt8(text: String): ByteArray {
    val acc = tlEmbedAcc.get() ?: IntArray(VEC_DIM)
    val out = ByteArray(VEC_DIM)
    embedTextInt8Into(acc, out, text)
    return out
  }

  internal fun embedTextInt8Into(acc: IntArray, out: ByteArray, text: String) {
    java.util.Arrays.fill(acc, 0)
    java.util.Arrays.fill(out, 0.toByte())
    if (text.isEmpty()) return
    val chars = CharArray(text.length + 2)
    var len = 0
    chars[len++] = ' '
    var prevSpace = true
    for (i in text.indices) {
      val ch = text[i]
      val cCode = ch.code
      if (cCode < 128) {
        val low = if (cCode in 65..90) (cCode + 32).toChar() else ch
        val keepAscii = (low in 'a'..'z') || (low in '0'..'9') || low == '{' || low == '}'
        if (keepAscii) {
          chars[len++] = low
          prevSpace = false
        } else if (!prevSpace) {
          chars[len++] = ' '
          prevSpace = true
        }
      } else {
        val keep = ch.isLetterOrDigit()
        if (keep) {
          chars[len++] = ch.lowercaseChar()
          prevSpace = false
        } else if (!prevSpace) {
          chars[len++] = ' '
          prevSpace = true
        }
      }
    }
    if (!prevSpace) chars[len++] = ' '
    if (len <= 2) return

    val lastStart = (len - 3).coerceAtLeast(0)
    for (i in 0..lastStart) {
      val end = min(len, i + 3)
      var h = -3750763034362895579L
      for (k in i until end) {
        h = (h xor chars[k].code.toLong()) * 1099511628211L
      }
      val mixed = mix64(h)
      val bucket = ((mixed ushr 1) % VEC_DIM.toLong()).toInt()
      acc[bucket] += if ((mixed and 1L) == 0L) 1 else -1
    }

    var sumSq = 0L
    for (i in 0 until VEC_DIM) {
      val v = acc[i].toLong()
      sumSq += v * v
    }
    if (sumSq == 0L) return
    val rmsQ8 = isqrtLong(sumSq shl 16).coerceAtLeast(1L)
    for (i in 0 until VEC_DIM) {
      val num = acc[i].toLong() * 168L * 256L
      val rounded = if (num >= 0L) (num + rmsQ8 / 2L) / rmsQ8 else (num - rmsQ8 / 2L) / rmsQ8
      out[i] = rounded.toInt().coerceIn(-127, 127).toByte()
    }
  }

  private fun dequantizeToRmsFloat(qInt8: ByteArray): FloatArray {
    val out = FloatArray(VEC_DIM)
    var sumSq = 0f
    for (i in 0 until min(VEC_DIM, qInt8.size)) {
      val v = qInt8[i].toFloat()
      out[i] = v
      sumSq += v * v
    }
    if (sumSq <= 1e-6f) return out
    val invRms = 1f / sqrt(sumSq / VEC_DIM.toFloat() + 1e-5f)
    for (i in 0 until VEC_DIM) out[i] *= invRms
    return out
  }

  private fun quantizeVec(vec: FloatArray): ByteArray {
    val out = ByteArray(VEC_DIM)
    for (i in 0 until min(VEC_DIM, vec.size)) {
      val scaled = (vec[i] * 42f).roundToInt().coerceIn(-127, 127)
      out[i] = scaled.toByte()
    }
    return out
  }

  /**
   * Satellite Principle #4 — Integer-Only Cosine Gate (DeepSeek Engram Eq. 4):
   * Pure Int8*Int8 register dot product + integer Newton sqrt + Q16 sigmoid LUT.
   * Zero FloatArray allocations, zero exp()/sqrt() float calls in the hot probe loop.
   */
  internal fun int8CosineGate(queryQuant: ByteArray, keyQuant: ByteArray): Float {
    var dotSum = 0
    var qSq = 0
    var kSq = 0
    for (i in 0 until VEC_DIM) {
      val q = queryQuant[i].toInt()
      val k = keyQuant[i].toInt()
      dotSum += q * k
      qSq += q * q
      kSq += k * k
    }
    if (qSq == 0 || kSq == 0) return 0.5f
    val denom = isqrtLong(qSq.toLong() * kSq.toLong()).coerceAtLeast(1L)
    val cosQ10 = ((dotSum.toLong() * 1024L) / denom).toInt().coerceIn(-1024, 1024)
    val shifted = cosQ10 + 1024 // 0..2048
    val idx = (shifted ushr 3).coerceIn(0, 256)
    val rem = shifted and 7
    val lo = SIGMOID_COS_LUT_Q16[idx]
    val hi = SIGMOID_COS_LUT_Q16[min(256, idx + 1)]
    val q16 = lo + ((hi - lo) * rem) / 8
    return (q16.toFloat() / 65536f).coerceIn(0f, 1f)
  }

  internal fun slotIndex(fp: Long, order: Int, head: Int): Int {
    val mult = HASH_MULTS[(order - 1).coerceIn(0, 2)][head]
    val mixed = mix64(fp * mult) ushr 1
    val mod = HEAD_MODS[head].toLong()
    return HEAD_OFFSETS[head] + (mixed % mod).toInt()
  }

  private data class SlotRecord(
    val fingerprint: Long,
    val order: Int,
    val hits: Int,
    val failures: Int,
    val actionKind: Byte,
    val postSigHash: Long,
    val qx: Int,
    val qy: Int,
    val keyVec: ByteArray,
    val selectorId: String,
    val selectorKind: String,
    val selectorLabel: String,
    val extra: String,
    val macroNextFp: Long = 0L,
    val macroNextOrder: Int = 0,
  )

  /** L1 write-through RAM lookup with UFS mmap fallback: zero UTF-8/ByteArray allocations or msync stalls. */
  private fun readSlotMatching(
    buf: MappedByteBuffer,
    slotIdx: Int,
    expectedFp: Long,
    expectedOrder: Int,
  ): SlotRecord? {
    val cached = ramSlots[slotIdx]
    if (cached != null) {
      return if (cached.fingerprint == expectedFp && cached.order == expectedOrder) cached else null
    }
    if (headerFps[slotIdx] != expectedFp || headerOrders[slotIdx].toInt() != expectedOrder) return null
    val base = HEADER_BYTES + slotIdx * SLOT_BYTES
    val fp = buf.getLong(base)
    if (fp != expectedFp) return null
    val order = buf.get(base + 8).toInt()
    if (order != expectedOrder) return null
    return decodeSlotBody(buf, base, fp, order)?.also { ramSlots[slotIdx] = it }
  }

  private fun readSlot(buf: MappedByteBuffer, slotIdx: Int): SlotRecord? {
    ramSlots[slotIdx]?.let { return it }
    if (headerFps[slotIdx] == 0L) return null
    val base = HEADER_BYTES + slotIdx * SLOT_BYTES
    val fp = buf.getLong(base)
    if (fp == 0L) return null
    val order = buf.get(base + 8).toInt()
    return decodeSlotBody(buf, base, fp, order)?.also { ramSlots[slotIdx] = it }
  }

  private fun decodeSlotBody(
    buf: MappedByteBuffer,
    base: Int,
    fp: Long,
    order: Int,
  ): SlotRecord? {
    val kind = buf.get(base + 9)
    if (kind == KIND_NONE || order !in 1..3) return null
    val hits = buf.getShort(base + 10).toInt() and 0xFFFF
    val failures = buf.getShort(base + 12).toInt() and 0xFFFF
    val qx = buf.getShort(base + 14).toInt() and 0xFFFF
    val qy = buf.getShort(base + 16).toInt() and 0xFFFF
    val postHash = buf.getLong(base + 20)
    val keyVec = ByteArray(VEC_DIM)
    for (i in 0 until VEC_DIM) keyVec[i] = buf.get(base + 28 + i)
    val selectorId = readFixedString(buf, base + 44, 48)
    val selectorKind = readFixedString(buf, base + 92, 24)
    val selectorLabel = readFixedString(buf, base + 116, 56)
    val extra = readFixedString(buf, base + 172, 16)
    val macroNextFp = buf.getLong(base + 188)
    val macroNextOrder = buf.get(base + 196).toInt()
    return SlotRecord(
      fingerprint = fp,
      order = order,
      hits = hits,
      failures = failures,
      actionKind = kind,
      postSigHash = postHash,
      qx = qx,
      qy = qy,
      keyVec = keyVec,
      selectorId = selectorId,
      selectorKind = selectorKind,
      selectorLabel = selectorLabel,
      extra = extra,
      macroNextFp = macroNextFp,
      macroNextOrder = macroNextOrder,
    )
  }

  private fun writeSlot(buf: MappedByteBuffer, slotIdx: Int, rec: SlotRecord) {
    val base = HEADER_BYTES + slotIdx * SLOT_BYTES
    val raw = ByteArray(SLOT_BYTES)
    val tmp = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
    tmp.putLong(0, rec.fingerprint)
    tmp.put(8, rec.order.toByte())
    tmp.put(9, rec.actionKind)
    tmp.putShort(10, rec.hits.coerceIn(0, 32_767).toShort())
    tmp.putShort(12, rec.failures.coerceIn(0, 32_767).toShort())
    tmp.putShort(14, rec.qx.coerceIn(0, 1000).toShort())
    tmp.putShort(16, rec.qy.coerceIn(0, 1000).toShort())
    tmp.putLong(20, rec.postSigHash)
    for (i in 0 until VEC_DIM) tmp.put(28 + i, rec.keyVec[i])
    writeFixedString(raw, 44, 48, rec.selectorId)
    writeFixedString(raw, 92, 24, rec.selectorKind)
    writeFixedString(raw, 116, 56, rec.selectorLabel)
    writeFixedString(raw, 172, 16, rec.extra)
    tmp.putLong(188, rec.macroNextFp)
    tmp.put(196, rec.macroNextOrder.coerceIn(0, 3).toByte())
    buf.position(base)
    buf.put(raw)
    headerFps[slotIdx] = rec.fingerprint
    headerOrders[slotIdx] = rec.order.toByte()
    ramSlots[slotIdx] = rec
    scheduleBackgroundFlush()
  }

  /** Principle #6: Coalesced background mmap flush on low-priority I/O queue (never blocks tap/control loop). */
  private fun scheduleBackgroundFlush() {
    if (!bgFlushScheduled.compareAndSet(false, true)) return
    CoreScheduler.submitBackgroundIo {
      try {
        mmap?.force()
      } catch (_: Throwable) {
      } finally {
        bgFlushScheduled.set(false)
      }
    }
  }

  private fun readFixedString(buf: MappedByteBuffer, offset: Int, cap: Int): String {
    val len = (buf.get(offset).toInt() and 0xFF).coerceIn(0, cap - 1)
    if (len == 0) return ""
    val bytes = ByteArray(len)
    for (i in 0 until len) bytes[i] = buf.get(offset + 1 + i)
    return String(bytes, Charsets.UTF_8)
  }

  private fun writeFixedString(dest: ByteArray, offset: Int, cap: Int, value: String) {
    val bytes = value.toByteArray(Charsets.UTF_8)
    val len = min(bytes.size, max(0, cap - 1))
    dest[offset] = len.toByte()
    System.arraycopy(bytes, 0, dest, offset + 1, len)
  }

  private fun strHash64(s: String): Long = strHash64Range(s, 0, s.length)

  private fun strHash64Lower(s: String, limit: Int): Long {
    var h = -3750763034362895579L
    val end = min(s.length, limit)
    for (i in 0 until end) {
      val ch = s[i]
      val code = if (ch in 'A'..'Z') ch.code + 32 else if (ch.code < 128) ch.code else ch.lowercaseChar().code
      h = (h xor code.toLong()) * 1099511628211L
    }
    return mix64(h)
  }

  private fun strHash64Range(s: String, start: Int, endExclusive: Int): Long {
    var h = -3750763034362895579L
    for (i in start until endExclusive) {
      h = (h xor s[i].code.toLong()) * 1099511628211L
    }
    return mix64(h)
  }

  private fun mix64(z0: Long): Long {
    var z = z0
    z = (z xor (z ushr 30)) * -4658895280553007687L
    z = (z xor (z ushr 27)) * -7723592293110705685L
    return z xor (z ushr 31)
  }
}
