package com.gemmadive.app

import android.os.SystemClock
import java.util.Locale
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/**
 * Satellite Principle #1 — Idle-Time GPU Prefill (Trajectory Computed Before Burn):
 * - When the user opens a screen and reads it for 1-4 seconds before speaking, GemmaDive waits
 *   for a `650 ms` quiet settle window (debounced so scrolling never touches the GPU) and
 *   pre-builds `workSlot` with `prefillPrefaceOnInit = true` containing `SYSTEM_TEXT_LANE` +
 *   the screen's Top-14 compact telemetry controls (`11:About phone|B@43,74`).
 * - Strictly honors the `<= 2` open LiteRT-LM GPU Conversation invariant (`GemmaEngine` closes
 *   any previous `workSlot` before creating the idle-prefilled one, and uses `turnLock.tryLock()`
 *   so an arriving user command is never delayed by even 1ms).
 * - When the user speaks on that same `(pkg, screenHash)`, Lane B sends only the short
 *   4-8 word `Instruction:` turn instead of re-prefilling the entire screen listing.
 */
object IdleScreenPrefiller {
  const val IDLE_DEBOUNCE_MS = 650L
  const val MAX_IDLE_CONTROLS = 14

  private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
  private val lock = Any()

  @Volatile private var debounceJob: Job? = null
  @Volatile private var lastActivityElapsedMs: Long = 0L
  @Volatile private var lastScheduledHash: Long = 0L
  @Volatile private var lastScheduledPkg: String = ""

  data class PreparedIdlePreface(
    val pkg: String,
    val screenHash: Long,
    val systemPrompt: String,
    val includedIndices: Set<Int>,
  )

  /** Select up to `MAX_IDLE_CONTROLS` (14) highest-priority controls on the settled screen. */
  fun selectTopControls(
    elements: List<DiveElement>,
    maxControls: Int = MAX_IDLE_CONTROLS,
  ): List<DiveElement> {
    val cap = maxControls.coerceAtLeast(4)
    if (elements.size <= cap) return elements
    val picked = ArrayList<DiveElement>(cap)
    val seen = HashSet<Int>(cap * 2)
    // 1. Editable fields first
    for (el in elements) {
      if (picked.size >= cap) break
      if (el.editable && el.enabled && seen.add(el.index)) picked.add(el)
    }
    // 2. Enabled actionable controls with labels
    for (el in elements) {
      if (picked.size >= cap) break
      if (el.actionable && el.enabled && el.label.isNotBlank() && seen.add(el.index)) picked.add(el)
    }
    // 3. Remaining actionable controls (icon buttons)
    for (el in elements) {
      if (picked.size >= cap) break
      if (el.actionable && el.enabled && seen.add(el.index)) picked.add(el)
    }
    // 4. Fill any remaining room in natural top-to-bottom order
    for (el in elements) {
      if (picked.size >= cap) break
      if (seen.add(el.index)) picked.add(el)
    }
    return picked.sortedBy { it.index }
  }

  /** Build the `SYSTEM_TEXT_LANE` + current-screen compact preface prefilled into `workSlot` during idle time. */
  fun buildIdlePreface(
    pkg: String,
    screenHash: Long,
    where: String,
    elements: List<DiveElement>,
    screenW: Int,
    screenH: Int,
    installedAppsCsv: String = "",
    uiLang: String = Locale.getDefault().displayLanguage.ifBlank { "English" },
  ): PreparedIdlePreface {
    val top = selectTopControls(elements, MAX_IDLE_CONTROLS)
    val indices = LinkedHashSet<Int>(top.size)
    for (el in top) indices.add(el.index)
    val sb = StringBuilder(SYSTEM_TEXT_LANE.length + 360 + top.size * 34)
    sb.append(SYSTEM_TEXT_LANE).append('\n')
    sb.append("App: ").append(where).append(" (").append(uiLang).append(")\n")
    if (installedAppsCsv.isNotEmpty()) {
      sb.append("Installed apps: ").append(installedAppsCsv).append('\n')
    }
    sb.append(PromptTelemetry.renderCompactListing(top, emptyList(), screenW, screenH))
    return PreparedIdlePreface(
      pkg = pkg.lowercase(),
      screenHash = screenHash,
      systemPrompt = sb.toString(),
      includedIndices = indices,
    )
  }

  /**
   * Ultra-short user turn (~6-15 tokens) sent when `workSlot` already holds the prefilled
   * screen controls in VRAM from idle time.
   */
  fun buildDeltaUserTurnForPrefilledScreen(
    effective: String,
    directTargets: List<DiveElement>,
    alreadyTapped: Set<String>,
    engramHint: String,
    engramGate: Float,
    focusedField: DiveElement?,
    note: String,
    installedAppsCsv: String = "",
  ): String = buildString(192) {
    append("Instruction: ").append(effective).append('\n')
    if (installedAppsCsv.isNotEmpty()) {
      append("Installed apps: ").append(installedAppsCsv).append('\n')
    }
    if (directTargets.isNotEmpty()) {
      append("Target: ")
      directTargets.take(3).forEach { append('#').append(it.index).append(" \"").append(it.label).append("\"* ") }
      append("-> tap ").append(directTargets.first().index).append('\n')
    } else if (alreadyTapped.isNotEmpty()) {
      append("Targets already tapped: ").append(alreadyTapped.joinToString(", "))
        .append(" \u2014 if complete, emit done immediately.\n")
    }
    if (engramHint.isNotEmpty() && engramGate >= 0.25f) {
      append("Engram(").append((engramGate * 100).toInt()).append("%): ").append(engramHint).append('\n')
    }
    if (focusedField != null) {
      val fv = focusedField.value
      val valHint = if (fv.isNotEmpty()) " value=\"$fv\"" else ""
      if (InstantGrammar.isBareComposeUtterance(effective)) {
        append("Focused text field: \"${focusedField.label}\"$valHint \u2014 compose screen open; emit done immediately.\n")
      } else {
        append("Focused text field: \"${focusedField.label}\"$valHint \u2014 only emit type if instruction specifies exact words.\n")
      }
    }
    if (note.isNotEmpty()) append(note).append('\n')
  }

  /** Cancel any pending idle prefill immediately when scrolling or a command starts. */
  fun cancelPending() {
    lastActivityElapsedMs = SystemClock.elapsedRealtime()
    synchronized(lock) {
      debounceJob?.cancel()
      debounceJob = null
    }
  }

  /**
   * Schedule debounced (`650 ms`) idle-time GPU prefill when a screen settles and no command is active.
   */
  fun scheduleIfIdle(
    snapshot: SpeculativeSnapshot,
    whereProvider: () -> String,
    installedAppsProvider: () -> String,
  ) {
    if (VoiceBus.busy || CommandChainRunner.queuedCount() > 0) return
    if (snapshot.pkg.isBlank() || snapshot.screenHash == 0L || snapshot.elements.isEmpty()) return
    val normPkg = snapshot.pkg.lowercase()
    val eng = ModelStore.engine ?: return
    if (eng.getIdlePrefilledSystemIfMatch(normPkg, snapshot.screenHash) != null) return

    synchronized(lock) {
      if (debounceJob?.isActive == true &&
        lastScheduledPkg == normPkg &&
        lastScheduledHash == snapshot.screenHash
      ) {
        return
      }
      debounceJob?.cancel()
      lastScheduledPkg = normPkg
      lastScheduledHash = snapshot.screenHash
      val scheduledAt = SystemClock.elapsedRealtime()
      lastActivityElapsedMs = scheduledAt
      debounceJob = scope.launch {
        delay(IDLE_DEBOUNCE_MS)
        if (VoiceBus.busy || CommandChainRunner.queuedCount() > 0) return@launch
        if (SpeculativeTreeCache.peekIfFresh(snapshot.windowToken, maxAgeMs = 5_000L)?.screenHash != snapshot.screenHash) {
          return@launch
        }
        val liveEng = ModelStore.engine ?: return@launch
        val prepared = buildIdlePreface(
          pkg = normPkg,
          screenHash = snapshot.screenHash,
          where = try { whereProvider() } catch (_: Throwable) { normPkg },
          elements = snapshot.elements,
          screenW = snapshot.screenW,
          screenH = snapshot.screenH,
          installedAppsCsv = try { installedAppsProvider() } catch (_: Throwable) { "" },
        )
        liveEng.tryPrewarmIdleScreen(prepared)
      }
    }
  }

  internal fun resetForTest() {
    cancelPending()
    lastScheduledHash = 0L
    lastScheduledPkg = ""
  }
}
