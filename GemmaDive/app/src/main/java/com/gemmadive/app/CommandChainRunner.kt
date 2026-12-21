package com.gemmadive.app

import android.content.Context
import android.os.SystemClock
import android.util.Log
import java.util.concurrent.atomic.AtomicLong
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch

private const val TAG = "CommandChain"

sealed interface SpokenRoute {
  data class Ignored(val reason: String) : SpokenRoute
  data class WokeOnly(val phrase: String) : SpokenRoute
  data object SessionClosed : SpokenRoute
  data class Accepted(val command: String, val viaWakeWord: Boolean, val wakeScorePct: Int = 0) : SpokenRoute
}

/**
 * Pure, unit-testable chain queue state machine:
 * - Tracks FIFO queued commands + active running loop state.
 * - Flushes downstream queued commands whenever an upstream step misses (`onStepFinished(completed=false)`).
 * - Atomically clears active + queued commands and bumps `stopEpoch` on `stopAll()`.
 */
class ChainQueueState<T> {
  private val items = ArrayDeque<T>()
  var stopEpoch: Long = 0L
    private set

  @Synchronized fun enqueue(item: T): Int {
    items.addLast(item)
    return items.size
  }

  @Synchronized fun poll(): T? = if (items.isEmpty()) null else items.removeFirst()

  @Synchronized fun size(): Int = items.size

  @Synchronized fun snapshotItems(): List<T> = items.toList()

  @Synchronized fun removeIf(predicate: (T) -> Boolean) {
    items.removeAll(predicate)
  }

  /** Called when a step finishes; if the step missed/failed, drops stale downstream commands. */
  @Synchronized fun flushOnMissedStep(completed: Boolean, dismissed: Boolean): Int {
    if (completed || dismissed) return 0
    val dropped = items.size
    items.clear()
    return dropped
  }

  /** Hard Stop: clears queue and increments epoch so pre-stop partials cannot re-enqueue. */
  @Synchronized fun clearForStop(): Pair<Int, Long> {
    val cleared = items.size
    items.clear()
    stopEpoch += 1L
    return cleared to stopEpoch
  }

  /** Tier 0 preemption: drops stale queued commands, bumps epoch, and enqueues the urgent command first. */
  @Synchronized fun preemptWith(item: T): Pair<Int, Long> {
    val cleared = items.size
    items.clear()
    stopEpoch += 1L
    items.addLast(item)
    return cleared to stopEpoch
  }
}

/**
 * Process-scoped persistent audio command chainer + Freefall early-utterance coordinator:
 * 1. Say wake word once -> opens a rolling 30s wake-free Chain Session.
 * 2. Early voice pass: mid-speech pause can dispatch early; continuation strips prefix cleanly.
 * 3. Cross-app connector splitting (`"OTP copy karke Chrome mein paste karo"` -> FIFO atomic steps).
 * 4. Keep talking while commands execute -> follow-up commands queue in FIFO order.
 * 5. Missed step automatically halts and clears downstream queued commands instead of misfiring.
 * 6. Hard Stop immediately aborts native LiteRT-LM generation, clears the queue, resets TaskMemory,
 *    and flushes pending recognizer partials.
 */
object CommandChainRunner {
  private const val CHAIN_WINDOW_MS = 45_000L
  private const val JUST_WOKE_MS = 8_000L
  private const val DEDUP_MS = 1_600L
  private const val MAX_LOG_HISTORY = 140

  private data class QueuedCommand(
    val instruction: String,
    val enqueuedAtElapsed: Long,
    val stepUid: Long = 0L,
  )

  private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
  private val lock = Any()
  private val queueState = ChainQueueState<QueuedCommand>()
  private val recentLogs = ArrayDeque<String>()
  private val epochCounter = AtomicLong(0L)

  @Volatile private var workerJob: Job? = null
  @Volatile private var currentLoop: AgentLoop? = null
  @Volatile private var currentCommandNorm: String = ""
  @Volatile private var activeTaskId: Long = 0L
  @Volatile private var chainUntilElapsed: Long = 0L
  @Volatile private var justWokeUntilElapsed: Long = 0L
  @Volatile private var lastAcceptedCmd: String = ""
  @Volatile private var lastAcceptedAt: Long = 0L

  @Volatile var uiLogger: ((String) -> Unit)? = null
  @Volatile var serviceLogger: ((String) -> Unit)? = null
  @Volatile var onStopFlushed: (() -> Unit)? = null

  val currentStopEpoch: Long get() = epochCounter.get()

  private val sleepPhrases = setOf(
    "stop listening",
    "go to sleep",
    "sleep mode",
    "end session",
    "pause listening",
    "thats all",
    "that is all",
    "sunna band karo",
  )

  private val repeatPhrases = setOf(
    "again",
    "do it again",
    "repeat",
    "one more time",
    "a little more",
    "little more",
    "bit more",
    "a bit more",
    "phir se",
    "ek baar aur",
    "thoda aur",
    "aur neeche",
  )

  private val chainCommandWord = Regex(
    "\\b(?:open|open_app|launch|start|go|visit|browse|navigate|tap|click|press|select|choose|" +
      "type|write|enter|input|send|messages?|texts?|chats?|charts?|dms?|reply|post|tweet|submit|search|find|look|" +
      "copy|paste|clear|replace|hold|long_press|share|" +
      "turn|enable|disable|toggle|switch|scroll|swipe|up|down|left|right|bottom|top|" +
      "back|home|recents|recent|switcher|overview|close|check|show|read|play|pause|calls?|" +
      "set|settings?|notifications?|tabs?|links?|delete|remove|next|done|stop|cancel|wait|again|repeat|more|" +
      "karo|kr|kholo|khol|kolo|holo|callo|bhejo|bhej|likho|dabao|jao|chalo|nikalo|band|wapas|peeche|neeche|upar|" +
      "dikhao|dekho|saaf|mitao|khojo|dhoondo|dhoondho|karke)\\b",
    RegexOption.IGNORE_CASE,
  )

  private val splitRightActionVerb = Regex(
    "\\b(?:open|open_app|launch|start|go|visit|browse|navigate|tap|click|press|select|choose|" +
      "type|write|enter|input|send|messages?|texts?|chats?|charts?|dms?|reply|post|tweet|submit|search|find|look|" +
      "copy|paste|clear|replace|hold|long_press|share|" +
      "turn|enable|disable|toggle|switch|scroll|swipe|" +
      "back|home|recents|recent|switcher|overview|close|check|show|read|play|pause|calls?|" +
      "set|delete|remove|next|done|stop|cancel|wait|again|repeat|" +
      "karo|kr|kholo|khol|kolo|holo|callo|bhejo|bhej|likho|dabao|jao|chalo|nikalo|band|wapas|peeche|neeche|upar|" +
      "dikhao|dekho|saaf|mitao|khojo|dhoondo|dhoondho|karke)\\b",
    RegexOption.IGNORE_CASE,
  )
  private val literalTextTailVerb = Regex(
    "\\b(?:saying|type|write|input|likho|replace\\s+with|send|message|text|reply|post|bhejo|bhej)\\b",
    RegexOption.IGNORE_CASE,
  )
  private val dailyFlowTriggerRegex = Regex(
    "\\b(?:copy|paste|clear|replace|share|karke|kar\\s+ke|aur\\s+phir|and\\s+then|uske\\s+baad|phir|then|aur|and|" +
      "dikhao|dekho|saaf|mitao|mein\\s+|paste\\s+in|pe\\s+bhejo|par\\s+bhejo)\\b",
    RegexOption.IGNORE_CASE,
  )
  private val uiFieldTargetWords = setOf(
    "field", "box", "bar", "input", "here", "yahan", "it", "this", "that",
    "text", "search", "address", "url", "message", "chat",
  )

  /**
   * Issue 2 Cross-App Workflow Splitter:
   * Splits multi-step sentences at connector words (`"karke"`, `"kar ke"`, `"aur phir"`,
   * `"and then"`, `"phir"`, `"then"`, `"aur"`, `"and"`) when outside quotes and when both
   * sides contain action verbs, and expands cross-app shorthands like:
   * - `"OTP copy karke Chrome mein paste karo"` -> `["copy otp", "open_app Chrome", "paste"]`
   * - `"copy link and paste in WhatsApp"` -> `["copy link", "open_app WhatsApp", "paste"]`
   * - `"link copy karo aur WhatsApp pe bhejo"` -> `["copy link", "share WhatsApp"]`
   */
  fun splitCrossAppWorkflow(rawInstruction: String): List<String> {
    val trimmed = rawInstruction.trim()
    if (trimmed.isEmpty()) return emptyList()

    if (!dailyFlowTriggerRegex.containsMatchIn(trimmed)) {
      return expandSingleCrossAppClause(trimmed)?.takeIf { it.size > 1 } ?: listOf(trimmed)
    }

    val rawParts = splitOutsideQuotesOnConnectors(trimmed)
    if (rawParts.size <= 1) {
      return expandSingleCrossAppClause(trimmed) ?: listOf(trimmed)
    }

    val out = ArrayList<String>(rawParts.size + 2)
    for (part in rawParts) {
      val normalized = normalizeSplitClause(part)
      if (normalized.isEmpty()) continue
      val expanded = expandSingleCrossAppClause(normalized)
      if (expanded != null) {
        out.addAll(expanded)
      } else {
        out.add(normalized)
      }
    }
    return if (out.isEmpty()) listOf(trimmed) else out
  }

  private fun splitOutsideQuotesOnConnectors(input: String): List<String> {
    val connectorRegex = Regex(
      "\\s+(?:aur\\s+phir|and\\s+then|uske\\s+baad|kar\\s+ke|karke|phir|then|aur|and)\\s+",
      RegexOption.IGNORE_CASE,
    )
    // Track quote spans so connectors inside "..." or '...' are never split.
    val quoteRanges = ArrayList<IntRange>()
    var quoteStart = -1
    var quoteChar = ' '
    var i = 0
    while (i < input.length) {
      val ch = input[i]
      if (ch == '\\') { i += 2; continue }
      if (quoteStart < 0 && (ch == '"' || ch == '\'' || ch == '\u201c')) {
        quoteStart = i
        quoteChar = if (ch == '\u201c') '\u201d' else ch
      } else if (quoteStart >= 0 && ch == quoteChar) {
        quoteRanges.add(quoteStart..i)
        quoteStart = -1
      }
      i++
    }

    val splitPoints = ArrayList<IntRange>()
    for (m in connectorRegex.findAll(input)) {
      val r = m.range
      if (quoteRanges.any { r.first >= it.first && r.last <= it.last }) continue
      val token = m.value.trim().lowercase().replace(Regex("\\s+"), " ")
      val leftSlice = input.substring(0, r.first).trim()
      val rightSlice = input.substring(r.last + 1).trim()
      if (leftSlice.isEmpty() || rightSlice.isEmpty()) continue
      val leftLower = leftSlice.lowercase()
      val rightLower = rightSlice.lowercase()

      // Keep "press and hold <target>" intact as a single long-press primitive.
      if (token == "and" && leftLower.endsWith("press") && rightLower.startsWith("hold")) continue

      val isKarke = token == "karke" || token == "kar ke"
      val leftHasVerb = isKarke || splitRightActionVerb.containsMatchIn(leftSlice)
      val rightHasVerb = splitRightActionVerb.containsMatchIn(rightSlice)
      if (!leftHasVerb || !rightHasVerb) continue

      // Do not split "type bread and butter" or "send message hi and take care" inside payload text
      // unless the right-hand clause explicitly starts with an action verb or cross-app "mein" clause.
      val prevCut = splitPoints.lastOrNull()?.let { it.last + 1 } ?: 0
      val immediateLeftClause = input.substring(prevCut, r.first).trim()
      if ((token == "and" || token == "aur") && literalTextTailVerb.containsMatchIn(immediateLeftClause)) {
        val rightFirstWord = rightSlice.trimStart('"', '\'').substringBefore(' ').lowercase()
        val rightStartsVerb = splitRightActionVerb.matches(rightFirstWord)
        if (!rightStartsVerb && !rightSlice.contains(" mein ", ignoreCase = true)) continue
      }

      splitPoints.add(r)
    }

    if (splitPoints.isEmpty()) return listOf(input)
    val parts = ArrayList<String>(splitPoints.size + 1)
    var cursor = 0
    for (sp in splitPoints) {
      parts.add(input.substring(cursor, sp.first).trim())
      cursor = sp.last + 1
    }
    parts.add(input.substring(cursor).trim())
    return parts.filter { it.isNotEmpty() }
  }

  private fun normalizeSplitClause(clause: String): String {
    val c = clause.trim().trim(',', ';').trim()
    if (c.isEmpty()) return ""
    // Convert Hinglish "OTP copy" / "link copy" left-hand stem of "... copy karke" into "copy <target>"
    val stemCopy = Regex("^(?:ye\\s+|is\\s+)?(.+?)\\s+copy(?:\\s+(?:karo|kar|kr))?$", RegexOption.IGNORE_CASE)
      .matchEntire(c)
    if (stemCopy != null) {
      val target = stemCopy.groupValues[1].trim()
      val pat = Scratchpad.parsePatternKeyword(target)
      return if (pat != Scratchpad.CopyPattern.ALL) {
        "copy ${pat.name.lowercase()}"
      } else if (target.lowercase() in setOf("text", "ye", "this", "all")) {
        "copy"
      } else {
        "copy $target"
      }
    }
    return c
  }

  private fun isUiFieldNoun(target: String): Boolean {
    val words = target.trim().lowercase().split(Regex("\\s+")).filter { it.isNotEmpty() }
    if (words.isEmpty()) return true
    return words.last() in uiFieldTargetWords || words.first() in setOf("this", "that", "here", "yahan", "is")
  }

  private fun expandSingleCrossAppClause(clause: String): List<String>? {
    val c = clause.trim().trimEnd('.', '!', '?').trim()
    // 1. "<App> mein/pe/par paste [karo]"
    Regex("^(.+?)\\s+(?:mein|me|pe|par)\\s+paste(?:\\s+(?:karo|kar\\s+do|kr))?$", RegexOption.IGNORE_CASE)
      .matchEntire(c)?.let { m ->
        val app = ControlService.cleanAppQuery(m.groupValues[1])
        if (app.isNotEmpty() && !isUiFieldNoun(app)) {
          return listOf("open_app $app", "paste")
        }
      }

    // 2. "paste [it/this] in/into <App>"
    Regex("^paste(?:\\s+(?:it|this|text|otp|code|link))?\\s+(?:in|into)\\s+(.+)$", RegexOption.IGNORE_CASE)
      .matchEntire(c)?.let { m ->
        val rawTarget = m.groupValues[1].trim()
        if (!rawTarget.matches(Regex("^[#\\[<]?\\d+[\\]>]?$"))) {
          val app = ControlService.cleanAppQuery(rawTarget)
          if (app.isNotEmpty() && !isUiFieldNoun(app)) {
            return listOf("open_app $app", "paste")
          }
        }
      }

    // 3. "<App> pe/par/mein bhejo / share karo" (when sharing Scratchpad/link to target app)
    Regex("^(.+?)\\s+(?:pe|par|mein)\\s+(?:bhejo|bhej\\s+do|share\\s+karo)$", RegexOption.IGNORE_CASE)
      .matchEntire(c)?.let { m ->
        val app = ControlService.cleanAppQuery(m.groupValues[1])
        if (app.isNotEmpty() && !isUiFieldNoun(app)) {
          return listOf("share $app")
        }
      }

    // 4. "<App> mein <query> search karo"
    Regex("^(.+?)\\s+(?:mein|me)\\s+(.+?)\\s+(?:search\\s+karo|khojo|dhoondo|dhoondho)$", RegexOption.IGNORE_CASE)
      .matchEntire(c)?.let { m ->
        val app = ControlService.cleanAppQuery(m.groupValues[1])
        val query = m.groupValues[2].trim()
        if (app.isNotEmpty() && query.isNotEmpty() && !isUiFieldNoun(app)) {
          return listOf("open_app $app", "search $query")
        }
      }

    // 5. "<App> mein <person ki chat kholo / pe click karo>" -> open app first, then open in-app chat
    Regex(
      "^(.+?)\\s+(?:mein|me)\\s+(.+?\\s+(?:(?:ki|ka|ke)\\s+(?:chats?|chart|conversation|messages?)\\b.*|(?:pe|par)\\s+(?:click|tap)\\s+karo|kholo))$",
      RegexOption.IGNORE_CASE,
    ).matchEntire(c)?.let { m ->
      val app = ControlService.cleanAppQuery(m.groupValues[1])
      val subCmd = m.groupValues[2].trim()
      if (app.isNotEmpty() && subCmd.isNotEmpty() && !isUiFieldNoun(app)) {
        return listOf("open_app $app", subCmd)
      }
    }

    return null
  }

  fun isChainWindowOpen(): Boolean {
    val now = SystemClock.elapsedRealtime()
    return VoiceBus.busy || queuedCount() > 0 || now <= chainUntilElapsed
  }

  fun chainRemainingMs(): Long {
    val now = SystemClock.elapsedRealtime()
    return (chainUntilElapsed - now).coerceAtLeast(0L)
  }

  fun queuedCount(): Int = queueState.size()

  fun openChainWindow(justWoke: Boolean = false) {
    val now = SystemClock.elapsedRealtime()
    chainUntilElapsed = now + CHAIN_WINDOW_MS
    if (justWoke) justWokeUntilElapsed = now + JUST_WOKE_MS
    VoiceBus.notifyChanged()
  }

  fun closeChainWindow() {
    chainUntilElapsed = 0L
    justWokeUntilElapsed = 0L
    VoiceBus.notifyChanged()
  }

  fun drainBufferedLogs(): List<String> = synchronized(lock) { recentLogs.toList() }

  private fun emitLog(line: String) {
    Log.i(TAG, line)
    synchronized(lock) {
      recentLogs.addLast(line)
      while (recentLogs.size > MAX_LOG_HISTORY) recentLogs.removeFirst()
    }
    uiLogger?.invoke(line)
    serviceLogger?.invoke(line)
  }

  /** Fast Decider "for me?": classify ambient recognizer candidates under wake-word + chain rules. */
  fun routeSpokenCandidates(context: Context, candidates: List<String>): SpokenRoute {
    val cleanCandidates = candidates.map { it.trim() }.filter { it.isNotEmpty() }
    if (cleanCandidates.isEmpty()) return SpokenRoute.Ignored("empty")

    val wakeMatched = cleanCandidates.mapNotNull { heard ->
      WakeWord.match(context, heard)?.let { heard to it }
    }.maxByOrNull { it.second.score }

    if (wakeMatched != null) {
      val (heard, hit) = wakeMatched
      val cmd = hit.command.trim()
      if (cmd.isEmpty()) {
        openChainWindow(justWoke = true)
        return SpokenRoute.WokeOnly(WakeWord.phrase(context))
      }
      openChainWindow(justWoke = false)
      val norm = normalizePhrase(cmd)
      if (norm in sleepPhrases) {
        closeChainWindow()
        stopAll("chain session ended")
        return SpokenRoute.SessionClosed
      }
      Log.i(
        TAG,
        "wake command: \"$cmd\" (score=${(hit.score * 100).toInt()}%, heard=\"$heard\")",
      )
      return SpokenRoute.Accepted(cmd, viaWakeWord = true, wakeScorePct = (hit.score * 100).toInt())
    }

    if (!isChainWindowOpen()) {
      return SpokenRoute.Ignored("no wake word (chain idle)")
    }

    val primary = cleanCandidates.first()
    val normPrimary = normalizePhrase(primary)
    if (normPrimary in sleepPhrases) {
      closeChainWindow()
      stopAll("chain session paused")
      return SpokenRoute.SessionClosed
    }

    val now = SystemClock.elapsedRealtime()
    val justWoke = now <= justWokeUntilElapsed
    val chosen = cleanCandidates.firstOrNull { cand ->
      isLikelyChainedCommand(cand, justWoke)
    } ?: return SpokenRoute.Ignored("ambient non-command during chain window")

    openChainWindow(justWoke = false)
    Log.i(TAG, "chained follow-up command: \"$chosen\" (justWoke=$justWoke)")
    return SpokenRoute.Accepted(chosen, viaWakeWord = false)
  }

  const val FAST_PARTIAL_PAUSE_MS = 180L
  const val DEFAULT_PARTIAL_PAUSE_MS = 560L
  const val PARTIAL_MATCH_MIN_SCORE = 120

  /**
   * Side-effect-free partial-speech command preview: resolves wake-word or open-chain candidate
   * without opening/closing the chain window or triggering stopAll() mid-syllable.
   */
  fun previewSpokenCommand(context: Context, candidates: List<String>): String? {
    val cleanCandidates = candidates.map { it.trim() }.filter { it.isNotEmpty() }
    if (cleanCandidates.isEmpty()) return null

    val wakeMatched = cleanCandidates.mapNotNull { heard ->
      WakeWord.match(context, heard)?.let { heard to it }
    }.maxByOrNull { it.second.score }
    if (wakeMatched != null) {
      val cmd = wakeMatched.second.command.trim()
      if (cmd.isEmpty()) return null
      val norm = normalizePhrase(cmd)
      return if (norm in sleepPhrases) null else cmd
    }

    if (!isChainWindowOpen()) return null
    val primaryNorm = normalizePhrase(cleanCandidates.first())
    if (primaryNorm in sleepPhrases) return null
    val justWoke = SystemClock.elapsedRealtime() <= justWokeUntilElapsed
    return cleanCandidates.firstOrNull { isLikelyChainedCommand(it, justWoke) }
  }

  /**
   * Shortens unchanged-partial speech silence wait from 560ms down to 180ms when a complete
   * phrase (`canEarlyDispatch`) clearly matches one visible button (score >= 120) or an L1
   * high-confidence UI-Engram Reflex route against the warm screen cache.
   */
  fun computePartialPauseMs(
    rawCommand: String,
    snapshot: SpeculativeSnapshot?,
  ): Long {
    val trimmed = rawCommand.trim()
    if (trimmed.length < 2) return DEFAULT_PARTIAL_PAUSE_MS
    val els = snapshot?.elements.orEmpty()
    val focused = snapshot?.focused
    val onHome = ControlService.isHomeLauncherPackage(snapshot?.pkg)
    val earlyOk = canEarlyDispatch(trimmed)
    if (earlyOk &&
      InstantGrammar.previewConfidenceScore(trimmed, els, focused, isOnHomeLauncher = onHome) >= PARTIAL_MATCH_MIN_SCORE
    ) {
      return FAST_PARTIAL_PAUSE_MS
    }
    val hasNonAscii = trimmed.any { it.code > 127 }
    if ((earlyOk || hasNonAscii) && snapshot != null && els.isNotEmpty() &&
      UiEngram.hasHighConfidencePartialHit(
        pkg = snapshot.pkg,
        elements = els,
        focusedField = focused,
        screenW = snapshot.screenW,
        screenH = snapshot.screenH,
        instruction = trimmed,
        precomputedScreenHash = snapshot.screenHash,
      )
    ) {
      return FAST_PARTIAL_PAUSE_MS
    }
    return DEFAULT_PARTIAL_PAUSE_MS
  }

  /** True when a partial utterance is safe for Freefall-style early pause dispatch. */
  fun canEarlyDispatch(rawCommand: String): Boolean {
    val norm = normalizePhrase(rawCommand)
    if (norm.isEmpty()) return false
    if (norm in repeatPhrases) return true
    if (norm in setOf("paste", "copy", "share", "clear")) return true
    if (AgentLoop.localCommand(rawCommand) != AgentLoop.Companion.LocalCmd.None) return true
    val words = norm.split(' ').filter { it.isNotEmpty() }
    val tail = words.lastOrNull().orEmpty()
    val incompleteTails = setOf(
      "and", "then", "aur", "phir", "karke", "mein", "pe", "par",
      "to", "on", "for", "the", "a", "an", "of", "in",
      "at", "with", "into", "from", "by", "as",
      "open", "tap", "click", "type", "send", "scroll", "swipe",
      "navigate", "search", "select", "choose", "press", "find", "look",
      "visit", "browse", "launch", "start", "go", "write", "enter", "input",
      "message", "text", "reply", "post", "turn", "enable", "disable", "toggle", "switch",
      "copy", "replace", "hold",
      "kholo", "khol", "bhejo", "bhej", "likho", "dabao",
    )
    if (tail in incompleteTails) {
      return false
    }
    return words.size >= 2 && chainCommandWord.containsMatchIn(rawCommand)
  }

  internal fun isLikelyChainedCommand(raw: String, justWoke: Boolean): Boolean {
    val t = raw.trim()
    if (t.length < 2) return false
    val norm = normalizePhrase(t)
    if (norm in repeatPhrases) return true
    if (AgentLoop.localCommand(t) != AgentLoop.Companion.LocalCmd.None) return true
    if (TaskMemory.isCorrection(t)) return true
    if (justWoke && t.any { it.isLetterOrDigit() }) return true
    return chainCommandWord.containsMatchIn(t)
  }

  fun normalizePhrase(raw: String): String =
    raw.lowercase().replace("'", "").replace(Regex("[^a-z0-9]+"), " ").trim()

  /**
   * Hard Stop:
   * 1. Clears all queued commands and increments `stopEpoch`.
   * 2. Signals active AgentLoop (`stopped = true`) and immediately cancels native GPU generation.
   * 3. Clears TaskMemory, InstantGrammar repeat state, floating status action, and VoiceService partials.
   */
  fun stopAll(reason: String = "stopped") {
    val jobToCancel: Job?
    val clearedCount: Int
    val droppedUids: List<Long>
    synchronized(lock) {
      droppedUids = queueState.snapshotItems().mapNotNull { it.stepUid.takeIf { uid -> uid > 0L } }
      val (cleared, nextEpoch) = queueState.clearForStop()
      clearedCount = cleared
      epochCounter.set(nextEpoch)
      currentLoop?.stopped = true
      currentLoop = null
      currentCommandNorm = ""
      jobToCancel = workerJob
      workerJob = null
    }
    if (droppedUids.isNotEmpty()) {
      val stopTag = when {
        reason.contains("keyboard takeover") -> "KEYBOARD_TAKEOVER"
        reason.contains("user tap takeover") -> "USER_TAP_TAKEOVER"
        else -> "STOPPED"
      }
      LifecycleFlightRecorder.markFlushedSteps(droppedUids, stopTag, "Queue cleared on $reason")
    }
    TaskMemory.clear()
    InstantGrammar.clear()
    CompanionStatus.clearAction()
    onStopFlushed?.invoke()
    ModelStore.engine?.cancelActiveTurn()
    jobToCancel?.cancel()
    VoiceBus.forceIdle()
    val detail = if (clearedCount > 0) "$reason (cleared $clearedCount queued)" else reason
    emitLog(detail)
  }

  fun submit(
    context: Context,
    rawText: String,
    fromVoice: Boolean = false,
    supersedeEarlyNorm: String = "",
    capturedEpoch: Long = -1L,
    utteranceId: Long = 0L,
  ) {
    val app = context.applicationContext
    var instruction = rawText.trim()
    if (instruction.isEmpty()) return
    val activeUttId = if (utteranceId > 0L) {
      utteranceId
    } else {
      LifecycleFlightRecorder.recordHeard(
        source = if (fromVoice) "VOICE_SUBMIT" else "TYPED_UI",
        candidates = listOf(instruction),
        chosenRaw = instruction,
        chainOpen = isChainWindowOpen(),
        chainRemainingMs = chainRemainingMs(),
        routeOutcome = "ACCEPTED",
        routeReason = if (fromVoice) "direct voice submit" else "typed/UI command",
      )
    }
    if (capturedEpoch >= 0L && capturedEpoch != epochCounter.get()) {
      Log.i(TAG, "dropped stale pre-stop utterance: \"$rawText\"")
      LifecycleFlightRecorder.recordWorkflowInterpreted(
        utteranceId = activeUttId,
        effectiveRaw = instruction,
        splitSteps = emptyList(),
        droppedOutcome = "DROPPED_STALE_EPOCH",
        droppedReason = "captured before latest stop/preempt epoch",
      )
      return
    }

    // Always allow "stop" / "cancel" / "ruko" immediately, even if model/control state is changing!
    if (AgentLoop.localCommand(instruction) == AgentLoop.Companion.LocalCmd.Stop) {
      emitLog("heard: $instruction")
      LifecycleFlightRecorder.recordWorkflowInterpreted(
        utteranceId = activeUttId,
        effectiveRaw = instruction,
        splitSteps = emptyList(),
        droppedOutcome = "STOP_ALL",
        droppedReason = "immediate hard-stop command",
      )
      stopAll("stopped")
      DiveWidgetProvider.refresh(app)
      return
    }

    val ready = ModelStore.engine != null &&
      ModelStore.loadedModel?.key == ModelStore.selectedModel(app).key
    if (!ready && !ModelStore.loading && !ModelStore.switching) {
      ModelStore.ensure(app)
    }
    if (ControlService.instance == null) {
      emitLog("heard: $instruction")
      emitLog("control off \u2014 enable accessibility first")
      LifecycleFlightRecorder.recordWorkflowInterpreted(
        utteranceId = activeUttId,
        effectiveRaw = instruction,
        splitSteps = emptyList(),
        droppedOutcome = "CONTROL_OFF",
        droppedReason = "Accessibility service not enabled",
      )
      return
    }

    val now = SystemClock.elapsedRealtime()
    var norm = normalizePhrase(instruction)
    var supersedeDetail = ""

    if (supersedeEarlyNorm.isNotEmpty()) {
      if (norm == supersedeEarlyNorm) {
        LifecycleFlightRecorder.recordWorkflowInterpreted(
          utteranceId = activeUttId,
          effectiveRaw = instruction,
          splitSteps = emptyList(),
          droppedOutcome = "ALREADY_EARLY_DISPATCHED",
          droppedReason = "final transcript matched early reflex dispatch",
        )
        return
      }
      if (norm.startsWith("$supersedeEarlyNorm ")) {
        val tailWords = norm.removePrefix(supersedeEarlyNorm).trim()
          .replace(Regex("^(?:and|then|aur|phir|karke)\\s+"), "").trim()
        if (tailWords.isEmpty()) {
          LifecycleFlightRecorder.recordWorkflowInterpreted(
            utteranceId = activeUttId,
            effectiveRaw = instruction,
            splitSteps = emptyList(),
            droppedOutcome = "ALREADY_EARLY_DISPATCHED",
            droppedReason = "no trailing continuation after early dispatch",
          )
          return
        }
        val approxCut = instruction.length - tailWords.length
        instruction = if (approxCut in 1 until instruction.length) {
          instruction.substring(approxCut).trim()
            .replace(Regex("^(?:and|then|aur|phir|karke)\\s+", RegexOption.IGNORE_CASE), "").trim()
        } else tailWords
        norm = normalizePhrase(instruction)
        if (norm.isEmpty()) return
        supersedeDetail = "continuation after early \"$supersedeEarlyNorm\""
        Log.i(TAG, "early-pass continuation chained: \"$instruction\"")
      } else if (currentCommandNorm == supersedeEarlyNorm) {
        supersedeDetail = "superseded early \"$supersedeEarlyNorm\""
        Log.i(TAG, "early-pass invalidated by full transcript: \"$instruction\"")
        var oldJob: Job? = null
        synchronized(lock) {
          queueState.removeIf { normalizePhrase(it.instruction) == supersedeEarlyNorm }
          currentLoop?.stopped = true
          oldJob = workerJob
          workerJob = null
        }
        ModelStore.engine?.cancelActiveTurn()
        oldJob?.cancel()
      }
    }

    if (fromVoice && norm == lastAcceptedCmd && now - lastAcceptedAt < DEDUP_MS) {
      Log.d(TAG, "deduped rapid duplicate voice transcript: \"$instruction\"")
      LifecycleFlightRecorder.recordWorkflowInterpreted(
        utteranceId = activeUttId,
        effectiveRaw = instruction,
        splitSteps = emptyList(),
        droppedOutcome = "DEDUPED_DUPLICATE",
        droppedReason = "duplicate voice transcript within ${now - lastAcceptedAt}ms",
      )
      return
    }
    lastAcceptedCmd = norm
    lastAcceptedAt = now

    if (fromVoice) openChainWindow(justWoke = false)

    val steps = splitCrossAppWorkflow(instruction)
    if (steps.size > 1) {
      Log.i(TAG, "split cross-app workflow into ${steps.size} steps: $steps")
    }

    val localCmd = if (steps.size == 1) AgentLoop.localCommand(steps.first()) else AgentLoop.Companion.LocalCmd.None
    val isTier0NavPreempt = localCmd == AgentLoop.Companion.LocalCmd.Home ||
      localCmd == AgentLoop.Companion.LocalCmd.Back ||
      localCmd == AgentLoop.Companion.LocalCmd.Recents
    val isExplicitCorrection = steps.size == 1 && TaskMemory.isCorrection(steps.first())
    var position = 0
    var needWorker = false
    var jobToCancel: Job? = null
    var preemptedCount = -1
    var preemptedUids: List<Long> = emptyList()

    val stepRecords = LifecycleFlightRecorder.recordWorkflowInterpreted(
      utteranceId = activeUttId,
      effectiveRaw = instruction,
      splitSteps = steps,
      enqueuedAtElapsed = now,
      supersedeInfo = supersedeDetail,
    )

    synchronized(lock) {
      val running = workerJob?.isActive == true
      // Preempt a lone running VLM task on Home/Back/Recents, but preserve FIFO order when
      // multiple chained commands are already queued ahead in a multi-step sequence.
      val preempt = isExplicitCorrection || (isTier0NavPreempt && queueState.size() == 0)
      if (preempt && running) {
        preemptedUids = queueState.snapshotItems().mapNotNull { it.stepUid.takeIf { uid -> uid > 0L } }
        val firstUid = stepRecords.firstOrNull()?.stepUid ?: 0L
        val (cleared, nextEpoch) = queueState.preemptWith(QueuedCommand(steps.first(), now, firstUid))
        epochCounter.set(nextEpoch)
        preemptedCount = cleared
        currentLoop?.stopped = true
        jobToCancel = workerJob
        workerJob = null
        position = 1
        needWorker = true
      } else {
        for (i in steps.indices) {
          val uid = stepRecords.getOrNull(i)?.stepUid ?: 0L
          position = queueState.enqueue(QueuedCommand(steps[i], now, uid))
        }
        if (!running) {
          needWorker = true
        }
      }
    }
    if (preemptedUids.isNotEmpty()) {
      LifecycleFlightRecorder.markFlushedSteps(preemptedUids, "PREEMPTED", "Preempted by \"$instruction\"")
    }

    if (jobToCancel != null) {
      ModelStore.engine?.cancelActiveTurn()
      jobToCancel.cancel()
      val detail = if (preemptedCount > 0) {
        "preempted by $instruction (cleared $preemptedCount queued)"
      } else {
        "preempted by $instruction"
      }
      emitLog(detail)
    }

    if (!needWorker && position >= 1) {
      emitLog("\u26D3 queued (#$position): ${steps.joinToString(" -> ")}")
      VoiceBus.notifyChanged()
      DiveWidgetProvider.refresh(app)
      return
    }

    synchronized(lock) {
      if (workerJob?.isActive == true) return
      val taskId = VoiceBus.beginTask()
      activeTaskId = taskId
      workerJob = scope.launch {
        drainQueue(app, taskId)
      }
    }
  }

  private suspend fun drainQueue(app: Context, taskId: Long) {
    CoreScheduler.boostCurrentThreadRealtime()
    try {
      while (true) {
        val nextItem = queueState.poll() ?: break

        val next = nextItem.instruction
        val queueWaitMs = (SystemClock.elapsedRealtime() - nextItem.enqueuedAtElapsed)
          .coerceAtLeast(0L).toDouble()

        val svc = ControlService.instance
        if (svc == null) {
          emitLog("control off \u2014 enable accessibility")
          queueState.clearForStop()
          break
        }

        val remaining = queuedCount()
        val suffix = if (remaining > 0) " (+$remaining queued)" else ""
        LifecycleFlightRecorder.beginStepExecution(nextItem.stepUid, queueWaitMs)
        emitLog("heard: $next")
        emitLog("\u25B6 $next$suffix")
        VoiceBus.notifyChanged()

        val selected = ModelStore.selectedModel(app)
        val liveEngine = ModelStore.engine?.takeIf { ModelStore.loadedModel?.key == selected.key }
        val agent = AgentLoop(
          engine = liveEngine,
          control = svc,
          log = ::emitLog,
          confirmOpen = { target ->
            emitLog("open auto-confirmed (safe): $target")
            true
          },
          engineWait = { ModelStore.awaitEngine(app, 60_000) },
          warnRisky = { _ -> RiskSound.play(app) },
          hasQueuedFollowUps = { queuedCount() > 0 },
        )
        synchronized(lock) {
          currentLoop = agent
          currentCommandNorm = normalizePhrase(next)
        }
        try {
          val outcome = agent.run(next, queueWaitMs = queueWaitMs, stepUid = nextItem.stepUid)
          if (agent.lastAnswer.isNotEmpty()) {
            emitLog("answer: ${agent.lastAnswer}")
          }
          // Flush stale downstream chain whenever a step misses or user physically takes over!
          if (!agent.stopped && (!outcome.completed || outcome.userIntervened)) {
            val pendingUids = queueState.snapshotItems().mapNotNull { it.stepUid.takeIf { uid -> uid > 0L } }
            val dropped = queueState.flushOnMissedStep(
              completed = outcome.completed && !outcome.userIntervened,
              dismissed = outcome.dismissed && !outcome.userIntervened,
            )
            if (dropped > 0) {
              LifecycleFlightRecorder.markFlushedSteps(
                pendingUids,
                "FLUSHED_AFTER_UPSTREAM_MISS",
                "Skipped because upstream step \"$next\" did not complete",
              )
              emitLog("chain halted after missed step (cleared $dropped queued)")
              VoiceBus.notifyChanged()
            }
          }
        } catch (e: CancellationException) {
          throw e
        } catch (e: Exception) {
          emitLog("failed: ${e.message}")
          LifecycleFlightRecorder.finishStep(
            stepUid = nextItem.stepUid,
            outcomeStatus = "ERROR",
            why = "Exception: ${e.message}",
          )
          val pendingUids = queueState.snapshotItems().mapNotNull { it.stepUid.takeIf { uid -> uid > 0L } }
          val dropped = queueState.flushOnMissedStep(completed = false, dismissed = false)
          if (dropped > 0) {
            LifecycleFlightRecorder.markFlushedSteps(
              pendingUids,
              "FLUSHED_AFTER_UPSTREAM_MISS",
              "Skipped after error in \"$next\"",
            )
            emitLog("chain halted after error (cleared $dropped queued)")
          }
        } finally {
          synchronized(lock) {
            if (currentLoop === agent) {
              currentLoop = null
              currentCommandNorm = ""
            }
          }
          if (chainUntilElapsed > 0L) {
            openChainWindow(justWoke = false)
          }
        }
      }
    } finally {
      synchronized(lock) {
        if (activeTaskId == taskId) {
          workerJob = null
          currentLoop = null
          currentCommandNorm = ""
        }
      }
      VoiceBus.endTask(taskId)
      DiveWidgetProvider.refresh(app)
      if (chainUntilElapsed > 0L) {
        openChainWindow(justWoke = false)
      }
    }
  }
}
