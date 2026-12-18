package com.gemmadive.app

import android.os.SystemClock

/**
 * Freefall-inspired 1ms Zero-Model Instant Command Grammar + 15s Stateful Repeat:
 * Executes deterministic single-step spoken/typed commands in ~1ms on the CPU
 * without calling the GPU VLM, while routing through the same RiskSound safety gate.
 *
 * Supported zero-model commands:
 * - Navigation: "home", "back", "go back", "recents", "recent apps", "app switcher"
 * - Scroll/Swipe: "scroll down", "scroll up", "swipe left", "swipe right",
 *   "scroll to bottom", "scroll to top"
 * - Stateful repeat (within 15s): "again", "repeat", "phir se", "ek baar aur",
 *   and "a little more" / "thoda aur" (half-distance micro-scroll)
 * - Direct typing (when editable focused): "type <text>", "write <text>"
 * - Direct submit: "press enter", "hit enter", "submit"
 * - Direct visible-label tap: "tap <label>", "click <label>", "press <label>", "select <label>"
 *   (only when single-clause and unambiguously matched on the live Accessibility tree)
 */
object InstantGrammar {
  private const val REPEAT_WINDOW_MS = 15_000L

  sealed interface InstantOp {
    data object Stop : InstantOp
    data object Home : InstantOp
    data object Back : InstantOp
    data object Recents : InstantOp
    data class Scroll(val swipeDir: String, val fraction: Float = 1.0f, val label: String) : InstantOp
    data class ScrollToEdge(val toBottom: Boolean, val label: String) : InstantOp
    data class TypeDirect(val text: String) : InstantOp
    data object PressEnter : InstantOp
    data class TapElement(val element: DiveElement) : InstantOp
  }

  private data class LastRepeatable(
    val op: InstantOp,
    val atElapsed: Long,
  )

  @Volatile private var lastRepeatable: LastRepeatable? = null
  internal var clockMs: () -> Long = { SystemClock.elapsedRealtime() }

  private val fillerPrefix = Regex(
    "^(?:(?:can|could|would)\\s+you\\s+(?:please\\s+)?|ek\\s+minute\\s+|please\\s+|kindly\\s+|now\\s+|just\\s+|ok\\s+|okay\\s+|ab\\s+|zara\\s+)+",
    RegexOption.IGNORE_CASE,
  )
  private val compoundConnector = Regex("\\s+(?:and|then|aur|phir)\\s+", RegexOption.IGNORE_CASE)
  private val bareComposePattern = Regex(
    "^(?:compose(?:\\s+(?:a|an))?(?:\\s+new)?(?:\\s+(?:message|msg|text|sms|chat|email|mail))?|" +
      "(?:write|create|start|open)(?:\\s+(?:a|an))?\\s+new\\s+(?:message|msg|text|sms|chat|email|mail)|" +
      "start\\s+(?:a\\s+)?chat|new\\s+(?:message|msg|chat|email|mail)|naya\\s+message)$",
    RegexOption.IGNORE_CASE,
  )
  private val composeControlPattern = Regex(
    "^(?:compose\\b.*|start\\s+chat\\b.*|new\\s+(?:message|chat|conversation|email|mail)\\b.*|create\\s+message\\b.*)$",
    RegexOption.IGNORE_CASE,
  )

  /** True when the user only asked to open the Compose screen without specifying recipient or message body. */
  fun isBareComposeUtterance(utterance: String): Boolean {
    var clean = utterance.trim().trimEnd('.', '!', '?').trim()
    clean = fillerPrefix.replaceFirst(clean, "").trim()
    if (clean.isEmpty() || compoundConnector.containsMatchIn(clean)) return false
    val norm = clean.lowercase()
      .replace("'", "")
      .split(Regex("[^a-z0-9]+"))
      .filter { it.isNotEmpty() }
      .joinToString(" ")
    return bareComposePattern.matches(norm)
  }

  fun clear() {
    lastRepeatable = null
  }

  fun recordExecuted(op: InstantOp) {
    when (op) {
      is InstantOp.Scroll,
      is InstantOp.ScrollToEdge,
      is InstantOp.Back,
      is InstantOp.Recents,
      is InstantOp.TapElement,
      is InstantOp.PressEnter -> {
        lastRepeatable = LastRepeatable(op, clockMs())
      }
      else -> {}
    }
  }

  fun recordScroll(swipeDir: String, fraction: Float = 1.0f) {
    lastRepeatable = LastRepeatable(
      InstantOp.Scroll(swipeDir, fraction, "swipe $swipeDir"),
      clockMs(),
    )
  }

  fun match(
    utterance: String,
    elements: List<DiveElement>,
    focusedField: DiveElement?,
  ): InstantOp? {
    var clean = utterance.trim().trimEnd('.', '!', '?').trim()
    clean = fillerPrefix.replaceFirst(clean, "").trim()
    if (clean.isEmpty()) return null

    val normWords = clean.lowercase()
      .replace("'", "")
      .split(Regex("[^a-z0-9]+"))
      .filter { it.isNotEmpty() }
      .joinToString(" ")

    // 1. Fixed whole-utterance primitives
    when (normWords) {
      "stop", "stop it", "cancel", "cancel it", "cancel that", "never mind", "nevermind", "ruko", "bas" ->
        return InstantOp.Stop
      "home", "home button", "go home", "home screen", "go to home", "go to home screen" ->
        return InstantOp.Home
      "back", "back button", "go back", "navigate back", "peeche", "wapas" ->
        return InstantOp.Back
      "recents", "recents button", "recent", "recent apps", "open recents", "show recents",
      "click recents", "tap recents", "app switcher", "switch apps", "overview" ->
        return InstantOp.Recents
      // Note: "scroll down" reveals lower content -> finger swipes UP on touchscreens.
      "scroll down", "swipe up", "page down", "neeche scroll karo", "neeche" ->
        return InstantOp.Scroll("up", 1.0f, "scroll down")
      "scroll up", "swipe down", "page up", "upar scroll karo", "upar" ->
        return InstantOp.Scroll("down", 1.0f, "scroll up")
      "scroll to bottom", "scroll to the bottom", "scroll to the bottom of the page",
      "scroll to bottom of page", "scroll to the bottom of page", "scroll all the way down",
      "go to bottom", "go to the bottom", "go to the bottom of the page",
      "scroll bottom", "bottom of page", "bottom of the page",
      "scroll to end", "neeche tak scroll karo", "sabse neeche" ->
        return InstantOp.ScrollToEdge(toBottom = true, label = "scroll to bottom")
      "scroll to top", "scroll to the top", "scroll to the top of the page",
      "scroll to top of page", "scroll to the top of page", "scroll all the way up",
      "go to top", "go to the top", "go to the top of the page",
      "scroll top", "top of page", "top of the page",
      "upar tak scroll karo", "sabse upar" ->
        return InstantOp.ScrollToEdge(toBottom = false, label = "scroll to top")
      "swipe left", "scroll right" ->
        return InstantOp.Scroll("left", 1.0f, "swipe left")
      "swipe right", "scroll left" ->
        return InstantOp.Scroll("right", 1.0f, "swipe right")
      "press enter", "hit enter", "enter", "press return", "submit" ->
        return InstantOp.PressEnter
    }

    // 2. Freefall stateful 15s repeat: "again" / "a little more"
    if (normWords in setOf("again", "do it again", "repeat", "one more time", "phir se", "ek baar aur")) {
      val prev = lastRepeatable
      if (prev != null && clockMs() - prev.atElapsed <= REPEAT_WINDOW_MS) {
        return when (val op = prev.op) {
          is InstantOp.Scroll -> op.copy(fraction = 1.0f, label = "${op.label} (again)")
          else -> op
        }
      }
    }
    if (normWords in setOf("a little more", "little more", "bit more", "a bit more", "thoda aur", "aur neeche")) {
      val prev = lastRepeatable
      if (prev != null && clockMs() - prev.atElapsed <= REPEAT_WINDOW_MS) {
        when (val op = prev.op) {
          is InstantOp.Scroll -> return op.copy(fraction = 0.45f, label = "${op.label} (a little more)")
          is InstantOp.ScrollToEdge -> {
            val dir = if (op.toBottom) "up" else "down"
            return InstantOp.Scroll(dir, 0.45f, "${op.label} (a little more)")
          }
          else -> {}
        }
      }
      if (normWords == "aur neeche") {
        return InstantOp.Scroll("up", 0.45f, "scroll down (a little more)")
      }
    }

    // Compound instructions ("tap X and type Y") belong to AgentLoop / UI-Engram.
    if (compoundConnector.containsMatchIn(clean)) return null

    // 2b. Bare "compose" / "compose a new message" -> tap visible Compose FAB in 1ms and stop!
    if (bareComposePattern.matches(normWords) && elements.isNotEmpty()) {
      val composeBtn = elements.firstOrNull { el ->
        el.enabled && !el.editable && el.actionable &&
          composeControlPattern.matches(normalizeLabel(el.label.substringBefore(" \u00B7 ")))
      }
      if (composeBtn != null) return InstantOp.TapElement(composeBtn)
    }

    // 3. Direct 1ms "type <text>" (or "type message <text>") when a field is already focused on screen
    val typeMatch = Regex(
      "^(?:type|write|input)(?:\\s+(?:a\\s+|the\\s+)?(?:message|text)(?=\\s+\\S))?\\s+(.+)$",
      RegexOption.IGNORE_CASE,
    ).matchEntire(clean)
    if (typeMatch != null && focusedField != null) {
      val payload = typeMatch.groupValues[1].trim().trim('"', '\'', '\u201c', '\u201d')
      if (payload.isNotEmpty() && !payload.equals("message", ignoreCase = true)) {
        return InstantOp.TypeDirect(payload)
      }
    }

    // 4. Direct 1ms "tap <visible label>" when unambiguously present on the live screen.
    // Strip leading articles/verbs (including Hinglish) and trailing UI filler nouns
    // so phrases like "choose Connections menu item" or "dabao Connections row" hit Tier 0.
    val tapMatch = Regex("^(?:tap|click|press|select|choose|dabao|daba|chuno)(?:\\s+on)?\\s+(.+)$", RegexOption.IGNORE_CASE)
      .matchEntire(clean)
    if (tapMatch != null && elements.isNotEmpty()) {
      var targetRaw = tapMatch.groupValues[1].trim().trim('"', '\'', '\u201c', '\u201d')
        .replace(Regex("^(?:the\\s+|a\\s+|an\\s+)", RegexOption.IGNORE_CASE), "")
        .trim()
      // Repeatedly strip trailing filler nouns ("menu item", "settings option", "row", "button", "tab")
      val trailingFiller = Regex(
        "\\s+(?:menu|button|btn|option|tab|row|item|control|icon|link|tile|card|switch|toggle|settings|setting|entry)$",
        RegexOption.IGNORE_CASE,
      )
      var prevLen = -1
      while (targetRaw.length != prevLen && targetRaw.contains(' ')) {
        prevLen = targetRaw.length
        targetRaw = trailingFiller.replaceFirst(targetRaw, "").trim()
      }
      val q = normalizeLabel(targetRaw)
      if (q.length >= 2) {
        val scored = elements.filter { it.enabled && it.label.isNotBlank() }.mapNotNull { el ->
          val full = normalizeLabel(el.label)
          val title = normalizeLabel(el.label.substringBefore(" \u00B7 "))
          val baseScore = when {
            title == q || full == q -> 120
            title.startsWith(q) && q.length >= 3 -> 95
            full.contains(q) && q.length >= 4 -> 72
            else -> 0
          }
          if (baseScore == 0) null
          else el to (baseScore + if (el.actionable) 20 else 0)
        }.sortedByDescending { it.second }

        val best = scored.firstOrNull()
        val runnerUp = scored.getOrNull(1)
        if (best != null && best.second >= 92 &&
          (runnerUp == null || best.second > runnerUp.second ||
            best.first.label.equals(runnerUp.first.label, true))
        ) {
          return InstantOp.TapElement(best.first)
        }
      }
    }

    return null
  }

  /**
   * Read-only partial-speech confidence probe (0 = ambiguous/miss, >= 120 = single clear button or
   * deterministic Tier 0 primitive). Used by `VoiceService.onPartialResults` to shorten the
   * unchanged-partial silence wait from 560ms down to 180ms without mutating repeat state.
   */
  fun previewConfidenceScore(
    utterance: String,
    elements: List<DiveElement>,
    focusedField: DiveElement?,
  ): Int {
    var clean = utterance.trim().trimEnd('.', '!', '?').trim()
    clean = fillerPrefix.replaceFirst(clean, "").trim()
    if (clean.isEmpty() || compoundConnector.containsMatchIn(clean)) return 0

    val normWords = clean.lowercase()
      .replace("'", "")
      .split(Regex("[^a-z0-9]+"))
      .filter { it.isNotEmpty() }
      .joinToString(" ")

    when (normWords) {
      "home", "home button", "go home", "home screen", "go to home", "go to home screen",
      "back", "back button", "go back", "navigate back", "peeche", "wapas",
      "recents", "recents button", "recent apps", "open recents", "show recents",
      "click recents", "tap recents", "app switcher", "switch apps", "overview",
      "scroll down", "swipe up", "page down", "neeche scroll karo",
      "scroll up", "swipe down", "page up", "upar scroll karo",
      "scroll to bottom", "scroll to the bottom", "scroll to the bottom of the page",
      "scroll to bottom of page", "scroll to the bottom of page", "scroll all the way down",
      "go to bottom", "go to the bottom", "go to the bottom of the page", "sabse neeche",
      "scroll to top", "scroll to the top", "scroll to the top of the page",
      "scroll to top of page", "scroll to the top of page", "scroll all the way up",
      "go to top", "go to the top", "go to the top of the page", "sabse upar",
      "swipe left", "swipe right", "press enter", "hit enter", "press return", "submit" ->
        return 140
    }

    if (normWords in setOf("again", "do it again", "repeat", "one more time", "phir se", "ek baar aur",
        "a little more", "little more", "bit more", "a bit more", "thoda aur", "aur neeche")
    ) {
      val prev = lastRepeatable
      if (prev != null && clockMs() - prev.atElapsed <= REPEAT_WINDOW_MS) return 135
    }

    if (bareComposePattern.matches(normWords) && elements.isNotEmpty()) {
      val hasCompose = elements.any { el ->
        el.enabled && !el.editable && el.actionable &&
          composeControlPattern.matches(normalizeLabel(el.label.substringBefore(" \u00B7 ")))
      }
      if (hasCompose) return 140
    }

    val tapMatch = Regex("^(?:tap|click|press|select|choose|dabao|daba|chuno)(?:\\s+on)?\\s+(.+)$", RegexOption.IGNORE_CASE)
      .matchEntire(clean)
    if (tapMatch != null && elements.isNotEmpty()) {
      var targetRaw = tapMatch.groupValues[1].trim().trim('"', '\'', '\u201c', '\u201d')
        .replace(Regex("^(?:the\\s+|a\\s+|an\\s+)", RegexOption.IGNORE_CASE), "")
        .trim()
      val trailingFiller = Regex(
        "\\s+(?:menu|button|btn|option|tab|row|item|control|icon|link|tile|card|switch|toggle|settings|setting|entry)$",
        RegexOption.IGNORE_CASE,
      )
      var prevLen = -1
      while (targetRaw.length != prevLen && targetRaw.contains(' ')) {
        prevLen = targetRaw.length
        targetRaw = trailingFiller.replaceFirst(targetRaw, "").trim()
      }
      val q = normalizeLabel(targetRaw)
      if (q.length >= 2) {
        val scored = elements.filter { it.enabled && it.label.isNotBlank() }.mapNotNull { el ->
          val full = normalizeLabel(el.label)
          val title = normalizeLabel(el.label.substringBefore(" \u00B7 "))
          val baseScore = when {
            title == q || full == q -> 120
            title.startsWith(q) && q.length >= 3 -> 95
            full.contains(q) && q.length >= 4 -> 72
            else -> 0
          }
          if (baseScore == 0) null
          else el to (baseScore + if (el.actionable) 20 else 0)
        }.sortedByDescending { it.second }

        val best = scored.firstOrNull()
        val runnerUp = scored.getOrNull(1)
        if (best != null && best.second >= 120 &&
          (runnerUp == null || best.second - runnerUp.second >= 20 ||
            best.first.label.equals(runnerUp.first.label, true))
        ) {
          return best.second
        }
      }
    }

    return 0
  }

  private fun normalizeLabel(raw: String): String =
    raw.lowercase()
      .replace(Regex("\\s*\\((?:on|off)\\)$"), "")
      .replace(Regex("[^\\p{L}\\p{N}]+"), " ")
      .trim()
}
