package com.gemmadive.app

import android.os.SystemClock

/**
 * Freefall-inspired 1ms Zero-Model Instant Command Grammar + 15s Stateful Repeat +
 * Issue 1 Strict 3-Level In-App Priority + Issue 2 Atomic/Compound OS Primitives:
 * Executes deterministic spoken/typed commands in ~1ms on the CPU without calling the GPU VLM,
 * while routing through the same RiskSound safety gate.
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
    data class CopyScreen(
      val index: Int? = null,
      val pattern: Scratchpad.CopyPattern = Scratchpad.CopyPattern.ALL,
      val label: String = "copy",
    ) : InstantOp
    data class PasteClipboard(val index: Int? = null) : InstantOp
    data class ClearField(val index: Int? = null) : InstantOp
    data class ReplaceField(val text: String, val index: Int? = null) : InstantOp
    data class LongPressElement(val element: DiveElement) : InstantOp
    data class ShareContent(val targetApp: String? = null) : InstantOp
    data class CompoundSearch(val query: String) : InstantOp
    data class OpenAppDirect(val appQuery: String) : InstantOp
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
  private val compoundConnector = Regex(
    "\\s+(?:and\\s+then|aur\\s+phir|uske\\s+baad|and|then|aur|phir|karke|kar\\s+ke)\\s+",
    RegexOption.IGNORE_CASE,
  )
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

  private val copyPrefixRegex = Regex(
    "^(?:copy)\\s+(?:the\\s+|this\\s+|my\\s+)?(.+)$",
    RegexOption.IGNORE_CASE,
  )
  private val copyHinglishRegex = Regex(
    "^(?:ye\\s+|is\\s+|mera\\s+)?(.+?)\\s+copy(?:\\s+(?:karo|kar\\s+lo|kar\\s+do|kr))?$",
    RegexOption.IGNORE_CASE,
  )
  private val pasteIndexedRegex = Regex(
    "^(?:paste)(?:\\s+(?:in|into|on))?\\s+[#\\[<]?(\\d+)[\\]>]?$",
    RegexOption.IGNORE_CASE,
  )
  private val clearIndexedRegex = Regex(
    "^(?:clear|clear_text)(?:\\s+field)?\\s+[#\\[<]?(\\d+)[\\]>]?$",
    RegexOption.IGNORE_CASE,
  )
  private val replacePrefixRegex = Regex(
    "^(?:replace(?:\\s+(?:the\\s+|all\\s+)?(?:text|field|input))?\\s+with|change\\s+(?:the\\s+)?text\\s+to|replace_text|replace\\s+[#\\[<]?\\d+[\\]>]?)\\s+(.+)$",
    RegexOption.IGNORE_CASE,
  )
  private val replaceIndexedCmdRegex = Regex(
    "^(?:replace|replace_text)\\s+[#\\[<]?(\\d+)[\\]>]?\\s+(.+)$",
    RegexOption.IGNORE_CASE,
  )
  private val longPressPrefixRegex = Regex(
    "^(?:long[_\\s]+press|press\\s+and\\s+hold|hold)(?:\\s+on)?\\s+(.+)$",
    RegexOption.IGNORE_CASE,
  )
  private val longPressHinglishRegex = Regex(
    "^(.+?)\\s+(?:daba\\s+ke\\s+rakho|long\\s+press\\s+karo|hold\\s+karo)$",
    RegexOption.IGNORE_CASE,
  )
  private val shareTargetPrefixRegex = Regex(
    "^(?:share(?:\\s+(?:this|it|link|url|text))?\\s+(?:on|to|via|in|with))\\s+(.+)$",
    RegexOption.IGNORE_CASE,
  )
  private val shareTargetHinglishRegex = Regex(
    "^(.+?)\\s+(?:pe|par|mein)\\s+(?:share\\s+karo|link\\s+bhejo|ye\\s+bhejo)$",
    RegexOption.IGNORE_CASE,
  )
  private val searchPrefixRegex = Regex(
    "^(?:search(?:\\s+for)?|look\\s+up)\\s+(.+)$",
    RegexOption.IGNORE_CASE,
  )
  private val searchHinglishRegex = Regex(
    "^(.+?)\\s+(?:search\\s+karo|khojo|dhoondo|dhoondho)$",
    RegexOption.IGNORE_CASE,
  )
  private val explicitOpenAppCmdRegex = Regex(
    "^(?:open_app|openapp|launch_app|launch)\\s+(.+)$",
    RegexOption.IGNORE_CASE,
  )
  private val typeDirectRegex = Regex(
    "^(?:type|write|input)(?:\\s+(?:a\\s+|the\\s+)?(?:message|text)(?=\\s+\\S))?\\s+(.+)$",
    RegexOption.IGNORE_CASE,
  )
  private val likhoDirectRegex = Regex("^(.+?)\\s+likho$", RegexOption.IGNORE_CASE)
  private val tapPrefixRegex = Regex(
    "^(?:tap|click|press|select|choose|dabao|daba|chuno)(?:\\s+on)?\\s+(.+)$",
    RegexOption.IGNORE_CASE,
  )
  private val tapSuffixRegex = Regex(
    "^(.+?)\\s+(?:(?:pe|par|ko)\\s+)?(?:click\\s+karo|click\\s+kr|click\\s+kar\\s+do|tap\\s+karo|tap\\s+kr|tap\\s+kar\\s+do|press\\s+karo|dabao|daba\\s+do|select\\s+karo|chuno)$",
    RegexOption.IGNORE_CASE,
  )
  private val sovPossessiveUiTailRegex = Regex(
    "\\s+(?:ki|ka|ke)\\s+(?:chats?|chart|conversation|thread|dms?|messages?|texts?|button|btn|option|tab|icon|row|item)$",
    RegexOption.IGNORE_CASE,
  )
  private val articlePrefixRegex = Regex("^(?:the\\s+|a\\s+|an\\s+)", RegexOption.IGNORE_CASE)
  private val trailingControlNounRegex = Regex(
    "\\s+(?:menu|button|btn|option|tab|row|item|control|icon|link|tile|card|switch|toggle|settings|setting|entry)$",
    RegexOption.IGNORE_CASE,
  )

  /** Single-pass ASCII word normalizer (zero Regex or List<String> allocations). */
  internal fun normalizeAsciiWordsFast(raw: String): String {
    if (raw.isEmpty()) return ""
    val sb = StringBuilder(raw.length)
    var inWord = false
    for (i in raw.indices) {
      val ch = raw[i]
      if (ch == '\'') continue
      val c = if (ch in 'A'..'Z') (ch.code + 32).toChar() else ch
      if ((c in 'a'..'z') || (c in '0'..'9')) {
        sb.append(c)
        inWord = true
      } else if (inWord) {
        sb.append(' ')
        inWord = false
      }
    }
    if (sb.isNotEmpty() && sb[sb.length - 1] == ' ') sb.setLength(sb.length - 1)
    return sb.toString()
  }

  /** True when the user only asked to open the Compose screen without specifying recipient or message body. */
  fun isBareComposeUtterance(utterance: String): Boolean {
    var clean = utterance.trim().trimEnd('.', '!', '?').trim()
    clean = fillerPrefix.replaceFirst(clean, "").trim()
    if (clean.isEmpty() || compoundConnector.containsMatchIn(clean)) return false
    val norm = normalizeAsciiWordsFast(clean)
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
    isOnHomeLauncher: Boolean = false,
    foregroundAppLabel: String = "",
    isLauncherApp: (String) -> Boolean = { false },
  ): InstantOp? {
    var clean = utterance.trim().trimEnd('.', '!', '?').trim()
    clean = fillerPrefix.replaceFirst(clean, "").trim()
    if (clean.isEmpty()) return null

    val normWords = normalizeAsciiWordsFast(clean)

    // 1. Fixed whole-utterance primitives
    when (normWords) {
      "stop", "stop it", "cancel", "cancel it", "cancel that", "never mind", "nevermind", "ruko", "bas" ->
        return InstantOp.Stop
      "home", "home button", "go home", "home screen", "go to home", "go to home screen",
      "go back to home", "go back to home screen", "back to home", "back to home screen",
      "return to home", "return to home screen", "take me home", "open home", "open home screen",
      "home pe chalo", "home par jao" ->
        return InstantOp.Home
      "back", "back button", "go back", "navigate back", "press back", "press back button",
      "tap back", "tap back button", "click back", "peeche", "wapas" ->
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
      "go to bottom", "go to the bottom", "go to bottom of page", "go to bottom of the page", "go to the bottom of the page",
      "scroll bottom", "bottom of page", "bottom of the page",
      "scroll to end", "neeche tak scroll karo", "sabse neeche" ->
        return InstantOp.ScrollToEdge(toBottom = true, label = "scroll to bottom")
      "scroll to top", "scroll to the top", "scroll to the top of the page",
      "scroll to top of page", "scroll to the top of page", "scroll all the way up",
      "go to top", "go to the top", "go to top of page", "go to top of the page", "go to the top of the page",
      "scroll top", "top of page", "top of the page",
      "upar tak scroll karo", "sabse upar" ->
        return InstantOp.ScrollToEdge(toBottom = false, label = "scroll to top")
      "swipe left", "scroll right" ->
        return InstantOp.Scroll("left", 1.0f, "swipe left")
      "swipe right", "scroll left" ->
        return InstantOp.Scroll("right", 1.0f, "swipe right")
      "press enter", "hit enter", "enter", "press return", "submit" ->
        return InstantOp.PressEnter
      // Issue 2 whole-utterance atomic primitives:
      "copy", "copy text", "copy this", "copy all", "copy karo", "text copy karo", "ye copy karo" ->
        return InstantOp.CopyScreen(null, Scratchpad.CopyPattern.ALL, "copy")
      "copy otp", "copy code", "copy the otp", "copy verification code", "copy security code",
      "otp copy", "otp copy karo", "code copy karo" ->
        return InstantOp.CopyScreen(null, Scratchpad.CopyPattern.OTP, "copy otp")
      "copy link", "copy url", "copy the link", "copy website", "link copy", "link copy karo", "url copy karo" ->
        return InstantOp.CopyScreen(null, Scratchpad.CopyPattern.LINK, "copy link")
      "copy email", "copy email address", "email copy karo" ->
        return InstantOp.CopyScreen(null, Scratchpad.CopyPattern.EMAIL, "copy email")
      "copy phone", "copy phone number", "copy mobile number", "copy number",
      "number copy karo", "phone number copy karo" ->
        return InstantOp.CopyScreen(null, Scratchpad.CopyPattern.PHONE, "copy phone")
      "paste", "paste here", "paste it", "paste text", "paste karo", "yahan paste karo" ->
        return InstantOp.PasteClipboard(null)
      "clear", "clear text", "clear field", "clear input", "clear search", "clear box",
      "delete all text", "erase text", "saaf karo", "text saaf karo", "text mitao", "sab mitao" ->
        if (focusedField != null || elements.any { it.editable }) {
          return InstantOp.ClearField(null)
        }
      "share", "share this", "share link", "share url", "share karo", "link share karo" ->
        return InstantOp.ShareContent(null)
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

    // Compound instructions ("tap X and type Y") belong to CommandChainRunner / AgentLoop.
    if (compoundConnector.containsMatchIn(clean)) return null

    // 2b. Bare "compose" / "compose a new message" -> tap visible Compose FAB in 1ms and stop!
    if (bareComposePattern.matches(normWords) && elements.isNotEmpty()) {
      val composeBtn = elements.firstOrNull { el ->
        el.enabled && !el.editable && el.actionable &&
          composeControlPattern.matches(normalizeLabel(el.label.substringBefore(" \u00B7 ")))
      }
      if (composeBtn != null) return InstantOp.TapElement(composeBtn)
    }

    // 2c. Explicit `open_app <App>` / `launch <App>`
    explicitOpenAppCmdRegex.matchEntire(clean)?.let { m ->
      val appTarget = ControlService.cleanAppQuery(m.groupValues[1])
      if (appTarget.isNotEmpty()) return InstantOp.OpenAppDirect(appTarget)
    }

    // 2d. Indexed or pattern Copy / Paste / Clear / Replace / Share / LongPress / Compound Search
    pasteIndexedRegex.matchEntire(clean)?.let { m ->
      val idx = m.groupValues[1].toIntOrNull()
      if (idx != null && idx >= 1) return InstantOp.PasteClipboard(idx)
    }
    clearIndexedRegex.matchEntire(clean)?.let { m ->
      val idx = m.groupValues[1].toIntOrNull()
      if (idx != null && idx >= 1) return InstantOp.ClearField(idx)
    }
    replaceIndexedCmdRegex.matchEntire(clean)?.let { m ->
      val idx = m.groupValues[1].toIntOrNull()
      val text = m.groupValues[2].trim().trim('"', '\'', '\u201c', '\u201d')
      if (idx != null && idx >= 1 && text.isNotEmpty()) return InstantOp.ReplaceField(text, idx)
    }
    replacePrefixRegex.matchEntire(clean)?.let { m ->
      val text = m.groupValues[1].trim().trim('"', '\'', '\u201c', '\u201d')
      if (text.isNotEmpty() && (focusedField != null || elements.any { it.editable })) {
        return InstantOp.ReplaceField(text, null)
      }
    }

    val copyTargetRaw = copyPrefixRegex.matchEntire(clean)?.groupValues?.get(1)
      ?: copyHinglishRegex.matchEntire(clean)?.groupValues?.get(1)
    if (copyTargetRaw != null) {
      val trimmedTarget = copyTargetRaw.trim().trim('"', '\'', '\u201c', '\u201d')
      val asIndex = trimmedTarget.removePrefix("#").toIntOrNull()
      if (asIndex != null && asIndex >= 1) {
        return InstantOp.CopyScreen(index = asIndex, pattern = Scratchpad.CopyPattern.ALL, label = "copy #$asIndex")
      }
      val pat = Scratchpad.parsePatternKeyword(trimmedTarget)
      if (pat != Scratchpad.CopyPattern.ALL) {
        return InstantOp.CopyScreen(index = null, pattern = pat, label = "copy ${pat.name.lowercase()}")
      }
      if (trimmedTarget.lowercase() in setOf("text", "this", "all", "everything", "message")) {
        return InstantOp.CopyScreen(index = null, pattern = Scratchpad.CopyPattern.ALL, label = "copy")
      }
      matchSingleVisibleElement(trimmedTarget, elements)?.let { el ->
        return InstantOp.CopyScreen(index = el.index, pattern = Scratchpad.CopyPattern.ALL, label = "copy \"${el.label}\"")
      }
    }

    val shareAppRaw = shareTargetPrefixRegex.matchEntire(clean)?.groupValues?.get(1)
      ?: shareTargetHinglishRegex.matchEntire(clean)?.groupValues?.get(1)
    if (shareAppRaw != null) {
      val appName = ControlService.cleanAppQuery(shareAppRaw)
      if (appName.isNotEmpty()) return InstantOp.ShareContent(appName)
    }

    val longPressRaw = longPressPrefixRegex.matchEntire(clean)?.groupValues?.get(1)
      ?: longPressHinglishRegex.matchEntire(clean)?.groupValues?.get(1)
    if (longPressRaw != null && elements.isNotEmpty()) {
      val trimmedTarget = longPressRaw.trim().trim('"', '\'', '\u201c', '\u201d')
      val asIndex = trimmedTarget.removePrefix("#").toIntOrNull()
      if (asIndex != null && asIndex >= 1) {
        elements.firstOrNull { it.index == asIndex }?.let { return InstantOp.LongPressElement(it) }
      }
      matchSingleVisibleElement(trimmedTarget, elements)?.let { return InstantOp.LongPressElement(it) }
    }

    val searchQueryRaw = searchPrefixRegex.matchEntire(clean)?.groupValues?.get(1)
      ?: searchHinglishRegex.matchEntire(clean)?.groupValues?.get(1)
    if (searchQueryRaw != null) {
      val q = searchQueryRaw.trim().trim('"', '\'', '\u201c', '\u201d')
      val hasSearchUi = focusedField != null ||
        ControlService.findBestSearchControl(elements) != null ||
        InAppTabResolver.findBestInAppControl("search", elements, foregroundAppLabel) != null
      if (q.isNotEmpty() && hasSearchUi) {
        return InstantOp.CompoundSearch(q)
      }
    }

    // 3. Direct 1ms "type <text>" (or "type message <text>") when a field is focused OR a single compose box is visible
    val typeMatch = typeDirectRegex.matchEntire(clean) ?: likhoDirectRegex.matchEntire(clean)
    if (typeMatch != null) {
      val hasSingleEditableBox = focusedField != null ||
        elements.count { it.editable && it.enabled && !ControlService.isSearchOrAddressField(it) } == 1
      if (hasSingleEditableBox) {
        val payload = typeMatch.groupValues[1].trim().trim('"', '\'', '\u201c', '\u201d')
        if (payload.isNotEmpty() && !payload.equals("message", ignoreCase = true)) {
          return InstantOp.TypeDirect(payload)
        }
      }
    }

    // 4. Direct 1ms "tap <visible label>" (English prefix or Hinglish/SOV suffix) when unambiguously present on the live screen.
    val rawTapTarget = tapPrefixRegex.matchEntire(clean)?.groupValues?.get(1)
      ?: tapSuffixRegex.matchEntire(clean)?.groupValues?.get(1)?.let { sovPossessiveUiTailRegex.replaceFirst(it.trim(), "").trim() }
    if (rawTapTarget != null && elements.isNotEmpty()) {
      matchSingleVisibleElement(rawTapTarget, elements)?.let {
        return InstantOp.TapElement(it)
      }
      val skipEchoes = !rawTapTarget.trim().startsWith("ask ", ignoreCase = true) &&
        !rawTapTarget.trim().startsWith("search ", ignoreCase = true)
      InAppTabResolver.findBestInAppControl(
        targetQuery = rawTapTarget,
        elements = elements,
        foregroundAppLabel = foregroundAppLabel,
        excludeSearchEchoes = skipEchoes,
      )?.let {
        return InstantOp.TapElement(it.first)
      }
    }

    // 5. Issue 1 Strict 3-Level Priority ("Messages dikhao", "go to chats", "open bapu zimidar"):
    //    Level 1: Current screen ALWAYS wins inside any non-launcher app.
    //    Level 2: View-here verbs ("dikhao", "dekho", "show", "check", "go to") stay in-app
    //             unless on Home Launcher, or zero message controls/unread badges, or "app" spoken.
    //    Level 3: Concept synonyms ("messages" <-> "Inbox", "Chats", "Direct", viewId `dm`) apply in-app.
    val inAppIntent = InAppTabResolver.parseInAppIntent(clean)
    if (inAppIntent != null) {
      if (!isOnHomeLauncher && !inAppIntent.explicitlyMentionsApp && elements.isNotEmpty()) {
        val inAppHit = InAppTabResolver.findBestInAppControl(
          targetQuery = inAppIntent.targetQuery,
          elements = elements,
          foregroundAppLabel = foregroundAppLabel,
          excludeSearchEchoes = inAppIntent.isExplicitChatTarget,
        )
        if (inAppHit != null) {
          return InstantOp.TapElement(inAppHit.first)
        }
      }
      val canLeaveApp = InAppTabResolver.mayLaunchExternalApp(
        utterance = clean,
        isOnHomeLauncher = isOnHomeLauncher,
        elementsOnScreen = elements,
        foregroundAppLabel = foregroundAppLabel,
      )
      if (canLeaveApp && isLauncherApp(inAppIntent.targetQuery)) {
        return InstantOp.OpenAppDirect(inAppIntent.targetQuery)
      }
    }

    return null
  }

  /**
   * Zero-Regex, zero-allocation fast collapse of consecutive identical letters on an already-normalized
   * lowercase string (`"ishaan"` -> `"ishan"`). Returns `norm` unchanged (0 allocations) when no adjacent
   * duplicate letters exist.
   */
  internal fun collapseAdjacentLettersFast(norm: String): String {
    val len = norm.length
    if (len < 2) return norm
    var hasDup = false
    for (i in 1 until len) {
      val c = norm[i]
      if (c == norm[i - 1] && Character.isLetter(c)) {
        hasDup = true
        break
      }
    }
    if (!hasDup) return norm
    val sb = StringBuilder(len)
    var prev = '\u0000'
    for (i in 0 until len) {
      val c = norm[i]
      if (c == prev && Character.isLetter(c)) continue
      sb.append(c)
      prev = c
    }
    return sb.toString()
  }

  private fun isNormalizedQueryEcho(full: String): Boolean {
    if (full.length < 7) return false
    val c0 = full[0]
    if (c0 != 'a' && c0 != 's' && c0 != 'l') return false
    return full.startsWith("ask meta ai ") ||
      full.startsWith("ask ai ") ||
      full.startsWith("search for ") ||
      full.startsWith("look up ") ||
      full.startsWith("search web ")
  }

  /**
   * Satellite Principle #4 — Allocation-Free Integer Button Scoring Loop:
   * Scans `elements` in a single pass tracking `(bestEl, bestScore, runnerUpEl, runnerUpScore)`
   * without allocating intermediate `List`, `Pair`, or sorting arrays.
   */
  private fun matchSingleVisibleElement(
    rawTarget: String,
    elements: List<DiveElement>,
    minAcceptScore: Int = 92,
    minMargin: Int = 1,
  ): DiveElement? {
    var targetRaw = rawTarget.trim().trim('"', '\'', '\u201c', '\u201d')
      .replace(articlePrefixRegex, "")
      .trim()
    var prevLen = -1
    while (targetRaw.length != prevLen && targetRaw.contains(' ')) {
      prevLen = targetRaw.length
      targetRaw = trailingControlNounRegex.replaceFirst(targetRaw, "").trim()
    }
    val q = normalizeLabel(targetRaw)
    if (q.length < 2) return null
    val qCollapsed = collapseAdjacentLettersFast(q)
    val skipEchoes = !q.startsWith("ask ") && !q.startsWith("search ") && !q.startsWith("look up ")

    var bestEl: DiveElement? = null
    var bestScore = 0
    var runnerUpEl: DiveElement? = null
    var runnerUpScore = 0

    for (i in elements.indices) {
      val el = elements[i]
      if (!el.enabled || el.label.isBlank()) continue
      val rawLabel = el.label
      val full = normalizeLabel(rawLabel)
      if (skipEchoes && isNormalizedQueryEcho(full)) continue
      val sepIdx = rawLabel.indexOf(" \u00B7 ")
      val title = if (sepIdx >= 0) normalizeLabel(rawLabel.substring(0, sepIdx)) else full
      var baseScore = when {
        title == q || full == q -> 120
        q.length >= 2 && title.startsWith("$q ") -> 108
        q.length >= 3 && title.startsWith(q) -> 95
        q.length >= 4 && full.contains(q) -> 72
        else -> 0
      }
      if (baseScore == 0 && qCollapsed.length >= 4 && title.isNotEmpty() && title[0] == qCollapsed[0]) {
        val titleCollapsed = collapseAdjacentLettersFast(title)
        baseScore = when {
          titleCollapsed == qCollapsed -> 114
          titleCollapsed.startsWith("$qCollapsed ") -> 104
          else -> 0
        }
      }
      if (baseScore == 0) continue
      val score = baseScore + (if (el.actionable) 20 else 0)
      if (score > bestScore) {
        runnerUpEl = bestEl
        runnerUpScore = bestScore
        bestEl = el
        bestScore = score
      } else if (score > runnerUpScore) {
        runnerUpEl = el
        runnerUpScore = score
      }
    }

    val chosen = bestEl ?: return null
    if (bestScore < minAcceptScore) return null
    val second = runnerUpEl
    if (second != null &&
      bestScore - runnerUpScore < minMargin &&
      !chosen.label.equals(second.label, ignoreCase = true)
    ) {
      return null
    }
    return chosen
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
    isOnHomeLauncher: Boolean = false,
    foregroundAppLabel: String = "",
  ): Int {
    var clean = utterance.trim().trimEnd('.', '!', '?').trim()
    clean = fillerPrefix.replaceFirst(clean, "").trim()
    if (clean.isEmpty() || compoundConnector.containsMatchIn(clean)) return 0

    val normWords = normalizeAsciiWordsFast(clean)

    when (normWords) {
      "home", "home button", "go home", "home screen", "go to home", "go to home screen",
      "go back to home", "go back to home screen", "back to home", "back to home screen",
      "return to home", "return to home screen", "take me home", "open home", "open home screen",
      "home pe chalo", "home par jao",
      "back", "back button", "go back", "navigate back", "press back", "press back button",
      "tap back", "tap back button", "click back", "peeche", "wapas",
      "recents", "recents button", "recent apps", "open recents", "show recents",
      "click recents", "tap recents", "app switcher", "switch apps", "overview",
      "scroll down", "swipe up", "page down", "neeche scroll karo",
      "scroll up", "swipe down", "page up", "upar scroll karo",
      "scroll to bottom", "scroll to the bottom", "scroll to the bottom of the page",
      "scroll to bottom of page", "scroll to the bottom of page", "scroll all the way down",
      "go to bottom", "go to the bottom", "go to bottom of page", "go to bottom of the page", "go to the bottom of the page", "sabse neeche",
      "scroll to top", "scroll to the top", "scroll to the top of the page",
      "scroll to top of page", "scroll to the top of page", "scroll all the way up",
      "go to top", "go to the top", "go to top of page", "go to top of the page", "go to the top of the page", "sabse upar",
      "swipe left", "swipe right", "press enter", "hit enter", "press return", "submit",
      "copy otp", "copy code", "copy link", "copy url", "copy email", "copy phone number",
      "otp copy karo", "link copy karo", "paste", "paste here", "paste karo",
      "clear text", "clear field", "saaf karo", "text mitao" ->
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

    val tapMatch = tapPrefixRegex.matchEntire(clean)
    if (tapMatch != null && elements.isNotEmpty()) {
      val hit = matchSingleVisibleElement(tapMatch.groupValues[1], elements, minAcceptScore = 120, minMargin = 20)
      if (hit != null) return 140
    }

    if (!isOnHomeLauncher && elements.isNotEmpty()) {
      val inAppIntent = InAppTabResolver.parseInAppIntent(clean)
      if (inAppIntent != null && !inAppIntent.explicitlyMentionsApp) {
        val hit = InAppTabResolver.findBestInAppControl(
          targetQuery = inAppIntent.targetQuery,
          elements = elements,
          foregroundAppLabel = foregroundAppLabel,
          excludeSearchEchoes = inAppIntent.isExplicitChatTarget,
        )
        if (hit != null && hit.second >= 120) return hit.second
      }
    }

    return 0
  }

  /** Single-pass Unicode label normalizer (strips trailing `(on)`/`(off)` without Regex allocations). */
  private fun normalizeLabel(raw: String): String {
    if (raw.isEmpty()) return ""
    var end = raw.length
    while (end > 0 && raw[end - 1].isWhitespace()) end--
    if (end >= 4 && raw[end - 1] == ')') {
      if (end >= 4 && raw[end - 4] == '(' &&
        (raw[end - 3] == 'o' || raw[end - 3] == 'O') &&
        (raw[end - 2] == 'n' || raw[end - 2] == 'N')
      ) {
        end -= 4
      } else if (end >= 5 && raw[end - 5] == '(' &&
        (raw[end - 4] == 'o' || raw[end - 4] == 'O') &&
        (raw[end - 3] == 'f' || raw[end - 3] == 'F') &&
        (raw[end - 2] == 'f' || raw[end - 2] == 'F')
      ) {
        end -= 5
      }
      while (end > 0 && raw[end - 1].isWhitespace()) end--
    }
    if (end <= 0) return ""
    val sb = StringBuilder(end)
    var inToken = false
    for (i in 0 until end) {
      val ch = raw[i]
      if (Character.isLetterOrDigit(ch)) {
        sb.append(ch.lowercaseChar())
        inToken = true
      } else if (inToken) {
        sb.append(' ')
        inToken = false
      }
    }
    if (sb.isNotEmpty() && sb[sb.length - 1] == ' ') sb.setLength(sb.length - 1)
    return sb.toString()
  }
}
