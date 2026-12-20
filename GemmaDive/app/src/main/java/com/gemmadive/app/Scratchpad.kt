package com.gemmadive.app

import android.os.SystemClock

/**
 * 120-second volatile RAM Scratchpad + Smart Pattern Extractor:
 * - Holds copied text strictly in process RAM for 120 seconds (never persisted to disk or `ui_engram.bin`).
 * - Bypasses Android 10+ background clipboard read restrictions during cross-app `copy -> open_app -> paste` chains.
 * - Extracts OTP codes (4-8 digits), phone numbers, URLs/links, and email addresses directly from
 *   ObservedTree elements without long-pressing pixels or dragging selection handles.
 */
object Scratchpad {
  const val TTL_MS = 120_000L

  enum class CopyPattern {
    ALL,
    OTP,
    PHONE,
    LINK,
    EMAIL,
  }

  internal var clockMs: () -> Long = { SystemClock.elapsedRealtime() }

  private val lock = Any()
  @Volatile private var lastText: String = ""
  @Volatile private var lastPattern: CopyPattern = CopyPattern.ALL
  @Volatile private var copiedAtMs: Long = -1_000_000L

  private val otpContextWord = Regex(
    "\\b(?:otp|code|verification|verify|passcode|pin|auth|security|one[-\\s]?time|kode)\\b",
    RegexOption.IGNORE_CASE,
  )
  private val otpCandidateRegex = Regex("(?<![\\d:+/-])(\\d{4,8})(?![\\d:%/-])")
  private val clockLikeRegex = Regex("^\\d{1,2}:\\d{2}(?:\\s*[ap]m)?$", RegexOption.IGNORE_CASE)
  private val emailRegex = Regex("[A-Za-z0-9._%+\\-]+@[A-Za-z0-9.\\-]+\\.[A-Za-z]{2,}")
  private val urlRegex = Regex(
    "(?:https?://[^\\s\"'<>]+|www\\.[^\\s\"'<>]+|\\b[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\\.(?:com|org|net|edu|gov|io|co|in|au|uk|dev|app|ai|me|info|biz))+\\b(?:/[^\\s\"'<>]*)?)",
    RegexOption.IGNORE_CASE,
  )
  private val phoneRegex = Regex("(?:\\+\\d{1,3}[\\s.-]?)?(?:\\(?\\d{2,5}\\)?[\\s.-]?){2,4}\\d{2,5}")
  private val passwordHintRegex = Regex("\\b(?:password|passphrase|secret\\s*key)\\b", RegexOption.IGNORE_CASE)

  fun write(
    text: String,
    pattern: CopyPattern = CopyPattern.ALL,
    nowMs: Long = clockMs(),
  ): Boolean {
    val clean = text.trim()
    if (clean.isEmpty()) return false
    synchronized(lock) {
      lastText = clean
      lastPattern = pattern
      copiedAtMs = nowMs
    }
    return true
  }

  fun readIfFresh(nowMs: Long = clockMs()): String? = synchronized(lock) {
    if (lastText.isEmpty()) return null
    val age = nowMs - copiedAtMs
    if (age < 0L || age > TTL_MS) {
      lastText = ""
      copiedAtMs = -1_000_000L
      return null
    }
    lastText
  }

  fun clear() {
    synchronized(lock) {
      lastText = ""
      lastPattern = CopyPattern.ALL
      copiedAtMs = -1_000_000L
    }
  }

  fun parsePatternKeyword(raw: String): CopyPattern {
    val lower = raw.trim().lowercase()
    return when {
      lower in setOf("otp", "code", "verification code", "security code", "pin", "2fa") -> CopyPattern.OTP
      lower in setOf("phone", "phone number", "mobile", "mobile number", "number", "contact number") -> CopyPattern.PHONE
      lower in setOf("link", "url", "website", "web link", "address") -> CopyPattern.LINK
      lower in setOf("email", "email address", "mail", "e-mail") -> CopyPattern.EMAIL
      else -> CopyPattern.ALL
    }
  }

  private fun isLikelySensitiveElement(el: DiveElement): Boolean {
    if (!el.editable) return false
    val combined = "${el.label} ${el.identifier}"
    return passwordHintRegex.containsMatchIn(combined)
  }

  /**
   * Extract text directly from `elements` (or specific 1-based element `targetIndex`)
   * without touching password fields.
   */
  fun extractFromElements(
    pattern: CopyPattern,
    elements: List<DiveElement>,
    focusedField: DiveElement? = null,
    targetIndex: Int? = null,
  ): String? {
    if (targetIndex != null) {
      val el = elements.firstOrNull { it.index == targetIndex } ?: return null
      if (isLikelySensitiveElement(el)) return null
      val candidate = el.value.ifBlank { el.label }.trim()
      if (candidate.isEmpty()) return null
      return if (pattern == CopyPattern.ALL) {
        candidate
      } else {
        extractPatternFromTexts(pattern, listOf(candidate))
      }
    }

    val pool = ArrayList<String>(elements.size + 1)
    if (focusedField != null && !isLikelySensitiveElement(focusedField) && focusedField.value.isNotBlank()) {
      pool.add(focusedField.value.trim())
    }
    for (el in elements) {
      if (isLikelySensitiveElement(el)) continue
      if (el.value.isNotBlank()) pool.add(el.value.trim())
      if (el.label.isNotBlank() && !clockLikeRegex.matches(el.label.trim())) {
        pool.add(el.label.trim())
      }
    }
    if (pool.isEmpty()) return null

    if (pattern == CopyPattern.ALL) {
      // Prefer focused editable value, then URL/address bar value, then longest informative text node.
      if (focusedField != null && !isLikelySensitiveElement(focusedField) && focusedField.value.isNotBlank()) {
        return focusedField.value.trim()
      }
      elements.firstOrNull { !isLikelySensitiveElement(it) && it.value.isNotBlank() }?.let {
        return it.value.trim()
      }
      return pool.maxByOrNull { it.length }
    }

    return extractPatternFromTexts(pattern, pool)
  }

  fun extractPatternFromTexts(pattern: CopyPattern, texts: List<String>): String? {
    return when (pattern) {
      CopyPattern.OTP -> {
        var bestCode: String? = null
        var bestScore = -1
        for (text in texts) {
          val hasContext = otpContextWord.containsMatchIn(text)
          for (m in otpCandidateRegex.findAll(text)) {
            val code = m.groupValues[1]
            // Deprioritize years like 2026 unless explicitly accompanied by OTP context words.
            val looksLikeYear = code.length == 4 && (code.startsWith("19") || code.startsWith("20"))
            val score = (if (hasContext) 100 else 20) +
              (if (code.length in 5..6) 25 else 10) -
              (if (looksLikeYear && !hasContext) 30 else 0)
            if (score > bestScore) {
              bestScore = score
              bestCode = code
            }
          }
        }
        bestCode
      }
      CopyPattern.EMAIL -> {
        for (text in texts) {
          val hit = emailRegex.find(text)?.value?.trimEnd('.', ',', ';', ')')
          if (!hit.isNullOrEmpty()) return hit
        }
        null
      }
      CopyPattern.LINK -> {
        for (text in texts) {
          val hit = urlRegex.find(text)?.value?.trimEnd('.', ',', ';', ')')
          if (!hit.isNullOrEmpty()) {
            return if (hit.startsWith("http://", true) || hit.startsWith("https://", true)) {
              hit
            } else {
              "https://$hit"
            }
          }
        }
        null
      }
      CopyPattern.PHONE -> {
        for (text in texts) {
          for (m in phoneRegex.findAll(text)) {
            val raw = m.value.trim()
            val digits = raw.count { it.isDigit() }
            if (digits in 7..15) {
              return raw.replace(Regex("\\s+"), " ")
            }
          }
        }
        null
      }
      CopyPattern.ALL -> texts.firstOrNull { it.isNotBlank() }
    }
  }
}

/**
 * Issue 1 Strict 3-Level Priority Resolver ("Messages dikhao" — In-App Tab vs Standalone App):
 * 1. Current screen always wins over app launch inside any non-launcher app.
 * 2. View-here / inspect verbs ("dikhao", "dekho", "show", "check", "go to", "switch to")
 *    stay in the current app unless on the Home Screen Launcher, or the current screen has
 *    zero matching/notification controls, or the user explicitly says "app".
 * 3. Concept synonym mapping ("messages" matches "Inbox", "Chats", "Direct", viewId `dm`/`chat_tab`)
 *    applies ONLY when scoring controls on the current screen, while external app launch stays strict.
 */
object InAppTabResolver {

  private val explicitAppWordRegex = Regex("\\b(?:app|application)\\b", RegexOption.IGNORE_CASE)

  private val viewHerePrefixRegex = Regex(
    "^(?:show(?:\\s+me)?|check|view|inspect|go\\s+to|switch\\s+to|dekho|dikhao)\\s+(.+)$",
    RegexOption.IGNORE_CASE,
  )
  private val viewHereSuffixRegex = Regex(
    "^(.+?)\\s+(?:dikhao|dikha\\s+do|dekho|dekhna\\s+hai|check\\s+karo)$",
    RegexOption.IGNORE_CASE,
  )
  private val openChatWithRegex = Regex(
    "^(?:open|show|go\\s+to|tap|click|send|write|compose|kholo|khol|dikhao|bhejo)\\s+(?:(?:a|the)\\s+)?(?:chat|conversation|thread|dm|messages?|texts?)\\s+(?:with|from|of|for|by|to)\\s+(.+)$",
    RegexOption.IGNORE_CASE,
  )
  private val openNamedChatSuffixRegex = Regex(
    "^(?:open|show|go\\s+to|tap|click|kholo|khol|dikhao)\\s+(.+?)\\s+(?:chat|chats|conversation|thread|dm|dms|message|messages)$",
    RegexOption.IGNORE_CASE,
  )
  private val openInAppPrefixRegex = Regex(
    "^(?:open|kholo|khol)\\s+(.+)$",
    RegexOption.IGNORE_CASE,
  )
  private val openInAppSuffixRegex = Regex(
    "^(.+?)\\s+(?:kholo|khol|khol\\s+do|open\\s+karo|open\\s+kar\\s+do|open\\s+kr|launch\\s+karo|chalu\\s+karo)$",
    RegexOption.IGNORE_CASE,
  )

  /** Concept synonym clusters used ONLY for scoring controls inside the active foreground app. */
  private val conceptAliases: Map<String, Set<String>> = buildMap {
    fun cluster(vararg terms: String) {
      val set = terms.map { it.lowercase() }.toSet()
      for (t in set) put(t, set)
    }
    cluster(
      "messages", "message", "inbox", "chats", "chat", "direct",
      "direct messages", "dm", "dms", "messenger",
    )
    cluster("notifications", "notification", "alerts", "activity", "updates")
    cluster("calls", "call", "phone", "voice calls")
    cluster("profile", "account", "you", "me")
    cluster("search", "explore", "find", "discover")
  }

  private val conceptViewIdTokens: Map<String, Set<String>> = mapOf(
    "messages" to setOf("inbox", "message", "messages", "chat", "chats", "chat_tab", "dm", "direct", "direct_tab", "messaging"),
    "message" to setOf("inbox", "message", "messages", "chat", "chats", "chat_tab", "dm", "direct", "direct_tab", "messaging"),
    "inbox" to setOf("inbox", "message", "messages", "chat_tab", "dm", "direct"),
    "chats" to setOf("chat", "chats", "chat_tab", "conversations", "inbox", "messages"),
    "dm" to setOf("dm", "direct", "direct_tab", "inbox", "messages"),
    "notifications" to setOf("notification", "notifications", "activity", "alerts", "news_tab"),
    "calls" to setOf("call", "calls", "calls_tab", "voip"),
    "profile" to setOf("profile", "profile_tab", "account", "avatar", "me_tab"),
    "search" to setOf("search", "menuitem_search", "search_bar", "search_tab", "explore"),
  )

  private val unreadMessageBadgeRegex = Regex(
    "\\b(?:unread|new\\s+messages?|\\d+\\s+unread|\\d+\\s+new\\s+(?:messages?|chats?|dms?))\\b",
    RegexOption.IGNORE_CASE,
  )

  data class ParsedIntent(
    val targetQuery: String,
    val isViewHereVerb: Boolean,
    val isExplicitChatTarget: Boolean,
    val explicitlyMentionsApp: Boolean,
  )

  fun hasExplicitAppWord(utterance: String): Boolean =
    explicitAppWordRegex.containsMatchIn(utterance)

  fun isViewHereUtterance(utterance: String): Boolean {
    val clean = cleanUtterance(utterance)
    return viewHerePrefixRegex.matches(clean) || viewHereSuffixRegex.matches(clean)
  }

  fun parseInAppIntent(utterance: String): ParsedIntent? {
    val clean = cleanUtterance(utterance)
    if (clean.isEmpty()) return null
    val mentionsApp = hasExplicitAppWord(clean)

    if (!Regex("\\bsaying\\b", RegexOption.IGNORE_CASE).containsMatchIn(clean)) {
      openChatWithRegex.matchEntire(clean)?.let { m ->
        val target = stripUiFiller(m.groupValues[1])
        if (target.isNotEmpty() && target.split(Regex("\\s+")).size <= 4) {
          return ParsedIntent(
            targetQuery = target,
            isViewHereVerb = true,
            isExplicitChatTarget = true,
            explicitlyMentionsApp = false,
          )
        }
      }
    }

    openNamedChatSuffixRegex.matchEntire(clean)?.let { m ->
      val rawTarget = m.groupValues[1].trim()
      val target = stripUiFiller(rawTarget)
      val isGenericModifier = target.lowercase() in setOf("my", "new", "unread", "all", "direct", "text", "sms", "google", "samsung", "the", "a")
      if (target.isNotEmpty() && !isGenericModifier && !mentionsApp) {
        return ParsedIntent(
          targetQuery = target,
          isViewHereVerb = true,
          isExplicitChatTarget = true,
          explicitlyMentionsApp = false,
        )
      }
    }

    viewHerePrefixRegex.matchEntire(clean)?.let { m ->
      val raw = m.groupValues[1]
      val target = stripUiFiller(raw)
      if (target.isNotEmpty()) {
        return ParsedIntent(
          targetQuery = target,
          isViewHereVerb = true,
          isExplicitChatTarget = false,
          explicitlyMentionsApp = mentionsApp,
        )
      }
    }

    viewHereSuffixRegex.matchEntire(clean)?.let { m ->
      val raw = m.groupValues[1]
      val target = stripUiFiller(raw)
      if (target.isNotEmpty()) {
        return ParsedIntent(
          targetQuery = target,
          isViewHereVerb = true,
          isExplicitChatTarget = false,
          explicitlyMentionsApp = mentionsApp,
        )
      }
    }

    openInAppPrefixRegex.matchEntire(clean)?.let { m ->
      val raw = m.groupValues[1]
      val target = stripUiFiller(raw)
      if (target.isNotEmpty()) {
        return ParsedIntent(
          targetQuery = target,
          isViewHereVerb = false,
          isExplicitChatTarget = Regex("\\b(?:chat|conversation|thread|dm)\\b", RegexOption.IGNORE_CASE).containsMatchIn(raw),
          explicitlyMentionsApp = mentionsApp,
        )
      }
    }

    openInAppSuffixRegex.matchEntire(clean)?.let { m ->
      val raw = m.groupValues[1]
      val target = stripUiFiller(raw)
      if (target.isNotEmpty()) {
        return ParsedIntent(
          targetQuery = target,
          isViewHereVerb = false,
          isExplicitChatTarget = Regex("\\b(?:chat|conversation|thread|dm)\\b", RegexOption.IGNORE_CASE).containsMatchIn(raw),
          explicitlyMentionsApp = mentionsApp,
        )
      }
    }

    return null
  }

  /**
   * Score visible elements on the current screen against `targetQuery`, including view IDs
   * (`inbox`, `messages`, `chat_tab`, `dm`) and concept aliases (`messages` -> `Inbox`, `Chats`, `Direct`).
   */
  fun findBestInAppControl(
    targetQuery: String,
    elements: List<DiveElement>,
    foregroundAppLabel: String = "",
  ): Pair<DiveElement, Int>? {
    val q = normalize(targetQuery)
    if (q.length < 2 || elements.isEmpty()) return null
    if (q.contains('.') && !q.contains(' ')) return null // URL, not an in-app tab
    val fgNorm = normalize(foregroundAppLabel)
    val aliases = conceptAliases[q] ?: setOf(q)
    val idTokens = conceptViewIdTokens[q].orEmpty()

    val scored = elements.filter { it.enabled && (it.label.isNotBlank() || it.identifier.isNotBlank()) }
      .mapNotNull { el ->
        val full = normalize(el.label)
        val title = normalize(el.label.substringBefore(" \u00B7 "))
        val idNorm = normalizeId(el.identifier)
        // Skip non-clickable window title headers matching the foreground app's own name.
        if (!el.actionable && title == fgNorm && fgNorm.isNotEmpty()) return@mapNotNull null

        val exactDirect = title == q || full == q
        val exactAlias = !exactDirect && aliases.any { al ->
          title == al || full == al ||
            (title.startsWith("$al ") && title.split(' ').size <= 3 &&
              Regex("^${Regex.escape(al)}\\s+\\d+.*").matches(title))
        }
        val idHit = idTokens.isNotEmpty() && idTokens.any { tok ->
          idNorm == tok || idNorm.endsWith("_$tok") || idNorm.startsWith("${tok}_")
        }
        val wordPrefixHit = !exactDirect && !exactAlias && q.length >= 2 && title.startsWith("$q ")
        val prefixHit = !exactDirect && !exactAlias && !wordPrefixHit && q.length >= 3 && title.startsWith(q)
        val containsHit = !exactDirect && !exactAlias && !wordPrefixHit && !prefixHit && q.length >= 4 && full.contains(q)

        val base = when {
          exactDirect -> 130
          exactAlias && idHit -> 126
          exactAlias -> 118
          idHit && el.actionable -> 114
          wordPrefixHit -> 108
          prefixHit -> 96
          containsHit -> 74
          else -> 0
        }
        if (base == 0) null
        else {
          val actionBonus = if (el.actionable) 20 else 0
          el to (base + actionBonus)
        }
      }
      .sortedByDescending { it.second }

    val best = scored.firstOrNull() ?: return null
    val runnerUp = scored.getOrNull(1)
    if (best.second < 94) return null
    if (runnerUp != null && best.second == runnerUp.second &&
      !best.first.label.equals(runnerUp.first.label, ignoreCase = true)
    ) {
      return null
    }
    return best
  }

  /** True if the current screen shows any message/inbox control or unread message badge. */
  fun hasMessageControlsOrUnreadIndicators(elements: List<DiveElement>): Boolean {
    if (findBestInAppControl("messages", elements) != null) return true
    return elements.any { el ->
      unreadMessageBadgeRegex.containsMatchIn(el.label)
    }
  }

  /**
   * Issue 1 Rule 2: Determine whether an utterance is allowed to leave the current app
   * and launch a different installed app via PackageManager.
   */
  fun mayLaunchExternalApp(
    utterance: String,
    isOnHomeLauncher: Boolean,
    elementsOnScreen: List<DiveElement>,
    foregroundAppLabel: String = "",
  ): Boolean {
    val intent = parseInAppIntent(utterance) ?: return true
    if (intent.explicitlyMentionsApp) return true
    if (intent.isExplicitChatTarget) return false
    if (isOnHomeLauncher) return true

    // Rule 1: Current screen always wins if a matching control/tab exists right here!
    val inAppHit = findBestInAppControl(intent.targetQuery, elementsOnScreen, foregroundAppLabel)
    if (inAppHit != null && inAppHit.first.actionable) {
      return false
    }

    // Rule 2: View-here verbs ("dikhao", "dekho", "show", "check", "go to") stay in-app unless
    // on Home Launcher, or "app" was spoken, or zero matching/message controls & notifications exist.
    if (intent.isViewHereVerb) {
      val q = normalize(intent.targetQuery)
      val isMessagingConcept = q in (conceptAliases["messages"] ?: emptySet())
      return if (isMessagingConcept) {
        !hasMessageControlsOrUnreadIndicators(elementsOnScreen)
      } else {
        false
      }
    }

    return true
  }

  private fun cleanUtterance(raw: String): String {
    var clean = raw.trim().trimEnd('.', '!', '?').trim()
    clean = Regex(
      "^(?:(?:can|could|would)\\s+you\\s+(?:please\\s+)?|ek\\s+minute\\s+|please\\s+|kindly\\s+|now\\s+|just\\s+|ok\\s+|okay\\s+|ab\\s+|zara\\s+)+",
      RegexOption.IGNORE_CASE,
    ).replaceFirst(clean, "").trim()
    return clean
  }

  private fun stripUiFiller(raw: String): String {
    var s = raw.trim().trim('"', '\'', '\u201c', '\u201d')
      .replace(Regex("^(?:the|a|an|my|mere|apna)\\s+", RegexOption.IGNORE_CASE), "")
      .trim()
    val trailing = Regex(
      "\\s+(?:tab|section|screen|page|button|btn|icon|option|menu|item|row|chat|chats|conversation|message|messages|dm|dms|app|application)$",
      RegexOption.IGNORE_CASE,
    )
    var prev = -1
    while (s.length != prev && s.contains(' ')) {
      prev = s.length
      s = trailing.replaceFirst(s, "").trim()
    }
    return s
  }

  private fun normalize(raw: String): String =
    raw.lowercase()
      .replace(Regex("\\s*\\((?:on|off)\\)$"), "")
      .replace(Regex("[^\\p{L}\\p{N}]+"), " ")
      .trim()

  private fun normalizeId(raw: String): String =
    raw.lowercase().substringAfterLast('/').trim()
}
