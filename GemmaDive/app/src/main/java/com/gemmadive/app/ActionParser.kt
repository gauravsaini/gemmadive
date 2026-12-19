package com.gemmadive.app

/** GemmaDive action-line protocol (tolerant line-by-line parsing). */
sealed interface DiveAction {
  data class Tap(val index: Int) : DiveAction
  data class TapText(val label: String) : DiveAction
  data class TapPoint(val x: Double, val y: Double) : DiveAction
  data class Type(val text: String) : DiveAction
  data object Enter : DiveAction
  data class Swipe(val dir: String) : DiveAction
  data class ScrollToEdge(val toBottom: Boolean) : DiveAction
  data object Home : DiveAction
  data object Back : DiveAction
  data object Recents : DiveAction
  data class Open(val app: String) : DiveAction
  data class OpenApp(val app: String) : DiveAction
  data class Copy(
    val index: Int? = null,
    val pattern: Scratchpad.CopyPattern = Scratchpad.CopyPattern.ALL,
  ) : DiveAction
  data class Paste(val index: Int? = null) : DiveAction
  data class Clear(val index: Int? = null) : DiveAction
  data class ReplaceText(val index: Int? = null, val text: String) : DiveAction
  data class LongPress(val index: Int) : DiveAction
  data class Share(val targetApp: String? = null) : DiveAction
  data class SearchQuery(val query: String) : DiveAction
  data class Zoom(val index: Int? = null, val x: Double = 500.0, val y: Double = 500.0) : DiveAction
  data class Wait(val seconds: Double) : DiveAction
  data class Confirm(val what: String) : DiveAction
  data class Say(val text: String) : DiveAction
  data class Done(val summary: String) : DiveAction
}

object ActionParser {
  private val tapPoint = Regex("""^\[?\s*(?:x\s*[:=]\s*)?(-?\d+(?:\.\d+)?)\s*(?:,\s*|\s+)(?:y\s*[:=]\s*)?(-?\d+(?:\.\d+)?)\s*[\])]?\s*(?:\(.*\))?$""", RegexOption.IGNORE_CASE)
  private val num = Regex("""^[#\[<]?\s*(\d+)\s*[\]>]?\s*(?:\(.*\))?$""")
  private val replaceIndexed = Regex("""^[#\[<]?\s*(\d+)\s*[\]>]?\s+(.+)$""")

  fun parseLine(raw: String): DiveAction? {
    var line = raw.trim()
      .removePrefix("- ").removePrefix("* ").removePrefix("> ")
      .trim('`', '*', ' ')
    val dot = Regex("""^\d+[.)]\s+""").find(line)
    if (dot != null) line = line.substring(dot.value.length)
    val sp = line.indexOfFirst { it.isWhitespace() || it == ':' }
    val keyword: String
    var rest: String
    if (sp < 0) { keyword = line; rest = "" } else {
      keyword = line.substring(0, sp)
      rest = line.substring(sp).trimStart(' ', '\t', ':').trim()
      if (rest.startsWith("(") && rest.endsWith(")")) rest = rest.substring(1, rest.length - 1).trim()
    }
    if (rest.startsWith("(") && rest.endsWith(")") && keyword.lowercase() !in setOf("tap", "tap_xy")) {
      rest = rest.substring(1, rest.length - 1).trim()
    }
    return when (keyword.lowercase().replace("-", "_")) {
      "tap" -> {
        tapPoint.matchEntire(rest)?.let {
          DiveAction.TapPoint(it.groupValues[1].toDouble(), it.groupValues[2].toDouble())
        } ?: num.matchEntire(rest)?.let {
          val n = it.groupValues[1].toIntOrNull() ?: return null
          if (n < 1) null else DiveAction.Tap(n)
        }
      }
      "tap_text", "taptext", "tap_label" -> bare(rest)?.let { if (it.isEmpty()) null else DiveAction.TapText(it) }
      "tap_xy", "tapxy" -> tapPoint.matchEntire(rest)?.let {
        DiveAction.TapPoint(it.groupValues[1].toDouble(), it.groupValues[2].toDouble())
      }
      "type" -> {
        val t = unquote(rest) ?: rest.trim().trim('\u201c', '\u201d')
        if (t.isEmpty()) null else DiveAction.Type(t)
      }
      "copy" -> {
        if (rest.isEmpty() || rest.startsWith("(")) {
          DiveAction.Copy(null, Scratchpad.CopyPattern.ALL)
        } else {
          num.matchEntire(rest)?.let {
            val n = it.groupValues[1].toIntOrNull() ?: return null
            if (n < 1) null else DiveAction.Copy(index = n, pattern = Scratchpad.CopyPattern.ALL)
          } ?: run {
            val patText = (bare(rest) ?: rest).trim()
            val pat = Scratchpad.parsePatternKeyword(patText)
            DiveAction.Copy(index = null, pattern = pat)
          }
        }
      }
      "paste" -> {
        if (rest.isEmpty() || rest.startsWith("(")) {
          DiveAction.Paste(null)
        } else {
          num.matchEntire(rest)?.let {
            val n = it.groupValues[1].toIntOrNull() ?: return null
            if (n < 1) null else DiveAction.Paste(n)
          }
        }
      }
      "clear", "clear_text" -> {
        if (rest.isEmpty() || rest.startsWith("(")) {
          DiveAction.Clear(null)
        } else {
          num.matchEntire(rest)?.let {
            val n = it.groupValues[1].toIntOrNull() ?: return null
            if (n < 1) null else DiveAction.Clear(n)
          }
        }
      }
      "replace", "replace_text" -> {
        val idxMatch = replaceIndexed.matchEntire(rest)
        if (idxMatch != null) {
          val n = idxMatch.groupValues[1].toIntOrNull() ?: return null
          val payload = bare(idxMatch.groupValues[2])?.trim().orEmpty()
          if (n < 1) null else DiveAction.ReplaceText(index = n, text = payload)
        } else {
          val payload = bare(rest)?.trim().orEmpty()
          if (payload.isEmpty()) null else DiveAction.ReplaceText(index = null, text = payload)
        }
      }
      "long_press", "longpress", "hold" -> {
        num.matchEntire(rest)?.let {
          val n = it.groupValues[1].toIntOrNull() ?: return null
          if (n < 1) null else DiveAction.LongPress(n)
        }
      }
      "share" -> {
        if (rest.isEmpty() || rest.startsWith("(")) DiveAction.Share(null)
        else DiveAction.Share(bare(rest)?.trim()?.takeIf { it.isNotEmpty() })
      }
      "search" -> {
        val q = bare(rest)?.trim().orEmpty()
        if (q.isEmpty()) null else DiveAction.SearchQuery(q)
      }
      "zoom", "zoom_in", "optical_zoom" -> {
        tapPoint.matchEntire(rest)?.let {
          DiveAction.Zoom(index = null, x = it.groupValues[1].toDouble(), y = it.groupValues[2].toDouble())
        } ?: num.matchEntire(rest)?.let {
          val n = it.groupValues[1].toIntOrNull() ?: return null
          if (n < 1) null else DiveAction.Zoom(index = n)
        }
      }
      "open_app", "openapp", "launch_app" -> {
        val a = bare(rest)?.trim().orEmpty()
        if (a.isEmpty()) null else DiveAction.OpenApp(a)
      }
      "enter" -> if (rest.isEmpty() || rest.startsWith("(")) DiveAction.Enter else null
      "home" -> if (rest.isEmpty() || rest.startsWith("(")) DiveAction.Home else null
      "back" -> if (rest.isEmpty() || rest.startsWith("(")) DiveAction.Back else null
      "recents", "recent_apps", "app_switcher" ->
        if (rest.isEmpty() || rest.startsWith("(")) DiveAction.Recents else null
      "scroll_bottom", "scroll_to_bottom" ->
        if (rest.isEmpty() || rest.startsWith("(")) DiveAction.ScrollToEdge(toBottom = true) else null
      "scroll_top", "scroll_to_top" ->
        if (rest.isEmpty() || rest.startsWith("(")) DiveAction.ScrollToEdge(toBottom = false) else null
      "scroll" -> {
        val norm = rest.trim('"', '\'').lowercase().replace(Regex("\\s+"), " ")
        when {
          norm in setOf("bottom", "to bottom", "to the bottom", "end", "to end") ->
            DiveAction.ScrollToEdge(toBottom = true)
          norm in setOf("top", "to top", "to the top", "start", "to start") ->
            DiveAction.ScrollToEdge(toBottom = false)
          norm == "down" -> DiveAction.Swipe("up")
          norm == "up" -> DiveAction.Swipe("down")
          else -> null
        }
      }
      "swipe" -> {
        val w = rest.trim('"', '\'').takeWhile { it.isLetter() }.lowercase()
        if (w in setOf("up", "down", "left", "right")) DiveAction.Swipe(w) else null
      }
      "open" -> bare(rest)?.let { if (it.isEmpty()) null else DiveAction.Open(it) }
      "wait" -> {
        if (rest.isEmpty()) DiveAction.Wait(1.0)
        else Regex("""^(\d+(?:\.\d+)?)""").find(rest)?.groupValues?.get(1)?.toDoubleOrNull()?.let { DiveAction.Wait(it) }
      }
      "confirm" -> bare(rest)?.let { if (it.isEmpty()) null else DiveAction.Confirm(it) }
      "say" -> bare(rest)?.let { if (it.isEmpty()) null else DiveAction.Say(it) }
      "done" -> DiveAction.Done(bare(rest) ?: "")
      else -> null
    }
  }

  fun parseAll(text: String): List<DiveAction> =
    text.lines().mapNotNull { parseLine(it) }

  private val eagerQuotedCmd = Regex(
    """^(?:open_app|open|done|search|type|tap_text|share|confirm)\s+(?:"(?:\\.|[^"\\])+"|\u201c[^\u201d]+\u201d)""",
    RegexOption.IGNORE_CASE,
  )
  private val eagerZeroArgCmd = Regex(
    """^(?:home|back|enter|recents|scroll_bottom|scroll_top)(?:[\s.;!)]|$)""",
    RegexOption.IGNORE_CASE,
  )
  private val eagerNumericCmd = Regex(
    """^(?:tap|long_press|paste|clear|zoom)\s+[#\[<]?\d+[\]>]?[\s.;!)]""",
    RegexOption.IGNORE_CASE,
  )
  private val eagerSwipeCmd = Regex(
    """^swipe\s+(?:up|down|left|right)[\s.;!)]""",
    RegexOption.IGNORE_CASE,
  )

  /**
   * Eager streaming action parser: returns a complete `DiveAction` + consumed character count
   * as soon as a single-line command is syntactically complete — BEFORE `\n` or EOS arrives!
   * Never fires early on partial integers (e.g. `tap 1` waits for delimiter before firing).
   */
  fun tryParseCompletePrefix(rawBuffer: String): Pair<DiveAction, Int>? {
    if (rawBuffer.isEmpty()) return null
    val nl = rawBuffer.indexOf('\n')
    if (nl >= 0) {
      val line = rawBuffer.substring(0, nl).trim()
      val act = if (line.isNotEmpty()) parseLine(line) else null
      return if (act != null) act to (nl + 1) else null
    }
    val trimmedStart = rawBuffer.trimStart(' ', '\t', '-', '*', '`', '>')
    val leadingSkip = rawBuffer.length - trimmedStart.length
    if (trimmedStart.isEmpty()) return null

    // 1. Quoted actions complete the instant the closing quote arrives (e.g. open_app "Settings").
    eagerQuotedCmd.find(trimmedStart)?.let { m ->
      val act = parseLine(m.value) ?: return null
      return act to (leadingSkip + m.range.last + 1)
    }

    // 2. Numeric actions complete once a delimiter follows the number (never splits `tap 12`).
    eagerNumericCmd.find(trimmedStart)?.let { m ->
      val act = parseLine(m.value.trimEnd('.', ';', '!', ')', ' ', '\t')) ?: return null
      return act to (leadingSkip + m.range.last + 1)
    }

    // 3. Swipe actions complete once direction is followed by a delimiter.
    eagerSwipeCmd.find(trimmedStart)?.let { m ->
      val act = parseLine(m.value.trimEnd('.', ';', '!', ')', ' ', '\t')) ?: return null
      return act to (leadingSkip + m.range.last + 1)
    }

    // 4. Zero-arg actions complete once followed by whitespace/punctuation.
    if (trimmedStart.last().isWhitespace() || trimmedStart.last() in setOf('.', ';', '!', ')')) {
      eagerZeroArgCmd.find(trimmedStart)?.let { m ->
        val act = parseLine(m.value.trimEnd('.', ';', '!', ')', ' ', '\t')) ?: return null
        return act to (leadingSkip + m.range.last + 1)
      }
    }

    return null
  }

  private fun unquote(s: String): String? {
    val t = s.trim()
    if ((t.startsWith("\"") && t.endsWith("\"") && t.length >= 2) ||
      (t.startsWith("\u201c") && t.endsWith("\u201d") && t.length >= 2)) {
      return t.substring(1, t.length - 1).replace("\\\"", "\"")
    }
    val open = t.firstOrNull() ?: return null
    val close = when (open) {
      '"' -> '"'
      '\u201c' -> '\u201d'
      '\'' -> '\''
      else -> return null
    }
    var end = -1
    var i = 1
    while (i < t.length) {
      if (t[i] == '\\') { i += 2; continue }
      if (t[i] == close) end = i
      i++
    }
    if (end > 1) {
      val after = t.substring(end + 1).trim()
      if (after.isEmpty() || !after.first().isLetterOrDigit()) {
        return t.substring(1, end).replace("\\\"", "\"")
      }
    }
    return null
  }

  private fun bare(s: String): String? {
    val t = s.trim()
    if (t.isEmpty()) return ""
    return unquote(t) ?: t.trim('"', '\'', '\u201c', '\u201d')
  }
}
