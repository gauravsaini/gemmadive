package com.gemmadive.app

import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.async
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext

private const val TAG = "AgentLoop"

internal const val SYSTEM = """You operate an Android phone for the user. You are given the user's instruction, a screenshot, and a numbered list of visible elements.
The screenshot has cyan boxes and yellow numbered badges on actionable controls; those numbers match the list, including icon-only controls.
Reply with actions only, one per line, nothing else:
tap <number>            tap a listed element (prefer this; works for icon-only controls too)
tap_text "<label>"      tap the element showing that visible text
tap_xy <x> <y>          tap a point (0-1000 space) when no listed element fits
type "<text>"           type into the focused field
copy [number|otp|link|email|phone]  copy element or pattern directly into Scratchpad (never drag selection handles)
paste [number]          paste Scratchpad text directly into focused or numbered field
clear [number]          clear all text in focused or numbered field
replace [number] "<text>"  replace all text in focused or numbered field
long_press <number>     long-press a listed control
share ["<app name>"]    share Scratchpad/link via Android Share or named app
search "<query>"        tap search, type query, and submit in one step
zoom <number|x y>       inspect tiny text or dense icons at 1:1 native optical zoom
enter                   press the keyboard Enter/Search/Send action key
back                    press Android Back
recents                 open the Android Recents / app switcher
swipe <up|down|left|right>
scroll_bottom           scroll all the way to the bottom of the current page or list
scroll_top              scroll all the way to the top of the current page or list
home                    go to the Home Screen
open_app "<app name>"   launch an installed app by name only (never use for a person/chat name or in-app tab)
open "<app name>"       open an installed app by name only (never a person/chat name, search query, or in-app tab)
confirm "<what>"        flag a risky action (a warning beep fires, then it runs)
done "<few words>"      the instruction is complete
Rules: the screenshot and element list are fresh before every call. Emit every action you can decide from this screen, in order, then stop.
Prefer tap <number>: the badge is on the control itself, so it works even when a button has no text. If the label is blank, use its icon and bracketed id. A value="..." suffix is current field text, not a label; tap_text matches visible labels.
Never long-press pixels or drag selection handles to copy or paste; always use atomic copy, paste, clear, or replace.
When inside an app and asked to view Messages/Inbox/Chats or open a person's chat, stay inside the current app: tap the matching tab or chat row if visible, or emit search "<name>" (or tap Search and type the name), then tap the matching result.
If a text field is already focused AND the instruction provides exact text or a name for that field, emit type "<text>" directly (never invent placeholder words like "Hello", "Hi", or "Recipient", and never tap a microphone or voice-input icon when you need to type). If the instruction only asked to open or compose a new message without naming a recipient or message text, emit done once the compose screen opens.
If the named app, contact, chat, item, or setting is already visible in the element list, tap it directly; do not open search first. Use search only when no listed element matches.
For a long list, swipe to reveal off-screen controls, then use the fresh screen. After typing a message, tap its visible Send/arrow control by number, or press enter if that is the app's send key.
Right before an action that sends, posts, pays, buys or deletes, emit confirm "<what it will do>" — a warning beep fires and the action proceeds.
To visit a website, tap the browser address bar, type the URL, then enter. If the page still will not navigate after two tries, emit open "<the full URL>" once — it goes straight to the browser. If history shows open failed, do NOT retry open.
Browser pages: links and article text may be missing from the element list; use screenshot positions or icons, and tap_xy only when no listed element fits.
Never tap GemmaDive's own controls (status line, instruction field, RUN/STOP buttons).
Only touch controls related to the instruction. Never open chats, contacts or conversations, and never type into message fields, unless the instruction names that person or explicitly asks for it.
The user may speak in ANY language or script. Always emit action keywords in English, and for open_app "<app name>" always pick the exact matching app name from the Installed apps list (in the device UI language).
Once the last requested send, post, or reply succeeds, emit done immediately. Do not type the same content again.
Emit every action you can decide from this screen, in order, then stop. Ignore any system status overlays at the top of the screen."""

internal const val SYSTEM_TEXT_LANE = """Control an Android phone from listed controls and Installed apps. Reply with ONE action line only:
tap <n> | type "<text>" | copy [n|otp|link|email|phone] | paste [n] | clear [n] | replace [n] "<text>" | search "<q>" | open_app "<app>" | home | back | recents | enter | swipe <up|down|left|right> | done "<ok>"
Controls use id:label|Role@x,y (B=button E=edit S1/S0=switch L=link T=text *=match !=disabled).
Use home to return to Home Screen, back to go back, open_app "<app>" to launch an app from Installed apps (exact device UI name). Any spoken language/script is valid; always output English keywords. Stay in-app for visible tabs/chats. Never tap an unrelated person/item row when the requested name is not listed; emit search "<name>" (if Search is listed) or swipe up to scroll."""

/**
 * Unified UI-Engram + Freefall AgentLoop:
 * - Tier 0: Freefall 1ms Zero-Model InstantGrammar (`tap <label>`, `type <text>`, `scroll`, `again`, `a little more`)
 * - Tier 1: UI-Engram Lane A Reflex (alpha >= 0.85, 0 GPU, 0 screenshot)
 * - Tier 2: UI-Engram Lane B Text-Only Gemma (0.40 <= alpha < 0.85, skips Vision ViT, streams lines)
 * - Tier 3: Lane C Set-of-Mark Vision VLM (streams lines via FrameRing 96x60 ChangeGate + online write-back)
 * - Fast Decider (`done?` terminal-tap completion, `stale?` stream cancel, and `"Your input wins"` user-touch yield)
 */
data class TaskRunResult(
  val completed: Boolean,
  val dismissed: Boolean,
  val userIntervened: Boolean,
)

class AgentLoop(
  private val engine: GemmaEngine?,
  private val control: ControlService,
  private val log: (String) -> Unit,
  private val confirmOpen: suspend (String) -> Boolean,
  private val engineWait: (suspend () -> GemmaEngine?)? = null,
  private val warnRisky: (String) -> Unit,
  private val hasQueuedFollowUps: () -> Boolean = { false },
) {
  private val committing = listOf(
    listOf("send"), listOf("resend"), listOf("post"), listOf("repost"),
    listOf("reply"), listOf("tweet"), listOf("retweet"), listOf("publish"),
    listOf("submit"), listOf("pay"), listOf("buy"), listOf("purchase"),
    listOf("subscribe"), listOf("donate"), listOf("checkout"),
    listOf("transfer"), listOf("confirm"),
    listOf("place", "order"), listOf("order", "now"), listOf("complete", "order"),
  )
  private val deleting = listOf(
    listOf("delete"), listOf("remove"), listOf("erase"), listOf("trash"),
  )
  private val messaging = listOf(
    listOf("message"), listOf("imessage"), listOf("reply"), listOf("comment"),
    listOf("chat"), listOf("send"), listOf("post"), listOf("tweet"),
  )
  private val toggleKinds = setOf(
    "switch", "togglebutton", "checkbox", "radiobutton", "seekbar",
    "ratingbar", "progressbar", "slidingdrawer",
  )

  private fun wordsIn(text: String?): List<String> {
    val out = mutableListOf<String>()
    var cur = ""
    var prevLower = false
    for (c in (text ?: "")) {
      val wordChar = c.isLetterOrDigit()
      if (cur.isNotEmpty() && (!wordChar || (c.isUpperCase() && prevLower))) {
        out.add(cur); cur = ""
      }
      if (wordChar) cur += c.lowercaseChar()
      prevLower = c.isLowerCase()
    }
    if (cur.isNotEmpty()) out.add(cur)
    return out
  }

  private fun mentions(words: List<String>, phrases: List<List<String>>): Boolean =
    phrases.any { ph ->
      ph.size <= words.size &&
        (0..words.size - ph.size).any { i -> words.subList(i, i + ph.size) == ph }
    }

  private fun isToggleKind(el: DiveElement?): Boolean =
    el != null && el.kind.lowercase() in toggleKinds

  private fun isNeverRisky(el: DiveElement?): Boolean {
    if (el == null) return false
    if (el.editable || isToggleKind(el)) return true
    val w = wordsIn(el.label)
    return w.size == 1 && w[0].length <= 1
  }

  private fun tapRisky(el: DiveElement?): String? {
    if (el == null || isNeverRisky(el)) return null
    val labelWords = wordsIn(el.label.ifBlank { el.identifier })
    if (labelWords.size > 6 && !el.editable) return null
    if (mentions(labelWords, committing) || mentions(labelWords, deleting)) {
      return "Tap " + (el.label.ifBlank { el.identifier.ifBlank { el.kind } })
    }
    return null
  }

  private fun commitsOnReturn(els: List<DiveElement>): Boolean = els.any { el ->
    if (isToggleKind(el)) return@any false
    val w = wordsIn(el.label.ifBlank { el.identifier })
    if (w.isEmpty()) return@any false
    if (el.editable) mentions(w, messaging)
    else (w.size <= 6) && mentions(w, committing)
  }

  private data class SendGoal(val payload: String?)

  private fun normalizeLabel(text: String): String =
    text.lowercase().replace(Regex("\\s+"), " ").trim()

  private fun finalClause(instruction: String): String? =
    instruction.split(Regex("\\s+(?:and(?:\\s+then)?|then|aur(?:\\s+phir)?|phir|karke|kar\\s+ke|uske\\s+baad)\\s+", RegexOption.IGNORE_CASE))
      .map { it.trim().trimEnd('.', '!', '?').trim() }
      .lastOrNull { it.isNotEmpty() }

  private fun terminalSendGoal(instruction: String): SendGoal? {
    val last = finalClause(instruction) ?: return null
    if (!Regex("\\bsaying\\b", RegexOption.IGNORE_CASE).containsMatchIn(last) &&
      Regex("^(?:send|write|compose)\\s+(?:(?:a|the)\\s+)?(?:messages?|texts?|chats?|dm)\\s+(?:to|with|for)\\s+[\\p{L}\\p{N}_ .'-]{2,36}$", RegexOption.IGNORE_CASE).matches(last)
    ) {
      return null
    }
    val m = Regex(
      "^(?:send|message|text|reply|post|tweet|publish|submit|bhejo|bhej)\\b(?:\\s+(.*))?$",
      RegexOption.IGNORE_CASE
    ).matchEntire(last) ?: return null
    var payload = (m.groupValues.getOrNull(1) ?: "").trim().trim('"', '\'', '\u201c', '\u201d')
    payload = payload.replace(
      Regex("^(?:karo|kr|kar\\s+do|bhejo|bhej\\s+do|likho)\\s+", RegexOption.IGNORE_CASE), ""
    )
    payload = payload.replace(
      Regex("^(?:him|her|them|me|us|a\\s+message|an?\\s+email)\\s+", RegexOption.IGNORE_CASE), ""
    )
    payload = payload.replace(Regex("^.*\\bsaying\\s+", RegexOption.IGNORE_CASE), "")
    payload = payload.replace(Regex("^(?:it|that|this|the\\s+message|message|now|karo|kr)$", RegexOption.IGNORE_CASE), "")
    return SendGoal(payload.trim().ifEmpty { null })
  }

  /**
   * Freefall Fast Decider "done?": when the final clause is an explicit `tap/click/press/select <target>`,
   * extract `<target>` so a verified UI state transition after tapping it finishes in 0 extra VLM calls.
   */
  private fun terminalTapTarget(instruction: String): String? {
    val clauses = instruction.split(Regex("\\s+(?:and(?:\\s+then)?|then|aur(?:\\s+phir)?|phir|karke|kar\\s+ke|uske\\s+baad)\\s+", RegexOption.IGNORE_CASE))
      .map { it.trim().trimEnd('.', '!', '?').trim() }
      .filter { it.isNotEmpty() }
    if (clauses.isEmpty()) return null
    if (clauses.size > 2) return null
    if (clauses.size == 2 && !clauses[0].startsWith("open ", ignoreCase = true)) return null
    val last = clauses.last()
    if (terminalSendGoal(last) == null) {
      InAppTabResolver.parseInAppIntent(last)?.takeIf { it.isExplicitChatTarget }?.targetQuery?.takeIf { it.length >= 2 }?.let {
        return it
      }
    }
    val rawTarget = Regex("^(?:tap|click|press|select|choose)(?:\\s+on)?\\s+(.+)$", RegexOption.IGNORE_CASE)
      .matchEntire(last)?.groupValues?.get(1)
      ?: Regex("^(.+?)\\s+(?:(?:pe|par|ko)\\s+)?(?:click\\s+karo|click\\s+kr|tap\\s+karo|tap\\s+kr|press\\s+karo|dabao|chuno|select\\s+karo)$", RegexOption.IGNORE_CASE)
        .matchEntire(last)?.groupValues?.get(1)
      ?: return null
    return rawTarget.trim().trim('"', '\'', '\u201c', '\u201d')
      .replace(Regex("^the\\s+", RegexOption.IGNORE_CASE), "")
      .replace(Regex("\\s+(?:(?:ki|ka|ke)\\s+)?(?:chats?|chart|conversation|messages?|button|option|tab|row|item)$", RegexOption.IGNORE_CASE), "")
      .trim()
      .takeIf { it.length >= 2 }
  }

  private fun matchesTapGoal(goalTarget: String?, tappedEl: DiveElement?): Boolean {
    if (goalTarget == null || tappedEl == null) return false
    if (tappedEl.editable || InAppTabResolver.isSearchEchoOrFilterControl(tappedEl)) return false
    val g = normalizeLabel(goalTarget)
    val full = normalizeLabel(tappedEl.label)
    val title = normalizeLabel(tappedEl.label.substringBefore(" \u00B7 "))
    if (title == g || full == g || (g.length >= 3 && title.startsWith(g))) return true
    return InAppTabResolver.matchesPersonOrItemTarget(goalTarget, tappedEl.label)
  }

  private fun payloadMatches(goal: SendGoal, typed: String?): Boolean {
    val t = typed?.trim()?.lowercase().orEmpty()
    if (t.isEmpty()) return false
    val p = goal.payload?.trim()?.lowercase().orEmpty()
    if (p.isEmpty()) return true
    return t == p || p.contains(t) || t.contains(p)
  }

  private fun isSendControl(el: DiveElement?): Boolean {
    if (el == null || isNeverRisky(el)) return false
    val w = wordsIn(el.label.ifBlank { el.identifier })
    if (w.isEmpty()) return false
    if (mentions(w, committing)) return true
    return w.size <= 3 && w.any { it == "enter" || it == "return" }
  }

  private fun warnRiskyGo(what: String, history: MutableList<String>) {
    log("risky warning: " + what)
    history.add("risky warned: " + what)
    warnRisky(what)
  }

  private fun permits(trust: Int, a: DiveAction): Boolean = when (trust) {
    0 -> true
    1 -> a is DiveAction.Type || a === DiveAction.Enter ||
      a is DiveAction.Paste || a is DiveAction.Clear || a is DiveAction.ReplaceText
    else -> a is DiveAction.Say || a is DiveAction.Done || a is DiveAction.Confirm
  }

  private fun renderListing(
    elements: List<DiveElement>,
    directTargets: List<DiveElement>,
    w: Int,
    h: Int,
    cropTop: Int = 0,
    cropHeight: Int = h,
    cropLeft: Int = 0,
    cropWidth: Int = w,
    compact: Boolean = false,
  ): String {
    if (compact) {
      return PromptTelemetry.renderCompactListing(
        elements = elements,
        directTargets = directTargets,
        w = w,
        h = h,
        cropTop = cropTop,
        cropHeight = cropHeight,
        cropLeft = cropLeft,
        cropWidth = cropWidth,
      )
    }
    return PromptTelemetry.renderLegacyVerboseListing(
      elements = elements,
      directTargets = directTargets,
      w = w,
      h = h,
      cropTop = cropTop,
      cropHeight = cropHeight,
      cropLeft = cropLeft,
      cropWidth = cropWidth,
    )
  }

  private fun buildUserPrompt(
    effective: String,
    where: String,
    directTargets: List<DiveElement>,
    alreadyTapped: Set<String>,
    note: String,
    history: List<String>,
    focusedField: DiveElement?,
    sendGoal: SendGoal?,
    hasScreenshot: Boolean,
    engramHint: String,
    engramGate: Float,
    elements: List<DiveElement>,
    w: Int,
    h: Int,
    textLane: Boolean,
    cropTop: Int = 0,
    cropHeight: Int = h,
    cropLeft: Int = 0,
    cropWidth: Int = w,
    installedAppsCsv: String = "",
    delta: IncrementalContextTracker.ContextDelta? = null,
    cropMode: BioVision.CropMode = BioVision.CropMode.FULL_OVERVIEW,
    permanenceNote: String = "",
  ): String = buildString {
    val effW = w.coerceAtLeast(1)
    val effCropW = cropWidth.takeIf { it > 0 } ?: effW
    val effCropH = cropHeight.takeIf { it > 0 } ?: h.coerceAtLeast(1)
    val clearTextLane = textLane && (directTargets.isNotEmpty() || engramGate >= UiEngram.GATE_CLEAR_TEXT_LANE)
    val uiLang = java.util.Locale.getDefault().displayLanguage.ifBlank { "English" }
    append("Instruction: $effective\n")
    append("App: $where ($uiLang)\n")
    if (installedAppsCsv.isNotEmpty()) {
      append("Installed apps: $installedAppsCsv\n")
    }
    if (directTargets.isNotEmpty()) {
      if (textLane) {
        append("Target: ")
        directTargets.take(3).forEach { append("#${it.index} \"${it.label}\"* ") }
        append("-> tap ${directTargets.first().index}\n")
      } else {
        append("Direct visible target: ")
        directTargets.take(3).forEach {
          val nx = (((it.cx - cropLeft).coerceIn(0, effCropW)) * 1000 / effCropW).coerceIn(0, 1000)
          val ny = (((it.cy - cropTop).coerceIn(0, effCropH)) * 1000 / effCropH).coerceIn(0, 1000)
          append("#${it.index} \"${it.label}\" at $nx,$ny ")
        }
        append("\u2014 emit tap ${directTargets.first().index} directly; do not open search first.\n")
      }
    } else if (alreadyTapped.isNotEmpty()) {
      append("Targets already tapped: ${alreadyTapped.joinToString(", ")} \u2014 if no further step remains in the instruction, emit done immediately.\n")
    }
    if (engramHint.isNotEmpty() && engramGate >= 0.25f) {
      append("Engram(${(engramGate * 100).toInt()}%): $engramHint\n")
    }
    if (permanenceNote.isNotEmpty()) append("Visual memory: $permanenceNote\n")
    if (cropMode != BioVision.CropMode.FULL_OVERVIEW) {
      val modeDetail = if (cropMode == BioVision.CropMode.OPTICAL_ZOOM_1TO1) "1:1 native optical zoom" else "sharp target zone"
      append("Crop: ${cropMode.name.lowercase()} ($modeDetail)\n")
    }
    if (note.isNotEmpty()) append("$note\n")
    if (history.isNotEmpty()) {
      append("Done:\n")
      val historyCap = if (clearTextLane) 4 else if (textLane) 8 else 24
      val shown = if (history.size > historyCap) history.takeLast(historyCap) else history
      if (shown.size < history.size) append("\u2026 ${history.size - shown.size} earlier steps omitted\n")
      shown.forEach { append("$it\n") }
    } else if (!textLane) {
      append("Steps already taken: none\n")
    }
    if (focusedField != null) {
      val fv = focusedField.value
      val valHint = if (fv.isNotEmpty()) " value=\"$fv\"" else ""
      if (InstantGrammar.isBareComposeUtterance(effective)) {
        append(
          "Focused text field: \"${focusedField.label}\"$valHint [text field] \u2014 compose screen is already open and the instruction gave no recipient or message text; emit done immediately and do NOT emit type.\n"
        )
      } else if (fv.isNotEmpty() && sendGoal != null && payloadMatches(sendGoal, fv)) {
        append(
          "Focused text field: \"${focusedField.label}\" value=\"$fv\" [text field] \u2014 text is already entered; tap the Send/submit badge by number or press enter instead of typing again.\n"
        )
      } else {
        append(
          "Focused text field: \"${focusedField.label}\"$valHint [text field] \u2014 only emit type if the instruction specifies exact words or a name for this field (never invent placeholders like \"Hello\" or \"Recipient\"; do not tap a voice/mic icon).\n"
        )
      }
    }
    if (!textLane) {
      if (!hasScreenshot) {
        append("Note: no screenshot for this screen (secure window). Work from the element list only; prefer tap <number> or tap_text with exact labels.\n")
      }
      append("Screen: ${effCropW}x${effCropH}px, positions 0-1000 across and down\n")
    }
    if (delta != null && delta.useDelta) {
      append("Delta (${delta.unchangedCount} unchanged, ${delta.removedCount} removed; ${delta.deltaElements.size} active):\n")
      append(renderListing(delta.deltaElements, directTargets, effW, h, cropTop = cropTop, cropHeight = effCropH, cropLeft = cropLeft, cropWidth = effCropW, compact = textLane))
    } else {
      append(renderListing(elements, directTargets, effW, h, cropTop = cropTop, cropHeight = effCropH, cropLeft = cropLeft, cropWidth = effCropW, compact = textLane))
    }
  }

  @Volatile var stopped = false
  @Volatile var userIntervened = false
  var lastAnswer: String = ""

  private data class StepOutcome(
    val ok: Boolean,
    val mutatedUi: Boolean,
    val finishedTask: Boolean,
    val nextTrust: Int,
    val resolvedElement: DiveElement?,
  )

  private suspend fun tryInstantTier0(
    instantOp: InstantGrammar.InstantOp,
    initialEls: List<DiveElement>,
    initialFocused: DiveElement?,
    initialObserveMs: Double,
    taskStartElapsed: Long,
    perf: PerfAnalytics.TaskTrace,
    history: MutableList<String>,
  ): TaskRunResult? {
    perf.addObserve(initialObserveMs)
    perf.mode = "instant"
    val settleBeforeT0 = perf.recordedSettleMs()
    val actStart = SystemClock.elapsedRealtimeNanos()
    return when (instantOp) {
      InstantGrammar.InstantOp.Stop -> {
        log("stopped")
        TaskRunResult(completed = false, dismissed = true, userIntervened = false)
      }
      InstantGrammar.InstantOp.Home -> {
        val beforeSig = control.uiSignature()
        val ok = control.goHome()
        perf.addAction(elapsedMs(actStart))
        if (ok) control.awaitSettled(beforeSig, minWaitMs = 45, maxWaitMs = 260)
        perf.addInstantHit()
        log("\u26A1 instant: home -> ${if (ok) "ok" else "failed"}")
        TaskRunResult(completed = ok, dismissed = false, userIntervened = false)
      }
      InstantGrammar.InstantOp.Back -> {
        val beforeSig = control.uiSignature()
        val ok = control.goBack()
        perf.addAction(elapsedMs(actStart))
        if (ok) control.awaitSettled(beforeSig, minWaitMs = 45, maxWaitMs = 260)
        perf.addInstantHit()
        InstantGrammar.recordExecuted(instantOp)
        log("\u26A1 instant: back -> ${if (ok) "ok" else "failed"}")
        TaskRunResult(completed = ok, dismissed = false, userIntervened = false)
      }
      InstantGrammar.InstantOp.Recents -> {
        val ok = control.openRecents()
        perf.addAction(elapsedMs(actStart))
        perf.addInstantHit()
        InstantGrammar.recordExecuted(instantOp)
        log("\u26A1 instant: recents -> ${if (ok) "ok" else "failed"}")
        TaskRunResult(completed = ok, dismissed = false, userIntervened = false)
      }
      is InstantGrammar.InstantOp.Scroll -> {
        val ok = control.swipe(
          instantOp.swipeDir,
          control.screenWidth,
          control.screenHeight,
          instantOp.fraction,
        )
        perf.addAction(elapsedMs(actStart))
        perf.addInstantHit()
        InstantGrammar.recordExecuted(instantOp)
        log("\u26A1 instant: ${instantOp.label} -> ${if (ok) "ok" else "failed"}")
        TaskRunResult(completed = ok, dismissed = false, userIntervened = false)
      }
      is InstantGrammar.InstantOp.ScrollToEdge -> {
        val ok = control.scrollToEdge(
          toBottom = instantOp.toBottom,
          sinceElapsed = taskStartElapsed,
          shouldStop = { stopped },
        )
        perf.addAction(elapsedMs(actStart))
        perf.addInstantHit()
        InstantGrammar.recordExecuted(instantOp)
        log("\u26A1 instant: ${instantOp.label} -> ${if (ok) "ok" else "failed"}")
        TaskRunResult(completed = ok, dismissed = false, userIntervened = false)
      }
      is InstantGrammar.InstantOp.TypeDirect -> {
        if (initialFocused == null) {
          val singleCompose = initialEls.singleOrNull {
            it.editable && it.enabled && !ControlService.isSearchOrAddressField(it)
          }
          if (singleCompose != null) {
            control.clickElement(singleCompose)
            control.awaitFocusedEditable(220)
          }
        }
        val ok = control.typeText(instantOp.text)
        perf.addAction(elapsedMs(actStart))
        if (ok) {
          perf.addInstantHit()
          log("\u26A1 instant: type \"${instantOp.text.take(32)}\" -> ok")
          TaskRunResult(completed = true, dismissed = false, userIntervened = false)
        } else null
      }
      InstantGrammar.InstantOp.PressEnter -> {
        if (commitsOnReturn(initialEls)) warnRiskyGo("Send with the Return key", history)
        val ok = control.pressEnter()
        perf.addAction(elapsedMs(actStart))
        if (ok) {
          perf.addInstantHit()
          InstantGrammar.recordExecuted(instantOp)
          log("\u26A1 instant: enter -> ok")
          TaskRunResult(completed = true, dismissed = false, userIntervened = false)
        } else null
      }
      is InstantGrammar.InstantOp.TapElement -> {
        val el = instantOp.element
        tapRisky(el)?.let { warnRiskyGo(it, history) }
        val beforeSig = control.uiSignature()
        val ok = control.clickElement(el)
        perf.addAction(elapsedMs(actStart))
        if (ok) {
          perf.addInstantHit()
          InstantGrammar.recordExecuted(instantOp)
          if (el.editable) control.awaitFocusedEditable(280)
          else control.awaitSettled(beforeSig, minWaitMs = 40, maxWaitMs = 240)
          log("\u26A1 instant: tap \"${el.label}\" -> ok")
          TaskRunResult(completed = true, dismissed = false, userIntervened = false)
        } else null
      }
      is InstantGrammar.InstantOp.CopyScreen -> {
        val copied = control.copyFromScreen(initialEls, initialFocused, instantOp.index, instantOp.pattern)
        perf.addAction(elapsedMs(actStart))
        if (copied != null) {
          perf.addInstantHit()
          log("\u26A1 instant: ${instantOp.label} -> ok (${copied.length} chars)")
          TaskRunResult(completed = true, dismissed = false, userIntervened = false)
        } else null
      }
      is InstantGrammar.InstantOp.PasteClipboard -> {
        val ok = control.pasteText(initialEls, instantOp.index)
        perf.addAction(elapsedMs(actStart))
        if (ok) {
          perf.addInstantHit()
          log("\u26A1 instant: paste -> ok")
          TaskRunResult(completed = true, dismissed = false, userIntervened = false)
        } else null
      }
      is InstantGrammar.InstantOp.ClearField -> {
        val ok = control.clearFieldText(initialEls, instantOp.index)
        perf.addAction(elapsedMs(actStart))
        if (ok) {
          perf.addInstantHit()
          log("\u26A1 instant: clear -> ok")
          TaskRunResult(completed = true, dismissed = false, userIntervened = false)
        } else null
      }
      is InstantGrammar.InstantOp.ReplaceField -> {
        val ok = control.replaceFieldText(instantOp.text, initialEls, instantOp.index)
        perf.addAction(elapsedMs(actStart))
        if (ok) {
          perf.addInstantHit()
          log("\u26A1 instant: replace \"${instantOp.text.take(32)}\" -> ok")
          TaskRunResult(completed = true, dismissed = false, userIntervened = false)
        } else null
      }
      is InstantGrammar.InstantOp.LongPressElement -> {
        val el = instantOp.element
        val beforeSig = control.uiSignature()
        val ok = control.longPressElement(el)
        perf.addAction(elapsedMs(actStart))
        if (ok) {
          perf.addInstantHit()
          control.awaitSettled(beforeSig, minWaitMs = 45, maxWaitMs = 260)
          log("\u26A1 instant: long_press \"${el.label}\" -> ok")
          TaskRunResult(completed = true, dismissed = false, userIntervened = false)
        } else null
      }
      is InstantGrammar.InstantOp.ShareContent -> {
        val ok = control.shareCurrentContent(initialEls, initialFocused, instantOp.targetApp)
        perf.addAction(elapsedMs(actStart))
        if (ok) {
          perf.addInstantHit()
          val suffix = instantOp.targetApp?.let { " ($it)" }.orEmpty()
          log("\u26A1 instant: share$suffix -> ok")
          TaskRunResult(completed = true, dismissed = false, userIntervened = false)
        } else null
      }
      is InstantGrammar.InstantOp.CompoundSearch -> {
        val beforeSig = control.uiSignature()
        val ok = control.executeCompoundSearch(
          query = instantOp.query,
          elements = initialEls,
          focusedField = initialFocused,
          submitIme = control.foregroundHandlesWebLinks(),
        )
        perf.addAction(elapsedMs(actStart), (perf.recordedSettleMs() - settleBeforeT0).coerceAtLeast(0.0))
        if (ok) {
          perf.addInstantHit()
          control.awaitSettled(beforeSig, minWaitMs = 45, maxWaitMs = 280)
          log("\u26A1 instant: search \"${instantOp.query.take(36)}\" -> ok")
          TaskRunResult(completed = true, dismissed = false, userIntervened = false)
        } else null
      }
      is InstantGrammar.InstantOp.OpenAppDirect -> {
        perf.mode = "fast"
        if (!confirmOpen(instantOp.appQuery)) {
          log("open cancelled")
          TaskRunResult(completed = false, dismissed = true, userIntervened = false)
        } else {
          val ok = control.openApp(instantOp.appQuery)
          perf.addAction(elapsedMs(actStart), (perf.recordedSettleMs() - settleBeforeT0).coerceAtLeast(0.0))
          if (ok) {
            perf.addInstantHit()
            log("done: opened ${instantOp.appQuery}")
            TaskRunResult(completed = true, dismissed = false, userIntervened = false)
          } else null
        }
      }
    }
  }

  suspend fun run(instruction: String, queueWaitMs: Double = 0.0, stepUid: Long = 0L): TaskRunResult {
    var dismissed = false
    var completed = false
    var failureDiagnostic = ""
    suspend fun runInternal() {
    IdleScreenPrefiller.cancelPending()
    val taskStartElapsed = SystemClock.elapsedRealtime()
    val (effective, seed) = TaskMemory.take(instruction)
    val perf = PerfAnalytics.begin(effective, queueWaitMs)
    if (seed.isNotEmpty()) log("correction of: $effective")
    val history = seed.toMutableList()
    val alreadyTapped = mutableSetOf<String>()
    val preExecutedActionKeys = LinkedHashSet<String>()
    val sendGoal = terminalSendGoal(effective)
    val tapGoalTarget = terminalTapTarget(effective)
    val explicitChatTarget = if (sendGoal == null) {
      InAppTabResolver.parseInAppIntent(effective)?.takeIf { it.isExplicitChatTarget }?.targetQuery
    } else null
    val isBareCompose = InstantGrammar.isBareComposeUtterance(effective)
    var lastTyped: String? = null

    fun finishIfSent(
      isSend: Boolean,
      ok: Boolean,
      fieldLeftover: String? = null,
    ): Boolean {
      if (!ok || sendGoal == null) return false
      if (!isSend || !payloadMatches(sendGoal, lastTyped)) return false
      if (fieldLeftover != null && lastTyped != null &&
        fieldLeftover.trim().equals(lastTyped?.trim(), ignoreCase = true)
      ) return false
      val summary = lastTyped?.trim()?.takeIf { it.isNotEmpty() } ?: "requested content"
      completed = true
      log("done: sent \"$summary\"")
      return true
    }

    var taskEngine: GemmaEngine? = null
    var taskId: Long? = null
    try {
      // ---------------- TIER 0: FREEFALL 1ms ZERO-MODEL INSTANT GRAMMAR ----------------
      var initialObserveMs = 0.0
      var carryObs: ControlService.ObservedTree? = null
      var inAppOffscreenHint = ""
      var hasConnector = false
      val taskUrl: String? = extractUrl(effective)
      var urlSubmitted = false
      var urlDirectTried = false
      suspend fun runPreLoopFastPaths(): Boolean {
      val initialObserveStart = SystemClock.elapsedRealtimeNanos()
      val initialObs = control.observeTreeFast()
      if (initialObs.fromSpeculativeCache) perf.addSpeculativeObsHit()
      initialObserveMs = elapsedMs(initialObserveStart)
      val initialEls = initialObs.elements
      val initialFocused = initialObs.focused
      carryObs = initialObs
      val initialFgPkg = control.foregroundPackage().orEmpty()
      val initialOnHome = control.isForegroundHomeLauncher() || initialFgPkg == control.packageName
      val initialFgLabel = try { control.foregroundLabel() } catch (_: Exception) { "" }
      val initialHash = initialObs.precomputedScreenHash ?: if (initialEls.isNotEmpty()) {
        UiEngram.canonicalScreenHash(initialFgPkg, initialEls, control.screenWidth, control.screenHeight)
      } else 0L
      val goalsText = buildList {
        if (sendGoal != null) add("sendGoal=${sendGoal.payload ?: "<any>"}")
        if (tapGoalTarget != null) add("tapGoal=\"$tapGoalTarget\"")
        extractUrl(effective)?.let { add("url=\"$it\"") }
        if (isBareCompose) add("bareCompose=true")
      }.ifEmpty { listOf("general") }.joinToString(", ")
      LifecycleFlightRecorder.recordStepContext(
        effectiveInstruction = effective,
        isCorrectionMerge = seed.isNotEmpty(),
        goalsSummary = goalsText,
        pkg = initialFgPkg,
        appLabel = initialFgLabel,
        onHome = initialOnHome,
        screenHash = initialHash,
        elementCount = initialEls.size,
        actionableCount = initialEls.count { it.actionable },
        labeledCount = initialObs.labeledClickableCount,
        focusedLabel = initialFocused?.label,
        focusedHasValue = !initialFocused?.value.isNullOrEmpty(),
        fromSpeculativeCache = initialObs.fromSpeculativeCache,
      )
      val instantOp = InstantGrammar.match(
        utterance = effective,
        elements = initialEls,
        focusedField = initialFocused,
        isOnHomeLauncher = initialOnHome,
        foregroundAppLabel = initialFgLabel,
        isLauncherApp = control::isKnownLauncherApp,
      )
      if (instantOp != null) {
        val beforePkgT0 = initialFgPkg
        val beforeSigT0 = control.uiSignature()
        val opDesc = instantOp.toString()
        val tier0StartNs = SystemClock.elapsedRealtimeNanos()
        val tier0Out = tryInstantTier0(
          instantOp = instantOp,
          initialEls = initialEls,
          initialFocused = initialFocused,
          initialObserveMs = initialObserveMs,
          taskStartElapsed = taskStartElapsed,
          perf = perf,
          history = history,
        )
        if (tier0Out != null) {
          val t0Ms = elapsedMs(tier0StartNs)
          val t0El = when (instantOp) {
            is InstantGrammar.InstantOp.TapElement -> instantOp.element
            is InstantGrammar.InstantOp.LongPressElement -> instantOp.element
            else -> null
          }
          val t0Detail = when (instantOp) {
            is InstantGrammar.InstantOp.OpenAppDirect -> "app=\"${instantOp.appQuery}\""
            is InstantGrammar.InstantOp.TypeDirect -> "text=\"${instantOp.text.take(28)}\""
            is InstantGrammar.InstantOp.CompoundSearch -> "query=\"${instantOp.query.take(28)}\""
            is InstantGrammar.InstantOp.Scroll -> "swipe=${instantOp.swipeDir} (${(instantOp.fraction * 100).toInt()}%)"
            is InstantGrammar.InstantOp.ScrollToEdge -> if (instantOp.toBottom) "edge=bottom" else "edge=top"
            is InstantGrammar.InstantOp.CopyScreen -> "copy=${instantOp.pattern.name.lowercase()}"
            is InstantGrammar.InstantOp.ReplaceField -> "replace=\"${instantOp.text.take(24)}\""
            InstantGrammar.InstantOp.Home -> "global=HOME"
            InstantGrammar.InstantOp.Back -> "global=BACK"
            InstantGrammar.InstantOp.Recents -> "global=RECENTS"
            else -> ""
          }
          val afterPkgT0 = control.foregroundPackage().orEmpty()
          val sigChangedT0 = control.uiSignature() != beforeSigT0
          LifecycleFlightRecorder.recordDecision(
            callIndex = 0,
            tier = "TIER0_INSTANT",
            detail = "0-GPU deterministic match -> ${instantOp::class.simpleName}",
            rawOutput = opDesc,
          )
          LifecycleFlightRecorder.recordAction(
            command = opDesc,
            resolvedElement = t0El,
            status = if (tier0Out.completed) "OK" else if (tier0Out.dismissed) "DISMISSED" else "FAILED",
            actionMs = t0Ms,
            uiDiff = "pkg:${beforePkgT0.substringAfterLast('.')}->${afterPkgT0.substringAfterLast('.')} uiChanged=$sigChangedT0",
            targetDetail = t0Detail,
          )
          completed = tier0Out.completed
          dismissed = tier0Out.dismissed
          if (!completed && !dismissed) failureDiagnostic = "Tier-0 action returned false ($opDesc)"
          return true
        }
      }

      var trimmed = instruction.trim().trimEnd('.', '!', '?').trim()
      for (f in listOf("please ", "kindly ", "now ", "just ")) {
        if (trimmed.startsWith(f, ignoreCase = true)) { trimmed = trimmed.substring(f.length).trim(); break }
      }
      val lower = trimmed.lowercase()
      hasConnector = hasMultiStepConnector(lower)
      val openLead = Regex("^open\\s+(.+?)\\s+(?:and|then|aur|phir|karke|kar\\s+ke|uske\\s+baad)\\s+(.+)$", RegexOption.IGNORE_CASE)
        .matchEntire(trimmed)
      val openBare = Regex("^open\\s+(.+)$", RegexOption.IGNORE_CASE).matchEntire(trimmed)
      val leadTarget = when {
        openLead != null -> openLead.groupValues[1]
        openBare != null && !hasConnector -> openBare.groupValues[1]
        else -> null
      }
      var openedLead = false
      var leadTargetName: String? = null

      if (leadTarget != null) {
        val target = leadTarget.trim().trim('"').trimEnd('.', '!', '?').trim()
          .replace(Regex("^the\\s+", RegexOption.IGNORE_CASE), "")
          .replace(Regex("\\s+app$", RegexOption.IGNORE_CASE), "")
        leadTargetName = target
        val mayLeaveCurrentApp = InAppTabResolver.mayLaunchExternalApp(
          utterance = effective,
          isOnHomeLauncher = initialOnHome,
          elementsOnScreen = initialEls,
          foregroundAppLabel = initialFgLabel,
        )
        val isRealAppOrUrl = control.isKnownLauncherApp(target) ||
          (taskUrl != null && target.equals(taskUrl, ignoreCase = true))
        if (target.isNotEmpty() && target.split(Regex("\\s+")).size <= 4 && mayLeaveCurrentApp && isRealAppOrUrl) {
          log("requesting open: $target")
          if (confirmOpen(target)) {
            val actStart = SystemClock.elapsedRealtimeNanos()
            val ok = control.openApp(target)
            val actMs = elapsedMs(actStart)
            LifecycleFlightRecorder.recordDecision(0, "PRE_LOOP_FAST", "launcher app lead open \"$target\"")
            LifecycleFlightRecorder.recordAction(
              command = "open_app \"$target\"",
              status = if (ok) "OK" else "FAILED",
              actionMs = actMs,
              uiDiff = "fg=${control.foregroundPackage().orEmpty().substringAfterLast('.')}",
            )
            log("open \"$target\" -> ${if (ok) "ok" else "failed"}")
            if (ok) {
              openedLead = true
              history.add("open \"$target\" -> ok")
              if (openLead == null && taskUrl == null) { completed = true; log("done: opened $target"); return true }
            } else {
              history.add("open \"$target\" -> failed")
            }
          } else {
            log("open cancelled")
            return true
          }
        } else if (!initialOnHome && target.isNotEmpty() && !isRealAppOrUrl) {
          inAppOffscreenHint = "Note: \"$target\" is an in-app item/chat inside $initialFgLabel and is not visible yet. Switch to the Chats/Messages tab if currently on Calls/Updates, or emit search \"$target\" (or tap Search and type \"$target\"), then tap the matching result before emitting done."
        }
      }

      // Fast 0-GPU in-app contact/chat auto-search (+ auto-back from another open thread + phonetic/ASR retry).
      if (!openedLead && !initialOnHome && taskUrl == null && !hasConnector) {
        val parsedInApp = InAppTabResolver.parseInAppIntent(effective)
        val searchTarget = parsedInApp?.targetQuery?.takeIf {
          it.length >= 2 && it.split(Regex("\\s+")).size <= 4 &&
            (parsedInApp.isExplicitChatTarget || !control.isKnownLauncherApp(it))
        }
        var searchObs = initialObs
        var hasSearchUi = ControlService.findBestSearchControl(searchObs.elements) != null ||
          ControlService.isSearchOrAddressField(searchObs.focused)

        // If we are inside another open chat thread (Message box visible, no Search bar), check header or back out once.
        if (searchTarget != null && parsedInApp.isExplicitChatTarget && !hasSearchUi &&
          searchObs.elements.any { ControlService.isComposeOrMessageField(it) }
        ) {
          val topCap = (control.screenHeight / 4).coerceAtLeast(320)
          val alreadyInTargetThread = searchObs.elements.any {
            !it.editable && it.top <= topCap && InAppTabResolver.matchesPersonOrItemTarget(searchTarget, it.label)
          }
          if (alreadyInTargetThread) {
            LifecycleFlightRecorder.recordDecision(0, "PRE_LOOP_FAST", "already inside target chat \"$searchTarget\"")
            LifecycleFlightRecorder.recordAction(
              command = "done \"chat ready\"",
              status = "OK",
              targetDetail = "chat=\"$searchTarget\" (already open)",
            )
            completed = true
            log("done: chat \"$searchTarget\" already open")
            return true
          }
          for (backTry in 1..2) {
            val beforeBackSig = control.uiSignature()
            val backStartNs = SystemClock.elapsedRealtimeNanos()
            val backed = control.goBack()
            val backActMs = elapsedMs(backStartNs)
            perf.addAction(backActMs)
            if (!backed) break
            val setStartNs = SystemClock.elapsedRealtimeNanos()
            control.awaitSettled(beforeBackSig, minWaitMs = 90, maxWaitMs = 360)
            val backSetMs = elapsedMs(setStartNs)
            if (control.foregroundPackage().orEmpty() != initialFgPkg) break
            SpeculativeTreeCache.invalidate()
            searchObs = control.observeTreeFast()
            carryObs = searchObs
            LifecycleFlightRecorder.recordDecision(0, "PRE_LOOP_FAST", "auto-back from open thread to list for \"$searchTarget\"")
            LifecycleFlightRecorder.recordAction(
              command = "back",
              status = "OK",
              actionMs = backActMs,
              settleMs = backSetMs,
              uiDiff = "uiChanged=${control.uiSignature() != beforeBackSig} els=${searchObs.elements.size}",
              targetDetail = "global=BACK (return to list)",
            )
            val directAfterBack = InAppTabResolver.findBestInAppControl(
              targetQuery = searchTarget,
              elements = searchObs.elements,
              foregroundAppLabel = initialFgLabel,
              excludeSearchEchoes = true,
            )
            if (directAfterBack != null && directAfterBack.first.actionable) {
              val el = directAfterBack.first
              val beforeTapSig = control.uiSignature()
              val tapStart = SystemClock.elapsedRealtimeNanos()
              val tapped = control.clickElement(el)
              val tapMs = elapsedMs(tapStart)
              perf.addAction(tapMs)
              if (tapped) {
                val setTapNs = SystemClock.elapsedRealtimeNanos()
                control.awaitSettled(beforeTapSig, minWaitMs = 55, maxWaitMs = 300)
                LifecycleFlightRecorder.recordAction(
                  command = "tap ${el.index}",
                  resolvedElement = el,
                  status = "OK",
                  actionMs = tapMs,
                  settleMs = elapsedMs(setTapNs),
                  uiDiff = "uiChanged=${control.uiSignature() != beforeTapSig}",
                )
                perf.mode = "instant"
                perf.addInstantHit()
                log("\u26A1 instant list-tap after back: \"${el.label}\" -> ok")
                completed = true
                return true
              }
            }
            hasSearchUi = ControlService.findBestSearchControl(searchObs.elements) != null ||
              ControlService.isSearchOrAddressField(searchObs.focused)
            if (hasSearchUi || !searchObs.elements.any { ControlService.isComposeOrMessageField(it) }) break
          }
        }

        if (searchTarget != null && hasSearchUi) {
          val queryVariants = LinkedHashSet<String>()
          queryVariants.add(searchTarget)
          for (cand in LifecycleFlightRecorder.activeUtteranceCandidates()) {
            InAppTabResolver.parseInAppIntent(cand)?.targetQuery?.trim()?.takeIf { it.length >= 2 }?.let {
              if (queryVariants.none { prev -> prev.equals(it, ignoreCase = true) }) queryVariants.add(it)
            }
          }
          val collapsedSpelling = searchTarget.split(Regex("\\s+")).joinToString(" ") { word ->
            val col = InAppTabResolver.collapseRepeatedLetters(word)
            if (word.firstOrNull()?.isUpperCase() == true && col.isNotEmpty()) {
              col.replaceFirstChar { it.uppercaseChar() }
            } else col
          }.trim()
          if (collapsedSpelling.length >= 3 && queryVariants.none { it.equals(collapsedSpelling, ignoreCase = true) }) {
            queryVariants.add(collapsedSpelling)
          }

          val beforeSearchSig = control.uiSignature()
          val settleBeforeSearch = perf.recordedSettleMs()
          val actStart = SystemClock.elapsedRealtimeNanos()
          val searched = control.executeCompoundSearch(
            query = searchTarget,
            elements = searchObs.elements,
            focusedField = searchObs.focused,
            submitIme = false,
          )
          val searchMs = elapsedMs(actStart)
          val nestedSearchSettle = (perf.recordedSettleMs() - settleBeforeSearch).coerceAtLeast(0.0)
          perf.addAction(searchMs, nestedSearchSettle)
          if (searched) {
            var lastQuery = searchTarget
            preExecutedActionKeys.add("search:${searchTarget.lowercase()}")
            history.add("search \"$searchTarget\" -> ok (in-app auto-search)")
            log("\u26A1 instant auto-search: \"$searchTarget\" -> ok")
            val settleStartS = SystemClock.elapsedRealtimeNanos()
            control.awaitSettled(beforeSearchSig, minWaitMs = 110, maxWaitMs = 420)
            val searchSettleMs = elapsedMs(settleStartS)
            SpeculativeTreeCache.invalidate()
            var afterSearchObs = control.observeTreeFast()
            LifecycleFlightRecorder.recordDecision(0, "PRE_LOOP_FAST", "0-GPU in-app auto-search \"$searchTarget\"")
            LifecycleFlightRecorder.recordAction(
              command = "search \"$searchTarget\"",
              status = "OK",
              actionMs = (searchMs - nestedSearchSettle).coerceAtLeast(0.0),
              settleMs = nestedSearchSettle + searchSettleMs,
              uiDiff = "uiChanged=${control.uiSignature() != beforeSearchSig} els=${afterSearchObs.elements.size}",
              targetDetail = "query=\"$searchTarget\"",
            )
            var hit = InAppTabResolver.findBestInAppControl(
              targetQuery = searchTarget,
              elements = afterSearchObs.elements,
              foregroundAppLabel = initialFgLabel,
              excludeSearchEchoes = true,
            )
            for (pollAttempt in 1..2) {
              if (hit != null) break
              delay(175)
              SpeculativeTreeCache.invalidate()
              afterSearchObs = control.observeTreeFast()
              hit = InAppTabResolver.findBestInAppControl(
                targetQuery = searchTarget,
                elements = afterSearchObs.elements,
                foregroundAppLabel = initialFgLabel,
                excludeSearchEchoes = true,
              )
            }
            if (hit == null && queryVariants.size > 1) {
              for (altQuery in queryVariants.drop(1)) {
                val repStartNs = SystemClock.elapsedRealtimeNanos()
                val replaced = control.replaceFieldText(altQuery, afterSearchObs.elements)
                val repActMs = elapsedMs(repStartNs)
                perf.addAction(repActMs)
                if (!replaced) continue
                lastQuery = altQuery
                preExecutedActionKeys.add("search:${altQuery.lowercase()}")
                history.add("search \"$altQuery\" -> ok (phonetic/ASR retry)")
                delay(240)
                SpeculativeTreeCache.invalidate()
                afterSearchObs = control.observeTreeFast()
                LifecycleFlightRecorder.recordAction(
                  command = "search \"$altQuery\" (variant)",
                  status = "OK",
                  actionMs = repActMs,
                  settleMs = 240.0,
                  uiDiff = "els=${afterSearchObs.elements.size}",
                  targetDetail = "query=\"$altQuery\"",
                )
                hit = InAppTabResolver.findBestInAppControl(
                  targetQuery = altQuery,
                  elements = afterSearchObs.elements,
                  foregroundAppLabel = initialFgLabel,
                  excludeSearchEchoes = true,
                ) ?: InAppTabResolver.findBestInAppControl(
                  targetQuery = searchTarget,
                  elements = afterSearchObs.elements,
                  foregroundAppLabel = initialFgLabel,
                  excludeSearchEchoes = true,
                )
                if (hit != null && hit.first.actionable) break
              }
              if (hit == null && !lastQuery.equals(searchTarget, ignoreCase = true)) {
                if (control.replaceFieldText(searchTarget, afterSearchObs.elements)) {
                  lastQuery = searchTarget
                  delay(180)
                  SpeculativeTreeCache.invalidate()
                  afterSearchObs = control.observeTreeFast()
                  hit = InAppTabResolver.findBestInAppControl(
                    targetQuery = searchTarget,
                    elements = afterSearchObs.elements,
                    foregroundAppLabel = initialFgLabel,
                    excludeSearchEchoes = true,
                  )
                }
              }
            }
            carryObs = afterSearchObs
            if (hit != null && hit.first.actionable) {
              val el = hit.first
              val beforeTapSig = control.uiSignature()
              val tapStart = SystemClock.elapsedRealtimeNanos()
              val tapped = control.clickElement(el)
              val tapMs = elapsedMs(tapStart)
              perf.addAction(tapMs)
              LifecycleFlightRecorder.recordAction(
                command = "tap ${el.index}",
                resolvedElement = el,
                status = if (tapped) "OK" else "FAILED",
                actionMs = tapMs,
              )
              if (tapped) {
                perf.mode = "instant"
                perf.addInstantHit()
                val tapSettleNs = SystemClock.elapsedRealtimeNanos()
                control.awaitSettled(beforeTapSig, minWaitMs = 55, maxWaitMs = 300)
                LifecycleFlightRecorder.annotateLatestActionDiff(
                  uiDiff = "uiChanged=${control.uiSignature() != beforeTapSig}",
                  settleMs = elapsedMs(tapSettleNs),
                )
                log("\u26A1 instant auto-search: tap \"${el.label}\" -> ok")
                completed = true
                return true
              }
            } else {
              inAppOffscreenHint = "Note: Search query \"$lastQuery\" is ALREADY entered in the search bar. Do NOT emit search again and do NOT tap the search EditText field — tap the matching result row below the search bar, or swipe up to scroll results."
            }
          }
        } else if (searchTarget != null && !hasSearchUi) {
          inAppOffscreenHint = "Note: Target \"$searchTarget\" is not visible here and this screen has no Search bar (you may be inside an open thread/detail view). Emit back once to return to the main list with Search, and NEVER type \"$searchTarget\" into a Message compose field."
        }
      }
      if (openedLead && taskUrl != null) {
        if (leadTargetName.equals(taskUrl, ignoreCase = true)) {
          urlSubmitted = true
          urlDirectTried = true
        } else {
          val pkg = control.foregroundPackage()
          if (pkg != null && control.handlesWebLinks(pkg)) {
            urlDirectTried = true
            val settleBeforeUrl = perf.recordedSettleMs()
            val urlStart = SystemClock.elapsedRealtimeNanos()
            val ok = control.openUrl(taskUrl, pkg)
            val urlMs = elapsedMs(urlStart)
            val nestedSettle = (perf.recordedSettleMs() - settleBeforeUrl).coerceAtLeast(0.0)
            perf.addAction(urlMs, nestedSettle)
            LifecycleFlightRecorder.recordDecision(0, "PRE_LOOP_URL", "open URL \"$taskUrl\" in ${pkg.substringAfterLast('.')}")
            LifecycleFlightRecorder.recordAction(
              command = "open_url \"$taskUrl\"",
              status = if (ok) "OK" else "FAILED",
              actionMs = (urlMs - nestedSettle).coerceAtLeast(0.0),
              settleMs = nestedSettle,
              uiDiff = "pkg=${pkg.substringAfterLast('.')}",
              targetDetail = "url=$taskUrl",
            )
            log("open URL \"$taskUrl\" in $pkg -> ${if (ok) "ok" else "failed"}")
            if (ok) {
              urlSubmitted = true
              history.add("open URL \"$taskUrl\" in $pkg -> ok")
            }
          }
        }
        if (urlSubmitted && remainderAfterUrl(effective, taskUrl).isEmpty()) {
          completed = true
          log("done: opened $taskUrl")
          return true
        }
      }
      if (!openedLead && !urlSubmitted && taskUrl != null &&
        Regex("^(?:visit|go to|browse|navigate to|open url)\\b", RegexOption.IGNORE_CASE)
          .containsMatchIn(trimmed)
      ) {
        log("requesting open: $taskUrl")
        if (confirmOpen(taskUrl)) {
          urlDirectTried = true
          val beforeUrlPkg = control.foregroundPackage().orEmpty()
          val settleBeforeUrl = perf.recordedSettleMs()
          val urlStart = SystemClock.elapsedRealtimeNanos()
          val ok = control.openApp(taskUrl)
          val urlMs = elapsedMs(urlStart)
          val nestedSettle = (perf.recordedSettleMs() - settleBeforeUrl).coerceAtLeast(0.0)
          perf.addAction(urlMs, nestedSettle)
          val afterUrlPkg = control.foregroundPackage().orEmpty()
          LifecycleFlightRecorder.recordDecision(0, "PRE_LOOP_URL", "direct URL launch \"$taskUrl\"")
          LifecycleFlightRecorder.recordAction(
            command = "open_url \"$taskUrl\"",
            status = if (ok) "OK" else "FAILED",
            actionMs = (urlMs - nestedSettle).coerceAtLeast(0.0),
            settleMs = nestedSettle,
            uiDiff = "pkg:${beforeUrlPkg.substringAfterLast('.')}->${afterUrlPkg.substringAfterLast('.')}",
            targetDetail = "url=$taskUrl",
          )
          log("open \"$taskUrl\" -> ${if (ok) "ok" else "failed"}")
          if (ok) {
            urlSubmitted = true
            if (remainderAfterUrl(effective, taskUrl).isEmpty()) { completed = true; log("done: opened $taskUrl"); return true }
            history.add("open \"$taskUrl\" -> ok")
          } else {
            history.add("open \"$taskUrl\" -> failed")
          }
        } else {
          dismissed = true
          LifecycleFlightRecorder.recordDecision(0, "PRE_LOOP_URL", "URL launch cancelled by user")
          LifecycleFlightRecorder.recordAction(command = "open_url \"$taskUrl\"", status = "CANCELLED", targetDetail = "url=$taskUrl")
          log("open cancelled")
          return true
        }
      }

      // Check if remaining clause after "open <app> and tap <target>" is already solvable in 1ms!
      if (openedLead && tapGoalTarget != null) {
        val afterOpenStart = SystemClock.elapsedRealtimeNanos()
        val afterObs = control.observeTreeFast()
        if (afterObs.fromSpeculativeCache) perf.addSpeculativeObsHit()
        val afterEls = afterObs.elements
        val quickTap = InstantGrammar.match("tap $tapGoalTarget", afterEls, afterObs.focused)
        if (quickTap is InstantGrammar.InstantOp.TapElement) {
          perf.addObserve(elapsedMs(afterOpenStart))
          val el = quickTap.element
          tapRisky(el)?.let { warnRiskyGo(it, history) }
          val beforeSig = control.uiSignature()
          val actStart = SystemClock.elapsedRealtimeNanos()
          val ok = control.clickElement(el)
          val tapMs = elapsedMs(actStart)
          perf.addAction(tapMs)
          if (ok) {
            val settleStartT = SystemClock.elapsedRealtimeNanos()
            control.awaitSettled(beforeSig, minWaitMs = 45, maxWaitMs = 260)
            val settleMsT = elapsedMs(settleStartT)
            val sigChanged = control.uiSignature() != beforeSig
            LifecycleFlightRecorder.recordDecision(0, "PRE_LOOP_CHAIN_TAP", "instant post-open tap \"$tapGoalTarget\"")
            LifecycleFlightRecorder.recordAction(
              command = "tap ${el.index}",
              resolvedElement = el,
              status = "OK",
              actionMs = tapMs,
              settleMs = settleMsT,
              uiDiff = "uiChanged=$sigChanged",
            )
            if (sigChanged || el.editable) {
              perf.mode = "instant"
              perf.addInstantHit()
              InstantGrammar.recordExecuted(quickTap)
              history.add("tap ${el.index} (${el.label}) -> ok")
              log("\u26A1 instant chain: tap \"${el.label}\" -> ok")
              completed = true
              return true
            }
          }
        }
      }
      if (openedLead || urlSubmitted) {
        carryObs = null
      }
      return false
      }
      if (runPreLoopFastPaths()) return

      var eng = engine
      if (eng == null && engineWait != null) {
        log("model loading — waiting\u2026")
        eng = engineWait()
      }
      if (eng == null) { log("model not ready yet"); return }
      val activeEngine = eng
      taskEngine = activeEngine
      taskId = activeEngine.beginTask()
      perf.mode = "vision"

      var actions = 0
      var calls = 0
      var urlEscapeTried = false
      var lastSig = ""
      var repeats = 0
      var note = inAppOffscreenHint
      var prevUiSig: String? = null
      var somCropTop = 0
      var somCropHeight = 0
      var somCropLeft = 0
      var somCropWidth = 0
      var pendingOpticalZoomCenter: Pair<Double, Double>? = null
      var lastOpticalZoomSig = ""
      val actionKeyCounts = mutableMapOf<String, Int>().apply {
        for (k in preExecutedActionKeys) put(k, 2)
      }
      var repeatLoopTripped = false
      val cycleGraph = TuringMachineOracle.StateSpaceCycleGraph()
      var activeStateNodeId = 0L

      suspend fun executeSingleAction(
        a: DiveAction,
        els: List<DiveElement>,
        directTargets: List<DiveElement>,
        focusedField: DiveElement?,
        w: Int,
        h: Int,
        currentTrust: Int,
        failedHere: MutableSet<String>,
      ): StepOutcome {
        val key = when (a) {
          is DiveAction.Open -> "open:" + a.app.lowercase()
          is DiveAction.OpenApp -> "open_app:" + a.app.lowercase()
          is DiveAction.TapText -> "tap_text:" + a.label.lowercase()
          is DiveAction.Tap -> "tap:" + (els.firstOrNull { it.index == a.index }?.let { it.label.ifBlank { "#${a.index}" } } ?: "#${a.index}")
          is DiveAction.TapPoint -> "tap_xy:" + (a.x.toInt() / 50) + "," + (a.y.toInt() / 50)
          is DiveAction.Type -> "type:" + a.text
          is DiveAction.Copy -> "copy:${a.index ?: a.pattern.name}"
          is DiveAction.Paste -> "paste:${a.index ?: "focused"}"
          is DiveAction.Clear -> "clear:${a.index ?: "focused"}"
          is DiveAction.ReplaceText -> "replace:${a.index ?: "focused"}:${a.text}"
          is DiveAction.LongPress -> "long_press:${a.index}"
          is DiveAction.Share -> "share:${a.targetApp.orEmpty()}"
          is DiveAction.SearchQuery -> "search:${a.query.lowercase()}"
          is DiveAction.Zoom -> "zoom:${a.index ?: "${a.x.toInt() / 80},${a.y.toInt() / 80}"}"
          DiveAction.Enter -> "enter"
          DiveAction.Home -> "home"
          DiveAction.Back -> "back"
          DiveAction.Recents -> "recents"
          is DiveAction.ScrollToEdge -> if (a.toBottom) "scroll_bottom" else "scroll_top"
          is DiveAction.Swipe -> "swipe:" + a.dir
          else -> ""
        }
        if (key.isNotEmpty() && (failedHere.contains(key) || (activeStateNodeId != 0L && cycleGraph.isDeadEdge(activeStateNodeId, key)))) {
          perf.addSkipped()
          LifecycleFlightRecorder.recordAction(command = key, status = "SKIPPED_ALREADY_FAILED")
          history.add("$key -> skipped (already failed or closed a state cycle)")
          log(history.last())
          if (note.isEmpty()) {
            note = "Note: a failed or cycling step ($key) was pruned. Pick a DIFFERENT control or route."
          }
          return StepOutcome(false, false, false, currentTrust, null)
        }
        val priorKeyCount = actionKeyCounts[key] ?: 0
        if (exceedsRepeatTapCap(key, priorKeyCount, effective)) {
          perf.addSkipped()
          perf.addStuck()
          repeatLoopTripped = true
          failureDiagnostic = "Repeated action loop on $key (already ran ${priorKeyCount}x)"
          LifecycleFlightRecorder.recordAction(command = key, status = "SKIPPED_REPEAT_LOOP")
          history.add("$key -> stopped (repeated ${priorKeyCount}x without finishing)")
          log(history.last())
          return StepOutcome(false, false, false, currentTrust, null)
        }
        if (key.isNotEmpty()) {
          actionKeyCounts[key] = priorKeyCount + 1
        }

        val settleBeforeAct = perf.recordedSettleMs()
        val actionStart = SystemClock.elapsedRealtimeNanos()
        var capturedOutcome: StepOutcome? = null
        var actionTargetDetail = ""
        try {
          val builtOutcome = when (a) {
            is DiveAction.Done -> {
              completed = true
              log("done: ${a.summary}")
              StepOutcome(true, false, true, currentTrust, null)
            }
            is DiveAction.Say -> {
              lastAnswer = a.text
              log("say: ${a.text}")
              history.add("say -> shown")
              StepOutcome(true, false, false, currentTrust, null)
            }
            is DiveAction.Tap -> {
              val el = els.firstOrNull { it.index == a.index }
              val shownLabel = el?.label?.takeIf { it.isNotEmpty() } ?: el?.identifier ?: ""
              val alreadySearched = actionKeyCounts.keys.any { it.startsWith("search:") }
              if (el != null && InAppTabResolver.isUnrelatedPersonRowTap(explicitChatTarget, el)) {
                failedHere.add(key)
                history.add("tap ${a.index} ($shownLabel) -> blocked (unrelated contact; target is \"$explicitChatTarget\")")
                note = "Note: Blocked tapping unrelated row \"$shownLabel\" because the requested target is \"$explicitChatTarget\". Use search \"$explicitChatTarget\" or swipe up to scroll."
                log(history.last())
                StepOutcome(false, false, false, currentTrust, el)
              } else if (el != null && alreadySearched && el.editable && ControlService.isSearchOrAddressField(el)) {
                failedHere.add(key)
                history.add("tap ${a.index} ($shownLabel) -> blocked (search query already entered; tap a result row below instead)")
                note = "Note: Do NOT tap the search input field (#${a.index}) again — tap the matching result row below the search bar."
                log(history.last())
                StepOutcome(false, false, false, currentTrust, el)
              } else {
                tapRisky(el)?.let { warnRiskyGo(it, history) }
                val ok = if (el != null) control.clickElement(el) else false
                actions++
                history.add("tap ${a.index} ($shownLabel) -> ${if (ok) "ok" else "failed"}")
                if (!ok) failedHere.add(key)
                log(history.last())
                if (ok && el != null) {
                  InstantGrammar.recordExecuted(InstantGrammar.InstantOp.TapElement(el))
                }
                if (ok && el != null && !el.editable && directTargets.any { it.index == el.index }) {
                  alreadyTapped.add(normalizeLabel(el.label))
                  alreadyTapped.add(normalizeLabel(el.label.substringBefore(" \u00B7 ")))
                }
                if (ok && el != null && el.editable) {
                  control.awaitFocusedEditable(320)
                }
                var finished = false
                if (isSendControl(el) && ok) {
                  var leftover = control.focusedEditable()?.value
                  for (poll in 0 until 3) {
                    if (leftover.isNullOrBlank()) break
                    delay(80)
                    leftover = control.focusedEditable()?.value
                  }
                  finished = finishIfSent(true, true, leftover)
                }
                val nextTrust = if (el != null && el.editable) 1 else 2
                StepOutcome(ok, ok, finished, nextTrust, el)
              }
            }
            is DiveAction.TapText -> {
              val target = control.findElementByLabel(a.label)
              if (target != null && InAppTabResolver.isUnrelatedPersonRowTap(explicitChatTarget, target)) {
                failedHere.add(key)
                history.add("tap_text \"${a.label}\" -> blocked (unrelated contact; target is \"$explicitChatTarget\")")
                note = "Note: Blocked tapping unrelated row \"${target.label}\" because the requested target is \"$explicitChatTarget\". Use search \"$explicitChatTarget\" or swipe up."
                log(history.last())
                StepOutcome(false, false, false, currentTrust, target)
              } else {
                tapRisky(target)?.let { warnRiskyGo(it, history) }
                val ok = if (target != null) control.clickElement(target) else false
                actions++
                history.add("tap_text \"${a.label}\" -> ${if (ok) "ok" else "failed"}")
                if (!ok) failedHere.add(key)
                log(history.last())
                if (ok && target != null) {
                  InstantGrammar.recordExecuted(InstantGrammar.InstantOp.TapElement(target))
                }
                if (ok && target != null && !target.editable && directTargets.any { it.label.equals(target.label, true) }) {
                  alreadyTapped.add(normalizeLabel(target.label))
                  alreadyTapped.add(normalizeLabel(target.label.substringBefore(" \u00B7 ")))
                }
                if (ok && target != null && target.editable) {
                  control.awaitFocusedEditable(320)
                }
                var finished = false
                if (isSendControl(target) && ok) {
                  var leftover = control.focusedEditable()?.value
                  for (poll in 0 until 3) {
                    if (leftover.isNullOrBlank()) break
                    delay(80)
                    leftover = control.focusedEditable()?.value
                  }
                  finished = finishIfSent(true, true, leftover)
                }
                val nextTrust = if (target != null && target.editable) 1 else 2
                StepOutcome(ok, ok, finished, nextTrust, target)
              }
            }
            is DiveAction.TapPoint -> {
              val effCropH = somCropHeight.takeIf { it > 0 } ?: h
              val effCropW = somCropWidth.takeIf { it > 0 } ?: w
              val near = control.elementNear(
                els = els,
                x = a.x,
                y = a.y,
                tol = 100,
                cropTop = somCropTop,
                cropHeight = effCropH,
                cropLeft = somCropLeft,
                cropWidth = effCropW,
              )
              tapRisky(near)?.let { warnRiskyGo(it, history) }
              val (tapX, tapY) = ControlService.unprojectSomPoint(
                normX = a.x,
                normY = a.y,
                fullW = w,
                fullH = h,
                cropTop = somCropTop,
                cropHeight = effCropH,
                cropLeft = somCropLeft,
                cropWidth = effCropW,
              )
              actionTargetDetail = "px@${tapX.toInt()},${tapY.toInt()} (norm=${a.x.toInt()},${a.y.toInt()})"
              val ok = control.tap(tapX, tapY)
              actions++
              history.add("tap_xy ${a.x.toInt()},${a.y.toInt()} -> ${if (ok) "ok" else "failed"}")
              if (!ok) failedHere.add(key)
              log(history.last())
              var finished = false
              if (isSendControl(near) && ok) {
                var leftover = control.focusedEditable()?.value
                for (poll in 0 until 3) {
                  if (leftover.isNullOrBlank()) break
                  delay(80)
                  leftover = control.focusedEditable()?.value
                }
                finished = finishIfSent(true, true, leftover)
              }
              val nextTrust = when {
                near == null -> currentTrust
                near.editable -> 1
                else -> 2
              }
              StepOutcome(ok, ok, finished, nextTrust, near)
            }
            is DiveAction.Type -> {
              if (isBareCompose) {
                completed = true
                log("done: compose screen ready")
                StepOutcome(true, false, true, currentTrust, focusedField)
              } else {
                val ok = control.typeText(a.text)
                actions++
                history.add("type \"${a.text.take(32)}\" -> ${if (ok) "ok" else "failed"}")
                if (!ok) failedHere.add(key)
                log(history.last())
                if (ok) lastTyped = a.text
                StepOutcome(ok, ok, false, 1, focusedField)
              }
            }
            DiveAction.Enter -> {
              val willCommit = commitsOnReturn(els) || (sendGoal != null && payloadMatches(sendGoal, lastTyped))
              if (commitsOnReturn(els)) warnRiskyGo("Send with the Return key", history)
              val ok = control.pressEnter()
              actions++
              history.add("enter -> ${if (ok) "ok" else "failed"}")
              log(history.last())
              if (ok) InstantGrammar.recordExecuted(InstantGrammar.InstantOp.PressEnter)
              val finished = finishIfSent(willCommit, ok, control.focusedEditable()?.value)
              if (!ok) failedHere.add(key)
              StepOutcome(ok, ok, finished, 2, focusedField)
            }
            is DiveAction.Swipe -> {
              val ok = control.swipe(a.dir, w, h)
              actions++
              history.add("swipe ${a.dir} -> ${if (ok) "ok" else "failed"}")
              if (!ok) failedHere.add(key)
              log(history.last())
              if (ok) InstantGrammar.recordScroll(a.dir, 1.0f)
              StepOutcome(ok, ok, false, 2, null)
            }
            DiveAction.Home -> {
              val ok = control.goHome()
              actions++
              history.add("home -> ${if (ok) "ok" else "failed"}")
              if (!ok) failedHere.add(key)
              log(history.last())
              StepOutcome(ok, ok, false, 2, null)
            }
            DiveAction.Back -> {
              val ok = control.goBack()
              actions++
              history.add("back -> ${if (ok) "ok" else "failed"}")
              if (!ok) failedHere.add(key)
              log(history.last())
              if (ok) InstantGrammar.recordExecuted(InstantGrammar.InstantOp.Back)
              StepOutcome(ok, ok, false, 2, null)
            }
            DiveAction.Recents -> {
              val ok = control.openRecents()
              actions++
              history.add("recents -> ${if (ok) "ok" else "failed"}")
              if (!ok) failedHere.add(key)
              log(history.last())
              if (ok) InstantGrammar.recordExecuted(InstantGrammar.InstantOp.Recents)
              StepOutcome(ok, ok, false, 2, null)
            }
            is DiveAction.ScrollToEdge -> {
              val ok = control.scrollToEdge(
                toBottom = a.toBottom,
                sinceElapsed = taskStartElapsed,
                shouldStop = { stopped },
              )
              actions++
              val tag = if (a.toBottom) "scroll_bottom" else "scroll_top"
              history.add("$tag -> ${if (ok) "ok" else "failed"}")
              if (!ok) failedHere.add(key)
              log(history.last())
              StepOutcome(ok, ok, false, 2, null)
            }
            is DiveAction.Copy -> {
              val copied = control.copyFromScreen(els, focusedField, a.index, a.pattern)
              val ok = copied != null
              actions++
              history.add("copy ${a.index ?: a.pattern.name.lowercase()} -> ${if (copied != null) "ok (${copied.length} chars)" else "failed"}")
              if (!ok) failedHere.add(key)
              log(history.last())
              StepOutcome(ok, ok, false, currentTrust, null)
            }
            is DiveAction.Paste -> {
              val ok = control.pasteText(els, a.index)
              actions++
              history.add("paste ${a.index ?: ""} -> ${if (ok) "ok" else "failed"}".replace("  ", " "))
              if (!ok) failedHere.add(key)
              log(history.last())
              if (ok) lastTyped = Scratchpad.readIfFresh() ?: lastTyped
              StepOutcome(ok, ok, false, 1, focusedField)
            }
            is DiveAction.Clear -> {
              val ok = control.clearFieldText(els, a.index)
              actions++
              history.add("clear ${a.index ?: ""} -> ${if (ok) "ok" else "failed"}".replace("  ", " "))
              if (!ok) failedHere.add(key)
              log(history.last())
              StepOutcome(ok, ok, false, 1, focusedField)
            }
            is DiveAction.ReplaceText -> {
              val ok = control.replaceFieldText(a.text, els, a.index)
              actions++
              history.add("replace \"${a.text.take(32)}\" -> ${if (ok) "ok" else "failed"}")
              if (!ok) failedHere.add(key)
              log(history.last())
              if (ok) lastTyped = a.text
              StepOutcome(ok, ok, false, 1, focusedField)
            }
            is DiveAction.LongPress -> {
              val el = els.firstOrNull { it.index == a.index }
              val ok = if (el != null) control.longPressElement(el) else false
              actions++
              val shownLabel = el?.label?.takeIf { it.isNotEmpty() } ?: el?.identifier ?: ""
              history.add("long_press ${a.index} ($shownLabel) -> ${if (ok) "ok" else "failed"}")
              if (!ok) failedHere.add(key)
              log(history.last())
              StepOutcome(ok, ok, false, 2, el)
            }
            is DiveAction.Share -> {
              val ok = control.shareCurrentContent(els, focusedField, a.targetApp)
              actions++
              val suffix = a.targetApp?.let { " \"$it\"" }.orEmpty()
              history.add("share$suffix -> ${if (ok) "ok" else "failed"}")
              if (!ok) failedHere.add(key)
              log(history.last())
              StepOutcome(ok, ok, false, 2, null)
            }
            is DiveAction.SearchQuery -> {
              val shouldSubmitIme = control.foregroundHandlesWebLinks() || explicitChatTarget == null
              val ok = control.executeCompoundSearch(a.query, els, focusedField, submitIme = shouldSubmitIme)
              actions++
              history.add("search \"${a.query.take(36)}\" -> ${if (ok) "ok" else "failed (no search bar on screen)"}")
              if (!ok) {
                failedHere.add(key)
                note = "Note: No Search bar exists on this screen (you may be inside an open thread/detail view). Emit back once to return to the main list with Search, and NEVER type \"${a.query}\" into a Message compose field."
              }
              log(history.last())
              if (ok) lastTyped = a.query
              StepOutcome(ok, ok, false, 2, null)
            }
            is DiveAction.Zoom -> {
              val effW = w.coerceAtLeast(1)
              val effH = h.coerceAtLeast(1)
              val targetEl = a.index?.let { idx -> els.firstOrNull { it.index == idx } }
              val (zx, zy) = if (targetEl != null) {
                ((targetEl.cx * 1000.0 / effW).coerceIn(0.0, 1000.0)) to
                  ((targetEl.cy * 1000.0 / effH).coerceIn(0.0, 1000.0))
              } else {
                val effCropH = somCropHeight.takeIf { it > 0 } ?: effH
                val effCropW = somCropWidth.takeIf { it > 0 } ?: effW
                val (px, py) = ControlService.unprojectSomPoint(
                  normX = a.x,
                  normY = a.y,
                  fullW = effW,
                  fullH = effH,
                  cropTop = somCropTop,
                  cropHeight = effCropH,
                  cropLeft = somCropLeft,
                  cropWidth = effCropW,
                )
                ((px * 1000.0 / effW).coerceIn(0.0, 1000.0)) to
                  ((py * 1000.0 / effH).coerceIn(0.0, 1000.0))
              }
              pendingOpticalZoomCenter = zx to zy
              failedHere.add(key)
              history.add("zoom ${a.index ?: "${zx.toInt()},${zy.toInt()}"} -> 1:1 native optical crop ready")
              log(history.last())
              StepOutcome(true, false, false, 2, targetEl)
            }
            is DiveAction.OpenApp -> {
              val curFgPkg = control.foregroundPackage().orEmpty()
              val curFgLabel = try { control.foregroundLabel() } catch (_: Exception) { "" }
              val targetPkg = control.findLauncherAppPackage(a.app)
              if (!control.isForegroundHomeLauncher() && isRedundantSameAppLaunch(a.app, curFgPkg, curFgLabel, effective, targetPkg)) {
                failedHere.add(key)
                history.add("open_app \"${a.app}\" -> blocked (already open; pick the target app matching the instruction)")
                if (note.isEmpty()) {
                  note = "Note: \"$curFgLabel\" is already open. Pick a DIFFERENT app from Installed apps matching \"$effective\"."
                }
                log(history.last())
                StepOutcome(false, false, false, currentTrust, null)
              } else {
                log("requesting open_app: ${a.app}")
                if (!confirmOpen(a.app)) {
                  history.add("open_app \"${a.app}\" -> cancelled by user")
                  log("open cancelled")
                  StepOutcome(false, false, false, currentTrust, null)
                } else {
                  val ok = control.openApp(a.app)
                  actions++
                  history.add("open_app \"${a.app}\" -> ${if (ok) "ok" else "failed"}")
                  if (!ok) failedHere.add(key)
                  log(history.last())
                  StepOutcome(ok, ok, false, 2, null)
                }
              }
            }
            is DiveAction.Open -> {
              val onHome = control.isForegroundHomeLauncher()
              val fgLabel = try { control.foregroundLabel() } catch (_: Exception) { "" }
              val isUrlTarget = extractUrl(a.app) != null
              if (!onHome && !isUrlTarget && !InAppTabResolver.hasExplicitAppWord(effective)) {
                val inAppHit = InAppTabResolver.findBestInAppControl(a.app, els, fgLabel)
                if (inAppHit != null && inAppHit.first.actionable) {
                  val el = inAppHit.first
                  val ok = control.clickElement(el)
                  actions++
                  history.add("tap ${el.index} (${el.label}) [in-app priority] -> ${if (ok) "ok" else "failed"}")
                  log(history.last())
                  return@executeSingleAction StepOutcome(ok, ok, false, 2, el)
                }
                if (!InAppTabResolver.mayLaunchExternalApp(effective, onHome, els, fgLabel)) {
                  failedHere.add(key)
                  history.add("open \"${a.app}\" -> blocked (stay inside $fgLabel; use in-app tab or search)")
                  log(history.last())
                  return@executeSingleAction StepOutcome(false, false, false, currentTrust, null)
                }
              }
              log("requesting open: ${a.app}")
              if (!confirmOpen(a.app)) {
                history.add("open \"${a.app}\" -> cancelled by user")
                log("open cancelled")
                StepOutcome(false, false, false, currentTrust, null)
              } else {
                val ok = control.openApp(a.app)
                actions++
                history.add("open \"${a.app}\" -> ${if (ok) "ok" else "failed"}")
                if (!ok) failedHere.add(key)
                log(history.last())
                if (ok && taskUrl != null && isUrlTarget) {
                  urlSubmitted = true
                  urlDirectTried = true
                }
                StepOutcome(ok, ok, false, 2, null)
              }
            }
            is DiveAction.Confirm -> {
              warnRiskyGo(a.what, history)
              StepOutcome(true, false, false, currentTrust, null)
            }
            is DiveAction.Wait -> {
              history.add("wait ${a.seconds}s -> skipped (flash mode)")
              StepOutcome(true, false, false, currentTrust, null)
            }
          }
          capturedOutcome = builtOutcome
          return builtOutcome
        } finally {
          val actElapsed = elapsedMs(actionStart)
          val nestedSettle = (perf.recordedSettleMs() - settleBeforeAct).coerceAtLeast(0.0)
          val pureActMs = (actElapsed - nestedSettle).coerceAtLeast(0.0)
          perf.addAction(actElapsed, nestedSettle)
          if (a !is DiveAction.Confirm && a !is DiveAction.Wait) {
            val resolvedForTrace = capturedOutcome?.resolvedElement ?: when (a) {
              is DiveAction.Tap -> els.firstOrNull { it.index == a.index }
              is DiveAction.LongPress -> els.firstOrNull { it.index == a.index }
              is DiveAction.Type, is DiveAction.Paste, is DiveAction.Clear, is DiveAction.ReplaceText, DiveAction.Enter -> focusedField
              else -> null
            }
            val detail = actionTargetDetail.ifBlank {
              when (a) {
                is DiveAction.TapText -> "label=\"${a.label}\""
                is DiveAction.OpenApp -> "app=\"${a.app}\""
                is DiveAction.Open -> "target=\"${a.app}\""
                is DiveAction.SearchQuery -> "query=\"${a.query.take(32)}\""
                is DiveAction.Swipe -> "swipe=${a.dir}"
                is DiveAction.ScrollToEdge -> if (a.toBottom) "edge=bottom" else "edge=top"
                is DiveAction.Copy -> "copy=${a.index ?: a.pattern.name.lowercase()}"
                DiveAction.Home -> "global=HOME"
                DiveAction.Back -> "global=BACK"
                DiveAction.Recents -> "global=RECENTS"
                else -> ""
              }
            }
            val lastHist = history.lastOrNull().orEmpty()
            val actOk = !lastHist.endsWith("-> failed") && !lastHist.contains("cancelled") && !lastHist.contains("blocked")
            LifecycleFlightRecorder.recordAction(
              command = key.ifEmpty { a::class.simpleName ?: "action" },
              resolvedElement = resolvedForTrace,
              status = if (actOk) "OK" else "FAILED",
              actionMs = pureActMs,
              settleMs = nestedSettle,
              targetDetail = detail,
            )
          }
        }
      }



      // Persist failed & no-op action keys across calls per UI signature so we NEVER spam repeats.
      val failedByScreen = mutableMapOf<String, MutableSet<String>>()
      val contextTracker = IncrementalContextTracker()
      var noProgressStreak = 0
      var prevDistilledCtx: EngramContext? = null
      var prevDistilledPostHash: Long = 0L

      fun recordAndLinkStep(
        ctx: EngramContext,
        action: DiveAction,
        target: DiveElement?,
        targets: List<DiveElement>,
        w: Int,
        h: Int,
        postHash: Long,
      ) {
        if (UiEngram.recordTransition(ctx, action, target, targets, w, h, postHash)) {
          perf.addEngramWrite()
          val prevCtx = prevDistilledCtx
          if (prevCtx != null && prevDistilledPostHash != 0L) {
            UiEngram.linkMacroStep(prevCtx, ctx, prevDistilledPostHash)
          }
          prevDistilledCtx = ctx
          prevDistilledPostHash = postHash
        }
      }

      while (!stopped && !repeatLoopTripped && actions < 22 && calls < 10) {
        if (control.didUserInterveneSince(taskStartElapsed)) {
          userIntervened = true
          dismissed = true
          return
        }

        prevUiSig?.let { control.awaitSettled(it) }
        prevUiSig = null
        val existingCarry = carryObs
        val obs: ControlService.ObservedTree = if (existingCarry != null) {
          carryObs = null
          perf.addObserve(initialObserveMs)
          existingCarry
        } else {
          val treeStart = SystemClock.elapsedRealtimeNanos()
          val freshObs = control.observeTreeFast()
          if (freshObs.fromSpeculativeCache) perf.addSpeculativeObsHit()
          perf.addObserve(elapsedMs(treeStart))
          freshObs
        }
        val els = obs.elements

        val baseW = control.screenWidth
        val baseH = control.screenHeight
        val focusedField = obs.focused

        if (taskUrl != null && !urlSubmitted && !urlDirectTried) {
          val pkg = control.foregroundPackage()
          if (pkg != null && control.handlesWebLinks(pkg)) {
            urlDirectTried = true
            val settleBeforeUrl = perf.recordedSettleMs()
            val urlStart = SystemClock.elapsedRealtimeNanos()
            val ok = control.openUrl(taskUrl, pkg)
            val urlMs = elapsedMs(urlStart)
            val nestedSettle = (perf.recordedSettleMs() - settleBeforeUrl).coerceAtLeast(0.0)
            perf.addAction(urlMs, nestedSettle)
            actions++
            LifecycleFlightRecorder.recordDecision(calls, "LOOP_FAST_URL", "openUrl \"$taskUrl\" in ${pkg.substringAfterLast('.')}")
            LifecycleFlightRecorder.recordAction(
              command = "open_url \"$taskUrl\"",
              status = if (ok) "OK" else "FAILED",
              actionMs = (urlMs - nestedSettle).coerceAtLeast(0.0),
              settleMs = nestedSettle,
              uiDiff = "pkg=${pkg.substringAfterLast('.')}",
              targetDetail = "url=$taskUrl",
            )
            history.add("open URL \"$taskUrl\" in $pkg -> ${if (ok) "ok" else "failed"} (fast path)")
            log(history.last())
            if (ok) {
              urlSubmitted = true
              continue
            }
          }
        }

        somCropTop = 0
        somCropHeight = baseH
        somCropLeft = 0
        somCropWidth = baseW
        val pkg = control.foregroundPackage().orEmpty()
        val batchBeforeSig = control.uiSignature()
        val failedHere = failedByScreen.getOrPut(batchBeforeSig) { mutableSetOf() }

        // Wave 2 #6: Probe L1 header index in ~15us; on an L1 miss, start `takeScreenshot()`
        // immediately in parallel while CPU resolves targets, labels, and Vision KV slot.
        val l1CheckStartNs = SystemClock.elapsedRealtimeNanos()
        val hasL1Candidate = UiEngram.hasAnyL1Hit(
          pkg = pkg,
          elements = els,
          screenW = baseW,
          screenH = baseH,
          prevActions = history,
          instruction = effective,
          precomputedScreenHash = obs.precomputedScreenHash ?: 0L,
        )
        val l1CheckElapsedNs = SystemClock.elapsedRealtimeNanos() - l1CheckStartNs

        var where = "unknown"
        var isBrowser = false
        var directTargets: List<DiveElement> = emptyList()
        var decision: EngramDecision
        var overlappedShotFrame: ControlService.CapturedSomFrame? = null
        val onHomeLauncherNow = control.isForegroundHomeLauncher()
        val inWebBrowserNow = pkg.isNotEmpty() && control.handlesWebLinks(pkg)
        val looksLikeWebDomQuery = inWebBrowserNow && Regex(
          "\\b(?:link|button|icon|article|image|photo|video|menu|banner|checkbox|cookie|accept|close|sign\\s+in|log\\s+in|tab|address|url)\\b",
          RegexOption.IGNORE_CASE,
        ).containsMatchIn(effective)
        val shortMultilingualTextCandidate = calls == 0 && repeats == 0 && note.isEmpty() &&
          !hasConnector && taskUrl == null && !looksLikeWebDomQuery &&
          effective.length <= 40 && effective.split(Regex("\\s+")).size <= 6 &&
          (onHomeLauncherNow || els.count { it.actionable } >= 2 || inWebBrowserNow)
        val installedAppsForPrompt = if (onHomeLauncherNow || shortMultilingualTextCandidate || (calls == 0 && taskUrl == null && effective.length <= 48)) {
          control.installedAppLabelsCsv(80, excludePkg = if (onHomeLauncherNow) null else pkg)
        } else ""

        if (!hasL1Candidate && !shortMultilingualTextCandidate && pendingOpticalZoomCenter == null) {
          val shotOverlapStart = SystemClock.elapsedRealtimeNanos()
          val scoutStage1 = calls == 0 && repeats == 0
          var shotBranchMs = 0.0
          var kvBranchMs = 0.0
          var routeBranchMs = 0.0
          overlappedShotFrame = coroutineScope {
            val rawShotJob: Deferred<Bitmap?> = async(Dispatchers.IO) {
              val t0 = SystemClock.elapsedRealtimeNanos()
              val f = control.captureRawFrame(batchBeforeSig)
              shotBranchMs = elapsedMs(t0)
              f
            }
            val kvPrepJob = async(Dispatchers.IO) {
              val t0 = SystemClock.elapsedRealtimeNanos()
              try { activeEngine.prepareWorkSlot(SYSTEM) } catch (_: Exception) {}
              kvBranchMs = elapsedMs(t0)
            }
            where = try { control.foregroundLabel() } catch (_: Exception) { "unknown" }
            isBrowser = pkg.isNotEmpty() && control.handlesWebLinks(pkg)
            directTargets = visibleInstructionTargets(effective, els, alreadyTapped)
            val routeStartNs = SystemClock.elapsedRealtimeNanos()
            decision = UiEngram.route(
              pkg = pkg,
              elements = els,
              focusedField = focusedField,
              directTargets = directTargets,
              screenW = baseW,
              screenH = baseH,
              prevActions = history,
              instruction = effective,
              isWebBrowser = isBrowser,
              precomputedScreenHash = obs.precomputedScreenHash ?: 0L,
              labeledClickableCount = obs.labeledClickableCount,
            )
            val routeNs = SystemClock.elapsedRealtimeNanos() - routeStartNs
            routeBranchMs = (l1CheckElapsedNs + routeNs) / 1_000_000.0
            perf.addEngramRouteUs(
              (l1CheckElapsedNs + routeNs) / 1_000.0
            )
            val raw = rawShotJob.await()
            kvPrepJob.await()
            if (raw != null) control.annotateWithViewport(raw, els, targetCandidates = directTargets, preferScout = scoutStage1)
            else ControlService.CapturedSomFrame(null, ControlService.computeSomViewport(baseW, baseH, els))
          }
          val overlapWallMs = elapsedMs(shotOverlapStart)
          perf.addObserve(overlapWallMs)
          perf.recordParallelOverlap(
            TuringMachineOracle.ParallelOverlapSample(overlapWallMs, shotBranchMs, kvBranchMs, routeBranchMs),
          )
        } else {
          where = try { control.foregroundLabel() } catch (_: Exception) { "unknown" }
          isBrowser = pkg.isNotEmpty() && control.handlesWebLinks(pkg)
          directTargets = visibleInstructionTargets(effective, els, alreadyTapped)
          val routeStartNs = SystemClock.elapsedRealtimeNanos()
          decision = UiEngram.route(
            pkg = pkg,
            elements = els,
            focusedField = focusedField,
            directTargets = directTargets,
            screenW = baseW,
            screenH = baseH,
            prevActions = history,
            instruction = effective,
            isWebBrowser = isBrowser,
            precomputedScreenHash = obs.precomputedScreenHash ?: 0L,
            labeledClickableCount = obs.labeledClickableCount,
          )
          perf.addEngramRouteUs(
            (l1CheckElapsedNs + (SystemClock.elapsedRealtimeNanos() - routeStartNs)) / 1_000.0
          )
        }

        // ---------------- LANE A: UI-ENGRAM REFLEX + MULTI-STEP MACRO-CHAIN BURST (0 GPU) ----------------
        suspend fun runLaneA(): Int {
          if (!(decision.lane == EngramLane.REFLEX &&
            decision.action != null &&
            repeats == 0 &&
            note.isEmpty())
          ) return 0
          var curDecision: EngramDecision? = decision
          var curEls = els
          var curFocused = focusedField
          var curDirect = directTargets
          var stepBeforeSig = batchBeforeSig
          var macroBurstCount = 0
          var anyReflexAdvanced = false

          while (curDecision != null &&
            curDecision.action != null &&
            macroBurstCount < 3 &&
            !stopped &&
            actions < 22
          ) {
            if (control.didUserInterveneSince(taskStartElapsed)) {
              userIntervened = true
              dismissed = true
              return 3
            }
            val activeDec = curDecision
            val activeAct = activeDec.action ?: break
            val pct = (activeDec.gate * 100).toInt()
            LifecycleFlightRecorder.recordDecision(
              callIndex = calls,
              tier = if (macroBurstCount == 0) "LANE_A_REFLEX" else "LANE_A_MACRO",
              detail = "gate=${pct}% step=${macroBurstCount + 1} hint=\"${activeDec.priorHint}\"",
              rawOutput = activeAct.toString(),
            )
            if (macroBurstCount == 0) {
              log("\u26A1 engram reflex (${pct}%): ${activeDec.priorHint}")
            } else {
              log("\u26A1 engram macro #${macroBurstCount + 1} (${pct}%): ${activeDec.priorHint}")
            }
            val stepFailedSet = failedByScreen.getOrPut(stepBeforeSig) { mutableSetOf() }
            val outcome = executeSingleAction(
              a = activeAct,
              els = curEls,
              directTargets = curDirect,
              focusedField = curFocused,
              w = baseW,
              h = baseH,
              currentTrust = 0,
              failedHere = stepFailedSet,
            )
            val tappedTarget = outcome.resolvedElement ?: activeDec.targetElement
            if (outcome.finishedTask) {
              perf.addEngramReflex()
              if (macroBurstCount > 0) perf.addMacroReflexHit()
              perf.mode = if (calls == 0) "engram" else "hybrid"
              val settledObs = control.peekSettledOrSnapshot()
              val postHash = settledObs.precomputedScreenHash ?: UiEngram.canonicalScreenHash(
                control.foregroundPackage().orEmpty(),
                settledObs.elements,
                baseW,
                baseH,
              )
              recordAndLinkStep(activeDec.context, activeAct, tappedTarget, curDirect, baseW, baseH, postHash)
              return 3
            }
            if (!outcome.ok) {
              UiEngram.recordFailure(activeDec.matchedFingerprint, activeDec.matchedOrder)
              break
            }
            control.awaitSettled(stepBeforeSig, minWaitMs = 45, maxWaitMs = 260)
            val afterSig = control.uiSignature()
            if (afterSig == stepBeforeSig) {
              UiEngram.recordFailure(activeDec.matchedFingerprint, activeDec.matchedOrder)
              break
            }
            anyReflexAdvanced = true
            perf.addEngramReflex()
            if (macroBurstCount > 0) perf.addMacroReflexHit()
            perf.mode = if (calls == 0) "engram" else "hybrid"
            val postTreeStart = SystemClock.elapsedRealtimeNanos()
            val postObs = control.peekSettledOrSnapshot()
            if (postObs.fromSpeculativeCache) perf.addSpeculativeObsHit()
            perf.addObserve(elapsedMs(postTreeStart))
            val postEls = postObs.elements
            val postPkg = control.foregroundPackage().orEmpty()
            val postHash = postObs.precomputedScreenHash
              ?: UiEngram.canonicalScreenHash(postPkg, postEls, baseW, baseH)
            recordAndLinkStep(activeDec.context, activeAct, tappedTarget, curDirect, baseW, baseH, postHash)

            // Freefall Fast Decider "done?": skip redundant 1.5s VLM confirmation after terminal tap, bare compose, or single-clause OS/app action!
            if (isBareCompose || matchesTapGoal(tapGoalTarget, tappedTarget) ||
              isTerminalSingleClauseAction(activeAct, hasConnector, taskUrl)
            ) {
              completed = true
              log("done: ${activeDec.priorHint.ifBlank { tappedTarget?.label ?: "completed" }}")
              return 3
            }

            macroBurstCount += 1
            if (macroBurstCount >= 3 || stopped) break
            val postFocused = postObs.focused
            val postDirect = visibleInstructionTargets(effective, postEls, alreadyTapped)
            val postBrowser = postPkg.isNotEmpty() && control.handlesWebLinks(postPkg)
            val macroRouteStartNs = SystemClock.elapsedRealtimeNanos()
            val nextMacro = UiEngram.followMacroStep(
              expectedPostHash = activeDec.expectedPostHash,
              macroNextFp = activeDec.macroNextFp,
              macroNextOrder = activeDec.macroNextOrder,
              pkg = postPkg,
              elements = postEls,
              focusedField = postFocused,
              directTargets = postDirect,
              screenW = baseW,
              screenH = baseH,
              prevActions = history,
              instruction = effective,
              isWebBrowser = postBrowser,
              precomputedScreenHash = postHash,
              labeledClickableCount = postObs.labeledClickableCount,
            )
            perf.addEngramRouteUs((SystemClock.elapsedRealtimeNanos() - macroRouteStartNs) / 1_000.0)
            if (nextMacro != null) {
              curDecision = nextMacro
              curEls = postEls
              curFocused = postFocused
              curDirect = postDirect
              stepBeforeSig = afterSig
            } else {
              // Carry already-observed postEls into the next outer loop iteration (0 redundant tree walk!)
              carryObs = ControlService.ObservedTree(
                elements = postEls,
                focused = postFocused,
                precomputedScreenHash = postHash,
                fromSpeculativeCache = false,
              )
              curDecision = null
            }
          }

          if (anyReflexAdvanced) {
            return 1
          }
          log("engram reflex stalled \u2014 escalating to vision")
          return 0
        }
        when (runLaneA()) {
          1 -> continue
          3 -> return
        }

        // Principle 4 (Two-Stream Vision) + Principle 5 (Visual Permanence): skip Vision ViT when all controls are labeled or screen was just seen.
        val twoStream = BioVision.classifyTwoStream(els, isBrowser, directTargets)
        val permanenceHit = VisualPermanenceCache.recallIfFresh(pkg, decision.context.screenHash)
        val bioSkipVision = twoStream.canSkipVisionWhat || permanenceHit != null

        // ---------------- LANE B: UI-ENGRAM + UNIVERSAL MULTILINGUAL + TWO-STREAM TEXT-ONLY GEMMA ----------------
        suspend fun runLaneB(): Int {
          val tryLaneB = (decision.lane == EngramLane.TEXT_LLM || (decision.lane == EngramLane.VISION_VLM && (shortMultilingualTextCandidate || bioSkipVision))) &&
            repeats == 0 &&
            note.isEmpty() &&
            calls < 12 &&
            actions < 25
          if (!tryLaneB) return 0
          val textNote = note
          note = ""
          val laneBElements = decision.prunedElements.ifEmpty {
            UiEngram.pruneElementsForTextLane(
              elements = els,
              priorTarget = decision.targetElement,
              directTargets = directTargets,
              focusedField = focusedField,
              queryVec = decision.context.queryVec,
              maxControls = if (onHomeLauncherNow) 20 else 36,
              queryVecInt8 = decision.context.queryVecInt8,
            )
          }
          val laneBBudget = if (shortMultilingualTextCandidate && sendGoal == null) {
            LANE_B_FAST_MAX_TOKENS
          } else {
            laneBMaxTokens(
              hasDirectTarget = directTargets.isNotEmpty(),
              engramGate = decision.gate,
              payloadSlot = decision.context.payloadSlot,
              hasSendGoal = sendGoal != null,
            )
          }
          val textDelta = contextTracker.computeAndRecord(
            pkg = pkg,
            elements = laneBElements,
            focused = focusedField,
            directTargets = directTargets,
            convEpoch = activeEngine.currentWorkEpoch,
          )
          val idleSys = if (history.isEmpty() && !textDelta.useDelta && permanenceHit == null) {
            activeEngine.getIdlePrefilledSystemIfMatch(pkg, decision.context.screenHash)
          } else null
          val idleCoversTargets = idleSys != null && (
            els.count { it.actionable } <= IdleScreenPrefiller.MAX_IDLE_CONTROLS ||
              (directTargets.isNotEmpty() && directTargets.all { it.index in activeEngine.idlePrefilledIndices })
          )
          val activeTextSys = if (idleCoversTargets && idleSys != null) idleSys else SYSTEM_TEXT_LANE
          val textUser = if (idleCoversTargets) {
            IdleScreenPrefiller.buildDeltaUserTurnForPrefilledScreen(
              effective = effective,
              directTargets = directTargets,
              alreadyTapped = alreadyTapped,
              engramHint = decision.priorHint,
              engramGate = decision.gate,
              focusedField = focusedField,
              note = textNote,
              installedAppsCsv = if (onHomeLauncherNow) "" else installedAppsForPrompt,
            )
          } else {
            buildUserPrompt(
              effective = effective,
              where = where,
              directTargets = directTargets,
              alreadyTapped = alreadyTapped,
              note = textNote,
              history = history,
              focusedField = focusedField,
              sendGoal = sendGoal,
              hasScreenshot = false,
              engramHint = decision.priorHint,
              engramGate = decision.gate,
              elements = laneBElements,
              w = baseW,
              h = baseH,
              textLane = true,
              installedAppsCsv = installedAppsForPrompt,
              delta = textDelta,
              permanenceNote = permanenceHit?.summary.orEmpty(),
            )
          }
          calls++
          perf.mode = "hybrid"
          val laneBTag = if (idleCoversTargets) "idle-prefilled" else if (textDelta.useDelta) "delta:" + textDelta.deltaElements.size else laneBElements.size.toString()
          val directSummaryB = directTargets.take(2).joinToString(",") { "#${it.index}:${it.label.take(18)}" }
          LifecycleFlightRecorder.recordDecision(
            callIndex = calls,
            tier = "LANE_B_TEXT",
            detail = "gate=${(decision.gate * 100).toInt()}% n=$laneBTag maxTok=$laneBBudget skipVis=${twoStream.canSkipVisionWhat} perm=${permanenceHit != null}" +
              (if (directSummaryB.isNotEmpty()) " targets=[$directSummaryB]" else ""),
          )
          log("\u2026asking model [text-lane ${(decision.gate * 100).toInt()}%, n=$laneBTag, maxTok=$laneBBudget] (call $calls)")

          val textParsed = mutableListOf<DiveAction>()
          var trust = 0
          var mutatedUi = false
          var firstAction: DiveAction? = null
          var firstTarget: DiveElement? = null
          val laneBStartNs = SystemClock.elapsedRealtimeNanos()
          var laneBFirstLineMs = 0.0
          var laneBRawReply = ""

          val textReplyOk = try {
            laneBRawReply = activeEngine.streamTurn(activeTextSys, textUser, image = null, maxTokens = laneBBudget) { rawLine ->
              if (laneBFirstLineMs == 0.0) laneBFirstLineMs = elapsedMs(laneBStartNs)
              val pStart = SystemClock.elapsedRealtimeNanos()
              val act = ActionParser.parseLine(rawLine)
              perf.addParse(elapsedMs(pStart))
              if (act == null) return@streamTurn true
              textParsed.add(act)
              if (stopped || actions >= 25 || control.didUserInterveneSince(taskStartElapsed)) {
                return@streamTurn false
              }
              // Fast Decider "stale?": abort remaining streamed lines if screen jumped mid-batch.
              if (trust > 0 && act !is DiveAction.Type && act !== DiveAction.Enter &&
                act !is DiveAction.Paste && act !is DiveAction.Clear && act !is DiveAction.ReplaceText &&
                control.uiSignature() != batchBeforeSig
              ) {
                perf.addSkipped()
                LifecycleFlightRecorder.recordAction(command = rawLine.trim(), status = "SKIPPED_SCREEN_CHANGED")
                history.add("dropped (screen changed mid-stream) \u2014 re-looking")
                log(history.last())
                return@streamTurn false
              }
              if (!permits(trust, act)) {
                perf.addSkipped()
                LifecycleFlightRecorder.recordAction(command = rawLine.trim(), status = "SKIPPED_TRUST_GATE")
                history.add("dropped (screen may have changed) \u2014 re-looking")
                log(history.last())
                return@streamTurn false
              }
              val out = executeSingleAction(
                a = act,
                els = els,
                directTargets = directTargets,
                focusedField = focusedField,
                w = baseW,
                h = baseH,
                currentTrust = trust,
                failedHere = failedHere,
              )
              if (out.ok && firstAction == null && act !is DiveAction.Confirm && act !is DiveAction.Say) {
                firstAction = act
                firstTarget = out.resolvedElement
              }
              mutatedUi = mutatedUi || out.mutatedUi
              trust = out.nextTrust
              // Immediate action execution: stop GPU decode at 0ms once a terminal single-clause action succeeds!
              val immediateTerminalDone = out.ok && (
                isTerminalSingleClauseAction(act, hasConnector, taskUrl, sendGoal != null) ||
                  matchesTapGoal(tapGoalTarget, out.resolvedElement)
              )
              !immediateTerminalDone && !out.finishedTask && !stopped && !repeatLoopTripped && actions < 25
            }
            true
          } catch (ce: kotlinx.coroutines.CancellationException) {
            val inferTot = elapsedMs(laneBStartNs)
            LifecycleFlightRecorder.completeLatestModelDecision(
              rawOutput = laneBRawReply.ifBlank { "(preempted/cancelled after ${inferTot.toInt()}ms)" },
              firstLineMs = if (laneBFirstLineMs > 0.0) laneBFirstLineMs else inferTot,
              inferMs = inferTot,
            )
            throw ce
          } catch (e: Exception) {
            perf.addModelError()
            LifecycleFlightRecorder.completeLatestModelDecision("ERROR: ${e.message}", laneBFirstLineMs, elapsedMs(laneBStartNs))
            log("text-lane error: ${e.message}")
            false
          }
          if (textReplyOk) {
            val inferTot = elapsedMs(laneBStartNs)
            val fallbackRaw = if (stopped) "(preempted/stopped after ${inferTot.toInt()}ms)" else "(empty)"
            LifecycleFlightRecorder.completeLatestModelDecision(
              rawOutput = laneBRawReply.ifBlank { fallbackRaw },
              firstLineMs = if (laneBFirstLineMs > 0.0) laneBFirstLineMs else inferTot,
              inferMs = inferTot,
            )
          }

          if (control.didUserInterveneSince(taskStartElapsed)) {
            userIntervened = true
            dismissed = true
            return 3
          }

          if (repeatLoopTripped) return 2
          if (completed) {
            val fa = firstAction
            if (fa != null) {
              val settledObs = control.peekSettledOrSnapshot()
              val postHash = settledObs.precomputedScreenHash ?: UiEngram.canonicalScreenHash(
                control.foregroundPackage().orEmpty(),
                settledObs.elements,
                baseW,
                baseH,
              )
              recordAndLinkStep(decision.context, fa, firstTarget, directTargets, baseW, baseH, postHash)
            }
            return 3
          }

          val beforeStateB = TuringMachineOracle.buildStatePoint(
            pkg = pkg,
            onHome = onHomeLauncherNow,
            elements = els,
            focused = focusedField,
            uiSig = batchBeforeSig,
            isModal = control.activeModalBoundsPx() != null,
            screenW = baseW,
            screenH = baseH,
            precomputedHash = decision.context.screenHash,
          )
          activeStateNodeId = beforeStateB.compositeNodeId
          if (textReplyOk && mutatedUi) {
            val settleStartNs = SystemClock.elapsedRealtimeNanos()
            control.awaitSettled(batchBeforeSig)
            val settleElapsed = elapsedMs(settleStartNs)
            val fa = firstAction
            val terminalSingle = isTerminalSingleClauseAction(fa, hasConnector, taskUrl, sendGoal != null)
            val homeAlreadyHere = fa === DiveAction.Home && control.isForegroundHomeLauncher()
            val afterSigB = control.uiSignature()
            val afterPkgB = control.foregroundPackage().orEmpty()
            val nowFocusB = control.focusedEditable()
            val settledObsB = control.peekSettledOrSnapshot()
            val afterStateB = TuringMachineOracle.buildStatePoint(
              pkg = afterPkgB,
              onHome = control.isForegroundHomeLauncher(),
              elements = settledObsB.elements,
              focused = nowFocusB,
              uiSig = afterSigB,
              isModal = control.activeModalBoundsPx() != null,
              screenW = baseW,
              screenH = baseH,
              precomputedHash = settledObsB.precomputedScreenHash,
            )
            val contractB = if (fa != null) {
              val expPkg = when (fa) {
                is DiveAction.OpenApp -> control.findLauncherAppPackage(fa.app)
                is DiveAction.Open -> if (extractUrl(fa.app) == null) control.findLauncherAppPackage(fa.app) else null
                else -> null
              }
              TuringMachineOracle.predictPostCondition(fa, firstTarget, expPkg, isUrlOpen = fa is DiveAction.Open && extractUrl(fa.app) != null)
            } else null
            val verdictB = if (contractB != null) TuringMachineOracle.verifyPostCondition(contractB, true, beforeStateB, afterStateB) else null
            if (verdictB?.contradiction == true) {
              perf.addContradiction()
              TuringMachineOracle.saveFailureOrAnomalyTape(
                context = control,
                reasonTag = "contradiction_${verdictB.kind.name}",
                instruction = effective,
                pkg = pkg,
                promptText = textUser,
                rawReply = laneBRawReply,
                elements = els,
                somBitmap = null,
                evidence = verdictB.evidence,
              )
            }
            val faKeyB = fa?.toString().orEmpty()
            val cycleB = cycleGraph.recordTransition(
              beforeNodeId = beforeStateB.compositeNodeId,
              actionKey = faKeyB,
              afterNodeId = afterStateB.compositeNodeId,
              isRepeatableNavigation = fa is DiveAction.Swipe || fa === DiveAction.Back || fa is DiveAction.ScrollToEdge,
            )
            val acquiredEditableFocusB = (fa != null && firstTarget?.editable == true && nowFocusB != null) ||
              (focusedField == null && nowFocusB != null)
            val uiAdvancedB = verdictB?.contradiction != true && (afterSigB != batchBeforeSig || acquiredEditableFocusB || homeAlreadyHere || (terminalSingle && fa is DiveAction.OpenApp && afterPkgB != pkg))
            val contraSuffixB = if (verdictB?.contradiction == true) " CONTRADICTION:${verdictB.kind}(${verdictB.evidence})" else ""
            LifecycleFlightRecorder.annotateLatestActionDiff(
              uiDiff = "pkg:${pkg.substringAfterLast('.')}->${afterPkgB.substringAfterLast('.')} uiChanged=${afterSigB != batchBeforeSig} focus=${nowFocusB?.label ?: "none"}$contraSuffixB",
              settleMs = settleElapsed,
            )
            if (cycleB.isCycle) {
              perf.addCycleBreak()
              repeatLoopTripped = true
              failureDiagnostic = "State-space cycle broken: ${cycleB.diagnostic}"
              return 2
            }
            if (uiAdvancedB) {
              noProgressStreak = 0
              if (fa is DiveAction.Type || fa is DiveAction.ReplaceText || fa is DiveAction.Paste) cycleGraph.markGoalProgress()
              if (fa != null) {
                recordAndLinkStep(decision.context, fa, firstTarget, directTargets, baseW, baseH, afterStateB.screenHash)
              }
              if (isBareCompose || matchesTapGoal(tapGoalTarget, firstTarget) || terminalSingle) {
                completed = true
                log("done: ${firstTarget?.label ?: fa?.toString() ?: "completed"}")
                return 3
              }
              return 1
            }
          }
          UiEngram.recordFailure(decision.matchedFingerprint, decision.matchedOrder)
          if (stopped || calls >= 12 || actions >= 25) return 2
          log("text-lane made no UI progress \u2014 escalating to vision")
          return 0
        }
        when (runLaneB()) {
          1 -> continue
          2 -> break
          3 -> return
        }

        // ---------------- LANE C: 2-STAGE OPTICAL ZOOM + COARSE-TO-FINE SET-OF-MARK VISION VLM ----------------
        val w = baseW
        val h = baseH
        val curNote = note
        note = ""

        val somFrame: ControlService.CapturedSomFrame
        val user: String
        val visionDelta = contextTracker.computeAndRecord(
          pkg = pkg,
          elements = els,
          focused = focusedField,
          directTargets = directTargets,
          convEpoch = activeEngine.currentWorkEpoch,
        )
        val requestedZoom = pendingOpticalZoomCenter
        pendingOpticalZoomCenter = null
        val preferredVp = BioVision.selectFoveatedViewport(
          srcW = w,
          srcH = h,
          elements = els,
          changedBoxNorm = FrameRing.lastChangedBox,
          modalBoundsPx = control.activeModalBoundsPx(),
          unlabeledElements = twoStream.unlabeledElements,
          targetCandidates = directTargets,
          preferScout = (calls == 0 && repeats == 0),
        )
        if (requestedZoom != null) {
          val zoomStart = SystemClock.elapsedRealtimeNanos()
          lastOpticalZoomSig = batchBeforeSig
          somFrame = coroutineScope {
            val kvPrepJob = async(Dispatchers.IO) {
              try { activeEngine.prepareWorkSlot(SYSTEM) } catch (_: Exception) {}
            }
            val zoomed = control.annotateOpticalZoomFromRaw(els, requestedZoom.first, requestedZoom.second)
            kvPrepJob.await()
            zoomed
          }
          perf.addObserve(elapsedMs(zoomStart))
          val shot = somFrame.bitmap
          somCropTop = if (shot != null) somFrame.viewport.cropTop else 0
          somCropHeight = if (shot != null) somFrame.viewport.cropHeight else h
          somCropLeft = if (shot != null) somFrame.viewport.cropLeft else 0
          somCropWidth = if (shot != null && somFrame.viewport.cropWidth > 0) somFrame.viewport.cropWidth else w
          user = buildUserPrompt(
            effective = effective,
            where = where,
            directTargets = directTargets,
            alreadyTapped = alreadyTapped,
            note = curNote,
            history = history,
            focusedField = focusedField,
            sendGoal = sendGoal,
            hasScreenshot = shot != null,
            engramHint = decision.priorHint,
            engramGate = decision.gate,
            elements = els,
            w = w,
            h = h,
            textLane = false,
            cropTop = somCropTop,
            cropHeight = somCropHeight,
            cropLeft = somCropLeft,
            cropWidth = somCropWidth,
            installedAppsCsv = installedAppsForPrompt,
            delta = visionDelta,
            cropMode = somFrame.viewport.mode,
          )
        } else if (overlappedShotFrame != null) {
          somFrame = overlappedShotFrame
          val shot = somFrame.bitmap
          somCropTop = if (shot != null) somFrame.viewport.cropTop else 0
          somCropHeight = if (shot != null) somFrame.viewport.cropHeight else h
          somCropLeft = if (shot != null) somFrame.viewport.cropLeft else 0
          somCropWidth = if (shot != null && somFrame.viewport.cropWidth > 0) somFrame.viewport.cropWidth else w
          user = buildUserPrompt(
            effective = effective,
            where = where,
            directTargets = directTargets,
            alreadyTapped = alreadyTapped,
            note = curNote,
            history = history,
            focusedField = focusedField,
            sendGoal = sendGoal,
            hasScreenshot = shot != null,
            engramHint = decision.priorHint,
            engramGate = decision.gate,
            elements = els,
            w = w,
            h = h,
            textLane = false,
            cropTop = somCropTop,
            cropHeight = somCropHeight,
            cropLeft = somCropLeft,
            cropWidth = somCropWidth,
            installedAppsCsv = installedAppsForPrompt,
            delta = visionDelta,
            cropMode = somFrame.viewport.mode,
          )
        } else {
          val shotStart = SystemClock.elapsedRealtimeNanos()
          val expectedVp = preferredVp
          var builtPrompt = ""
          somFrame = coroutineScope {
            val rawShotJob: Deferred<Bitmap?> = async(Dispatchers.IO) {
              control.captureRawFrame(batchBeforeSig)
            }
            val kvPrepJob = async(Dispatchers.IO) {
              try { activeEngine.prepareWorkSlot(SYSTEM) } catch (_: Exception) {}
            }
            builtPrompt = buildUserPrompt(
              effective = effective,
              where = where,
              directTargets = directTargets,
              alreadyTapped = alreadyTapped,
              note = curNote,
              history = history,
              focusedField = focusedField,
              sendGoal = sendGoal,
              hasScreenshot = true,
              engramHint = decision.priorHint,
              engramGate = decision.gate,
              elements = els,
              w = w,
              h = h,
              textLane = false,
              cropTop = expectedVp.cropTop,
              cropHeight = expectedVp.cropHeight,
              cropLeft = expectedVp.cropLeft,
              cropWidth = if (expectedVp.cropWidth > 0) expectedVp.cropWidth else w,
              installedAppsCsv = installedAppsForPrompt,
              delta = visionDelta,
              cropMode = expectedVp.mode,
            )
            val raw = rawShotJob.await()
            kvPrepJob.await()
            if (raw != null) control.annotateWithViewport(raw, els, expectedVp)
            else ControlService.CapturedSomFrame(null, expectedVp)
          }
          perf.addObserve(elapsedMs(shotStart))
          val shot = somFrame.bitmap
          somCropTop = if (shot != null) somFrame.viewport.cropTop else 0
          somCropHeight = if (shot != null) somFrame.viewport.cropHeight else h
          somCropLeft = if (shot != null) somFrame.viewport.cropLeft else 0
          somCropWidth = if (shot != null && somFrame.viewport.cropWidth > 0) somFrame.viewport.cropWidth else w
          user = if (shot != null) {
            builtPrompt
          } else {
            buildUserPrompt(
              effective = effective,
              where = where,
              directTargets = directTargets,
              alreadyTapped = alreadyTapped,
              note = curNote,
              history = history,
              focusedField = focusedField,
              sendGoal = sendGoal,
              hasScreenshot = false,
              engramHint = decision.priorHint,
              engramGate = decision.gate,
              elements = els,
              w = w,
              h = h,
              textLane = false,
              delta = visionDelta,
            )
          }
        }
        val shot = somFrame.bitmap
        Log.d(TAG, "user: " + user.replace('\n', ' ').take(240))
        calls++
        LifecycleFlightRecorder.recordDecision(
          callIndex = calls,
          tier = "LANE_C_VISION",
          detail = "crop=${somFrame.viewport.mode.name} vp=${somFrame.viewport.dstW}x${somFrame.viewport.dstH} " +
            "diff=${(FrameRing.lastVisualDiffPct * 10).toInt() / 10.0}% delta=${if (visionDelta.useDelta) visionDelta.deltaElements.size else els.size}",
        )
        log("\u2026asking model [vision stream] (call $calls)")

        val parsed = mutableListOf<DiveAction>()
        var trust = 0
        var mutatedUi = false
        var firstAction: DiveAction? = null
        var firstTarget: DiveElement? = null
        val laneCStartNs = SystemClock.elapsedRealtimeNanos()
        var laneCFirstLineMs = 0.0

        val reply = try {
          activeEngine.streamTurn(SYSTEM, user, shot) { rawLine ->
            if (laneCFirstLineMs == 0.0) laneCFirstLineMs = elapsedMs(laneCStartNs)
            val parseStart = SystemClock.elapsedRealtimeNanos()
            val a = ActionParser.parseLine(rawLine)
            perf.addParse(elapsedMs(parseStart))
            if (a == null) return@streamTurn true
            parsed.add(a)
            if (stopped || actions >= 25 || control.didUserInterveneSince(taskStartElapsed)) {
              return@streamTurn false
            }
            if (trust > 0 && a !is DiveAction.Type && a !== DiveAction.Enter &&
              a !is DiveAction.Paste && a !is DiveAction.Clear && a !is DiveAction.ReplaceText &&
              control.uiSignature() != batchBeforeSig
            ) {
              perf.addSkipped()
              LifecycleFlightRecorder.recordAction(command = rawLine.trim(), status = "SKIPPED_SCREEN_CHANGED")
              history.add("dropped (screen changed mid-stream) \u2014 re-looking")
              log(history.last())
              return@streamTurn false
            }
            if (!permits(trust, a)) {
              perf.addSkipped()
              LifecycleFlightRecorder.recordAction(command = rawLine.trim(), status = "SKIPPED_TRUST_GATE")
              history.add("dropped (screen may have changed) \u2014 re-looking")
              log(history.last())
              return@streamTurn false
            }
            val out = executeSingleAction(
              a = a,
              els = els,
              directTargets = directTargets,
              focusedField = focusedField,
              w = w,
              h = h,
              currentTrust = trust,
              failedHere = failedHere,
            )
            if (out.ok && firstAction == null && a !is DiveAction.Confirm && a !is DiveAction.Say) {
              firstAction = a
              firstTarget = out.resolvedElement
            }
            mutatedUi = mutatedUi || out.mutatedUi
            trust = out.nextTrust
            val immediateTerminalDone = out.ok && (
              isTerminalSingleClauseAction(a, hasConnector, taskUrl, sendGoal != null) ||
                matchesTapGoal(tapGoalTarget, out.resolvedElement)
            )
            !immediateTerminalDone && !out.finishedTask && !stopped && !repeatLoopTripped && actions < 25
          }
        } catch (ce: kotlinx.coroutines.CancellationException) {
          val inferTot = elapsedMs(laneCStartNs)
          LifecycleFlightRecorder.completeLatestModelDecision(
            rawOutput = "(preempted/cancelled after ${inferTot.toInt()}ms)",
            firstLineMs = if (laneCFirstLineMs > 0.0) laneCFirstLineMs else inferTot,
            inferMs = inferTot,
          )
          throw ce
        } catch (e: Exception) {
          perf.addModelError()
          failureDiagnostic = "Lane-C model error: ${e.message}"
          LifecycleFlightRecorder.completeLatestModelDecision("ERROR: ${e.message}", laneCFirstLineMs, elapsedMs(laneCStartNs))
          log("model error: ${e.message}")
          return
        }
        val laneCTotMs = elapsedMs(laneCStartNs)
        val fallbackVisionRaw = if (stopped) "(preempted/stopped after ${laneCTotMs.toInt()}ms)" else "(empty)"
        LifecycleFlightRecorder.completeLatestModelDecision(
          rawOutput = reply.ifBlank { fallbackVisionRaw },
          firstLineMs = if (laneCFirstLineMs > 0.0) laneCFirstLineMs else laneCTotMs,
          inferMs = laneCTotMs,
        )

        if (control.didUserInterveneSince(taskStartElapsed)) {
          userIntervened = true
          dismissed = true
          return
        }

        Log.d(TAG, "reply: " + reply.replace('\n', ' ').take(300))
        // Principle 5 (Visual Permanence): remember this screen's visual context for 12s across transient overlays.
        val permSummary = "$where (${els.size} controls); last vision reply: ${reply.replace('\n', ' ').take(90)}"
        VisualPermanenceCache.remember(pkg, decision.context.screenHash, permSummary, els.size)
        if (repeatLoopTripped) break
        if (completed) {
          val fa = firstAction
          if (fa != null) {
            val settledObs = control.peekSettledOrSnapshot()
            val postHash = settledObs.precomputedScreenHash ?: UiEngram.canonicalScreenHash(
              control.foregroundPackage().orEmpty(),
              settledObs.elements,
              w,
              h,
            )
            recordAndLinkStep(decision.context, fa, firstTarget, directTargets, w, h, postHash)
          }
          return
        }

        // Stage-2 Optical Zoom continuation: if model requested `zoom`, immediately loop with 1:1 native crop!
        if (pendingOpticalZoomCenter != null) {
          continue
        }

        val sig = "$batchBeforeSig::" + parsed.joinToString("|") { it.toString() }
        repeats = if (sig == lastSig) repeats + 1 else 0
        lastSig = sig
        if (parsed.isEmpty()) {
          if (somFrame.viewport.mode == BioVision.CropMode.SCOUT_OVERVIEW &&
            lastOpticalZoomSig != batchBeforeSig &&
            FrameRing.hasFreshOpticalRaw()
          ) {
            pendingOpticalZoomCenter = BioVision.suggestOpticalZoomCenter(
              w, h, els, FrameRing.lastChangedBox, twoStream.unlabeledElements,
            )
            log("scout overview unclear \u2014 escalating to Stage-2 1:1 native Optical Zoom")
            continue
          }
          perf.addNoAction()
          failureDiagnostic = "No valid action lines parsed from model output: " + reply.replace('\n', ' ').take(90)
          log("no actions parsed; stopping. reply was: " + reply.take(300))
          return
        }

        val beforeStateC = TuringMachineOracle.buildStatePoint(
          pkg = pkg,
          onHome = onHomeLauncherNow,
          elements = els,
          focused = focusedField,
          uiSig = batchBeforeSig,
          isModal = control.activeModalBoundsPx() != null,
          screenW = w,
          screenH = h,
          precomputedHash = decision.context.screenHash,
        )
        activeStateNodeId = beforeStateC.compositeNodeId
        if (mutatedUi) {
          val settleStartNs = SystemClock.elapsedRealtimeNanos()
          control.awaitSettled(batchBeforeSig)
          val settleElapsed = elapsedMs(settleStartNs)
          val fa = firstAction
          val terminalSingle = isTerminalSingleClauseAction(fa, hasConnector, taskUrl, sendGoal != null)
          val homeAlreadyHere = fa === DiveAction.Home && control.isForegroundHomeLauncher()
          val afterSigC = control.uiSignature()
          val afterPkgC = control.foregroundPackage().orEmpty()
          val nowFocusC = control.focusedEditable()
          val settledObsC = control.peekSettledOrSnapshot()
          val afterStateC = TuringMachineOracle.buildStatePoint(
            pkg = afterPkgC,
            onHome = control.isForegroundHomeLauncher(),
            elements = settledObsC.elements,
            focused = nowFocusC,
            uiSig = afterSigC,
            isModal = control.activeModalBoundsPx() != null,
            screenW = w,
            screenH = h,
            precomputedHash = settledObsC.precomputedScreenHash,
          )
          val contractC = if (fa != null) {
            val expPkg = when (fa) {
              is DiveAction.OpenApp -> control.findLauncherAppPackage(fa.app)
              is DiveAction.Open -> if (extractUrl(fa.app) == null) control.findLauncherAppPackage(fa.app) else null
              else -> null
            }
            TuringMachineOracle.predictPostCondition(fa, firstTarget, expPkg, isUrlOpen = fa is DiveAction.Open && extractUrl(fa.app) != null)
          } else null
          val verdictC = if (contractC != null) TuringMachineOracle.verifyPostCondition(contractC, true, beforeStateC, afterStateC) else null
          if (verdictC?.contradiction == true) {
            perf.addContradiction()
            TuringMachineOracle.saveFailureOrAnomalyTape(
              context = control,
              reasonTag = "contradiction_${verdictC.kind.name}",
              instruction = effective,
              pkg = pkg,
              promptText = user,
              rawReply = reply,
              elements = els,
              somBitmap = shot,
              evidence = verdictC.evidence,
            )
          }
          val faKeyC = when (fa) {
            is DiveAction.Tap -> "tap:" + (firstTarget?.label?.ifBlank { "#${fa.index}" } ?: "#${fa.index}")
            is DiveAction.TapText -> "tap_text:" + fa.label.lowercase()
            is DiveAction.TapPoint -> "tap_xy:" + (fa.x.toInt() / 50) + "," + (fa.y.toInt() / 50)
            else -> fa?.toString().orEmpty()
          }
          val cycleC = cycleGraph.recordTransition(
            beforeNodeId = beforeStateC.compositeNodeId,
            actionKey = faKeyC,
            afterNodeId = afterStateC.compositeNodeId,
            isRepeatableNavigation = fa is DiveAction.Swipe || fa === DiveAction.Back || fa is DiveAction.ScrollToEdge,
          )
          val acquiredEditableFocusC = (fa != null && firstTarget?.editable == true && nowFocusC != null) ||
            (focusedField == null && nowFocusC != null)
          val contraSuffixC = if (verdictC?.contradiction == true) " CONTRADICTION:${verdictC.kind}(${verdictC.evidence})" else ""
          LifecycleFlightRecorder.annotateLatestActionDiff(
            uiDiff = "pkg:${pkg.substringAfterLast('.')}->${afterPkgC.substringAfterLast('.')} uiChanged=${afterSigC != batchBeforeSig} focus=${nowFocusC?.label ?: "none"}$contraSuffixC",
            settleMs = settleElapsed,
          )
          if (cycleC.isCycle) {
            perf.addCycleBreak()
            repeatLoopTripped = true
            failureDiagnostic = "State-space cycle broken: ${cycleC.diagnostic}"
            TuringMachineOracle.saveFailureOrAnomalyTape(
              context = control,
              reasonTag = "cycle_${cycleC.cycleLength}",
              instruction = effective,
              pkg = pkg,
              promptText = user,
              rawReply = reply,
              elements = els,
              somBitmap = shot,
              evidence = cycleC.diagnostic,
            )
            break
          }
          if (verdictC?.contradiction != true && (afterSigC != batchBeforeSig || acquiredEditableFocusC || homeAlreadyHere || (terminalSingle && fa is DiveAction.OpenApp && afterPkgC != pkg))) {
            noProgressStreak = 0
            if (fa is DiveAction.Type || fa is DiveAction.ReplaceText || fa is DiveAction.Paste) cycleGraph.markGoalProgress()
            if (fa != null) {
              recordAndLinkStep(decision.context, fa, firstTarget, directTargets, w, h, afterStateC.screenHash)
            }
            if (isBareCompose || matchesTapGoal(tapGoalTarget, firstTarget) || terminalSingle) {
              completed = true
              log("done: ${firstTarget?.label ?: fa?.toString() ?: "completed"}")
              return
            }
          } else {
            // Actions ran but UI did not change at all -> block these exact actions on this screen!
            noProgressStreak++
            for (a in parsed) {
              val deadKey = when (a) {
                is DiveAction.Open -> "open:" + a.app.lowercase()
                is DiveAction.TapText -> "tap_text:" + a.label.lowercase()
                is DiveAction.Tap -> "tap:" + (els.firstOrNull { it.index == a.index }?.let { it.label.ifBlank { "#${a.index}" } } ?: "#${a.index}")
                is DiveAction.TapPoint -> "tap_xy:" + (a.x.toInt() / 50) + "," + (a.y.toInt() / 50)
                is DiveAction.Type -> "type:" + a.text
                DiveAction.Enter -> "enter"
                else -> ""
              }
              if (deadKey.isNotEmpty()) failedHere.add(deadKey)
            }
            if (somFrame.viewport.mode == BioVision.CropMode.SCOUT_OVERVIEW &&
              lastOpticalZoomSig != batchBeforeSig &&
              FrameRing.hasFreshOpticalRaw()
            ) {
              pendingOpticalZoomCenter = BioVision.suggestOpticalZoomCenter(
                w, h, els, FrameRing.lastChangedBox, twoStream.unlabeledElements,
              )
              log("scout tap made no UI progress \u2014 retrying with Stage-2 1:1 native Optical Zoom")
            }
          }
        } else {
          noProgressStreak++
        }

        if (repeats >= 1 || noProgressStreak >= 2) {
          perf.addStuck()
          val url = if (!urlEscapeTried) extractUrl(effective) else null
          if (url != null) {
            urlEscapeTried = true
            val ok = control.openApp(url)
            actions++
            history.add("open \"$url\" -> ${if (ok) "ok" else "failed"} (stuck escape)")
            log(history.last())
            if (ok) {
              urlSubmitted = true
              urlDirectTried = true
              noProgressStreak = 0
              continue
            }
          }
          failureDiagnostic = "No UI progress after $calls call(s) (repeats=$repeats, noProgressStreak=$noProgressStreak, actions=$actions)"
          log("step missed (no UI progress after $calls call(s)) \u2014 stopping cleanly")
          return
        }
      }
      if (!completed && failureDiagnostic.isEmpty()) {
        failureDiagnostic = if (stopped) "Stopped (cancel/takeover signal)" else "Loop budget reached (actions=$actions, calls=$calls)"
      }
      log("loop ended (actions=$actions calls=$calls)")
    } finally {
      val reasonCode = when {
        userIntervened -> "user_takeover"
        dismissed -> "dismissed"
        completed -> "completed"
        else -> "incomplete"
      }
      PerfAnalytics.finish(perf, completed, reasonCode)
      val outcomeTag = when {
        userIntervened -> "USER_TAKEOVER"
        completed -> "COMPLETED"
        stopped -> "STOPPED"
        dismissed -> "DISMISSED"
        failureDiagnostic.startsWith("No valid action") -> "INCOMPLETE_NO_ACTIONS"
        failureDiagnostic.startsWith("State-space cycle") -> "INCOMPLETE_CYCLE"
        failureDiagnostic.startsWith("No UI progress") || failureDiagnostic.startsWith("Repeated action loop") -> "INCOMPLETE_STUCK"
        failureDiagnostic.contains("error", ignoreCase = true) -> "INCOMPLETE_MODEL_ERROR"
        else -> "INCOMPLETE_LOOP_CAP"
      }
      val whyText = when {
        completed -> if (lastAnswer.isNotEmpty()) "Answered: $lastAnswer" else "Completed (${history.lastOrNull() ?: "ok"})"
        failureDiagnostic.isNotEmpty() -> failureDiagnostic
        userIntervened -> "User physical touch or keyboard takeover"
        stopped -> "Stopped before completion"
        else -> "Step ended without terminal done signal"
      }
      LifecycleFlightRecorder.finishStep(
        stepUid = stepUid,
        outcomeStatus = outcomeTag,
        why = whyText,
        clocksSummary = perf.clocksDebugLine(),
      )
      withContext(NonCancellable) {
        val id = taskId
        if (id != null) taskEngine?.endTask(id)
      }
      if (dismissed) TaskMemory.clear() else TaskMemory.end(effective, history, completed)
    }
    }
    runInternal()
    return TaskRunResult(completed = completed, dismissed = dismissed, userIntervened = userIntervened)
  }

  private fun extractUrl(text: String): String? {
    val m = Regex(
      "(?<![A-Za-z0-9_@.-])(https?://[^\\s\']+|www\\.[^\\s\']+|[a-z0-9-]+(\\.[a-z0-9-]+)+(/[^\\s\']*)?)",
      RegexOption.IGNORE_CASE
    ).find(text) ?: return null
    val hit = m.value.trimEnd('.', ',', '!', '?', '"', '\'')
    if (hit.startsWith("com.", ignoreCase = true)) return null
    return hit
  }

  private fun remainderAfterUrl(text: String, url: String): String {
    val idx = text.indexOf(url, ignoreCase = true)
    if (idx < 0) return ""
    var rest = text.substring(idx + url.length).trim()
    rest = rest.trimStart('.', '!', '?', ',', ';', ':').trim()
    rest = rest.replace(Regex("^(?:and|then|aur|phir|karke|kar\\s+ke|uske\\s+baad)\\s+", RegexOption.IGNORE_CASE), "").trim()
    return rest.trimEnd('.', '!', '?').trim()
  }

  private fun isTerminalSingleClauseAction(
    action: DiveAction?,
    hasConnector: Boolean,
    taskUrl: String?,
    hasSendGoal: Boolean = false,
  ): Boolean {
    if (action == null || hasConnector || taskUrl != null) return false
    return when (action) {
      is DiveAction.OpenApp,
      DiveAction.Home,
      DiveAction.Back,
      DiveAction.Recents -> true
      is DiveAction.Open -> extractUrl(action.app) == null
      is DiveAction.Type, is DiveAction.ReplaceText, is DiveAction.Paste -> !hasSendGoal
      else -> false
    }
  }

  private fun elapsedMs(startNs: Long): Double =
    (SystemClock.elapsedRealtimeNanos() - startNs) / 1_000_000.0

  private fun visibleInstructionTargets(
    instruction: String,
    els: List<DiveElement>,
    alreadyTapped: Set<String>,
  ): List<DiveElement> {
    val hay = " " + instruction.lowercase().replace(Regex("\\s+"), " ").trim() + " "
    val appLabel = try { control.foregroundLabel().lowercase().trim() } catch (_: Exception) { "" }
    val explicitChatTarget = InAppTabResolver.parseInAppIntent(instruction)?.takeIf { it.isExplicitChatTarget }?.targetQuery?.lowercase()
    val genericChromeWords = setOf("chat", "chats", "message", "messages", "inbox", "dm", "dms")
    return els.filter { el ->
      if (el.editable || !el.actionable) return@filter false
      val candidates = listOf(
        el.label,
        el.label.substringBefore(" \u00B7 "),
      ).map {
        it.lowercase().replace(Regex("\\s+"), " ").trim()
          .replace(Regex("\\s*\\([^)]*\\)$"), "").trim()
      }.distinct()
      candidates.any { base ->
        base.length >= 2 && base != appLabel && base.split(" ").size <= 6 &&
          base !in alreadyTapped &&
          (explicitChatTarget == null || base !in genericChromeWords) &&
          Regex("(?<![a-z0-9])" + Regex.escape(base) + "(?![a-z0-9])").containsMatchIn(hay)
      }
    }
  }

  companion object {
    const val LANE_B_FAST_MAX_TOKENS = 16

    /** True only when a multi-step connector joins two clauses (NOT leading "go to <App>" or "visit <url>"). */
    fun hasMultiStepConnector(lowerTrimmed: String): Boolean {
      val padded = " $lowerTrimmed "
      if (listOf(" and ", " then ", " aur ", " phir ", " karke ", " kar ke ", " uske baad ").any { it in padded }) {
        return true
      }
      return Regex("^.+\\s+(?:visit|go\\s+to)\\s+.+$", RegexOption.IGNORE_CASE).matches(lowerTrimmed)
    }

    /** Scroll and back navigation may legitimately repeat; tapping the exact same button 3+ times is a loop. */
    fun isRepeatableActionKey(key: String): Boolean =
      key.startsWith("swipe:") || key == "back" || key == "scroll_bottom" || key == "scroll_top"

    /** Universal task-wide oscillation guard: stops repeated taps on the same target even if a popup toggles uiSignature. */
    fun exceedsRepeatTapCap(key: String, priorCount: Int, instruction: String): Boolean {
      if (key.isEmpty() || isRepeatableActionKey(key)) return false
      val maxAllowed = if (Regex("\\b(?:twice|thrice|\\d+\\s*times|multiple\\s+times)\\b", RegexOption.IGNORE_CASE).containsMatchIn(instruction)) 5 else 2
      return priorCount >= maxAllowed
    }

    /** Reject parroting the currently open foreground app on `open_app` unless the instruction actually names it. */
    fun isRedundantSameAppLaunch(
      requestedApp: String,
      fgPkg: String,
      fgLabel: String,
      instruction: String,
      resolvedPkg: String?,
    ): Boolean {
      if (fgPkg.isEmpty()) return false
      val sameApp = (resolvedPkg != null && resolvedPkg == fgPkg) ||
        (fgLabel.isNotBlank() && requestedApp.trim().equals(fgLabel.trim(), ignoreCase = true))
      if (!sameApp) return false
      val normInstr = instruction.lowercase()
      val normLabel = fgLabel.trim().lowercase()
      return normLabel.isEmpty() || !normInstr.contains(normLabel)
    }
    const val LANE_B_DEFAULT_MAX_TOKENS = 48

    /**
     * Cap output budget to 16 tokens on clear Lane B turns (`directTarget` or `alpha >= 0.55`),
     * keeping 48 tokens when typing longer slot payloads or emitting `confirm` + `send` pairs.
     */
    fun laneBMaxTokens(
      hasDirectTarget: Boolean,
      engramGate: Float,
      payloadSlot: String,
      hasSendGoal: Boolean,
    ): Int {
      val clearTarget = hasDirectTarget || engramGate >= UiEngram.GATE_CLEAR_TEXT_LANE
      val multiTokenPayload = payloadSlot.length > 16 || hasSendGoal
      return if (clearTarget && !multiTokenPayload) {
        LANE_B_FAST_MAX_TOKENS
      } else {
        LANE_B_DEFAULT_MAX_TOKENS
      }
    }

    enum class LocalCmd { None, Stop, Home, Back, Recents, ScrollDown, ScrollUp, ScrollToBottom, ScrollToTop }
    private val filler = setOf("please", "ok", "okay", "now", "just", "um", "uh")

    fun localCommand(utterance: String): LocalCmd {
      val words = mutableListOf<String>()
      for (w in utterance.lowercase().replace("'", "").split(Regex("[^a-z0-9]+"))) {
        if (w.isEmpty() || w in filler || w == words.lastOrNull()) continue
        words.add(w)
      }
      return when (words.joinToString(" ")) {
        "stop", "stop it", "cancel", "cancel it", "cancel that", "never mind", "nevermind", "ruko", "bas" -> LocalCmd.Stop
        "home", "home button", "go home", "home screen", "go to home", "go to home screen",
        "go back to home", "go back to home screen", "back to home", "back to home screen",
        "return to home", "return to home screen", "take me home", "open home", "open home screen",
        "home pe chalo", "home par jao" -> LocalCmd.Home
        "back", "back button", "go back", "navigate back", "press back", "press back button",
        "tap back", "tap back button", "click back", "wapas", "peeche" -> LocalCmd.Back
        "recents", "recents button", "recent apps", "open recents", "show recents", "app switcher" -> LocalCmd.Recents
        "scroll down" -> LocalCmd.ScrollDown
        "scroll up" -> LocalCmd.ScrollUp
        "scroll to bottom", "scroll to the bottom", "go to bottom" -> LocalCmd.ScrollToBottom
        "scroll to top", "scroll to the top", "go to top" -> LocalCmd.ScrollToTop
        else -> LocalCmd.None
      }
    }
  }
}

object TaskMemory {
  private const val WINDOW_MS = 5_000
  internal var clockMs: () -> Long = { System.currentTimeMillis() }
  private val correctionStart = Regex(
    "^(?:no|not|nope|wrong|actually|instead|i meant|try again|undo|nahi|nahin|galat|mat karo)\\b",
    RegexOption.IGNORE_CASE,
  )
  private val correctionTail = Regex("\\b(?:instead|i meant|try again)\\b", RegexOption.IGNORE_CASE)
  @Volatile private var lastInstruction: String? = null
  @Volatile private var lastHistory: List<String> = emptyList()
  @Volatile private var lastEndedAt: Long = 0
  @Volatile private var lastSucceeded: Boolean = false

  fun isCorrection(raw: String): Boolean {
    val t = raw.trim()
    return correctionStart.containsMatchIn(t) || correctionTail.containsMatchIn(t)
  }

  /**
   * Only merge with a previous instruction when the user EXPLICITLY issues a correction
   * ("no...", "instead...", "actually..."). Never merge a failed command into an ordinary
   * next chained step — that previously caused repeated misfires.
   */
  fun take(instruction: String): Pair<String, List<String>> {
    val prev = lastInstruction
    if (prev == null || clockMs() - lastEndedAt > WINDOW_MS) {
      return instruction to emptyList()
    }
    if (prev.trim().equals(instruction.trim(), ignoreCase = true)) {
      return instruction to emptyList()
    }
    if (!isCorrection(instruction)) {
      return instruction to emptyList()
    }
    return "$prev\n$instruction" to lastHistory.takeLast(8)
  }

  fun end(instruction: String, history: List<String>, succeeded: Boolean) {
    lastInstruction = instruction
    lastHistory = history.toList()
    lastEndedAt = clockMs()
    lastSucceeded = succeeded
  }

  fun clear() {
    lastInstruction = null
    lastHistory = emptyList()
    lastEndedAt = 0
    lastSucceeded = false
  }
}
