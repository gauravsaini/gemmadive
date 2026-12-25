package com.gemmadive.app

import java.io.File
import java.nio.file.Files
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

/**
 * End-to-end verification suite for v1.6.1 Flow-Continuity Fixes + Pure-Debug LifecycleFlightRecorder:
 * 1. In-flight own action protection against false `keyboard takeover` / `user_takeover` while
 *    preserving immediate physical finger-touch (`EVENT_TOUCH_START`) preemption.
 * 2. Multi-step English (`and`, `then`) + Hinglish (`aur`, `phir`, `karke`, `uske baad`) workflow
 *    splitting without breaking literal text payloads or `press and hold`.
 * 3. Premature partial-speech cutoff guard (`computePartialPauseMs` stays 560ms on open-ended
 *    multi-step, messaging, and URL phrases; 180ms only on deterministic Tier-0 / L1 Reflex).
 * 4. Natural Home/Back variants (`"go back to home screen"`, `"return to home"`, `"press back"`),
 *    `"open messages by <name>"`, and whole-first-word contact prefix disambiguation (`108 > 95`).
 * 5. 4-Stage `LifecycleFlightRecorder` (`1. HEARD -> 2. INTERPRETED -> 3. ACTIONED -> 4. OUTCOME`),
 *    takeover event diagnostics, upstream-miss queue flush attribution, and JSONL compaction.
 */
class FlowAndFlightRecorderTest {

  private lateinit var tempDir: File
  private var fakeNow = 25_000L

  @Before
  fun setUp() {
    tempDir = Files.createTempDirectory("flow_flight_recorder_test").toFile()
    fakeNow = 25_000L
    LifecycleFlightRecorder.clockElapsedMs = { fakeNow }
    LifecycleFlightRecorder.wallClockMs = { 1_766_100_000_000L + fakeNow }
    LifecycleFlightRecorder.resetForTest()
    InstantGrammar.clockMs = { fakeNow }
    InstantGrammar.clear()
  }

  @After
  fun tearDown() {
    LifecycleFlightRecorder.resetForTest()
    InstantGrammar.clockMs = { android.os.SystemClock.elapsedRealtime() }
    InstantGrammar.clear()
    tempDir.deleteRecursively()
  }

  @Test
  fun fix1_inFlightOwnActionsSuppressDelayedImeTextChangedWhilePhysicalTouchStillPreempts() {
    val now = 20_000L

    // Delayed IME TYPE_VIEW_TEXT_CHANGED arriving 700ms after entry while typeText/pressEnter/clickElement(editable)
    // is still in flight MUST NOT falsely abort the active send-message flow!
    assertFalse(
      UserInterventionDetector.shouldStopChainForEvent(
        eventType = UserInterventionDetector.EVENT_VIEW_TEXT_CHANGED,
        nowElapsed = now,
        lastOwnGestureElapsed = 0L,
        lastOwnActionElapsed = now - 700L,
        lastOwnTypeElapsed = now - 700L,
        isOwnPackage = false,
        isChainActive = true,
        isOwnActionInFlight = true,
      ),
    )
    assertFalse(
      UserInterventionDetector.shouldStopChainForEvent(
        eventType = UserInterventionDetector.EVENT_VIEW_CLICKED,
        nowElapsed = now,
        lastOwnGestureElapsed = 0L,
        lastOwnActionElapsed = now - 700L,
        lastOwnTypeElapsed = 0L,
        isOwnPackage = false,
        isChainActive = true,
        isOwnActionInFlight = true,
      ),
    )

    // Real physical finger touch (EVENT_TOUCH_START) outside 260ms gesture grace MUST still stop immediately!
    assertTrue(
      UserInterventionDetector.shouldStopChainForEvent(
        eventType = UserInterventionDetector.EVENT_TOUCH_START,
        nowElapsed = now,
        lastOwnGestureElapsed = now - 500L,
        lastOwnActionElapsed = now - 10L,
        lastOwnTypeElapsed = now - 10L,
        isOwnPackage = false,
        isChainActive = true,
        isOwnActionInFlight = true,
      ),
    )
  }

  @Test
  fun fix2And3_multiStepEnglishAndHinglishSplitCleanlyWithoutChoppingPayloadsOrUrls() {
    // 1. Multi-step English "and" / "then" workflow splits into atomic FIFO steps
    assertEquals(
      listOf("open ChatApp", "select Alex", "send message good morning"),
      CommandChainRunner.splitCrossAppWorkflow("open ChatApp and select Alex and send message good morning"),
    )
    assertEquals(
      listOf("open Browser", "visit indianexpress.com"),
      CommandChainRunner.splitCrossAppWorkflow("open Browser and visit indianexpress.com"),
    )

    // 2. Multi-step Hinglish ("aur", "phir", "uske baad") splits cleanly
    assertEquals(
      listOf("ChatApp kholo", "Alex select karo", "message bhejo good morning"),
      CommandChainRunner.splitCrossAppWorkflow("ChatApp kholo aur Alex select karo uske baad message bhejo good morning"),
    )

    // 3. Literal payloads and compound idioms MUST stay intact as a single step
    assertEquals(
      listOf("type bread and butter"),
      CommandChainRunner.splitCrossAppWorkflow("type bread and butter"),
    )
    assertEquals(
      listOf("send message hi and take care"),
      CommandChainRunner.splitCrossAppWorkflow("send message hi and take care"),
    )
    assertEquals(
      listOf("press and hold settings icon"),
      CommandChainRunner.splitCrossAppWorkflow("press and hold settings icon"),
    )

    // 4. Mid-breath open-ended partials stay above FAST_PARTIAL_PAUSE_MS (560ms) so earlyPauseCheck never chops them
    assertEquals(
      CommandChainRunner.DEFAULT_PARTIAL_PAUSE_MS,
      CommandChainRunner.computePartialPauseMs("Browser and visit Indian", snapshot = null),
    )
    assertEquals(
      CommandChainRunner.DEFAULT_PARTIAL_PAUSE_MS,
      CommandChainRunner.computePartialPauseMs("send message good", snapshot = null),
    )
    // Deterministic Tier-0 Home phrase gets 180ms fast reflex
    assertEquals(
      CommandChainRunner.FAST_PARTIAL_PAUSE_MS,
      CommandChainRunner.computePartialPauseMs("go back to home screen", snapshot = null),
    )
  }

  @Test
  fun fix5_naturalHomeBackVariantsMessagesByPrepositionAndFirstWordContactDisambiguation() {
    // 1. "go back to home screen" and related phrases hit 1ms InstantOp.Home + LocalCmd.Home
    val homeVariants = listOf(
      "go back to home screen",
      "go back to home",
      "back to home screen",
      "return to home screen",
      "take me home",
      "open home screen",
      "home pe chalo",
    )
    for (phrase in homeVariants) {
      assertEquals("InstantGrammar Home failed for '$phrase'", InstantGrammar.InstantOp.Home, InstantGrammar.match(phrase, emptyList(), null))
      assertEquals("LocalCmd Home failed for '$phrase'", AgentLoop.Companion.LocalCmd.Home, AgentLoop.localCommand(phrase))
    }

    // 2. "press back button" / "tap back" hit 1ms InstantOp.Back + LocalCmd.Back
    for (phrase in listOf("press back", "press back button", "tap back", "click back")) {
      assertEquals(InstantGrammar.InstantOp.Back, InstantGrammar.match(phrase, emptyList(), null))
      assertEquals(AgentLoop.Companion.LocalCmd.Back, AgentLoop.localCommand(phrase))
    }

    // 3. "open messages by Alex" parses "Alex" as an explicit in-app chat target and wins over non-word prefix "AlexaBot"
    val chatRows = listOf(
      DiveElement(index = 1, kind = "ViewGroup", label = "AlexaBot \u00B7 Daily digest", cx = 540, cy = 420, clickable = true),
      DiveElement(index = 2, kind = "ViewGroup", label = "Alex Parker \u00B7 See you at 6", cx = 540, cy = 680, clickable = true),
    )
    val parsedBy = InAppTabResolver.parseInAppIntent("open messages by Alex")
    assertNotNull(parsedBy)
    assertTrue(parsedBy!!.isExplicitChatTarget)
    assertEquals("Alex", parsedBy.targetQuery)

    val byHit = InstantGrammar.match(
      utterance = "open messages by Alex",
      elements = chatRows,
      focusedField = null,
      isOnHomeLauncher = false,
      foregroundAppLabel = "Messenger",
    )
    assertTrue("Expected TapElement on row #2 'Alex Parker', got $byHit", byHit is InstantGrammar.InstantOp.TapElement)
    assertEquals(2, (byHit as InstantGrammar.InstantOp.TapElement).element.index)

    val selectHit = InstantGrammar.match(
      utterance = "select Alex",
      elements = chatRows,
      focusedField = null,
      isOnHomeLauncher = false,
      foregroundAppLabel = "Messenger",
    )
    assertTrue("Expected 'select Alex' to pick 'Alex Parker' (#2) over 'AlexaBot' (#1)", selectHit is InstantGrammar.InstantOp.TapElement)
    assertEquals(2, (selectHit as InstantGrammar.InstantOp.TapElement).element.index)
  }

  @Test
  fun flightRecorder_capturesFullFourStageLifecycleTakeoverDiagnosticsAndJsonlPersistence() {
    // Utterance 1: 2-step multi-step command where step 1 succeeds via Tier-0 and step 2 runs Lane-B + Send
    val utt1 = LifecycleFlightRecorder.recordHeard(
      source = "VOICE_FINAL",
      candidates = listOf("open Messenger and send message good morning", "open messenger send good morning"),
      chosenRaw = "open Messenger and send message good morning",
      wakeMatched = true,
      wakeScorePct = 96,
      chainOpen = true,
      chainRemainingMs = 44_200L,
      routeOutcome = "ACCEPTED",
      routeReason = "wake word matched",
    )
    val steps = LifecycleFlightRecorder.recordWorkflowInterpreted(
      utteranceId = utt1,
      effectiveRaw = "open Messenger and send message good morning",
      splitSteps = listOf("open Messenger", "send message good morning"),
      enqueuedAtElapsed = fakeNow,
    )
    assertEquals(2, steps.size)

    // Step [1/2]: Tier-0 Instant
    fakeNow += 5L
    LifecycleFlightRecorder.beginStepExecution(steps[0].stepUid, queueWaitMs = 5.0)
    LifecycleFlightRecorder.recordStepContext(
      effectiveInstruction = "open Messenger",
      isCorrectionMerge = false,
      goalsSummary = "general",
      pkg = "com.android.launcher3",
      appLabel = "Launcher",
      onHome = true,
      screenHash = 0xCAFEBABEL,
      elementCount = 12,
      actionableCount = 10,
      labeledCount = 10,
      focusedLabel = null,
      focusedHasValue = false,
      fromSpeculativeCache = true,
    )
    LifecycleFlightRecorder.recordDecision(0, "TIER0_INSTANT", "0-GPU deterministic match -> OpenAppDirect", "OpenAppDirect(appQuery=Messenger)")
    LifecycleFlightRecorder.recordAction("OpenAppDirect(Messenger)", null, "OK", actionMs = 14.0, settleMs = 180.0, uiDiff = "pkg:launcher3->messenger uiChanged=true")
    fakeNow += 195L
    LifecycleFlightRecorder.finishStep(steps[0].stepUid, "COMPLETED", "Completed (opened Messenger)", "tot=195ms mod=0ms act=14ms set=180ms")

    // Step [2/2]: Lane-B Text + Send button tap
    LifecycleFlightRecorder.beginStepExecution(steps[1].stepUid, queueWaitMs = 200.0)
    val sendBtn = DiveElement(index = 14, kind = "ImageButton", label = "Send", cx = 1320, cy = 2040, clickable = true, identifier = "send_btn")
    LifecycleFlightRecorder.recordStepContext(
      effectiveInstruction = "send message good morning",
      isCorrectionMerge = false,
      goalsSummary = "sendGoal=good morning",
      pkg = "org.example.messenger",
      appLabel = "Messenger",
      onHome = false,
      screenHash = 0x1234ABCDL,
      elementCount = 18,
      actionableCount = 9,
      labeledCount = 9,
      focusedLabel = "Message",
      focusedHasValue = false,
      fromSpeculativeCache = false,
    )
    LifecycleFlightRecorder.recordDecision(1, "LANE_B_TEXT", "gate=64% n=idle-prefilled maxTok=48")
    LifecycleFlightRecorder.completeLatestModelDecision("type \"good morning\"\ntap 14", firstLineMs = 142.0, inferMs = 236.0)
    LifecycleFlightRecorder.recordAction("type:good morning", null, "OK", actionMs = 68.0)
    LifecycleFlightRecorder.recordAction("tap:Send", sendBtn, "OK", actionMs = 12.0)
    LifecycleFlightRecorder.annotateLatestActionDiff("pkg:messenger->messenger uiChanged=true focus=Message", settleMs = 95.0)
    fakeNow += 420L
    LifecycleFlightRecorder.finishStep(steps[1].stepUid, "COMPLETED", "Completed (sent \"good morning\")", "tot=420ms mod=236ms act=80ms set=95ms")

    // Utterance 2: Ignored speech because chain window expired and wake word was missing
    fakeNow += 50_000L
    LifecycleFlightRecorder.recordHeard(
      source = "VOICE_FINAL",
      candidates = listOf("scroll down"),
      chosenRaw = "scroll down",
      wakeMatched = false,
      chainOpen = false,
      chainRemainingMs = 0L,
      routeOutcome = "IGNORED_NO_WAKE_WORD",
      routeReason = "no wake word (chain idle)",
    )

    val report = LifecycleFlightRecorder.formatInspectorReport(maxUtterances = 8)
    assertTrue(report.contains("1. HEARD"))
    assertTrue(report.contains("2. INTERPRETED Split -> 2 steps: [1/2] \"open Messenger\" -> [2/2] \"send message good morning\""))
    assertTrue(report.contains("LANE_B_TEXT#1"))
    assertTrue(report.contains("type \"good morning\";tap 14"))
    assertTrue(report.contains("3. ACTIONED"))
    assertTrue(report.contains("#14 \"Send\" [ImageButton id=send_btn @1320,2040]"))
    assertTrue(report.contains("4. OUTCOME     COMPLETED — 2/2 step(s) completed"))
    assertTrue(report.contains("IGNORED_NO_WAKE_WORD"))

    // Verify JSONL file compaction & validity
    val jsonlFile = File(tempDir, "flight_recorder.jsonl")
    for (i in 1..260) {
      LifecycleFlightRecorder.persistLineToFile(
        file = jsonlFile,
        line = """{"utt_id":$i,"verdict":"COMPLETED"}""",
        forceCompact = (i == 260),
      )
    }
    val savedLines = jsonlFile.readLines().filter { it.isNotBlank() }
    assertEquals(240, savedLines.size)
    assertTrue(savedLines.first().contains("\"utt_id\":21"))
    assertTrue(savedLines.last().contains("\"utt_id\":260"))
  }

  @Test
  fun v162_coordinateClampCroppedPromptProjectionAndLeadingGoToSingleClause() {
    val sw = 1440
    val sh = 3120

    // 1. Off-screen ViewPager ghost nodes & thin right-edge slivers MUST be rejected
    org.junit.Assert.assertNull(ControlService.clampVisibleBounds(1650, 2700, 2700, 2900, sw, sh))
    org.junit.Assert.assertNull(ControlService.clampVisibleBounds(1410, 2600, 1770, 2740, sw, sh))
    val valid = ControlService.clampVisibleBounds(120, 2600, 480, 2740, sw, sh)
    assertNotNull(valid)
    assertEquals(120, valid!![0])
    assertEquals(480, valid[2])

    // 2. Horizontal crop (cropLeft > 0, cropWidth < sw) projects & unprojects symmetrically
    val target = DiveElement(
      index = 7,
      kind = "Button",
      label = "Culture",
      cx = 920,
      cy = 1860,
      left = 860,
      top = 1820,
      right = 980,
      bottom = 1900,
      clickable = true,
    )
    val cropLeft = 600
    val cropWidth = 640
    val cropTop = 1500
    val cropHeight = 720
    val verbose = PromptTelemetry.renderLegacyVerboseListing(
      elements = listOf(target),
      directTargets = listOf(target),
      w = sw,
      h = sh,
      cropTop = cropTop,
      cropHeight = cropHeight,
      cropLeft = cropLeft,
      cropWidth = cropWidth,
    )
    // Expected crop-relative 0..1000 coordinates: nx = (920-600)*1000/640 = 500, ny = (1860-1500)*1000/720 = 500
    assertTrue("Expected crop-relative 'at 500,500' in verbose listing, got: $verbose", verbose.contains("at 500,500"))
    val (ux, uy) = ControlService.unprojectSomPoint(500.0, 500.0, sw, sh, cropTop, cropHeight, cropLeft, cropWidth)
    assertEquals(920f, ux, 1.5f)
    assertEquals(1860f, uy, 1.5f)

    // 3. Leading "go to <App>" is single-clause (NOT a multi-step connector), while "open X go to Y" IS multi-step
    assertFalse(AgentLoop.hasMultiStepConnector("go to whatsapp"))
    assertFalse(AgentLoop.hasMultiStepConnector("visit bbc.com"))
    assertTrue(AgentLoop.hasMultiStepConnector("open firefox and visit bbc.com"))
    assertTrue(AgentLoop.hasMultiStepConnector("open whatsapp go to chats"))

    // 4. "go to bottom of the page" hits 1ms Tier-0 ScrollToEdge
    val scrollBottom = InstantGrammar.match("go to bottom of the page", emptyList(), null)
    assertTrue(scrollBottom is InstantGrammar.InstantOp.ScrollToEdge && scrollBottom.toBottom)
  }

  @Test
  fun v163_repeatedTapOscillationGuardBlocksLoopsButAllowsScrollsAndExplicitRepeats() {
    // Same non-scroll button tapped twice is allowed; 3rd attempt trips oscillation guard
    assertFalse(AgentLoop.exceedsRepeatTapCap("tap:More options", 0, "tap Learn more"))
    assertFalse(AgentLoop.exceedsRepeatTapCap("tap:More options", 1, "tap Learn more"))
    assertTrue(AgentLoop.exceedsRepeatTapCap("tap:More options", 2, "tap Learn more"))

    // Scroll / swipe / back may repeat freely
    assertFalse(AgentLoop.exceedsRepeatTapCap("swipe:up", 5, "scroll down"))
    assertFalse(AgentLoop.exceedsRepeatTapCap("back", 4, "go back"))

    // Explicit repeat quantifier raises cap to 5
    assertFalse(AgentLoop.exceedsRepeatTapCap("tap:Plus", 3, "tap Plus 4 times"))
    assertTrue(AgentLoop.exceedsRepeatTapCap("tap:Plus", 5, "tap Plus 4 times"))
  }

  @Test
  fun v164_redundantSameAppLaunchGuardRejectsForegroundParrotButAllowsExplicitSameApp() {
    // Multilingual command while inside Browser must NOT be allowed to parrot open_app "Browser"
    assertTrue(
      AgentLoop.isRedundantSameAppLaunch(
        requestedApp = "Titanium",
        fgPkg = "io.github.jqssun.helium",
        fgLabel = "Titanium",
        instruction = "abrir Ajustes",
        resolvedPkg = "io.github.jqssun.helium",
      ),
    )
    assertTrue(
      AgentLoop.isRedundantSameAppLaunch(
        requestedApp = "Titanium",
        fgPkg = "io.github.jqssun.helium",
        fgLabel = "Titanium",
        instruction = "सेटिंग्स खोलो",
        resolvedPkg = "io.github.jqssun.helium",
      ),
    )
    // Switching to a different app (Settings) is always allowed
    assertFalse(
      AgentLoop.isRedundantSameAppLaunch(
        requestedApp = "Settings",
        fgPkg = "io.github.jqssun.helium",
        fgLabel = "Titanium",
        instruction = "abrir Ajustes",
        resolvedPkg = "com.android.settings",
      ),
    )
    // Explicitly naming the current app is allowed
    assertFalse(
      AgentLoop.isRedundantSameAppLaunch(
        requestedApp = "Titanium",
        fgPkg = "io.github.jqssun.helium",
        fgLabel = "Titanium",
        instruction = "open Titanium",
        resolvedPkg = "io.github.jqssun.helium",
      ),
    )
  }

  @Test
  fun v171_earlyVoiceFinalConfirmMergesWithoutOrphanCardAndTargetDetailPopulatesActioned() {
    // 1. VOICE_EARLY executes action -> VOICE_FINAL with same transcript merges into VOICE_EARLY+FINAL
    val earlyUtt = LifecycleFlightRecorder.recordHeard(
      source = "VOICE_EARLY",
      candidates = listOf("visit example.com"),
      chosenRaw = "visit example.com",
      wakeMatched = true,
      wakeScorePct = 95,
      chainOpen = true,
      chainRemainingMs = 44_800L,
      pauseMs = 180L,
      routeOutcome = "ACCEPTED",
      routeReason = "fast reflex early dispatch",
    )
    val steps = LifecycleFlightRecorder.recordWorkflowInterpreted(
      utteranceId = earlyUtt,
      effectiveRaw = "visit example.com",
      splitSteps = listOf("visit example.com"),
      enqueuedAtElapsed = fakeNow,
    )
    LifecycleFlightRecorder.beginStepExecution(steps[0].stepUid, queueWaitMs = 2.0)
    LifecycleFlightRecorder.recordDecision(0, "PRE_LOOP_URL", "direct URL launch \"example.com\"")
    LifecycleFlightRecorder.recordAction(
      command = "open_url \"example.com\"",
      status = "OK",
      actionMs = 18.0,
      settleMs = 420.0,
      uiDiff = "pkg:settings->browser",
      targetDetail = "url=example.com",
    )
    fakeNow += 440L
    LifecycleFlightRecorder.finishStep(steps[0].stepUid, "COMPLETED", "Completed (opened example.com)", "tot=440ms")

    // Final ASR arrives 700ms later: MUST merge into existing UTT instead of creating an orphan "(none)" card!
    assertTrue(
      LifecycleFlightRecorder.confirmEarlyUtterance(
        earlyNorm = CommandChainRunner.normalizePhrase("visit example.com"),
        finalCandidates = listOf("visit example.com"),
      ),
    )
    val report = LifecycleFlightRecorder.formatInspectorReport(maxUtterances = 8)
    assertTrue("Expected merged VOICE_EARLY+FINAL badge, got:\n$report", report.contains("[VOICE_EARLY+FINAL]"))
    assertTrue("Expected targetDetail 'on url=example.com' in 3. ACTIONED, got:\n$report", report.contains("on url=example.com"))
    assertFalse("Must never show '(zero OS/UI actions executed)' when URL action ran", report.contains("(zero OS/UI actions executed)"))
  }

  @Test
  fun v172_chatSearchChainingGuardrailsSovHinglishPhoneticNamesAndComposeBoxIsolation() {
    // 1. Hinglish SOV + ASR homophone "chart" ("Ishan Bakshi ki chart PE click Karo") parses explicit chat target
    val sovParsed = InAppTabResolver.parseInAppIntent("Ishan Bakshi ki chart PE click Karo")
    assertNotNull("Expected SOV Hinglish chat-open intent to parse", sovParsed)
    assertTrue(sovParsed!!.isExplicitChatTarget)
    assertEquals("Ishan Bakshi", sovParsed.targetQuery)

    val sovOpen = InAppTabResolver.parseInAppIntent("Ishaan ki chat kholo")
    assertNotNull(sovOpen)
    assertTrue(sovOpen!!.isExplicitChatTarget)
    assertEquals("Ishaan", sovOpen.targetQuery)

    val possessiveEn = InAppTabResolver.parseInAppIntent("open Ishan Bakshi's chat")
    assertNotNull(possessiveEn)
    assertTrue(possessiveEn!!.isExplicitChatTarget)
    assertEquals("Ishan Bakshi", possessiveEn.targetQuery)

    // 2. Phonetic doubled-letter resilience ("open Chat by Ishaan" <-> "Ishan Bakshi · Yesterday")
    val listScreen = listOf(
      DiveElement(index = 2, kind = "ImageButton", label = "Search", cx = 1280, cy = 180, clickable = true, identifier = "menuitem_search"),
      DiveElement(index = 4, kind = "Button", label = "Links", cx = 540, cy = 320, clickable = true, identifier = "search_filter_chip_links"),
      DiveElement(index = 5, kind = "ViewGroup", label = "Ask Meta AI: Ishaan", cx = 720, cy = 480, clickable = true),
      DiveElement(index = 12, kind = "LinearLayout", label = "*Romeo \u00B7 Yesterday", cx = 720, cy = 945, clickable = true, identifier = "contact_row_container"),
      DiveElement(index = 18, kind = "LinearLayout", label = "Ishan Bakshi \u00B7 See you tomorrow", cx = 720, cy = 1640, clickable = true, identifier = "contact_row_container"),
    )

    // Search filter chips ("Links" with id="search_filter_chip_links") must NEVER be chosen as a Search bar!
    val searchCtrl = ControlService.findBestSearchControl(listOf(listScreen[1]))
    org.junit.Assert.assertNull("Filter chip 'Links' must never be mistaken for a Search input/button", searchCtrl)
    assertEquals(2, ControlService.findBestSearchControl(listScreen)?.index)

    // Search result picker with excludeSearchEchoes=true skips "Links" and "Ask Meta AI: Ishaan" and picks #18 "Ishan Bakshi"!
    val phoneticHit = InAppTabResolver.findBestInAppControl(
      targetQuery = "Ishaan",
      elements = listScreen,
      foregroundAppLabel = "Messenger",
      excludeSearchEchoes = true,
    )
    assertNotNull("Expected phonetic match 'Ishaan' -> 'Ishan Bakshi'", phoneticHit)
    assertEquals(18, phoneticHit!!.first.index)

    // Direct Tier-0 InstantGrammar matches both "open Chat by Ishaan" and "Ishan Bakshi ki chart PE click Karo" in 1ms!
    val tier0En = InstantGrammar.match("open Chat by Ishaan", listScreen, null, isOnHomeLauncher = false, foregroundAppLabel = "Messenger")
    assertTrue(tier0En is InstantGrammar.InstantOp.TapElement && tier0En.element.index == 18)

    val tier0Hi = InstantGrammar.match("Ishan Bakshi ki chart PE click Karo", listScreen, null, isOnHomeLauncher = false, foregroundAppLabel = "Messenger")
    assertTrue(tier0Hi is InstantGrammar.InstantOp.TapElement && tier0Hi.element.index == 18)

    // 3. Wrong-person row tap guard blocks tapping "*Romeo" (#12) when target is "Ishan Bakshi", while allowing Search (#2)
    assertTrue(InAppTabResolver.isUnrelatedPersonRowTap("Ishan Bakshi", listScreen[3]))
    assertFalse(InAppTabResolver.isUnrelatedPersonRowTap("Ishan Bakshi", listScreen[4]))
    assertFalse(InAppTabResolver.isUnrelatedPersonRowTap("Ishaan", listScreen[4]))
    assertFalse(InAppTabResolver.isUnrelatedPersonRowTap("Ishan Bakshi", listScreen[0]))

    // 4. Compose field vs. Search field isolation: "Message" (id=entry) is a compose field and NEVER a search field!
    val messageComposeBox = DiveElement(
      index = 24,
      kind = "EditText",
      label = "Message",
      cx = 640,
      cy = 2940,
      editable = true,
      clickable = true,
      identifier = "entry",
    )
    val realSearchInput = DiveElement(
      index = 4,
      kind = "EditText",
      label = "Search\u2026",
      cx = 853,
      cy = 218,
      editable = true,
      clickable = true,
      identifier = "search_input",
    )
    assertTrue(ControlService.isComposeOrMessageField(messageComposeBox))
    assertFalse(ControlService.isSearchOrAddressField(messageComposeBox))
    assertFalse(ControlService.isComposeOrMessageField(realSearchInput))
    assertTrue(ControlService.isSearchOrAddressField(realSearchInput))

    // 5. Single-utterance cross-app Hinglish chat chain splits into open_app + in-app chat open
    assertEquals(
      listOf("open_app ChatApp", "Ishan Bakshi ki chat kholo"),
      CommandChainRunner.splitCrossAppWorkflow("ChatApp mein Ishan Bakshi ki chat kholo"),
    )

    // 6. English-ASR Hinglish homophones ("ronit Ke messages Holo", "chats par jao") stay accepted in active chain
    assertTrue(CommandChainRunner.isLikelyChainedCommand("ronit Ke messages Holo", justWoke = false))
    assertTrue(CommandChainRunner.isLikelyChainedCommand("chats par jao", justWoke = false))
    val holoParsed = InAppTabResolver.parseInAppIntent("ronit Ke messages Holo")
    assertNotNull(holoParsed)
    assertTrue(holoParsed!!.isExplicitChatTarget)
    assertEquals("ronit", holoParsed.targetQuery)

    // 7. Custom GemmaDive E2B .litertlm bundle resolves to E2B_CUSTOM without breaking stock E2B or E4B
    assertEquals(ModelCatalog.E2B_CUSTOM, ModelCatalog.detectFromName("gemma-4-E2B-gemmadive-android.litertlm"))
    assertEquals(ModelCatalog.E2B, ModelCatalog.detectFromName("gemma-4-E2B-it-gpu.litertlm"))
    assertEquals(ModelCatalog.E4B, ModelCatalog.detectFromName("gemma-4-E4B-it-gpu.litertlm"))
  }
}
