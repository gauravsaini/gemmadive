package com.gemmadive.app

import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

/**
 * Automated permutation & combination test matrix covering:
 * 1. All 3! = 6 permutations of {Home, Back, Recents} + 4-step navigation chains
 * 2. Browser scroll chains (scroll down -> a little more -> scroll to bottom -> scroll to top -> back -> home)
 * 3. Telegram messaging chains (open Telegram -> tap Saved Messages -> type -> tap Send / press enter -> back -> home)
 * 4. Missed-action mid-chain queue auto-flush (no downstream misfires on wrong screen)
 * 5. Hard Stop clearing 5+ queued commands + bumping stopEpoch to drop stale speech partials
 * 6. TaskMemory strict correction-only merge (failed command never pollutes next chained step)
 * 7. UI-Engram canonical hashing & context construction microsecond baseline
 */
class ChainPermutationsTest {

  private var fakeNow = 10_000L

  private val telegramChatListScreen = listOf(
    DiveElement(index = 1, kind = "ImageButton", label = "Open navigation menu", cx = 72, cy = 140, clickable = true),
    DiveElement(index = 2, kind = "ImageButton", label = "Search", cx = 1320, cy = 140, clickable = true, identifier = "menu_search"),
    DiveElement(index = 3, kind = "ViewGroup", label = "Saved Messages · chain check", cx = 540, cy = 360, clickable = true),
    DiveElement(index = 4, kind = "ViewGroup", label = "Telegram · Login code", cx = 540, cy = 560, clickable = true),
  )

  private val telegramThreadFocusedField = DiveElement(
    index = 5,
    kind = "EditText",
    label = "Message",
    cx = 520,
    cy = 2920,
    editable = true,
    clickable = true,
    identifier = "chat_text_edit",
  )

  private val telegramThreadScreen = listOf(
    DiveElement(index = 1, kind = "ImageButton", label = "Go back", cx = 72, cy = 140, clickable = true),
    DiveElement(index = 2, kind = "TextView", label = "Saved Messages", cx = 360, cy = 140, clickable = false),
    telegramThreadFocusedField,
    DiveElement(index = 6, kind = "ImageView", label = "Send", cx = 1340, cy = 2920, clickable = true, identifier = "chat_send_button"),
  )

  @Before
  fun setUp() {
    fakeNow = 10_000L
    InstantGrammar.clockMs = { fakeNow }
    TaskMemory.clockMs = { fakeNow }
    InstantGrammar.clear()
    TaskMemory.clear()
  }

  @After
  fun tearDown() {
    InstantGrammar.clockMs = { android.os.SystemClock.elapsedRealtime() }
    TaskMemory.clockMs = { System.currentTimeMillis() }
    InstantGrammar.clear()
    TaskMemory.clear()
  }

  @Test
  fun allSixPermutationsOfBackHomeRecentsExecuteInZeroModelInstantLane() {
    val primitives = listOf(
      "home" to InstantGrammar.InstantOp.Home::class,
      "back" to InstantGrammar.InstantOp.Back::class,
      "recents" to InstantGrammar.InstantOp.Recents::class,
    )
    val perms = listOf(
      listOf(0, 1, 2),
      listOf(0, 2, 1),
      listOf(1, 0, 2),
      listOf(1, 2, 0),
      listOf(2, 0, 1),
      listOf(2, 1, 0),
    )

    for (order in perms) {
      InstantGrammar.clear()
      for (idx in order) {
        val (utterance, expectedClass) = primitives[idx]
        assertTrue(
          "Expected '$utterance' to be accepted in chain window",
          CommandChainRunner.isLikelyChainedCommand(utterance, justWoke = false),
        )
        val op = InstantGrammar.match(utterance, emptyList(), focusedField = null)
        assertNotNull("Expected InstantOp for '$utterance' in perm $order", op)
        assertEquals(expectedClass, op!!::class)
        InstantGrammar.recordExecuted(op)
        fakeNow += 250L
      }
    }

    // Verify ActionParser and LocalCmd parity for Recents variants
    assertEquals(DiveAction.Recents, ActionParser.parseLine("recents"))
    assertEquals(DiveAction.Recents, ActionParser.parseLine("app_switcher"))
    assertEquals(AgentLoop.Companion.LocalCmd.Recents, AgentLoop.localCommand("open recents"))
    assertEquals(AgentLoop.Companion.LocalCmd.Recents, AgentLoop.localCommand("show recents"))
  }

  @Test
  fun browserScrollPermutationsDownLittleMoreToBottomToTopAndBack() {
    val sequence = listOf(
      "scroll down",
      "a little more",
      "again",
      "scroll to bottom",
      "a little more",
      "scroll to top",
      "go back",
      "go home",
    )

    val ops = mutableListOf<InstantGrammar.InstantOp>()
    for (phrase in sequence) {
      assertTrue(
        "Phrase '$phrase' must pass chain command filter",
        CommandChainRunner.isLikelyChainedCommand(phrase, justWoke = false),
      )
      val op = InstantGrammar.match(phrase, emptyList(), focusedField = null)
      assertNotNull("Phrase '$phrase' must match InstantGrammar", op)
      ops.add(op!!)
      InstantGrammar.recordExecuted(op)
      fakeNow += 400L
    }

    assertEquals(InstantGrammar.InstantOp.Scroll("up", 1.0f, "scroll down"), ops[0])
    assertEquals(InstantGrammar.InstantOp.Scroll("up", 0.45f, "scroll down (a little more)"), ops[1])
    assertEquals(InstantGrammar.InstantOp.Scroll("up", 1.0f, "scroll down (a little more) (again)"), ops[2])
    assertEquals(InstantGrammar.InstantOp.ScrollToEdge(toBottom = true, label = "scroll to bottom"), ops[3])
    assertEquals(InstantGrammar.InstantOp.Scroll("up", 0.45f, "scroll to bottom (a little more)"), ops[4])
    assertEquals(InstantGrammar.InstantOp.ScrollToEdge(toBottom = false, label = "scroll to top"), ops[5])
    assertEquals(InstantGrammar.InstantOp.Back, ops[6])
    assertEquals(InstantGrammar.InstantOp.Home, ops[7])

    // Verify ActionParser parses model-emitted scroll_bottom / scroll_top lines too
    assertEquals(DiveAction.ScrollToEdge(true), ActionParser.parseLine("scroll_bottom"))
    assertEquals(DiveAction.ScrollToEdge(true), ActionParser.parseLine("scroll to bottom"))
    assertEquals(DiveAction.ScrollToEdge(false), ActionParser.parseLine("scroll_top"))
  }

  @Test
  fun telegramMessagingChainPermutationsTapChatTypeSendRecentsHome() {
    // Step 1: On Telegram chat list -> "tap Saved Messages"
    val tapChat = InstantGrammar.match("tap Saved Messages", telegramChatListScreen, focusedField = null)
    assertTrue(tapChat is InstantGrammar.InstantOp.TapElement)
    assertEquals(3, (tapChat as InstantGrammar.InstantOp.TapElement).element.index)

    // Step 2: Inside thread with focused Message field -> "type Automated chain test ok"
    val typeMsg = InstantGrammar.match(
      "type Automated chain test ok",
      telegramThreadScreen,
      focusedField = telegramThreadFocusedField,
    )
    assertEquals(InstantGrammar.InstantOp.TypeDirect("Automated chain test ok"), typeMsg)

    // Step 3A: Variant A -> "tap Send"
    val tapSend = InstantGrammar.match("tap Send", telegramThreadScreen, focusedField = telegramThreadFocusedField)
    assertTrue(tapSend is InstantGrammar.InstantOp.TapElement)
    assertEquals("chat_send_button", (tapSend as InstantGrammar.InstantOp.TapElement).element.identifier)

    // Step 3B: Variant B -> "press enter"
    val pressEnter = InstantGrammar.match("press enter", telegramThreadScreen, focusedField = telegramThreadFocusedField)
    assertEquals(InstantGrammar.InstantOp.PressEnter, pressEnter)

    // Step 4 -> 5 -> 6: "back" -> "recents" -> "home"
    assertEquals(InstantGrammar.InstantOp.Back, InstantGrammar.match("back", telegramChatListScreen, null))
    assertEquals(InstantGrammar.InstantOp.Recents, InstantGrammar.match("app switcher", emptyList(), null))
    assertEquals(InstantGrammar.InstantOp.Home, InstantGrammar.match("home screen", emptyList(), null))
  }

  @Test
  fun missedChainedStepFlushesAllDownstreamQueuedCommands() {
    val q = ChainQueueState<String>()
    q.enqueue("tap NonExistentButtonXYZ")
    q.enqueue("type hello from telegram")
    q.enqueue("tap Send")
    q.enqueue("go home")

    // Worker pulls step 1 ("tap NonExistentButtonXYZ")
    assertEquals("tap NonExistentButtonXYZ", q.poll())
    assertEquals(3, q.size())

    // Step 1 fails (completed = false, dismissed = false) -> must flush remaining 3 commands!
    val dropped = q.flushOnMissedStep(completed = false, dismissed = false)
    assertEquals(3, dropped)
    assertEquals(0, q.size())
  }

  @Test
  fun hardStopClearsFiveQueuedCommandsAndBumpsEpochToDropStalePartials() {
    val q = ChainQueueState<String>()
    val initialEpoch = q.stopEpoch
    listOf("open Telegram", "tap Saved Messages", "type ping", "tap Send", "go home").forEach {
      q.enqueue(it)
    }
    assertEquals(5, q.size())

    val (cleared, nextEpoch) = q.clearForStop()
    assertEquals(5, cleared)
    assertEquals(0, q.size())
    assertEquals(initialEpoch + 1L, nextEpoch)

    // Verify all spoken stop variants resolve to LocalCmd.Stop
    for (word in listOf("stop", "stop it", "cancel", "cancel that", "never mind", "ruko", "bas")) {
      assertEquals(AgentLoop.Companion.LocalCmd.Stop, AgentLoop.localCommand(word))
    }
  }

  @Test
  fun failedStepNeverPollutesNextChainedCommandUnlessExplicitCorrection() {
    // Simulate a missed command finishing at t = 10_000
    TaskMemory.end(
      instruction = "tap MissingButtonXYZ",
      history = listOf("tap_text \"MissingButtonXYZ\" -> failed"),
      succeeded = false,
    )
    fakeNow += 800L // Within 5s window!

    // Next chained command is an ordinary instruction (even without a leading verb like "Saved Messages" or "recents")
    val (next1, hist1) = TaskMemory.take("recents")
    assertEquals("recents", next1)
    assertTrue(hist1.isEmpty())

    val (next2, hist2) = TaskMemory.take("scroll to bottom")
    assertEquals("scroll to bottom", next2)
    assertTrue(hist2.isEmpty())

    // Explicit correction ("no tap Saved Messages instead") MUST still merge!
    val (corr, corrHist) = TaskMemory.take("no tap Saved Messages instead")
    assertEquals("tap MissingButtonXYZ\nno tap Saved Messages instead", corr)
    assertEquals(1, corrHist.size)
  }

  @Test
  fun uiEngramContextBuildBaselineUnder250MicrosecondsPerCall() {
    // Warm up HotSpot JIT before timing
    repeat(3_000) {
      UiEngram.buildContext(
        pkg = "org.telegram.messenger",
        elements = telegramThreadScreen,
        screenW = 1440,
        screenH = 3120,
        prevActions = listOf("open \"Telegram\" -> ok", "tap 3 (Saved Messages) -> ok"),
        instruction = "send message \"hello world\"",
      )
    }
    val iters = 1_000
    val startNs = System.nanoTime()
    var sink = 0L
    var sampleNgram3 = 0L
    repeat(iters) {
      val ctx = UiEngram.buildContext(
        pkg = "org.telegram.messenger",
        elements = telegramThreadScreen,
        screenW = 1440,
        screenH = 3120,
        prevActions = listOf("open \"Telegram\" -> ok", "tap 3 (Saved Messages) -> ok"),
        instruction = "send message \"hello world\"",
      )
      sampleNgram3 = ctx.ngram3
      sink = sink * 31L + ctx.ngram3
    }
    val avgUs = (System.nanoTime() - startNs) / 1_000.0 / iters
    println("UI_ENGRAM_BUILD_CONTEXT_AVG_US=$avgUs (sink=$sink)")
    assertTrue("Expected non-zero ngram hash", sampleNgram3 != 0L)
    assertTrue("Expected UiEngram.buildContext < 250us on JVM, got ${avgUs}us", avgUs < 250.0)

    // Hinglish verb canonicalization shares identical N-gram fingerprints with English
    val enCtx = UiEngram.buildContext(
      pkg = "org.telegram.messenger",
      elements = telegramThreadScreen,
      screenW = 1440,
      screenH = 3120,
      prevActions = listOf("open \"Telegram\" -> ok", "tap 3 (Saved Messages) -> ok"),
      instruction = "send message \"hello world\"",
    )
    val hiCtx = UiEngram.buildContext(
      pkg = "org.telegram.messenger",
      elements = telegramThreadScreen,
      screenW = 1440,
      screenH = 3120,
      prevActions = listOf("open \"Telegram\" -> ok", "tap 3 (Saved Messages) -> ok"),
      instruction = "bhejo message \"hello world\"",
    )
    assertEquals("send", hiCtx.verb)
    assertEquals("hello world", hiCtx.payloadSlot)
    assertEquals(enCtx.ngram3, hiCtx.ngram3)
  }
}
