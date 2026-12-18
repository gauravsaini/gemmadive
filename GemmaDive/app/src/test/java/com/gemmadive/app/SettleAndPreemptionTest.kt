package com.gemmadive.app

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class SettleAndPreemptionTest {

  @Test
  fun settleSignalWakesImmediatelyOnEvent() = runBlocking {
    val signal = SettleSignal()
    val before = signal.seq()
    val startNs = System.nanoTime()

    val waiter = async(Dispatchers.Default) {
      signal.awaitChangeAfter(before, timeoutMs = 400L)
    }
    delay(15L)
    val pushed = signal.notifyEvent()
    val result = waiter.await()
    val elapsedMs = (System.nanoTime() - startNs) / 1_000_000L

    assertNotNull(result)
    assertEquals(pushed, result)
    assertTrue("Expected fast wake (<150ms), got ${elapsedMs}ms", elapsedMs < 150L)
  }

  @Test
  fun settleSignalReturnsFastIfEventAlreadyArrived() = runBlocking {
    val signal = SettleSignal()
    val before = signal.seq()
    val pushed = signal.notifyEvent()

    val result = signal.awaitChangeAfter(before, timeoutMs = 200L)
    assertEquals(pushed, result)
  }

  @Test
  fun settleSignalReturnsNullOnTimeout() = runBlocking {
    val signal = SettleSignal()
    val before = signal.seq()

    val result = signal.awaitChangeAfter(before, timeoutMs = 40L)
    assertNull(result)
  }

  @Test
  fun queuePreemptDropsStaleCommandsAndBumpsEpoch() {
    val q = ChainQueueState<String>()
    val initialEpoch = q.stopEpoch
    q.enqueue("open telegram")
    q.enqueue("tap saved messages")
    q.enqueue("type hello")
    assertEquals(3, q.size())

    val (cleared, newEpoch) = q.preemptWith("go home")
    assertEquals(3, cleared)
    assertEquals(initialEpoch + 1L, newEpoch)
    assertEquals(1, q.size())
    assertEquals("go home", q.poll())
    assertNull(q.poll())
  }

  @Test
  fun earlyDispatchRejectsIncompleteFragments() {
    org.junit.Assert.assertFalse(CommandChainRunner.canEarlyDispatch("search for"))
    org.junit.Assert.assertFalse(CommandChainRunner.canEarlyDispatch("navigate to"))
    org.junit.Assert.assertFalse(CommandChainRunner.canEarlyDispatch("select the"))
    assertTrue(CommandChainRunner.canEarlyDispatch("open Firefox"))
    assertTrue(CommandChainRunner.canEarlyDispatch("search for weather"))
  }

  @Test
  fun instantGrammarMatchesScrollToBottomOfPage() {
    val opBottom = InstantGrammar.match("scroll to the bottom of the page", emptyList(), null)
    assertTrue(opBottom is InstantGrammar.InstantOp.ScrollToEdge && opBottom.toBottom)
    val opTop = InstantGrammar.match("scroll to the top of the page", emptyList(), null)
    assertTrue(opTop is InstantGrammar.InstantOp.ScrollToEdge && !opTop.toBottom)
  }

  @Test
  fun userTakeoverStopsChainOnExternalTapOrKeyboard() {
    val now = 10_000L
    // Real user click outside own-action grace window stops the chain.
    assertTrue(
      UserInterventionDetector.shouldStopChainForEvent(
        eventType = UserInterventionDetector.EVENT_VIEW_CLICKED,
        nowElapsed = now,
        lastOwnGestureElapsed = 0L,
        lastOwnActionElapsed = now - 600L,
        lastOwnTypeElapsed = 0L,
        isOwnPackage = false,
        isChainActive = true,
      ),
    )
    // Own injected click within grace window must NOT stop the chain.
    org.junit.Assert.assertFalse(
      UserInterventionDetector.shouldStopChainForEvent(
        eventType = UserInterventionDetector.EVENT_VIEW_CLICKED,
        nowElapsed = now,
        lastOwnGestureElapsed = 0L,
        lastOwnActionElapsed = now - 100L,
        lastOwnTypeElapsed = 0L,
        isOwnPackage = false,
        isChainActive = true,
      ),
    )
    // Real user keyboard typing outside own-type grace window stops the chain.
    assertTrue(
      UserInterventionDetector.shouldStopChainForEvent(
        eventType = UserInterventionDetector.EVENT_VIEW_TEXT_CHANGED,
        nowElapsed = now,
        lastOwnGestureElapsed = 0L,
        lastOwnActionElapsed = now - 100L,
        lastOwnTypeElapsed = now - 800L,
        isOwnPackage = false,
        isChainActive = true,
      ),
    )
    // Own typeText within grace window must NOT stop the chain.
    org.junit.Assert.assertFalse(
      UserInterventionDetector.shouldStopChainForEvent(
        eventType = UserInterventionDetector.EVENT_VIEW_TEXT_CHANGED,
        nowElapsed = now,
        lastOwnGestureElapsed = 0L,
        lastOwnActionElapsed = 0L,
        lastOwnTypeElapsed = now - 120L,
        isOwnPackage = false,
        isChainActive = true,
      ),
    )
    // Own-package events never trigger takeover.
    org.junit.Assert.assertFalse(
      UserInterventionDetector.shouldStopChainForEvent(
        eventType = UserInterventionDetector.EVENT_VIEW_CLICKED,
        nowElapsed = now,
        lastOwnGestureElapsed = 0L,
        lastOwnActionElapsed = 0L,
        lastOwnTypeElapsed = 0L,
        isOwnPackage = true,
        isChainActive = true,
      ),
    )
  }

  @Test
  fun bareComposeTapsComposeButtonWithoutTypingPlaceholderHello() {
    assertTrue(InstantGrammar.isBareComposeUtterance("compose"))
    assertTrue(InstantGrammar.isBareComposeUtterance("compose a new message"))
    assertTrue(InstantGrammar.isBareComposeUtterance("please start a new chat"))
    org.junit.Assert.assertFalse(InstantGrammar.isBareComposeUtterance("compose a message to Ekta"))
    org.junit.Assert.assertFalse(InstantGrammar.isBareComposeUtterance("compose a message saying hello"))

    val composeFab = DiveElement(
      index = 16,
      kind = "Button",
      label = "Compose new message",
      cx = 920,
      cy = 2100,
      clickable = true,
    )
    val op = InstantGrammar.match("compose a new message", listOf(composeFab), null)
    assertTrue(op is InstantGrammar.InstantOp.TapElement && op.element.index == 16)
  }

  @Test
  fun typeMessageStripsCommandNounAndHomeButtonHitsTier0() {
    val focused = DiveElement(
      index = -1,
      kind = "EditText",
      label = "Text message",
      cx = 400,
      cy = 2000,
      editable = true,
      clickable = true,
    )
    val typed = InstantGrammar.match("type message hi this is an automated check", emptyList(), focused)
    assertTrue(typed is InstantGrammar.InstantOp.TypeDirect)
    assertEquals("hi this is an automated check", (typed as InstantGrammar.InstantOp.TypeDirect).text)

    assertEquals(AgentLoop.Companion.LocalCmd.Home, AgentLoop.localCommand("home button"))
    assertTrue(InstantGrammar.match("home button", emptyList(), null) === InstantGrammar.InstantOp.Home)
  }
}
