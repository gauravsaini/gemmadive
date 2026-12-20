package com.gemmadive.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Unit test suite for the v1.7.0 First-Principles "Turing Tape" Engine:
 * 1. Falsifiable Post-Condition Contracts (`ActionPostConditionOracle`): detects silent false-positive
 *    app launches, missing editable focus, and unverified text commits while confirming valid transitions.
 * 2. Finite State-Space Graph Cycle Detector (`StateSpaceCycleGraph`): detects both 1-state self-loops
 *    (`S1 -> S1`) and 2-state / 3-state popup-oscillation cycles (`S1 -> S2 -> S1`) and prunes dead edges.
 * 3. Exclusive Sub-Clock Conservation Law (`computeExclusiveClocks`): proves sub-clocks ALWAYS sum to
 *    100% of `total_ms` even when `startAndSettle()` runs inside `openApp()` (eliminating double-counting).
 * 4. True Token Physics & Critical-Path Parallel Slack: separates prefill vs. decode `tok/s`, isolates
 *    image tokens, computes Shannon decision bits (`log2 N`), and identifies the zero-slack critical branch.
 */
class TuringMachineOracleTest {

  @Test
  fun postConditionOracle_catchesSilentFalseSuccessOnSameAppAndVerifiesRealTransitions() {
    val before = TuringMachineOracle.UiStatePoint(
      pkg = "io.browser.client",
      onHome = false,
      screenHash = 0x1111L,
      uiSig = "browser|1|Example",
      isModal = false,
      focusedEditableLabel = null,
      focusedEditableValue = "",
      topContentFingerprint = 0xAAAAL,
      actionableCount = 12,
    )

    // 1. Silent false success: OpenApp("SystemSettings") returned ok=true, but foreground stayed in browser!
    val openContract = TuringMachineOracle.predictPostCondition(
      action = DiveAction.OpenApp("SystemSettings"),
      targetElement = null,
      resolvedTargetPkg = "com.vendor.systemsettings",
    )
    val falseVerdict = TuringMachineOracle.verifyPostCondition(openContract, true, before, before)
    assertFalse(falseVerdict.satisfied)
    assertTrue("Expected self-falsification contradiction when fgPkg did not switch", falseVerdict.contradiction)

    // 2. Real app switch satisfies PKG_SWITCH with zero contradiction
    val afterSwitch = before.copy(
      pkg = "com.vendor.systemsettings",
      screenHash = 0x2222L,
      uiSig = "systemsettings|2|Main",
    )
    val trueVerdict = TuringMachineOracle.verifyPostCondition(openContract, true, before, afterSwitch)
    assertTrue(trueVerdict.satisfied)
    assertFalse(trueVerdict.contradiction)

    // 3. Editable tap contract requires focusedEditable != null or UI mutation
    val editEl = DiveElement(index = 4, kind = "EditText", label = "Message", cx = 400, cy = 900, editable = true, clickable = true)
    val focusContract = TuringMachineOracle.predictPostCondition(DiveAction.Tap(4), editEl)
    val missedFocus = TuringMachineOracle.verifyPostCondition(focusContract, true, before, before)
    assertTrue(missedFocus.contradiction)

    val gainedFocus = before.copy(focusedEditableLabel = "Message", uiSig = "browser|1|Example|focused")
    val okFocus = TuringMachineOracle.verifyPostCondition(focusContract, true, before, gainedFocus)
    assertTrue(okFocus.satisfied)
    assertFalse(okFocus.contradiction)
  }

  @Test
  fun stateSpaceCycleGraph_detectsTwoStatePopupOscillationAndPrunesDeadEdges() {
    val graph = TuringMachineOracle.StateSpaceCycleGraph()
    val statePage = 0x1001L
    val statePopupMenu = 0x2002L

    // Step 1: Page -> Popup opens (S1 -> S2)
    val c1 = graph.recordTransition(statePage, "tap:More options", statePopupMenu, isRepeatableNavigation = false)
    assertFalse(c1.isCycle)

    // Step 2: Popup -> Page returns to S1 (S2 -> S1): marks closing edge dead, visit #2 to S1
    val c2 = graph.recordTransition(statePopupMenu, "tap:More options", statePage, isRepeatableNavigation = false)
    assertFalse("2nd visit warns & prunes edge; 3rd revisit trips terminal cycle break", c2.isCycle)
    assertEquals(2, c2.cycleLength)
    assertTrue(graph.isDeadEdge(statePopupMenu, "tap:More options"))

    // Step 3: Another oscillation S1 -> S2 -> S1 trips terminal cycle break immediately!
    graph.recordTransition(statePage, "tap:Other menu", statePopupMenu, isRepeatableNavigation = false)
    val c4 = graph.recordTransition(statePopupMenu, "tap:Dismiss", statePage, isRepeatableNavigation = false)
    assertTrue("Expected 2-state cycle break on 3rd visit to S1 without goal progress", c4.isCycle)
    assertEquals(2, c4.cycleLength)

    // Repeatable scroll navigation (swipe:up) is never falsely blocked as a dead edge
    val scrollGraph = TuringMachineOracle.StateSpaceCycleGraph()
    for (i in 1..5) {
      val sc = scrollGraph.recordTransition(0x5555L, "swipe:up", 0x5555L, isRepeatableNavigation = true)
      assertFalse(sc.isCycle)
    }
  }

  @Test
  fun exclusiveClocks_eliminateDoubleCountedSettleAndConserveTotalWallTime() {
    // Reproduces live trace bug: total=1222ms, rawActionMs=1162ms (which included 1146ms of startAndSettle), settleMs=1146ms
    val excl = TuringMachineOracle.computeExclusiveClocks(
      totalMs = 1222.0,
      observeMs = 1.0,
      encodeMs = 0.0,
      prefillMs = 0.0,
      decodeMs = 0.0,
      rawActionMs = 1162.0,
      settleMs = 1146.0,
      nestedSettleInsideActionMs = 1146.0,
      parseMs = 0.0,
    )
    // Pure dispatch is 1162 - 1146 = 16ms (NOT 1162ms!), settle is 1146ms, overhead is 59ms, and sum == 1222.0ms!
    assertEquals(16.0, excl.pureDispatchMs, 0.01)
    assertEquals(1146.0, excl.settleMs, 0.01)
    assertEquals(1222.0, excl.sumCheckMs(), 0.01)
  }

  @Test
  fun modelCallPhysicsAndParallelSlack_separatePrefillFromDecodeAndIdentifyCriticalBranch() {
    val call = TuringMachineOracle.ModelCallPhysics(
      callIndex = 1,
      lane = "VISION",
      width = 432,
      height = 936,
      imageBytes = 38_400,
      encodeMs = 11.0,
      prefillTtftMs = 800.0,
      decodeMs = 100.0,
      totalInferMs = 900.0,
      beforeTokens = 200,
      afterTokens = 610, // +410 total tokens
      promptChars = 600, // ~150 text tokens -> ~256 image tokens
      replyChars = 14,   // ~4 output tokens
      actionableCount = 16, // log2(16) == 4.0 bits of decision information!
    )
    assertEquals(4.0, call.decisionBits, 0.001)
    assertEquals(4, call.estOutputTokens)
    assertEquals(406, call.estInputTokens)
    assertTrue("Expected positive isolated image tokens, got ${call.estImageTokens}", call.estImageTokens > 200)
    // Decode speed is 4 tokens / 0.1s = 40 tok/s (NOT 410 / 0.9s = 455 tok/s!)
    assertEquals(40.0, call.decodeTokPerSec, 0.5)
    assertTrue(call.prefillTokPerSec > 450.0)

    val overlap = TuringMachineOracle.ParallelOverlapSample(
      wallMs = 92.0,
      screenshotMs = 89.0,
      kvPrepMs = 34.0,
      routeMs = 0.6,
    )
    assertEquals("screenshot", overlap.criticalBranch)
    assertEquals(55.0, overlap.criticalSlackMs, 0.01)
  }
}
