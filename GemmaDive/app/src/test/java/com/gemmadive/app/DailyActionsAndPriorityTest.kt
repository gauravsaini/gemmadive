package com.gemmadive.app

import java.io.File
import java.nio.file.Files
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

/**
 * Verification suite for:
 * 1. WhatsApp `"open bapu zimidar"` false-success root cause & fix (`scoreLauncherAppMatch >= 60`,
 *    recency never promotes `score == 0`, in-app chat row wins when visible, off-screen chat stays in-app).
 * 2. Issue 1 `"Messages dikhao"` 3-level priority rule (current screen wins, view-here vs launch verbs,
 *    concept synonyms `messages <-> Inbox / Chats / Direct / dm` on current screen only).
 * 3. Issue 2 Complex Daily Actions: 120s volatile RAM `Scratchpad`, OTP/Link/Email/Phone regex extraction,
 *    password-field protection, `ActionParser` & `InstantGrammar` atomic/compound primitives,
 *    `CommandChainRunner.splitCrossAppWorkflow`, and zero `ui_engram.bin` leakage of private text.
 */
class DailyActionsAndPriorityTest {

  private lateinit var tempDir: File
  private lateinit var engramFile: File
  private var fakeNow = 50_000L

  private val instagramScreen = listOf(
    DiveElement(index = 1, kind = "ImageView", label = "Instagram", cx = 220, cy = 140, clickable = false),
    DiveElement(index = 2, kind = "ImageButton", label = "Notifications", cx = 1160, cy = 140, clickable = true, identifier = "news_tab"),
    DiveElement(index = 3, kind = "ImageButton", label = "Direct", cx = 1330, cy = 140, clickable = true, identifier = "direct_tab"),
    DiveElement(index = 4, kind = "ImageButton", label = "Home", cx = 180, cy = 2960, clickable = true, identifier = "feed_tab"),
    DiveElement(index = 5, kind = "ImageButton", label = "Search and explore", cx = 540, cy = 2960, clickable = true, identifier = "search_tab"),
    DiveElement(index = 6, kind = "ImageButton", label = "Profile", cx = 1260, cy = 2960, clickable = true, identifier = "profile_tab"),
  )

  private val whatsappCallsScreen = listOf(
    DiveElement(index = 1, kind = "TextView", label = "Calls", cx = 200, cy = 150, clickable = false),
    DiveElement(index = 2, kind = "ImageButton", label = "Search", cx = 1220, cy = 150, clickable = true, identifier = "menuitem_search"),
    DiveElement(index = 35, kind = "FrameLayout", label = "Chats", cx = 180, cy = 2890, clickable = true, identifier = "chats_tab"),
    DiveElement(index = 36, kind = "FrameLayout", label = "Updates", cx = 540, cy = 2890, clickable = true, identifier = "updates_tab"),
    DiveElement(index = 37, kind = "FrameLayout", label = "Communities", cx = 900, cy = 2890, clickable = true, identifier = "communities_tab"),
    DiveElement(index = 38, kind = "FrameLayout", label = "Calls", cx = 1260, cy = 2890, clickable = true, identifier = "calls_tab"),
  )

  private val whatsappChatsScreen = listOf(
    DiveElement(index = 1, kind = "TextView", label = "WhatsApp", cx = 240, cy = 150, clickable = false),
    DiveElement(index = 2, kind = "ImageButton", label = "Search", cx = 1220, cy = 150, clickable = true, identifier = "menuitem_search"),
    DiveElement(index = 3, kind = "ViewGroup", label = "Bapu Zimidar \u00B7 Sat Sri Akal", cx = 640, cy = 540, clickable = true, identifier = "contact_row_container"),
    DiveElement(index = 4, kind = "ViewGroup", label = "Family Group \u00B7 2 unread messages", cx = 640, cy = 780, clickable = true, identifier = "contact_row_container"),
    DiveElement(index = 35, kind = "FrameLayout", label = "Chats", cx = 180, cy = 2890, clickable = true, identifier = "chats_tab"),
    DiveElement(index = 38, kind = "FrameLayout", label = "Calls", cx = 1260, cy = 2890, clickable = true, identifier = "calls_tab"),
  )

  private val calculatorScreen = listOf(
    DiveElement(index = 1, kind = "EditText", label = "Calculation", value = "42", cx = 720, cy = 600, clickable = true, editable = true),
    DiveElement(index = 2, kind = "Button", label = "Clear", cx = 240, cy = 1400, clickable = true),
    DiveElement(index = 3, kind = "Button", label = "Equals", cx = 1200, cy = 2600, clickable = true),
  )

  @Before
  fun setUp() {
    tempDir = Files.createTempDirectory("daily_actions_test").toFile()
    engramFile = File(tempDir, "ui_engram_daily.bin")
    UiEngram.initWithFile(engramFile, forceRebind = true)
    fakeNow = 50_000L
    Scratchpad.clockMs = { fakeNow }
    InstantGrammar.clockMs = { fakeNow }
    Scratchpad.clear()
    InstantGrammar.clear()
  }

  @After
  fun tearDown() {
    Scratchpad.clockMs = { android.os.SystemClock.elapsedRealtime() }
    InstantGrammar.clockMs = { android.os.SystemClock.elapsedRealtime() }
    Scratchpad.clear()
    InstantGrammar.clear()
    tempDir.deleteRecursively()
  }

  @Test
  fun whatsappOpenContactNeverFalseMatchesInstalledAppsViaRecency() {
    val installedApps = listOf(
      "WhatsApp" to "com.whatsapp",
      "Messages" to "com.samsung.android.messaging",
      "Google Messages" to "com.google.android.apps.messaging",
      "Chrome" to "com.android.chrome",
      "Instagram" to "com.instagram.android",
      "Settings" to "com.android.settings",
      "X" to "com.twitter.android",
    )

    // Non-app contact/chat name ("bapu zimidar") MUST score 0 (< 60) on every installed app!
    for ((label, pkg) in installedApps) {
      val score = ControlService.scoreLauncherAppMatch("bapu zimidar", label, pkg)
      assertTrue(
        "Expected 'bapu zimidar' to score < 60 against $label ($pkg), got $score",
        score < ControlService.MIN_APP_MATCH_SCORE,
      )
    }

    // Real app names still score >= 60 cleanly; exact label + package-segment affinity breaks duplicate-label ties generically
    assertTrue(ControlService.scoreLauncherAppMatch("WhatsApp", "WhatsApp", "com.whatsapp") >= 100)
    assertTrue(
      ControlService.scoreLauncherAppMatch("Settings", "Settings", "com.android.settings") >
        ControlService.scoreLauncherAppMatch("Settings", "Settings", "com.google.android.cellbroadcastreceiver"),
    )
    assertTrue(
      ControlService.scoreLauncherAppMatch("Camera", "Camera", "com.vendor.camera") >
        ControlService.scoreLauncherAppMatch("Camera", "Camera", "com.vendor.helper"),
    )
    assertTrue(ControlService.scoreLauncherAppMatch("Messages", "Samsung Messages", "com.samsung.android.messaging") >= 60)
    assertTrue(ControlService.scoreLauncherAppMatch("Samsung Messages", "Samsung Messages", "com.samsung.android.messaging") >= 60)
    assertTrue(ControlService.scoreLauncherAppMatch("Chrome", "Google Chrome", "com.android.chrome") >= 60)

    // When "Bapu Zimidar" chat row IS visible on WhatsApp Chats screen, "open bapu zimidar" taps row #3 in 1ms!
    val visibleOp = InstantGrammar.match(
      utterance = "open bapu zimidar",
      elements = whatsappChatsScreen,
      focusedField = null,
      isOnHomeLauncher = false,
      foregroundAppLabel = "WhatsApp",
      isLauncherApp = { q -> installedApps.any { ControlService.scoreLauncherAppMatch(q, it.first, it.second) >= 60 } },
    )
    assertTrue(visibleOp is InstantGrammar.InstantOp.TapElement)
    assertEquals(3, (visibleOp as InstantGrammar.InstantOp.TapElement).element.index)

    // When on WhatsApp Calls tab ("go to chats" -> row 46 in analytics.jsonl), Tier 0 taps #35 Chats in 1ms!
    val goToChatsOp = InstantGrammar.match(
      utterance = "go to chats",
      elements = whatsappCallsScreen,
      focusedField = null,
      isOnHomeLauncher = false,
      foregroundAppLabel = "WhatsApp",
      isLauncherApp = { false },
    )
    assertTrue(goToChatsOp is InstantGrammar.InstantOp.TapElement)
    assertEquals(35, (goToChatsOp as InstantGrammar.InstantOp.TapElement).element.index)

    // When on WhatsApp Calls tab and "Bapu Zimidar" is off-screen, Tier 0 returns null (NOT OpenAppDirect!)
    // so AgentLoop searches inside WhatsApp instead of falsely reporting "done: opened bapu zimidar".
    val offScreenOp = InstantGrammar.match(
      utterance = "open bapu zimidar",
      elements = whatsappCallsScreen,
      focusedField = null,
      isOnHomeLauncher = false,
      foregroundAppLabel = "WhatsApp",
      isLauncherApp = { q -> installedApps.any { ControlService.scoreLauncherAppMatch(q, it.first, it.second) >= 60 } },
    )
    assertNull(offScreenOp)
  }

  @Test
  fun issue1_messagesDikhaoThreeLevelPriorityRuleAcrossInstagramLauncherAndCalculator() {
    val isKnownApp: (String) -> Boolean = { q ->
      ControlService.scoreLauncherAppMatch(q, "Messages", "com.samsung.android.messaging") >= 60 ||
        ControlService.scoreLauncherAppMatch(q, "Samsung Messages", "com.samsung.android.messaging") >= 60
    }

    // 1. Inside Instagram: "Messages dikhao" maps via concept alias ("messages" -> "Direct" [direct_tab])
    //    and taps Instagram's in-app Direct tab (#3), staying inside Instagram!
    val inInstagram = InstantGrammar.match(
      utterance = "Messages dikhao",
      elements = instagramScreen,
      focusedField = null,
      isOnHomeLauncher = false,
      foregroundAppLabel = "Instagram",
      isLauncherApp = isKnownApp,
    )
    assertTrue("Expected TapElement on Instagram Direct tab, got $inInstagram", inInstagram is InstantGrammar.InstantOp.TapElement)
    assertEquals(3, (inInstagram as InstantGrammar.InstantOp.TapElement).element.index)
    assertFalse(InAppTabResolver.mayLaunchExternalApp("Messages dikhao", isOnHomeLauncher = false, elementsOnScreen = instagramScreen, foregroundAppLabel = "Instagram"))

    // 2. Explicit "app" word inside Instagram ("Messages app kholo" / "show Messages app") -> launches external Messages app!
    val explicitAppWord = InstantGrammar.match(
      utterance = "Messages app kholo",
      elements = instagramScreen,
      focusedField = null,
      isOnHomeLauncher = false,
      foregroundAppLabel = "Instagram",
      isLauncherApp = isKnownApp,
    )
    assertEquals(InstantGrammar.InstantOp.OpenAppDirect("Messages"), explicitAppWord)

    // 3. On Home Screen Launcher: "Messages dikhao" -> launches standalone Messages app!
    val onHomeLauncher = InstantGrammar.match(
      utterance = "Messages dikhao",
      elements = emptyList(),
      focusedField = null,
      isOnHomeLauncher = true,
      foregroundAppLabel = "One UI Home",
      isLauncherApp = isKnownApp,
    )
    assertEquals(InstantGrammar.InstantOp.OpenAppDirect("Messages"), onHomeLauncher)

    // 4. Inside Calculator (zero message/inbox controls and zero unread badges): "Messages dikhao" -> allowed to launch Messages app!
    val inCalculator = InstantGrammar.match(
      utterance = "Messages dikhao",
      elements = calculatorScreen,
      focusedField = calculatorScreen[0],
      isOnHomeLauncher = false,
      foregroundAppLabel = "Calculator",
      isLauncherApp = isKnownApp,
    )
    assertEquals(InstantGrammar.InstantOp.OpenAppDirect("Messages"), inCalculator)
  }

  @Test
  fun issue2_scratchpad120sTtlSmartRegexExtractionAndPasswordBlocking() {
    val smsAndWebScreen = listOf(
      DiveElement(index = 1, kind = "TextView", label = "12:45", cx = 100, cy = 40),
      DiveElement(
        index = 2,
        kind = "EditText",
        label = "Enter password",
        value = "998877",
        cx = 500,
        cy = 400,
        editable = true,
        clickable = true,
        identifier = "password_input",
      ),
      DiveElement(
        index = 3,
        kind = "TextView",
        label = "Your bank OTP verification code is 482913 valid in 2026.",
        cx = 540,
        cy = 820,
      ),
      DiveElement(
        index = 4,
        kind = "TextView",
        label = "Support: help@example.com or +61 412 345 678",
        cx = 540,
        cy = 1040,
      ),
      DiveElement(
        index = 5,
        kind = "EditText",
        label = "Address bar",
        value = "https://example.com",
        cx = 540,
        cy = 180,
        editable = true,
        clickable = true,
      ),
    )

    // Password field (#2) must NEVER be copied even when requested directly by index!
    assertNull(Scratchpad.extractFromElements(Scratchpad.CopyPattern.ALL, smsAndWebScreen, targetIndex = 2))

    // Smart pattern extraction picks 482913 (not password 998877 and not year 2026)
    assertEquals("482913", Scratchpad.extractFromElements(Scratchpad.CopyPattern.OTP, smsAndWebScreen))
    assertEquals("help@example.com", Scratchpad.extractFromElements(Scratchpad.CopyPattern.EMAIL, smsAndWebScreen))
    assertEquals("+61 412 345 678", Scratchpad.extractFromElements(Scratchpad.CopyPattern.PHONE, smsAndWebScreen))
    assertEquals(
      "https://example.com",
      Scratchpad.extractFromElements(Scratchpad.CopyPattern.LINK, smsAndWebScreen),
    )

    // 120-second volatile RAM TTL enforcement
    assertTrue(Scratchpad.write("482913", Scratchpad.CopyPattern.OTP))
    fakeNow += 119_000L
    assertEquals("482913", Scratchpad.readIfFresh())
    fakeNow += 2_000L // 121s > 120s TTL -> auto-expired & wiped from RAM!
    assertNull(Scratchpad.readIfFresh())
  }

  @Test
  fun issue2_actionParserInstantGrammarAndCrossAppSplitterCoverAllAtomicAndCompoundFlows() {
    // 1. ActionParser line protocol coverage
    assertEquals(DiveAction.Copy(null, Scratchpad.CopyPattern.OTP), ActionParser.parseLine("copy otp"))
    assertEquals(DiveAction.Copy(4, Scratchpad.CopyPattern.ALL), ActionParser.parseLine("copy 4"))
    assertEquals(DiveAction.Paste(null), ActionParser.parseLine("paste"))
    assertEquals(DiveAction.Paste(6), ActionParser.parseLine("paste 6"))
    assertEquals(DiveAction.Clear(null), ActionParser.parseLine("clear"))
    assertEquals(DiveAction.ReplaceText(5, "Cobblebank"), ActionParser.parseLine("replace 5 \"Cobblebank\""))
    assertEquals(DiveAction.LongPress(3), ActionParser.parseLine("long_press 3"))
    assertEquals(DiveAction.Share("WhatsApp"), ActionParser.parseLine("share \"WhatsApp\""))
    assertEquals(DiveAction.SearchQuery("bapu zimidar"), ActionParser.parseLine("search \"bapu zimidar\""))
    assertEquals(DiveAction.OpenApp("Chrome"), ActionParser.parseLine("open_app \"Chrome\""))

    // 2. InstantGrammar Tier 0 1ms matching (English + Hinglish)
    assertEquals(
      InstantGrammar.InstantOp.CopyScreen(null, Scratchpad.CopyPattern.OTP, "copy otp"),
      InstantGrammar.match("OTP copy karo", whatsappChatsScreen, null),
    )
    assertEquals(
      InstantGrammar.InstantOp.PasteClipboard(null),
      InstantGrammar.match("yahan paste karo", whatsappChatsScreen, calculatorScreen[0]),
    )
    assertEquals(
      InstantGrammar.InstantOp.ClearField(null),
      InstantGrammar.match("text saaf karo", calculatorScreen, calculatorScreen[0]),
    )
    assertEquals(
      InstantGrammar.InstantOp.CompoundSearch("bapu zimidar"),
      InstantGrammar.match("search for bapu zimidar", whatsappCallsScreen, null),
    )
    assertEquals(
      InstantGrammar.InstantOp.ShareContent("WhatsApp"),
      InstantGrammar.match("share on WhatsApp", whatsappChatsScreen, null),
    )

    // 3. Cross-App Connector Splitting ("OTP copy karke Chrome mein paste karo" -> 3 atomic FIFO steps)
    assertEquals(
      listOf("copy otp", "open_app Chrome", "paste"),
      CommandChainRunner.splitCrossAppWorkflow("OTP copy karke Chrome mein paste karo"),
    )
    assertEquals(
      listOf("copy link", "open_app WhatsApp", "paste"),
      CommandChainRunner.splitCrossAppWorkflow("copy link and paste in WhatsApp"),
    )
    assertEquals(
      listOf("copy link", "share WhatsApp"),
      CommandChainRunner.splitCrossAppWorkflow("link copy karo aur WhatsApp pe bhejo"),
    )
    assertEquals(
      listOf("open_app YouTube", "search lo-fi beats"),
      CommandChainRunner.splitCrossAppWorkflow("YouTube mein lo-fi beats search karo"),
    )

    // Quoted literal text with "and" / "aur" MUST NEVER be split!
    assertEquals(
      listOf("type \"bread and butter\""),
      CommandChainRunner.splitCrossAppWorkflow("type \"bread and butter\""),
    )

    // 4. Privacy invariant: Copy/Paste/ReplaceText NEVER persist private text into `ui_engram.bin`
    val ctx = UiEngram.buildContext("com.android.chrome", calculatorScreen, 1440, 3120, emptyList(), "paste")
    assertFalse(UiEngram.recordTransition(ctx, DiveAction.Copy(null, Scratchpad.CopyPattern.OTP), null, emptyList(), 1440, 3120, 777L))
    assertFalse(UiEngram.recordTransition(ctx, DiveAction.Paste(1), calculatorScreen[0], emptyList(), 1440, 3120, 777L))
    assertFalse(UiEngram.recordTransition(ctx, DiveAction.ReplaceText(1, "482913"), calculatorScreen[0], emptyList(), 1440, 3120, 777L))
  }

  @Test
  fun v111_hinglishOpenKaroAndNamedChatMessagesIntentResolveDeterministically() {
    val isKnownApp: (String) -> Boolean = { q ->
      ControlService.scoreLauncherAppMatch(q, "WhatsApp", "com.whatsapp") >= 60 ||
        ControlService.scoreLauncherAppMatch(q, "Chrome", "com.android.chrome") >= 60
    }

    // "WhatsApp open Karo" on Home Launcher -> 1ms OpenAppDirect("WhatsApp") instead of 6s Vision!
    val openKaro = InstantGrammar.match(
      utterance = "WhatsApp open Karo",
      elements = emptyList(),
      focusedField = null,
      isOnHomeLauncher = true,
      foregroundAppLabel = "One UI Home",
      isLauncherApp = isKnownApp,
    )
    assertEquals(InstantGrammar.InstantOp.OpenAppDirect("WhatsApp"), openKaro)

    // "open Bapu Zimidar messages" and "go to messages from Bapu Zimidar" extract "Bapu Zimidar" as explicit chat target
    val parsedSuffix = InAppTabResolver.parseInAppIntent("open Bapu Zimidar messages")
    assertTrue(parsedSuffix != null && parsedSuffix.isExplicitChatTarget)
    assertEquals("Bapu Zimidar", parsedSuffix?.targetQuery)

    val parsedFrom = InAppTabResolver.parseInAppIntent("go to messages from Bapu Zimidar")
    assertTrue(parsedFrom != null && parsedFrom.isExplicitChatTarget)
    assertEquals("Bapu Zimidar", parsedFrom?.targetQuery)

    // When visible on WhatsApp Chats screen, "open Bapu Zimidar messages" taps row #3 directly in 1ms!
    val tapDirect = InstantGrammar.match(
      utterance = "open Bapu Zimidar messages",
      elements = whatsappChatsScreen,
      focusedField = null,
      isOnHomeLauncher = false,
      foregroundAppLabel = "WhatsApp",
      isLauncherApp = isKnownApp,
    )
    assertTrue(tapDirect is InstantGrammar.InstantOp.TapElement)
    assertEquals(3, (tapDirect as InstantGrammar.InstantOp.TapElement).element.index)
  }
}
