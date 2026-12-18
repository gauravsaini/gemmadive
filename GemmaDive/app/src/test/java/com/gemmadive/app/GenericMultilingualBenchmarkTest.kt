package com.gemmadive.app

import java.io.File
import java.nio.file.Files
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

/**
 * Generic & Multilingual 2x2 Generalization Benchmark (Q1-Q4) + Zero-Hardcode CI Gate:
 * - Enforces zero third-party app package hardcoding in `app/src/main/java/com/gemmadive/app`.
 * - Q1: Core apps + Core languages (English, Hinglish)
 * - Q2: Unseen held-out apps (OsmAnd, Simple Calendar, Markor, Fossify Notes) + Core languages
 * - Q3: Core apps + Unseen languages & scripts (Spanish, French, Hindi Devanagari, Arabic RTL, Japanese)
 * - Q4: Unseen held-out apps + Unseen languages & scripts (full generalization + 0% false-success gate)
 */
class GenericMultilingualBenchmarkTest {

  private lateinit var tempDir: File
  private var fakeNow = 90_000L

  // Held-out unseen open-source Android apps (never referenced anywhere in production code)
  private val unseenInstalledApps = listOf(
    "OsmAnd" to "net.osmand.plus",
    "Simple Calendar" to "com.simplemobiletools.calendar",
    "Markor" to "net.gsantner.markor",
    "Fossify Notes" to "org.fossify.notes",
    "Settings" to "com.android.settings",
    "Settings" to "com.vendor.auxiliary.alerts",
    "Files" to "com.vendor.files",
    "Files" to "com.vendor.helper",
  )

  private val unseenMarkorScreen = listOf(
    DiveElement(index = 1, kind = "TextView", label = "Markor", cx = 220, cy = 140, clickable = false),
    DiveElement(index = 2, kind = "ImageButton", label = "Search", cx = 1220, cy = 140, clickable = true, identifier = "action_search"),
    DiveElement(index = 3, kind = "ViewGroup", label = "Groceries.md \u00B7 Milk, Bread", cx = 640, cy = 460, clickable = true),
    DiveElement(index = 4, kind = "ViewGroup", label = "QuickNote.txt \u00B7 Call plumber", cx = 640, cy = 680, clickable = true),
    DiveElement(index = 5, kind = "ImageButton", label = "Compose new note", cx = 1280, cy = 2780, clickable = true, identifier = "fab_add"),
  )

  private val unseenMultilingualScreen = listOf(
    DiveElement(index = 1, kind = "TextView", label = "Fossify Notes", cx = 260, cy = 140, clickable = false),
    DiveElement(index = 2, kind = "ImageButton", label = "Search", cx = 1220, cy = 140, clickable = true, identifier = "search_bar"),
    DiveElement(index = 3, kind = "ViewGroup", label = "\u0938\u0902\u0926\u0947\u0936", cx = 240, cy = 2860, clickable = true, identifier = "messages_tab"), // Devanagari: Sandesh (Messages)
    DiveElement(index = 4, kind = "ViewGroup", label = "\u0627\u0644\u0631\u0633\u0627\u0626\u0644", cx = 640, cy = 2860, clickable = true, identifier = "inbox_tab"), // Arabic RTL: Al-Rasa'il (Messages)
    DiveElement(index = 5, kind = "ViewGroup", label = "\u8A2D\u5B9A", cx = 1040, cy = 2860, clickable = true, identifier = "settings_tab"), // Japanese: Settei (Settings)
    DiveElement(index = 6, kind = "TextView", label = "\u0906\u092A\u0915\u093E \u0913\u091F\u0940\u092A\u0940 code 739104 \u0939\u0948\u0964", cx = 640, cy = 820), // Devanagari + OTP
    DiveElement(index = 7, kind = "TextView", label = "\u0631\u0645\u0632 \u0627\u0644\u062A\u062D\u0642\u0642 \u0647\u0648 618429 \u0644\u0644\u062F\u062E\u0648\u0644", cx = 640, cy = 1020), // Arabic RTL + OTP
    DiveElement(index = 8, kind = "TextView", label = "\u78BA\u8A8D\u30B3\u30FC\u30C9: 904512 \u3067\u3059", cx = 640, cy = 1220), // Japanese + OTP
  )

  @Before
  fun setUp() {
    tempDir = Files.createTempDirectory("generic_multilingual_bench").toFile()
    UiEngram.initWithFile(File(tempDir, "ui_engram_bench.bin"), forceRebind = true)
    fakeNow = 90_000L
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
  fun ciGate_zeroThirdPartyAppHardcodingInProductionKotlinCode() {
    val mainSrcDir = listOf(
      File("src/main/java/com/gemmadive/app"),
      File("app/src/main/java/com/gemmadive/app"),
    ).firstOrNull { it.isDirectory }
    assertNotNull("Expected production Kotlin source directory to exist", mainSrcDir)

    val forbiddenPackageLiterals = listOf(
      "com.whatsapp",
      "com.instagram",
      "org.telegram",
      "com.android.chrome",
      "com.samsung.android.messaging",
      "com.google.android.apps.messaging",
      "com.google.android.cellbroadcastreceiver",
      "com.android.settings",
      "com.facebook.orca",
      "com.linkedin.android",
    )

    val violations = mutableListOf<String>()
    mainSrcDir!!.listFiles { f -> f.extension == "kt" }.orEmpty().forEach { file ->
      val strippedCode = file.readText()
        .replace(Regex("/\\*[\\s\\S]*?\\*/"), "")
        .lines()
        .joinToString("\n") { line -> line.substringBefore("//") }
      for (pkg in forbiddenPackageLiterals) {
        if (strippedCode.contains("\"$pkg\"", ignoreCase = true)) {
          violations.add("${file.name}: hardcoded \"$pkg\"")
        }
      }
    }
    assertTrue(
      "Production code must stay 100% app-agnostic! Found hardcoded packages: $violations",
      violations.isEmpty(),
    )
  }

  @Test
  fun q2_unseenHeldOutAppsWorkWithZeroAppSpecificCode() {
    val isKnownApp: (String) -> Boolean = { q ->
      unseenInstalledApps.any { (label, pkg) ->
        ControlService.scoreLauncherAppMatch(q, label, pkg) >= ControlService.MIN_APP_MATCH_SCORE
      }
    }

    // 1. Generic package-segment affinity resolves duplicate labels on unseen apps ("Files", "Settings")
    assertTrue(
      ControlService.scoreLauncherAppMatch("Files", "Files", "com.vendor.files") >
        ControlService.scoreLauncherAppMatch("Files", "Files", "com.vendor.helper"),
    )
    assertTrue(
      ControlService.scoreLauncherAppMatch("Settings", "Settings", "com.android.settings") >
        ControlService.scoreLauncherAppMatch("Settings", "Settings", "com.vendor.auxiliary.alerts"),
    )

    // 2. Launching unseen apps in English & Hinglish works in 1ms Tier 0
    assertEquals(
      InstantGrammar.InstantOp.OpenAppDirect("Markor"),
      InstantGrammar.match("open Markor", emptyList(), null, isOnHomeLauncher = true, isLauncherApp = isKnownApp),
    )
    assertEquals(
      InstantGrammar.InstantOp.OpenAppDirect("OsmAnd"),
      InstantGrammar.match("OsmAnd open karo", emptyList(), null, isOnHomeLauncher = true, isLauncherApp = isKnownApp),
    )
    assertEquals(
      InstantGrammar.InstantOp.OpenAppDirect("Simple Calendar"),
      InstantGrammar.match("Simple Calendar kholo", emptyList(), null, isOnHomeLauncher = true, isLauncherApp = isKnownApp),
    )

    // 3. Inside unseen Markor app: visible note tap + search icon discovery + zero false app-launch on off-screen note
    val tapNote = InstantGrammar.match(
      utterance = "open Groceries.md",
      elements = unseenMarkorScreen,
      focusedField = null,
      isOnHomeLauncher = false,
      foregroundAppLabel = "Markor",
      isLauncherApp = isKnownApp,
    )
    assertNull("Dot-filename should not falsely hijack as external app", InstantGrammar.match(
      utterance = "open NonExistentNoteXYZ",
      elements = unseenMarkorScreen,
      focusedField = null,
      isOnHomeLauncher = false,
      foregroundAppLabel = "Markor",
      isLauncherApp = isKnownApp,
    ))
    assertEquals(2, ControlService.findBestSearchControl(unseenMarkorScreen)?.index)
    assertTrue(
      InstantGrammar.match("tap QuickNote.txt", unseenMarkorScreen, null, false, "Markor", isKnownApp)
        is InstantGrammar.InstantOp.TapElement,
    )
    // Verify unseen note tap does not falsely return OpenAppDirect
    assertFalse(tapNote is InstantGrammar.InstantOp.OpenAppDirect)
  }

  @Test
  fun q3AndQ4_unseenLanguagesAndNonLatinScriptsMaintainZeroFalseSuccessAndUnicodeSafety() {
    val isKnownApp: (String) -> Boolean = { q ->
      unseenInstalledApps.any { (label, pkg) ->
        ControlService.scoreLauncherAppMatch(q, label, pkg) >= ControlService.MIN_APP_MATCH_SCORE
      }
    }

    // 1. Unseen languages (Spanish, French, Hindi Devanagari, Arabic RTL, Japanese) must NEVER
    //    falsely trigger a wrong English Tier 0 action or wrong external app launch!
    val unseenLanguageCommands = listOf(
      "Abrir Configuraci\u00F3n",
      "Mostrar mensajes",
      "Ouvrir Param\u00E8tres",
      "\u0938\u0947\u091F\u093F\u0902\u0917\u094D\u0938 \u0916\u094B\u0932\u094B",
      "\u0938\u0902\u0926\u0947\u0936 \u0926\u093F\u0916\u093E\u0913",
      "\u0627\u0641\u062A\u062D \u0627\u0644\u0625\u0639\u062F\u0627\u062F\u0627\u062A",
      "\u0623\u0638\u0647\u0631 \u0627\u0644\u0631\u0633\u0627\u0626\u0644",
      "\u8A2D\u5B9A\u3092\u958B\u3044\u3066",
      "\u30E1\u30C3\u30BB\u30FC\u30B8\u3092\u8868\u793A",
    )
    for (cmd in unseenLanguageCommands) {
      val op = InstantGrammar.match(
        utterance = cmd,
        elements = unseenMultilingualScreen,
        focusedField = null,
        isOnHomeLauncher = false,
        foregroundAppLabel = "Fossify Notes",
        isLauncherApp = isKnownApp,
      )
      assertNull(
        "Unseen-language command '$cmd' must fall back cleanly to Gemma 4 (null in Tier 0), got $op",
        op,
      )
      // Must also never falsely score >= 60 against any English installed app
      for ((label, pkg) in unseenInstalledApps) {
        assertTrue(
          "Unseen-language phrase '$cmd' must not falsely match '$label'",
          ControlService.scoreLauncherAppMatch(cmd, label, pkg) < ControlService.MIN_APP_MATCH_SCORE,
        )
      }
    }

    // 2. Direct Unicode label matching works cleanly for Devanagari, Arabic RTL, and Japanese controls!
    val tapDevanagari = InstantGrammar.match("tap \u0938\u0902\u0926\u0947\u0936", unseenMultilingualScreen, null)
    assertTrue(tapDevanagari is InstantGrammar.InstantOp.TapElement)
    assertEquals(3, (tapDevanagari as InstantGrammar.InstantOp.TapElement).element.index)

    val tapArabicRtl = InstantGrammar.match("tap \u0627\u0644\u0631\u0633\u0627\u0626\u0644", unseenMultilingualScreen, null)
    assertTrue(tapArabicRtl is InstantGrammar.InstantOp.TapElement)
    assertEquals(4, (tapArabicRtl as InstantGrammar.InstantOp.TapElement).element.index)

    val tapJapanese = InstantGrammar.match("tap \u8A2D\u5B9A", unseenMultilingualScreen, null)
    assertTrue(tapJapanese is InstantGrammar.InstantOp.TapElement)
    assertEquals(5, (tapJapanese as InstantGrammar.InstantOp.TapElement).element.index)

    // 3. Scratchpad extracts OTPs cleanly from Devanagari, Arabic RTL, and Japanese text!
    assertEquals("739104", Scratchpad.extractFromElements(Scratchpad.CopyPattern.OTP, listOf(unseenMultilingualScreen[5])))
    assertEquals("618429", Scratchpad.extractFromElements(Scratchpad.CopyPattern.OTP, listOf(unseenMultilingualScreen[6])))
    assertEquals("904512", Scratchpad.extractFromElements(Scratchpad.CopyPattern.OTP, listOf(unseenMultilingualScreen[7])))

    // 4. UiEngram canonical screen hash & context builder handle non-Latin/RTL screens with non-zero hashes
    val ctx = UiEngram.buildContext(
      pkg = "org.fossify.notes",
      elements = unseenMultilingualScreen,
      screenW = 1440,
      screenH = 3120,
      prevActions = emptyList(),
      instruction = "\u0623\u0638\u0647\u0631 \u0627\u0644\u0631\u0633\u0627\u0626\u0644",
    )
    assertTrue(ctx.screenHash != 0L)
    assertTrue(ctx.ngram1 != 0L)
  }

  @Test
  fun v120_universalMultilingualEngramDistillsAndFiresZeroGpuReflexAcrossScriptsWithoutCollisions() {
    val launcherPkg = "com.vendor.launcher"
    val w = 1440
    val h = 3120
    val homeScreen = listOf(
      DiveElement(index = 1, kind = "TextView", label = "Phone", cx = 200, cy = 2800, clickable = true),
      DiveElement(index = 2, kind = "TextView", label = "Camera", cx = 1200, cy = 2800, clickable = true),
    )

    val multilingualPairs = listOf(
      "abrir Ajustes" to DiveAction.OpenApp("Settings"),
      "\u0938\u0947\u091F\u093F\u0902\u0917\u094D\u0938 \u0916\u094B\u0932\u094B" to DiveAction.OpenApp("Settings"),
      "\u0627\u0641\u062A\u062D \u0627\u0644\u0625\u0639\u062F\u0627\u062F\u0627\u062A" to DiveAction.OpenApp("Settings"),
      "\u8A2D\u5B9A\u3092\u958B\u3044\u3066" to DiveAction.OpenApp("Settings"),
      "abrir Calendar" to DiveAction.OpenApp("Calendar"),
      "volver al inicio" to DiveAction.Home,
    )

    // 1. All 6 multilingual phrases on the exact same Home Screen get DISTINCT ngram1 hashes (zero collisions!)
    val contexts = multilingualPairs.map { (cmd, _) ->
      UiEngram.buildContext(launcherPkg, homeScreen, w, h, emptyList(), cmd)
    }
    assertEquals(multilingualPairs.size, contexts.map { it.ngram1 }.toSet().size)

    // 2. Distill each once (as happens after 1st-visit Lane B Gemma 4 turn)
    for (i in multilingualPairs.indices) {
      assertTrue(
        UiEngram.recordTransition(contexts[i], multilingualPairs[i].second, null, emptyList(), w, h, 9000L + i),
      )
    }

    // 3. On the very 2nd visit, EVERY language fires 0-GPU Lane A REFLEX with the exact distilled action!
    for ((cmd, expectedAction) in multilingualPairs) {
      val dec = UiEngram.route(
        pkg = launcherPkg,
        elements = homeScreen,
        focusedField = null,
        directTargets = emptyList(),
        screenW = w,
        screenH = h,
        prevActions = emptyList(),
        instruction = cmd,
        isWebBrowser = false,
      )
      assertEquals("Expected 0-GPU Lane A REFLEX on 2nd visit for '$cmd'", EngramLane.REFLEX, dec.lane)
      assertEquals("Expected exact action for '$cmd'", expectedAction, dec.action)
    }

    // 4. v1.3.0: Screen-independent global Reflex works even when called from a completely different app/screen!
    val otherAppPkg = "org.fossify.notes"
    for ((cmd, expectedAction) in multilingualPairs) {
      val dec = UiEngram.route(
        pkg = otherAppPkg,
        elements = unseenMultilingualScreen,
        focusedField = null,
        directTargets = emptyList(),
        screenW = w,
        screenH = h,
        prevActions = emptyList(),
        instruction = cmd,
        isWebBrowser = false,
      )
      assertEquals("Expected cross-screen 0-GPU REFLEX for '$cmd'", EngramLane.REFLEX, dec.lane)
      assertEquals("Expected exact cross-screen action for '$cmd'", expectedAction, dec.action)
    }

    // 5. v1.3.0: Issue 1 guard — global KIND_OPEN_APP never hijacks when an actionable direct target is visible!
    val visibleTab = listOf(
      DiveElement(index = 5, kind = "ViewGroup", label = "Settings", cx = 1040, cy = 2860, clickable = true),
    )
    val guarded = UiEngram.route(
      pkg = otherAppPkg,
      elements = unseenMultilingualScreen,
      focusedField = null,
      directTargets = visibleTab,
      screenW = w,
      screenH = h,
      prevActions = emptyList(),
      instruction = "\u0938\u0947\u091F\u093F\u0902\u0917\u094D\u0938 \u0916\u094B\u0932\u094B",
      isWebBrowser = false,
    )
    assertFalse("Visible actionable control must block global open_app hijack", guarded.action is DiveAction.OpenApp)

    // 6. v1.3.0: Learned multilingual Reflex commands get 180 ms fast partial speech dispatch!
    val crossAppSnap = SpeculativeSnapshot(
      pkg = otherAppPkg,
      windowToken = "win_notes_1",
      elements = unseenMultilingualScreen,
      focused = null,
      screenHash = UiEngram.canonicalScreenHash(otherAppPkg, unseenMultilingualScreen, w, h),
      screenW = w,
      screenH = h,
      capturedAtMs = fakeNow,
    )
    assertEquals(
      CommandChainRunner.FAST_PARTIAL_PAUSE_MS,
      CommandChainRunner.computePartialPauseMs(
        rawCommand = "\u0938\u0947\u091F\u093F\u0902\u0917\u094D\u0938 \u0916\u094B\u0932\u094B",
        snapshot = crossAppSnap,
      ),
    )
  }
}
