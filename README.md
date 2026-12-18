<p align="center">
  <img src="assets/gemmadive-icon.png" alt="GemmaDive app icon" width="128" height="128">
</p>

# GemmaDive

An open-source, on-device Android alternative to [OpenAI Skydive](https://openai.com/index/meet-skydive/) (`com.gemmadive.app`, **v1.0.5**). Powered by Gemma 4 E2B/E4B LiteRT-LM models, GemmaDive lets you speak naturally in English or Hinglish, chain commands back-to-back, and navigate, tap, scroll, and type directly on your phone with zero cloud calls.

## Download

**[Download GemmaDive v1.0.5 APK](https://github.com/gauravsaini/gemmadive/releases/download/v1.0.5/GemmaDive-v1.0.5-debug.apk)** (debug build, 65 MB, F-Droid clean metadata)

## Features

- **Local Gemma 4 Inference**: Runs `gemma-4-E2B` / `gemma-4-E4B` on-device via `litertlm-android:0.20.1` (`minSdk 30`, `compileSdk 35`, `targetSdk 34`), omitting Play dependency blocks from the APK (`dependenciesInfo = false`).
- **Smart Downloads Discovery**: Checks `/storage/emulated/0/Download/` and `/storage/emulated/0/Download/GemmaDive/` (filesystem + `MediaStore.Downloads`) at launch before downloading, with resumable I/O.
- **UI-Engram 3-Lane Router v1.0** (`UiEngram.kt`, `SpeculativeTreeCache.kt`): A 1.05 MB `mmap` lookup table (`ui_engram.bin`, 4 prime-modulus heads `1021, 1031, 1033, 1039`, 0 MB GPU VRAM) with all 6 router optimizations:
  1. **Zero-Allocation Hashing & 9-Byte `mmap` Fast Reject**: Pre-compiled Regex constants, zero-allocation `canonicalScreenHash` (including empty vs. filled `EditText` state bit), and 9-byte `readSlotMatching` header rejection (`~5.4 µs` JVM context build).
  2. **Hinglish + English Verb Canonicalization**: Shared N-gram slot fingerprints across English and Hinglish action verbs (`send/bhejo`, `search/dhoondo`, `open/kholo`, `tap/dabao`, `scroll/neeche/upar`, `back/wapas`).
  3. **720p Downscaled Set-of-Mark Encoding (Lane C)**: Scales `1440×3120` captures to `720×1560` before drawing crisp badges (`encode_ms` `33–55 ms` → **`9 ms`**, JPEG payload `~211 KB` → **`~59–71 KB`**, Vision VLM TTFA `1407 ms`).
  4. **Multi-Step Macro-Chain Slots (Lane A Sub-Routines)**: Links consecutive verified transitions (`linkMacroStep` + `followMacroStep`) with `postSigHash` checkpoints so up to 3-step sub-routines fire in `0` GPU calls.
  5. **Speculative Early-Speech Tree Snapshot**: Pre-computes Accessibility trees and `canonicalScreenHash` on a background thread during `VoiceService.onPartialResults()`, cutting final endpoint `observe_ms` near `0 ms`.
  6. **Confidence-Weighted LFU Slot Eviction**: Protects high-confidence daily routes (`hits - 2 * failures >= 2`) from hash collisions while decaying broken selectors on app UI changes.
- **Line-Streaming & Instant Native Stop** (`GemmaEngine.kt`, `CommandChainRunner.kt`): Streams newline-delimited actions out of `MessageCallback.onMessage()` via Kotlin `Channel`, and aborts native GPU decode (`conv.cancelProcess()`) out-of-band on **Stop** while clearing queued commands, `TaskMemory`, and buffered speech partials.
- **Resilient Persistent Voice Chaining** (`VoiceService.kt`, `CommandChainRunner.kt`, `AgentLoop.kt`): Keeps the microphone active while commands execute with a rolling 30-second wake-free chain window, custom wake word support, early pause dispatch, screen-scoped no-op/repeat suppression, and automatic downstream queue flush if an upstream step misses.
- **1 ms Instant Grammar** (`InstantGrammar.kt`): Zero-model handling for `home`, `back`, `recents` (`app switcher`), `scroll down/up`, `scroll to bottom` / `scroll to top`, `swipe left/right`, `press enter`, focused `type <text>`, unambiguous `tap <visible label>`, and stateful `again` / `a little more`.
- **Direct Accessibility `InputMethod` Editor & Password Guard** (`DiveInputEditor.kt`): Binds Android 13+ `AccessibilityInputConnection` (`flagInputMethodEditor`) to commit text and trigger IME editor actions (`Search`, `Send`, `Go`, `Done`, `Next`) directly in Compose, WebView, and custom editors with **zero clipboard pollution**, while blocking reads and edits on password/PIN fields (`0x81`, `0x91`, `0xe1`, `0x12`).
- **Quick Settings Tile & Home Screen Widget** (`DiveTileService.kt`, `DiveWidgetProvider.kt`): Wake or stop GemmaDive's 30-second voice chain window from anywhere via Android's Quick Settings shade or a dark 2×1 Home Screen pill widget, with one-tap **Add Quick Tile** and **Pin Home Widget** buttons inside the app.
- **Floating Companion Pill + Spring Voice Equalizer & Gliding Pointer** (`StatusPillOverlay.kt`, `VoiceBars.kt`, `TouchIndicator.kt`, `CursorIdle.kt`):
  - Lightweight `TYPE_ACCESSIBILITY_OVERLAY` status pill with a live 5-band critically-damped spring speech meter (`VoiceBarsView`), current action target, lane chip (`1ms`, `Engram`, `Text`, `Vision`), and queued command badge (`+N`).
  - Non-blocking gliding pointer with phase-continuous `CursorIdle` rocking and concentric press pulse (auto-hidden during screenshot capture).
- **Window Safety & Hardware-Touch Takeover** (`NavigationGuard.kt`, `ControlService.kt`): Blocks autonomous interaction inside OS permission controllers, package installers, and locked screens while allowing SystemUI navigation panels, and yields immediately on real physical touch (`TYPE_TOUCH_INTERACTION_START`).
- **Six Clocks + Baseline Benchmark Suite** (`PerfAnalytics.kt`, `tools/analytics_loop.py`, `tools/adb_chain_matrix.py`, `outputs/BASELINE_BENCHMARK.md`, `outputs/baseline_v100.json`): Logs `queue_wait_ms`, `observe_ms`, `encode_ms`, `model_ms` (plus TTFA), `action_ms`, `settle_ms`, `engram_route_us`, `macro_reflex_hits`, and `speculative_obs_hits`.

## Project Structure

| Path | Description |
| :--- | :--- |
| `GemmaDive/` | Android app project (Kotlin, Gradle, AGP 9.1.1, JVM 17) |
| `GemmaDive/app/src/main/java/com/gemmadive/app/` | Core runtime: `UiEngram.kt`, `SpeculativeTreeCache.kt`, `GemmaEngine.kt`, `AgentLoop.kt`, `DiveInputEditor.kt`, `NavigationGuard.kt`, `DiveTileService.kt`, `DiveWidgetProvider.kt`, `VoiceBars.kt`, `CursorIdle.kt`, `TouchIndicator.kt`, `StatusPillOverlay.kt`, `CommandChainRunner.kt`, `InstantGrammar.kt`, `FrameRing.kt`, `ControlService.kt`, `VoiceService.kt`, `ModelDownloader.kt`, `PerfAnalytics.kt`, `MainActivity.kt` |
| `GemmaDive/app/src/test/` | 16 JUnit tests across `JoyrideSuiteTest.kt`, `ChainPermutationsTest.kt`, and `UiEngramOptimizationsTest.kt` |
| `tools/adb_chain_matrix.py` | End-to-end ADB chain-permutation runner (`Back/Home/Recents`, Browser `scroll to bottom`, Telegram, Miss-flush, Hard-Stop) |
| `tools/analytics_loop.py` | Six Clocks + UI-Engram baseline snapshot saver & delta comparator (`--save-baseline`, `--compare-baseline`) |
| `outputs/BASELINE_BENCHMARK.md` | Eight-pillar performance baseline & verified v1.0.0 scorecard |
| `outputs/baseline_v100.json` | Live `SM-S938B` v1.0.0 baseline telemetry snapshot |

## Quick Start

### 1. Build & Run All 16 Unit / Permutation / Engram Tests

```bash
cd GemmaDive
./gradlew testDebugUnitTest assembleDebug
```

### 2. Install & Run Live ADB Chain Matrix + Baseline Snapshot

```bash
adb install -r outputs/GemmaDive-v1.0.5-debug.apk
python3 tools/adb_chain_matrix.py --suite all --telegram-dry-run --save-report outputs/chain_matrix_report.json
python3 tools/analytics_loop.py --tail 40 --save-baseline outputs/baseline_v100.json
```

## Inspiration & References

- [OpenAI Skydive](https://openai.com/index/meet-skydive/) — voice-first computer and phone control inspiration
- [deepseek-ai/Engram](https://github.com/deepseek-ai/Engram) — conditional memory lookup concepts behind `UiEngram.kt`
- [walidboulanouar/freefall](https://github.com/walidboulanouar/freefall) — early voice pass, 1 ms command grammar, `ChangeGate`, Six Clocks telemetry, and companion pill UX
- [fundotinc/joyride](https://github.com/fundotinc/joyride) — Android Accessibility `InputMethod` editor & password guard, Quick Settings tile, Home widget, critically-damped `VoiceBars` speech meter, gliding pointer, and stock-Android window safety policies
