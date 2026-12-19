# GemmaDive v1.0.0 Performance Baseline & UI-Engram Scorecard

Reference hardware: **Samsung Galaxy S25 Ultra (`SM-S938B`, `1440×3120`, Snapdragon 8 Elite)**
Reference model: **`gemma-4-E4B-it-gpu.litertlm` (`3.31 GB`, LiteRT-LM `0.20.1` GPU backend, `8192` context)**

## 1. Eight Core Baseline Pillars (`v0.8.0` vs `v1.0.0` Verified on `SM-S938B`)

Every release is measured across eight repeatable metrics via `PerfAnalytics.kt` (`files/analytics.jsonl`), `tools/analytics_loop.py --save-baseline` / `--compare-baseline`, and `tools/adb_chain_matrix.py`:

| Pillar | Metric Key | `v0.8.0` Pre-Optimization | `v1.0.0` Verified (`SM-S938B`) |
| :--- | :--- | :--- | :--- |
| **1. Cold Model Load** | `load_ms` (`Downloads/GemmaDive`) | `8045–8147 ms` (`0 B` re-download) | `8045–8687 ms` (`0 B` re-download) |
| **2. Six Clocks — Observe** | `observe_ms` + `speculative_obs_hits` | `8–52 ms` (tree) / `210–340 ms` (shot) | `~0.1 ms` speculative hit / `9–62 ms` live tree |
| **3. Six Clocks — Encode** | `encode_ms` + `image_bytes` | `33–55 ms` (`~211 KB` @ `1440×3120`) | **`9 ms`** (`59–71 KB` @ **`720×1560`**, **-66% bytes, 4.5× faster**) |
| **4. Six Clocks — Model & TTFA** | `avg_first_line_ms` / `tok_per_sec` | `1061 ms` Text / `1722–2413 ms` Vision (`280–332 tok/s`) | `1090 ms` Text / **`1407–1818 ms` Vision** (`329.2 tok/s`) |
| **5. Six Clocks — Action & Settle** | `action_ms` + `settle_ms` | `1–169 ms` action + `45–420 ms` settle | `1.5 ms` p50 action (`284.5 ms` p50 task total across chain matrix) |
| **6. UI-Engram Router Overhead** | `engram_route_us` (`4124` `mmap` slots) | `~300 µs` (dynamic Regex + full decode) | **`5.4 µs` JVM** (`9-byte` fast header probe, `0 MB` GPU VRAM) |
| **7. Lane Offload & Macro Chains** | `instant` / `reflex` / `macro_reflex_hits` | 4 runs to Reflex (`0.55` prior), 1-step Reflex | **2 hits to Reflex**, **3-step Macro-Chain bursts**, **`58.6%` 1 ms Instant** |
| **8. Chain Resilience & Hard Stop** | `chain_matrix_report.json` | `3172 ms` Stop delay, downstream misfires | **5/5 ADB chain suites PASS**, `0` leaked actions, `< 50 ms` GPU abort |

## 2. All Six UI-Engram 3-Lane Router Optimizations (Shipped in `v1.0.0`)

1. **Zero-Allocation Hashing & 9-Byte Direct `MappedByteBuffer` Fast Reject (`UiEngram.kt`)**:
   - Pre-compiled all 12 verb/slot `Regex` constants, eliminated intermediate list/string allocations in `canonicalScreenHash` and `embedTextRms`, added empty-vs-filled `EditText` state bit (`role |= 4`), and added `readSlotMatching` to reject probe misses on the first 9 bytes (`5.4 µs` JVM context build).
2. **Hinglish + English Verb Canonicalization (`UiEngram.kt`)**:
   - Canonicalizes Hinglish and English action verbs (`send/bhejo`, `search/dhoondo/khojo`, `open/kholo`, `tap/dabao`, `scroll/neeche/upar`, `back/wapas/peeche`, `type/likho`) to identical N-gram fingerprints so reflexes transfer seamlessly across languages.
3. **720p Downscaled Set-of-Mark Encoding for Lane C (`ControlService.kt`, `GemmaEngine.kt`)**:
   - Downscales `1440×3120` screenshots to `720×1560` (`computeSomDimensions`) *before* drawing crisp cyan outlines and yellow numbered badges while keeping element/gesture coordinates in native `1440×3120` (`0–1000` normalized) space. Verified on `SM-S938B`: `encode_ms` dropped from `33–55 ms` to **`9 ms`** and JPEG size dropped from `~211 KB` to **`59–71 KB`**.
4. **Multi-Step Macro-Chain Slots in Lane A (`UiEngram.linkMacroStep` / `followMacroStep`, `AgentLoop.kt`)**:
   - Links consecutive verified transitions in bytes `188..196` of each 256-byte `ui_engram.bin` record (`macroNextFp`, `macroNextOrder`) guarded by `postSigHash` checkpoints, executing up to 3-step Reflex sub-routines (e.g., `tap Search` → `type {slot}` → `enter`) in `0` GPU turns.
5. **Speculative Early-Speech Tree Snapshot (`SpeculativeTreeCache.kt`, `ControlService.kt`, `VoiceService.kt`)**:
   - Pre-computes `treeSnapshot()` + `canonicalScreenHash()` asynchronously on `DiveSpeculativeTree` during `VoiceService.onPartialResults()`, validated by `quickWindowToken()` (`pkg|windowId`) and invalidated immediately on any action or user touch.
6. **Confidence-Weighted LFU Slot Eviction (`UiEngram.slotUtilityScore`)**:
   - Protects incumbent routes with `hits - 2 * failures >= 2` from hash-collision overwrites across all 4 coprime heads (`1021, 1031, 1033, 1039`), applying gentle TinyLFU aging only if all 4 heads simultaneously hold protected routes.

## 3. Reproducing the Baseline & Regression Loop

```bash
# 1. Run all 16 JUnit unit, permutation, and UI-Engram optimization tests
cd GemmaDive && ./gradlew testDebugUnitTest

# 2. Run live 5-scenario ADB chain permutation matrix on connected phone
python3 tools/adb_chain_matrix.py --suite all --telegram-dry-run --save-report outputs/chain_matrix_report.json

# 3. Save on-device Six Clocks + UI-Engram baseline snapshot
python3 tools/analytics_loop.py --tail 40 --save-baseline outputs/baseline_v100.json

# 4. Compare future changes against v1.0.0 baseline
python3 tools/analytics_loop.py --tail 40 --compare-baseline outputs/baseline_v100.json
```
