# GemmaDive Custom Gemma 4 E2B Model Pipeline

This folder contains the training and `.litertlm` packaging scripts for `gemma-4-E2B-gemmadive-android.litertlm`. All code comments and documentation follow ASD-STE100 Simplified Technical English rules.

## Architecture Overview

1. **Fast E2B Base**: `gemma-4-E2B-it.litertlm` (`2,481,831,936` bytes) runs at `3,808 tok/s` prefill and `52 tok/s` decode on Android GPUs. This is `2.9x` faster than `E4B`.
2. **Clean Text-Only Checkpoint**: `train_qat_lora_e2b.py` extracts `model.language_model.*` weights from `google/gemma-4-E2B-it` into a clean `Gemma4ForCausalLM` checkpoint (`0` missing keys, `0` unexpected keys). It keeps vision and audio towers out of GPU memory.
3. **Decoder-Only QLoRA**: The trainer fits rank-16 LoRA (`alpha = 32`, `24,158,208` trainable parameters across `205` linear projections) on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`. Memory usage stays below `9 GB` on a Colab `T4` GPU.
4. **In-Place `.litertlm` Weight Patch**: `patch_litertlm_e2b.py` unpacks `gemma-4-E2B-it.litertlm` with `litert_lm_builder`. It quantizes adapted weights onto the base model's exact per-row `float32` scales (`INT4` for attention and layers `0..14` MLP; `INT2` for layers `15..34` MLP). It writes updated codes into `Section18_TFLiteWeights_tf_lite_prefill_decode.weight` and repacks the bundle with fresh `SHA-256` digests. Vision, audio, embedders, norms, tokenizer, and the Multi-Token Prediction (MTP) drafter stay byte-identical.

## Dataset Composition (17,817 Rows)

- **12,817 Real Android Steps**: Extracted from `leosltl/Android-Control` (Apache-2.0) Accessibility trees and formatted into `GemmaDive` compact `PromptTelemetry` controls (`id:label|Role@qx,qy`).
- **4,200 Guardrail and Voice Rows**: Teaches the model to emit `search "<name>"` when a requested contact is off-screen, emit `back` inside an open chat thread that has no Search bar, ignore `"Links"` filter chips and `"Ask Meta AI"` echo rows, and obey English plus Roman-script Hinglish commands.
- **800 General Replay Rows**: Sampled from `OpenAssistant/oasst1` (Apache-2.0) to keep general question-answering quality intact.

Split: `17,017` training rows (`gemmadive_train.jsonl`) and `800` validation rows (`gemmadive_val.jsonl`).

## Run on Google Colab CLI

Set `HF_TOKEN` in your shell environment and start the script. The script never stops existing running Colab sessions.

```bash
export HF_TOKEN="hf_..."
bash GemmaDive/training/run_colab_cli.sh
```

To rebuild the dataset from raw shards instead of downloading the prepared JSONL files, set `REBUILD_DATASET=1`:

```bash
REBUILD_DATASET=1 HF_TOKEN="hf_..." bash GemmaDive/training/run_colab_cli.sh
```

## Push to an Android Phone Over ADB

```bash
colab --auth adc download -s gdive-t4 /content/out/gemma-4-E2B-gemmadive-android.litertlm ./gemma-4-E2B-gemmadive-android.litertlm
adb push ./gemma-4-E2B-gemmadive-android.litertlm /sdcard/Download/GemmaDive/gemma-4-E2B-gemmadive-android.litertlm
```

Open `GemmaDive` on the phone and select `E2B-Dive` (or choose the external `.litertlm` file).
