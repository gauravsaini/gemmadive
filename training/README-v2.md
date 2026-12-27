# GemmaDive fine-tune v2 (Android weight-STE QAT)

Expert plan 2026-12-27: single compact action line, deterministic risk gate,
weight-STE LoRA on the exact `.litertlm` grid, vision frozen, prompt unchanged.

## Pieces
- `dataset_v2.py` + `eval_suite.py` + `scorer.py` + `common.py`: frozen 700-row
  leak-free eval (hard a11y real Android-Control held-out apps, SoM text-proxy,
  Hinglish/ASR, guardrail/recovery, risky/terminal, canary) and 28.5k train rows.
- `gen_replay.py`: base-model self-answer replay (1.5k rows) to reach 30k.
- `export_grid.py`: export exact INT4/INT2 codes+scales for 205 decoder linears
  from the base `.litertlm`.
- `train_ste_lora.py`: STE LoRA (rank 16, alpha 32, lr 2e-4, batch 16, seq 384).
  Modes: `ste_all`, `ste_int4only`, `plain`, `plain_int4only`.
  `--init-lora-pt` resumes LoRA across Colab sessions; `--schedule-steps` keeps
  one cosine schedule across split runs. Checkpoint tars stream out per save.
  Note: force fp16 on T4 (SM<8.0); bf16 is emulated there and ~5x slower.
- `patch_litertlm_e2b_fixed.py`: audited patcher (alias-aware, hard-fail on
  missing tensors, expected-tensor count, flip/saturation stats).
- `zero_delta_test.py`: zero-delta identity test (sections byte-identical,
  probes identical) - PASSED 2026-12-27.
- `eval_litertlm.py`: greedy eval of a `.litertlm` file (CPU backend on Colab;
  GPU backend fails on T4 WebGPU).

## Measured 2026-12-27 (Colab T4, free tier)
- Base frozen-700 exact: overall 48.0%, hard_a11y 43.2%, som_text_proxy 72.7%,
  hinglish_asr 35.0%, guardrail_recovery 32.5%, risky_terminal 17.1%
  (confirm recall 0), canary 92.0%, syntax 85.7%.
- Smoke STE 1,200 rows / 75 steps: loss 8.84 -> 1.99, patch flips INT4 0.14%,
  INT2 ~0%, output size identical to base (2,481,831,936 bytes).
- Full 30k run blocked: free Colab T4 quota exhausted (session 1 died at
  2h38m, later sessions pruned in 10-14 min). Resume when quota resets:
  setup -> export_grid -> gen_replay -> train part1/part2 with
  `--init-lora-pt` -> patch -> eval 700 -> phone A/B.

## Limitations
SoM slice is text-proxy (no real screenshots), real-data share 3.1% of train,
synthetic Hinglish/ASR, non-target weights from bf16 checkpoint (not exact
device QAT), activation arithmetic not audited, phone A/B pending device.
