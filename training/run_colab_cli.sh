#!/usr/bin/env bash
# Run the GemmaDive Gemma 4 E2B training and .litertlm packaging pipeline on Google Colab CLI.
# This script follows ASD-STE100 Simplified Technical English rules.
# It never stops or kills existing running Colab sessions.

set -euo pipefail

COLAB_BIN="${COLAB_BIN:-colab}"
COLAB_AUTH="${COLAB_AUTH:-adc}"
SESSION="${COLAB_SESSION:-gdive-t4}"
GPU_TYPE="${COLAB_GPU:-T4}"
DATASET_REPO="${DATASET_REPO:-0xgsai/gemmadive-android-ui-sft}"
MODEL_PUSH_REPO="${MODEL_PUSH_REPO:-0xgsai/gemma-4-E2B-gemmadive-android}"
REBUILD_DATASET="${REBUILD_DATASET:-0}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "Error: Set HF_TOKEN in your environment before you run this script." >&2
  exit 1
fi

echo "1. Checking active Colab sessions (existing sessions are never stopped)..."
"$COLAB_BIN" --auth "$COLAB_AUTH" sessions

if ! "$COLAB_BIN" --auth "$COLAB_AUTH" status -s "$SESSION" >/dev/null 2>&1; then
  echo "2. Creating Colab GPU session '$SESSION' (--gpu $GPU_TYPE)..."
  "$COLAB_BIN" --auth "$COLAB_AUTH" new -s "$SESSION" --gpu "$GPU_TYPE"
fi

echo "3. Installing training and LiteRT-LM builder packages..."
"$COLAB_BIN" --auth "$COLAB_AUTH" install -s "$SESSION" \
  "litert-lm>=0.20.1" \
  "peft>=0.19.0" \
  "bitsandbytes>=0.46.1" \
  "accelerate" \
  "huggingface_hub" \
  "pyarrow" \
  "flatbuffers"

echo "4. Uploading GemmaDive training scripts to /content..."
"$COLAB_BIN" --auth "$COLAB_AUTH" upload -s "$SESSION" "$SCRIPT_DIR/build_android_dataset.py" /content/build_android_dataset.py
"$COLAB_BIN" --auth "$COLAB_AUTH" upload -s "$SESSION" "$SCRIPT_DIR/train_qat_lora_e2b.py" /content/train_qat_lora_e2b.py
"$COLAB_BIN" --auth "$COLAB_AUTH" upload -s "$SESSION" "$SCRIPT_DIR/patch_litertlm_e2b.py" /content/patch_litertlm_e2b.py

if [[ "$REBUILD_DATASET" == "1" ]]; then
  echo "5. Building the 17,817-row Android UI dataset from source shards..."
  "$COLAB_BIN" --auth "$COLAB_AUTH" exec -s "$SESSION" --env "HF_TOKEN=$HF_TOKEN" --timeout 0 -f "$SCRIPT_DIR/build_android_dataset.py"
else
  echo "5. Downloading the prepared 17,817-row dataset from $DATASET_REPO..."
  FETCH_TMP="$(mktemp)"
  cat > "$FETCH_TMP" << 'PY'
import os
from huggingface_hub import hf_hub_download

token = os.environ["HF_TOKEN"]
repo_id = os.environ["DATASET_REPO"]
os.makedirs("/content/data", exist_ok=True)
for fname in ("gemmadive_train.jsonl", "gemmadive_val.jsonl"):
    p = hf_hub_download(repo_id, fname, repo_type="dataset", local_dir="/content/data", token=token)
    print("Downloaded:", p, os.path.getsize(p))
PY
  "$COLAB_BIN" --auth "$COLAB_AUTH" exec -s "$SESSION" \
    --env "HF_TOKEN=$HF_TOKEN" \
    --env "DATASET_REPO=$DATASET_REPO" \
    --timeout 0 \
    -f "$FETCH_TMP"
  rm -f "$FETCH_TMP"
fi

echo "6. Training rank-16 Gemma 4 E2B decoder LoRA..."
"$COLAB_BIN" --auth "$COLAB_AUTH" exec -s "$SESSION" --env "HF_TOKEN=$HF_TOKEN" --timeout 0 -f "$SCRIPT_DIR/train_qat_lora_e2b.py"

echo "7. Patching gemma-4-E2B-it.litertlm in place and testing with litert-lm..."
RUNNER_TMP="$(mktemp)"
cat > "$RUNNER_TMP" << 'PY'
import os
import subprocess
import sys
from huggingface_hub import HfApi, hf_hub_download

token = os.environ["HF_TOKEN"]
push_repo = os.environ.get("MODEL_PUSH_REPO", "").strip()

base_path = hf_hub_download(
    "litert-community/gemma-4-E2B-it-litert-lm",
    "gemma-4-E2B-it.litertlm",
    local_dir="/content/base_litertlm",
    token=token,
)
out_path = "/content/out/gemma-4-E2B-gemmadive-android.litertlm"
subprocess.run(
    [
        sys.executable,
        "/content/patch_litertlm_e2b.py",
        "--base-litertlm",
        base_path,
        "--delta-dir",
        "/content/checkpoints/gdive_e2b_lora/deltas_npz",
        "--output",
        out_path,
    ],
    check=True,
)
subprocess.run(
    ["litert-lm", "run", out_path, "--prompt=What is 17 times 3?"],
    check=True,
)
print("Ready:", out_path, os.path.getsize(out_path))

if push_repo:
    api = HfApi(token=token)
    api.create_repo(push_repo, repo_type="model", private=False, exist_ok=True)
    api.upload_file(
        path_or_fileobj=out_path,
        path_in_repo="gemma-4-E2B-gemmadive-android.litertlm",
        repo_id=push_repo,
        repo_type="model",
    )
    print("Uploaded .litertlm bundle to:", push_repo)
PY
"$COLAB_BIN" --auth "$COLAB_AUTH" exec -s "$SESSION" \
  --env "HF_TOKEN=$HF_TOKEN" \
  --env "MODEL_PUSH_REPO=$MODEL_PUSH_REPO" \
  --timeout 0 \
  -f "$RUNNER_TMP"
rm -f "$RUNNER_TMP"

echo "Pipeline complete. Bundle path on Colab: /content/out/gemma-4-E2B-gemmadive-android.litertlm"
