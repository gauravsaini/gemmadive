#!/usr/bin/env bash
# Run the GemmaDive Gemma 4 E2B training and .litertlm packaging pipeline on Google Colab CLI.
# This script follows ASD-STE100 Simplified Technical English rules.
# It never stops or kills existing running Colab sessions.

set -euo pipefail

COLAB_BIN="${COLAB_BIN:-colab}"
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

if [[ -z "${COLAB_AUTH:-}" ]]; then
  if "$COLAB_BIN" --auth oauth2 sessions >/dev/null 2>&1; then
    COLAB_AUTH="oauth2"
  else
    COLAB_AUTH="adc"
  fi
fi

echo "1. Checking active Colab sessions with auth=$COLAB_AUTH (existing sessions are never stopped)..."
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

echo "7. Patching gemma-4-E2B-it.litertlm in place, running 3 chat-trap probes, and uploading..."
RUNNER_TMP="$(mktemp)"
cat > "$RUNNER_TMP" << 'PY'
import os
import subprocess
import sys
from huggingface_hub import HfApi, hf_hub_download
from build_android_dataset import SYSTEM_TEXT_LANE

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

probes = [
    (
        "offscreen_romeo_trap",
        'search "Ishan Bakshi"',
        "Instruction: Ishan Bakshi ki chart PE click Karo\nApp: Messenger (English)\nControls:\n"
        "1:Chats|B@15,94\n2:Updates|B@40,94\n3:Calls|B@65,94\n4:Ask Meta AI or Search|E@50,8\n"
        "5:*Romeo · Yesterday|B@50,18\n6:Design Group · 2 new|B@50,29\n7:Rahul · Call me|B@50,40",
    ),
    (
        "compose_isolation_trap",
        "back",
        "Instruction: open Chat by Ishaan\nApp: Messenger (English)\n"
        'Note: Target "Ishaan" is not visible here and this screen has no Search bar.\nControls:\n'
        "1:Navigate up|B@7,6\n2:*Romeo|B@38,6\n3:Video call|B@78,6\n4:Voice call|B@90,6\n"
        "5:Message|E@45,92\n6:Attach|B@80,92",
    ),
    (
        "echo_vs_contact_trap",
        "tap 8",
        "Instruction: ronit Ke messages Holo\nApp: Messenger (English)\nControls:\n"
        '1:ronit|E@48,7="ronit"\n2:Back|B@7,7\n3:Unread|B@18,14\n4:Photos|B@36,14\n'
        "5:Links|B@54,14\n6:Ask Meta AI: ronit|B@50,23\n7:Mom · Ok|B@50,35\n8:Ronit EY · See you soon|B@50,45*",
    ),
]

passed = 0
for name, expected, user_p in probes:
    full_prompt = f"{SYSTEM_TEXT_LANE}\n\n{user_p}"
    res = subprocess.run(
        ["litert-lm", "run", out_path, f"--prompt={full_prompt}"],
        capture_output=True,
        text=True,
        check=True,
    )
    ans = res.stdout.strip().splitlines()[-1].strip() if res.stdout.strip() else ""
    ok = expected.lower() in res.stdout.lower()
    if ok:
        passed += 1
    print(f"Probe {name}: ok={ok} expected={expected!r} tail={ans!r}", flush=True)
print(f"Probe summary: {passed}/{len(probes)} passed", flush=True)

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
