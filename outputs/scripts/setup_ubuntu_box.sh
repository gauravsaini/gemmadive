#!/usr/bin/env bash
# Ubuntu box bring-up for GemmaDive-Android + Gemma E2B (headless-first).
# Run ON the box after: ssh -i ~/.ssh/id_ed25519_remote -o StrictHostKeyChecking=no gsai@100.104.140.2
set -euo pipefail

echo "== apt =="; sudo apt update
sudo apt install -y android-tools-adb android-tools-fastboot python3 curl jq

echo "== uv =="; if ! command -v uv >/dev/null; then curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; fi
uv --version

echo "== ollama =="; if ! command -v ollama >/dev/null; then curl -fsSL https://ollama.com/install.sh | sh; fi
# Gemma 4 E2B tag may differ; try in order, keep first that pulls:
for tag in "gemma4:e2b" "gemma3n:e2b" "gemma3:4b"; do
  echo "-- trying ollama pull $tag"; ollama pull "$tag" && { echo "PULLED=$tag" | tee ~/.gemma_tag; break; } || true
done

echo "== adb =="; adb start-server; adb devices -l
echo "If empty: enable Developer options + USB debugging (or Wireless debugging -> adb connect PHONE_IP:5555), then re-run adb devices."
echo "== serve =="; echo "ollama serve &  # :11434 OpenAI-compat at /v1/chat/completions"
echo "DONE. Next: uv run python probe_gemma.py --bench  (from this kit)"
