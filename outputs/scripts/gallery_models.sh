#!/usr/bin/env bash
# List / pull Gallery E2B .task weights (Hf litert-community). Runs anywhere with hf access.
set -euo pipefail
echo "== allowlist E2B entries =="
grep -A3 '"name": "Gemma-3n-E' work/gallery_src/model_allowlist.json | head -n 20
echo
echo "== pull via huggingface-cli (example) =="
echo "hf download litert-community/Gemma3-1B-IT --include '*.task'"
echo "hf download google/gemma-3n-E2B-it-litert-preview --include '*.task'  # needs access grant"
echo
echo "== on phone: Gallery app -> Model Manager -> download -> Benchmark -> Prompt Lab / Ask Image =="
