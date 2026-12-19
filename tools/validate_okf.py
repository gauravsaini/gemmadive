#!/usr/bin/env python3
"""Minimal OKF bundle validator (fallback for this workspace)."""
import pathlib, sys
root = pathlib.Path(sys.argv[1] if len(sys.argv)>1 else "okf")
need = ["index.md","log.md","project/scope.md","project/timeline.md",
        "branches/ios-original.md","branches/android-runner.md",
        "branches/gemma-e2b-model.md","branches/ubuntu-host.md",
        "concepts/action-lines.md","concepts/observation.md","concepts/agent-loop.md"]
missing = [p for p in need if not (root/p).exists()]
if missing:
    print("MISSING:", ", ".join(missing)); sys.exit(1)
print(f"OKF OK: {len(need)} files under {root}")
