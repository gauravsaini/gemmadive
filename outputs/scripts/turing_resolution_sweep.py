#!/usr/bin/env python3
"""
GemmaDive v1.7.0 — On-Device Turing Resolution Cliff & Token Physics Sweeper.

Captures ONE frozen live screen on the connected Android phone and replays that exact
screen through GemmaEngine across [720, 576, 432, 360, 288, 240, 192, 0(text-only)],
measuring:
  - Isolated image tokens vs. text tokens (`est_image_tokens`, `est_text_tokens`)
  - GPU Prefill TTFT (`ttft_ms`) vs. Total Inference (`total_infer_ms`)
  - JPEG byte size and CPU encode latency (`jpeg_bytes`, `encode_ms`)
  - Exact resolution cliff where `parsed_action` flips vs. the `720p` oracle!
"""

import argparse
import json
import os
import subprocess
import sys
import time

ADB = "/opt/homebrew/bin/adb"


def run_adb(serial: str | None, *args: str, timeout: int = 30) -> str:
    cmd = [ADB]
    if serial:
        cmd += ["-s", serial]
    cmd += list(args)
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return (res.stdout or "").strip()


def resolve_serial(requested: str | None) -> str:
    out = run_adb(None, "devices")
    devices = []
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            devices.append(parts[0])
    if requested and requested in devices:
        return requested
    if devices:
        return devices[0]
    raise RuntimeError("No connected ADB device found. Enable Wireless Debugging or USB ADB first.")


def read_sweep_json(serial: str) -> dict | None:
    raw = run_adb(serial, "shell", "run-as com.gemmadive.app cat files/turing_resolution_sweep.json")
    if not raw or not raw.startswith("{"):
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", default=None)
    ap.add_argument("--prompt", default="tap About phone")
    ap.add_argument("--out", default="outputs/turing_resolution_sweep_latest.json")
    args = ap.parse_args()

    try:
        serial = resolve_serial(args.serial)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    prev = read_sweep_json(serial)
    prev_ts = prev.get("ts", 0) if prev else 0

    escaped = args.prompt.replace("'", "'\"'\"'")
    print(f"Triggering Turing 8-point Resolution Cliff Sweep on {serial} for prompt={args.prompt!r}...")
    run_adb(
        serial,
        "shell",
        f"am start-foreground-service -n com.gemmadive.app/.VoiceService "
        f"-a com.gemmadive.app.TURING_SWEEP --es text '{escaped}'",
    )

    report = None
    deadline = time.time() + 90.0
    while time.time() < deadline:
        time.sleep(1.5)
        cur = read_sweep_json(serial)
        if cur and cur.get("ts", 0) > prev_ts:
            report = cur
            break

    if not report:
        print("ERROR: Timed out waiting for files/turing_resolution_sweep.json", file=sys.stderr)
        return 1

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(
        f"\nApp: {report.get('app_label')} ({report.get('pkg')}) | "
        f"Controls: {report.get('actionable_count')} ({report.get('decision_information_bits')} bits) | "
        f"720p Oracle: {report.get('oracle_720p_action')} | "
        f"Safe Floor: {report.get('verified_lowest_matching_short_edge_px')}p\n"
    )
    print(f"{'Mode':16s} {'Dims':11s} {'JPEG_B':>8s} {'ImgTok':>7s} {'TTFT_ms':>8s} {'Tot_ms':>8s} {'Match':>6s}  Action")
    for pt in report.get("points", []):
        print(
            f"{pt.get('mode',''):16s} "
            f"{pt.get('dims',''):11s} "
            f"{pt.get('jpeg_bytes',0):8d} "
            f"{pt.get('est_image_tokens',0):7d} "
            f"{pt.get('ttft_ms',0):8d} "
            f"{pt.get('total_infer_ms',0):8d} "
            f"{str(pt.get('matches_720p_oracle')):6s}  "
            f"{pt.get('parsed_action','')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
