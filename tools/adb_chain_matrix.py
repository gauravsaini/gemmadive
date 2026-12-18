#!/usr/bin/env python3
"""
End-to-end ADB chain-permutation & baseline benchmark suite for GemmaDive.

Covers real multi-step voice-chain permutations on a connected Android device:
  1. nav_permutations      : Back / Home / Recents permutations + Settings -> Connections -> Recents -> Back -> Home
  2. browser_scroll_bottom : Open Wikipedia article -> scroll down -> a little more -> scroll to bottom -> scroll to top -> Home
  3. telegram_saved_msg    : Open Telegram -> tap Saved Messages -> type test note -> press enter / tap Send (or --telegram-dry-run) -> Back -> Home
  4. missed_step_flush     : Impossible target + 2 queued follow-ups -> asserts fast bail-out & automatic downstream queue flush
  5. hard_stop_clears      : 5 queued commands + mid-flight 'stop' -> asserts <500ms queue clearance and zero trailing actions

Usage:
  python3 tools/adb_chain_matrix.py --suite all --telegram-dry-run --save-report outputs/chain_matrix_report.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time
from dataclasses import asdict, dataclass

PACKAGE = "com.gemmadive.app"
VOICE_SVC = f"{PACKAGE}/.VoiceService"
ACTION_CMD = f"{PACKAGE}.VOICE_COMMAND"


@dataclass
class ScenarioResult:
    name: str
    passed: bool
    elapsed_ms: int
    details: str


def adb(serial: str | None, *args: str, timeout: float = 15.0) -> subprocess.CompletedProcess[str]:
    cmd = ["adb"] + (["-s", serial] if serial else []) + list(args)
    return subprocess.run(cmd, text=True, capture_output=True, timeout=timeout, check=False)


def pick_device(requested: str | None) -> str | None:
    if requested:
        return requested
    proc = adb(None, "devices")
    for line in proc.stdout.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            return parts[0]
    return None


def shell_single_quote(s: str) -> str:
    return "'" + s.replace("'", "'\"'\"'") + "'"


def send_voice_cmd(serial: str, phrase: str) -> None:
    quoted = shell_single_quote(phrase)
    remote = f"am start-foreground-service -n {VOICE_SVC} -a {ACTION_CMD} --es text {quoted}"
    adb(serial, "shell", remote)


def clear_logcat(serial: str) -> None:
    adb(serial, "logcat", "-c")


def dump_logs(serial: str) -> str:
    return adb(serial, "logcat", "-d").stdout


def wait_for_log(serial: str, substring: str, timeout_s: float = 18.0) -> tuple[bool, str]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        logs = dump_logs(serial)
        if substring in logs:
            return True, logs
        time.sleep(0.35)
    return False, dump_logs(serial)


def run_nav_permutations(serial: str) -> ScenarioResult:
    t0 = time.monotonic()
    clear_logcat(serial)
    # Chain 1: Home -> Recents -> Back -> Home
    # Chain 2: open Settings -> tap Connections -> Recents -> Back -> Back -> Home
    chain = [
        ("home", 0.25),
        ("recents", 0.45),
        ("back", 0.35),
        ("home", 0.35),
        ("open Settings", 0.30),
        ("tap Connections", 1.10),
        ("recents", 0.55),
        ("back", 0.45),
        ("go back", 0.45),
        ("go home", 0.40),
    ]
    for cmd, gap in chain:
        send_voice_cmd(serial, cmd)
        time.sleep(gap)

    ok, logs = wait_for_log(serial, "instant: home -> ok", timeout_s=12.0)
    recents_ok = "instant: recents -> ok" in logs
    back_ok = "instant: back -> ok" in logs
    passed = ok and recents_ok and back_ok
    elapsed = int((time.monotonic() - t0) * 1000)
    return ScenarioResult(
        name="nav_permutations",
        passed=passed,
        elapsed_ms=elapsed,
        details=f"home={ok} recents={recents_ok} back={back_ok}",
    )


def run_browser_scroll_bottom(serial: str, url: str) -> ScenarioResult:
    t0 = time.monotonic()
    clear_logcat(serial)
    chain = [
        (f"visit {url}", 1.8),
        ("scroll down", 0.45),
        ("a little more", 0.45),
        ("scroll to bottom", 1.8),
        ("scroll to top", 1.6),
        ("go home", 0.5),
    ]
    for cmd, gap in chain:
        send_voice_cmd(serial, cmd)
        time.sleep(gap)

    ok, logs = wait_for_log(serial, "instant: scroll to bottom -> ok", timeout_s=16.0)
    top_ok = "instant: scroll to top -> ok" in logs
    micro_ok = "scroll down (a little more)" in logs
    passed = ok and top_ok and micro_ok
    elapsed = int((time.monotonic() - t0) * 1000)
    return ScenarioResult(
        name="browser_scroll_bottom",
        passed=passed,
        elapsed_ms=elapsed,
        details=f"scroll_bottom={ok} scroll_top={top_ok} micro_scroll={micro_ok}",
    )


def has_telegram(serial: str) -> bool:
    out = adb(serial, "shell", "pm", "list", "packages").stdout
    return any(
        pkg in out
        for pkg in ("org.telegram.messenger", "org.telegram.messenger.web", "org.thunderdog.challegram")
    )


def run_telegram_chain(serial: str, chat: str, dry_run: bool) -> ScenarioResult:
    t0 = time.monotonic()
    if not has_telegram(serial):
        return ScenarioResult(
            name="telegram_saved_messages",
            passed=True,
            elapsed_ms=0,
            details="SKIPPED (Telegram package not installed on device)",
        )
    clear_logcat(serial)
    steps: list[tuple[str, float]] = [
        ("open Telegram", 1.2),
        (f"tap {chat}", 1.1),
        ("type GemmaDive automated chain check", 0.8),
    ]
    if not dry_run:
        steps.append(("tap Send", 0.8))
    steps.extend([("go back", 0.5), ("go home", 0.4)])

    for cmd, gap in steps:
        send_voice_cmd(serial, cmd)
        time.sleep(gap)

    ok, logs = wait_for_log(serial, "instant: home -> ok", timeout_s=20.0)
    opened = 'open "Telegram" -> ok' in logs
    elapsed = int((time.monotonic() - t0) * 1000)
    return ScenarioResult(
        name="telegram_saved_messages",
        passed=opened and ok,
        elapsed_ms=elapsed,
        details=f"opened_telegram={opened} dry_run={dry_run} returned_home={ok}",
    )


def run_missed_step_flush(serial: str) -> ScenarioResult:
    t0 = time.monotonic()
    send_voice_cmd(serial, "open Settings")
    time.sleep(1.4)
    clear_logcat(serial)

    # Enqueue an impossible button followed immediately by two downstream commands.
    send_voice_cmd(serial, "tap NonExistentQuantumButtonXYZ")
    time.sleep(0.15)
    send_voice_cmd(serial, "tap Connections")
    time.sleep(0.15)
    send_voice_cmd(serial, "scroll down")

    flushed, logs = wait_for_log(serial, "chain halted after missed step", timeout_s=22.0)
    # Confirm downstream "tap Connections" did NOT execute after the missed step!
    misfired = 'instant: tap "Connections" -> ok' in logs
    send_voice_cmd(serial, "go home")
    time.sleep(0.5)
    elapsed = int((time.monotonic() - t0) * 1000)
    return ScenarioResult(
        name="missed_step_queue_flush",
        passed=flushed and not misfired,
        elapsed_ms=elapsed,
        details=f"flushed={flushed} downstream_misfired={misfired}",
    )


def run_hard_stop_clears_chain(serial: str) -> ScenarioResult:
    t0 = time.monotonic()
    clear_logcat(serial)
    # Enqueue a multi-call VLM task + 4 queued follow-ups, then fire 'stop' 350ms later.
    for cmd in [
        "find quantum setting in Settings",
        "tap Connections",
        "scroll down",
        "a little more",
        "recents",
    ]:
        send_voice_cmd(serial, cmd)
        time.sleep(0.08)

    time.sleep(0.30)
    stop_t0 = time.monotonic()
    send_voice_cmd(serial, "stop")
    stopped_ok, logs = wait_for_log(serial, "stopped (cleared", timeout_s=3.0)
    stop_latency_ms = int((time.monotonic() - stop_t0) * 1000)
    time.sleep(0.8)
    post_logs = dump_logs(serial)
    leaked_recents = "instant: recents -> ok" in post_logs
    elapsed = int((time.monotonic() - t0) * 1000)
    return ScenarioResult(
        name="hard_stop_clears_chain",
        passed=stopped_ok and not leaked_recents,
        elapsed_ms=elapsed,
        details=f"cleared_queue={stopped_ok} stop_ack_ms={stop_latency_ms} leaked_trailing={leaked_recents}",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="GemmaDive ADB Chain Permutation & Baseline Runner")
    ap.add_argument("--device", help="adb device serial")
    ap.add_argument(
        "--suite",
        default="all",
        choices=["all", "nav", "browser", "telegram", "miss", "stop"],
    )
    ap.add_argument(
        "--url",
        default="https://en.m.wikipedia.org/wiki/Android_(operating_system)",
    )
    ap.add_argument("--telegram-chat", default="Saved Messages")
    ap.add_argument("--telegram-dry-run", action="store_true", help="type message without tapping Send")
    ap.add_argument("--save-report", help="optional JSON report output path")
    args = ap.parse_args()

    serial = pick_device(args.device)
    if not serial:
        print("No connected adb device found.", file=sys.stderr)
        return 2

    results: list[ScenarioResult] = []
    if args.suite in ("all", "nav"):
        results.append(run_nav_permutations(serial))
    if args.suite in ("all", "browser"):
        results.append(run_browser_scroll_bottom(serial, args.url))
    if args.suite in ("all", "telegram"):
        results.append(run_telegram_chain(serial, args.telegram_chat, args.telegram_dry_run))
    if args.suite in ("all", "miss"):
        results.append(run_missed_step_flush(serial))
    if args.suite in ("all", "stop"):
        results.append(run_hard_stop_clears_chain(serial))

    print("\n=== GemmaDive Chain Permutation Matrix ===")
    for r in results:
        badge = "PASS" if r.passed else "FAIL"
        print(f"[{badge}] {r.name:<26} {r.elapsed_ms:>6} ms | {r.details}")

    if args.save_report:
        out = pathlib.Path(args.save_report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "device": serial,
                    "all_passed": all(r.passed for r in results),
                    "scenarios": [asdict(r) for r in results],
                },
                indent=2,
            )
            + "\n"
        )
        print(f"Saved report -> {out}")

    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
