#!/usr/bin/env python3
"""
GemmaDive On-Device Click-Accuracy & Multi-Step Flow E2E Verification Suite.

Validates real on-device correctness against `files/flight_recorder.jsonl` and live
Android UI hierarchy dumps (`uiautomator dump`, deleted immediately in memory):
  1. Leading "go to <App>" single-clause launch (no runaway loop).
  2. Native UI click-hit accuracy: checks that the tapped (x, y) recorded in
     `flight_recorder.jsonl` lands inside the real target node bounds AND opens
     the next screen ("go to bottom of the page" -> "tap About phone").
  3. Browser link click-hit accuracy: loads example.com, captures live link bounds,
     taps the link, and verifies real navigation to IANA + in-bounds tap coords.
  4. Multi-step chained command continuity: single utterance
     "open Settings and go to bottom of the page" splits into 2 steps and completes
     both without mid-chain drops or false takeover.
  5. Global coordinate sanity invariant: zero out-of-bounds taps across all steps.

Primary Baseline Rule: `p90` is the primary latency baseline across all metrics.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

ADB = "/opt/homebrew/bin/adb"
DEFAULT_SERIAL = "adb-R5CY13MJ2KF-9jgspS._adb-tls-connect._tcp"

BROWSER_TOKENS = (
    "chrome",
    "sbrowser",
    "helium",
    "browser",
    "firefox",
    "mozilla",
    "brave",
    "emmx",
    "opera",
    "vivaldi",
)

BOUNDS_RE = re.compile(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]")
COORD_RE = re.compile(r"@(-?\d+),(-?\d+)")


def run_adb(serial: str, *args: str, timeout: int = 25) -> str:
    cmd = [ADB, "-s", serial, *args]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return (res.stdout or "").strip()


def ensure_accessibility_enabled(serial: str) -> None:
    svc = "com.gemmadive.app/com.gemmadive.app.ControlService"
    cur = run_adb(serial, "shell", "settings get secure enabled_accessibility_services").strip()
    run_adb(serial, "shell", "settings put secure accessibility_enabled 1")
    if svc not in cur:
        updated = svc if (not cur or cur == "null") else f"{cur}:{svc}"
        run_adb(serial, "shell", f"settings put secure enabled_accessibility_services '{updated}'")
        time.sleep(1.5)


def get_screen_size(serial: str) -> tuple[int, int]:
    out = run_adb(serial, "shell", "wm size")
    m = re.search(r"(\d+)x(\d+)", out)
    if not m:
        return (1440, 3120)
    return (int(m.group(1)), int(m.group(2)))


def current_focus_pkg(serial: str) -> str:
    out = run_adb(serial, "shell", "dumpsys window | grep mCurrentFocus | head -n 1")
    m = re.search(r"u0\s+([A-Za-z0-9_.]+)/", out)
    if m:
        return m.group(1)
    out2 = run_adb(serial, "shell", "dumpsys activity activities | grep -E 'topResumedActivity|mResumedActivity' | head -n 1")
    m2 = re.search(r"\s([A-Za-z0-9_.]+)/", out2)
    return m2.group(1) if m2 else ""


def dump_ui_xml(serial: str) -> str:
    return run_adb(
        serial,
        "shell",
        "uiautomator dump /sdcard/gd_e2e.xml >/dev/null 2>&1 && cat /sdcard/gd_e2e.xml; rm -f /sdcard/gd_e2e.xml",
        timeout=15,
    )


def parse_bounds(node: ET.Element) -> tuple[int, int, int, int] | None:
    m = BOUNDS_RE.match(node.attrib.get("bounds") or "")
    if not m:
        return None
    l, t, r, b = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
    return (l, t, r, b) if (r > l and b > t) else None


def find_node_bounds(xml_str: str, needles: list[str]) -> tuple[str, tuple[int, int, int, int]] | None:
    """Return (matched_text, (l, t, r, b)) using the nearest clickable parent row when present."""
    if not xml_str:
        return None
    try:
        root = ET.fromstring(xml_str)
    except ET.ParseError:
        return None
    parent_map = {child: parent for parent in root.iter() for child in parent}
    low_needles = [n.lower() for n in needles]
    for node in root.iter("node"):
        text = (node.attrib.get("text") or "").strip()
        desc = (node.attrib.get("content-desc") or "").strip()
        hay = f"{text} {desc}".strip().lower()
        if not hay:
            continue
        for idx, needle in enumerate(low_needles):
            if needle in hay:
                cur = node
                chosen_bounds = parse_bounds(node)
                while cur is not None:
                    if cur.attrib.get("clickable") == "true":
                        b = parse_bounds(cur)
                        if b:
                            chosen_bounds = b
                            break
                    cur = parent_map.get(cur)
                if chosen_bounds:
                    return (text or desc or needles[idx], chosen_bounds)
    return None


def xml_contains_any(xml_str: str, needles: list[str]) -> bool:
    if not xml_str:
        return False
    low = xml_str.lower()
    return any(n.lower() in low for n in needles if n)


def flight_rows(serial: str) -> list[dict]:
    out = run_adb(serial, "shell", "run-as com.gemmadive.app cat files/flight_recorder.jsonl")
    rows = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def send_voice_command(serial: str, text: str) -> None:
    escaped = text.replace("'", "'\"'\"'")
    run_adb(
        serial,
        "shell",
        f"am start-foreground-service -n com.gemmadive.app/.VoiceService "
        f"-a com.gemmadive.app.VOICE_COMMAND --es text '{escaped}'",
    )


def wait_for_flight_row(serial: str, prev_count: int, prev_last_ts: int, max_wait_s: float) -> dict | None:
    deadline = time.time() + max_wait_s
    while time.time() < deadline:
        rows = flight_rows(serial)
        if rows and (len(rows) > prev_count or rows[-1].get("ts", 0) > prev_last_ts):
            return rows[-1]
        time.sleep(0.35)
    return None


def extract_action_coords(row: dict | None) -> list[tuple[str, int, int]]:
    coords = []
    if not row:
        return coords
    for step in row.get("steps", []):
        for act in step.get("actions", []):
            target = act.get("target") or ""
            m = COORD_RE.search(target)
            if m:
                coords.append((act.get("cmd", ""), int(m.group(1)), int(m.group(2))))
    return coords


def point_in_bounds(x: int, y: int, bounds: tuple[int, int, int, int], pad: int = 24) -> bool:
    l, t, r, b = bounds
    return (l - pad) <= x <= (r + pad) and (t - pad) <= y <= (b + pad)


def percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(float(v) for v in vals)
    idx = (len(s) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 1)


def run_cmd_and_capture(serial: str, text: str, max_wait_s: float = 12.0) -> dict | None:
    before = flight_rows(serial)
    prev_count = len(before)
    prev_ts = before[-1].get("ts", 0) if before else 0
    send_voice_command(serial, text)
    row = wait_for_flight_row(serial, prev_count, prev_ts, max_wait_s)
    time.sleep(0.5)
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", default=DEFAULT_SERIAL)
    ap.add_argument("--out", default="outputs/click_and_flow_e2e_report.json")
    args = ap.parse_args()

    ensure_accessibility_enabled(args.serial)
    run_adb(args.serial, "shell", "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard")
    win_state = run_adb(args.serial, "shell", "dumpsys window | grep -E 'isKeyguardShowing=true|mCurrentFocus=.*Bouncer'")
    if "isKeyguardShowing=true" in win_state or "mCurrentFocus=" in win_state:
        print("ERROR: Phone screen is locked. Unlock it and re-run.", file=sys.stderr)
        return 2

    screen_w, screen_h = get_screen_size(args.serial)
    ver = run_adb(args.serial, "shell", "dumpsys package com.gemmadive.app | grep versionName | head -n 1")
    print(f"Running GemmaDive Click & Flow E2E on {screen_w}x{screen_h} ({ver})")

    results = []
    captured_rows = []
    durations_ms = []

    # Reset Settings cleanly and go Home
    run_adb(args.serial, "shell", "am force-stop com.android.settings")
    run_cmd_and_capture(args.serial, "go home", 6.0)

    # -------------------------------------------------------------------------
    # T1: Leading "go to Settings" single-clause launch (v1.6.2 regression)
    # -------------------------------------------------------------------------
    row1 = run_cmd_and_capture(args.serial, "go to Settings", 8.0)
    if row1:
        captured_rows.append(row1)
        durations_ms.append(float(row1.get("dur_ms", 0)))
    pkg1 = current_focus_pkg(args.serial)
    t1_ok = (
        row1 is not None
        and row1.get("verdict") == "COMPLETED"
        and len(row1.get("split_steps", [])) == 1
        and "settings" in pkg1.lower()
        and float(row1.get("dur_ms", 99999)) < 5000.0
    )
    results.append({
        "test": "T1_leading_go_to_single_clause",
        "passed": t1_ok,
        "verdict": row1.get("verdict") if row1 else "TIMEOUT",
        "dur_ms": row1.get("dur_ms") if row1 else -1,
        "focus_pkg": pkg1,
        "split_steps": row1.get("split_steps") if row1 else [],
    })
    print(f"[T1] pass={t1_ok} dur={results[-1]['dur_ms']}ms verdict={results[-1]['verdict']} pkg={pkg1}")

    # -------------------------------------------------------------------------
    # T2: "go to bottom of the page" + Native Click Hit Accuracy ("About phone")
    # -------------------------------------------------------------------------
    row2a = run_cmd_and_capture(args.serial, "go to bottom of the page", 8.0)
    if row2a:
        captured_rows.append(row2a)
        durations_ms.append(float(row2a.get("dur_ms", 0)))
    time.sleep(0.5)
    xml_before_tap = dump_ui_xml(args.serial)
    target_node = find_node_bounds(xml_before_tap, ["About phone"])
    about_bounds = target_node[1] if target_node else None

    row2b = run_cmd_and_capture(args.serial, "tap About phone", 10.0)
    if row2b:
        captured_rows.append(row2b)
        durations_ms.append(float(row2b.get("dur_ms", 0)))
    time.sleep(0.6)
    xml_after_tap = dump_ui_xml(args.serial)
    t2_nav_ok = xml_contains_any(xml_after_tap, ["Software information", "Model name", "Status information"])
    t2_coords = extract_action_coords(row2b)
    t2_hit_ok = bool(
        about_bounds
        and t2_coords
        and any(point_in_bounds(x, y, about_bounds) for _, x, y in t2_coords)
    )
    t2_ok = (
        row2a is not None
        and row2a.get("verdict") == "COMPLETED"
        and row2b is not None
        and row2b.get("verdict") == "COMPLETED"
        and t2_nav_ok
        and t2_hit_ok
    )
    results.append({
        "test": "T2_native_click_accuracy_about_phone",
        "passed": t2_ok,
        "scroll_verdict": row2a.get("verdict") if row2a else "TIMEOUT",
        "tap_verdict": row2b.get("verdict") if row2b else "TIMEOUT",
        "tap_dur_ms": row2b.get("dur_ms") if row2b else -1,
        "target_bounds": about_bounds,
        "tapped_coords": t2_coords,
        "coord_inside_target": t2_hit_ok,
        "screen_transition_verified": t2_nav_ok,
    })
    print(
        f"[T2] pass={t2_ok} target_bounds={about_bounds} tapped={t2_coords} "
        f"in_bounds={t2_hit_ok} nav_ok={t2_nav_ok}"
    )

    # -------------------------------------------------------------------------
    # T3: Browser Link Click Accuracy (example.com -> IANA)
    # -------------------------------------------------------------------------
    row3a = run_cmd_and_capture(args.serial, "visit example.com", 12.0)
    if row3a:
        captured_rows.append(row3a)
        durations_ms.append(float(row3a.get("dur_ms", 0)))
    # Give browser a moment to finish rendering example.com
    link_match = None
    for _ in range(8):
        xml_web = dump_ui_xml(args.serial)
        link_match = find_node_bounds(xml_web, ["Learn more", "More information"])
        if link_match:
            break
        time.sleep(0.8)

    link_label = link_match[0] if link_match else "Learn more"
    link_bounds = link_match[1] if link_match else None
    tap_cmd = f"tap {link_label}"

    row3b = run_cmd_and_capture(args.serial, tap_cmd, 12.0)
    if row3b:
        captured_rows.append(row3b)
        durations_ms.append(float(row3b.get("dur_ms", 0)))

    # Wait briefly for IANA page to load
    t3_nav_ok = False
    for _ in range(6):
        time.sleep(0.8)
        xml_iana = dump_ui_xml(args.serial)
        if xml_contains_any(xml_iana, ["iana.org", "Example Domains", "Reserved Domains", "Internet Assigned Numbers"]):
            t3_nav_ok = True
            break

    t3_coords = extract_action_coords(row3b)
    t3_hit_ok = bool(
        link_bounds
        and t3_coords
        and any(point_in_bounds(x, y, link_bounds, pad=36) for _, x, y in t3_coords)
    )
    t3_pkg = current_focus_pkg(args.serial)
    t3_ok = (
        row3a is not None
        and row3a.get("verdict") == "COMPLETED"
        and row3b is not None
        and row3b.get("verdict") == "COMPLETED"
        and any(tok in t3_pkg.lower() for tok in BROWSER_TOKENS)
        and t3_hit_ok
        and t3_nav_ok
    )
    results.append({
        "test": "T3_browser_link_click_accuracy",
        "passed": t3_ok,
        "tap_command": tap_cmd,
        "tap_verdict": row3b.get("verdict") if row3b else "TIMEOUT",
        "tap_dur_ms": row3b.get("dur_ms") if row3b else -1,
        "browser_pkg": t3_pkg,
        "link_bounds": link_bounds,
        "tapped_coords": t3_coords,
        "coord_inside_link": t3_hit_ok,
        "navigated_to_iana": t3_nav_ok,
    })
    print(
        f"[T3] pass={t3_ok} cmd={tap_cmd!r} link_bounds={link_bounds} "
        f"tapped={t3_coords} in_bounds={t3_hit_ok} iana_ok={t3_nav_ok}"
    )

    # -------------------------------------------------------------------------
    # T4: Multi-step Chained Command Continuity ("open Settings and go to bottom of the page")
    # -------------------------------------------------------------------------
    run_adb(args.serial, "shell", "am force-stop com.android.settings")
    run_cmd_and_capture(args.serial, "go home", 6.0)

    row4 = run_cmd_and_capture(args.serial, "open Settings and go to bottom of the page", 14.0)
    if row4:
        captured_rows.append(row4)
        durations_ms.append(float(row4.get("dur_ms", 0)))
    time.sleep(0.6)
    xml_chain = dump_ui_xml(args.serial)
    t4_pkg = current_focus_pkg(args.serial)
    t4_steps = row4.get("steps", []) if row4 else []
    t4_ok = (
        row4 is not None
        and row4.get("verdict") == "COMPLETED"
        and len(row4.get("split_steps", [])) == 2
        and len(t4_steps) == 2
        and all(s.get("status") == "COMPLETED" for s in t4_steps)
        and "settings" in t4_pkg.lower()
        and xml_contains_any(xml_chain, ["About phone"])
    )
    results.append({
        "test": "T4_multistep_chain_continuity",
        "passed": t4_ok,
        "verdict": row4.get("verdict") if row4 else "TIMEOUT",
        "dur_ms": row4.get("dur_ms") if row4 else -1,
        "split_steps": row4.get("split_steps") if row4 else [],
        "step_statuses": [s.get("status") for s in t4_steps],
        "focus_pkg": t4_pkg,
        "about_phone_visible": xml_contains_any(xml_chain, ["About phone"]),
    })
    print(
        f"[T4] pass={t4_ok} verdict={results[-1]['verdict']} steps={results[-1]['step_statuses']} "
        f"about_visible={results[-1]['about_phone_visible']}"
    )

    # -------------------------------------------------------------------------
    # T5: Global Coordinate Sanity + No Repeated-Tap Oscillation Invariant
    # -------------------------------------------------------------------------
    oob = []
    repeat_violations = []
    total_taps = 0
    for r in captured_rows:
        per_utt_counts: dict[str, int] = {}
        for cmd, x, y in extract_action_coords(r):
            total_taps += 1
            if x < 0 or x >= screen_w or y < 0 or y >= screen_h:
                oob.append({"cmd": cmd, "x": x, "y": y})
            if cmd.startswith("tap:") or cmd.startswith("tap_text:") or cmd.startswith("tap_xy:"):
                per_utt_counts[cmd] = per_utt_counts.get(cmd, 0) + 1
                if per_utt_counts[cmd] > 2:
                    repeat_violations.append({"utt": r.get("heard"), "cmd": cmd, "count": per_utt_counts[cmd]})
    t5_ok = len(oob) == 0 and len(repeat_violations) == 0 and total_taps > 0
    results.append({
        "test": "T5_zero_oob_and_zero_repeat_tap_loops",
        "passed": t5_ok,
        "total_recorded_taps": total_taps,
        "out_of_bounds_taps": oob,
        "repeat_tap_violations": repeat_violations,
    })
    print(
        f"[T5] pass={t5_ok} total_taps={total_taps} out_of_bounds={len(oob)} "
        f"repeat_violations={len(repeat_violations)}"
    )

    # Return cleanly to Home
    run_cmd_and_capture(args.serial, "go home", 6.0)

    passed_count = sum(1 for r in results if r["passed"])
    report = {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "version": ver,
        "screen_size": f"{screen_w}x{screen_h}",
        "passed": passed_count,
        "total": len(results),
        "all_passed": passed_count == len(results),
        "p90_command_dur_ms": percentile(durations_ms, 0.90),
        "p50_command_dur_ms": percentile(durations_ms, 0.50),
        "tests": results,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n================ CLICK & FLOW E2E SUMMARY ================")
    print(f"RESULT: {passed_count}/{len(results)} passed | p90={report['p90_command_dur_ms']}ms")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
