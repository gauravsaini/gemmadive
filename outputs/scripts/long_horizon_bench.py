#!/usr/bin/env python3
"""
GemmaDive Long-Horizon Multi-App, Browser & Android Build Benchmark (p90 Baseline).

Evaluates 5 stateful multi-step episodes (26 sequential steps) combining:
1. Deep Settings drill-down (`open Settings` -> `scroll to bottom` -> `tap About phone`
   -> `tap Software information` -> verify real `ro.build.display.id` / `Build number` -> `copy`).
2. Multi-app & Browser shuffling (Browser URL navigation -> `copy link` -> Utility App 1
   -> Utility App 2 -> Browser -> Wi-Fi Settings).
3. Direct Android Build inspection -> Browser Wikipedia switch -> WebView scrolling.
4. Multilingual + Hinglish cross-app & Browser marathon (Spanish, Hinglish, URL, Hindi Devanagari).
5. Capstone combined episode (Utility App -> Android Build verification -> Browser shuffle).

Primary Baseline Rule:
- `p90` is the authoritative baseline across EVERY metric (`step_total_ms`, `episode_total_ms`,
  `ttfa_ms`, `observe_ms`, `encode_ms`, `model_ms`, `action_ms`, `settle_ms`, `parse_ms`,
  `queue_wait_ms`, `engram_route_us`, `image_bytes`, and `tok_per_sec`).
- Privacy-safe state verification: verifies boolean screen markers (such as `Build number` and
  `ro.build.display.id`) in memory and deletes temporary UI dumps immediately without ever
  recording personal device identifiers (phone number, IMEI, or serial).
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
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


def current_focus_pkg(serial: str) -> str:
    out = run_adb(serial, "shell", "dumpsys window | grep mCurrentFocus | head -n 1")
    m = re.search(r"u0\s+([A-Za-z0-9_.]+)/", out)
    return m.group(1) if m else ""


def discover_browser_pkg(serial: str) -> str:
    out = run_adb(
        serial,
        "shell",
        "cmd package resolve-activity --brief -a android.intent.action.VIEW -d https://example.com | tail -n 1",
    )
    if "/" in out:
        pkg = out.split("/")[0].strip()
        if pkg and "resolver" not in pkg.lower():
            return pkg
    return "chrome"


def discover_utility_apps(serial: str) -> list[tuple[str, str]]:
    candidates = [
        ("Calculator", ["calculator"]),
        ("Clock", ["clock", "deskclock"]),
        ("Calendar", ["calendar"]),
        ("Contacts", ["contacts"]),
    ]
    pkgs = run_adb(serial, "shell", "pm list packages").splitlines()
    pkg_list = [p.replace("package:", "").strip() for p in pkgs if p.startswith("package:")]
    found = []
    for label, tokens in candidates:
        match = next(
            (
                p
                for p in pkg_list
                if "provider" not in p.lower()
                and "syncadapter" not in p.lower()
                and "widget" not in p.lower()
                and "picker" not in p.lower()
                and any(p.lower().endswith("." + t) or f".{t}" in p.lower() for t in tokens)
            ),
            None,
        )
        if match:
            found.append((label, match))
        if len(found) >= 3:
            break
    return found


def check_screen_contains_any(serial: str, needles: list[str]) -> bool:
    """Privacy-safe boolean check: verifies UI markers in RAM and deletes temp XML immediately."""
    xml = run_adb(
        serial,
        "shell",
        "uiautomator dump /sdcard/lh_check.xml >/dev/null 2>&1 && cat /sdcard/lh_check.xml; rm -f /sdcard/lh_check.xml",
        timeout=15,
    )
    if not xml:
        return False
    low = xml.lower()
    return any(n.lower() in low for n in needles if n)


def analytics_rows(serial: str) -> list[dict]:
    out = run_adb(serial, "shell", "run-as com.gemmadive.app cat files/analytics.jsonl")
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


def wait_for_new_row(serial: str, prev_count: int, prev_last_id: int, max_wait_s: float) -> dict | None:
    deadline = time.time() + max_wait_s
    while time.time() < deadline:
        rows = analytics_rows(serial)
        if rows and (len(rows) > prev_count or rows[-1].get("id", -1) > prev_last_id):
            return rows[-1]
        time.sleep(0.30)
    return None


def percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(float(v) for v in vals)
    idx = (len(s) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 1)


def metric_stats_p90_first(vals: list[float]) -> dict:
    return {
        "p90_baseline": percentile(vals, 0.90),
        "p50": percentile(vals, 0.50),
        "max": round(max(float(v) for v in vals), 1) if vals else 0.0,
        "count": len(vals),
    }


def matches_pkg(actual_pkg: str, expected_spec: str) -> bool:
    low = actual_pkg.lower()
    if expected_spec == "__BROWSER__":
        return any(tok in low for tok in BROWSER_TOKENS)
    return any(opt.lower() in low for opt in expected_spec.split("|"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", default=DEFAULT_SERIAL)
    ap.add_argument("--out", default="outputs/benchmark_long_horizon_p90.json")
    args = ap.parse_args()

    ensure_accessibility_enabled(args.serial)
    run_adb(args.serial, "shell", "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard")
    win_state = run_adb(args.serial, "shell", "dumpsys window | grep -E 'isKeyguardShowing=true|mCurrentFocus=.*Bouncer'")
    if "isKeyguardShowing=true" in win_state or "mCurrentFocus=" in win_state:
        print(
            "ERROR: Device screen is locked (secure Keyguard/Bouncer active). "
            "Unlock the phone screen and re-run long_horizon_bench.py.",
            file=sys.stderr,
        )
        return 2

    ver = run_adb(args.serial, "shell", "dumpsys package com.gemmadive.app | grep versionName | head -n 1")
    build_display_id = run_adb(args.serial, "shell", "getprop ro.build.display.id").strip()
    android_release = run_adb(args.serial, "shell", "getprop ro.build.version.release").strip()
    default_browser_pkg = discover_browser_pkg(args.serial)
    utility_apps = discover_utility_apps(args.serial)
    if len(utility_apps) < 2:
        print("Need at least 2 utility apps on device.", file=sys.stderr)
        return 1

    app1_label, app1_pkg = utility_apps[0]
    app2_label, app2_pkg = utility_apps[1]
    app1_sub = app1_pkg.split(".")[-1]
    app2_sub = app2_pkg.split(".")[-1]

    # Reset Settings task stack cleanly before starting so Episode 1 begins from top-level Settings
    run_adb(args.serial, "shell", "am force-stop com.android.settings")

    build_markers = [m for m in [build_display_id, "Build number", "One UI version", "Kernel version"] if m]

    # Step schema: (category, command, expected_pkg_spec, ui_markers_or_none, is_build_check, wait_s)
    episodes = [
        (
            "EP1_settings_android_build_drilldown",
            [
                ("app_shuffle", "go home", "launcher", None, False, 5.0),
                ("android_build_settings", "open Settings", "settings", None, False, 6.0),
                ("android_build_settings", "scroll to bottom", "settings", ["About phone"], False, 8.0),
                ("android_build_settings", "tap About phone", "settings", ["Software information", "About phone"], False, 8.0),
                ("android_build_settings", "tap Software information", "settings", build_markers, True, 8.0),
                ("android_build_settings", "copy", "settings", None, False, 6.0),
            ],
        ),
        (
            "EP2_browser_and_multi_app_shuffle",
            [
                ("browser", "visit example.com", f"__BROWSER__|{default_browser_pkg}", None, False, 10.0),
                ("browser", "copy link", f"__BROWSER__|{default_browser_pkg}", None, False, 6.0),
                ("app_shuffle", f"open {app1_label}", f"{app1_sub}|{app1_label.lower()}", None, False, 6.0),
                ("app_shuffle", f"open {app2_label}", f"{app2_sub}|{app2_label.lower()}", None, False, 6.0),
                ("browser", "visit iana.org", f"__BROWSER__|{default_browser_pkg}", None, False, 10.0),
                ("android_build_settings", "open Wifi settings", "settings", None, False, 6.0),
            ],
        ),
        (
            "EP3_direct_build_to_browser_combo",
            [
                ("app_shuffle", "go home", "launcher", None, False, 5.0),
                ("android_build_settings", "open About phone", "settings", ["Software information", "About phone"], False, 8.0),
                ("android_build_settings", "tap Software information", "settings", build_markers, True, 8.0),
                ("browser", "visit wikipedia.org", f"__BROWSER__|{default_browser_pkg}", None, False, 10.0),
                ("browser", "scroll down", f"__BROWSER__|{default_browser_pkg}", None, False, 8.0),
            ],
        ),
        (
            "EP4_multilingual_app_browser_marathon",
            [
                ("multilingual_combo", "abrir Ajustes", "settings", None, False, 12.0),
                ("multilingual_combo", f"{app1_label} open karo", f"{app1_sub}|{app1_label.lower()}", None, False, 8.0),
                ("browser", "visit example.org", f"__BROWSER__|{default_browser_pkg}", None, False, 10.0),
                ("multilingual_combo", "सेटिंग्स खोलो", "settings", None, False, 12.0),
                ("app_shuffle", "go home", "launcher", None, False, 5.0),
            ],
        ),
        (
            "EP5_capstone_full_horizon_combo",
            [
                ("app_shuffle", f"open {app2_label}", f"{app2_sub}|{app2_label.lower()}", None, False, 6.0),
                ("android_build_settings", "open Android build", "settings", ["Software information", "About phone"], False, 8.0),
                ("android_build_settings", "tap Software information", "settings", build_markers, True, 8.0),
                ("browser", "visit example.com", f"__BROWSER__|{default_browser_pkg}", None, False, 10.0),
            ],
        ),
    ]

    all_steps = []
    episode_summaries = []

    for ep_name, steps in episodes:
        print(f"\n--- {ep_name} ({len(steps)} steps) ---")
        ep_step_records = []
        ep_task_ms_sum = 0.0
        for step_idx, (cat, cmd, exp_pkg, markers, is_build_check, wait_s) in enumerate(steps, start=1):
            rows_before = analytics_rows(args.serial)
            prev_count = len(rows_before)
            prev_last_id = rows_before[-1].get("id", -1) if rows_before else -1

            send_voice_command(args.serial, cmd)
            row = wait_for_new_row(args.serial, prev_count, prev_last_id, wait_s)
            time.sleep(0.35)
            focus_pkg = current_focus_pkg(args.serial)
            pkg_ok = matches_pkg(focus_pkg, exp_pkg)
            ui_ok = True
            if markers:
                ui_ok = check_screen_contains_any(args.serial, markers)

            state_ok = pkg_ok and ui_ok
            claimed_ok = bool(row and row.get("success"))
            false_ok = claimed_ok and not state_ok

            total_ms = float(row.get("total_ms", -1)) if row else -1.0
            if total_ms >= 0:
                ep_task_ms_sum += total_ms

            rec = {
                "episode": ep_name,
                "step_index": step_idx,
                "category": cat,
                "command": cmd,
                "expected_pkg": exp_pkg,
                "actual_focus_pkg": focus_pkg,
                "pkg_verified": pkg_ok,
                "ui_marker_verified": ui_ok,
                "is_android_build_verification": is_build_check,
                "state_verified_ok": state_ok,
                "app_claimed_ok": claimed_ok,
                "false_success": false_ok,
                "mode": row.get("mode", "timeout") if row else "timeout",
                "total_ms": total_ms,
                "ttfa_ms": float(row.get("avg_first_line_ms", 0)) if row else 0.0,
                "observe_ms": float(row.get("observe_ms", 0)) if row else 0.0,
                "encode_ms": float(row.get("encode_ms", 0)) if row else 0.0,
                "model_ms": float(row.get("model_ms", 0)) if row else 0.0,
                "action_ms": float(row.get("action_ms", 0)) if row else 0.0,
                "settle_ms": float(row.get("settle_ms", 0)) if row else 0.0,
                "parse_ms": float(row.get("parse_ms", 0)) if row else 0.0,
                "queue_wait_ms": float(row.get("queue_wait_ms", 0)) if row else 0.0,
                "engram_route_us": float(row.get("engram_route_us", 0)) if row else 0.0,
                "image_bytes": float(row.get("image_bytes", 0)) if row else 0.0,
                "tok_per_sec": float(row.get("tok_per_sec", 0.0)) if row else 0.0,
            }
            ep_step_records.append(rec)
            all_steps.append(rec)
            build_tag = " [BUILD_ID_OK]" if (is_build_check and ui_ok) else ""
            print(
                f"  [{step_idx}/{len(steps)} {cat:22s}] ok={str(state_ok):5s} "
                f"mode={rec['mode']:7s} total={int(total_ms):5d}ms focus={focus_pkg}{build_tag} cmd={cmd!r}"
            )

        ep_totals = [r["total_ms"] for r in ep_step_records if r["total_ms"] >= 0]
        ep_ok = all(r["state_verified_ok"] for r in ep_step_records)
        episode_summaries.append(
            {
                "episode": ep_name,
                "steps": len(ep_step_records),
                "episode_completed_ok": ep_ok,
                "step_success_pct": round(
                    100.0 * sum(1 for r in ep_step_records if r["state_verified_ok"]) / len(ep_step_records), 1
                ),
                "episode_cumulative_task_ms": round(ep_task_ms_sum, 1),
                "p90_step_total_ms": percentile(ep_totals, 0.90),
                "p50_step_total_ms": percentile(ep_totals, 0.50),
            }
        )

    # Return cleanly to Home screen after benchmark
    send_voice_command(args.serial, "go home")

    valid_steps = [r for r in all_steps if r["total_ms"] >= 0]
    model_steps = [r for r in valid_steps if r["ttfa_ms"] > 0]
    tok_steps = [r["tok_per_sec"] for r in valid_steps if r["tok_per_sec"] > 0]
    img_steps = [r["image_bytes"] for r in valid_steps if r["image_bytes"] > 0]
    route_steps = [r["engram_route_us"] for r in valid_steps if r["engram_route_us"] > 0]
    ep_cum_ms = [e["episode_cumulative_task_ms"] for e in episode_summaries]
    build_checks = [r for r in all_steps if r["is_android_build_verification"]]

    p90_baseline = {
        "p90_step_total_ms": percentile([r["total_ms"] for r in valid_steps], 0.90),
        "p90_episode_total_ms": percentile(ep_cum_ms, 0.90),
        "p90_ttfa_all_steps_ms": percentile([r["ttfa_ms"] for r in valid_steps], 0.90),
        "p90_ttfa_model_turns_ms": percentile([r["ttfa_ms"] for r in model_steps], 0.90),
        "p90_observe_ms": percentile([r["observe_ms"] for r in valid_steps], 0.90),
        "p90_encode_ms": percentile([r["encode_ms"] for r in valid_steps], 0.90),
        "p90_model_ms": percentile([r["model_ms"] for r in valid_steps], 0.90),
        "p90_action_ms": percentile([r["action_ms"] for r in valid_steps], 0.90),
        "p90_settle_ms": percentile([r["settle_ms"] for r in valid_steps], 0.90),
        "p90_parse_ms": percentile([r["parse_ms"] for r in valid_steps], 0.90),
        "p90_queue_wait_ms": percentile([r["queue_wait_ms"] for r in valid_steps], 0.90),
        "p90_engram_route_us": percentile(route_steps, 0.90),
        "p90_vision_image_bytes": percentile(img_steps, 0.90),
        "p90_tok_per_sec": percentile(tok_steps, 0.90),
        "p10_tail_floor_tok_per_sec": percentile(tok_steps, 0.10),
    }

    by_category = {}
    for cat in ("app_shuffle", "browser", "android_build_settings", "multilingual_combo"):
        c_rows = [r for r in valid_steps if r["category"] == cat]
        by_category[cat] = {
            "steps": len(c_rows),
            "true_success_pct": round(
                100.0 * sum(1 for r in c_rows if r["state_verified_ok"]) / len(c_rows), 1
            )
            if c_rows
            else 0.0,
            "false_success_count": sum(1 for r in c_rows if r["false_success"]),
            "total_ms": metric_stats_p90_first([r["total_ms"] for r in c_rows]),
            "observe_ms": metric_stats_p90_first([r["observe_ms"] for r in c_rows]),
            "action_ms": metric_stats_p90_first([r["action_ms"] for r in c_rows]),
            "settle_ms": metric_stats_p90_first([r["settle_ms"] for r in c_rows]),
        }

    report = {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "baseline_policy": "p90_primary_across_all_metrics",
        "version": ver,
        "android_release": android_release,
        "discovered_default_browser_pkg": default_browser_pkg,
        "discovered_utility_apps": utility_apps[:2],
        "reliability_gates": {
            "total_episodes": len(episode_summaries),
            "episodes_completed": sum(1 for e in episode_summaries if e["episode_completed_ok"]),
            "episode_completion_pct": round(
                100.0 * sum(1 for e in episode_summaries if e["episode_completed_ok"]) / len(episode_summaries), 1
            ),
            "total_steps": len(all_steps),
            "step_true_success_pct": round(
                100.0 * sum(1 for r in all_steps if r["state_verified_ok"]) / len(all_steps), 1
            ),
            "android_build_verifications": f"{sum(1 for r in build_checks if r['state_verified_ok'])}/{len(build_checks)}",
            "total_false_success": sum(1 for r in all_steps if r["false_success"]),
        },
        "p90_baseline": p90_baseline,
        "by_category_p90": by_category,
        "episodes": episode_summaries,
        "steps": all_steps,
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n================ LONG-HORIZON p90 BASELINE ================")
    print("RELIABILITY:", json.dumps(report["reliability_gates"], indent=2))
    print("P90_BASELINE:", json.dumps(report["p90_baseline"], indent=2))
    print("EPISODES:", json.dumps(report["episodes"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
