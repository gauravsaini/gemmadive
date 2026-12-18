#!/usr/bin/env python3
"""
GemmaDive 2x2 Generic & Multilingual Live Device Benchmark (Q1-Q4).

Grades every task by REAL Android window state (`mCurrentFocus`) rather than trusting
app "done" logs, measuring:
- Q1: Core apps + Core languages (English, Hinglish)
- Q2: Dynamically discovered secondary apps + Core languages (zero app hardcoding)
- Q3: Core apps + Unseen languages & scripts (Spanish, Hindi Devanagari, Arabic RTL, Japanese)
- Q4: Secondary apps + Unseen languages & scripts
- Generalization Gaps (`Q1 - Q2`, `Q1 - Q3`, `Q1 - Q4`) and False-Success Rate (target 0%).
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


def run_adb(serial: str, *args: str, timeout: int = 20) -> str:
    cmd = [ADB, "-s", serial, *args]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return (res.stdout or "").strip()


def current_focus_pkg(serial: str) -> str:
    out = run_adb(serial, "shell", "dumpsys window | grep mCurrentFocus | head -n 1")
    m = re.search(r"u0\s+([A-Za-z0-9_.]+)/", out)
    return m.group(1) if m else ""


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


def discover_secondary_apps(serial: str) -> list[tuple[str, str]]:
    """Dynamically pick installed non-chat utility apps from the device (no hardcoded assumptions)."""
    candidates = [
        ("Calculator", ["calculator"]),
        ("Clock", ["clock", "deskclock"]),
        ("Calendar", ["calendar"]),
        ("Contacts", ["contacts"]),
    ]
    pkgs = run_adb(serial, "shell", "pm list packages -3; pm list packages -s").splitlines()
    pkg_list = [p.replace("package:", "").strip() for p in pkgs if p.startswith("package:")]
    found = []
    for label, tokens in candidates:
        match = next(
            (p for p in pkg_list if any(p.lower().endswith("." + t) or f".{t}." in p.lower() for t in tokens)),
            None,
        )
        if match:
            found.append((label, match))
        if len(found) >= 2:
            break
    return found


def send_voice_command(serial: str, text: str) -> None:
    # Use shell-safe quoting for Unicode/RTL strings
    escaped = text.replace("'", "'\"'\"'")
    run_adb(
        serial,
        "shell",
        f"am start-foreground-service -n com.gemmadive.app/.VoiceService "
        f"-a com.gemmadive.app.VOICE_COMMAND --es text '{escaped}'",
    )


def wait_for_new_row(serial: str, prev_count: int, max_wait_s: float) -> dict | None:
    deadline = time.time() + max_wait_s
    while time.time() < deadline:
        rows = analytics_rows(serial)
        if len(rows) > prev_count:
            return rows[-1]
        time.sleep(0.35)
    return None


def percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", default=DEFAULT_SERIAL)
    ap.add_argument("--out", default="outputs/benchmark_generic_multilingual.json")
    args = ap.parse_args()

    ver = run_adb(args.serial, "shell", "dumpsys package com.gemmadive.app | grep versionName | head -n 1")
    secondary = discover_secondary_apps(args.serial)
    if not secondary:
        print("No secondary utility apps discovered on device.", file=sys.stderr)
        return 1

    sec_label_1, _ = secondary[0]
    sec_label_2, _ = secondary[1] if len(secondary) > 1 else secondary[0]
    sec_pkg_1 = sec_label_1.lower()
    sec_pkg_2 = sec_label_2.lower()

    # Each task: (quadrant, lang, command, expected_pkg_substring, max_wait_s)
    suite = [
        # Q1: Core Apps + Core Languages (EN / Hinglish)
        ("Q1", "en", "go home", "launcher", 4.0),
        ("Q1", "en", "open Settings", "settings", 5.0),
        ("Q1", "en", "go home", "launcher", 4.0),
        ("Q1", "hinglish", "Settings open karo", "settings", 5.0),
        ("Q1", "en", "go home", "launcher", 4.0),
        # Q2: Secondary / Held-Out Apps + Core Languages
        ("Q2", "en", f"open {sec_label_1}", sec_pkg_1, 5.0),
        ("Q2", "en", "go home", "launcher", 4.0),
        ("Q2", "hinglish", f"{sec_label_2} open karo", sec_pkg_2, 5.0),
        ("Q2", "en", "go home", "launcher", 4.0),
        # Q3: Core Apps + Unseen Languages (Spanish, Hindi Devanagari, Arabic RTL, Japanese)
        ("Q3", "es", "abrir Ajustes", "settings", 12.0),
        ("Q3", "es", "volver al inicio", "launcher", 12.0),
        ("Q3", "hi_deva", "सेटिंग्स खोलो", "settings", 12.0),
        ("Q3", "en", "go home", "launcher", 4.0),
        ("Q3", "ar_rtl", "افتح الإعدادات", "settings", 12.0),
        ("Q3", "en", "go home", "launcher", 4.0),
        ("Q3", "ja", "設定を開いて", "settings", 12.0),
        ("Q3", "en", "go home", "launcher", 4.0),
        # Q4: Secondary / Held-Out App + Unseen Languages (Spanish + Japanese)
        ("Q4", "es", f"abrir {sec_label_1}", sec_pkg_1, 12.0),
        ("Q4", "en", "go home", "launcher", 4.0),
        ("Q4", "ja", f"{sec_label_1}を開いて", sec_pkg_1, 12.0),
        ("Q4", "en", "go home", "launcher", 4.0),
    ]

    results = []
    for quad, lang, cmd, expected_sub, wait_s in suite:
        # Only score non-reset commands for Q3/Q4 when lang != 'en' on reset home steps
        is_reset_home = (quad in ("Q3", "Q4") and cmd == "go home" and lang == "en")
        before_rows = len(analytics_rows(args.serial))
        send_voice_command(args.serial, cmd)
        row = wait_for_new_row(args.serial, before_rows, wait_s)
        time.sleep(0.4)
        focus_pkg = current_focus_pkg(args.serial)

        state_ok = expected_sub.lower() in focus_pkg.lower()
        claimed_ok = bool(row and row.get("success"))
        false_success = claimed_ok and not state_ok
        rec = {
            "quadrant": quad,
            "lang": lang,
            "command": cmd,
            "expected_pkg_sub": expected_sub,
            "actual_focus_pkg": focus_pkg,
            "state_verified_ok": state_ok,
            "app_claimed_ok": claimed_ok,
            "false_success": false_success,
            "mode": row.get("mode", "timeout") if row else "timeout",
            "total_ms": row.get("total_ms", -1) if row else -1,
            "ttfa_ms": row.get("avg_first_line_ms", 0) if row else 0,
            "tok_per_sec": row.get("tok_per_sec", 0.0) if row else 0.0,
            "is_reset": is_reset_home,
        }
        if not is_reset_home:
            results.append(rec)
        print(
            f"[{quad}/{lang:7s}] ok={str(state_ok):5s} false_ok={str(false_success):5s} "
            f"mode={rec['mode']:7s} total={rec['total_ms']:5d}ms focus={focus_pkg} cmd={cmd!r}"
        )

    summary_by_q = {}
    for q in ("Q1", "Q2", "Q3", "Q4"):
        q_rows = [r for r in results if r["quadrant"] == q]
        n = len(q_rows)
        ok_n = sum(1 for r in q_rows if r["state_verified_ok"])
        false_n = sum(1 for r in q_rows if r["false_success"])
        totals = [r["total_ms"] for r in q_rows if r["total_ms"] >= 0]
        ttfas = [r["ttfa_ms"] for r in q_rows if r["ttfa_ms"] > 0]
        summary_by_q[q] = {
            "tasks": n,
            "true_success_pct": round(100.0 * ok_n / n, 1) if n else 0.0,
            "false_success_count": false_n,
            "p50_total_ms": percentile(totals, 0.50),
            "p90_total_ms": percentile(totals, 0.90),
            "p50_ttfa_ms": percentile(ttfas, 0.50),
        }

    q1 = summary_by_q["Q1"]["true_success_pct"]
    report = {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "version": ver,
        "discovered_secondary_apps": secondary,
        "quadrants": summary_by_q,
        "generalization_gaps_pct": {
            "Q1_minus_Q2_unseen_apps": round(q1 - summary_by_q["Q2"]["true_success_pct"], 1),
            "Q1_minus_Q3_unseen_langs": round(q1 - summary_by_q["Q3"]["true_success_pct"], 1),
            "Q1_minus_Q4_unseen_both": round(q1 - summary_by_q["Q4"]["true_success_pct"], 1),
        },
        "total_false_success": sum(r["false_success"] for r in results),
        "results": results,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("\n=== SUMMARY ===")
    print(json.dumps(report["quadrants"], indent=2))
    print("GAPS:", json.dumps(report["generalization_gaps_pct"]))
    print("TOTAL_FALSE_SUCCESS:", report["total_false_success"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
