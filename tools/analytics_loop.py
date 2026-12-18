#!/usr/bin/env python3
"""Pull GemmaDive on-device analytics, save baselines, and compare deltas."""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass

PACKAGE = "com.gemmadive.app"
REMOTE_FILE = f"/data/user/0/{PACKAGE}/files/analytics.jsonl"


@dataclass
class TaskMetric:
    raw: dict

    @property
    def id(self) -> int:
        return int(self.raw.get("id", 0))

    @property
    def ts(self) -> float:
        return float(self.raw.get("ts", 0)) / 1000.0

    @property
    def overhead_ms(self) -> int:
        total = int(self.raw.get("total_ms", 0))
        accounted = sum(
            int(self.raw.get(key, 0))
            for key in ("model_ms", "encode_ms", "observe_ms", "action_ms", "settle_ms", "parse_ms")
        )
        return max(0, total - accounted)


def run(cmd: list[str], timeout: float = 8.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, text=True, capture_output=True, timeout=timeout, check=False)


def pick_device(requested: str | None) -> str | None:
    if requested:
        return requested
    proc = run(["adb", "devices"])
    for line in proc.stdout.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            return parts[0]
    return None


def fetch_metrics(device: str | None) -> list[TaskMetric]:
    base = ["adb"]
    if device:
        base += ["-s", device]
    cmd = base + ["shell", "run-as", PACKAGE, "cat", "files/analytics.jsonl"]
    proc = run(cmd)
    if proc.returncode != 0:
        message = (proc.stderr or proc.stdout).strip()
        if "unknown" in message.lower() or "not debuggable" in message.lower():
            return []
        raise RuntimeError(message or "adb could not read analytics.jsonl")
    out: list[TaskMetric] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            out.append(TaskMetric(json.loads(line)))
        except json.JSONDecodeError:
            continue
    return out


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * p))))
    return float(ordered[idx])


def build_baseline_snapshot(metrics: list[TaskMetric]) -> dict:
    n = len(metrics)
    if n == 0:
        return {"tasks": 0}
    totals = [float(m.raw.get("total_ms", 0)) for m in metrics]
    qwaits = [float(m.raw.get("queue_wait_ms", 0)) for m in metrics]
    observes = [float(m.raw.get("observe_ms", 0)) for m in metrics]
    encodes = [float(m.raw.get("encode_ms", 0)) for m in metrics]
    models = [float(m.raw.get("model_ms", 0)) for m in metrics]
    ttfas = [float(m.raw.get("avg_first_line_ms", 0)) for m in metrics if float(m.raw.get("avg_first_line_ms", 0)) > 0]
    actions = [float(m.raw.get("action_ms", 0)) for m in metrics]
    settles = [float(m.raw.get("settle_ms", 0)) for m in metrics]
    routes_us = [float(m.raw.get("engram_route_us", 0)) for m in metrics if float(m.raw.get("engram_route_us", 0)) > 0]
    tok_sec = [float(m.raw.get("tok_per_sec", 0)) for m in metrics if float(m.raw.get("tok_per_sec", 0)) > 0]

    inst_hits = sum(int(m.raw.get("instant_hits", 0)) for m in metrics)
    reflex_hits = sum(int(m.raw.get("engram_reflex_hits", 0)) for m in metrics)
    macro_hits = sum(int(m.raw.get("macro_reflex_hits", 0)) for m in metrics)
    spec_obs_hits = sum(int(m.raw.get("speculative_obs_hits", 0)) for m in metrics)
    text_turns = sum(int(m.raw.get("text_turns", 0)) for m in metrics)
    vision_turns = sum(int(m.raw.get("vision_turns", 0)) for m in metrics)
    img_bytes = [float(m.raw.get("image_bytes", 0)) for m in metrics if float(m.raw.get("image_bytes", 0)) > 0]
    som_dims = [
        f"{int(m.raw.get('width', 0))}x{int(m.raw.get('height', 0))}"
        for m in metrics
        if int(m.raw.get("width", 0)) > 0 and int(m.raw.get("height", 0)) > 0
    ]
    total_lane_steps = max(1, inst_hits + reflex_hits + text_turns + vision_turns)

    return {
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "tasks": n,
        "success_rate_pct": round(100.0 * sum(bool(m.raw.get("success")) for m in metrics) / n, 1),
        "p50_total_ms": round(statistics.median(totals), 1),
        "p90_total_ms": round(percentile(totals, 0.90), 1),
        "p50_queue_wait_ms": round(statistics.median(qwaits), 1),
        "p50_observe_ms": round(statistics.median(observes), 1),
        "p50_encode_ms": round(statistics.median(encodes), 1),
        "p50_model_ms": round(statistics.median(models), 1),
        "p50_ttfa_ms": round(statistics.median(ttfas), 1) if ttfas else 0.0,
        "p50_action_ms": round(statistics.median(actions), 1),
        "p50_settle_ms": round(statistics.median(settles), 1),
        "p50_engram_route_us": round(statistics.median(routes_us), 1) if routes_us else 0.0,
        "p50_tok_per_sec": round(statistics.median(tok_sec), 1) if tok_sec else 0.0,
        "p50_vision_image_bytes": round(statistics.median(img_bytes), 1) if img_bytes else 0.0,
        "som_frame_resolution": som_dims[-1] if som_dims else "0x0",
        "macro_reflex_hits": macro_hits,
        "speculative_obs_hits": spec_obs_hits,
        "lane_share_pct": {
            "instant_1ms": round(100.0 * inst_hits / total_lane_steps, 1),
            "engram_reflex": round(100.0 * reflex_hits / total_lane_steps, 1),
            "engram_text_llm": round(100.0 * text_turns / total_lane_steps, 1),
            "vision_vlm": round(100.0 * vision_turns / total_lane_steps, 1),
        },
        "stuck_events": sum(int(m.raw.get("stuck", 0)) for m in metrics),
    }


def render_baseline_diff(baseline: dict, current: dict) -> str:
    keys = [
        ("success_rate_pct", "%", True),
        ("p50_total_ms", "ms", False),
        ("p90_total_ms", "ms", False),
        ("p50_observe_ms", "ms", False),
        ("p50_encode_ms", "ms", False),
        ("p50_model_ms", "ms", False),
        ("p50_ttfa_ms", "ms", False),
        ("p50_action_ms", "ms", False),
        ("p50_settle_ms", "ms", False),
        ("p50_engram_route_us", "us", False),
        ("p50_tok_per_sec", "tok/s", True),
    ]
    lines = ["=== Baseline Comparison ==="]
    for key, unit, higher_is_better in keys:
        b = float(baseline.get(key, 0.0))
        c = float(current.get(key, 0.0))
        delta = c - b
        pct = ((delta / b) * 100.0) if abs(b) > 1e-6 else 0.0
        good = (delta >= 0) if higher_is_better else (delta <= 0)
        tag = "IMPROVED" if (good and abs(delta) > 1e-3) else ("SAME" if abs(delta) <= 1e-3 else "REGRESSED")
        lines.append(f"  {key:<22} base={b:>7.1f}{unit:<5} now={c:>7.1f}{unit:<5} delta={delta:+7.1f}{unit:<5} ({pct:+5.1f}%) [{tag}]")
    return "\n".join(lines)


def render_row(metric: TaskMetric) -> str:
    r = metric.raw
    stamp = time.strftime("%H:%M:%S", time.localtime(metric.ts)) if metric.ts else "--:--:--"
    ok = "ok" if r.get("success") else "!!"
    qwait = int(r.get("queue_wait_ms", 0))
    ttfa = int(r.get("avg_first_line_ms", 0))
    route_us = int(r.get("engram_route_us", 0))
    inst = int(r.get("instant_hits", 0))
    reflex = int(r.get("engram_reflex_hits", 0))
    txt = int(r.get("text_turns", 0))
    vis = int(r.get("vision_turns", 0))
    writes = int(r.get("engram_writes", 0))
    lane_tag = f"in={inst}/rx={reflex}/txt={txt}/vis={vis}/wr={writes}"
    return (
        f"{metric.id:>4} {stamp:>8} {str(r.get('mode', '?')):>7} {ok:>2} "
        f"total={int(r.get('total_ms', 0)):>5}ms qWait={qwait:>4}ms model={int(r.get('model_ms', 0)):>5}ms "
        f"ttfa={ttfa:>4}ms obs={int(r.get('observe_ms', 0)):>4}ms act={int(r.get('action_ms', 0)):>4}ms "
        f"settle={int(r.get('settle_ms', 0)):>4}ms route={route_us:>3}us "
        f"calls={int(r.get('model_calls', 0)):>2} [{lane_tag}] "
        f"bottleneck={r.get('bottleneck', '?')} {float(r.get('bottleneck_pct', 0)):.1f}%"
    )


def render_summary(metrics: list[TaskMetric]) -> str:
    if not metrics:
        return "No analytics yet. Run a GemmaDive task first."
    snap = build_baseline_snapshot(metrics)
    shares = snap["lane_share_pct"]
    lines = [
        f"tasks={snap['tasks']} success_rate={snap['success_rate_pct']}% stuck_events={snap['stuck_events']}",
        f"p50 total={snap['p50_total_ms']}ms (p90={snap['p90_total_ms']}ms) | "
        f"observe={snap['p50_observe_ms']}ms encode={snap['p50_encode_ms']}ms "
        f"model={snap['p50_model_ms']}ms ttfa={snap['p50_ttfa_ms']}ms "
        f"action={snap['p50_action_ms']}ms settle={snap['p50_settle_ms']}ms "
        f"route={snap['p50_engram_route_us']}us",
        f"lane share: 1ms_instant={shares['instant_1ms']}% | engram_reflex={shares['engram_reflex']}% | "
        f"text_llm={shares['engram_text_llm']}% | vision_vlm={shares['vision_vlm']}%",
        f"p50 tok/s={snap['p50_tok_per_sec']}",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="GemmaDive bottleneck & baseline analytics loop")
    parser.add_argument("--device", help="adb serial (auto-select if omitted)")
    parser.add_argument("--watch", action="store_true", help="poll for new task metrics")
    parser.add_argument("--interval", type=float, default=2.0, help="watch interval in seconds")
    parser.add_argument("--tail", type=int, default=30, help="number of recent tasks to include")
    parser.add_argument("--save-baseline", help="write aggregate baseline snapshot JSON to path")
    parser.add_argument("--compare-baseline", help="compare current metrics against saved baseline JSON")
    args = parser.parse_args()

    device = pick_device(args.device)
    if not device:
        print("No adb device available", file=sys.stderr)
        return 2

    if not args.watch:
        metrics = fetch_metrics(device)[-args.tail :]
        for metric in metrics:
            print(render_row(metric))
        print("-" * 96)
        print(render_summary(metrics))
        snap = build_baseline_snapshot(metrics)
        if args.save_baseline:
            out_path = pathlib.Path(args.save_baseline)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(snap, indent=2) + "\n")
            print(f"Saved baseline snapshot -> {out_path}")
        if args.compare_baseline:
            base_data = json.loads(pathlib.Path(args.compare_baseline).read_text())
            print(render_baseline_diff(base_data, snap))
        return 0

    seen: set[tuple[int, float]] = set()
    print(f"watching {device} every {args.interval}s (Ctrl-C to stop)")
    try:
        while True:
            metrics = fetch_metrics(device)
            fresh = [m for m in metrics if (m.id, m.ts) not in seen]
            if fresh:
                for metric in fresh:
                    print(render_row(metric))
                    seen.add((metric.id, metric.ts))
                print("-" * 96)
                print(render_summary(metrics[-args.tail :]))
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
