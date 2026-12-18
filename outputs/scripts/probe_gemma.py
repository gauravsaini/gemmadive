#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Bench Gemma E2B (local OpenAI-compat endpoint) on GemmaDive action-line format.
Uses optional fixture screens from --fixtures.

  uv run python probe_gemma.py --base http://localhost:11434/v1 --model gemma4-e4b-it --reps 2
"""
import argparse, base64, json, pathlib, re, statistics, sys, time, urllib.request

SYSTEM = """You operate an Android phone for the user. You are given the user's instruction, a screenshot, and a numbered list of visible elements.
Reply with actions only, one per line, nothing else:
tap <number>            tap a listed element
tap_xy <x> <y>          tap a point (0-1000 space) when no listed element fits
type "<text>"           type into the focused field
swipe <up|down|left|right>
home                    go to the Home Screen
open "<app name>"       open an app
done "<few words>"      the instruction is complete
Emit every action you can decide from this screen, in order, then stop."""

ACTION_RE = re.compile(r"^\s*(tap|tap_xy|type|enter|swipe|home|open|wait|confirm|say|done)\b", re.I)

def ask(base, key, model, instruction, listing, image_b64=None, timeout=120):
    content = [{"type": "text", "text": f"Instruction: {instruction}\n\nVisible elements:\n{listing}"}]
    if image_b64:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}})
    body = {"model": model, "stream": True, "max_tokens": 800, "temperature": 0.1,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]}
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})})
    t0 = time.perf_counter(); first = first_line = None; text = ""
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"): continue
            payload = line[5:].strip()
            if payload == "[DONE]": break
            try: ev = json.loads(payload)
            except json.JSONDecodeError: continue
            for ch in ev.get("choices") or []:
                piece = (ch.get("delta") or {}).get("content") or ""
                if piece and first is None: first = (time.perf_counter()-t0)*1000
                text += piece
                if first_line is None and "\n" in text and ACTION_RE.search(text):
                    first_line = (time.perf_counter()-t0)*1000
    total = (time.perf_counter()-t0)*1000
    lines = [l for l in text.splitlines() if ACTION_RE.search(l)]
    return {"first_token_ms": first, "first_action_ms": first_line, "total_ms": total,
            "actions": lines, "raw": text[:2000]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:11434/v1")
    ap.add_argument("--model", default="gemma4-e4b-it")
    ap.add_argument("--key", default="")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--fixtures", default="fixtures")
    a = ap.parse_args()
    # Build listing from calculator fixture page_source if present
    fix = pathlib.Path(a.fixtures)
    listing = '1 Button "9" at 800,600\n2 Button "multiply" at 900,500\n3 Button "equals" at 900,700'
    img = None
    calc_jpg = fix / "calculator.jpg"
    if calc_jpg.exists():
        img = base64.b64encode(calc_jpg.read_bytes()).decode()
        print(f"using fixture image {calc_jpg} ({len(img)//1024}KB b64)")
    for i in range(a.reps):
        r = ask(a.base, a.key, a.model, "open the calculator and multiply 12 times 12", listing, img)
        print(f"rep{i+1}: first_token={r['first_token_ms']}ms first_action={r['first_action_ms']}ms total={r['total_ms']:.0f}ms")
        for l in r["actions"][:10]: print("  |", l)
        if not r["actions"]: print("  (no action lines; raw head:)", r["raw"][:300].replace("\n"," / "))

if __name__ == "__main__": main()
