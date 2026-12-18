#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Minimal ADB runner shim exposing GemmaDive-like observe/perform.
Needs: adb in PATH, one device authorized. No third-party deps (uv run directly).

  uv run python android_runner_shim.py --serial $GEMMADIVE_ANDROID_SERIAL observe
  uv run python android_runner_shim.py tap 500 1200
  uv run python android_runner_shim.py type "hello" | swipe up | home | open com.google.android.calculator
"""
import argparse, subprocess, sys, xml.etree.ElementTree as ET

def adb(*args, serial=None):
    cmd = ["adb"] + (["-s", serial] if serial else []) + list(args)
    return subprocess.run(cmd, capture_output=True, check=True)

def screenshot(serial, out="/tmp/android_screen.png"):
    p = adb("exec-out", "screencap", "-p", serial=serial)
    open(out, "wb").write(p.stdout)
    return out

def dump_elements(serial, max_nodes=60):
    adb("shell", "uiautomator", "dump", "--compressed", "/sdcard/ui.xml", serial=serial)
    adb("pull", "/sdcard/ui.xml", "/tmp/ui.xml", serial=serial)
    tree = ET.parse("/tmp/ui.xml"); rows = []
    for i, n in enumerate(tree.iter("node"), 1):
        text = n.get("text") or n.get("content-desc") or ""
        cls = (n.get("class") or "").split(".")[-1]
        b = n.get("bounds", "")
        try:
            nums = b.replace("][", ",").strip("[]").split(",")
            x1, y1, x2, y2 = map(int, nums)
        except Exception: continue
        if (x2-x1) < 4 or (y2-y1) < 4 or not text: continue
        rows.append((i, cls, text[:40], (x1+x2)//2, (y1+y2)//2))
        if len(rows) >= max_nodes: break
    listing = "\n".join(f"{k} {c} \"{t}\" at {x},{y}" for k, c, t, x, y in rows)
    return listing

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--serial", default=None)
    ap.add_argument("cmd", nargs="?", default="observe"); ap.add_argument("args", nargs="*")
    a = ap.parse_args()
    if a.cmd == "observe":
        print(screenshot(a.serial)); print(dump_elements(a.serial))
    elif a.cmd == "tap": adb("shell", "input", "tap", a.args[0], a.args[1], serial=a.serial)
    elif a.cmd == "type": adb("shell", "input", "text", a.args[0].replace(" ", "%s"), serial=a.serial)
    elif a.cmd == "enter": adb("shell", "input", "keyevent", "66", serial=a.serial)
    elif a.cmd == "swipe":
        d = (a.args[0] if a.args else "up").lower()
        coords = {"up": "500 1500 500 500", "down": "500 500 500 1500",
                  "left": "800 1000 200 1000", "right": "200 1000 800 1000"}[d]
        adb("shell", "input", "swipe", *coords.split(), "300", serial=a.serial)
    elif a.cmd == "home": adb("shell", "input", "keyevent", "3", serial=a.serial)
    elif a.cmd == "open": adb("shell", "monkey", "-p", a.args[0], "-c", "android.intent.category.LAUNCHER", "1", serial=a.serial)
    else: sys.exit("unknown cmd")
    print("ok", a.cmd)

if __name__ == "__main__": main()
