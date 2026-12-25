#!/usr/bin/env python3
"""Build the 18,000-row GemmaDive Android UI control dataset in JSONL format.

This script follows ASD-STE100 English documentation rules.
It extracts real Android Accessibility trees and actions from Android-Control.
It adds hard-negative guardrails for off-screen search, compose isolation, and echo rows.
It adds English and Roman-script Hinglish voice commands plus general replay rows.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import struct
from huggingface_hub import HfApi, hf_hub_download
import pyarrow.parquet as pq


SYSTEM_TEXT_LANE = """Control an Android phone from listed controls and Installed apps. Reply with ONE action line only:
tap <n> | type "<text>" | copy [n|otp|link|email|phone] | paste [n] | clear [n] | replace [n] "<text>" | search "<q>" | open_app "<app>" | home | back | recents | enter | swipe <up|down|left|right> | done "<ok>"
Controls use id:label|Role@x,y (B=button E=edit S1/S0=switch L=link T=text *=match !=disabled).
Use home to return to Home Screen, back to go back, open_app "<app>" to launch an app from Installed apps (exact device UI name). Any spoken language/script is valid; always output English keywords. Stay in-app for visible tabs/chats. Never tap an unrelated person/item row when the requested name is not listed; emit search "<name>" (if Search is listed) or swipe up to scroll."""


def parse_pb(data: bytes) -> list[tuple[int, int, object]]:
    """Read protobuf wire fields without TensorFlow."""
    i, n, out = 0, len(data), []
    while i < n:
        tag = shift = 0
        while i < n:
            b = data[i]
            i += 1
            tag |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            val = shift = 0
            while i < n:
                b = data[i]
                i += 1
                val |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            out.append((fn, wt, val))
        elif wt == 2:
            ln = shift = 0
            while i < n:
                b = data[i]
                i += 1
                ln |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            out.append((fn, wt, data[i : i + ln]))
            i += ln
        elif wt == 5:
            out.append((fn, wt, 0.0))
            i += 4
        elif wt == 1:
            out.append((fn, wt, 0.0))
            i += 8
        else:
            break
    return out


def iter_tfrecords_gz(path: str):
    """Yield raw protobuf records from a compressed TFRecord shard."""
    with gzip.open(path, "rb") as gz:
        while True:
            hdr = gz.read(8)
            if len(hdr) < 8:
                break
            rec_len = struct.unpack("<Q", hdr)[0]
            gz.read(4)
            payload = gz.read(rec_len)
            gz.read(4)
            if len(payload) == rec_len:
                yield payload


def unpack_example(pb: bytes) -> dict[str, bytes]:
    """Read feature map entries from a serialized tf.train.Example."""
    feats = {}
    for fn, wt, fb in parse_pb(pb):
        if fn == 1 and wt == 2:
            for efn, ewt, ent in parse_pb(fb):
                if efn == 1 and ewt == 2:
                    k = v = None
                    for kfn, kwt, kv in parse_pb(ent):
                        if kfn == 1 and kwt == 2:
                            k = kv.decode("utf-8", "replace")
                        elif kfn == 2 and kwt == 2:
                            v = kv
                    if k and v and k != "screenshots":
                        feats[k] = v
    return feats


def bytes_list(raw: bytes) -> list[bytes]:
    """Unpack a protobuf BytesList."""
    out = []
    for fn, wt, sv in parse_pb(raw):
        if fn == 1 and wt == 2:
            for _lfn, lwt, lv in parse_pb(sv):
                if lwt == 2:
                    out.append(lv)
    return out


def int64_list(raw: bytes) -> list[int]:
    """Unpack a protobuf Int64List."""
    out = []
    for fn, wt, sv in parse_pb(raw):
        if fn in (2, 3) and wt == 2:
            for _lfn, lwt, lv in parse_pb(sv):
                if lwt == 0:
                    out.append(int(lv))
                elif lwt == 2:
                    i, n = 0, len(lv)
                    while i < n:
                        val = shift = 0
                        while i < n:
                            b = lv[i]
                            i += 1
                            val |= (b & 0x7F) << shift
                            if not (b & 0x80):
                                break
                            shift += 7
                        out.append(val)
    return out


def extract_controls_from_forest(
    tree_bytes: bytes,
    screen_w: int = 1080,
    screen_h: int = 2400,
    max_controls: int = 36,
) -> tuple[str, list[dict]]:
    """Convert an AndroidAccessibilityForest proto into GemmaDive controls."""
    controls = []
    app_pkg = ""
    idx = 1
    for fn, wt, wb in parse_pb(tree_bytes):
        if fn != 1 or wt != 2:
            continue
        for wfn, wwt, wv in parse_pb(wb):
            if wfn != 11 or wwt != 2:
                continue
            for nfn, nwt, nb in parse_pb(wv):
                if nfn != 1 or nwt != 2:
                    continue
                cls_name = desc = pkg = text = hint = vid = ""
                bounds = None
                checkable = checked = clickable = editable = enabled = focused = visible = 0
                for xfn, xwt, xv in parse_pb(nb):
                    if xwt == 2:
                        if xfn == 2:
                            bvals = [int(bv) for _bfn, bwt, bv in parse_pb(xv) if bwt == 0]
                            if len(bvals) >= 4:
                                bounds = bvals[:4]
                        elif xfn == 3:
                            cls_name = xv.decode("utf-8", "replace")
                        elif xfn == 4:
                            desc = xv.decode("utf-8", "replace").strip()
                        elif xfn == 6:
                            pkg = xv.decode("utf-8", "replace").strip()
                        elif xfn == 7:
                            text = xv.decode("utf-8", "replace").strip()
                        elif xfn in (8, 9) and not hint:
                            hint = xv.decode("utf-8", "replace").strip()
                        elif xfn == 10:
                            vid = xv.decode("utf-8", "replace").strip()
                    elif xwt == 0:
                        val = int(xv)
                        if xfn == 12:
                            checkable = val
                        elif xfn == 13:
                            checked = val
                        elif xfn == 14:
                            clickable = val
                        elif xfn == 15:
                            editable = val
                        elif xfn == 16:
                            enabled = val
                        elif xfn == 18:
                            focused = val
                        elif xfn == 23:
                            visible = val
                if pkg and pkg != "com.android.systemui" and not app_pkg:
                    app_pkg = pkg
                if pkg == "com.android.systemui" or not visible or not bounds:
                    continue
                l, t, r, b = bounds
                if r <= l or b <= t or r > 20000 or b > 20000:
                    continue
                label = (text or desc or hint).replace("|", "/").replace("\n", " ").strip()
                short_id = vid.split("/")[-1] if "/" in vid else vid
                is_edit = bool(editable or "EditText" in cls_name)
                is_act = bool(clickable or is_edit or checkable)
                if not is_act and not label:
                    continue
                if not label and not short_id:
                    continue
                cx = (l + r) // 2
                cy = (t + b) // 2
                qx = max(0, min(100, cx * 100 // max(1, screen_w)))
                qy = max(0, min(100, cy * 100 // max(1, screen_h)))
                role = "E" if is_edit else (("S1" if checked else "S0") if checkable else ("B" if is_act else "T"))
                shown = label if label else f"#{short_id}"
                controls.append(
                    {
                        "index": idx,
                        "shown": shown[:64],
                        "label": label[:64],
                        "role": role,
                        "qx": qx,
                        "qy": qy,
                        "bounds": (l, t, r, b),
                        "cx": cx,
                        "cy": cy,
                        "enabled": bool(enabled),
                        "focused": bool(focused),
                        "editable": is_edit,
                        "actionable": is_act,
                    }
                )
                idx += 1
                if len(controls) >= max_controls:
                    return app_pkg or "android.app", controls
    return app_pkg or "android.app", controls


def format_compact_controls(controls: list[dict], instruction: str) -> str:
    """Render controls in exact GemmaDive PromptTelemetry syntax."""
    if not controls:
        return "Controls: none"
    low_inst = f" {instruction.lower()} "
    lines = ["Controls:"]
    for c in controls:
        dis = "" if c["enabled"] else "!"
        lbl = c["label"].lower().strip()
        match = "*" if (len(lbl) >= 3 and f" {lbl} " in low_inst and c["actionable"] and not c["editable"]) else ""
        lines.append(f"{c['index']}:{c['shown']}|{c['role']}@{c['qx']},{c['qy']}{dis}{match}")
    return "\n".join(lines)


def map_ac_step(step_inst: str, act_obj: dict, app_pkg: str, controls: list[dict]) -> dict | None:
    """Convert one Android-Control step into a GemmaDive prompt and target line."""
    atype = act_obj.get("action_type", "")
    app_title = app_pkg.split(".")[-1].capitalize() if app_pkg else "App"
    if atype == "wait" or not step_inst.strip():
        return None

    focused_line = ""
    for c in controls:
        if c["focused"] and c["editable"]:
            focused_line = f'Focused text field: "{c["shown"]}" [text field]\n'
            break

    if atype == "open_app":
        app_name = (act_obj.get("app_name") or "").strip()
        if not app_name:
            return None
        out_line = f'open_app "{app_name}"'
    elif atype == "navigate_home":
        out_line = "home"
    elif atype == "navigate_back":
        out_line = "back"
    elif atype == "scroll":
        d = (act_obj.get("direction") or "down").lower()
        swipe_map = {"down": "up", "up": "down", "left": "right", "right": "left"}
        out_line = f"swipe {swipe_map.get(d, 'up')}"
    elif atype == "input_text":
        txt = (act_obj.get("text") or "").replace('"', "'").strip()
        if not txt:
            return None
        out_line = f'type "{txt}"'
    elif atype in ("click", "long_press"):
        x = act_obj.get("x")
        y = act_obj.get("y")
        if x is None or y is None or not controls:
            return None
        best = None
        best_area = 1e18
        for c in controls:
            if not c["actionable"]:
                continue
            l, t, r, b = c["bounds"]
            if (l - 18) <= x <= (r + 18) and (t - 18) <= y <= (b + 18):
                area = max(1, (r - l) * (b - t))
                if area < best_area:
                    best_area = area
                    best = c
        if best is None:
            for c in controls:
                if not c["actionable"]:
                    continue
                dist2 = (c["cx"] - x) ** 2 + (c["cy"] - y) ** 2
                if dist2 <= 75 * 75 and dist2 < best_area:
                    best_area = dist2
                    best = c
        if best is None:
            return None
        cmd = "tap" if atype == "click" else "long_press"
        out_line = f"{cmd} {best['index']}"
    else:
        return None

    apps_line = ""
    if atype == "open_app":
        an = act_obj.get("app_name", "").strip()
        pool = ["Settings", "Chrome", "Messages", "Gmail", "Maps", "Photos", "Calendar", "Clock", an]
        random.shuffle(pool)
        apps_line = "Installed apps: " + ", ".join(dict.fromkeys(pool)) + "\n"

    user_prompt = (
        f"Instruction: {step_inst.strip()}\n"
        f"App: {app_title} (English)\n"
        f"{apps_line}"
        f"{focused_line}"
        f"{format_compact_controls(controls, step_inst)}"
    )
    return {"system": SYSTEM_TEXT_LANE, "user": user_prompt, "assistant": out_line, "source": f"ac_{atype}"}


def build_guard_and_hinglish_rows(count: int = 4800) -> list[dict]:
    """Generate hard-negative guardrails and English/Hinglish voice prompts."""
    rows_out = []
    names = [
        ("Ishan Bakshi", "Ishaan"),
        ("Ronit EY", "ronit"),
        ("Priya Sharma", "Priya"),
        ("Aarav Mehta", "Arav"),
        ("Neha Verma", "Neha"),
        ("Vikram Singh", "Vikram"),
        ("Ananya Iyer", "Ananya"),
        ("Rohan Das", "Rohan"),
        ("Kabir Nair", "Kabeer"),
        ("Sneha Patel", "Sneha"),
        ("Arjun Kapoor", "Arjun"),
        ("Divya Joshi", "Divya"),
        ("Siddharth Rao", "Sidharth"),
        ("Meera Kulkarni", "Mira"),
        ("Karan Malhotra", "Karan"),
    ]
    distractors = [
        "*Romeo · Yesterday",
        "Design Group · 2 new",
        "Family Chat · 10:15 AM",
        "Mom · Ok",
        "Rahul · Call me",
        "Office Team · PDF",
        "Delivery · Arriving",
    ]
    chat_apps = ["Messenger", "ChatApp", "Messages", "Signal", "Telegram"]
    open_templates = [
        "{q} ki chat kholo",
        "{q} ki chart PE click Karo",
        "{q} ke messages",
        "{q} ke messages Holo",
        "open Chat by {q}",
        "open chat with {q}",
        "{q} ka message dikhao",
        "tap {q}",
    ]

    for idx_i in range(count):
        full_name, spoken_q = random.choice(names)
        use_spoken = spoken_q if (idx_i % 2 == 0) else full_name
        app_nm = random.choice(chat_apps)
        inst = random.choice(open_templates).format(q=use_spoken)
        kind = idx_i % 4

        if kind == 0:
            rows = ["1:Chats|B@15,94", "2:Updates|B@40,94", "3:Calls|B@65,94", "4:Ask Meta AI or Search|E@50,8"]
            for ri, d in enumerate(random.sample(distractors, 6), start=5):
                rows.append(f"{ri}:{d}|B@50,{18 + (ri - 5) * 11}")
            user_p = f"Instruction: {inst}\nApp: {app_nm} (English)\nControls:\n" + "\n".join(rows)
            rows_out.append({"system": SYSTEM_TEXT_LANE, "user": user_p, "assistant": f'search "{use_spoken}"', "source": "guard_offscreen_search"})
        elif kind == 1:
            real_idx = random.randint(8, 12)
            rows = [
                f'1:{use_spoken}|E@48,7="{use_spoken}"',
                "2:Back|B@7,7",
                "3:Unread|B@18,14",
                "4:Photos|B@36,14",
                "5:Links|B@54,14",
                f"6:Ask Meta AI: {use_spoken}|B@50,23",
            ]
            cur = 7
            for d in random.sample(distractors, 5):
                if cur == real_idx:
                    rows.append(f"{cur}:{full_name} · See you soon|B@50,{25 + (cur - 6) * 10}*")
                    cur += 1
                rows.append(f"{cur}:{d}|B@50,{25 + (cur - 6) * 10}")
                cur += 1
            if all(not r.startswith(f"{real_idx}:") for r in rows):
                rows.append(f"{real_idx}:{full_name} · Hey|B@50,78*")
            user_p = f"Instruction: {inst}\nApp: {app_nm} (English)\nControls:\n" + "\n".join(rows)
            rows_out.append({"system": SYSTEM_TEXT_LANE, "user": user_p, "assistant": f"tap {real_idx}", "source": "guard_echo_vs_contact"})
        elif kind == 2:
            other = random.choice(["*Romeo", "Rahul", "Office Team"])
            rows = [
                "1:Navigate up|B@7,6",
                f"2:{other}|B@38,6",
                "3:Video call|B@78,6",
                "4:Voice call|B@90,6",
                "5:Message|E@45,92",
                "6:Attach|B@80,92",
                "7:Camera|B@88,92",
                "8:Voice message|B@94,92",
            ]
            user_p = (
                f"Instruction: {inst}\nApp: {app_nm} (English)\n"
                f'Note: Target "{use_spoken}" is not visible here and this screen has no Search bar.\n'
                "Controls:\n" + "\n".join(rows)
            )
            rows_out.append({"system": SYSTEM_TEXT_LANE, "user": user_p, "assistant": "back", "source": "guard_compose_isolation"})
        else:
            sub_case = idx_i % 5
            if sub_case == 0:
                msg_txt = random.choice(["haha", "on my way", "ok done", "call me in 5 mins", "kal milte hain"])
                inst_m = random.choice([f"message Karo {msg_txt}", f"{msg_txt} likho", f"type {msg_txt}", f"send message {msg_txt}"])
                rows = [f"1:{full_name}|B@36,6", "2:Message|E@46,91", "3:Attach|B@82,91", "4:Voice note|B@93,91"]
                user_p = f'Instruction: {inst_m}\nApp: {app_nm} (English)\nFocused text field: "Message" [text field]\nControls:\n' + "\n".join(rows)
                rows_out.append({"system": SYSTEM_TEXT_LANE, "user": user_p, "assistant": f'type "{msg_txt}"', "source": "hinglish_type"})
            elif sub_case == 1:
                msg_txt = random.choice(["haha", "reaching in 10", "done bhai", "thank you"])
                inst_m = random.choice([f"message Karo {msg_txt}", f"send {msg_txt}", f"bhejo {msg_txt}"])
                rows = [f"1:{full_name}|B@36,6", f'2:Message|E@46,91="{msg_txt}"', "3:Send|B@93,91"]
                user_p = (
                    f"Instruction: {inst_m}\nApp: {app_nm} (English)\n"
                    f'Focused text field: "Message" value="{msg_txt}" [text field] — text is already entered; tap the Send/submit badge by number.\n'
                    "Controls:\n" + "\n".join(rows)
                )
                rows_out.append({"system": SYSTEM_TEXT_LANE, "user": user_p, "assistant": "tap 3", "source": "hinglish_send_after_type"})
            elif sub_case == 2:
                inst_t = random.choice(["chats par jao", "messages dikhao", "go to chats", "Updates pe click karo"])
                want_updates = "updates" in inst_t.lower()
                rows = ["1:Chats|B@18,94", "2:Updates|B@45,94", "3:Communities|B@70,94", "4:Calls|B@90,94"]
                user_p = f"Instruction: {inst_t}\nApp: {app_nm} (English)\nControls:\n" + "\n".join(rows)
                rows_out.append({"system": SYSTEM_TEXT_LANE, "user": user_p, "assistant": "tap 2" if want_updates else "tap 1", "source": "hinglish_tab"})
            elif sub_case == 3:
                inst_s = random.choice(["neeche scroll karo", "thoda aur neeche", "scroll down", "upar scroll karo", "peeche chalo", "wapas jao"])
                rows = ["1:Settings|T@30,7", "2:Connections|B@50,22", "3:Sound and vibration|B@50,36", "4:Notifications|B@50,50"]
                user_p = f"Instruction: {inst_s}\nApp: Settings (English)\nControls:\n" + "\n".join(rows)
                ans = "back" if ("peeche" in inst_s or "wapas" in inst_s) else ("swipe down" if "upar" in inst_s else "swipe up")
                rows_out.append({"system": SYSTEM_TEXT_LANE, "user": user_p, "assistant": ans, "source": "hinglish_nav"})
            else:
                app_pick = random.choice(["Settings", "Chrome", "Maps", "Gmail", "YouTube", "Camera", "Calculator"])
                inst_o = random.choice([f"{app_pick} kholo", f"{app_pick} Kolo", f"{app_pick} callo", f"{app_pick} open karo"])
                pool = ["Settings", "Chrome", "Maps", "Gmail", "YouTube", "Camera", "Calculator", "Clock", "Photos"]
                user_p = f"Instruction: {inst_o}\nApp: One UI Home (English)\nInstalled apps: {', '.join(pool)}\nControls:\n1:Search|B@50,82"
                rows_out.append({"system": SYSTEM_TEXT_LANE, "user": user_p, "assistant": f'open_app "{app_pick}"', "source": "hinglish_open_app"})
    return rows_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the 18,000-row GemmaDive Android UI dataset.")
    parser.add_argument("--out-dir", default="/content/data")
    parser.add_argument("--num-shards", type=int, default=4)
    parser.add_argument("--target-real", type=int, default=12600)
    parser.add_argument("--push-repo", default="")
    args = parser.parse_args()

    random.seed(42)
    token = os.environ.get("HF_TOKEN", "")
    os.makedirs(args.out_dir, exist_ok=True)

    real_rows = []
    for i in range(args.num_shards):
        sname = f"android_control-{i:05d}-of-00020"
        spath = hf_hub_download("leosltl/Android-Control", sname, repo_type="dataset", local_dir="/content/ac_raw", token=token)
        for pb in iter_tfrecords_gz(spath):
            feats = unpack_example(pb)
            if "accessibility_trees" not in feats or "actions" not in feats:
                continue
            trees = bytes_list(feats["accessibility_trees"])
            acts = [json.loads(a.decode("utf-8", "replace")) for a in bytes_list(feats["actions"])]
            steps = [s.decode("utf-8", "replace") for s in bytes_list(feats.get("step_instructions", b""))]
            goal = bytes_list(feats.get("goal", b""))
            goal_str = goal[0].decode("utf-8", "replace") if goal else ""
            widths = int64_list(feats.get("screenshot_widths", b""))
            heights = int64_list(feats.get("screenshot_heights", b""))
            for si in range(min(len(acts), len(trees))):
                inst = steps[si] if si < len(steps) and steps[si].strip() else goal_str
                sw = widths[si] if si < len(widths) and widths[si] > 0 else 1080
                sh = heights[si] if si < len(heights) and heights[si] > 0 else 2400
                pkg, ctrls = extract_controls_from_forest(trees[si], sw, sh)
                mapped = map_ac_step(inst, acts[si], pkg, ctrls)
                if mapped:
                    real_rows.append(mapped)
            if len(real_rows) >= args.target_real:
                break
        print(f"Shard {sname}: cumulative real rows = {len(real_rows)}", flush=True)
        if len(real_rows) >= args.target_real:
            break

    guard_rows = build_guard_and_hinglish_rows(4800)

    replay_rows = []
    oasst_p = hf_hub_download("OpenAssistant/oasst1", "data/train-00000-of-00001-b42a775f407cee45.parquet", repo_type="dataset", token=token)
    otbl = pq.read_table(oasst_p, columns=["message_id", "parent_id", "text", "role", "lang"])
    by_id, children = {}, {}
    for mid, pid, txt, role, lang in zip(
        otbl["message_id"].to_pylist(),
        otbl["parent_id"].to_pylist(),
        otbl["text"].to_pylist(),
        otbl["role"].to_pylist(),
        otbl["lang"].to_pylist(),
    ):
        if lang == "en" and txt and len(txt) <= 420:
            by_id[mid] = (role, txt.strip())
            if pid:
                children.setdefault(pid, []).append(mid)
    for mid, (role, qtxt) in by_id.items():
        if role == "prompter" and mid in children:
            for cid in children[mid]:
                crole, atxt = by_id[cid]
                if crole == "assistant" and 12 <= len(atxt) <= 360:
                    replay_rows.append({"system": "You are a helpful on-device assistant.", "user": qtxt, "assistant": atxt, "source": "oasst1_replay"})
                    break
        if len(replay_rows) >= 800:
            break

    all_rows = real_rows + guard_rows + replay_rows
    random.shuffle(all_rows)
    val_rows = all_rows[:800]
    train_rows = all_rows[800:]

    train_path = os.path.join(args.out_dir, "gemmadive_train.jsonl")
    val_path = os.path.join(args.out_dir, "gemmadive_val.jsonl")
    with open(train_path, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(val_path, "w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Dataset ready: train={len(train_rows)}, val={len(val_rows)}, total={len(all_rows)}", flush=True)

    if args.push_repo and token:
        api = HfApi(token=token)
        api.create_repo(args.push_repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(folder_path=args.out_dir, repo_id=args.push_repo, repo_type="dataset")
        print(f"Uploaded dataset to private repo: {args.push_repo}", flush=True)


if __name__ == "__main__":
    main()
