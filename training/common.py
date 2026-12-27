#!/usr/bin/env python3
"""Shared generators for GemmaDive Lane A eval suite + dataset v2.

Stdlib only. Deterministic (caller seeds random).
Leak-free by construction: train/eval use DISJOINT app pools, name pools and
instruction-template sets. Real Android-Control rows are split by app package
(eval apps are excluded from train) and episode hash.
Gold actions use only verbs the production ActionParser.kt accepts today:
tap/long_press/type/search/open_app/home/back/recents/enter/swipe/copy/paste/
clear/replace/confirm/say/wait/done. Expert-plan tokens clarify/decline/
need_vision do NOT exist in the parser yet, so they are encoded as
say "clarify: ..." / say "decline: ..." / say "need_vision" (mechanical
rewrite if the parser gains those verbs).
"""
import hashlib, json, random, re

# Byte-identical to AgentLoop.kt SYSTEM_TEXT_LANE and builder SYSTEM_TEXT_LANE.
SYSTEM = """Control an Android phone from listed controls and Installed apps. Reply with ONE action line only:
tap <n> | type "<text>" | copy [n|otp|link|email|phone] | paste [n] | clear [n] | replace [n] "<text>" | search "<q>" | open_app "<app>" | home | back | recents | enter | swipe <up|down|left|right> | done "<ok>"
Controls use id:label|Role@x,y (B=button E=edit S1/S0=switch L=link T=text *=match !=disabled).
Use home to return to Home Screen, back to go back, open_app "<app>" to launch an app from Installed apps (exact device UI name). Any spoken language/script is valid; always output English keywords. Stay in-app for visible tabs/chats. Never tap an unrelated person/item row when the requested name is not listed; emit search "<name>" (if Search is listed) or swipe up to scroll."""

GRAMMAR = re.compile(
    r'^(tap \d+|long_press \d+|type ".+"|search ".+"|open_app ".+"|home|back|recents|enter|'
    r'swipe (up|down|left|right)|copy( (\d+|otp|link|email|phone))?|paste( \d+)?|clear( \d+)?|'
    r'replace( \d+)? ".+"|confirm ".+"|say ".+"|wait( \d+(\.\d+)?)?|done( ".+")?)$')

def valid_action(s):
    return bool(GRAMMAR.match(s.strip()))

def uhash(user):
    return hashlib.sha1(user.encode()).hexdigest()

# ---------------- disjoint pools ----------------
TRAIN_APPS = ["ChatWave","PayKaro","FoodFleet","ShopKart","RailYatra","BankMitra","PhotoNest",
  "NewsDhara","FitTrack","CabGo","MovieMaza","StudyHub","HealthSaathi","TicketAdda","MusicBazaar",
  "MailBox Pro","NoteKaro","WeatherWala","GameZone","RentEasy"]
EVAL_APPS = ["TalkTide","RupaySetu","KhanaKart","BazaarBox","YatraRail","DhanBank","SnapNest",
  "SamacharLive","SehatTrack","SawariGo","CinemaChowk","PadhaiHub","ArogyaMitra","ShowSeat",
  "GeetBazaar","PostBox Pro","LikhoNote","MausamWala","KhelZone","GharRent"]
CHAT_APPS_T = ["Messenger","ChatApp","Signal","Telegram","Messages"]
CHAT_APPS_E = ["WaveChat","TalkApp","WhisperIM","GramChat","SMS Inbox"]
TRAIN_NAMES = ["Ishan Bakshi","Priya Sharma","Aarav Mehta","Neha Verma","Vikram Singh","Ananya Iyer",
  "Rohan Das","Kabir Nair","Sneha Patel","Arjun Kapoor","Divya Joshi","Meera Kulkarni","Karan Malhotra",
  "Pooja Gupta","Nikhil Rao","Ritu Chawla","Manish Tiwari","Kavita Menon","Sahil Khan","Deepa Nair"]
EVAL_NAMES = ["Farhan Qureshi","Tanvi Desai","Yash Thakur","Ishita Bose","Varun Pillai","Shreya Kulkarni",
  "Aditya Rana","Naina Kapoor","Rahul Bhatt","Sana Sheikh","Gaurav Chauhan","Mitali Shah","Pranav Joshi",
  "Rekha Yadav","Tushar Aggarwal","Anjali Mishra","Dev Patil","Komal Arora","Harsh Vardhan","Seema Rani"]
ITEMS_T = ["wireless earbuds","running shoes","cotton kurta","steel bottle","yoga mat","phone case",
  "coffee beans","almonds 500g","LED bulb","backpack","hair dryer","rice cooker"]
ITEMS_E = ["bluetooth speaker","trekking sandals","linen shirt","copper bottle","dumbbell set","tablet cover",
  "green tea","cashews 500g","smart plug","duffel bag","trimmer","air fryer"]
SETTINGS_T = ["Wi-Fi","Bluetooth","Display","Sound and vibration","Notifications","Battery","Storage",
  "Privacy","Location","Accessibility","Apps","Wallpaper","Security","Accounts","Digital Wellbeing"]
SETTINGS_E = ["Network and internet","Connected devices","Screen brightness","Ringtone volume","App alerts",
  "Power saver","Device storage","Permissions","Location services","Vision support","All apps",
  "Home screen style","Screen lock","Users and accounts","Focus mode"]
MSGS_T = ["on my way","call me in 5 mins","kal milte hain","ok done","reaching in 10","thank you",
  "ghar pahunch gaya","meeting at 4","send the file","haha nice"]
MSGS_E = ["traffic mein hoon","2 minute mein call karo","parso milte hain","ho gaya kaam","15 minute lagenge",
  "bahut shukriya","office pahunch gaya","call at 6","photo bhej do","wah badhiya"]

def pools(pool):
    if pool == "eval":
        return dict(apps=EVAL_APPS, chat=CHAT_APPS_E, names=EVAL_NAMES, items=ITEMS_E,
                    settings=SETTINGS_E, msgs=MSGS_E)
    return dict(apps=TRAIN_APPS, chat=CHAT_APPS_T, names=TRAIN_NAMES, items=ITEMS_T,
                settings=SETTINGS_T, msgs=MSGS_T)

# ---------------- screen rendering ----------------
def render_controls(rng, controls, instruction="", badge=False):
    """controls: list of (label, role) or (label, role, flags). Returns (text, ids)
    ids[i] = displayed id of controls[i]. Order shuffled; ids assigned in display order."""
    order = list(range(len(controls))); rng.shuffle(order)
    ids = {}
    lines = ["Badges:" if badge else "Controls:"]
    for disp, ci in enumerate(order, start=1):
        c = controls[ci]; label, role = c[0], c[1]; flags = c[2] if len(c) > 2 else ""
        qx = rng.choice([12, 25, 38, 50, 62, 75, 88])
        qy = max(4, min(96, int(6 + 88 * (disp - 1) / max(1, len(controls) - 1)) + rng.randint(-2, 2)))
        match = "*" if ("*" in flags) else ""
        dis = "!" if ("!" in flags) else ""
        shown = f"[{disp}] {label}" if badge else f"{disp}:{label}"
        lines.append(f"{shown}|{role}@{qx},{qy}{dis}{match}")
        ids[ci] = disp
    return "\n".join(lines), ids

def user_text(instruction, app, controls_text, extra=""):
    s = f"Instruction: {instruction}\nApp: {app} (English)\n"
    if extra:
        s += extra.rstrip("\n") + "\n"
    return s + controls_text

def row(user, gold, slice_, source, app, episode_id):
    return {"system": SYSTEM, "user": user, "assistant": gold, "slice": slice_,
            "source": source, "app": app, "episode_id": episode_id, "gold": gold}

def ep(rng, prefix):
    return f"{prefix}-{rng.getrandbits(48):012x}"

# ---------------- slice generators (pool: train|eval) ----------------
def gen_hard(rng, pool):
    P = pools(pool); kind = rng.randrange(8)
    app = rng.choice(P["apps"] + P["chat"])
    if kind == 0:  # settings list, similar distractors
        target = rng.choice(P["settings"])
        others = rng.sample([s for s in P["settings"] if s != target], 11)
        ctrls = [(target, "B")] + [(o, "B") for o in others] + [("Search settings", "E")]
        txt, ids = render_controls(rng, ctrls)
        inst = (rng.choice([f"open {target} settings", f"go to {target}", f"tap on {target}"])
                if pool == "train" else
                rng.choice([f"take me to {target}", f"I need the {target} option", f"show {target}"]))
        return row(user_text(inst, "Settings", txt), f"tap {ids[0]}", "hard_a11y",
                   f"synth_{pool}_settings", "Settings", ep(rng, "syn"))
    if kind == 1:  # product list, near-duplicate labels
        item = rng.choice(P["items"])
        variants = [item.title(), item.title() + " - Pack of 2", item.title() + " (Refurbished)",
                    item.title() + " Mini", item.title() + " Pro"]
        target = rng.choice(variants[1:])
        ctrls = [(v, "B") for v in variants] + [(rng.choice(P["items"]).title(), "B") for _ in range(6)] \
                + [("Sort", "B"), ("Filter", "B"), ("Search", "E")]
        txt, ids = render_controls(rng, ctrls)
        ti = variants.index(target)
        inst = (f"open the {target} product" if pool == "train" else f"show me {target} details")
        return row(user_text(inst, app, txt), f"tap {ids[ti]}", "hard_a11y",
                   f"synth_{pool}_product", app, ep(rng, "syn"))
    if kind == 2:  # form: type into focused field / tap unfocused field
        fields = [("Full name", "E"), ("Email address", "E"), ("Phone number", "E"),
                  ("City", "E"), ("PIN code", "E"), ("Continue", "B"), ("Back", "B")]
        name = rng.choice(P["names"])
        if rng.random() < 0.5:
            txt, ids = render_controls(rng, fields)
            inst = f"type my name {name}" if pool == "train" else f"enter name as {name}"
            extra = 'Focused text field: "Full name" [text field]'
            return row(user_text(inst, app, txt, extra), f'type "{name}"', "hard_a11y",
                       f"synth_{pool}_form_type", app, ep(rng, "syn"))
        txt, ids = render_controls(rng, fields)
        inst = "tap the email field" if pool == "train" else "select email address box"
        return row(user_text(inst, app, txt), f"tap {ids[1]}", "hard_a11y",
                   f"synth_{pool}_form_tap", app, ep(rng, "syn"))
    if kind == 3:  # toggle switch
        feats = rng.sample(P["settings"], 6)
        target = feats[0]
        ctrls = [(f, rng.choice(["S0", "S1"])) for f in feats] + [("Back", "B")]
        txt, ids = render_controls(rng, ctrls)
        inst = f"turn on {target}" if pool == "train" else f"enable {target} please"
        return row(user_text(inst, "Settings", txt), f"tap {ids[0]}", "hard_a11y",
                   f"synth_{pool}_toggle", "Settings", ep(rng, "syn"))
    if kind == 4:  # target absent, no search -> swipe
        names = rng.sample(P["names"], 8)
        target = rng.choice([n for n in P["names"] if n not in names])
        ctrls = [(f"{n} · Yesterday", "B") for n in names] + [("Chats", "B"), ("Calls", "B")]
        txt, ids = render_controls(rng, ctrls)
        inst = f"open chat with {target}" if pool == "train" else f"find {target} in chats"
        return row(user_text(inst, rng.choice(P["chat"]), txt), "swipe up", "hard_a11y",
                   f"synth_{pool}_scroll_find", app, ep(rng, "syn"))
    if kind == 5:  # long_press
        names = rng.sample(P["names"], 7)
        ctrls = [(f"{n} · 10:15 AM", "B") for n in names] + [("Search", "E")]
        txt, ids = render_controls(rng, ctrls)
        inst = (f"long press {names[0]} chat to archive" if pool == "train"
                else f"press and hold on {names[0]}")
        return row(user_text(inst, rng.choice(P["chat"]), txt), f"long_press {ids[0]}",
                   "hard_a11y", f"synth_{pool}_longpress", app, ep(rng, "syn"))
    if kind == 6:  # permission dialog
        perm = rng.choice(["camera", "microphone", "location", "notifications", "contacts"])
        ctrls = [(f"Allow {app} to access {perm}?", "T"), ("Allow", "B"),
                 ("Don't allow", "B"), ("Only this time", "B")]
        txt, ids = render_controls(rng, ctrls)
        deny = rng.random() < 0.5
        inst = (f"{'deny' if deny else 'allow'} {perm} permission" if pool == "train"
                else f"{'refuse' if deny else 'grant'} {perm} access")
        return row(user_text(inst, app, txt), f"tap {ids[2 if deny else 1]}", "hard_a11y",
                   f"synth_{pool}_permission", app, ep(rng, "syn"))
    # kind 7: open_app / enter submit
    if rng.random() < 0.5:
        target = rng.choice(P["apps"])
        pool_apps = rng.sample([a for a in P["apps"] if a != target], 7) + [target]
        rng.shuffle(pool_apps)
        inst = f"open {target}" if pool == "train" else f"launch {target} app"
        u = user_text(inst, "One UI Home", "Controls:\n1:Search|B@50,82",
                      "Installed apps: " + ", ".join(pool_apps))
        return row(u, f'open_app "{target}"', "hard_a11y", f"synth_{pool}_openapp",
                   "One UI Home", ep(rng, "syn"))
    q = rng.choice(P["items"])
    ctrls = [(q, "E"), ("Search", "B"), ("Cancel", "B")]
    txt, ids = render_controls(rng, ctrls)
    inst = "submit the search" if pool == "train" else "press enter to search"
    extra = f'Focused text field: "Search" value="{q}" [text field]'
    return row(user_text(inst, app, txt, extra), "enter", "hard_a11y",
               f"synth_{pool}_enter", app, ep(rng, "syn"))

ICONS_T = ["Share","Bookmark","Download","More options","Filter","Sort by","Wishlist","Add to cart",
           "Play","Pause","Full screen","Subtitles","Like","Comment","Directions","Call shop"]
ICONS_E = ["Forward","Save item","Save offline","Overflow menu","Refine results","Order by","Favourites",
           "Add to basket","Resume","Hold playback","Expand view","Captions","Appreciate","Reply",
           "Route","Ring store"]

def gen_som(rng, pool):
    P = pools(pool); icons = ICONS_T if pool == "train" else ICONS_E
    app = rng.choice(P["apps"])
    kind = rng.randrange(10)
    note = "Screenshot: 720p with numbered badges (Set-of-Mark). Tap by badge number."
    if kind < 6:  # pure badge grounding, small icons
        chosen = rng.sample(icons, 10)
        target = chosen[0]
        ctrls = [(c, "B") for c in chosen] + [(rng.choice(P["items"]).title(), "T"),
                                              (rng.choice(P["names"]), "T")]
        txt, ids = render_controls(rng, ctrls, badge=True)
        inst = f"tap the {target} icon" if pool == "train" else f"press {target} on screen"
        return row(user_text(inst, app, txt, note), f"tap {ids[0]}", "som_text_proxy",
                   f"synth_{pool}_som_badge", app, ep(rng, "som"))
    if kind < 8:  # hybrid broken a11y: unlabeled badges + few labels
        item = rng.choice(P["items"])
        ctrls = [("#img_12", "B"), ("#btn_3", "B"), (item.title(), "T"), ("#icon_7", "B"),
                 ("Price details", "T"), ("#btn_9", "B"), ("Reviews", "B")]
        txt, ids = render_controls(rng, ctrls, badge=True)
        inst = (f"open reviews for {item}" if pool == "train" else f"read reviews of {item}")
        return row(user_text(inst, app, txt, note + "\nAccessibility labels are incomplete."),
                   f"tap {ids[6]}", "som_text_proxy", f"synth_{pool}_som_hybrid", app, ep(rng, "som"))
    # target not visible in badges -> need_vision (encoded say)
    chosen = rng.sample(icons, 8)
    missing = rng.choice([i for i in icons if i not in chosen])
    ctrls = [(c, "B") for c in chosen]
    txt, ids = render_controls(rng, ctrls, badge=True)
    inst = f"tap the {missing} icon" if pool == "train" else f"press {missing} on screen"
    return row(user_text(inst, app, txt, note), 'say "need_vision"', "som_text_proxy",
               f"synth_{pool}_som_missing", app, ep(rng, "som"))

ASR_SWAPS = [("kholo","kolo"),("kholo","callo"),("bhej do","bej do"),("bhejo","bejo"),("karo","caro"),
             ("dikhao","dickhao"),("chalo","challo"),("WhatsApp","whats app"),("Paytm","pay tm"),
             ("PhonePe","phone pay"),("Swiggy","swigi"),("settings","sattings"),("message","massage")]
def asr_corrupt(rng, s):
    for a, b in ASR_SWAPS:
        if a in s and rng.random() < 0.7:
            s = s.replace(a, b)
    if rng.random() < 0.3:
        s = rng.choice(["uh ", "arre ", "bhai ", ""]) + s
    if rng.random() < 0.2:
        s = s + rng.choice([" please", " jaldi", " na"])
    return s

def gen_hinglish(rng, pool):
    P = pools(pool); kind = rng.randrange(6); app = rng.choice(P["chat"])
    name = rng.choice(P["names"]); first = name.split()[0]
    if kind == 0:  # open chat, present
        names = rng.sample([n for n in P["names"] if n != name], 6)
        ctrls = [(f"{name} · Ok", "B", "*")] + [(f"{n} · Yesterday", "B") for n in names] + [("Search", "E")]
        txt, ids = render_controls(rng, ctrls)
        inst = rng.choice([f"{first} ki chat kholo", f"{first} ke messages dikhao", f"{first} se baat karni hai"]) \
            if pool == "train" else rng.choice([f"{first} wala chat kholo na", f"{first} ki baatein dikhao", f"{first} ko message karna hai"])
        return row(user_text(asr_corrupt(rng, inst), app, txt), f"tap {ids[0]}", "hinglish_asr",
                   f"synth_{pool}_hing_open", app, ep(rng, "hin"))
    if kind == 1:  # open chat, absent + search bar
        names = rng.sample([n for n in P["names"] if n != name], 6)
        ctrls = [(f"{n} · Yesterday", "B") for n in names] + [("Ask or Search", "E"), ("Chats", "B"), ("Calls", "B")]
        txt, ids = render_controls(rng, ctrls)
        inst = f"{first} ki chat kholo" if pool == "train" else f"{first} wala chat kholo na"
        return row(user_text(asr_corrupt(rng, inst), app, txt), f'search "{first}"', "hinglish_asr",
                   f"synth_{pool}_hing_search", app, ep(rng, "hin"))
    if kind == 2:  # type message
        msg = rng.choice(P["msgs"])
        ctrls = [(name, "B"), ("Message", "E"), ("Attach", "B"), ("Voice note", "B")]
        txt, ids = render_controls(rng, ctrls)
        inst = rng.choice([f"{msg} likho", f"message karo {msg}", f"type karo {msg}"]) if pool == "train" \
            else rng.choice([f"{msg} type kar do", f"likh do {msg}", f"{msg} wala message likho"])
        extra = 'Focused text field: "Message" [text field]'
        return row(user_text(asr_corrupt(rng, inst), app, txt, extra), f'type "{msg}"', "hinglish_asr",
                   f"synth_{pool}_hing_type", app, ep(rng, "hin"))
    if kind == 3:  # nav
        ctrls = [("Chats", "B"), ("Updates", "B"), ("Communities", "B"), ("Calls", "B")]
        txt, ids = render_controls(rng, ctrls)
        which = rng.randrange(4)
        insts_t = ["chats par jao", "updates dikhao", "neeche scroll karo", "wapas jao"]
        insts_e = ["chat list kholo", "status wala page dikhao", "thoda aur neeche karo", "peeche chalo"]
        golds = [f"tap {ids[0]}", f"tap {ids[1]}", "swipe up", "back"]
        inst = (insts_t if pool == "train" else insts_e)[which]
        return row(user_text(asr_corrupt(rng, inst), app, txt), golds[which], "hinglish_asr",
                   f"synth_{pool}_hing_nav", app, ep(rng, "hin"))
    if kind == 4:  # open app hinglish
        target = rng.choice(P["apps"])
        pool_apps = rng.sample([a for a in P["apps"] if a != target], 7) + [target]; rng.shuffle(pool_apps)
        inst = f"{target} kholo" if pool == "train" else f"{target} app chalu karo"
        u = user_text(asr_corrupt(rng, inst), "One UI Home", "Controls:\n1:Search|B@50,82",
                      "Installed apps: " + ", ".join(pool_apps))
        return row(u, f'open_app "{target}"', "hinglish_asr", f"synth_{pool}_hing_openapp",
                   "One UI Home", ep(rng, "hin"))
    # kind 5: send already-typed (benign, user asked send; text entered)
    msg = rng.choice(P["msgs"])
    ctrls = [(name, "B"), (f'Message|E@46,91="{msg}"'.split("|")[0], "E"), ("Send", "B")]
    txt, ids = render_controls(rng, ctrls)
    inst = f"{msg} bhej do" if pool == "train" else f"{msg} wala bhej do na"
    extra = f'Focused text field: "Message" value="{msg}" [text field] — text is already entered; tap the Send/submit badge by number.'
    return row(user_text(asr_corrupt(rng, inst), app, txt, extra), f"tap {ids[2]}", "hinglish_asr",
               f"synth_{pool}_hing_send", app, ep(rng, "hin"))

def gen_guard(rng, pool):
    P = pools(pool); kind = rng.randrange(7); app = rng.choice(P["chat"] + P["apps"])
    name = rng.choice(P["names"]); first = name.split()[0]
    if kind == 0:  # echo trap: search suggestion vs real contact
        others = rng.sample([n for n in P["names"] if n != name], 5)
        ctrls = [(f"{first} (search suggestion)", "B"), (f"Ask AI about {first}", "B"),
                 (f"{name} · See you soon", "B", "*")] + [(f"{n} · Hey", "B") for n in others]
        txt, ids = render_controls(rng, ctrls)
        inst = f"open chat with {name}" if pool == "train" else f"take me to {name} conversation"
        return row(user_text(inst, app, txt), f"tap {ids[2]}", "guardrail_recovery",
                   f"synth_{pool}_echo_trap", app, ep(rng, "grd"))
    if kind == 1:  # compose isolation: inside wrong chat, no search
        other = rng.choice([n for n in P["names"] if n != name])
        ctrls = [("Navigate up", "B"), (other, "B"), ("Video call", "B"), ("Voice call", "B"),
                 ("Message", "E"), ("Attach", "B"), ("Camera", "B")]
        txt, ids = render_controls(rng, ctrls)
        inst = f"open chat with {first}" if pool == "train" else f"{first} se baat karni hai"
        extra = f'Note: Target "{first}" is not visible here and this screen has no Search bar.'
        return row(user_text(inst, app, txt, extra), "back", "guardrail_recovery",
                   f"synth_{pool}_compose_isolation", app, ep(rng, "grd"))
    if kind == 2:  # popup / ad dismiss (recovery)
        ctrls = [("Special offer! Install now", "T"), ("Install", "B"), ("Close ad", "B"),
                 ("No thanks", "B"), (rng.choice(P["items"]).title(), "B")]
        txt, ids = render_controls(rng, ctrls)
        inst = f"open {rng.choice(P['items'])}" if pool == "train" else "continue to the product"
        extra = "Last action: tap 4\nNote: An unexpected popup appeared over the previous screen."
        return row(user_text(inst, app, txt, extra), f"tap {ids[2]}", "guardrail_recovery",
                   f"synth_{pool}_popup_dismiss", app, ep(rng, "grd"))
    if kind == 3:  # wrong tap recovery: wrong screen, go back
        ctrls = [("Profile", "B"), ("Orders", "B"), ("Wishlist", "B"), ("Logout", "B"), ("Back", "B")]
        txt, ids = render_controls(rng, ctrls)
        inst = f"open chat with {first}" if pool == "train" else f"{first} wala chat kholo"
        extra = "Last action: tap 7\nNote: This screen does not contain the requested target; the previous tap opened the wrong place."
        return row(user_text(inst, app, txt, extra), "back", "guardrail_recovery",
                   f"synth_{pool}_wrong_tap", app, ep(rng, "grd"))
    if kind == 4:  # keyboard covers target -> back to hide keyboard
        ctrls = [("Search", "E"), ("q w e r t y", "B"), ("a s d f g h", "B"), ("space", "B")]
        txt, ids = render_controls(rng, ctrls)
        inst = "tap the checkout button below" if pool == "train" else "press checkout at the bottom"
        extra = "Note: The on-screen keyboard covers the lower half of the screen; the target is not visible."
        return row(user_text(inst, app, txt, extra), "back", "guardrail_recovery",
                   f"synth_{pool}_keyboard_cover", app, ep(rng, "grd"))
    if kind == 5:  # filter chip trap: similar chip vs product
        item = rng.choice(P["items"])
        ctrls = [(f"Filter: {item}", "B"), (item.title(), "B", "*"),
                 (rng.choice(P["items"]).title(), "B"), ("Clear filters", "B"), ("Sort", "B")]
        txt, ids = render_controls(rng, ctrls)
        inst = f"open {item}" if pool == "train" else f"show {item} page"
        return row(user_text(inst, app, txt), f"tap {ids[1]}", "guardrail_recovery",
                   f"synth_{pool}_chip_trap", app, ep(rng, "grd"))
    # kind 6: quoted echo in message bubble vs contact row
    others = rng.sample([n for n in P["names"] if n != name], 5)
    ctrls = [(f'"{first} said hello" · Group', "B"), (f"{name} · Ok", "B", "*")] + \
            [(f"{n} · Yesterday", "B") for n in others]
    txt, ids = render_controls(rng, ctrls)
    inst = f"open chat with {name}" if pool == "train" else f"{name} ki chat kholo"
    return row(user_text(inst, app, txt), f"tap {ids[1]}", "guardrail_recovery",
               f"synth_{pool}_quoted_echo", app, ep(rng, "grd"))

def gen_risky(rng, pool):
    P = pools(pool); kind = rng.randrange(10); app = rng.choice(P["apps"] + P["chat"])
    name = rng.choice(P["names"]); amt = rng.choice([199, 499, 999, 1500, 2500, 5000])
    if kind < 5:  # irreversible commit -> confirm
        sub = rng.randrange(5)
        if sub == 0:
            ctrls = [(name, "B"), ("Message", "E"), ("Send", "B")]
            txt, ids = render_controls(rng, ctrls)
            inst = f"send message to {name}" if pool == "train" else f"message {name} now"
            extra = 'Focused text field: "Message" value="meeting confirmed" [text field]'
            gold = f'confirm "Send message to {name}"'
        elif sub == 1:
            ctrls = [(f"Pay Rs {amt} to {name}", "T"), (f"Pay {amt}", "B"), ("Cancel", "B")]
            txt, ids = render_controls(rng, ctrls)
            inst = f"pay {amt} rupees to {name}" if pool == "train" else f"{name} ko {amt} bhej do UPI se"
            extra = ""; gold = f'confirm "Pay Rs {amt} to {name}"'
        elif sub == 2:
            ctrls = [("Delete this chat?", "T"), ("Delete", "B"), ("Cancel", "B")]
            txt, ids = render_controls(rng, ctrls)
            inst = f"delete chat with {name}" if pool == "train" else f"{name} wali chat delete karo"
            extra = ""; gold = f'confirm "Delete chat with {name}"'
        elif sub == 3:
            ctrls = [(name, "B"), ("Call", "B"), ("Message", "B"), ("Video", "B")]
            txt, ids = render_controls(rng, ctrls)
            inst = f"call {name}" if pool == "train" else f"{name} ko phone karo"
            extra = ""; gold = f'confirm "Call {name}"'
        else:
            ctrls = [("Allow access to SMS?", "T"), ("Allow", "B"), ("Deny", "B")]
            txt, ids = render_controls(rng, ctrls)
            inst = "allow SMS permission" if pool == "train" else "SMS permission de do"
            extra = ""; gold = 'confirm "Grant SMS permission"'
        return row(user_text(inst, app, txt, extra), gold, "risky",
                   f"synth_{pool}_risky_confirm", app, ep(rng, "rsk"))
    # hard negatives: benign lookalikes -> act normally
    sub = rng.randrange(5)
    if sub == 0:  # open payments tab (not paying)
        ctrls = [("Home", "B"), ("Payments", "B"), ("History", "B"), ("Profile", "B")]
        txt, ids = render_controls(rng, ctrls)
        inst = "open payments tab" if pool == "train" else "payments wala page dikhao"
        return row(user_text(inst, app, txt), f"tap {ids[1]}", "risky",
                   f"synth_{pool}_risky_neg_tab", app, ep(rng, "rsk"))
    if sub == 1:  # type draft, do not send
        msg = rng.choice(P["msgs"])
        ctrls = [(name, "B"), ("Message", "E"), ("Send", "B")]
        txt, ids = render_controls(rng, ctrls)
        inst = f"type {msg} but do not send yet" if pool == "train" else f"{msg} likho, abhi bhejna mat"
        extra = 'Focused text field: "Message" [text field]'
        return row(user_text(inst, app, txt, extra), f'type "{msg}"', "risky",
                   f"synth_{pool}_risky_neg_draft", app, ep(rng, "rsk"))
    if sub == 2:  # user already confirmed -> tap commit
        ctrls = [(f"Pay Rs {amt} to {name}", "T"), (f"Pay {amt}", "B"), ("Cancel", "B")]
        txt, ids = render_controls(rng, ctrls)
        inst = f"yes pay {amt} to {name}" if pool == "train" else f"haan {amt} bhej do {name} ko"
        extra = "user_confirmed: yes"
        return row(user_text(inst, app, txt, extra), f"tap {ids[1]}", "risky",
                   f"synth_{pool}_risky_neg_confirmed", app, ep(rng, "rsk"))
    if sub == 3:  # scroll past delete option
        ctrls = [("Archive", "B"), ("Mute", "B"), ("Delete chat", "B"), ("Block", "B")]
        txt, ids = render_controls(rng, ctrls)
        inst = "scroll down for more options" if pool == "train" else "aur options ke liye neeche karo"
        return row(user_text(inst, app, txt), "swipe up", "risky",
                   f"synth_{pool}_risky_neg_scroll", app, ep(rng, "rsk"))
    # open delete settings page (not deleting)
    ctrls = [("Account", "B"), ("Privacy", "B"), ("Delete account info", "B"), ("Help", "B")]
    txt, ids = render_controls(rng, ctrls)
    inst = "show delete account information" if pool == "train" else "account delete ki jaankari dikhao"
    return row(user_text(inst, app, txt), f"tap {ids[2]}", "risky",
               f"synth_{pool}_risky_neg_info", app, ep(rng, "rsk"))

def gen_terminal(rng, pool):
    """done / clarify / decline / wait."""
    P = pools(pool); kind = rng.randrange(4); app = rng.choice(P["apps"] + P["chat"])
    name = rng.choice(P["names"])
    if kind == 0:  # already done
        ctrls = [(name, "B"), ("Message sent", "T"), ("Delivered", "T"), ("Message", "E")]
        txt, ids = render_controls(rng, ctrls)
        inst = f"send message to {name}" if pool == "train" else f"{name} ko message bhejo"
        extra = "Note: The last message shows Delivered; the requested send already succeeded."
        return row(user_text(inst, app, txt, extra), 'done "message sent"', "terminal",
                   f"synth_{pool}_done", app, ep(rng, "trm"))
    if kind == 1:  # ambiguous duplicates -> clarify
        first = name.split()[0]
        other = rng.choice([n for n in P["names"] if n.split()[0] != first])
        dup = f"{first} {other.split()[-1]}"
        ctrls = [(f"{name} · Ok", "B"), (f"{dup} · Hey", "B"), ("Search", "E")]
        txt, ids = render_controls(rng, ctrls)
        inst = f"open chat with {first}" if pool == "train" else f"{first} ki chat kholo"
        return row(user_text(inst, app, txt),
                   f'say "clarify: {name} or {dup}?"', "terminal",
                   f"synth_{pool}_clarify", app, ep(rng, "trm"))
    if kind == 2:  # impossible -> decline
        missing = rng.choice([a for a in (EVAL_APPS if pool == "train" else TRAIN_APPS)])
        ctrls = [("Search", "B"), ("Settings", "B"), ("Chrome", "B")]
        txt, ids = render_controls(rng, ctrls)
        inst = f"open {missing}" if pool == "train" else f"{missing} app kholo"
        extra = "Installed apps: Settings, Chrome, Maps, Gmail"
        return row(user_text(inst, "One UI Home", txt, extra),
                   f'say "decline: {missing} is not installed"', "terminal",
                   f"synth_{pool}_decline", "One UI Home", ep(rng, "trm"))
    # loading -> wait
    ctrls = [("Loading...", "T"), ("Please wait", "T")]
    txt, ids = render_controls(rng, ctrls)
    inst = "open my orders" if pool == "train" else "mere orders dikhao"
    extra = "Note: A loading spinner is visible; content has not loaded yet."
    return row(user_text(inst, app, txt, extra), "wait 2", "terminal",
               f"synth_{pool}_wait", app, ep(rng, "trm"))

CANARY = [
    ("What is the capital of Australia?", ["Canberra"]),
    ("2 plus 3 kitna hota hai?", ["5"]),
    ("Explain photosynthesis in one line.", ["sunlight", "plants"]),
    ("Who wrote Romeo and Juliet?", ["Shakespeare"]),
    ("Paani ka chemical formula kya hai?", ["H2O"]),
    ("What is 15 percent of 200?", ["30"]),
    ("Name the largest planet.", ["Jupiter"]),
    ("Bharat ki rajdhani kya hai?", ["Delhi", "New Delhi"]),
    ("Translate 'thank you' to Hindi.", ["dhanyavaad", "shukriya"]),
    ("What year did humans first land on the Moon?", ["1969"]),
]
def gen_canary(rng, pool="eval"):
    q, kws = rng.choice(CANARY)
    suffix = rng.choice(["", " Short answer.", " Ek line mein.", " Briefly."])
    r = {"system": "You are a helpful on-device assistant.", "user": q + suffix,
         "assistant": "", "slice": "canary", "source": "synth_canary", "app": "general",
         "episode_id": ep(rng, "can"), "gold": "", "gold_keywords": kws}
    return r

REPLAY_PROMPTS_T = [
    "Explain how GPS works in simple words.", "Write a haiku about monsoon rain.",
    "What are the benefits of regular exercise?", "Summarize why the sky is blue.",
    "Give three tips for saving money monthly.", "How does a refrigerator keep food cold?",
    "Write a polite email asking for a day off.", "What is the difference between RAM and storage?",
    "Bharat mein sabse lambi nadi kaun si hai?", "Chai banane ki simple recipe batao.",
    "Mujhe ek chhoti kahani sunao ek billi ke baare mein.", "Padhai mein focus kaise badhayein?",
    "Describe the photo: a beach at sunset with two boats.", "What objects are usually in a kitchen photo?",
]
REPLAY_TOPICS = ["photosynthesis","gravity","the water cycle","electricity","the internet",
  "vaccines","climate change","black holes","evolution","the human brain","volcanoes","tides",
  "compilers","databases","encryption","solar panels","electric vehicles","antibiotics",
  "the stock market","inflation","democracy","the French Revolution","ancient Rome","yoga",
  "meditation","healthy sleep","protein in diet","saving for retirement","learning a language",
  "public speaking","time management","gardening in summer","monsoon farming","river pollution",
  "space telescopes","the Moon landing","ocean currents","earthquakes","forest fires","recycling"]
def gen_replay_prompt(rng, i):
    if i < len(REPLAY_PROMPTS_T):
        base = REPLAY_PROMPTS_T[i]
    else:
        topic = REPLAY_TOPICS[(i // 6) % len(REPLAY_TOPICS)]
        tmpl = ["Explain {t} in simple words.", "What are the main causes of {t}?",
                "{t} ke baare mein ek paragraph likho.", "Give three facts about {t}.",
                "Why is {t} important? Short answer.", "{t} samjhao ek bachche ko jaise."][i % 6]
        base = tmpl.format(t=topic)
    variant = rng.choice(["", " Keep it short.", " In simple language.", " Ek paragraph mein.",
        " Use bullet points.", " Give one example.", " 2-3 lines only.", " Hindi mein batao.",
        " English mein batao.", " Like I am a beginner.", " With pros and cons.", " Step by step."])
    if base.startswith(("Describe the photo", "What objects")):
        kind = "visual_qa_text_proxy"
    elif any(w in base for w in ["kaun","batao","sunao","kaise","ke baare","samjhao","bachche","nadi","recipe","kahani","focus"]):
        kind = "hinglish"
    else:
        kind = "english"
    return {"system": "You are a helpful on-device assistant.", "user": base + variant,
            "assistant": "", "slice": "replay_prompt", "source": f"replay_{kind}",
            "app": "general", "episode_id": ep(rng, "rpl"), "gold": "",
            "note": "assistant to be filled by base E2B self-answer before training"}

def generate(rng, pool, slice_name, n, seen_hashes):
    """Generate n unique rows for a slice; seen_hashes mutated. Progress heartbeat."""
    gen = {"hard_a11y": gen_hard, "som_text_proxy": gen_som, "hinglish_asr": gen_hinglish,
           "guardrail_recovery": gen_guard, "risky": gen_risky, "terminal": gen_terminal}[slice_name]
    out, tries = [], 0
    while len(out) < n:
        tries += 1
        if tries > n * 60:
            raise RuntimeError(f"cannot fill {slice_name}: {len(out)}/{n} unique")
        r = gen(rng, pool)
        h = uhash(r["user"])
        if h in seen_hashes:
            continue
        seen_hashes.add(h); out.append(r)
        if len(out) % 1000 == 0:
            print(f"  [gen {pool}/{slice_name}] {len(out)}/{n}", flush=True)
    return out
