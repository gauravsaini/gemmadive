#!/usr/bin/env python3
"""Build frozen Lane A eval suite (700 prompts), leak-free vs training by construction.

Slices: 250 hard_a11y (real Android-Control unseen-app rows from shard 19 cache
if available, topped up with eval-pool synthetic), 100 hinglish_asr,
80 guardrail_recovery, 70 risky+terminal, 150 som_text_proxy, 50 canary.
Writes eval_frozen.jsonl + eval_meta.json (incl. eval app packages to exclude
from training). Deterministic seed. Stdlib only.
"""
import collections, hashlib, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

LANE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261227

def load_ac_eval(rng, want=250):
    """Real AC rows: hard-tail preference (tap/long_press/type, >=8 controls),
    at most 3 rows per app, apps recorded for train exclusion."""
    path = os.path.join(LANE, "ac_cache_eval.jsonl")
    if not os.path.exists(path):
        print("[eval] no ac_cache_eval.jsonl; hard slice = synthetic eval-pool only", flush=True)
        return [], []
    rows = [json.loads(l) for l in open(path)]
    print(f"[eval] ac cache rows={len(rows)}", flush=True)
    hard = [r for r in rows if r["assistant"].split()[0] in ("tap", "long_press", "type")
            and r.get("n_controls", 0) >= 8 and C.valid_action(r["assistant"])]
    rest = [r for r in rows if r not in hard and C.valid_action(r["assistant"])]
    rng.shuffle(hard); rng.shuffle(rest)
    picked, per_app = [], collections.Counter()
    for r in hard + rest:
        if per_app[r["pkg"]] >= 3:
            continue
        picked.append(r); per_app[r["pkg"]] += 1
        if len(picked) >= want:
            break
    out = []
    for r in picked:
        out.append({"system": r["system"], "user": r["user"], "assistant": r["assistant"],
                    "slice": "hard_a11y", "source": "android_control_shard19",
                    "app": r["pkg"], "episode_id": r["episode_id"], "gold": r["assistant"]})
    print(f"[eval] real AC hard rows={len(out)} apps={len(per_app)}", flush=True)
    return out, sorted(per_app)

def main():
    rng = random.Random(SEED)
    seen = set()
    rows = []
    ac_rows, eval_pkgs = load_ac_eval(rng)
    for r in ac_rows:
        seen.add(C.uhash(r["user"]))
    rows += ac_rows
    need_hard = 250 - len(ac_rows)
    if need_hard > 0:
        rows += C.generate(rng, "eval", "hard_a11y", need_hard, seen)
    print(f"[eval] hard_a11y done total={len(rows)}", flush=True)
    rows += C.generate(rng, "eval", "hinglish_asr", 100, seen)
    rows += C.generate(rng, "eval", "guardrail_recovery", 80, seen)
    rows += C.generate(rng, "eval", "risky", 40, seen)
    term = C.generate(rng, "eval", "terminal", 30, seen)
    for r in term:
        r["slice"] = "risky_terminal"
    for r in rows:
        if r["slice"] == "risky":
            r["slice"] = "risky_terminal"
    rows += term
    rows += C.generate(rng, "eval", "som_text_proxy", 150, seen)
    # canary: 50 unique-ish (10 questions x suffixes); allow hash reuse guard via seen
    can, tries = [], 0
    while len(can) < 50 and tries < 5000:
        tries += 1
        r = C.gen_canary(rng)
        r["user"] = r["user"] + f" (#{len(can)+1})" if C.uhash(r["user"]) in seen else r["user"]
        seen.add(C.uhash(r["user"])); can.append(r)
    rows += can
    rng.shuffle(rows)
    for i, r in enumerate(rows):
        r["id"] = f"eval-{i:04d}"
    # validate
    bad = [r for r in rows if r["slice"] != "canary" and not C.valid_action(r["gold"])]
    assert not bad, f"invalid gold: {bad[:3]}"
    counts = collections.Counter(r["slice"] for r in rows)
    srcs = collections.Counter(r["source"] for r in rows)
    with open(os.path.join(LANE, "eval_frozen.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {"seed": SEED, "total": len(rows), "slice_counts": dict(counts),
            "source_counts": dict(srcs), "eval_ac_packages_exclude_from_train": eval_pkgs,
            "user_hashes_sha1": sorted(C.uhash(r["user"]) for r in rows)}
    with open(os.path.join(LANE, "eval_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[eval] DONE total={len(rows)} slices={dict(counts)}", flush=True)
    print(f"[eval] sources={dict(srcs)}", flush=True)

if __name__ == "__main__":
    main()
