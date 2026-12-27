#!/usr/bin/env python3
"""Build Dataset v2 train jsonl per expert mix (~30k incl. replay prompts).

Mix: 35% hard_a11y 10500 (real Android-Control shard-0 cache, eval apps
excluded, + synthetic train-pool), 20% som_text_proxy 6000, 16% hinglish_asr
4800, 12% guardrail_recovery 3600, 7% risky 2100, 5% terminal 1500,
5% replay prompts 1500 -> replay_prompts.jsonl (assistant filled later by
base E2B self-answers; NOT in train_v2 until filled).
train_v2.jsonl = 28,500 rows. Validates: 100% gold grammar, dedupe,
exact user-hash overlap vs eval_frozen = 0. Deterministic. Stdlib only.
Run eval_suite.py first (needs eval_meta.json for app exclusion + hashes).
"""
import collections, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

LANE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261227
MIX = [("hard_a11y", 10500), ("som_text_proxy", 6000), ("hinglish_asr", 4800),
       ("guardrail_recovery", 3600), ("risky", 2100), ("terminal", 1500)]

def load_ac_train(rng, exclude_pkgs, eval_hashes, cap=4000):
    path = os.path.join(LANE, "ac_cache_train.jsonl")
    if not os.path.exists(path):
        print("[v2] no ac_cache_train.jsonl; hard slice synthetic only", flush=True)
        return []
    rows = [json.loads(l) for l in open(path)]
    print(f"[v2] ac train cache rows={len(rows)} exclude_pkgs={len(exclude_pkgs)}", flush=True)
    # hard-tail preference, downsample trivial home/back/scroll to <=25%
    hard = [r for r in rows if r["assistant"].split()[0] in ("tap", "long_press", "type", "open_app", "search")
            and r.get("n_controls", 0) >= 6]
    trivial = [r for r in rows if r not in hard]
    rng.shuffle(hard); rng.shuffle(trivial)
    picked, seen_h, n_triv = [], set(), 0
    for r in hard + trivial:
        if r["pkg"] in exclude_pkgs:
            continue
        h = C.uhash(r["user"])
        if h in seen_h or h in eval_hashes or not C.valid_action(r["assistant"]):
            continue
        is_triv = r["assistant"].split()[0] in ("home", "back", "swipe")
        if is_triv and n_triv >= cap // 4:
            continue
        seen_h.add(h); n_triv += is_triv; picked.append(r)
        if len(picked) >= cap:
            break
    out = [{"system": r["system"], "user": r["user"], "assistant": r["assistant"],
            "slice": "hard_a11y", "source": "android_control_shard0", "app": r["pkg"],
            "episode_id": r["episode_id"], "gold": r["assistant"]} for r in picked]
    print(f"[v2] real AC train rows={len(out)} trivial={n_triv}", flush=True)
    return out

def main():
    rng = random.Random(SEED + 1)
    meta_path = os.path.join(LANE, "eval_meta.json")
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))
        eval_hashes = set(meta["user_hashes_sha1"])
        exclude_pkgs = set(meta["eval_ac_packages_exclude_from_train"])
    else:
        print("[v2] WARNING eval_meta.json missing; run eval_suite.py first", flush=True)
        eval_hashes, exclude_pkgs = set(), set()
    seen = set(eval_hashes)  # train generation can never collide with eval
    rows = []
    ac = load_ac_train(rng, exclude_pkgs, eval_hashes)
    for r in ac:
        seen.add(C.uhash(r["user"]))
    rows += ac
    for slice_name, target in MIX:
        have = sum(1 for r in rows if r["slice"] == slice_name)
        need = target - have
        print(f"[v2] {slice_name}: have={have} need_synth={need}", flush=True)
        if need > 0:
            rows += C.generate(rng, "train", slice_name, need, seen)
    rng.shuffle(rows)
    # validation
    bad = [r for r in rows if not C.valid_action(r["assistant"])]
    hashes = [C.uhash(r["user"]) for r in rows]
    overlap = len(set(hashes) & eval_hashes)
    dupes = len(hashes) - len(set(hashes))
    print(f"[v2] validate: total={len(rows)} invalid_gold={len(bad)} dupes={dupes} eval_overlap={overlap}", flush=True)
    assert not bad and dupes == 0 and overlap == 0
    with open(os.path.join(LANE, "train_v2.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # replay prompts (separate; base-model answers later)
    replay, rseen = [], set()
    i = 0
    while len(replay) < 1500:
        r = C.gen_replay_prompt(rng, i); i += 1
        if r["user"] in rseen:
            continue
        rseen.add(r["user"]); replay.append(r)
        if len(replay) % 500 == 0:
            print(f"[v2] replay prompts {len(replay)}/1500", flush=True)
    with open(os.path.join(LANE, "replay_prompts.jsonl"), "w") as f:
        for r in replay:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = collections.Counter(r["slice"] for r in rows)
    srcs = collections.Counter(r["source"] for r in rows)
    verbs = collections.Counter(r["assistant"].split()[0] for r in rows)
    stats = {"seed": SEED, "train_total": len(rows), "replay_prompts": len(replay),
             "slice_counts": dict(counts), "source_counts": dict(srcs),
             "verb_counts": dict(verbs), "invalid_gold": len(bad),
             "dupes": dupes, "eval_overlap": overlap}
    with open(os.path.join(LANE, "dataset_v2_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(f"[v2] DONE train={len(rows)} replay={len(replay)} slices={dict(counts)}", flush=True)
    print(f"[v2] verbs={dict(verbs)}", flush=True)

if __name__ == "__main__":
    main()
