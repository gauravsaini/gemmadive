#!/usr/bin/env python3
"""Batch-evaluate a .litertlm file on frozen GemmaDive eval rows via litert_lm Engine."""
import argparse, gzip, json, os, time

def load_rows(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--backend", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--max-output-tokens", type=int, default=40)
    args = ap.parse_args()

    import litert_lm
    rows = load_rows(args.rows)
    if args.limit:
        rows = rows[: args.limit]
    done = {}
    if os.path.exists(args.out):
        for l in open(args.out):
            if l.strip():
                r = json.loads(l); done[r["id"]] = r
    print(f"rows={len(rows)} already_done={len(done)} backend={args.backend}", flush=True)

    backend = litert_lm.Backend.GPU if args.backend == "gpu" else litert_lm.Backend.CPU
    t0 = time.time()
    engine = litert_lm.Engine(args.model, backend=backend, max_num_tokens=2048)
    print(f"engine loaded in {time.time()-t0:.1f}s", flush=True)
    sampler = litert_lm.SamplerConfig(top_k=1, top_p=1.0, temperature=0.0, seed=0)
    out_f = open(args.out, "a", buffering=1)
    n = 0
    for i, r in enumerate(rows):
        rid = r.get("id", i)
        if rid in done:
            continue
        t1 = time.time()
        try:
            conv = engine.create_conversation(
                system_message=r.get("system") or None,
                sampler_config=sampler,
                max_output_tokens=args.max_output_tokens,
            )
            msg = conv.send_message(r["user"], max_output_tokens=args.max_output_tokens)
            # Message -> text
            text = ""
            try:
                text = msg.contents[0].text
            except Exception:
                text = str(msg)
            conv.close()
            err = None
        except Exception as e:
            text, err = "", f"{type(e).__name__}: {e}"[:300]
        pred = text.strip().splitlines()[0].strip() if text.strip() else ""
        rec = {"id": rid, "pred": pred, "raw": text[:500], "err": err,
               "slice": r.get("slice"), "sec": round(time.time() - t1, 3)}
        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        n += 1
        if n % 25 == 0 or n == 1:
            el = time.time() - t0
            print(f"progress {len(done)+n}/{len(rows)} elapsed={el:.0f}s "
                  f"rate={n/max(el,1):.2f}/s last_pred={pred!r}", flush=True)
            with open(args.out + ".heartbeat.json", "w") as h:
                json.dump({"done": len(done) + n, "total": len(rows),
                           "elapsed": el, "ts": time.time()}, h)
    out_f.close()
    engine.close()
    print(f"EVAL_DONE new={n} total={len(rows)} elapsed={time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
