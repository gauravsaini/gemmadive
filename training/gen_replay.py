#!/usr/bin/env python3
"""Generate base-model self-answers for replay prompts (HF fp16, batched)."""
import json, os, time
import torch
from transformers import AutoTokenizer, Gemma4ForCausalLM

rows = [json.loads(l) for l in open("/content/work/data/replay_prompts.jsonl")]
out_path = "/content/work/data/replay_filled.jsonl"
done = {}
if os.path.exists(out_path):
    for l in open(out_path):
        if l.strip():
            r = json.loads(l); done[r["episode_id"]] = r
print(f"replay rows={len(rows)} done={len(done)}", flush=True)
tok = AutoTokenizer.from_pretrained("google/gemma-4-E2B-it")
tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token_id = 0
model = Gemma4ForCausalLM.from_pretrained(
    "/content/e2b_text_only", attn_implementation="sdpa",
    dtype=torch.float16, low_cpu_mem_usage=True).to("cuda").eval()
print("model loaded", flush=True)
todo = [r for r in rows if r["episode_id"] not in done]
t0 = time.time()
with open(out_path, "a", buffering=1) as out:
    for i in range(0, len(todo), 32):
        batch = todo[i:i+32]
        prompts = [f"<bos><|turn>system\n{r['system']}<turn|>\n<|turn>user\n{r['user']}<turn|>\n<|turn>model\n" for r in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=64, do_sample=False,
                                 eos_token_id=[1, 106], pad_token_id=tok.pad_token_id)
        for j, r in enumerate(batch):
            ids = gen[j, enc["input_ids"].shape[1]:]
            text = tok.decode(ids, skip_special_tokens=True).split("<turn|>")[0].strip()
            if not text:
                text = "I do not know."
            r2 = dict(r); r2["assistant"] = text[:600]; r2["gold"] = text[:600]
            r2["slice"] = "replay"
            out.write(json.dumps(r2, ensure_ascii=False) + "\n")
        if (i // 32) % 5 == 0:
            print(f"replay {min(i+32,len(todo))}/{len(todo)} elapsed={time.time()-t0:.0f}s", flush=True)
print(f"REPLAY_DONE elapsed={time.time()-t0:.0f}s", flush=True)
