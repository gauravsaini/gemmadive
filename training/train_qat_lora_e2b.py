#!/usr/bin/env python3
"""Train rank-16 LoRA adapters on the Gemma 4 E2B text decoder for GemmaDive.

This script follows ASD-STE100 English documentation rules.
It extracts the language-model weights from google/gemma-4-E2B-it into a clean
Gemma4ForCausalLM checkpoint so zero keys are missing and vision/audio towers
are not loaded into GPU memory.
It runs 4-bit QLoRA on a free Colab T4 GPU and exports 205 per-layer LoRA delta
files (.npz) for patch_litertlm_e2b.py.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from safetensors.torch import safe_open, save_file
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoTokenizer,
    BitsAndBytesConfig,
    Gemma4Config,
    Gemma4ForCausalLM,
    get_cosine_schedule_with_warmup,
)


TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def prepare_text_only_checkpoint(model_id: str, cache_dir: str, token: str | None) -> str:
    """Remap model.language_model.* keys to model.* for Gemma4ForCausalLM."""
    out_sf = os.path.join(cache_dir, "model.safetensors")
    out_cfg = os.path.join(cache_dir, "config.json")
    if os.path.exists(out_sf) and os.path.exists(out_cfg):
        return cache_dir

    os.makedirs(cache_dir, exist_ok=True)
    full_cfg = Gemma4Config.from_pretrained(model_id, token=token)
    text_cfg = full_cfg.text_config
    text_cfg.architectures = ["Gemma4ForCausalLM"]
    text_cfg.save_pretrained(cache_dir)

    src_sf = hf_hub_download(model_id, "model.safetensors", token=token)
    tensors: dict[str, torch.Tensor] = {}
    prefix = "model.language_model."
    with safe_open(src_sf, framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith(prefix):
                new_k = "model." + k[len(prefix) :]
                tensors[new_k] = f.get_tensor(k)
            elif k == "lm_head.weight":
                tensors[k] = f.get_tensor(k)

    save_file(tensors, out_sf, metadata={"format": "pt"})
    print(f"Prepared clean text-only checkpoint ({len(tensors)} tensors) at {cache_dir}", flush=True)
    return cache_dir


class GemmaDiveActionDataset(Dataset):
    """Tokenize GemmaDive instruction-control pairs and mask prompt tokens from loss."""

    def __init__(self, jsonl_path: str, tokenizer, max_seq_len: int = 640) -> None:
        self.rows = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.rows.append(json.loads(line))
        self.tok = tokenizer
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        r = self.rows[idx]
        prefix = (
            f"<bos><|turn>system\n{r['system']}<turn|>\n"
            f"<|turn>user\n{r['user']}<turn|>\n"
            f"<|turn>model\n"
        )
        target = f"{r['assistant']}<turn|>"

        p_ids = self.tok.encode(prefix, add_special_tokens=False)
        t_ids = self.tok.encode(target, add_special_tokens=False)

        max_p = max(32, self.max_seq_len - len(t_ids))
        if len(p_ids) > max_p:
            p_ids = p_ids[:32] + p_ids[-(max_p - 32) :]

        input_ids = (p_ids + t_ids)[: self.max_seq_len]
        labels = ([-100] * len(p_ids) + t_ids)[: self.max_seq_len]

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def collate_batch(batch: list[dict[str, torch.Tensor]], pad_id: int) -> dict[str, torch.Tensor]:
    """Pad sequences in a mini-batch."""
    max_len = max(item["input_ids"].size(0) for item in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)

    for i, item in enumerate(batch):
        n = item["input_ids"].size(0)
        input_ids[i, :n] = item["input_ids"]
        attention_mask[i, :n] = 1
        labels[i, :n] = item["labels"]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def load_text_only_gemma4_e2b(
    model_id: str,
    text_cache_dir: str,
    use_4bit: bool,
    device: str,
):
    """Load Gemma4ForCausalLM with all pretrained language weights intact."""
    token = os.environ.get("HF_TOKEN")
    ckpt_dir = prepare_text_only_checkpoint(model_id, text_cache_dir, token)

    has_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if has_bf16 else torch.float16

    if use_4bit and device == "cuda":
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = Gemma4ForCausalLM.from_pretrained(
            ckpt_dir,
            attn_implementation="sdpa",
            quantization_config=bnb_cfg,
            device_map={"": 0},
            low_cpu_mem_usage=True,
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        dtype = compute_dtype if device == "cuda" else torch.bfloat16
        model = Gemma4ForCausalLM.from_pretrained(
            ckpt_dir,
            attn_implementation="sdpa",
            dtype=dtype,
            low_cpu_mem_usage=True,
        )
        if device == "cuda":
            model.to("cuda")
        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable()
        else:
            model.gradient_checkpointing_enable()

    model.config.use_cache = False
    return model


def export_lora_deltas(peft_model, out_dir: str) -> int:
    """Export float32 (lora_A, lora_B, scaling) files for all 205 decoder linears."""
    os.makedirs(out_dir, exist_ok=True)
    saved = 0
    for name, mod in peft_model.named_modules():
        if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B")):
            continue
        if "default" not in mod.lora_A:
            continue
        idx = name.find("layers.")
        if idx < 0:
            continue
        hf_key = f"model.language_model.{name[idx:]}.weight"
        a = mod.lora_A["default"].weight.detach().cpu().float().numpy()
        b = mod.lora_B["default"].weight.detach().cpu().float().numpy()
        sc = float(mod.scaling["default"]) if isinstance(mod.scaling, dict) else float(mod.scaling)
        np.savez(
            os.path.join(out_dir, f"{hf_key}.npz"),
            lora_A=a,
            lora_B=b,
            scaling=np.float32(sc),
        )
        saved += 1
    return saved


@torch.no_grad()
def evaluate_exact_match(model, val_rows: list[dict], tok, device: str, max_samples: int = 120) -> dict:
    """Measure exact action-line match and verb routing accuracy on held-out screens."""
    model.eval()
    subset = val_rows[:max_samples]
    exact = 0
    verb_ok = 0
    stop_ids = {tok.eos_token_id, 1, 106}
    stop_ids.discard(None)

    for r in subset:
        prefix = (
            f"<bos><|turn>system\n{r['system']}<turn|>\n"
            f"<|turn>user\n{r['user']}<turn|>\n"
            f"<|turn>model\n"
        )
        inp = tok(prefix, return_tensors="pt", add_special_tokens=False)
        input_ids = inp["input_ids"].to(device)
        out = model.generate(
            input_ids=input_ids,
            max_new_tokens=24,
            do_sample=False,
            eos_token_id=list(stop_ids),
            pad_token_id=tok.pad_token_id or 0,
            use_cache=True,
        )
        gen_ids = out[0, input_ids.size(1) :]
        pred = (
            tok.decode(gen_ids, skip_special_tokens=True)
            .split("<turn|>")[0]
            .strip()
            .splitlines()[0]
            .strip()
            if len(gen_ids) > 0
            else ""
        )
        gold = r["assistant"].strip()
        if pred == gold:
            exact += 1
        if pred.split()[:1] == gold.split()[:1]:
            verb_ok += 1

    model.train()
    n = max(1, len(subset))
    return {
        "samples": len(subset),
        "exact_match_pct": round(100.0 * exact / n, 2),
        "router_verb_pct": round(100.0 * verb_ok / n, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Gemma 4 E2B decoder LoRA for GemmaDive.")
    parser.add_argument("--model-id", default="google/gemma-4-E2B-it")
    parser.add_argument("--text-cache-dir", default="/content/e2b_text_only")
    parser.add_argument("--train-jsonl", default="/content/data/gemmadive_train.jsonl")
    parser.add_argument("--val-jsonl", default="/content/data/gemmadive_val.jsonl")
    parser.add_argument("--output-dir", default="/content/checkpoints/gdive_e2b_lora")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--max-seq-len", type=int, default=640)
    parser.add_argument("--save-every", type=int, default=150)
    parser.add_argument("--eval-samples", type=int, default=120)
    parser.add_argument("--no-4bit", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | GPU: {torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'}", flush=True)

    token = os.environ.get("HF_TOKEN")
    tok = AutoTokenizer.from_pretrained(args.model_id, token=token)
    if tok.pad_token_id is None:
        tok.pad_token_id = 0

    train_ds = GemmaDiveActionDataset(args.train_jsonl, tok, args.max_seq_len)
    val_rows = (
        [json.loads(line) for line in open(args.val_jsonl, encoding="utf-8") if line.strip()]
        if os.path.exists(args.val_jsonl)
        else []
    )
    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_batch(b, tok.pad_token_id),
    )

    model = load_text_only_gemma4_e2b(
        args.model_id,
        args.text_cache_dir,
        use_4bit=not args.no_4bit,
        device=device,
    )
    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=TARGET_MODULES,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    os.makedirs(args.output_dir, exist_ok=True)
    delta_dir = os.path.join(args.output_dir, "deltas_npz")

    if args.eval_samples > 0 and val_rows:
        base_metrics = evaluate_exact_match(model, val_rows, tok, device, args.eval_samples)
        print("Base validation:", json.dumps(base_metrics), flush=True)

    total_batches = len(loader)
    steps_per_epoch = max(1, math.ceil(total_batches / args.grad_accum))
    target_steps = args.max_steps if args.max_steps > 0 else max(1, int(steps_per_epoch * args.epochs))

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(5, int(0.05 * target_steps)),
        num_training_steps=target_steps,
    )

    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    step = 0
    accum_loss = 0.0
    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)

    done = False
    while not done:
        for b_idx, batch in enumerate(loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = out.loss / args.grad_accum

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            accum_loss += float(loss.detach().item())

            if (b_idx + 1) % args.grad_accum == 0 or (b_idx + 1) == total_batches:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(trainable, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                if step % 10 == 0 or step == 1 or step == target_steps:
                    dt = time.time() - t0
                    print(
                        f"step={step}/{target_steps} loss={accum_loss:.4f} "
                        f"lr={scheduler.get_last_lr()[0]:.2e} elapsed={dt:.1f}s",
                        flush=True,
                    )
                accum_loss = 0.0

                if args.save_every > 0 and step % args.save_every == 0:
                    model.save_pretrained(os.path.join(args.output_dir, f"step_{step}"))
                    export_lora_deltas(model, delta_dir)

                if step >= target_steps:
                    done = True
                    break

    model.save_pretrained(os.path.join(args.output_dir, "final_adapter"))
    n_deltas = export_lora_deltas(model, delta_dir)
    print(f"Exported {n_deltas} linear LoRA delta matrices to {delta_dir}", flush=True)

    if args.eval_samples > 0 and val_rows:
        final_metrics = evaluate_exact_match(model, val_rows, tok, device, args.eval_samples)
        print("Final validation:", json.dumps(final_metrics), flush=True)
        with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
            json.dump(final_metrics, f, indent=2)


if __name__ == "__main__":
    main()
