#!/usr/bin/env python3
"""Weight-STE LoRA trainer for GemmaDive Gemma 4 E2B (Lane B).

Based on repo/training/train_qat_lora_e2b.py (same dataset format, tokenizer
handling, exact-match eval, and deltas_npz export naming for
patch_litertlm_e2b.py), with the training forward changed to match the
on-device .litertlm weight grids:

  * INT4 (signed codes [-8, 7]): all attention linears, MLP layers 0-14.
  * INT2 (signed codes [-2, 1]): MLP layers 15-34.
  * Per-row fp32 scales, round-half-to-even (torch.round == np.rint),
    exactly as patch_litertlm_e2b.requantize_with_base_scales.
  * Forward: W_cont = W_base + scaling * B @ A, then fake-quantize W_cont
    onto the grid with a straight-through estimator (identity gradient,
    including in the clipped region).

Modes (--mode):
  plain        No fake-quant. bf16 base + LoRA wrapper by default;
               --load-4bit reproduces the existing NF4 QLoRA trainer
               (Smoke A) via PEFT/bitsandbytes. --load-4bit is plain-only.
  ste_all      STE on all 205 target linears, LoRA on all 205 (Smoke B).
  ste_int4only STE on all 205, LoRA only on the 145 INT4 linears; the 60
               INT2 MLP linears stay frozen on-grid (Smoke C). Export
               writes 145 delta files; the patcher skips missing files,
               so INT2 weights stay byte-identical.

Base weight source, in priority order:
  1. --grid-weights-dir DIR: per-tensor .npz exported by the patcher audit
     (Lane A), one file per target linear named
     "<hf_key>.npz" where hf_key is e.g.
     "model.language_model.layers.3.mlp.gate_proj.weight" (same naming as
     deltas_npz). Required arrays: codes (int8, 2D [out, in], signed codes
     in the ranges above), scales (float32, [out]), num_bits (int, 4 or 2).
     Optional scalars: input_activation_scale, output_activation_scale
     (needed only for --act-quant). With grid weights the base is the exact
     dequantized .litertlm weight (codes * scales, fp32) and delta=0 is an
     exact identity through the fake-quant.
     A missing/mismatched grid file is a hard error unless
     --allow-grid-fallback is given (then that tensor falls back to derived
     scales and is counted in train_config.json / heartbeat.json).
  2. Fallback (no grid dir): base is the HF bf16 weight from
     google/gemma-4-E2B-it and per-row scales are derived as
     max_abs_row / 7 (INT4) or max_abs_row / 1 (INT2). WARNING: this grid
     is NOT the .litertlm grid. The shipped scales are QAT-learned (they
     clip outliers and are generally smaller); derived scales are
     outlier-driven and coarser, the base weight itself moves when
     fake-quantized at delta=0, and for INT2 the -2 code is unreachable
     from the base alone (max_abs maps to +/-1). Use only for pipeline
     smoke tests when no grid export exists yet; do not compare its
     HF-to-.litertlm gap against the Step 2 gate.

Non-target weights (embeddings, per-layer embeddings, norms, per-layer
projections, lm_head) always come from the HF bf16 checkpoint, so even with
grid weights only the 205 decoder linears are device-exact. See
laneB_report.md for the qat-mobile checkpoint discussion.

Optional --act-quant: static INT8 activation fake-quant (clamp [-128, 127],
STE) on each target linear's input and output, using the per-tensor
input/output activation scales from the grid .npz. Default OFF: expert
Step 1 decides from S25 Ultra agreement whether LiteRT-LM Android uses
static INT8 activations (wNa8o8 suggests it does). Requires grid weights
with activation scales; hard-errors otherwise rather than guessing scales.

Vision rows are NOT implemented. Rows are text rows
{system, user, assistant}; Set-of-Mark text-proxy rows (badge list in the
user text, e.g. "3:icon|B@50,50", target "tap 3") train as plain text.
A row carrying an image/image_path/pixel_values/vision_embedding field
raises unless --drop-image-rows is given (skip + count). Silently training
on the text half of a vision row would teach the decoder to ignore images.
The interface a vision lane needs is documented in laneB_report.md.

Progress prints every 10 optimizer steps plus heartbeat.json in the output
dir (updated on the same cadence and at start/finish).

Only numpy + torch are imported at module level so test_ste.py runs on a
bare CPU box; transformers/peft/bitsandbytes load lazily inside main paths.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
MLP_MODULES = {"gate_proj", "up_proj", "down_proj"}
INT2_MLP_FIRST_LAYER = 15
CODE_RANGE = {4: (-8, 7), 2: (-2, 1)}
IMAGE_KEYS = ("image", "image_path", "images", "pixel_values", "vision_embedding")
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")


# --------------------------------------------------------------------------
# Quantization primitives (must mirror patch_litertlm_e2b.py exactly)
# --------------------------------------------------------------------------

def bit_width_for(layer_idx: int, module_suffix: str) -> int:
    """INT2 only for MLP projections in layers >= 15; INT4 otherwise."""
    leaf = module_suffix.rsplit(".", 1)[-1]
    if leaf in MLP_MODULES and layer_idx >= INT2_MLP_FIRST_LAYER:
        return 2
    return 4


def parse_layer_module(module_name: str) -> tuple[int, str] | None:
    """'model.layers.3.mlp.gate_proj' -> (3, 'mlp.gate_proj'); None if no match."""
    m = _LAYER_RE.search(module_name)
    if m is None:
        return None
    return int(m.group(1)), m.group(2)


def hf_key_for(module_name: str) -> str:
    """Module name -> patcher/delta key, e.g.
    model.language_model.layers.3.mlp.gate_proj.weight"""
    parsed = parse_layer_module(module_name)
    if parsed is None:
        raise ValueError(f"Cannot derive HF key from module name: {module_name}")
    layer_idx, suffix = parsed
    return f"model.language_model.layers.{layer_idx}.{suffix}.weight"


def derive_scales(weight: torch.Tensor, num_bits: int) -> torch.Tensor:
    """Fallback per-row scales: max_abs/7 (INT4) or max_abs/1 (INT2), fp32.

    NOT the .litertlm QAT scales; see module docstring.
    """
    divisor = 7.0 if num_bits == 4 else 1.0
    max_abs = weight.detach().float().abs().amax(dim=1)
    scales = max_abs / divisor
    return torch.where(scales > 0, scales, torch.ones_like(scales))


def quantize_codes(weight: torch.Tensor, scales: torch.Tensor, num_bits: int) -> torch.Tensor:
    """Round-half-to-even onto per-row grid, clip to signed code range.

    Mirrors patcher: np.rint(adapted * (1/max(scale,1e-12))) then clip.
    torch.round is round-half-to-even, same as np.rint.
    """
    lo, hi = CODE_RANGE[num_bits]
    inv = 1.0 / scales.float().clamp(min=1e-12)
    codes = torch.round(weight.float() * inv[:, None])
    return codes.clamp(lo, hi)


def fake_quant_weight(weight: torch.Tensor, scales: torch.Tensor, num_bits: int) -> torch.Tensor:
    """Dequantized grid values (fp32): codes * per-row scales."""
    codes = quantize_codes(weight, scales, num_bits)
    return codes * scales.float()[:, None]


def fake_quant_ste(weight: torch.Tensor, scales: torch.Tensor, num_bits: int) -> torch.Tensor:
    """Fake-quant forward, identity (straight-through) gradient."""
    w_q = fake_quant_weight(weight, scales, num_bits)
    # w_q + (w - w.detach()): forward is exactly w_q (no cancellation when
    # the delta is large), gradient is identity.
    return w_q + (weight - weight.detach())


def fake_quant_act_ste(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Static INT8 activation fake-quant with STE: clamp(round(x/s),-128,127)*s."""
    if scale is None or not (scale > 0):
        raise ValueError(f"Activation scale must be positive, got {scale}")
    x_q = torch.clamp(torch.round(x.float() / scale), -128, 127) * scale
    return (x_q + (x.float() - x.float().detach())).to(x.dtype)


def load_grid_npz(path: str) -> dict:
    """Load one Lane A grid export. Canonical keys: codes, scales, num_bits.

    Aliases weight_codes / weight_scale / scale are accepted so an audit
    export with slightly different naming still loads; shapes and ranges
    are validated by the caller against the live linear.
    """
    z = np.load(path)
    keys = set(z.files)

    def pick(*names):
        for n in names:
            if n in keys:
                return z[n]
        return None

    codes = pick("codes", "weight_codes")
    scales = pick("scales", "weight_scale", "scale")
    num_bits = pick("num_bits", "bits")
    if codes is None or scales is None or num_bits is None:
        raise ValueError(
            f"Grid file {path} must contain codes, scales, num_bits; found {sorted(keys)}"
        )
    out = {
        "codes": np.asarray(codes).astype(np.int8),
        "scales": np.asarray(scales).astype(np.float32).reshape(-1),
        "num_bits": int(np.asarray(num_bits).reshape(-1)[0]),
    }
    for opt in ("input_activation_scale", "output_activation_scale"):
        v = pick(opt)
        out[opt] = float(np.asarray(v).reshape(-1)[0]) if v is not None else None
    return out


# --------------------------------------------------------------------------
# STE LoRA linear
# --------------------------------------------------------------------------

class STELinear(nn.Module):
    """Frozen base linear + optional LoRA delta + optional weight-STE.

    Base storage: exact grid codes (int8 buffer) + fp32 per-row scales when
    grid weights are supplied, else the bf16 HF weight as a buffer. LoRA
    A/B are fp32 parameters with PEFT shapes: A [r, in], B [out, r],
    delta = scaling * B @ A, scaling = alpha / r. A is kaiming-uniform,
    B is zero, so training starts at delta = 0 exactly.

    Eval-mode effective weights are cached (bf16) so generate() does not
    re-materialize the fake-quantized matrix for every token; the cache is
    dropped when the module returns to train mode.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        num_bits: int,
        ste: bool,
        trainable_lora: bool,
        rank: int = 16,
        alpha: int = 32,
        act_quant: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_bits = num_bits
        self.ste = ste
        self.act_quant = act_quant
        self.scaling = alpha / rank if rank > 0 else 0.0
        self.input_act_scale: float | None = None
        self.output_act_scale: float | None = None
        self.grid_source = "derived"  # or "grid"; set by from_linear

        self.register_buffer("base_codes", None, persistent=False)
        self.register_buffer("base_weight", None, persistent=False)
        self.register_buffer("base_fp16", None, persistent=False)
        self.register_buffer("scales", torch.ones(out_features), persistent=False)
        self.register_buffer("bias", None, persistent=False)
        self._eval_cache: torch.Tensor | None = None

        if trainable_lora:
            a = nn.Parameter(torch.empty(rank, in_features))
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            b = nn.Parameter(torch.zeros(out_features, rank))
            self.register_parameter("lora_A", a)
            self.register_parameter("lora_B", b)
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        num_bits: int,
        ste: bool,
        trainable_lora: bool,
        rank: int,
        alpha: int,
        act_quant: bool = False,
        grid: dict | None = None,
    ) -> "STELinear":
        out_f, in_f = linear.weight.shape
        mod = cls(
            in_f, out_f, num_bits=num_bits, ste=ste,
            trainable_lora=trainable_lora, rank=rank, alpha=alpha,
            act_quant=act_quant,
        )
        device = linear.weight.device
        if grid is not None:
            codes = torch.from_numpy(np.ascontiguousarray(grid["codes"]))
            scales = torch.from_numpy(np.ascontiguousarray(grid["scales"]))
            if tuple(codes.shape) != (out_f, in_f):
                raise ValueError(
                    f"Grid codes shape {tuple(codes.shape)} != linear weight {(out_f, in_f)}"
                )
            if tuple(scales.shape) != (out_f,):
                raise ValueError(f"Grid scales shape {tuple(scales.shape)} != ({out_f},)")
            if grid["num_bits"] != num_bits:
                raise ValueError(
                    f"Grid num_bits {grid['num_bits']} != expected {num_bits} "
                    "for this layer/module (audit mapping error?)"
                )
            lo, hi = CODE_RANGE[num_bits]
            if int(codes.min()) < lo or int(codes.max()) > hi:
                raise ValueError(
                    f"Grid codes out of range [{lo},{hi}]: "
                    f"min={int(codes.min())} max={int(codes.max())}"
                )
            mod.base_codes = codes.to(device)
            mod.base_fp16 = (codes.float() * scales.float()[:, None]).half().to(device)
            mod.scales = scales.to(device)
            mod.grid_source = "grid"
            mod.input_act_scale = grid.get("input_activation_scale")
            mod.output_act_scale = grid.get("output_activation_scale")
        else:
            mod.base_weight = linear.weight.detach().clone()
            mod.scales = derive_scales(linear.weight, num_bits).to(device)
            mod.grid_source = "derived"
        if linear.bias is not None:
            mod.bias = linear.bias.detach().clone()
        if act_quant and (mod.input_act_scale is None or mod.output_act_scale is None):
            raise ValueError(
                "--act-quant needs input_activation_scale and "
                "output_activation_scale in every grid .npz; refusing to guess."
            )
        return mod.to(device)

    def _base_fp32(self) -> torch.Tensor:
        if self.base_codes is not None:
            return self.base_codes.float() * self.scales.float()[:, None]
        return self.base_weight.float()

    def continuous_weight(self) -> torch.Tensor:
        """W_base + scaling * B @ A in fp32 (pre fake-quant)."""
        w = self._base_fp32()
        if self.lora_A is not None:
            w = w + self.scaling * (self.lora_B @ self.lora_A)
        return w

    def effective_weight(self) -> torch.Tensor:
        """Weight used in forward. Grid+STE path runs in fp16 (T4 speed);
        patcher requantizes exact fp32 at export, ties may differ by <1 code
        on a negligible fraction. Flip stats still use exact fp32 path."""
        if self.base_fp16 is not None and self.lora_A is None:
            return self.base_fp16
        if self.ste and self.base_fp16 is not None:
            w = self.base_fp16
            if self.lora_A is not None:
                delta = (self.scaling * (self.lora_B @ self.lora_A)).half()
                w = w + delta
            scales_h = self.scales.half()[:, None]
            lo, hi = CODE_RANGE[self.num_bits]
            codes = torch.round(w / scales_h).clamp(lo, hi)
            w_q = codes * scales_h
            return w_q + (w - w.detach())
        w = self.continuous_weight()
        if self.ste:
            w = fake_quant_ste(w, self.scales, self.num_bits)
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.ste and self.base_fp16 is not None:
            # Fast LoRA forward on exact dequantized grid base: no merged
            # weight materialization. Gradient equals STE identity gradient;
            # forward differs only by grid snapping of the delta.
            y = F.linear(x, self.base_fp16.to(x.dtype),
                         self.bias.to(x.dtype) if self.bias is not None else None)
            if self.lora_A is not None:
                y = y + self.scaling * F.linear(
                    F.linear(x, self.lora_A.to(x.dtype)),
                    self.lora_B.to(x.dtype))
            return y
        if not self.training and self._eval_cache is not None:
            w = self._eval_cache
        else:
            w = self.effective_weight().to(x.dtype)
            if not self.training:
                self._eval_cache = w.detach()
        x_in = x
        if self.act_quant:
            x_in = fake_quant_act_ste(x, self.input_act_scale)
        y = F.linear(x_in, w, self.bias.to(x.dtype) if self.bias is not None else None)
        if self.act_quant:
            y = fake_quant_act_ste(y, self.output_act_scale)
        return y

    def train(self, mode: bool = True) -> "STELinear":
        if mode:
            self._eval_cache = None
        return super().train(mode)

    @torch.no_grad()
    def code_flip_stats(self) -> tuple[int, int, int]:
        """(changed, total, num_bits): codes(base+delta) vs codes(base)."""
        base = self._base_fp32()
        if self.base_codes is not None:
            base_codes = self.base_codes.float()
        else:
            base_codes = quantize_codes(base, self.scales, self.num_bits)
        new_codes = quantize_codes(self.continuous_weight(), self.scales, self.num_bits)
        changed = int((new_codes != base_codes).sum().item())
        return changed, int(base_codes.numel()), self.num_bits

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features} out={self.out_features} bits={self.num_bits} "
            f"ste={self.ste} lora={'yes' if self.lora_A is not None else 'no'} "
            f"grid={self.grid_source} act_quant={self.act_quant}"
        )


def replace_target_linears(
    model: nn.Module,
    *,
    mode: str,
    rank: int,
    alpha: int,
    grid_weights_dir: str | None = None,
    allow_grid_fallback: bool = False,
    act_quant: bool = False,
) -> dict:
    """Freeze the model and swap target nn.Linears for STELinear wrappers.

    Returns counts: total / lora / ste / int4 / int2 / grid / derived.
    For E2B expect total=205 (35 layers; k/v only in the 15 non-KV-shared
    layers), int4=145, int2=60.
    """
    for p in model.parameters():
        p.requires_grad = False

    targets: list[tuple[str, nn.Linear]] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        parsed = parse_layer_module(name)
        if parsed is None:
            continue
        leaf = parsed[1].rsplit(".", 1)[-1]
        if leaf in TARGET_MODULES:
            targets.append((name, mod))
    if not targets:
        raise RuntimeError("No target linears found; check model architecture/names.")

    stats = {"total": 0, "lora": 0, "ste": 0, "int4": 0, "int2": 0,
             "grid": 0, "derived": 0}
    for name, linear in targets:
        layer_idx, suffix = parse_layer_module(name)
        bits = bit_width_for(layer_idx, suffix)
        if mode == "plain":
            ste, trainable = False, True
        elif mode == "plain_int4only":
            ste, trainable = False, bits == 4
        elif mode == "ste_all":
            ste, trainable = True, True
        elif mode == "ste_int4only":
            # INT2 frozen on-grid: base_fp16 is already the exact grid weight,
            # no fake-quant needed (delta=0 identity), skip STE cost there.
            ste, trainable = bits == 4, bits == 4
        else:
            raise ValueError(f"Unknown mode: {mode}")

        grid = None
        if grid_weights_dir:
            grid_path = os.path.join(grid_weights_dir, f"{hf_key_for(name)}.npz")
            if os.path.exists(grid_path):
                grid = load_grid_npz(grid_path)
            elif allow_grid_fallback:
                print(f"WARNING grid fallback (derived scales): {name} "
                      f"missing {grid_path}", flush=True)
            else:
                raise FileNotFoundError(
                    f"Grid weights missing for {name}: {grid_path} "
                    "(use --allow-grid-fallback to derive scales for it)"
                )
        wrapper = STELinear.from_linear(
            linear, num_bits=bits, ste=ste, trainable_lora=trainable,
            rank=rank, alpha=alpha, act_quant=act_quant, grid=grid,
        )
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr, wrapper)

        stats["total"] += 1
        stats["lora"] += int(trainable)
        stats["ste"] += int(ste)
        stats["int4" if bits == 4 else "int2"] += 1
        stats[wrapper.grid_source] += 1

    print(f"STELinear swap: {json.dumps(stats)} mode={mode} "
          f"grid_dir={grid_weights_dir or 'none (derived scales)'}", flush=True)
    if stats["total"] != 205:
        print(f"WARNING expected 205 target linears for E2B, got {stats['total']}",
              flush=True)
    return stats


def export_deltas(model: nn.Module, out_dir: str) -> int:
    """Export deltas_npz identical in naming/format to the existing trainer:
    <hf_key>.npz with float32 lora_A [r,in], lora_B [out,r], scaling."""
    os.makedirs(out_dir, exist_ok=True)
    saved = 0
    for name, mod in model.named_modules():
        if isinstance(mod, STELinear) and mod.lora_A is not None:
            np.savez(
                os.path.join(out_dir, f"{hf_key_for(name)}.npz"),
                lora_A=mod.lora_A.detach().cpu().float().numpy(),
                lora_B=mod.lora_B.detach().cpu().float().numpy(),
                scaling=np.float32(mod.scaling),
            )
            saved += 1
    return saved


def aggregate_flip_stats(model: nn.Module) -> dict:
    """Code-flip percentages vs base grid, split INT4/INT2 (Step 2 gate)."""
    agg = {4: [0, 0], 2: [0, 0]}
    for mod in model.modules():
        if isinstance(mod, STELinear):
            changed, total, bits = mod.code_flip_stats()
            agg[bits][0] += changed
            agg[bits][1] += total
    return {
        f"changed_{bits}bit_pct": round(100.0 * c / max(1, t), 4)
        for bits, (c, t) in agg.items()
    }


# --------------------------------------------------------------------------
# Dataset (compatible with train_qat_lora_e2b.py) + SoM text-proxy rows
# --------------------------------------------------------------------------

class GemmaDiveActionDataset(Dataset):
    """Tokenize {system, user, assistant} rows; mask prompt tokens from loss.

    SoM text-proxy rows need no special handling: badge list in `user`,
    "tap <badge>" in `assistant`. A row with `som_text` and no `user` gets
    user = instruction + som_text. Rows with image fields raise unless
    drop_image_rows (vision training is not implemented; see docstring).
    """

    def __init__(self, jsonl_path: str, tokenizer, max_seq_len: int = 640,
                 drop_image_rows: bool = False) -> None:
        self.rows = []
        self.dropped_image_rows = 0
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if any(r.get(k) for k in IMAGE_KEYS):
                    if not drop_image_rows:
                        raise ValueError(
                            f"{jsonl_path}:{line_no} carries an image field; "
                            "vision training is not implemented in Lane B. "
                            "Use --drop-image-rows to skip such rows, or "
                            "convert them to SoM text-proxy rows."
                        )
                    self.dropped_image_rows += 1
                    continue
                if "user" not in r and "som_text" in r:
                    r["user"] = f"{r.get('instruction', '')}\n{r['som_text']}".strip()
                self.rows.append(r)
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
            p_ids = p_ids[:32] + p_ids[-(max_p - 32):]

        input_ids = (p_ids + t_ids)[: self.max_seq_len]
        labels = ([-100] * len(p_ids) + t_ids)[: self.max_seq_len]
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def collate_batch(batch: list[dict[str, torch.Tensor]], pad_id: int) -> dict[str, torch.Tensor]:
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
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


# --------------------------------------------------------------------------
# Model loading (lazy heavy imports; mirrors existing trainer)
# --------------------------------------------------------------------------

def prepare_text_only_checkpoint(model_id: str, cache_dir: str, token: str | None) -> str:
    """Remap model.language_model.* keys to model.* for Gemma4ForCausalLM."""
    if "qat" in model_id.lower():
        raise ValueError(
            f"--model-id {model_id} looks like a QAT checkpoint. Its "
            "safetensors hold packed codes + scales, not bf16 weights, so "
            "the text-only extraction below would produce a broken model. "
            "Load the bf16 base (google/gemma-4-E2B-it) and pass exact "
            "grids via --grid-weights-dir instead."
        )
    from huggingface_hub import hf_hub_download
    from safetensors.torch import safe_open, save_file
    from transformers import Gemma4Config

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
                tensors["model." + k[len(prefix):]] = f.get_tensor(k)
            elif k == "lm_head.weight":
                tensors[k] = f.get_tensor(k)
    save_file(tensors, out_sf, metadata={"format": "pt"})
    print(f"Prepared clean text-only checkpoint ({len(tensors)} tensors) at {cache_dir}",
          flush=True)
    return cache_dir


def load_text_only_gemma4_e2b(model_id: str, text_cache_dir: str,
                              use_4bit: bool, device: str, grad_ckpt: bool):
    """bf16 Gemma4ForCausalLM (STE/plain wrapper path) or NF4 (plain 4-bit)."""
    from transformers import BitsAndBytesConfig, Gemma4ForCausalLM

    token = os.environ.get("HF_TOKEN")
    ckpt_dir = prepare_text_only_checkpoint(model_id, text_cache_dir, token)
    has_bf16 = torch.cuda.is_available() and (torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability(0)[0] >= 8)
    compute_dtype = torch.bfloat16 if has_bf16 else torch.float16

    if use_4bit and device == "cuda":
        from peft import prepare_model_for_kbit_training

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute_dtype,
        )
        model = Gemma4ForCausalLM.from_pretrained(
            ckpt_dir, attn_implementation="sdpa", quantization_config=bnb_cfg,
            device_map={"": 0}, low_cpu_mem_usage=True,
        )
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=grad_ckpt)
    else:
        dtype = compute_dtype if device == "cuda" else torch.bfloat16
        model = Gemma4ForCausalLM.from_pretrained(
            ckpt_dir, attn_implementation="sdpa", dtype=dtype,
            low_cpu_mem_usage=True,
        )
        if device == "cuda":
            model.to("cuda")
        if grad_ckpt:
            # use_reentrant=False is required for gradients to reach LoRA
            # params inside checkpointed decoder layers.
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
    model.config.use_cache = False
    return model


def export_peft_deltas(peft_model, out_dir: str) -> int:
    """Existing trainer's export, for the plain --load-4bit PEFT path."""
    os.makedirs(out_dir, exist_ok=True)
    saved = 0
    for name, mod in peft_model.named_modules():
        if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B")):
            continue
        if not isinstance(mod.lora_A, nn.ModuleDict) or "default" not in mod.lora_A:
            continue
        idx = name.find("layers.")
        if idx < 0:
            continue
        hf_key = f"model.language_model.{name[idx:]}.weight"
        np.savez(
            os.path.join(out_dir, f"{hf_key}.npz"),
            lora_A=mod.lora_A["default"].weight.detach().cpu().float().numpy(),
            lora_B=mod.lora_B["default"].weight.detach().cpu().float().numpy(),
            scaling=np.float32(float(mod.scaling["default"])),
        )
        saved += 1
    return saved


@torch.no_grad()
def evaluate_exact_match(model, val_rows: list[dict], tok, device: str,
                         max_samples: int = 120) -> dict:
    """HF-proxy exact action-line match (NOT the .litertlm gate).

    In STE modes this runs on the fake-quantized grid (eval cache), so it
    is closer to device arithmetic than the plain proxy, but embeddings /
    norms / activations may still differ from the shipped bundle.
    """
    model.eval()
    prev_use_cache = model.config.use_cache
    model.config.use_cache = True
    subset = val_rows[:max_samples]
    exact = verb_ok = 0
    stop_ids = {tok.eos_token_id, 1, 106}
    stop_ids.discard(None)
    try:
        for r in subset:
            prefix = (
                f"<bos><|turn>system\n{r['system']}<turn|>\n"
                f"<|turn>user\n{r['user']}<turn|>\n"
                f"<|turn>model\n"
            )
            inp = tok(prefix, return_tensors="pt", add_special_tokens=False)
            input_ids = inp["input_ids"].to(device)
            out = model.generate(
                input_ids=input_ids, max_new_tokens=24, do_sample=False,
                eos_token_id=list(stop_ids), pad_token_id=tok.pad_token_id or 0,
                use_cache=True,
            )
            gen_ids = out[0, input_ids.size(1):]
            pred = (
                tok.decode(gen_ids, skip_special_tokens=True)
                .split("<turn|>")[0].strip().splitlines()[0].strip()
                if len(gen_ids) > 0 else ""
            )
            gold = r["assistant"].strip()
            exact += int(pred == gold)
            verb_ok += int(pred.split()[:1] == gold.split()[:1])
    finally:
        model.config.use_cache = prev_use_cache
        model.train()
    n = max(1, len(subset))
    return {
        "samples": len(subset),
        "exact_match_pct": round(100.0 * exact / n, 2),
        "router_verb_pct": round(100.0 * verb_ok / n, 2),
    }


def write_heartbeat(output_dir: str, payload: dict) -> None:
    payload = dict(payload, ts=time.time())
    tmp = os.path.join(output_dir, "heartbeat.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, os.path.join(output_dir, "heartbeat.json"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="GemmaDive E2B LoRA: plain QLoRA or weight-STE QAT.")
    parser.add_argument("--model-id", default="google/gemma-4-E2B-it")
    parser.add_argument("--text-cache-dir", default="/content/e2b_text_only")
    parser.add_argument("--train-jsonl", default="/content/data/gemmadive_train.jsonl")
    parser.add_argument("--val-jsonl", default="/content/data/gemmadive_val.jsonl")
    parser.add_argument("--output-dir", default="/content/checkpoints/gdive_e2b_ste")
    parser.add_argument("--mode", choices=["plain", "plain_int4only", "ste_all", "ste_int4only"],
                        default="ste_all")
    parser.add_argument("--grid-weights-dir", default=None,
                        help="Lane A per-tensor grid .npz dir (exact .litertlm grids)")
    parser.add_argument("--allow-grid-fallback", action="store_true",
                        help="Derive scales for tensors missing from grid dir")
    parser.add_argument("--act-quant", action="store_true",
                        help="Static INT8 activation fake-quant (needs act scales in grid)")
    parser.add_argument("--load-4bit", action="store_true",
                        help="NF4 QLoRA via PEFT/bitsandbytes (plain mode only, Smoke A)")
    parser.add_argument("--no-4bit", action="store_true",
                        help="Accepted for compatibility; bf16 is already the default")
    parser.add_argument("--no-grad-ckpt", action="store_true",
                        help="Disable gradient checkpointing (faster, more VRAM)")
    parser.add_argument("--drop-image-rows", action="store_true")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--init-lora-pt", default="")
    parser.add_argument("--schedule-steps", type=int, default=0)
    parser.add_argument("--max-rows", type=int, default=0,
                        help="Cap training rows (smoke runs); 0 = all")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--max-seq-len", type=int, default=640)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--save-every", type=int, default=150)
    parser.add_argument("--eval-samples", type=int, default=120)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    if args.load_4bit and args.mode != "plain":
        parser.error("--load-4bit is plain-mode only; STE needs bf16/grid base weights")
    if args.act_quant and not args.grid_weights_dir:
        parser.error("--act-quant requires --grid-weights-dir with activation scales")
    if args.act_quant and args.mode == "plain":
        parser.error("--act-quant with --mode plain is not a defined ablation; use ste_*")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | GPU: "
          f"{torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'} | "
          f"mode={args.mode} load_4bit={args.load_4bit} act_quant={args.act_quant}",
          flush=True)
    if args.mode != "plain" and not args.grid_weights_dir:
        print("WARNING STE without --grid-weights-dir: derived scales, NOT the "
              ".litertlm grid. Pipeline smoke only.", flush=True)

    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    token = os.environ.get("HF_TOKEN")
    tok = AutoTokenizer.from_pretrained(args.model_id, token=token)
    if tok.pad_token_id is None:
        tok.pad_token_id = 0

    train_ds = GemmaDiveActionDataset(
        args.train_jsonl, tok, args.max_seq_len,
        drop_image_rows=args.drop_image_rows)
    if args.max_rows > 0 and len(train_ds) > args.max_rows:
        # Deterministic stratified-enough cap: seeded shuffle of indices.
        # For a true stratified smoke set, pre-build the 1,200-row file.
        g = torch.Generator().manual_seed(args.seed)
        idx = torch.randperm(len(train_ds), generator=g)[: args.max_rows].tolist()
        train_ds.rows = [train_ds.rows[i] for i in idx]
    print(f"Train rows: {len(train_ds)} "
          f"(dropped image rows: {train_ds.dropped_image_rows})", flush=True)
    val_rows = (
        [json.loads(line) for line in open(args.val_jsonl, encoding="utf-8")
         if line.strip()]
        if os.path.exists(args.val_jsonl) else []
    )
    loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=lambda b: collate_batch(b, tok.pad_token_id),
    )

    model = load_text_only_gemma4_e2b(
        args.model_id, args.text_cache_dir, use_4bit=args.load_4bit,
        device=device, grad_ckpt=not args.no_grad_ckpt,
    )
    swap_stats = None
    if args.load_4bit:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(model, LoraConfig(
            r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0, bias="none",
            target_modules=TARGET_MODULES, task_type="CAUSAL_LM",
        ))
        model.print_trainable_parameters()
    else:
        swap_stats = replace_target_linears(
            model, mode=args.mode, rank=args.rank, alpha=args.alpha,
            grid_weights_dir=args.grid_weights_dir,
            allow_grid_fallback=args.allow_grid_fallback,
            act_quant=args.act_quant,
        )
        if args.init_lora_pt:
            state = torch.load(args.init_lora_pt, map_location="cpu")
            loaded = 0
            for name, mod in model.named_modules():
                if isinstance(mod, STELinear) and mod.lora_A is not None:
                    with torch.no_grad():
                        mod.lora_A.copy_(state[f"{name}.lora_A"].to(mod.lora_A.device))
                        mod.lora_B.copy_(state[f"{name}.lora_B"].to(mod.lora_B.device))
                    loaded += 1
            print(f"Init LoRA loaded: {loaded} modules from {args.init_lora_pt}", flush=True)
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Trainable LoRA params: {n_train:,}", flush=True)
    model.train()

    os.makedirs(args.output_dir, exist_ok=True)
    delta_dir = os.path.join(args.output_dir, "deltas_npz")
    config = dict(vars(args), swap_stats=swap_stats,
                  train_rows=len(train_ds),
                  dropped_image_rows=train_ds.dropped_image_rows)
    with open(os.path.join(args.output_dir, "train_config.json"), "w") as f:
        json.dump(config, f, indent=2)
    write_heartbeat(args.output_dir, {"step": 0, "status": "starting",
                                       "mode": args.mode})

    if args.eval_samples > 0 and val_rows:
        print("Base validation:", json.dumps(
            evaluate_exact_match(model, val_rows, tok, device, args.eval_samples)),
            flush=True)

    total_batches = len(loader)
    steps_per_epoch = max(1, math.ceil(total_batches / args.grad_accum))
    target_steps = (args.max_steps if args.max_steps > 0
                    else max(1, int(steps_per_epoch * args.epochs)))
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(3, int(args.warmup_ratio * target_steps)),
        num_training_steps=(args.schedule_steps or target_steps),
    )
    use_amp = device == "cuda"
    amp_dtype = (torch.bfloat16 if (use_amp and (torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability(0)[0] >= 8))
                 else torch.float16)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(use_amp and amp_dtype == torch.float16))

    def save_checkpoint(tag: str) -> None:
        if args.load_4bit:
            model.save_pretrained(os.path.join(args.output_dir, tag))
            n = export_peft_deltas(model, delta_dir)
            flips = None  # patcher reports flips for the NF4 path
        else:
            state = {
                f"{name}.lora_A": mod.lora_A.detach().cpu()
                for name, mod in model.named_modules()
                if isinstance(mod, STELinear) and mod.lora_A is not None
            }
            state.update({
                f"{name}.lora_B": mod.lora_B.detach().cpu()
                for name, mod in model.named_modules()
                if isinstance(mod, STELinear) and mod.lora_A is not None
            })
            torch.save(state, os.path.join(args.output_dir, f"{tag}_lora.pt"))
            n = export_deltas(model, delta_dir)
            flips = aggregate_flip_stats(model)
        import tarfile as _tf
        with _tf.open(os.path.join(args.output_dir, f"deltas_{tag}.tar.gz"), "w:gz") as _t:
            _t.add(delta_dir, arcname="deltas_npz")
            _t.add(os.path.join(args.output_dir, f"{tag}_lora.pt"), arcname=f"{tag}_lora.pt")
        print(f"Saved {tag}: {n} delta files -> {delta_dir} flips={flips}",
              flush=True)
        with open(os.path.join(args.output_dir, "flips.json"), "w") as f:
            json.dump({"tag": tag, "deltas": n, "flips": flips}, f, indent=2)

    step = 0
    accum_loss = 0.0
    _prof = None
    if os.environ.get("PROFILE"):
        from torch.profiler import profile, ProfilerActivity
        _prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
        _prof.__enter__()
    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)
    done = False
    while not done:
        for b_idx, batch in enumerate(loader):
            _t0 = time.time()
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                if args.load_4bit:
                    out = model(**batch)
                    loss = out.loss / args.grad_accum
                else:
                    # Sparse loss: logits only at label positions (action line
                    # ~15 tokens/row) instead of batch x seq x 262k vocab.
                    hidden = model.model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                    ).last_hidden_state
                    shift_labels = batch["labels"][:, 1:]
                    mask = shift_labels != -100
                    sel = hidden[:, :-1][mask]
                    logits = model.lm_head(sel).float()
                    logits = 30.0 * torch.tanh(logits / 30.0)
                    loss = torch.nn.functional.cross_entropy(
                        logits, shift_labels[mask]) / args.grad_accum
            if os.environ.get("PHASE_TIMING"):
                torch.cuda.synchronize(); print(f"phase fwd={time.time()-_t0:.2f}s", flush=True); _t0=time.time()
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            if os.environ.get("PHASE_TIMING"):
                torch.cuda.synchronize(); print(f"phase bwd={time.time()-_t0:.2f}s", flush=True)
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
                    elapsed = time.time() - t0
                    print(f"step={step}/{target_steps} loss={accum_loss:.4f} "
                          f"lr={scheduler.get_last_lr()[0]:.2e} "
                          f"elapsed={elapsed:.1f}s", flush=True)
                    write_heartbeat(args.output_dir, {
                        "step": step, "target_steps": target_steps,
                        "loss": accum_loss,
                        "lr": scheduler.get_last_lr()[0],
                        "elapsed_s": elapsed, "mode": args.mode,
                        "status": "training",
                    })
                accum_loss = 0.0

                if args.save_every > 0 and step % args.save_every == 0:
                    save_checkpoint(f"step_{step}")
                if step >= target_steps:
                    done = True
                    break

    if _prof is not None:
        _prof.__exit__(None, None, None)
        print(_prof.key_averages().table(sort_by="cuda_time_total", row_limit=25), flush=True)
    save_checkpoint("final")
    write_heartbeat(args.output_dir, {"step": step, "target_steps": target_steps,
                                       "mode": args.mode, "status": "done",
                                       "elapsed_s": time.time() - t0})
    if device == "cuda":
        print(f"Peak CUDA memory: "
              f"{torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)

    if args.eval_samples > 0 and val_rows:
        final_metrics = evaluate_exact_match(
            model, val_rows, tok, device, args.eval_samples)
        print("Final validation:", json.dumps(final_metrics), flush=True)
        with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
            json.dump(final_metrics, f, indent=2)


if __name__ == "__main__":
    main()
