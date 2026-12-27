#!/usr/bin/env python3
"""CPU unit tests for train_ste_lora.STELinear. Run: python3 test_ste.py

Tiny tensors only; needs numpy + torch, no GPU, no transformers.
Exit code 0 = all pass.
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_ste_lora import (  # noqa: E402
    STELinear,
    aggregate_flip_stats,
    bit_width_for,
    derive_scales,
    export_deltas,
    fake_quant_act_ste,
    fake_quant_weight,
    hf_key_for,
    load_grid_npz,
    quantize_codes,
    replace_target_linears,
)

PASS = []


def check(name: str, cond: bool, detail: str = "") -> None:
    status = "PASS" if cond else "FAIL"
    print(f"{status} {name}" + (f" | {detail}" if detail else ""), flush=True)
    if not cond:
        raise AssertionError(f"{name}: {detail}")
    PASS.append(name)


def make_grid_linear(out_f=6, in_f=8, bits=4, rank=2, alpha=4, seed=0):
    """STELinear on an exact synthetic grid (codes + per-row scales)."""
    g = torch.Generator().manual_seed(seed)
    lo, hi = (-8, 7) if bits == 4 else (-2, 1)
    codes = torch.randint(lo, hi + 1, (out_f, in_f), generator=g).to(torch.int8)
    scales = (torch.rand(out_f, generator=g) * 0.02 + 0.005).float()
    grid = {"codes": codes.numpy(), "scales": scales.numpy(), "num_bits": bits,
            "input_activation_scale": 0.05, "output_activation_scale": 0.1}
    lin = nn.Linear(in_f, out_f, bias=False)
    mod = STELinear.from_linear(lin, num_bits=bits, ste=True, trainable_lora=True,
                                rank=rank, alpha=alpha, grid=grid)
    return mod, codes, scales


def test_bit_width_rule():
    check("bit_width attn L34 = INT4", bit_width_for(34, "self_attn.q_proj") == 4)
    check("bit_width mlp L14 = INT4", bit_width_for(14, "mlp.down_proj") == 4)
    check("bit_width mlp L15 = INT2", bit_width_for(15, "mlp.gate_proj") == 2)
    check("bit_width mlp L34 = INT2", bit_width_for(34, "mlp.up_proj") == 2)


def test_half_even_rounding_matches_np_rint():
    # Patch uses np.rint (half-to-even); torch.round must agree on .5 cases.
    vals = torch.tensor([[0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, 7.5]])
    scales = torch.ones(1)
    codes = quantize_codes(vals, scales, 4)
    expected = np.clip(np.rint(vals.numpy()), -8, 7)
    check("round-half-even == np.rint", np.array_equal(codes.numpy(), expected),
          f"codes={codes.numpy().tolist()} expected={expected.tolist()}")


def test_ste_forward_equals_grid():
    torch.manual_seed(0)
    mod, codes, scales = make_grid_linear(bits=4)
    # Non-trivial delta so some codes flip.
    with torch.no_grad():
        mod.lora_B.normal_(std=0.05)
    w_eff = mod.effective_weight().detach()
    # Every effective weight must sit exactly on its row grid.
    ratio = w_eff / scales[:, None]
    check("STE effective weight on INT4 grid",
          torch.allclose(ratio, ratio.round(), atol=1e-5)
          and float(ratio.min()) >= -8 and float(ratio.max()) <= 7,
          f"ratio range [{float(ratio.min()):.3f}, {float(ratio.max()):.3f}]")
    # Forward output equals F.linear with the independently computed grid weight.
    w_cont = codes.float() * scales[:, None] + mod.scaling * (
        mod.lora_B.detach() @ mod.lora_A.detach())
    w_expected = fake_quant_weight(w_cont, scales, 4)
    x = torch.randn(3, mod.in_features)
    mod.eval()
    y = mod(x)
    y_expected = F.linear(x, w_expected.to(x.dtype))
    check("STE forward == grid-weight linear",
          torch.allclose(y, y_expected, atol=1e-6),
          f"max|diff|={float((y - y_expected).detach().abs().max()):.2e}")
    # Delta = 0 on exact grid is identity.
    mod0, codes0, scales0 = make_grid_linear(bits=4, seed=1)
    check("delta=0 identity on grid",
          torch.equal(mod0.effective_weight().detach(),
                      codes0.float() * scales0[:, None]))


def test_gradient_flows_to_lora():
    torch.manual_seed(0)
    mod, _, _ = make_grid_linear(bits=4)
    mod.train()
    x = torch.randn(4, mod.in_features)
    # B starts at zero: gradient must reach B (A grad is 0 while B=0, by
    # construction of delta=B@A, same as PEFT LoRA).
    loss = mod(x).pow(2).sum()
    loss.backward()
    check("grad flows to lora_B at init",
          mod.lora_B.grad is not None and float(mod.lora_B.grad.abs().sum()) > 0,
          f"|grad_B|={float(mod.lora_B.grad.abs().sum()):.4f}")
    # With B nonzero, gradient must also reach A through the STE.
    with torch.no_grad():
        mod.lora_B.normal_(std=0.05)
    mod.lora_A.grad = None
    mod.lora_B.grad = None
    loss = mod(x).pow(2).sum()
    loss.backward()
    check("grad flows to lora_A (B nonzero)",
          mod.lora_A.grad is not None and float(mod.lora_A.grad.abs().sum()) > 0,
          f"|grad_A|={float(mod.lora_A.grad.abs().sum()):.4f}")
    check("grad flows to lora_B (B nonzero)",
          mod.lora_B.grad is not None and float(mod.lora_B.grad.abs().sum()) > 0)


def test_int2_clip_range():
    torch.manual_seed(0)
    mod, _, scales = make_grid_linear(bits=2)
    with torch.no_grad():
        mod.lora_B.fill_(10.0)  # huge delta: everything must clip
        mod.lora_A.fill_(10.0)
    ratio = mod.effective_weight().detach() / scales[:, None]
    check("INT2 codes clipped to [-2, 1]",
          float(ratio.min()) >= -2 and float(ratio.max()) <= 1
          and torch.allclose(ratio, ratio.round(), atol=1e-5),
          f"ratio range [{float(ratio.min()):.3f}, {float(ratio.max()):.3f}]")
    # Negative huge delta clips at -2, never below.
    with torch.no_grad():
        mod.lora_B.fill_(-10.0)
    ratio = mod.effective_weight().detach() / scales[:, None]
    check("INT2 negative clip at -2", float(ratio.min()) >= -2,
          f"min ratio={float(ratio.min()):.3f}")


def test_derived_scales():
    w = torch.tensor([[0.7, -0.35, 0.1], [0.02, -0.05, 0.0]])
    s4 = derive_scales(w, 4)
    s2 = derive_scales(w, 2)
    check("derived INT4 scale = max_abs/7",
          torch.allclose(s4, torch.tensor([0.1, 0.05 / 7]), atol=1e-7),
          f"{s4.tolist()}")
    check("derived INT2 scale = max_abs/1",
          torch.allclose(s2, torch.tensor([0.7, 0.05]), atol=1e-7),
          f"{s2.tolist()}")


def test_grid_npz_roundtrip_and_validation():
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "g.npz")
        codes = np.array([[1, -8, 7], [0, 2, -3]], dtype=np.int8)
        scales = np.array([0.01, 0.02], dtype=np.float32)
        np.savez(path, codes=codes, scales=scales, num_bits=np.int64(4),
                 input_activation_scale=np.float32(0.05),
                 output_activation_scale=np.float32(0.1))
        grid = load_grid_npz(path)
        check("grid npz loads", grid["num_bits"] == 4
              and np.array_equal(grid["codes"], codes)
              and grid["input_activation_scale"] == np.float32(0.05))
        lin = nn.Linear(3, 2, bias=False)
        mod = STELinear.from_linear(lin, num_bits=4, ste=True,
                                    trainable_lora=True, rank=2, alpha=4,
                                    grid=grid, act_quant=True)
        check("grid base = codes*scales",
              torch.allclose(mod.effective_weight().detach(),
                             torch.from_numpy(codes.astype(np.float32))
                             * torch.from_numpy(scales)[:, None]))
        # Wrong bit width must hard-fail (audit mapping guard).
        try:
            STELinear.from_linear(lin, num_bits=2, ste=True,
                                  trainable_lora=True, rank=2, alpha=4, grid=grid)
            check("grid num_bits mismatch raises", False)
        except ValueError:
            check("grid num_bits mismatch raises", True)
        # act_quant without act scales must hard-fail.
        grid_no_act = dict(grid, input_activation_scale=None,
                           output_activation_scale=None)
        try:
            STELinear.from_linear(lin, num_bits=4, ste=True,
                                  trainable_lora=True, rank=2, alpha=4,
                                  grid=grid_no_act, act_quant=True)
            check("act_quant without scales raises", False)
        except ValueError:
            check("act_quant without scales raises", True)


def test_act_fake_quant():
    x = torch.tensor([0.0, 0.024, 0.026, 100.0, -100.0], requires_grad=True)
    y = fake_quant_act_ste(x, 0.05)
    expected = torch.tensor([0.0, 0.0, 0.05, 127 * 0.05, -128 * 0.05])
    check("act fake-quant grid + clip [-128,127]",
          torch.allclose(y.detach(), expected, atol=1e-6),
          f"y={y.detach().tolist()}")
    y.sum().backward()
    check("act STE gradient is identity",
          torch.allclose(x.grad, torch.ones_like(x)))


class TinyLayer(nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(d, d, bias=False)
        self.self_attn.o_proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(d, 16, bias=False)
        self.mlp.up_proj = nn.Linear(d, 16, bias=False)
        self.mlp.down_proj = nn.Linear(16, d, bias=False)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([TinyLayer(), TinyLayer()])
        self.lm_head = nn.Linear(8, 32, bias=False)


def test_replace_and_export_shapes():
    torch.manual_seed(0)
    model = TinyModel()
    stats = replace_target_linears(model, mode="ste_int4only", rank=2, alpha=4)
    # Layers 0,1 are both <15 so all 10 linears are INT4 here.
    check("replace counts tiny model",
          stats["total"] == 10 and stats["lora"] == 10 and stats["int4"] == 10,
          f"{stats}")
    check("lm_head untouched", isinstance(model.lm_head, nn.Linear)
          and not isinstance(model.lm_head, STELinear))
    check("base params frozen, LoRA trainable",
          all(p.requires_grad for n, p in model.named_parameters()
              if "lora_" in n)
          and all(not p.requires_grad for n, p in model.named_parameters()
                  if "lora_" not in n))
    with tempfile.TemporaryDirectory() as td:
        n = export_deltas(model, td)
        files = sorted(os.listdir(td))
        check("delta export count", n == 10 and len(files) == 10, f"{files[:2]}...")
        expect_name = ("model.language_model.layers.0.mlp.gate_proj.weight.npz")
        check("delta filename matches patcher naming", expect_name in files)
        z = np.load(os.path.join(td, expect_name))
        check("delta shapes/dtypes",
              z["lora_A"].shape == (2, 8) and z["lora_B"].shape == (16, 2)
              and z["lora_A"].dtype == np.float32
              and float(z["scaling"]) == 2.0,
              f"A{z['lora_A'].shape} B{z['lora_B'].shape} scaling={float(z['scaling'])}")
    flips = aggregate_flip_stats(model)
    check("flip stats at delta=0 derived grid",
          flips["changed_4bit_pct"] == 0.0 and flips["changed_2bit_pct"] == 0.0,
          f"{flips}")
    check("hf_key_for", hf_key_for("model.layers.20.mlp.down_proj")
          == "model.language_model.layers.20.mlp.down_proj.weight")


def test_int4only_freezes_int2():
    # One fake layer-20 MLP via direct construction: ste on, no LoRA.
    lin = nn.Linear(8, 8, bias=False)
    mod = STELinear.from_linear(lin, num_bits=2, ste=True,
                                trainable_lora=False, rank=2, alpha=4)
    check("INT2 frozen wrapper has no LoRA params",
          mod.lora_A is None and mod.lora_B is None
          and len(list(mod.parameters())) == 0)
    x = torch.randn(2, 8, requires_grad=True)
    y = mod(x)
    y.sum().backward()
    check("INT2 frozen forward still fake-quantizes + passes grad to input",
          x.grad is not None and torch.isfinite(y).all())


def main():
    test_bit_width_rule()
    test_half_even_rounding_matches_np_rint()
    test_ste_forward_equals_grid()
    test_gradient_flows_to_lora()
    test_int2_clip_range()
    test_derived_scales()
    test_grid_npz_roundtrip_and_validation()
    test_act_fake_quant()
    test_replace_and_export_shapes()
    test_int4only_freezes_int2()
    print(f"\nALL {len(PASS)} CHECKS PASSED")


if __name__ == "__main__":
    main()
