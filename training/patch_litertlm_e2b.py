#!/usr/bin/env python3
"""Patch adapted Gemma 4 E2B decoder weights in place inside gemma-4-E2B-it.litertlm.

This script follows ASD-STE100 English documentation rules.
It unpacks Google's official gemma-4-E2B-it.litertlm bundle with litert_lm_builder.
It replaces only the 7 text-decoder linear weights across layers 0..34 in Section18.
Vision, audio, embedders, norms, tokenizer, and the MTP drafter stay byte-identical.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import numpy as np


TFL_TO_HF_PROJECTIONS = [
    ("q_einsum", "self_attn.q_proj.weight"),
    ("k_einsum", "self_attn.k_proj.weight"),
    ("v_einsum", "self_attn.v_proj.weight"),
    ("attn_vec_einsum", "self_attn.o_proj.weight"),
    ("mlp/gating_einsum1", "mlp.gate_proj.weight"),
    ("mlp/gating_einsum2", "mlp.up_proj.weight"),
    ("mlp/linear", "mlp.down_proj.weight"),
]


def pack_int4_twos_complement(codes_int8: np.ndarray) -> np.ndarray:
    """Pack signed 4-bit integers in [-8, 7] into uint8 bytes (low nibble first)."""
    flat = np.clip(codes_int8.reshape(-1), -8, 7).astype(np.int16)
    u4 = np.where(flat < 0, flat + 16, flat).astype(np.uint8)
    lo = u4[0::2] & 0x0F
    hi = (u4[1::2] & 0x0F) << 4
    return (lo | hi).astype(np.uint8)


def pack_int2_twos_complement(codes_int8: np.ndarray) -> np.ndarray:
    """Pack signed 2-bit integers in [-2, 1] into uint8 bytes (2 bits per weight)."""
    flat = np.clip(codes_int8.reshape(-1), -2, 1).astype(np.int16)
    u2 = np.where(flat < 0, flat + 4, flat).astype(np.uint8) & 0x03
    b0 = u2[0::4]
    b1 = u2[1::4] << 2
    b2 = u2[2::4] << 4
    b3 = u2[3::4] << 6
    return (b0 | b1 | b2 | b3).astype(np.uint8)


def requantize_with_base_scales(
    adapted_fp32: np.ndarray,
    scales_fp32: np.ndarray,
    num_bits: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize adapted float weights onto the base model's exact per-row scale grid."""
    inv_scale = 1.0 / np.maximum(scales_fp32[:, None], 1e-12)
    raw_codes = np.rint(adapted_fp32 * inv_scale)
    if num_bits == 4:
        clipped = np.clip(raw_codes, -8, 7).astype(np.int8)
        return clipped, pack_int4_twos_complement(clipped)
    if num_bits == 2:
        clipped = np.clip(raw_codes, -2, 1).astype(np.int8)
        return clipped, pack_int2_twos_complement(clipped)
    raise ValueError(f"Unsupported bit width: {num_bits}")


def patch_bundle(
    base_litertlm: str,
    delta_npz_dir: str,
    output_litertlm: str,
    work_dir: str,
) -> dict:
    """Patch Section18 decoder weights in place and rebuild the .litertlm bundle."""
    import litert_lm_builder.litertlm_peek as peek
    import litert_lm_builder.tflite_schema_py_generated as tfl_schema

    os.makedirs(work_dir, exist_ok=True)
    dump_dir = os.path.join(work_dir, "dump")
    os.makedirs(dump_dir, exist_ok=True)

    if not os.path.exists(os.path.join(dump_dir, "model.toml")):
        log_buf = io.StringIO()
        peek.peek_litertlm_file(base_litertlm, dump_dir, log_buf)

    tfl_path = os.path.join(dump_dir, "Section10_TFLiteModel_tf_lite_prefill_decode.tflite")
    weight_path = os.path.join(dump_dir, "Section18_TFLiteWeights_tf_lite_prefill_decode.weight")
    patched_weight_path = weight_path + ".patched"
    shutil.copyfile(weight_path, patched_weight_path)

    tfl_bytes = open(tfl_path, "rb").read()
    model = tfl_schema.Model.GetRootAs(tfl_bytes, 0)
    eb_map = {
        model.ExternalBuffers(i).Id(): (
            model.ExternalBuffers(i).Offset(),
            model.ExternalBuffers(i).Length(),
        )
        for i in range(model.ExternalBuffersLength())
    }
    sg0 = model.Subgraphs(0)

    total_4bit = 0
    changed_4bit = 0
    total_2bit = 0
    changed_2bit = 0
    patched_tensors = 0

    with open(patched_weight_path, "r+b") as wf:
        for layer_idx in range(35):
            for tfl_sub, hf_suffix in TFL_TO_HF_PROJECTIONS:
                hf_key = f"model.language_model.layers.{layer_idx}.{hf_suffix}"
                delta_file = os.path.join(delta_npz_dir, f"{hf_key}.npz")
                if not os.path.exists(delta_file):
                    continue
                # Find the matching tensor in subgraph 0.
                for ti in range(sg0.TensorsLength()):
                    t = sg0.Tensors(ti)
                    tname = t.Name().decode("utf-8", "replace") if t.Name() else ""
                    if f"/layer_{layer_idx}/" not in tname or tfl_sub not in tname:
                        continue
                    eb_id = t.ExternalBuffer()
                    if eb_id not in eb_map:
                        continue
                    off, byte_len = eb_map[eb_id]
                    shape = [t.Shape(k) for k in range(t.ShapeLength())]
                    scales = t.Quantization().ScaleAsNumpy().astype(np.float32)
                    ttype = t.Type()
                    num_bits = 4 if ttype == 17 else (2 if ttype == 19 else 0)
                    if num_bits == 0:
                        break

                    wf.seek(off)
                    old_packed = np.frombuffer(wf.read(byte_len), dtype=np.uint8).copy()
                    if num_bits == 4:
                        lo = (old_packed & 0x0F).astype(np.int8)
                        hi = ((old_packed >> 4) & 0x0F).astype(np.int8)
                        lo = np.where(lo >= 8, lo - 16, lo)
                        hi = np.where(hi >= 8, hi - 16, hi)
                        old_codes = np.empty(old_packed.size * 2, dtype=np.int8)
                        old_codes[0::2] = lo
                        old_codes[1::2] = hi
                    else:
                        c0 = (old_packed & 0x03).astype(np.int8)
                        c1 = ((old_packed >> 2) & 0x03).astype(np.int8)
                        c2 = ((old_packed >> 4) & 0x03).astype(np.int8)
                        c3 = ((old_packed >> 6) & 0x03).astype(np.int8)
                        old_codes = np.empty(old_packed.size * 4, dtype=np.int8)
                        old_codes[0::4] = np.where(c0 >= 2, c0 - 4, c0)
                        old_codes[1::4] = np.where(c1 >= 2, c1 - 4, c1)
                        old_codes[2::4] = np.where(c2 >= 2, c2 - 4, c2)
                        old_codes[3::4] = np.where(c3 >= 2, c3 - 4, c3)

                    old_codes_2d = old_codes.reshape(shape)
                    base_fp32 = old_codes_2d.astype(np.float32) * scales[:, None]

                    npz = np.load(delta_file)
                    lora_a = npz["lora_A"].astype(np.float32)
                    lora_b = npz["lora_B"].astype(np.float32)
                    scaling = float(npz["scaling"])
                    adapted_fp32 = base_fp32 + (lora_b @ lora_a) * scaling

                    new_codes_2d, new_packed = requantize_with_base_scales(
                        adapted_fp32, scales, num_bits
                    )
                    assert new_packed.nbytes == byte_len

                    diff = int(np.sum(new_codes_2d != old_codes_2d))
                    if num_bits == 4:
                        total_4bit += new_codes_2d.size
                        changed_4bit += diff
                    else:
                        total_2bit += new_codes_2d.size
                        changed_2bit += diff

                    wf.seek(off)
                    wf.write(new_packed.tobytes())
                    patched_tensors += 1
                    break

    os.replace(patched_weight_path, weight_path)
    os.makedirs(os.path.dirname(os.path.abspath(output_litertlm)), exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "litert_lm_builder.litertlm_builder_cli",
        "toml",
        "--path",
        os.path.join(dump_dir, "model.toml"),
        "output",
        "--path",
        os.path.abspath(output_litertlm),
    ]
    subprocess.run(cmd, cwd=dump_dir, check=True)

    stats = {
        "patched_tensors": patched_tensors,
        "changed_4bit_pct": round(100.0 * changed_4bit / max(1, total_4bit), 4),
        "changed_2bit_pct": round(100.0 * changed_2bit / max(1, total_2bit), 4),
        "output_bytes": os.path.getsize(output_litertlm),
    }
    print("Repack complete:", json.dumps(stats))
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Patch Gemma 4 E2B .litertlm weights in place.")
    parser.add_argument("--base-litertlm", required=True)
    parser.add_argument("--delta-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--work-dir", default="/content/patch_work")
    args = parser.parse_args()
    patch_bundle(args.base_litertlm, args.delta_dir, args.output, args.work_dir)


if __name__ == "__main__":
    main()
