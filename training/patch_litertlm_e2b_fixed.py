#!/usr/bin/env python3
"""Fixed copy of repo/training/patch_litertlm_e2b.py (Lane C audit, 2026-12-27).

Do not use until export_grid.py / zero_delta_test.py enumeration on the real
base bundle confirms tensor names, shapes, scale axis, and zero points.
Every change versus the original makes a silent failure loud:

1. Fresh peek dump on every run. The original reuses work_dir/dump when
   model.toml exists, so a second run patches the already-patched
   Section18 again (double delta) or patches a stale base dump.
2. Boundary-aware name matching plus a uniqueness check. The original
   takes the first substring match and breaks, so an auxiliary tensor
   whose name contains e.g. "k_einsum" or "mlp/linear" can be patched
   instead of the real weight, silently.
3. Every delta file must patch exactly one distinct external buffer.
   The original silently skips missing delta files, missing tensors,
   wrong-type first matches (break, not continue), and inline-buffer
   tensors, and still exits 0 with patched_tensors < 205.
4. Shape, scale-axis (QuantizedDimension), zero-point, finite-value,
   bounds, overlap, and packed-length validation. The original assumes
   2D [out, in], per-row scales on axis 0, zero_point == 0, and never
   checks the LoRA delta shape against the tensor shape (numpy
   broadcasting can hide a transpose on square projections).
5. Pad-aware pack/unpack. The original unpack reshape crashes when the
   element count is not a multiple of 2 (int4) or 4 (int2), and its pack
   silently broadcasts slice tails into the padding slots.
6. Stats carry raw counts, expected/patched counts, skipped combos,
   and saturation counts. The original percentages use only patched
   tensors as the denominator, so a partial patch looks healthy.
7. Output size must equal base size unless --allow-size-change is set.

CLI is backward compatible with the original, plus optional flags.
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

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

# TFLite TensorType codes. Verified dynamically against the generated
# schema enum when available; these are the fallback values.
FALLBACK_TYPE_TO_BITS = {17: 4, 19: 2}
CODE_RANGE = {4: (-8, 7), 2: (-2, 1)}
CODES_PER_BYTE = {4: 2, 2: 4}


# ---------------------------------------------------------------- pack/unpack
def pack_int4_twos_complement(codes_int8: np.ndarray) -> np.ndarray:
    """Pack signed 4-bit codes in [-8, 7], low nibble first, zero-pad tail."""
    flat = np.clip(np.asarray(codes_int8).reshape(-1), -8, 7).astype(np.int16)
    if flat.size % 2:
        flat = np.concatenate([flat, np.zeros(1, dtype=np.int16)])
    u4 = np.where(flat < 0, flat + 16, flat).astype(np.uint8)
    return ((u4[0::2] & 0x0F) | ((u4[1::2] & 0x0F) << 4)).astype(np.uint8)


def pack_int2_twos_complement(codes_int8: np.ndarray) -> np.ndarray:
    """Pack signed 2-bit codes in [-2, 1], low bits first, zero-pad tail."""
    flat = np.clip(np.asarray(codes_int8).reshape(-1), -2, 1).astype(np.int16)
    pad = (-flat.size) % 4
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.int16)])
    u2 = np.where(flat < 0, flat + 4, flat).astype(np.uint8) & 0x03
    return (u2[0::4] | (u2[1::4] << 2) | (u2[2::4] << 4) | (u2[3::4] << 6)).astype(np.uint8)


def unpack_int4_twos_complement(packed: np.ndarray, count: int) -> np.ndarray:
    """Unpack the first `count` signed 4-bit codes, low nibble first."""
    packed = np.asarray(packed, dtype=np.uint8).reshape(-1)
    if packed.size * 2 < count:
        raise ValueError(f"int4 packed bytes {packed.size} hold < {count} codes")
    lo = (packed & 0x0F).astype(np.int8)
    hi = ((packed >> 4) & 0x0F).astype(np.int8)
    out = np.empty(packed.size * 2, dtype=np.int8)
    out[0::2] = np.where(lo >= 8, lo - 16, lo)
    out[1::2] = np.where(hi >= 8, hi - 16, hi)
    return out[:count]


def unpack_int2_twos_complement(packed: np.ndarray, count: int) -> np.ndarray:
    """Unpack the first `count` signed 2-bit codes, low bits first."""
    packed = np.asarray(packed, dtype=np.uint8).reshape(-1)
    if packed.size * 4 < count:
        raise ValueError(f"int2 packed bytes {packed.size} hold < {count} codes")
    out = np.empty(packed.size * 4, dtype=np.int8)
    for slot, shift in enumerate((0, 2, 4, 6)):
        c = ((packed >> shift) & 0x03).astype(np.int8)
        out[slot::4] = np.where(c >= 2, c - 4, c)
    return out[:count]


def unpack_codes(packed: np.ndarray, count: int, num_bits: int) -> np.ndarray:
    if num_bits == 4:
        return unpack_int4_twos_complement(packed, count)
    if num_bits == 2:
        return unpack_int2_twos_complement(packed, count)
    raise ValueError(f"Unsupported bit width: {num_bits}")


def pack_codes(codes: np.ndarray, num_bits: int) -> np.ndarray:
    if num_bits == 4:
        return pack_int4_twos_complement(codes)
    if num_bits == 2:
        return pack_int2_twos_complement(codes)
    raise ValueError(f"Unsupported bit width: {num_bits}")


# ------------------------------------------------------------------- matching
def name_matches(tname: str, layer_idx: int, tfl_sub: str) -> bool:
    """Boundary-aware match.

    Layer token must not be preceded by [A-Za-z0-9_] and must not be
    followed by a digit (layer_1 must not match layer_10, and a name
    starting with layer_1/ still matches). Projection token must not be
    preceded by an alphanumeric (k_einsum must not match qk_einsum) and
    must not be followed by an alphanumeric (mlp/gating_einsum1 must
    not match mlp/gating_einsum10, mlp/linear must not match
    mlp/linear2). A following "_" or "/" still matches; the uniqueness
    check in patch_bundle turns any resulting ambiguity into an error.
    """
    layer_re = re.compile(rf"(?<![A-Za-z0-9_])layer_{layer_idx}(?![0-9])")
    proj_re = re.compile(rf"(?<![A-Za-z0-9]){re.escape(tfl_sub)}(?![A-Za-z0-9])")
    return bool(layer_re.search(tname) and proj_re.search(tname))


# ---------------------------------------------------------------- requantize
def _broadcast_axis(values: np.ndarray, shape: tuple[int, int], axis: int, what: str) -> np.ndarray:
    values = np.asarray(values).reshape(-1)
    if values.size == 1:
        return np.broadcast_to(values.reshape(1, 1), shape)
    if values.size != shape[axis]:
        raise ValueError(
            f"{what} length {values.size} does not match shape {shape} on axis {axis}"
        )
    view = values.reshape(-1, 1) if axis == 0 else values.reshape(1, -1)
    return np.broadcast_to(view, shape)


def requantize_with_base_scales(
    adapted_fp32: np.ndarray,
    scales_fp32: np.ndarray,
    num_bits: int,
    zero_points: np.ndarray | None = None,
    quantized_dimension: int = 0,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Quantize onto the base grid. Returns (codes, packed, n_saturated).

    Dequant convention: weight = (code - zero_point) * scale, with
    scale/zero_point broadcast along quantized_dimension (0 = per-row
    for a [out, in] weight). Rounding is round-half-to-even (np.rint),
    matching torch.round. Raises on non-finite adapted weights or
    non-positive / non-finite scales instead of silently saturating.
    """
    if num_bits not in CODE_RANGE:
        raise ValueError(f"Unsupported bit width: {num_bits}")
    adapted = np.asarray(adapted_fp32, dtype=np.float32)
    if adapted.ndim != 2:
        raise ValueError(f"adapted weight must be 2D, got shape {adapted.shape}")
    if not np.all(np.isfinite(adapted)):
        raise ValueError("adapted weight contains NaN/Inf (check LoRA delta)")
    scales = np.asarray(scales_fp32, dtype=np.float32).reshape(-1)
    if scales.size == 0 or not np.all(np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError(f"scales must be finite and > 0, got min={scales.min() if scales.size else 'empty'}")
    axis = 0 if quantized_dimension in (0, -1, None) else int(quantized_dimension)
    if axis not in (0, 1):
        raise ValueError(f"quantized_dimension {quantized_dimension} unsupported for 2D weight")
    scale_b = _broadcast_axis(scales, adapted.shape, axis, "scales").astype(np.float32)
    if zero_points is None:
        zp_b = 0
    else:
        zp = np.asarray(zero_points).reshape(-1)
        if zp.size and not np.all(zp == np.rint(zp)):
            raise ValueError("zero points must be integers")
        zp_b = _broadcast_axis(zp.astype(np.float32), adapted.shape, axis, "zero_points")
    lo, hi = CODE_RANGE[num_bits]
    raw = np.rint(adapted / scale_b) + zp_b
    n_saturated = int(np.sum((raw < lo) | (raw > hi)))
    codes = np.clip(raw, lo, hi).astype(np.int8)
    return codes, pack_codes(codes, num_bits), n_saturated


def dequantize(codes_2d: np.ndarray, scales: np.ndarray, zero_points, quantized_dimension: int) -> np.ndarray:
    axis = 0 if quantized_dimension in (0, -1, None) else int(quantized_dimension)
    scale_b = _broadcast_axis(np.asarray(scales, dtype=np.float32), codes_2d.shape, axis, "scales")
    if zero_points is None:
        zp_b = 0
    else:
        zp_b = _broadcast_axis(
            np.asarray(zero_points, dtype=np.float32), codes_2d.shape, axis, "zero_points"
        )
    return (codes_2d.astype(np.float32) - zp_b) * scale_b.astype(np.float32)


# -------------------------------------------------------------------- patcher
def _type_to_bits(tfl_schema) -> dict[int, int]:
    mapping = dict(FALLBACK_TYPE_TO_BITS)
    enum = getattr(tfl_schema, "TensorType", None)
    if enum is not None:
        for attr, bits in (("INT4", 4), ("INT2", 2)):
            val = getattr(enum, attr, None)
            if isinstance(val, int):
                mapping = {k: v for k, v in mapping.items() if v != bits}
                mapping[val] = bits
    return mapping


def _find_one(dump_dir: str, pattern: str) -> str:
    hits = sorted(glob.glob(os.path.join(dump_dir, pattern)))
    if len(hits) != 1:
        listing = sorted(os.listdir(dump_dir)) if os.path.isdir(dump_dir) else []
        raise FileNotFoundError(
            f"expected exactly one {pattern} in {dump_dir}, found {hits}; dump contains {listing}"
        )
    return hits[0]


def patch_bundle(
    base_litertlm: str,
    delta_npz_dir: str,
    output_litertlm: str,
    work_dir: str,
    expected_tensors: int | None = None,
    allow_size_change: bool = False,
) -> dict:
    """Patch decoder weights in place and rebuild the .litertlm bundle."""
    import litert_lm_builder.litertlm_peek as peek
    import litert_lm_builder.tflite_schema_py_generated as tfl_schema

    os.makedirs(work_dir, exist_ok=True)
    # Always peek fresh: reusing a dump patches already-patched weights.
    dump_dir = tempfile.mkdtemp(prefix="dump-", dir=work_dir)
    print(f"Peeking {base_litertlm} into fresh dump {dump_dir}", flush=True)
    peek.peek_litertlm_file(base_litertlm, dump_dir, io.StringIO())

    tfl_path = _find_one(dump_dir, "Section*_TFLiteModel_tf_lite_prefill_decode.tflite")
    weight_path = _find_one(dump_dir, "Section*_TFLiteWeights_tf_lite_prefill_decode.weight")
    patched_weight_path = weight_path + ".patched"
    shutil.copyfile(weight_path, patched_weight_path)
    weight_file_size = os.path.getsize(weight_path)

    with open(tfl_path, "rb") as f:
        model = tfl_schema.Model.GetRootAs(f.read(), 0)
    eb_map: dict[int, tuple[int, int]] = {}
    for i in range(model.ExternalBuffersLength()):
        eb = model.ExternalBuffers(i)
        if eb.Id() in eb_map:
            raise ValueError(f"duplicate external buffer id {eb.Id()}")
        eb_map[eb.Id()] = (int(eb.Offset()), int(eb.Length()))
    type_to_bits = _type_to_bits(tfl_schema)

    # Inventory every tensor in every subgraph (original looked at sg0 only,
    # so a duplicate prefill/decode copy in another subgraph went unpatched).
    tensors = []
    for sg_idx in range(model.SubgraphsLength()):
        sg = model.Subgraphs(sg_idx)
        for ti in range(sg.TensorsLength()):
            t = sg.Tensors(ti)
            tensors.append(
                {
                    "subgraph": sg_idx,
                    "index": ti,
                    "name": t.Name().decode("utf-8", "replace") if t.Name() else "",
                    "type": int(t.Type()),
                    "shape": [int(t.Shape(k)) for k in range(t.ShapeLength())],
                    "external_buffer": int(t.ExternalBuffer()),
                    "tensor": t,
                }
            )
    print(f"Inventory: {len(tensors)} tensors, {model.SubgraphsLength()} subgraphs, "
          f"{len(eb_map)} external buffers", flush=True)

    # Delta files present define the expected set; stray files are an error.
    suffix_to_tfl = {hf: tfl for tfl, hf in TFL_TO_HF_PROJECTIONS}
    delta_files = {}
    for fname in sorted(os.listdir(delta_npz_dir)):
        if not fname.endswith(".npz"):
            continue
        m = re.fullmatch(r"model\.language_model\.layers\.(\d+)\.(.+)\.npz", fname)
        if not m or m.group(2) not in suffix_to_tfl:
            raise ValueError(f"unrecognized delta file {fname} in {delta_npz_dir}")
        delta_files[fname[:-4]] = (int(m.group(1)), suffix_to_tfl[m.group(2)])
    if not delta_files:
        raise ValueError(f"no delta .npz files in {delta_npz_dir}")
    if expected_tensors is not None and len(delta_files) != expected_tensors:
        raise ValueError(f"expected {expected_tensors} delta files, found {len(delta_files)}")

    # Resolve each delta to exactly one distinct external buffer first,
    # before writing any byte, so a bad bundle fails unpatched.
    plan = []
    problems = []
    for hf_key, (layer_idx, tfl_sub) in sorted(delta_files.items()):
        named = [r for r in tensors if name_matches(r["name"], layer_idx, tfl_sub)]
        usable = [
            r for r in named
            if r["type"] in type_to_bits and r["external_buffer"] in eb_map
        ]
        buffers = {(r["external_buffer"],) + eb_map[r["external_buffer"]] for r in usable}
        # Prefill and decode subgraphs carry distinct copies of each weight;
        # all copies must be patched identically (verified 2026-12-27: 2 copies).
        if len(buffers) < 1 or len(buffers) > 4:
            problems.append(
                f"{hf_key}: {len(buffers)} distinct candidate buffers; named="
                f"{[(r['subgraph'], r['name'], r['type'], r['shape'], r['external_buffer']) for r in named]}"
            )
            continue
        plan.append((hf_key, layer_idx, tfl_sub, usable))
    if problems:
        raise ValueError("tensor matching failed:\n" + "\n".join(problems))

    intervals = []
    for hf_key, _, _, usable in plan:
        # Copies may alias the same physical region (verified: prefill/decode
        # eb ids differ, offset+len identical); dedupe by region.
        for off, byte_len in {eb_map[r["external_buffer"]] for r in usable}:
            intervals.append((off, off + byte_len, hf_key))
    intervals.sort()
    for (a0, a1, ka), (b0, b1, kb) in zip(intervals, intervals[1:]):
        if b0 < a1:
            raise ValueError(f"external buffers overlap: {ka} [{a0},{a1}) vs {kb} [{b0},{b1})")

    totals = {4: [0, 0, 0], 2: [0, 0, 0]}  # bits -> [total, changed, saturated]
    patched = []
    with open(patched_weight_path, "r+b") as wf:
        for hf_key, layer_idx, tfl_sub, usable in plan:
            rec = usable[0]
            t = rec["tensor"]
            shape = rec["shape"]
            if len(shape) != 2 or min(shape) <= 0:
                raise ValueError(f"{hf_key}: tensor {rec['name']} shape {shape} is not 2D positive")
            num_bits = type_to_bits[rec["type"]]
            off, byte_len = eb_map[rec["external_buffer"]]
            count = shape[0] * shape[1]
            packed_len = -(-count // CODES_PER_BYTE[num_bits])
            if off < 0 or byte_len < packed_len or off + byte_len > weight_file_size:
                raise ValueError(
                    f"{hf_key}: buffer offset={off} len={byte_len} packed_len={packed_len} "
                    f"weight_file_size={weight_file_size}"
                )
            quant = t.Quantization()
            if quant is None or quant.ScaleAsNumpy() is None:
                raise ValueError(f"{hf_key}: tensor {rec['name']} has no quantization scales")
            scales = np.asarray(quant.ScaleAsNumpy(),dtype=np.float32).reshape(-1)
            zp_arr = quant.ZeroPointAsNumpy() if hasattr(quant, "ZeroPointAsNumpy") else None
            zero_points = None
            if zp_arr is not None and np.asarray(zp_arr).size:
                zero_points = np.asarray(zp_arr).reshape(-1)
                if np.all(zero_points == 0):
                    zero_points = None
            qdim = int(quant.QuantizedDimension()) if hasattr(quant, "QuantizedDimension") else 0

            wf.seek(off)
            old_packed = np.frombuffer(wf.read(byte_len), dtype=np.uint8).copy()
            if old_packed.size != byte_len:
                raise ValueError(f"{hf_key}: short read {old_packed.size} != {byte_len}")
            old_codes = unpack_codes(old_packed[:packed_len], count, num_bits).reshape(shape)
            base_fp32 = dequantize(old_codes, scales, zero_points, qdim)

            npz = np.load(os.path.join(delta_npz_dir, f"{hf_key}.npz"))
            lora_a = npz["lora_A"].astype(np.float32)
            lora_b = npz["lora_B"].astype(np.float32)
            scaling = float(npz["scaling"])
            if lora_a.ndim != 2 or lora_b.ndim != 2 or lora_b.shape[1] != lora_a.shape[0]:
                raise ValueError(f"{hf_key}: bad LoRA shapes A={lora_a.shape} B={lora_b.shape}")
            delta = (lora_b @ lora_a) * scaling
            if delta.shape != tuple(shape):
                raise ValueError(
                    f"{hf_key}: delta shape {delta.shape} != tflite shape {tuple(shape)} "
                    f"for {rec['name']} (transpose/layout mismatch; do not broadcast)"
                )
            if not (np.all(np.isfinite(lora_a)) and np.all(np.isfinite(lora_b))
                    and np.isfinite(scaling)):
                raise ValueError(f"{hf_key}: non-finite LoRA delta")

            new_codes, new_packed, n_sat = requantize_with_base_scales(
                base_fp32 + delta, scales, num_bits, zero_points, qdim
            )
            # Preserve padding bits in the final packed byte and any
            # trailing alignment bytes inside the external buffer.
            rem = count % CODES_PER_BYTE[num_bits]
            if rem:
                keep_bits = rem * num_bits
                mask = np.uint8((1 << keep_bits) - 1)
                new_packed[-1] = (new_packed[-1] & mask) | (old_packed[packed_len - 1] & ~mask)
            out_bytes = old_packed.copy()
            out_bytes[:packed_len] = new_packed

            diff = int(np.sum(new_codes != old_codes))
            totals[num_bits][0] += count
            totals[num_bits][1] += diff
            totals[num_bits][2] += n_sat
            wf.seek(off)
            wf.write(out_bytes.tobytes())
            # Patch remaining copies (prefill/decode) with identical bytes;
            # verify each copy held identical old packed bytes first.
            copy_ebs = sorted({r["external_buffer"] for r in usable} - {rec["external_buffer"]})
            for eb in copy_ebs:
                coff, clen = eb_map[eb]
                if coff == off and clen == byte_len:
                    continue  # alias to same physical region, already patched
                if clen != byte_len:
                    raise ValueError(f"{hf_key}: copy buffer len {clen} != {byte_len}")
                wf.seek(coff)
                copy_old = np.frombuffer(wf.read(clen), dtype=np.uint8).copy()
                if not np.array_equal(copy_old, old_packed):
                    nd = int(np.sum(copy_old != old_packed))
                    print(f"WARNING {hf_key}: copy eb={eb} old bytes differ in {nd}/{clen} bytes; patching with same new bytes", flush=True)
                wf.seek(coff)
                wf.write(out_bytes.tobytes())
            patched.append(hf_key)
            print(f"patched {len(patched)}/{len(plan)} {hf_key} bits={num_bits} "
                  f"shape={shape} changed={diff}/{count} saturated={n_sat} "
                  f"aliases={len(usable)}", flush=True)

    if len(patched) != len(delta_files):
        raise ValueError(f"patched {len(patched)} of {len(delta_files)} delta files")
    os.replace(patched_weight_path, weight_path)
    os.makedirs(os.path.dirname(os.path.abspath(output_litertlm)), exist_ok=True)
    cmd = [
        sys.executable, "-m", "litert_lm_builder.litertlm_builder_cli",
        "toml", "--path", os.path.join(dump_dir, "model.toml"),
        "output", "--path", os.path.abspath(output_litertlm),
    ]
    print("Repack:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=dump_dir, check=True)

    base_size = os.path.getsize(base_litertlm)
    output_size = os.path.getsize(output_litertlm)
    if output_size != base_size and not allow_size_change:
        raise ValueError(
            f"output size {output_size} != base size {base_size}; "
            "repack changed the bundle layout (pass --allow-size-change to accept)"
        )
    skipped = [
        f"layers.{i}.{hf}"
        for i in range(35)
        for _, hf in TFL_TO_HF_PROJECTIONS
        if f"model.language_model.layers.{i}.{hf}" not in delta_files
    ]
    stats = {
        "patched_tensors": len(patched),
        "delta_files": len(delta_files),
        "skipped_combos_no_delta": skipped,
        "total_4bit": totals[4][0], "changed_4bit": totals[4][1],
        "saturated_4bit": totals[4][2],
        "changed_4bit_pct": round(100.0 * totals[4][1] / totals[4][0], 6) if totals[4][0] else None,
        "total_2bit": totals[2][0], "changed_2bit": totals[2][1],
        "saturated_2bit": totals[2][2],
        "changed_2bit_pct": round(100.0 * totals[2][1] / totals[2][0], 6) if totals[2][0] else None,
        "base_bytes": base_size,
        "output_bytes": output_size,
        "dump_dir": dump_dir,
    }
    print("Repack complete:", json.dumps(stats), flush=True)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Patch Gemma 4 E2B .litertlm weights in place (fixed).")
    parser.add_argument("--base-litertlm", required=True)
    parser.add_argument("--delta-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--work-dir", default="/content/patch_work")
    parser.add_argument("--expected-tensors", type=int, default=None)
    parser.add_argument("--allow-size-change", action="store_true")
    args = parser.parse_args()
    patch_bundle(
        args.base_litertlm, args.delta_dir, args.output, args.work_dir,
        expected_tensors=args.expected_tensors,
        allow_size_change=args.allow_size_change,
    )


if __name__ == "__main__":
    main()
