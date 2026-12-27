#!/usr/bin/env python3
"""Export the exact INT4/INT2 weight grid of a base .litertlm for STE training.

Run on Colab (needs litert_lm_builder, from the litert-lm package):

  python3 export_grid.py \
      --base-litertlm /content/base_litertlm/gemma-4-E2B-it.litertlm \
      --out-dir /content/grid_e2b \
      --work-dir /content/grid_work

For each of the 205 decoder projections it writes <hf_key>.npz with:
  codes        int8   [out, in]   signed codes in [-8,7] / [-2,1]
  scales       float32 [n]        per-row (axis = quantized_dimension)
  zero_points  int64  [n]         (empty array when absent / all zero)
  shape        int64  [2]
  bits         int64  scalar
  tensor_name, hf_key  strings
plus manifest.json (per-tensor name, hf_key, bits, shape, scale stats,
code histogram extremes, buffer offset/length, sha256 of packed bytes)
and a summary. The STE trainer dequantizes as
  weight = (codes - zero_point) * scale   (broadcast along qdim)
and must round half-to-even and clip to the code range to match the
patcher exactly.

Unlike the original patcher, ambiguity fails loud: if a (layer,
projection) combo matches more than one distinct external buffer, or a
combo that should exist matches none, the export aborts after listing
every problem. Pass --allow-ambiguous only to inspect, never to train.

Progress prints with elapsed time throughout. The peek dump is always
fresh (a reused dump can contain already-patched weights).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import os
import re
import sys
import time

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
FALLBACK_TYPE_TO_BITS = {17: 4, 19: 2}
CODES_PER_BYTE = {4: 2, 2: 4}
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    total = os.path.getsize(path)
    done = 0
    with open(path, "rb") as f:
        while chunk := f.read(64 << 20):
            h.update(chunk)
            done += len(chunk)
            if done % (512 << 20) < (64 << 20):
                log(f"  sha256 {path}: {done}/{total} bytes")
    return h.hexdigest()


def unpack_codes(packed: np.ndarray, count: int, num_bits: int) -> np.ndarray:
    """Pad-aware unpack, low nibble/bits first (patcher convention)."""
    packed = np.asarray(packed, dtype=np.uint8).reshape(-1)
    if num_bits == 4:
        out = np.empty(packed.size * 2, dtype=np.int8)
        lo = (packed & 0x0F).astype(np.int8)
        hi = ((packed >> 4) & 0x0F).astype(np.int8)
        out[0::2] = np.where(lo >= 8, lo - 16, lo)
        out[1::2] = np.where(hi >= 8, hi - 16, hi)
        return out[:count]
    out = np.empty(packed.size * 4, dtype=np.int8)
    for slot, shift in enumerate((0, 2, 4, 6)):
        c = ((packed >> shift) & 0x03).astype(np.int8)
        out[slot::4] = np.where(c >= 2, c - 4, c)
    return out[:count]


def pack_codes(codes: np.ndarray, num_bits: int) -> np.ndarray:
    flat = np.asarray(codes).reshape(-1).astype(np.int16)
    if num_bits == 4:
        flat = np.clip(flat, -8, 7)
        if flat.size % 2:
            flat = np.concatenate([flat, [0]])
        u = np.where(flat < 0, flat + 16, flat).astype(np.uint8)
        return ((u[0::2] & 0x0F) | ((u[1::2] & 0x0F) << 4)).astype(np.uint8)
    flat = np.clip(flat, -2, 1)
    pad = (-flat.size) % 4
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.int16)])
    u = np.where(flat < 0, flat + 4, flat).astype(np.uint8) & 0x03
    return (u[0::4] | (u[1::4] << 2) | (u[2::4] << 4) | (u[3::4] << 6)).astype(np.uint8)


def loose_matches(tname: str, layer_idx: int, tfl_sub: str) -> bool:
    """Original patcher predicate, kept for comparison reporting."""
    return f"/layer_{layer_idx}/" in tname and tfl_sub in tname


def strict_matches(tname: str, layer_idx: int, tfl_sub: str) -> bool:
    layer_re = re.compile(rf"(?<![A-Za-z0-9_])layer_{layer_idx}(?![0-9])")
    proj_re = re.compile(rf"(?<![A-Za-z0-9]){re.escape(tfl_sub)}(?![A-Za-z0-9])")
    return bool(layer_re.search(tname) and proj_re.search(tname))


def load_inventory(base_litertlm: str, work_dir: str):
    """Peek fresh and inventory all tensors in all subgraphs."""
    import litert_lm_builder.litertlm_peek as peek
    import litert_lm_builder.tflite_schema_py_generated as tfl_schema

    os.makedirs(work_dir, exist_ok=True)
    dump_dir = os.path.join(work_dir, f"dump-{os.getpid()}-{int(time.time())}")
    os.makedirs(dump_dir)
    log(f"Peeking {base_litertlm} -> {dump_dir} (fresh dump, never reused)")
    peek.peek_litertlm_file(base_litertlm, dump_dir, io.StringIO())
    log(f"Dump contents: {sorted(os.listdir(dump_dir))}")

    def find_one(pattern: str) -> str:
        hits = sorted(glob.glob(os.path.join(dump_dir, pattern)))
        if len(hits) != 1:
            raise FileNotFoundError(f"expected one {pattern}, found {hits}")
        return hits[0]

    tfl_path = find_one("Section*_TFLiteModel_tf_lite_prefill_decode.tflite")
    weight_path = find_one("Section*_TFLiteWeights_tf_lite_prefill_decode.weight")
    log(f"TFLite section: {os.path.basename(tfl_path)} ({os.path.getsize(tfl_path)} bytes)")
    log(f"Weights section: {os.path.basename(weight_path)} ({os.path.getsize(weight_path)} bytes)")

    with open(tfl_path, "rb") as f:
        model = tfl_schema.Model.GetRootAs(f.read(), 0)
    eb_map = {}
    for i in range(model.ExternalBuffersLength()):
        eb = model.ExternalBuffers(i)
        if eb.Id() in eb_map:
            raise ValueError(f"duplicate external buffer id {eb.Id()}")
        eb_map[int(eb.Id())] = (int(eb.Offset()), int(eb.Length()))

    type_to_bits = dict(FALLBACK_TYPE_TO_BITS)
    enum = getattr(tfl_schema, "TensorType", None)
    if enum is not None:
        for attr, bits in (("INT4", 4), ("INT2", 2)):
            val = getattr(enum, attr, None)
            log(f"TensorType.{attr} = {val}")
            if isinstance(val, int):
                type_to_bits = {k: v for k, v in type_to_bits.items() if v != bits}
                type_to_bits[val] = bits

    tensors = []
    for sg_idx in range(model.SubgraphsLength()):
        sg = model.Subgraphs(sg_idx)
        for ti in range(sg.TensorsLength()):
            t = sg.Tensors(ti)
            quant = t.Quantization()
            scales = None
            zero_points = None
            qdim = None
            if quant is not None:
                if quant.ScaleAsNumpy() is not None:
                    scales = np.asarray(quant.ScaleAsNumpy(),dtype=np.float32).reshape(-1)
                if hasattr(quant, "ZeroPointAsNumpy") and quant.ZeroPointAsNumpy() is not None:
                    zero_points = np.asarray(quant.ZeroPointAsNumpy()).reshape(-1)
                if hasattr(quant, "QuantizedDimension"):
                    qdim = int(quant.QuantizedDimension())
            tensors.append({
                "subgraph": sg_idx, "index": ti,
                "name": t.Name().decode("utf-8", "replace") if t.Name() else "",
                "type": int(t.Type()),
                "shape": [int(t.Shape(k)) for k in range(t.ShapeLength())],
                "external_buffer": int(t.ExternalBuffer()),
                "scales": scales, "zero_points": zero_points, "qdim": qdim,
            })
    type_hist: dict[int, int] = {}
    for r in tensors:
        type_hist[r["type"]] = type_hist.get(r["type"], 0) + 1
    log(f"Inventory: {len(tensors)} tensors, {model.SubgraphsLength()} subgraphs, "
        f"{len(eb_map)} external buffers, type histogram {sorted(type_hist.items())}")
    return dump_dir, weight_path, eb_map, type_to_bits, tensors


def resolve(tensors, eb_map, type_to_bits, allow_ambiguous: bool):
    """Resolve 35x7 combos; return (selected, problems, skipped)."""
    selected, problems, skipped = {}, [], []
    for layer_idx in range(35):
        for tfl_sub, hf_suffix in TFL_TO_HF_PROJECTIONS:
            hf_key = f"model.language_model.layers.{layer_idx}.{hf_suffix}"
            loose = [r for r in tensors if loose_matches(r["name"], layer_idx, tfl_sub)]
            strict = [r for r in tensors if strict_matches(r["name"], layer_idx, tfl_sub)]
            usable = [r for r in strict
                      if r["type"] in type_to_bits and r["external_buffer"] in eb_map]
            buffers = {(r["external_buffer"],) + eb_map[r["external_buffer"]] for r in usable}
            if len(buffers) == 1:
                selected[hf_key] = usable[0]
                if len(usable) > 1:
                    log(f"NOTE {hf_key}: {len(usable)} alias tensors share one buffer: "
                        f"{[r['name'] for r in usable]}")
            elif len(buffers) == 0:
                # No tensor: expected for KV-shared k/v layers. Recorded as
                # skipped; the caller checks the total against --expected.
                skipped.append(hf_key)
                if loose or strict:
                    problems.append(
                        f"{hf_key}: name matches exist but none usable "
                        f"(loose={[(r['name'], r['type'], r['external_buffer']) for r in loose]}, "
                        f"strict={[(r['name'], r['type'], r['external_buffer']) for r in strict]})"
                    )
            else:
                msg = (f"{hf_key}: {len(buffers)} distinct candidate buffers: "
                       f"{[(r['subgraph'], r['name'], r['type'], r['shape'], r['external_buffer']) for r in usable]}")
                if allow_ambiguous:
                    log(f"WARNING (--allow-ambiguous, first wins): {msg}")
                    selected[hf_key] = usable[0]
                else:
                    problems.append(msg)
    return selected, problems, skipped


def main() -> int:
    parser = argparse.ArgumentParser(description="Export INT4/INT2 grid from base .litertlm.")
    parser.add_argument("--base-litertlm", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--work-dir", default="/content/grid_work")
    parser.add_argument("--expected", type=int, default=205)
    parser.add_argument("--allow-ambiguous", action="store_true")
    parser.add_argument("--compress", action="store_true",
                        help="savez_compressed (smaller, slower) instead of savez")
    args = parser.parse_args()

    if os.path.isdir(args.out_dir) and os.listdir(args.out_dir):
        log(f"ERROR: --out-dir {args.out_dir} is not empty; refusing to mix grids")
        return 2
    os.makedirs(args.out_dir, exist_ok=True)

    dump_dir, weight_path, eb_map, type_to_bits, tensors = load_inventory(
        args.base_litertlm, args.work_dir
    )
    selected, problems, skipped = resolve(tensors, eb_map, type_to_bits, args.allow_ambiguous)
    log(f"Resolved {len(selected)} tensors, {len(skipped)} combos with no tensor, "
        f"{len(problems)} problems")
    log(f"Skipped combos (expect 40 = k/v on 20 KV-shared layers): {skipped}")
    if problems:
        for p in problems:
            log(f"PROBLEM: {p}")
        return 1
    if len(selected) != args.expected:
        log(f"ERROR: resolved {len(selected)} != expected {args.expected}; "
            "inspect skipped list and unmatched inventory in manifest before training")
        # Still write manifest inventory below for diagnosis, but no npz grid
        # is trustworthy. Exit after manifest.
        write_manifest(args, dump_dir, weight_path, tensors, selected, skipped,
                       [], eb_map, type_to_bits)
        return 1

    # Overlap check across selected buffers.
    intervals = sorted(
        (eb_map[r["external_buffer"]][0],
         eb_map[r["external_buffer"]][0] + eb_map[r["external_buffer"]][1], k)
        for k, r in selected.items()
    )
    for (a0, a1, ka), (b0, b1, kb) in zip(intervals, intervals[1:]):
        if b0 < a1:
            log(f"ERROR: buffers overlap: {ka} [{a0},{a1}) vs {kb} [{b0},{b1})")
            return 1

    entries = []
    weight_size = os.path.getsize(weight_path)
    save = np.savez_compressed if args.compress else np.savez
    with open(weight_path, "rb") as wf:
        for n, (hf_key, rec) in enumerate(sorted(selected.items()), 1):
            shape = rec["shape"]
            if len(shape) != 2 or min(shape) <= 0:
                log(f"ERROR: {hf_key} shape {shape} is not 2D positive ({rec['name']})")
                return 1
            num_bits = type_to_bits[rec["type"]]
            off, byte_len = eb_map[rec["external_buffer"]]
            count = shape[0] * shape[1]
            packed_len = -(-count // CODES_PER_BYTE[num_bits])
            if off < 0 or byte_len < packed_len or off + byte_len > weight_size:
                log(f"ERROR: {hf_key} buffer off={off} len={byte_len} packed={packed_len} "
                    f"file={weight_size}")
                return 1
            wf.seek(off)
            packed = np.frombuffer(wf.read(byte_len), dtype=np.uint8).copy()
            codes = unpack_codes(packed[:packed_len], count, num_bits).reshape(shape)
            # Roundtrip: repacked codes must reproduce the packed bytes,
            # except possibly padding bits in the final byte.
            repacked = pack_codes(codes, num_bits)
            rem = count % CODES_PER_BYTE[num_bits]
            if rem:
                mask = np.uint8((1 << (rem * num_bits)) - 1)
                roundtrip_ok = bool(
                    np.array_equal(repacked[:-1], packed[:packed_len - 1])
                    and (repacked[-1] & mask) == (packed[packed_len - 1] & mask)
                )
                padding_nonzero = bool(packed[packed_len - 1] & ~mask)
            else:
                roundtrip_ok = bool(np.array_equal(repacked, packed[:packed_len]))
                padding_nonzero = False
            scales = rec["scales"] if rec["scales"] is not None else np.array([], dtype=np.float32)
            zp = rec["zero_points"]
            zp_out = zp.astype(np.int64) if zp is not None and zp.size else np.array([], dtype=np.int64)
            save(
                os.path.join(args.out_dir, f"{hf_key}.npz"),
                codes=codes, scales=scales.astype(np.float32), zero_points=zp_out,
                shape=np.array(shape, dtype=np.int64), bits=np.int64(num_bits),
                tensor_name=np.array(rec["name"]), hf_key=np.array(hf_key),
            )
            lo_code, hi_code = (-8, 7) if num_bits == 4 else (-2, 1)
            entries.append({
                "hf_key": hf_key, "tensor_name": rec["name"],
                "subgraph": rec["subgraph"], "tensor_index": rec["index"],
                "type_code": rec["type"], "bits": num_bits, "shape": shape,
                "params": count, "external_buffer": rec["external_buffer"],
                "offset": off, "byte_len": byte_len, "packed_len": packed_len,
                "trailing_padding_bytes": byte_len - packed_len,
                "padding_bits_nonzero": padding_nonzero,
                "roundtrip_ok": roundtrip_ok,
                "packed_sha256": hashlib.sha256(packed[:packed_len].tobytes()).hexdigest(),
                "quantized_dimension": rec["qdim"],
                "scale_len": int(scales.size),
                "scale_axis_suspect": bool(
                    scales.size not in (1, shape[0]) or (rec["qdim"] not in (0, -1, None))
                ),
                "scale_stats": {
                    "min": float(scales.min()) if scales.size else None,
                    "max": float(scales.max()) if scales.size else None,
                    "mean": float(scales.mean()) if scales.size else None,
                    "median": float(np.median(scales)) if scales.size else None,
                    "std": float(scales.std()) if scales.size else None,
                    "n_zero": int(np.sum(scales == 0)),
                    "n_negative": int(np.sum(scales < 0)),
                    "n_nonfinite": int(np.sum(~np.isfinite(scales))),
                },
                "zero_point_len": int(zp_out.size),
                "zero_point_min": int(zp_out.min()) if zp_out.size else None,
                "zero_point_max": int(zp_out.max()) if zp_out.size else None,
                "code_min": int(codes.min()), "code_max": int(codes.max()),
                "code_extreme_low_count": int(np.sum(codes == lo_code)),
                "code_extreme_high_count": int(np.sum(codes == hi_code)),
            })
            if n % 20 == 0 or n == len(selected):
                log(f"exported {n}/{len(selected)} (last {hf_key} bits={num_bits} shape={shape})")

    write_manifest(args, dump_dir, weight_path, tensors, selected, skipped,
                   entries, eb_map, type_to_bits)
    bad = [e["hf_key"] for e in entries if not e["roundtrip_ok"] or e["scale_axis_suspect"]]
    if bad:
        log(f"ERROR: roundtrip/scale-axis suspects: {bad}")
        return 1
    log(f"DONE: {len(entries)} tensors -> {args.out_dir} "
        f"({sum(e['params'] for e in entries if e['bits'] == 4)} int4 params, "
        f"{sum(e['params'] for e in entries if e['bits'] == 2)} int2 params)")
    return 0


def write_manifest(args, dump_dir, weight_path, tensors, selected, skipped,
                   entries, eb_map, type_to_bits) -> None:
    selected_names = {r["name"] for r in selected.values()}
    unmatched = [
        {"subgraph": r["subgraph"], "name": r["name"], "type": r["type"],
         "shape": r["shape"], "external_buffer": r["external_buffer"]}
        for r in tensors
        if ("einsum" in r["name"] or "mlp/linear" in r["name"])
        and r["name"] not in selected_names
    ]
    manifest = {
        "base_litertlm": os.path.abspath(args.base_litertlm),
        "base_bytes": os.path.getsize(args.base_litertlm),
        "base_sha256": sha256_file(args.base_litertlm),
        "dump_dir": dump_dir,
        "weights_section": os.path.basename(weight_path),
        "weights_section_bytes": os.path.getsize(weight_path),
        "type_to_bits": {str(k): v for k, v in sorted(type_to_bits.items())},
        "grid_convention": "weight = (code - zero_point) * scale, scale broadcast "
                           "along quantized_dimension; round half-to-even; clip "
                           "int4 [-8,7], int2 [-2,1]; low nibble/bits first",
        "expected_tensors": args.expected,
        "exported_tensors": len(entries),
        "skipped_combos_no_tensor": skipped,
        "unmatched_einsum_or_linear_tensors": unmatched,
        "tensors": entries,
    }
    path = os.path.join(args.out_dir, "manifest.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    log(f"Manifest: {path} ({len(entries)} entries, {len(unmatched)} unmatched "
        f"einsum/linear tensors listed for audit)")


if __name__ == "__main__":
    sys.exit(main())
