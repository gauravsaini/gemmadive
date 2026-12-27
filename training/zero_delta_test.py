#!/usr/bin/env python3
"""Zero-delta identity test for the .litertlm patcher (expert Step 0 gate).

Run on Colab (needs litert_lm_builder; --probe also needs litert-lm CLI):

  python3 zero_delta_test.py \
      --base-litertlm /content/base_litertlm/gemma-4-E2B-it.litertlm \
      --patcher /content/patch_litertlm_e2b.py \
      --work-dir /content/zero_delta_work \
      --probe

What it does, with progress prints at every stage:
1. Peeks the base bundle into a FRESH dump and enumerates the 35x7
   (layer, projection) combos, replicating the original patcher's exact
   selection rule (subgraph 0 only, first substring match with an
   external buffer; a wrong-type first match blocks the combo). It also
   reports strict-match candidates, duplicates, scale-axis / zero-point
   suspects, and buffer overlaps, so one run yields the audit evidence.
2. Creates zero LoRA deltas (lora_A [r, in], lora_B [out, r], scaling
   alpha/r) for every resolved tensor, shapes derived from the tflite
   tensors. Expect 205 files; any other count is a FAIL verdict.
3. Runs the patcher as a subprocess with a fresh patch work dir.
4. Compares base vs output: size, sha256, differing-byte count and
   first differing offset; re-peeks the output and compares every
   section file hash (Section18 weights in particular) and the
   model.toml text.
5. With --probe, runs the same greedy prompts through `litert-lm run`
   on base and output and compares the answer lines.

Verdict / exit code:
- PASS (0): patched count == expected, patcher reports 0 changed codes,
  Section18 bytes identical, and (if probed) all probe answers identical.
  Whole-file sha256 identity is reported separately: a toml repack can
  legitimately change metadata/hashes/padding, so whole-file difference
  with identical sections and identical probe outputs still passes the
  expert gate ("SHA-256 identical OR identical outputs"), but is flagged.
- FAIL (1): anything above fails. STOP: fix the patcher before training.
- ERROR (2): script could not run (missing patcher, peek failure, ...).

A zero-delta pass does NOT prove nibble order, element order, transpose
orientation, or scale axis: unpack/repack with a wrong-but-consistent
convention is still the identity, and the base weight cancels. Those
need the HF-correlation check described in laneC_report.md.
"""

from __future__ import annotations

import argparse
import difflib
import glob
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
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
DEFAULT_PROBES = [
    "What is 17 times 3? Answer with just the number.",
    "Name the capital of Australia. Answer with just the city name.",
    "Write the word for the colour of a clear daytime sky. One word only.",
    "What is 100 minus 37? Answer with just the number.",
    "Translate 'thank you' to Hindi in Roman script. Answer with just the phrase.",
]
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def sha256_file(path: str) -> tuple[str, int]:
    h = hashlib.sha256()
    total = os.path.getsize(path)
    done = 0
    last_report = 0
    with open(path, "rb") as f:
        while chunk := f.read(64 << 20):
            h.update(chunk)
            done += len(chunk)
            if done - last_report >= (512 << 20):
                log(f"  sha256 {os.path.basename(path)}: {done}/{total} bytes")
                last_report = done
    return h.hexdigest(), total


def compare_files(a: str, b: str) -> dict:
    """Size, sha256, and (if same size) differing bytes / first diff."""
    sha_a, size_a = sha256_file(a)
    sha_b, size_b = sha256_file(b)
    result = {
        "a": a, "b": b, "size_a": size_a, "size_b": size_b,
        "sha256_a": sha_a, "sha256_b": sha_b,
        "identical": sha_a == sha_b and size_a == size_b,
        "differing_bytes": None, "first_diff_offset": None,
    }
    if size_a == size_b and not result["identical"]:
        diff = 0
        first = None
        offset = 0
        with open(a, "rb") as fa, open(b, "rb") as fb:
            while True:
                ca, cb = fa.read(64 << 20), fb.read(64 << 20)
                if not ca:
                    break
                arr_a = np.frombuffer(ca, dtype=np.uint8)
                arr_b = np.frombuffer(cb, dtype=np.uint8)
                neq = arr_a != arr_b
                if np.any(neq):
                    diff += int(np.sum(neq))
                    if first is None:
                        first = offset + int(np.argmax(neq))
                offset += len(ca)
        result["differing_bytes"] = diff
        result["first_diff_offset"] = first
    return result


def peek_fresh(base: str, work_dir: str, tag: str) -> str:
    import litert_lm_builder.litertlm_peek as peek

    dump_dir = os.path.join(work_dir, f"dump-{tag}-{os.getpid()}-{int(time.time())}")
    os.makedirs(dump_dir)
    log(f"Peeking {base} -> {dump_dir}")
    peek.peek_litertlm_file(base, dump_dir, io.StringIO())
    log(f"Dump {tag} contents: {sorted(os.listdir(dump_dir))}")
    return dump_dir


def find_one(dump_dir: str, pattern: str) -> str:
    hits = sorted(glob.glob(os.path.join(dump_dir, pattern)))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one {pattern} in {dump_dir}, found {hits}")
    return hits[0]


def load_inventory(dump_dir: str):
    import litert_lm_builder.tflite_schema_py_generated as tfl_schema

    tfl_path = find_one(dump_dir, "Section*_TFLiteModel_tf_lite_prefill_decode.tflite")
    weight_path = find_one(dump_dir, "Section*_TFLiteWeights_tf_lite_prefill_decode.weight")
    with open(tfl_path, "rb") as f:
        model = tfl_schema.Model.GetRootAs(f.read(), 0)
    eb_map = {}
    for i in range(model.ExternalBuffersLength()):
        eb = model.ExternalBuffers(i)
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
            scales = zp = qdim = None
            if quant is not None:
                if quant.ScaleAsNumpy() is not None:
                    scales = np.asarray(quant.ScaleAsNumpy(),dtype=np.float32).reshape(-1)
                if hasattr(quant, "ZeroPointAsNumpy") and quant.ZeroPointAsNumpy() is not None:
                    zp = np.asarray(quant.ZeroPointAsNumpy()).reshape(-1)
                if hasattr(quant, "QuantizedDimension"):
                    qdim = int(quant.QuantizedDimension())
            tensors.append({
                "subgraph": sg_idx, "index": ti,
                "name": t.Name().decode("utf-8", "replace") if t.Name() else "",
                "type": int(t.Type()),
                "shape": [int(t.Shape(k)) for k in range(t.ShapeLength())],
                "external_buffer": int(t.ExternalBuffer()),
                "scales": scales, "zero_points": zp, "qdim": qdim,
            })
    type_hist: dict[int, int] = {}
    for r in tensors:
        type_hist[r["type"]] = type_hist.get(r["type"], 0) + 1
    log(f"Inventory: {len(tensors)} tensors, {model.SubgraphsLength()} subgraphs, "
        f"{len(eb_map)} external buffers, type histogram {sorted(type_hist.items())}")
    return weight_path, eb_map, type_to_bits, tensors


def loose_matches(tname: str, layer_idx: int, tfl_sub: str) -> bool:
    return f"/layer_{layer_idx}/" in tname and tfl_sub in tname


def strict_matches(tname: str, layer_idx: int, tfl_sub: str) -> bool:
    layer_re = re.compile(rf"(?<![A-Za-z0-9_])layer_{layer_idx}(?![0-9])")
    proj_re = re.compile(rf"(?<![A-Za-z0-9]){re.escape(tfl_sub)}(?![A-Za-z0-9])")
    return bool(layer_re.search(tname) and proj_re.search(tname))


def enumerate_combos(tensors, eb_map, type_to_bits) -> tuple[dict, list, list]:
    """Replicate original patcher selection; also collect audit warnings."""
    selected, warnings, skipped = {}, [], []
    sg0 = [r for r in tensors if r["subgraph"] == 0]
    for layer_idx in range(35):
        for tfl_sub, hf_suffix in TFL_TO_HF_PROJECTIONS:
            hf_key = f"model.language_model.layers.{layer_idx}.{hf_suffix}"
            # Original: scan sg0 in order; first name match whose external
            # buffer exists decides; wrong type there blocks the combo.
            chosen = None
            blocked_by = None
            for r in sg0:
                if not loose_matches(r["name"], layer_idx, tfl_sub):
                    continue
                if r["external_buffer"] not in eb_map:
                    continue
                if r["type"] not in type_to_bits:
                    blocked_by = r
                    break
                chosen = r
                break
            strict_usable = [
                r for r in tensors
                if strict_matches(r["name"], layer_idx, tfl_sub)
                and r["type"] in type_to_bits and r["external_buffer"] in eb_map
            ]
            strict_buffers = {(r["external_buffer"],) + eb_map[r["external_buffer"]]
                              for r in strict_usable}
            if chosen is None:
                skipped.append(hf_key)
                if blocked_by is not None:
                    warnings.append(
                        f"{hf_key}: original patcher BLOCKED by wrong-type first match "
                        f"{blocked_by['name']} type={blocked_by['type']}")
                elif strict_usable:
                    warnings.append(
                        f"{hf_key}: original patcher misses it, strict match exists: "
                        f"{[r['name'] for r in strict_usable]}")
                continue
            selected[hf_key] = chosen
            if len(strict_buffers) > 1:
                warnings.append(
                    f"{hf_key}: {len(strict_buffers)} distinct strict candidate buffers "
                    f"{[(r['subgraph'], r['name']) for r in strict_usable]}; "
                    f"original patcher patches first sg0 match {chosen['name']}")
            elif strict_usable and all(
                r["external_buffer"] != chosen["external_buffer"] for r in strict_usable
            ):
                warnings.append(
                    f"{hf_key}: original choice {chosen['name']} (eb "
                    f"{chosen['external_buffer']}) differs from strict candidates "
                    f"{[r['name'] for r in strict_usable]}")
            # Scale-axis / zero-point / shape suspects on the chosen tensor.
            shape, scales, zp, qdim = (chosen["shape"], chosen["scales"],
                                       chosen["zero_points"], chosen["qdim"])
            if len(shape) != 2:
                warnings.append(f"{hf_key}: shape {shape} is not 2D ({chosen['name']})")
            elif scales is None or scales.size not in (1, shape[0]):
                warnings.append(
                    f"{hf_key}: scale_len={0 if scales is None else scales.size} "
                    f"vs shape {shape} qdim={qdim}; per-row assumption suspect")
            if qdim not in (0, -1, None):
                warnings.append(f"{hf_key}: quantized_dimension={qdim}, patcher assumes 0")
            if zp is not None and zp.size and np.any(zp != 0):
                warnings.append(
                    f"{hf_key}: nonzero zero_points min={zp.min()} max={zp.max()}; "
                    "patcher ignores zero points (mostly cancels, tie parity flips)")
            if scales is not None and scales.size and (
                np.any(scales <= 0) or not np.all(np.isfinite(scales))
            ):
                warnings.append(f"{hf_key}: non-positive/non-finite scales present")
    # Buffer overlaps among selected.
    intervals = sorted(
        (eb_map[r["external_buffer"]][0],
         eb_map[r["external_buffer"]][0] + eb_map[r["external_buffer"]][1], k)
        for k, r in selected.items()
    )
    for (a0, a1, ka), (b0, b1, kb) in zip(intervals, intervals[1:]):
        if b0 < a1:
            warnings.append(f"selected buffers overlap: {ka} [{a0},{a1}) vs {kb} [{b0},{b1})")
    return selected, warnings, skipped


def run_probes(path: str, probes: list[str], timeout: int) -> list[dict]:
    exe = shutil.which("litert-lm")
    if not exe:
        raise FileNotFoundError("litert-lm CLI not on PATH (pip install litert-lm)")
    results = []
    for i, prompt in enumerate(probes, 1):
        log(f"Probe {i}/{len(probes)} on {os.path.basename(path)}: {prompt!r}")
        proc = subprocess.run(
            [exe, "run", path, f"--prompt={prompt}"],
            capture_output=True, text=True, timeout=timeout,
        )
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        results.append({
            "prompt": prompt, "returncode": proc.returncode,
            "stdout": proc.stdout, "stderr_tail": proc.stderr[-2000:],
            "answer_line": lines[-1] if lines else "",
        })
        log(f"  rc={proc.returncode} answer_line={results[-1]['answer_line']!r}")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-delta patch identity test.")
    parser.add_argument("--base-litertlm", required=True)
    parser.add_argument("--patcher", default=None,
                        help="path to patch_litertlm_e2b.py (or fixed copy)")
    parser.add_argument("--work-dir", default="/content/zero_delta_work")
    parser.add_argument("--expected", type=int, default=205)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--probe", action="store_true", help="run litert-lm probes on both files")
    parser.add_argument("--probe-timeout", type=int, default=600)
    parser.add_argument("--report-json", default=None)
    args = parser.parse_args()

    patcher = args.patcher
    if not patcher:
        for cand in ("patch_litertlm_e2b.py", "/content/patch_litertlm_e2b.py",
                     os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "patch_litertlm_e2b_fixed.py")):
            if os.path.exists(cand):
                patcher = cand
                break
    if not patcher or not os.path.exists(patcher):
        log(f"ERROR: patcher not found (pass --patcher); tried {patcher}")
        return 2
    log(f"Patcher under test: {patcher}")
    os.makedirs(args.work_dir, exist_ok=True)
    run_dir = os.path.join(args.work_dir, f"run-{os.getpid()}-{int(time.time())}")
    os.makedirs(run_dir)
    report: dict = {"base": args.base_litertlm, "patcher": patcher,
                    "expected": args.expected, "run_dir": run_dir, "warnings": []}
    failures: list[str] = []

    # 1. Enumerate.
    base_dump = peek_fresh(args.base_litertlm, run_dir, "base")
    weight_path, eb_map, type_to_bits, tensors = load_inventory(base_dump)
    selected, warnings, skipped = enumerate_combos(tensors, eb_map, type_to_bits)
    report["warnings"] = warnings
    report["skipped_combos"] = skipped
    report["resolved_tensors"] = len(selected)
    log(f"Resolved {len(selected)} tensors (expected {args.expected}); "
        f"{len(skipped)} combos skipped; {len(warnings)} warnings")
    log(f"Skipped combos: {skipped}")
    for w in warnings:
        log(f"WARNING: {w}")
    if len(selected) != args.expected:
        failures.append(f"resolved {len(selected)} tensors != expected {args.expected}")

    # 2. Zero deltas from tflite shapes.
    delta_dir = os.path.join(run_dir, "zero_deltas")
    os.makedirs(delta_dir)
    scaling = np.float32(args.alpha / args.rank)
    for n, (hf_key, rec) in enumerate(sorted(selected.items()), 1):
        shape = rec["shape"]
        if len(shape) != 2:
            failures.append(f"{hf_key}: shape {shape} not 2D, cannot make zero delta")
            continue
        out_f, in_f = shape
        np.savez(
            os.path.join(delta_dir, f"{hf_key}.npz"),
            lora_A=np.zeros((args.rank, in_f), dtype=np.float32),
            lora_B=np.zeros((out_f, args.rank), dtype=np.float32),
            scaling=scaling,
        )
        if n % 50 == 0 or n == len(selected):
            log(f"zero deltas written {n}/{len(selected)}")
    report["delta_files"] = len(os.listdir(delta_dir))

    # 3. Patch with a fresh patch work dir (original reuses dump otherwise).
    output_path = os.path.join(run_dir, "zero_delta_output.litertlm")
    patch_work = os.path.join(run_dir, "patch_work")
    cmd = [sys.executable, patcher, "--base-litertlm", args.base_litertlm,
           "--delta-dir", delta_dir, "--output", output_path,
           "--work-dir", patch_work]
    if "fixed" in os.path.basename(patcher):
        cmd += ["--expected-tensors", str(len(selected))]
    log(f"Running patcher: {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    log(f"Patcher rc={proc.returncode}")
    print(proc.stdout, flush=True)
    if proc.stderr:
        print(proc.stderr[-4000:], flush=True)
    report["patcher_stdout"] = proc.stdout
    report["patcher_returncode"] = proc.returncode
    if proc.returncode != 0:
        failures.append(f"patcher exited {proc.returncode}")
        return finish(report, failures, args, run_dir)
    m = re.search(r"Repack complete: (\{.*\})", proc.stdout)
    if m:
        try:
            stats = json.loads(m.group(1))
            report["patcher_stats"] = stats
            log(f"Patcher stats: {stats}")
            if stats.get("patched_tensors") != len(selected):
                failures.append(
                    f"patcher patched {stats.get('patched_tensors')} != {len(selected)} deltas")
            for key in ("changed_4bit_pct", "changed_2bit_pct"):
                if stats.get(key) not in (0, 0.0, None):
                    failures.append(f"patcher {key}={stats.get(key)} != 0 on zero delta")
            for key in ("changed_4bit", "changed_2bit"):
                if stats.get(key) not in (0, None):
                    failures.append(f"patcher {key}={stats.get(key)} != 0 on zero delta")
        except json.JSONDecodeError:
            warnings.append("could not parse patcher stats JSON")
    else:
        warnings.append("patcher printed no parseable stats line")

    # 4. Whole-file and per-section comparison.
    log("Comparing whole files (base vs zero-delta output)...")
    whole = compare_files(args.base_litertlm, output_path)
    report["whole_file"] = whole
    log(f"Whole file: size {whole['size_a']} vs {whole['size_b']}, "
        f"identical={whole['identical']}, differing_bytes={whole['differing_bytes']}, "
        f"first_diff_offset={whole['first_diff_offset']}")
    log(f"  sha256 base   {whole['sha256_a']}")
    log(f"  sha256 output {whole['sha256_b']}")

    out_dump = peek_fresh(output_path, run_dir, "output")
    section_compare = {}
    base_files = sorted(os.listdir(base_dump))
    out_files = sorted(os.listdir(out_dump))
    if base_files != out_files:
        warnings.append(f"dump file lists differ: base={base_files} output={out_files}")
    for fname in sorted(set(base_files) & set(out_files)):
        cmp = compare_files(os.path.join(base_dump, fname), os.path.join(out_dump, fname))
        section_compare[fname] = cmp
        log(f"Section {fname}: size {cmp['size_a']} vs {cmp['size_b']}, "
            f"identical={cmp['identical']}, differing_bytes={cmp['differing_bytes']}")
    report["sections"] = section_compare
    weights_name = os.path.basename(weight_path)
    weights_cmp = section_compare.get(weights_name)
    if not weights_cmp or not weights_cmp["identical"]:
        failures.append(f"Section18 weights ({weights_name}) not byte-identical on zero delta")
    # model.toml text diff (metadata/hash changes explain whole-file diffs).
    toml_a = os.path.join(base_dump, "model.toml")
    toml_b = os.path.join(out_dump, "model.toml")
    if os.path.exists(toml_a) and os.path.exists(toml_b):
        lines_a = open(toml_a, encoding="utf-8", errors="replace").read().splitlines()
        lines_b = open(toml_b, encoding="utf-8", errors="replace").read().splitlines()
        diff = list(difflib.unified_diff(lines_a, lines_b, "base/model.toml",
                                         "output/model.toml", lineterm=""))
        report["toml_diff_lines"] = len(diff)
        with open(os.path.join(run_dir, "model_toml.diff"), "w", encoding="utf-8") as f:
            f.write("\n".join(diff))
        log(f"model.toml diff: {len(diff)} lines (saved to {run_dir}/model_toml.diff)")
        for ln in diff[:40]:
            log(f"  toml {ln}")

    # 5. Optional probes.
    if args.probe:
        log("Running litert-lm probes on base and output...")
        base_probes = run_probes(args.base_litertlm, DEFAULT_PROBES, args.probe_timeout)
        out_probes = run_probes(output_path, DEFAULT_PROBES, args.probe_timeout)
        report["probes"] = {"base": base_probes, "output": out_probes}
        for bp, op in zip(base_probes, out_probes):
            same = bp["answer_line"] == op["answer_line"] and bp["returncode"] == op["returncode"] == 0
            log(f"Probe {bp['prompt']!r}: base={bp['answer_line']!r} "
                f"output={op['answer_line']!r} identical={same}")
            if not same:
                failures.append(f"probe answer differs: {bp['prompt']!r}")

    return finish(report, failures, args, run_dir)


def finish(report: dict, failures: list[str], args, run_dir: str) -> int:
    report["failures"] = failures
    report["verdict"] = "PASS" if not failures else "FAIL"
    report_path = args.report_json or os.path.join(run_dir, "zero_delta_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    log(f"Report: {report_path}")
    if failures:
        log("VERDICT: FAIL (STOP: fix patcher before any training)")
        for f_ in failures:
            log(f"  FAIL: {f_}")
        return 1
    log("VERDICT: PASS (zero-delta Section18 identical; whole-file identity "
        "and probe identity as reported above)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
