#!/usr/bin/env python3
"""CPU unit tests for repo/training/patch_litertlm_e2b.py (Lane C audit).

Run:  python3 test_patcher_units.py -v
Also pytest-compatible. No litert / Colab needed: the patcher module only
imports numpy at top level.

Two kinds of tests:
- Behaviour tests for the ORIGINAL patcher: correct behaviour is asserted;
  known bugs are pinned with explicit "BUG PIN" assertions (so the suite is
  green and the bug is documented by an executable fact), and desired
  behaviour that the original fails is marked @unittest.expectedFailure.
- Behaviour tests for patch_litertlm_e2b_fixed.py in this directory: the
  desired behaviour must pass there.

Reference unpack below mirrors the inline unpack in the original
patch_bundle (the original has no unpack function to import).
"""

from __future__ import annotations

import importlib.util
import os
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ORIG_PATH = os.environ.get(
    "PATCHER_PATH",
    os.path.join(HERE, "..", "repo", "training", "patch_litertlm_e2b.py"),
)
FIXED_PATH = os.path.join(HERE, "patch_litertlm_e2b_fixed.py")


def load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, os.path.normpath(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


orig = load_module("patch_litertlm_e2b_orig", ORIG_PATH)
fixed = load_module("patch_litertlm_e2b_fixed", FIXED_PATH)
RNG = np.random.default_rng(20261227)


def orig_unpack_int4(old_packed: np.ndarray) -> np.ndarray:
    """Verbatim logic of the original inline int4 unpack."""
    lo = (old_packed & 0x0F).astype(np.int8)
    hi = ((old_packed >> 4) & 0x0F).astype(np.int8)
    lo = np.where(lo >= 8, lo - 16, lo)
    hi = np.where(hi >= 8, hi - 16, hi)
    out = np.empty(old_packed.size * 2, dtype=np.int8)
    out[0::2] = lo
    out[1::2] = hi
    return out


def orig_unpack_int2(old_packed: np.ndarray) -> np.ndarray:
    """Verbatim logic of the original inline int2 unpack."""
    out = np.empty(old_packed.size * 4, dtype=np.int8)
    for slot, shift in enumerate((0, 2, 4, 6)):
        c = ((old_packed >> shift) & 0x03).astype(np.int8)
        out[slot::4] = np.where(c >= 2, c - 4, c)
    return out


def orig_matches(tname: str, layer_idx: int, tfl_sub: str) -> bool:
    """Verbatim predicate of the original tensor search."""
    return f"/layer_{layer_idx}/" in tname and tfl_sub in tname


class TestPackUnpackOriginal(unittest.TestCase):
    def test_int4_known_vector_low_nibble_first(self):
        codes = np.array([-8, -1, 0, 7, 1, -2], dtype=np.int8)
        # lo=-8->8, hi=-1->15 => 0xF8; 0,7 => 0x70; 1,-2->14 => 0xE1
        np.testing.assert_array_equal(
            orig.pack_int4_twos_complement(codes), np.array([0xF8, 0x70, 0xE1], dtype=np.uint8)
        )

    def test_int2_known_vector_low_bits_first(self):
        # [-2,-1,0,1] -> u2 [2,3,0,1] -> 2 | 3<<2 | 0<<4 | 1<<6 = 0x4E
        np.testing.assert_array_equal(
            orig.pack_int2_twos_complement(np.array([-2, -1, 0, 1], dtype=np.int8)),
            np.array([0x4E], dtype=np.uint8),
        )
        # [1,0,-1,-2] -> u2 [1,0,3,2] -> 1 | 0 | 3<<4 | 2<<6 = 0xB1
        np.testing.assert_array_equal(
            orig.pack_int2_twos_complement(np.array([1, 0, -1, -2], dtype=np.int8)),
            np.array([0xB1], dtype=np.uint8),
        )

    def test_int4_exhaustive_byte_roundtrip(self):
        all_bytes = np.arange(256, dtype=np.uint8)
        codes = orig_unpack_int4(all_bytes)
        self.assertEqual(codes.min(), -8)
        self.assertEqual(codes.max(), 7)
        np.testing.assert_array_equal(orig.pack_int4_twos_complement(codes), all_bytes)

    def test_int2_exhaustive_byte_roundtrip(self):
        all_bytes = np.arange(256, dtype=np.uint8)
        codes = orig_unpack_int2(all_bytes)
        self.assertEqual(codes.min(), -2)
        self.assertEqual(codes.max(), 1)
        np.testing.assert_array_equal(orig.pack_int2_twos_complement(codes), all_bytes)

    def test_random_roundtrip_even_counts(self):
        for n in (2, 4, 6, 100, 1536, 6144, 100_000):
            codes4 = RNG.integers(-8, 8, size=n).astype(np.int8)
            np.testing.assert_array_equal(
                orig_unpack_int4(orig.pack_int4_twos_complement(codes4)), codes4
            )
        for n in (4, 8, 100, 1536, 6144, 100_000):  # int2 needs multiple of 4
            codes2 = RNG.integers(-2, 2, size=n).astype(np.int8)
            np.testing.assert_array_equal(
                orig_unpack_int2(orig.pack_int2_twos_complement(codes2)), codes2
            )

    def test_pack_clips_out_of_range_silently(self):
        # BUG PIN (minor): pack clips instead of raising, hiding requant bugs.
        np.testing.assert_array_equal(
            orig.pack_int4_twos_complement(np.array([100, -100], dtype=np.int16)),
            orig.pack_int4_twos_complement(np.array([7, -8], dtype=np.int8)),
        )
        np.testing.assert_array_equal(
            orig.pack_int2_twos_complement(np.array([100, -100], dtype=np.int16)),
            orig.pack_int2_twos_complement(np.array([1, -2], dtype=np.int8)),
        )

    def test_odd_count_pack_broadcasts_tail_into_padding(self):
        # BUG PIN: int4 odd count does not crash; numpy broadcasts the
        # shorter hi-nibble slice, so the padding nibble duplicates
        # element 1's code. Real codes stay in place, padding is garbage.
        packed = orig.pack_int4_twos_complement(np.array([1, 2, 3], dtype=np.int8))
        np.testing.assert_array_equal(packed, np.array([0x21, 0x23], dtype=np.uint8))
        # int2 count 5: second byte padding slots reuse elements 1..3.
        packed2 = orig.pack_int2_twos_complement(np.array([1, 0, -1, 1, 0], dtype=np.int8))
        self.assertEqual(packed2.size, 2)
        np.testing.assert_array_equal(orig_unpack_int2(packed2)[:5], [1, 0, -1, 1, 0])
        self.assertNotEqual(int(packed2[1]) >> 2, 0)  # padding not zero
        # int2 count 3: empty slice broadcasts to zero bytes.
        self.assertEqual(
            orig.pack_int2_twos_complement(np.array([1, 0, -1], dtype=np.int8)).size, 0
        )
        # int2 count 2 (even, not multiple of 4): also zero bytes.
        self.assertEqual(
            orig.pack_int2_twos_complement(np.array([1, 0], dtype=np.int8)).size, 0
        )
        # int4 count 7: slice lengths 4 vs 3 cannot broadcast, crashes.
        with self.assertRaises(ValueError):
            orig.pack_int4_twos_complement(np.zeros(7, dtype=np.int8))

    def test_odd_count_unpack_reshape_crashes(self):
        # BUG PIN: original unpack always yields byte_len*2 (or *4) codes,
        # so reshape(shape) in patch_bundle raises for odd / non-multiple
        # element counts. Real E2B dims are even, so this is latent.
        packed = np.array([0x21, 0x03], dtype=np.uint8)  # 3 int4 codes + pad
        with self.assertRaises(ValueError):
            orig_unpack_int4(packed).reshape((3, 1))
        packed2 = np.array([0x4E, 0x01], dtype=np.uint8)  # 5 int2 codes + pad
        with self.assertRaises(ValueError):
            orig_unpack_int2(packed2).reshape((5, 1))


class TestRequantizeOriginal(unittest.TestCase):
    def test_zero_delta_identity_random(self):
        for bits, lo, hi, pack in (
            (4, -8, 7, orig.pack_int4_twos_complement),
            (2, -2, 1, orig.pack_int2_twos_complement),
        ):
            for shape in ((1, 2), (8, 16), (257, 128), (1536, 512)):
                codes = RNG.integers(lo, hi + 1, size=shape).astype(np.int8)
                scales = np.exp(RNG.uniform(-9, -2, size=shape[0])).astype(np.float32)
                base = codes.astype(np.float32) * scales[:, None]
                new_codes, new_packed = orig.requantize_with_base_scales(base, scales, bits)
                np.testing.assert_array_equal(new_codes, codes)
                np.testing.assert_array_equal(new_packed, pack(codes))

    def test_zero_delta_identity_extreme_codes_and_scales(self):
        codes = np.array([[-8, 7, -8, 7], [7, -8, 0, -1]], dtype=np.int8)
        for s in (1e-6, 1e-3, 0.01, 1.0, 1e3):
            scales = np.array([s, s * 3], dtype=np.float32)
            base = codes.astype(np.float32) * scales[:, None]
            new_codes, _ = orig.requantize_with_base_scales(base, scales, 4)
            np.testing.assert_array_equal(new_codes, codes)

    def test_tiny_scale_breaks_identity(self):
        # BUG PIN: inv_scale uses max(scale, 1e-12); a scale below 1e-12
        # makes requantized codes collapse toward 0. Real scales are
        # ~1e-3, so latent, but there is no assert.
        codes = np.array([[7, -8, 1, 0]], dtype=np.int8)
        scales = np.array([1e-13], dtype=np.float32)
        base = codes.astype(np.float32) * scales[:, None]
        new_codes, _ = orig.requantize_with_base_scales(base, scales, 4)
        self.assertFalse(np.array_equal(new_codes, codes))

    def test_rounding_half_to_even(self):
        scales = np.array([1.0], dtype=np.float32)
        adapted = np.array([[0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, -3.5]], dtype=np.float32)
        codes, _ = orig.requantize_with_base_scales(adapted, scales, 4)
        np.testing.assert_array_equal(codes, [[0, 2, 2, 4, 0, -2, -2, -4]])
        adapted2 = np.array([[0.4999, 0.5001, -0.4999, -0.5001]], dtype=np.float32)
        codes2, _ = orig.requantize_with_base_scales(adapted2, scales, 4)
        np.testing.assert_array_equal(codes2, [[0, 1, 0, -1]])

    def test_saturation_clips_asymmetric_range(self):
        scales = np.array([0.01], dtype=np.float32)
        adapted = np.array([[10.0, -10.0, 0.074, -0.084]], dtype=np.float32)
        codes4, _ = orig.requantize_with_base_scales(adapted, scales, 4)
        np.testing.assert_array_equal(codes4, [[7, -8, 7, -8]])
        codes2, _ = orig.requantize_with_base_scales(adapted, scales, 2)
        np.testing.assert_array_equal(codes2, [[1, -2, 1, -2]])

    def test_nan_delta_becomes_code_zero_silently(self):
        # BUG PIN: NaN -> rint NaN -> clip NaN -> astype(int8) == 0 here.
        # No finite check anywhere in the patcher.
        scales = np.array([0.01], dtype=np.float32)
        adapted = np.array([[np.nan, np.inf, -np.inf]], dtype=np.float32)
        with np.errstate(invalid="ignore"):
            codes, _ = orig.requantize_with_base_scales(adapted, scales, 4)
        np.testing.assert_array_equal(codes, [[0, 7, -8]])

    def test_zero_or_negative_scale_saturates(self):
        # BUG PIN: max(scale, 1e-12) turns a zero/negative scale into a
        # huge positive inverse; any nonzero adapted value saturates.
        for s in (0.0, -0.01):
            scales = np.array([s], dtype=np.float32)
            adapted = np.array([[0.001, -0.001]], dtype=np.float32)
            codes, _ = orig.requantize_with_base_scales(adapted, scales, 4)
            np.testing.assert_array_equal(codes, [[7, -8]])

    def test_per_row_scale_axis_assumption(self):
        # scales broadcast as scales[:, None]: row i uses scales[i].
        scales = np.array([1.0, 0.1], dtype=np.float32)
        adapted = np.array([[1.4, 1.4], [1.4, 1.4]], dtype=np.float32)
        codes, _ = orig.requantize_with_base_scales(adapted, scales, 4)
        np.testing.assert_array_equal(codes, [[1, 1], [7, 7]])  # row1: 14 -> clip 7
        # Per-column scales (len == shape[1] != shape[0]) crash loudly...
        with self.assertRaises(ValueError):
            orig.requantize_with_base_scales(
                np.zeros((2, 3), dtype=np.float32), np.ones(3, dtype=np.float32), 4
            )
        # ...unless the projection is square, where the wrong axis is silent.
        square = np.array([[1.4, 0.0], [1.4, 0.0]], dtype=np.float32)
        codes_sq, _ = orig.requantize_with_base_scales(square, scales, 4)
        np.testing.assert_array_equal(codes_sq, [[1, 0], [7, 0]])

    def test_single_scale_broadcasts(self):
        codes, _ = orig.requantize_with_base_scales(
            np.array([[0.4, 0.6], [-0.6, 2.4]], dtype=np.float32),
            np.array([1.0], dtype=np.float32), 4,
        )
        np.testing.assert_array_equal(codes, [[0, 1], [-1, 2]])


class TestMatchingOriginal(unittest.TestCase):
    def test_layer_trailing_slash_blocks_layer_10_collision(self):
        # The one collision the original does prevent.
        self.assertTrue(orig_matches("a/layer_1/attn/q_einsum", 1, "q_einsum"))
        for other in (10, 11, 19, 21, 100):
            self.assertFalse(orig_matches(f"a/layer_{other}/attn/q_einsum", 1, "q_einsum"))
        self.assertFalse(orig_matches("a/layer_1/attn/q_einsum", 10, "q_einsum"))

    def test_layer_name_shape_misses(self):
        # BUG PIN: names without "/layer_i/" (leading slash and trailing
        # slash both required) never match, and the tensor is silently
        # skipped. Whether real names have this shape is unverified.
        self.assertFalse(orig_matches("layer_1/attn/q_einsum", 1, "q_einsum"))
        self.assertFalse(orig_matches("a/layer_1", 1, "q_einsum"))
        self.assertFalse(orig_matches("a/layer_1.attn/q_einsum", 1, "q_einsum"))
        self.assertFalse(orig_matches("a/layer_1_attn/q_einsum", 1, "q_einsum"))

    def test_projection_substring_collisions(self):
        # BUG PIN: each of these auxiliary-looking names matches a
        # projection substring; first match in tensor order wins.
        self.assertTrue(orig_matches("a/layer_3/attn/qk_einsum", 3, "k_einsum"))
        self.assertTrue(orig_matches("a/layer_3/attn/k_einsum_1", 3, "k_einsum"))
        self.assertTrue(orig_matches("a/layer_3/mlp/gating_einsum10", 3, "mlp/gating_einsum1"))
        self.assertTrue(orig_matches("a/layer_3/mlp/linear_1", 3, "mlp/linear"))
        self.assertTrue(orig_matches("a/layer_3/mlp/linear2", 3, "mlp/linear"))

    def test_gating1_vs_gating2_and_fused(self):
        self.assertFalse(orig_matches("a/layer_3/mlp/gating_einsum2", 3, "mlp/gating_einsum1"))
        self.assertFalse(orig_matches("a/layer_3/mlp/gating_einsum1", 3, "mlp/gating_einsum2"))
        # Fused gate+up tensor (no 1/2 suffix) matches neither: silent skip.
        self.assertFalse(orig_matches("a/layer_3/mlp/gating_einsum", 3, "mlp/gating_einsum1"))
        self.assertFalse(orig_matches("a/layer_3/mlp/gating_einsum", 3, "mlp/gating_einsum2"))

    def test_no_cross_match_among_canonical_names(self):
        canonical = [
            "attn/q_einsum", "attn/k_einsum", "attn/v_einsum",
            "attn/attn_vec_einsum", "mlp/gating_einsum1",
            "mlp/gating_einsum2", "mlp/linear",
        ]
        subs = [s for s, _ in orig.TFL_TO_HF_PROJECTIONS]
        for name in canonical:
            hits = [s for s in subs if s in name]
            self.assertEqual(len(hits), 1, f"{name} matched {hits}")


class TestDeltaOrientation(unittest.TestCase):
    def test_peft_b_at_a_shape(self):
        # PEFT nn.Linear LoRA: lora_A.weight [r, in], lora_B.weight [out, r].
        r, in_f, out_f = 16, 1536, 6144
        a = RNG.normal(size=(r, in_f)).astype(np.float32)
        b = RNG.normal(size=(out_f, r)).astype(np.float32)
        delta = (b @ a) * 2.0
        self.assertEqual(delta.shape, (out_f, in_f))  # HF weight [out, in]

    def test_transposed_tflite_shape_crashes_if_nonsquare(self):
        base_tfl = np.zeros((1536, 6144), dtype=np.float32)   # [in, out]
        delta_hf = np.zeros((6144, 1536), dtype=np.float32)   # [out, in]
        with self.assertRaises(ValueError):
            _ = base_tfl + delta_hf

    def test_transposed_square_shape_is_silent(self):
        # BUG PIN: a square projection stored transposed accepts the HF
        # delta with no error and no transpose; zero-delta cannot detect it.
        base_tfl = np.zeros((8, 8), dtype=np.float32)
        delta_hf = np.arange(64, dtype=np.float32).reshape(8, 8)
        adapted = base_tfl + delta_hf  # no error, wrong orientation if stored [in,out]
        np.testing.assert_array_equal(adapted, delta_hf)
        self.assertFalse(np.array_equal(adapted, delta_hf.T))

    def test_205_arithmetic(self):
        # 35 layers x 7 = 245 combos; 205 deltas means 40 combos have no
        # delta file by design (KV-shared layers without k/v: 20 x 2).
        self.assertEqual(35 * 7, 245)
        self.assertEqual(15 * 7 + 20 * 5, 205)


class TestStatsFormula(unittest.TestCase):
    def test_rounding_masks_tiny_change(self):
        # BUG PIN: round(pct, 4) prints 0.0 for a real but tiny change.
        self.assertEqual(round(100.0 * 1 / 10_000_000, 4), 0.0)

    def test_zero_total_masks_missing_patch(self):
        # BUG PIN: max(1, total) makes "nothing patched" report 0.0%.
        self.assertEqual(round(100.0 * 0 / max(1, 0), 4), 0.0)


class TestFixedPatcher(unittest.TestCase):
    def test_fixed_pack_unpack_odd_counts(self):
        for n in (1, 2, 3, 5, 7, 101):
            codes4 = RNG.integers(-8, 8, size=n).astype(np.int8)
            packed4 = fixed.pack_int4_twos_complement(codes4)
            self.assertEqual(packed4.size, -(-n // 2))
            np.testing.assert_array_equal(
                fixed.unpack_int4_twos_complement(packed4, n), codes4
            )
            if n % 2:
                self.assertEqual(int(packed4[-1]) >> 4, 0)  # zero padding
            codes2 = RNG.integers(-2, 2, size=n).astype(np.int8)
            packed2 = fixed.pack_int2_twos_complement(codes2)
            self.assertEqual(packed2.size, -(-n // 4))
            np.testing.assert_array_equal(
                fixed.unpack_int2_twos_complement(packed2, n), codes2
            )

    def test_fixed_pack_matches_original_on_even_counts(self):
        codes4 = RNG.integers(-8, 8, size=4096).astype(np.int8)
        np.testing.assert_array_equal(
            fixed.pack_int4_twos_complement(codes4), orig.pack_int4_twos_complement(codes4)
        )
        codes2 = RNG.integers(-2, 2, size=4096).astype(np.int8)
        np.testing.assert_array_equal(
            fixed.pack_int2_twos_complement(codes2), orig.pack_int2_twos_complement(codes2)
        )

    def test_fixed_requantize_zero_delta_and_saturation_count(self):
        codes = RNG.integers(-8, 8, size=(64, 128)).astype(np.int8)
        scales = np.exp(RNG.uniform(-9, -2, size=64)).astype(np.float32)
        base = codes.astype(np.float32) * scales[:, None]
        new_codes, _, n_sat = fixed.requantize_with_base_scales(base, scales, 4)
        np.testing.assert_array_equal(new_codes, codes)
        self.assertEqual(n_sat, 0)
        _, _, n_sat2 = fixed.requantize_with_base_scales(
            np.array([[10.0, -10.0, 0.0]], dtype=np.float32),
            np.array([0.01], dtype=np.float32), 4,
        )
        self.assertEqual(n_sat2, 2)

    def test_fixed_requantize_rejects_bad_inputs(self):
        scales = np.array([0.01], dtype=np.float32)
        with self.assertRaises(ValueError):
            fixed.requantize_with_base_scales(
                np.array([[np.nan]], dtype=np.float32), scales, 4
            )
        for bad_scale in (0.0, -0.01, np.nan, np.inf):
            with self.assertRaises(ValueError):
                fixed.requantize_with_base_scales(
                    np.array([[0.0]], dtype=np.float32),
                    np.array([bad_scale], dtype=np.float32), 4,
                )
        with self.assertRaises(ValueError):  # scale length vs axis mismatch
            fixed.requantize_with_base_scales(
                np.zeros((2, 3), dtype=np.float32), np.ones(3, dtype=np.float32), 4
            )

    def test_fixed_requantize_zero_point_and_column_axis(self):
        # weight = (code - zp) * scale, per-column scales (qdim=1), zp=1.
        codes = np.array([[2, -1], [0, 3]], dtype=np.int8)
        scales = np.array([0.1, 0.01], dtype=np.float32)
        zp = np.array([1, 1], dtype=np.int64)
        base = fixed.dequantize(codes, scales, zp, quantized_dimension=1)
        new_codes, _, _ = fixed.requantize_with_base_scales(
            base, scales, 4, zero_points=zp, quantized_dimension=1
        )
        np.testing.assert_array_equal(new_codes, codes)

    def test_fixed_matching_boundaries(self):
        m = fixed.name_matches
        self.assertTrue(m("a/layer_1/attn/q_einsum", 1, "q_einsum"))
        self.assertTrue(m("layer_1/attn/q_einsum", 1, "q_einsum"))  # no leading slash ok
        self.assertFalse(m("a/layer_10/attn/q_einsum", 1, "q_einsum"))
        self.assertFalse(m("a/layer_1/attn/qk_einsum", 1, "k_einsum"))
        self.assertFalse(m("a/layer_3/mlp/gating_einsum10", 3, "mlp/gating_einsum1"))
        self.assertFalse(m("a/layer_3/mlp/linear2", 3, "mlp/linear"))
        self.assertTrue(m("a/layer_3/mlp/gating_einsum1/weight", 3, "mlp/gating_einsum1"))
        # Suffix after "_" still matches; uniqueness check must catch ambiguity.
        self.assertTrue(m("a/layer_3/mlp/linear_1", 3, "mlp/linear"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
