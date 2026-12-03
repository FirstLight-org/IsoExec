"""Boundary examples of V4.1's native quantizers (CPU, independent of every CUDA path).

Each rounding point of ``reference.py`` is pinned by a case whose answer follows from the rule's words, plus, when the
recorded FlashInfer probe is present (``ISOEXEC_V41_MXFP8_PROBE``, the ``gpu_out.pt`` of probe c), byte equality
with ``mxfp8_quantize`` on its 4382 recorded blocks.
"""
import os

import pytest
import torch

from isoexec.ops.quant.deepseek_v41_native import reference as ref
from isoexec.ops.quant.deepseek_v41_native.spec import DENSE_INPUTS, QUANTIZERS


def _row(*values, width=32, dtype=torch.bfloat16):
    x = torch.zeros(1, width, dtype=torch.float32)
    x[0, :len(values)] = torch.tensor(values, dtype=torch.float32)
    return x.to(dtype)


def test_e4m3_rounding_is_nearest_even_saturating_and_keeps_the_sign_of_zero():
    q = torch.tensor([1.0625, 1.1875, 448.0, 1e9, -1e9, -0.0, 0.0, 2.0 ** -10, 3 * 2.0 ** -10, 464.0], dtype=torch.float64)
    values = ref.e4m3_values(ref.rn_e4m3(q))
    assert values.tolist() == [1.0, 1.25, 448.0, 448.0, -448.0, 0.0, 0.0, 0.0, 2.0 ** -8, 448.0]
    assert ref.rn_e4m3(q)[5].item() == 0x80 and ref.rn_e4m3(q)[6].item() == 0x00
    # 2^-10 is the tie between 0 and 2^-9: even (0); 3 * 2^-10 ties 2^-9 and 2^-8: even code (2^-8)


def test_e2m1_rounding():
    q = torch.tensor([0.25, 0.75, 2.5, 5.0, 7.0, -0.0], dtype=torch.float64)
    assert ref.e2m1_values(ref.rn_e2m1(q)).tolist() == [0.0, 1.0, 2.0, 4.0, 6.0, 0.0]
    assert ref.rn_e2m1(q)[-1].item() == 0x8


def test_q_fi_scale_is_the_bumped_exponent_of_fl_amax_times_fl_inv448():
    # amax = 448 * 2^k: fl(448 * fl(1/448)) rounds to exactly 2^k, so no bump
    for k in (-10, 0, 7):
        codes, scale = ref.q_fi(_row(448.0 * 2.0 ** k, 1.0 * 2.0 ** k))
        assert scale.item() == 127 + k
        assert ref.e4m3_values(codes)[0, 0].item() == 448.0
    # amax = 450 (a BF16 value) -> nm just above 1 -> bump to 2^1
    _, scale = ref.q_fi(_row(450.0))
    assert scale.item() == 128
    # no amax floor: a tiny block keeps a tiny scale (the official reference floors amax at 1e-4)
    _, scale = ref.q_fi(_row(2.0 ** -40))
    assert scale.item() == 127 - 40 - 8


def test_q_fi_zero_and_subnormal_scale_blocks():
    codes, scale = ref.q_fi(_row(-0.0, 0.0))
    assert scale.item() == 0 and codes[0, 0].item() == 0x80 and not codes[0, 1:].any()
    # nm <= 2^-127: biased exponent 0, no bump, so e = 0 and every code is zero (sign kept)
    x = torch.full((1, 32), 2.0 ** -130, dtype=torch.float32)
    x[0, 1] = -(2.0 ** -130)
    codes, scale = ref.q_fi(x)
    assert scale.item() == 0 and codes[0, 0].item() == 0 and codes[0, 1].item() == 0x80


def test_q_fi_codes_clamp_before_the_e4m3_conversion():
    # x * 2^(127 - e) of the block maximum is at most 448 by construction; the clamp only matters for its rounding
    x = _row(446.0, -446.0, 3 * 2.0 ** -10)
    codes, scale = ref.q_fi(x)
    assert scale.item() == 127
    # 446 -> 448 (E4M3 spacing 32 there); 3 * 2^-10 ties the subnormals 2^-9 and 2^-8: the even code, 2^-8
    assert ref.e4m3_values(codes)[0, :3].tolist() == [448.0, -448.0, 2.0 ** -8]


def test_q_dg_is_the_exact_ceiling_of_amax_over_448_with_a_floor():
    for amax, e in ((448.0, 127), (450.0, 128), (1.0, 127 - 8), (2.0 ** -40, 105)):
        _, scale = ref.q_dg(_row(amax))
        assert scale.item() == e, amax
    # codes: e4m3(bf16(x * 2^(127 - e))): 450 / 2 = 225 -> 224 (E4M3 spacing 16 there); 2^-40 at e = 105: 2^-18 -> 0
    codes, scale = ref.q_dg(_row(450.0, 2.0 ** -40))
    assert scale.item() == 128 and ref.e4m3_values(codes)[0, :2].tolist() == [224.0, 0.0]


def test_q_attn_floor_division_and_folded_normalizer():
    o = torch.zeros(1, 32)
    o[0, 0] = 3.0
    os = torch.tensor([0.5])
    codes, scale = ref.q_attn(o, os)
    # amax = 1.5, sf = fl(1.5 / 448), e = ceil(log2 sf) = -8; code = fl(3 * fl(0.5 * 2^8)) = 384
    assert scale.item() == 127 - 8 and ref.e4m3_values(codes)[0, 0].item() == 384.0
    _, scale = ref.q_attn(torch.zeros(1, 32), torch.tensor([1.0]))
    assert scale.item() == 127 - 22                              # amax floor 1e-4: sf = 2.23e-7 -> 2^-22


def test_q_nvfp4_kv_scale_is_e4m3_and_clamped():
    x = torch.zeros(1, 16)
    x[0, 0], x[0, 1] = 6.0, 1.0
    codes, scale = ref.q_nvfp4_kv(x)
    assert ref.e4m3_values(scale).item() == 1.0 and ref.e2m1_values(codes)[0, :2].tolist() == [6.0, 1.0]
    _, scale = ref.q_nvfp4_kv(torch.zeros(1, 16))
    assert ref.e4m3_values(scale).item() == 2.0 ** -9


def test_requant_takes_a_fresh_scale_and_native_e2m1_buckets():
    """Native's export rule: a fresh power-of-two scale per block (no memory of the previous one), FP8 codes by the
    saturating nearest-even cast (``-0`` kept), FP4 codes by bucket (ties to the smaller magnitude, ``-0`` -> ``+0``)."""
    block = torch.zeros(32, 32, dtype=torch.bfloat16)
    block[0, 0] = 448.0                                    # amax / 448 = 1 exactly: scale 2^0, code 448
    codes, scale = ref.requant_fp8_32x32(block)
    assert scale.item() == 127 and ref.e4m3_values(codes)[0, 0].item() == 448.0
    block[0, 0] = 224.0                                    # a released block whose largest code is 224 at scale 2^1
    codes, scale = ref.requant_fp8_32x32(block)            # -> scale 2^-1, code 448 (not the release's bytes)
    assert scale.item() == 126 and ref.e4m3_values(codes)[0, 0].item() == 448.0
    block[0, 0], block[0, 1] = 450.0, -0.0                 # bump to 2^1; -0 keeps its sign
    codes, scale = ref.requant_fp8_32x32(block)
    assert scale.item() == 128 and codes[0, 1].item() == 0x80
    zero = torch.zeros(32, 32, dtype=torch.bfloat16)
    assert ref.requant_fp8_32x32(zero)[1].item() == 127   # an all-zero block gets scale 1
    row = torch.zeros(1, 32, dtype=torch.bfloat16)
    row[0, :8] = torch.tensor([6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    row[0, 8], row[0, 9], row[0, 10] = -0.0, -0.5, 5.5
    packed, scale = ref.requant_fp4_1x32(row)
    nib = ref.unpack_e2m1(packed)[0]
    assert scale.item() == 127
    assert ref.e2m1_values(nib[:11]).tolist() == [6.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 0.0, -0.5, 6.0]
    assert nib[8].item() == 0                              # -0 -> +0


def test_dense_inputs_name_defined_quantizers():
    assert set(DENSE_INPUTS.values()) <= set(QUANTIZERS) | {"table"}


@pytest.mark.skipif(not os.environ.get("ISOEXEC_V41_MXFP8_PROBE"), reason="set ISOEXEC_V41_MXFP8_PROBE to probe c's gpu_out.pt")
def test_q_fi_equals_recorded_flashinfer_mxfp8_quantize():
    rec = torch.load(os.environ["ISOEXEC_V41_MXFP8_PROBE"], weights_only=False)["quant"]
    codes, scales = ref.q_fi(rec["x"])
    assert torch.equal(codes, rec["codes"]) and torch.equal(scales, rec["scales"])
