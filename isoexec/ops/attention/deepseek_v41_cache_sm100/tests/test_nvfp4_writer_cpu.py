"""The CPU statement of the NVFP4 288 B compressed-KV record (reference.compressed_kv_nvfp4_emul, numerics.cuh
Q_NVFP4_B16_E4M3): known answers for every rounding point -- the fp32 fma of the rotation (against exact rationals),
the zero signs of the NoPE identity, the RN-even E4M3 scale (subnormal and normal ties, the 2^-9 and 448 clamps),
the RN-even e2m1 ties after an exact division, saturation, and the record layout. No GPU needed; the byte equality
with vLLM's Triton writer and with the kernels is tests/test_nvfp4_writer_gpu.py."""
import math
from fractions import Fraction

import torch

from isoexec.ops.attention.deepseek_v41_cache_sm100 import reference as ref

BF = torch.bfloat16


def _rn32_exact(v: Fraction) -> float:
    """An exact rational -> binary32, round to nearest even (subnormals kept)."""
    if v == 0:
        return 0.0
    a = abs(v)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if Fraction(2) ** e > a:
        e -= 1
    e = max(e, -126)
    ulp = Fraction(2) ** (e - 23)
    q = round(a / ulp) * ulp                                         # Fraction.__round__: half to even
    return math.copysign(float(q), float(v))


def test_fma32_equals_exact_rationals_cpu():
    g = torch.Generator().manual_seed(1)
    n = 4000
    a = (torch.randn(n, generator=g) * torch.exp2(torch.randint(-20, 20, (n,), generator=g).float())).float()
    b = torch.rand(n, generator=g).float() * 2 - 1
    c = (torch.randn(n, generator=g) * torch.exp2(torch.randint(-40, 20, (n,), generator=g).float())).float()
    # near-cancellation cases: c = -rn(a b) (+- a few ulps) leaves only the product's rounding error
    k = n // 4
    c[:k] = -(a[:k].double() * b[:k].double()).float()
    c[k:2 * k] = torch.nextafter(-(a[k:2 * k].double() * b[k:2 * k].double()).float(), torch.full((k,), math.inf))
    got = ref._fma32(a, b, c)
    for i in range(n):
        want = _rn32_exact(Fraction(float(a[i])) * Fraction(float(b[i])) + Fraction(float(c[i])))
        assert got[i].item() == want, (i, a[i].item(), b[i].item(), c[i].item(), got[i].item(), want)


def _one_row(tiles, pos=0, table=None):
    """[32, 16] float values (BF16-exact) -> (record [288], qdq [512]) of one row; table (cos, sin) [P, 32]."""
    x = torch.tensor(tiles, dtype=torch.float32).reshape(1, 512).to(BF)
    cos, sin = table if table is not None else (torch.ones(1, 32), torch.zeros(1, 32))
    rec, qdq = ref.compressed_kv_nvfp4_emul(x, cos, sin, torch.tensor([pos]))
    return rec[0], qdq[0]


def _codes(rec):
    """record -> 512 e2m1 nibbles in dim order."""
    b = rec[:256].long()
    return torch.stack((b & 15, b >> 4), -1).reshape(512)


def test_e2m1_ties_round_to_even_cpu():
    # scale 1.0 (amax 6): the e2m1 midpoints go to the even code, the grid values to themselves
    ties = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
    want = [0, 2, 2, 4, 4, 6, 6]                                     # 0, 1, 1, 2, 2, 4, 4
    grid = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    row = [[0.0] * 16 for _ in range(32)]
    row[0] = [6.0] + ties + [-t for t in ties] + [0.0]
    row[1] = [6.0] + grid + [-t for t in grid] + [0.0]
    # scale 1.5 (amax 9 -> rn(9 fl(1/6)) = 1.5 exactly): t * 1.5 divides back exactly onto the tie
    row[2] = [9.0] + [t * 1.5 for t in ties] + [-t * 1.5 for t in ties] + [0.0]
    rec, qdq = _one_row(row)
    c = _codes(rec)
    assert c[1:8].tolist() == want and c[8:15].tolist() == [w | 8 for w in want]
    assert c[17:24].tolist() == list(range(1, 8)) and c[24:31].tolist() == [8 | k for k in range(1, 8)]
    assert c[33:40].tolist() == want and c[40:47].tolist() == [w | 8 for w in want]
    assert rec[256:259].tolist() == [0x38, 0x38, 0x3C]               # e4m3 1.0, 1.0, 1.5
    assert c[0].item() == 7 and c[16].item() == 7 and c[32].item() == 7
    assert qdq[33:40].float().tolist() == [0.0, 1.5, 1.5, 3.0, 3.0, 6.0, 6.0]


def test_e4m3_scale_rounding_and_clamps_cpu():
    # amax = 6 v with v an E4M3 midpoint: rn(6 v fl(1/6)) = v exactly, then RN-even
    cases = [
        (9 * 2.0 ** -9, 0x02),      # 1.5 * 2^-9 (subnormal midpoint of 1 and 2) -> 2 * 2^-9
        (15 * 2.0 ** -9, 0x02),     # 2.5 * 2^-9 -> 2 * 2^-9
        (21 * 2.0 ** -9, 0x04),     # 3.5 * 2^-9 -> 4 * 2^-9
        (45 * 2.0 ** -9, 0x08),     # 7.5 * 2^-9 -> 8 * 2^-9 = 2^-6, the least normal
        (6.375, 0x38),              # 1.0625 -> 1.0
        (6.75, 0x39),               # 1.125 exactly
        (7.125, 0x3A),              # 1.1875 -> 1.25
        (1e-30, 0x01),              # below 6 * 2^-9: clamped to 2^-9
        (0.0, 0x01),                # an all-zero tile: 2^-9
        (2688.0, 0x7E),             # 448 * 6: 448
        (1e30, 0x7E),               # clamped to 448
    ]
    row = [[0.0] * 16 for _ in range(32)]
    for t, (amax, _) in enumerate(cases):
        row[t][3] = -amax
    rec, _ = _one_row(row)
    assert rec[256:256 + len(cases)].tolist() == [b for _, b in cases]
    # the amax element's code: -4.5 -> -4, the rest saturate at -6, except -1e-30 / 2^-9 -> -0 and the -0 of tile 8,
    # whose NoPE identity gives fma(-0, 1, +0 * 0) = +0
    assert _codes(rec)[3:16 * len(cases):16].tolist() == [8 | 6] + [8 | 7] * 6 + [8, 0, 8 | 7, 8 | 7]


def test_nope_identity_zero_signs_cpu():
    # NoPE pairs are rotated by (1, +0): even' = even + -(odd * 0), odd' = odd + even * 0 (IEEE zero sums)
    row = [[0.0] * 16 for _ in range(32)]
    row[0] = [-0.0, -1.0, -0.0, 1.0, -1.0, -0.0, 1.0, -0.0, -0.0, -0.0, 0.0, -0.0, -0.0, 0.0, 6.0, 0.0]
    rec, qdq = _one_row(row)
    c = _codes(rec)[:14].tolist()
    #       (-0,-1)->+0  (-0,+1)->-0  (-1,-0)->-0  (+1,-0)->+0  (-0,-0)->(+0,-0)  (+0,-0)->(+0,+0)  (-0,+0)->(-0,+0)
    assert c == [0, 8 | 2, 8, 2, 8 | 2, 8, 2, 0, 0, 8, 0, 0, 8, 0]
    bits = qdq[:14].view(torch.int16).tolist()
    assert [b & 0x8000 != 0 for b in bits[::2]] == [False, True, True, False, False, False, True]
    # a RoPE pair at (c, s) = (1, 0) follows the same rule; a negative tiny value keeps its sign through e2m1
    row = [[0.0] * 16 for _ in range(32)]
    row[31] = [-0.0, -1.0, -1e-3, 2.0, 6.0] + [0.0] * 11
    rec, _ = _one_row(row)
    assert _codes(rec)[496:500].tolist() == [0, 8 | 2, 8, 4]


def test_rope_pairs_use_the_table_and_the_contracted_form_cpu():
    g = torch.Generator().manual_seed(3)
    ang = torch.rand((5, 32), generator=g) * 6.28
    cos, sin = ang.cos(), ang.sin()
    x = (torch.randn((3, 512), generator=g) * 3).to(BF)
    pos = torch.tensor([4, 0, 2])
    rec, qdq = ref.compressed_kv_nvfp4_emul(x, cos, sin, pos)
    # the rotated FP32 values, independently: fma form via exact rationals, then the same quantizer
    for r in range(3):
        v = x[r].float().tolist()
        for i in range(224, 256):
            c, s = float(cos[pos[r], i - 224]), float(sin[pos[r], i - 224])
            e, o = v[2 * i], v[2 * i + 1]
            os_, es_ = _rn32_exact(Fraction(o) * Fraction(s)), _rn32_exact(Fraction(e) * Fraction(s))
            v[2 * i] = _rn32_exact(Fraction(e) * Fraction(c) - Fraction(os_))
            v[2 * i + 1] = _rn32_exact(Fraction(o) * Fraction(c) + Fraction(es_))
        tiles = torch.tensor(v, dtype=torch.float32).reshape(32, 16)
        amax = tiles.abs().amax(-1)
        sf = (amax.double() * ref._INV6).float().clamp(2.0 ** -9, 448.0)
        scale = sf.to(torch.float8_e4m3fn)                           # torch's RN-even cast, independently
        assert torch.equal(rec[r, 256:], scale.view(torch.uint8))
        q = (tiles.double() / scale.float().double()[:, None]).float()
        e2 = ref._rn_grid(q.double(), 0, 1, 6.0)
        assert torch.equal(qdq[r].float(), (e2 * scale.float().double()[:, None]).float().reshape(512))


def test_record_layout_cpu():
    row = [[0.0] * 16 for _ in range(32)]
    row[5] = [6.0, -4.0] + [0.0] * 14
    rec, _ = _one_row(row)
    assert rec.shape == (288,) and rec.dtype == torch.uint8
    assert rec[40].item() == (8 | 6) << 4 | 7                       # dims 80, 81: low nibble 6.0, high nibble -4.0
    assert rec[256 + 5].item() == 0x38 and rec[256 + 4].item() == 0x01
