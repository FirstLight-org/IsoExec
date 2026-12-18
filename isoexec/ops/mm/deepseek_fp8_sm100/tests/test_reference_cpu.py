"""The CPU reducer ``mxchain32.e4m3_e4m3.ue8m0`` on cases whose answer follows from the step's words."""
import torch

from isoexec.ops.mm.deepseek_fp8_sm100 import reference as ref
from isoexec.ops.quant.deepseek_v41_native.reference import rn_e4m3


def _codes(values, k=32):
    v = torch.zeros(len(values), k, dtype=torch.float64)
    for i, row in enumerate(values):
        v[i, :len(row)] = torch.tensor(row, dtype=torch.float64)
    return rn_e4m3(v)


def _scales(e, rows, k=32):
    return torch.full((rows, k // 32), 127 + e, dtype=torch.uint8)


def _project(a_rows, b_rows, ea=0, eb=0, k=128, segments=1):
    a, b = _codes(a_rows, k), _codes(b_rows, k)
    return ref.project(a, _scales(ea, a.shape[0], k), b, _scales(eb, b.shape[0], k), segments)


def test_exact_sums_are_exact():
    out = _project([[1.0, 2.0, 3.0, -0.5]], [[4.0, 0.25, 1.0, 2.0]])
    assert out.item() == 4.0 + 0.5 + 3.0 - 1.0


def test_terms_below_the_25_bit_window_of_the_step_are_truncated():
    # K 0..31: a = 1, b = 1 (D = 1 after step 0); K 32: a = 2^-9 (subnormal), b = 2^-9, scales 2^0
    a = [[1.0] + [0.0] * 31 + [2.0 ** -9]]
    b = [[1.0] + [0.0] * 31 + [2.0 ** -9]]
    # step 1: E = max(floor_log2 D = 0, ef(a) + ef(b) = -12) = 0; 2^-18 is inside 2^(0 - 25) units: kept
    assert _project(a, b).item() == 1.0 + 2.0 ** -18
    # with the A scale 2^-10 the product is 2^-28 and the first step's D is 2^-10: E = -10, window 2^-35: kept
    assert _project(a, b, ea=-10).item() == 2.0 ** -10 + 2.0 ** -28
    # a large D and a small product: D = 2^8 (a = 16, b = 16), product 2^-18 below 2^(8 - 25): truncated away
    a2 = [[16.0] + [0.0] * 31 + [2.0 ** -9]]
    b2 = [[16.0] + [0.0] * 31 + [2.0 ** -9]]
    assert _project(a2, b2).item() == 256.0


def test_the_chain_rounds_toward_zero_in_binary32():
    # 32-K groups 0, 1, 2 hold one product each: 1, 2^-9 * 2^-9 * 2^-5 = 2^-23 and 2^-9 * 2^-9 * 2^-6 = 2^-24
    # (B scales 2^0, 2^-5, 2^-6). D = 1 + 2^-23 after group 1; group 2's term lies inside the window (2^-25
    # units), the exact sum 1 + 2^-23 + 2^-24 has 25 bits and rounds toward zero to 1 + 2^-23 (RN-even: 1 + 2^-22)
    row = [0.0] * 128
    row[0], row[32], row[64] = 1.0, 2.0 ** -9, 2.0 ** -9
    a, b = _codes([row], 128), _codes([row], 128)
    eb = torch.tensor([[127, 127 - 5, 127 - 6, 127]], dtype=torch.uint8)
    out = ref.project(a, _scales(0, 1, 128), b, eb)
    assert out.item() == 1.0 + 2.0 ** -23


def test_a_zero_result_is_positive_zero():
    out = _project([[1.0, -1.0]], [[1.0, 1.0]])
    assert out.item() == 0.0 and not torch.signbit(out).item()


def test_segments_are_separate_chains_merged_by_the_adjacent_pair_tree():
    g = torch.Generator().manual_seed(0)
    a = rn_e4m3(torch.randn(3, 1024, generator=g, dtype=torch.float64) * 8)
    b = rn_e4m3(torch.randn(5, 1024, generator=g, dtype=torch.float64) * 8)
    sa, sb = _scales(-3, 3, 1024), _scales(-4, 5, 1024)
    parts = [ref.project(a[:, i * 128:(i + 1) * 128], sa[:, i * 4:(i + 1) * 4], b[:, i * 128:(i + 1) * 128],
                         sb[:, i * 4:(i + 1) * 4]) for i in range(8)]
    expect = ((parts[0] + parts[1]) + (parts[2] + parts[3])) + ((parts[4] + parts[5]) + (parts[6] + parts[7]))
    assert torch.equal(ref.project(a, sa, b, sb, 8), expect)
    # two segments: two chains of 512
    halves = [ref.project(a[:, :512], sa[:, :16], b[:, :512], sb[:, :16]),
              ref.project(a[:, 512:], sa[:, 16:], b[:, 512:], sb[:, 16:])]
    assert torch.equal(ref.project(a, sa, b, sb, 2), halves[0] + halves[1])


def test_rows_of_blocks_broadcasts_32_row_blocks():
    s = torch.tensor([[1, 2], [3, 4]], dtype=torch.uint8)
    rows = ref.rows_of_blocks(s, 40)
    assert rows.shape == (40, 2) and rows[31].tolist() == [1, 2] and rows[32].tolist() == [3, 4]
