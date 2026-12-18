"""fp32_tiles (the router's FP32 mm on sm90): FP32 operands, FP32 accumulation, FP32 output; two programs.

x3 (K % 1024 == 0, N % 64 == 0: the router's shapes): checked bit for bit against ``x3_oracle.x3_mm``, an
independent torch emulation of the program (exact 3-way bf16 split, 9 K16 steps a block on the documented Hopper
accumulation, 8 lanes of 64-term units, add tree), on sampled rows at every configuration and every production M,
plus batch invariance across the M buckets. Negative controls: TF32 weights, and a single-chain (1-lane) or
round-to-nearest split variant of the oracle, give other bits.

ffma (every other shape, or ``x3=False``): one ascending fma.rn.f32 chain per output from +0, checked against an
independent oracle (a Triton kernel that issues ``tl.fma`` once per K position over a broadcast
outer product, no ``tl.dot``), itself checked against an exact CPU evaluation of the chain on sampled outputs; at
every configuration of the compiled table, every production M bucket, the scalar (unaligned) and K-tail paths.
Negative control: truncating the weight to TF32 (what the vendored Triton kernel's fp32 tl.dot fed the tensor cores)
changes the bits, so the test would catch a TF32 program.
"""

import math
import random
import struct

import pytest
import torch

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x3_oracle as X  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
                                reason="needs an sm90 device")


def _oracle_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def fma_chain(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbn, sbk, BM: tl.constexpr, BN: tl.constexpr):
        pm = tl.program_id(0)
        pn = tl.program_id(1)
        om = pm * BM + tl.arange(0, BM)
        on = pn * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), tl.float32)
        for k in range(K):
            a = tl.load(a_ptr + om * sam + k * sak, mask=om < M, other=0.0)
            b = tl.load(b_ptr + on * sbn + k * sbk, mask=on < N, other=0.0)
            acc = tl.fma(a[:, None], b[None, :], acc)
        tl.store(c_ptr + om[:, None] * N + on[None, :], acc, mask=(om[:, None] < M) & (on[None, :] < N))

    return fma_chain


def oracle(x, w):
    """x[M, K] @ w[N, K]^T as the ascending FMA chain from +0, independently of the kernel under test."""
    import triton

    M, K = x.shape
    N = w.shape[0]
    c = torch.empty(M, N, device=x.device, dtype=torch.float32)
    _oracle_kernel()[(triton.cdiv(M, 16), triton.cdiv(N, 64))](
        x, w, c, M, N, K, x.stride(0), x.stride(1), w.stride(0), w.stride(1), BM=16, BN=64)
    return c


def _fma_exact(a, b, c):
    """round_f32(a * b + c), exactly: the product is exact in binary64, TwoSum gives the error of the sum, a
    round-to-odd binary64 result then rounds correctly to binary32."""
    p = a * b
    s = p + c
    bb = s - p
    e = (p - (s - bb)) + (c - bb)
    if e != 0.0 and math.isfinite(s):
        bits = struct.unpack("<q", struct.pack("<d", s))[0]
        if bits & 1 == 0:
            s = math.nextafter(s, math.inf if e > 0 else -math.inf)
    return struct.unpack("<f", struct.pack("<f", s))[0]


def _bits(t):
    return t.contiguous().view(torch.int32)


def test_oracle_is_the_exact_fma_chain():
    torch.manual_seed(1)
    K = 2048
    x = torch.randn(5, K, device="cuda", dtype=torch.bfloat16).float()
    w = torch.randn(7, K, device="cuda") * 0.02
    ref = oracle(x, w)
    X, W = x.double().cpu().tolist(), w.double().cpu().tolist()
    for i in range(5):
        for j in range(7):
            acc = 0.0
            for k in range(K):
                acc = _fma_exact(X[i][k], W[j][k], acc)
            assert struct.pack("<f", acc) == struct.pack("<f", ref[i, j].item()), (i, j)


@pytest.mark.parametrize("K,N", [(2048, 256), (2048, 128), (4096, 512), (5120, 64), (2056, 72), (2050, 33)])
def test_every_config_and_M_is_the_chain(K, N):
    from isoexec.ops.mm.mm_sm90 import fp32_tiles
    from isoexec.ops.mm.mm_sm90._extension import extension_fp32

    torch.manual_seed(0)
    w = torch.randn(N, K, device="cuda") * 0.02
    x = torch.randn(3000, K, device="cuda", dtype=torch.bfloat16).float()
    ref = oracle(x, w)
    full = fp32_tiles.mm_fp32(x, w.t(), x3=False)
    assert torch.equal(_bits(full), _bits(ref)), (K, N)
    for M in (1, 3, 17, 64, 100, 129, 256, 512, 513, 812, 1000, 1025, 3000):
        got = fp32_tiles.mm_fp32(x[:M].contiguous(), w.t(), x3=False)
        # batch invariance across the tile buckets: the first M rows of the 3000-row launch
        assert torch.equal(_bits(got), _bits(full[:M])), (K, N, M)
    for cfg in range(len(extension_fp32().configs())):
        assert torch.equal(_bits(fp32_tiles.mm_fp32(x[:700], w.t(), cfg=cfg, x3=False)), _bits(ref[:700])), (K, N, cfg)


def test_unaligned_rows_take_the_scalar_path_with_the_same_bits():
    from isoexec.ops.mm.mm_sm90 import fp32_tiles

    torch.manual_seed(2)
    K, N = 2048, 256
    buf = torch.randn(300, K + 3, device="cuda")
    x = buf[:, 1:K + 1]  # row pitch K + 3, base offset 4 bytes: no 16-byte loads
    w = torch.randn(N, K, device="cuda") * 0.02
    assert torch.equal(_bits(fp32_tiles.mm_fp32(x, w.t(), x3=False)), _bits(oracle(x.contiguous(), w)))
    got = fp32_tiles.mm_fp32(x, w.t())  # x3: the operand is made contiguous first
    assert torch.equal(_bits(got), _bits(fp32_tiles.mm_fp32(x.contiguous(), w.t())))


def test_weights_are_not_truncated_to_tf32():
    """Negative control: TF32 operands (the vendored kernel's fp32 tl.dot) give other bits; the kernel's do not."""
    from isoexec.ops.mm.mm_sm90 import fp32_tiles

    torch.manual_seed(3)
    K, N, M = 2048, 256, 64
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16).float()
    w = torch.randn(N, K, device="cuda") * 0.02
    w_tf32 = (w.view(torch.int32) & ~0x1FFF).view(torch.float32)
    got = fp32_tiles.mm_fp32(x, w.t(), x3=False)
    assert torch.equal(_bits(got), _bits(oracle(x, w)))
    assert not torch.equal(_bits(got), _bits(oracle(x, w_tf32)))
    got = fp32_tiles.mm_fp32(x[:4], w.t())
    assert torch.equal(_bits(got), _bits(X.x3_mm(x[:4], w)))
    assert not torch.equal(_bits(got), _bits(X.x3_mm(x[:4], w_tf32)))


def test_installed_wrapper_serves_fp32():
    from isoexec.ops.mm import mm_batch_invariant as V
    from isoexec.ops.mm.mm_sm90 import integration

    assert integration.install_mm_sm90()
    before = integration.stats()["served_fp32"]
    x = torch.randn(64, 2048, device="cuda")
    w = torch.randn(256, 2048, device="cuda")
    y = V.mm_batch_invariant(x, w.t())
    assert integration.stats()["served_fp32"] == before + 1
    assert torch.equal(_bits(y[:4]), _bits(X.x3_mm(x[:4], w)))
    # route_score_fp32 (the trainer's and the engine's router) reaches the same kernel through aten::mm only
    # under the production registration; the wrapper is the shared entry either way.
    assert torch.equal(_bits(V.matmul_persistent(x, w.t())), _bits(y))


def test_repeat_runs_are_bitwise():
    from isoexec.ops.mm.mm_sm90 import fp32_tiles

    x = torch.randn(1112, 2048, device="cuda")
    w = torch.randn(256, 2048, device="cuda")
    a = fp32_tiles.mm_fp32(x, w.t())
    for _ in range(3):
        assert torch.equal(_bits(fp32_tiles.mm_fp32(x, w.t())), _bits(a))
    random.seed(0)


X3_MS = (64, 128, 256, 512, 612, 812, 1112, 4096, 10240, 16384, 20480)


def _rows(M):
    return sorted({0, 1, M // 3, M // 2, M - 2, M - 1})


def test_x3_split_is_exact():
    torch.manual_seed(5)
    x = torch.cat([torch.randn(4096) * 2.0 ** e for e in range(-100, 100, 10)])
    x = x[x.abs() >= 2.0 ** -110]  # exact for finite |x| >= 2^-110 (documented); below, bits under 2^-133 drop
    h, m, l = X.split3(x)
    up = lambda b: (b << 16).view(torch.float32).double()  # noqa: E731
    assert torch.equal(up(h) + up(m) + up(l), x.double())


@pytest.mark.parametrize("M", X3_MS)
def test_x3_every_config_is_the_oracle(M):
    from isoexec.ops.mm.mm_sm90 import fp32_tiles
    from isoexec.ops.mm.mm_sm90._extension import extension_fp32

    torch.manual_seed(6)
    K, N = 2048, 256
    w = torch.randn(N, K, device="cuda") * 0.02
    x = torch.randn(M, K, device="cuda")
    rows = _rows(M)
    ref = X.x3_mm(x[rows], w)
    got = fp32_tiles.mm_fp32(x, w.t())
    assert fp32_tiles.uses_x3(K, N)
    assert torch.equal(_bits(got[rows]), _bits(ref)), M
    for cfg in range(len(extension_fp32().configs_x3())):
        assert torch.equal(_bits(fp32_tiles.mm_fp32(x, w.t(), cfg=cfg)), _bits(got)), (M, cfg)


def test_x3_batch_invariance_and_other_shapes():
    from isoexec.ops.mm.mm_sm90 import fp32_tiles

    torch.manual_seed(7)
    for K, N in ((2048, 256), (1024, 64), (4096, 128)):
        w = torch.randn(N, K, device="cuda") * 0.05
        x = torch.randn(20480, K, device="cuda")
        full = fp32_tiles.mm_fp32(x, w.t())
        assert torch.equal(_bits(full[[0, 7, 20479]]), _bits(X.x3_mm(x[[0, 7, 20479]], w))), (K, N)
        for M in (1, 3, 63, 64, 65, 200, 512, 613, 1112, 4095, 10240, 16384):
            assert torch.equal(_bits(fp32_tiles.mm_fp32(x[:M], w.t())), _bits(full[:M])), (K, N, M)


def test_x3_negative_controls():
    """A single chain (no lanes) or a round-to-nearest split give other bits: the oracle pins the lanes and the split."""
    from isoexec.ops.mm.mm_sm90 import fp32_tiles

    torch.manual_seed(8)
    x = torch.randn(4, 2048, device="cuda")
    w = torch.randn(256, 2048, device="cuda") * 0.02
    got = fp32_tiles.mm_fp32(x, w.t())
    one = X.LANES
    try:
        X.LANES = 1
        assert not torch.equal(_bits(got), _bits(X.x3_mm(x, w)))
    finally:
        X.LANES = one
    rn = X.split3
    try:
        def split_rn(v):
            h = v.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
            r = v - (h << 16).view(torch.float32)
            m = r.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
            l = (r - (m << 16).view(torch.float32)).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
            return h, m, l
        X.split3 = split_rn
        assert not torch.equal(_bits(got), _bits(X.x3_mm(x, w)))
    finally:
        X.split3 = rn
    assert torch.equal(_bits(got), _bits(X.x3_mm(x, w)))


def test_x3_specials_and_tiny_values():
    """Zeros, signed zeros, subnormal-range and huge magnitudes stay finite and match the oracle; inf in an
    operand gives NaN (inf - inf in the split), as documented."""
    from isoexec.ops.mm.mm_sm90 import fp32_tiles

    torch.manual_seed(9)
    x = torch.randn(4, 2048, device="cuda")
    x[0] = 0.0
    x[1, ::2] = -0.0
    x[2] *= 2.0 ** -60
    x[3] *= 2.0 ** 40
    w = torch.randn(256, 2048, device="cuda") * 0.02
    got = fp32_tiles.mm_fp32(x, w.t())
    assert torch.equal(_bits(got), _bits(X.x3_mm(x, w)))
    x[0, 5] = float("inf")
    assert torch.isnan(fp32_tiles.mm_fp32(x, w.t())[0]).all()


def _bf16_rows(M, K, seed, w=None):
    """A BF16 A with the rows a hidden state can hold: zeros of either sign, mixed signed zeros, huge, tiny; with
    ``w``, also rows whose zero signs are chosen against a weight row's signs (every product the same zero) and
    one-signed rows (against the zero weight rows of :func:`_signed_weights`)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(M, K, device="cuda", generator=g).bfloat16()
    if M >= 8:
        x[1] = 0.0
        x[2] = -0.0
        x[3] = torch.where(torch.rand(K, device="cuda", generator=g) < 0.5, 0.0, -0.0).bfloat16()
        x[4] *= 2.0 ** 100
        x[5] *= 2.0 ** -100
        x[6, ::3] = -0.0
    if w is not None and M >= 16:
        x[8] = torch.where(w[0] > 0, -0.0, 0.0).bfloat16()
        x[9] = torch.where(w[9] > 0, -0.0, 0.0).bfloat16()
        x[10] = torch.where(w[9] > 0, 0.0, -0.0).bfloat16()
        x[11] = -x[11].abs()
        x[12] = x[12].abs()
        x[13, : K // 2] = 0.0
        x[14, K // 2:] = -0.0
    return x


def _signed_weights(N, K, seed):
    """Router weights with the rows that decide a zero's sign: one-signed rows, zero rows of either sign, rows
    that are BF16 values (m = l = +0), rows with zero units."""
    w = torch.randn(N, K, device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed)) * 0.02
    w[0], w[1] = w[0].abs(), -w[1].abs()
    w[2], w[3] = 0.0, -0.0
    w[4, : K // 2] = 0.0
    w[5], w[6] = w[5].bfloat16().float().abs(), -w[6].bfloat16().float().abs()
    w[7, ::64] = 0.0
    w[8, 64:128] = -0.0
    return w


@pytest.mark.parametrize("M", (1, 2, 64, 200, 612, 1025, 1112, 4096, 12289))
def test_x3_bf16_a_is_the_fp32_program_on_the_widened_operand(M):
    """A BF16 A (the router's hidden state) runs the BF16-A kernel (loaded as BF16, widened in the kernel, the
    steps whose A part is +0 left out): at every configuration the bits of the FP32-A kernel on ``a.float()``
    (itself the oracle's), zeros and their signs included, and no FP32 copy of A is made."""
    from isoexec.ops.mm.mm_sm90 import fp32_tiles
    from isoexec.ops.mm.mm_sm90._extension import extension_fp32

    K, N = 2048, 256
    w = _signed_weights(N, K, 21)
    x = _bf16_rows(M, K, 22 + M, w)
    assert fp32_tiles.supported(x, w.t()) and fp32_tiles.uses_x3(K, N)
    ref = fp32_tiles.mm_fp32(x.float(), w.t())
    rows = sorted({r for r in _rows(M) + list(range(1, 15)) if 0 <= r < M})
    assert torch.equal(_bits(ref[rows]), _bits(X.x3_mm(x.float()[rows], w))), M
    before = fp32_tiles.stats()["aligned_copies"]
    got = fp32_tiles.mm_fp32(x, w.t())
    assert got.dtype == torch.float32 and torch.equal(_bits(got), _bits(ref)), (M, int((got != ref).sum()))
    assert fp32_tiles.stats()["aligned_copies"] == before  # an aligned BF16 A is launched as it is
    for cfg in range(len(extension_fp32().configs_x3())):
        assert torch.equal(_bits(fp32_tiles.mm_fp32(x, w.t(), cfg=cfg)), _bits(ref)), (M, cfg)


def test_x3_bf16_a_other_shapes_batch_invariance_and_nonfinite():
    from isoexec.ops.mm.mm_sm90 import fp32_tiles

    for K, N in ((2048, 256), (1024, 64), (4096, 128), (5120, 384)):
        w = _signed_weights(N, K, K + N)
        x = _bf16_rows(8200, K, K, w)
        full = fp32_tiles.mm_fp32(x, w.t())
        assert torch.equal(_bits(full), _bits(fp32_tiles.mm_fp32(x.float(), w.t()))), (K, N)
        for M in (1, 3, 63, 64, 65, 200, 512, 613, 1024, 1025, 1112, 4095):
            assert torch.equal(_bits(fp32_tiles.mm_fp32(x[:M], w.t())), _bits(full[:M])), (K, N, M)
    # non-finite A: the row is NaN as on the widened copy (inf - inf in the split), not inf * w
    x[0, 5], x[7, 9], x[9, 2047], x[70, 0] = float("inf"), float("nan"), float("-inf"), float("inf")
    a, b = fp32_tiles.mm_fp32(x[:200], w.t()), fp32_tiles.mm_fp32(x[:200].float(), w.t())
    assert all(torch.isnan(a[r]).all() for r in (0, 7, 9, 70)) and not torch.isnan(a[8]).any()
    assert torch.equal(_bits(a), _bits(b))


@pytest.mark.parametrize("offset", [1, 3, 8, 9])
def test_x3_bf16_a_that_is_not_16_byte_aligned_is_copied_aligned(offset):
    """A BF16 A whose base (``buf[offset:]``) or row pitch is off the TMA's 16 bytes: an aligned BF16 copy, the
    same program and bits. offset 8 elements is 16 bytes: launched as it is."""
    from isoexec.ops.mm.mm_sm90 import fp32_tiles

    K, N, M = 2048, 256, 130
    w = torch.randn(N, K, device="cuda", generator=torch.Generator(device="cuda").manual_seed(31)) * 0.02
    x0 = _bf16_rows(M, K, 32)
    buf = torch.empty(M * K + offset, device="cuda", dtype=torch.bfloat16)
    x = buf[offset:].view(M, K)
    x.copy_(x0)
    ref = fp32_tiles.mm_fp32(x0.float(), w.t())
    before = fp32_tiles.stats()["aligned_copies"]
    assert torch.equal(_bits(fp32_tiles.mm_fp32(x, w.t())), _bits(ref))
    assert fp32_tiles.stats()["aligned_copies"] == before + (offset % 8 != 0)
    wide = torch.zeros(M, K + 3, device="cuda", dtype=torch.bfloat16)  # row pitch K + 3 elements
    wide[:, :K] = x0
    assert torch.equal(_bits(fp32_tiles.mm_fp32(wide[:, :K], w.t())), _bits(ref))
    assert fp32_tiles.stats()["aligned_copies"] == before + (offset % 8 != 0) + 1
    assert torch.equal(x.view(torch.int16), x0.view(torch.int16))  # the caller's operand is untouched


def test_bf16_a_on_a_shape_x3_does_not_take_and_through_the_installed_provider():
    """ffma shapes are handed the widened copy; the installed wrapper serves a (BF16 a, FP32 b) pair as FP32 and
    declares it (``_isoexec_fp32_bf16_a``: what ``route_score_fp32`` reads); (BF16, BF16) stays the BF16 GEMM's."""
    from isoexec.ops.mm import mm_batch_invariant as V
    from isoexec.ops.mm.mm_sm90 import fp32_tiles, integration

    g = torch.Generator(device="cuda").manual_seed(41)
    for K, N, M in ((1000, 100, 33), (2048, 100, 64), (1, 256, 7)):
        w = torch.randn(N, K, device="cuda", generator=g) * 0.02
        x = torch.randn(M, K, device="cuda", generator=g).bfloat16()
        assert not fp32_tiles.uses_x3(K, N)
        assert torch.equal(_bits(fp32_tiles.mm_fp32(x, w.t())), _bits(fp32_tiles.mm_fp32(x.float(), w.t()))), (K, N)
    assert integration.install_mm_sm90()
    assert V.matmul_persistent._isoexec_fp32_bf16_a is True
    w = torch.randn(256, 2048, device="cuda", generator=g) * 0.02
    x = _bf16_rows(1025, 2048, 42)
    before = integration.stats()
    y = V.matmul_persistent(x, w.t())
    after = integration.stats()
    assert after["served_fp32"] == before["served_fp32"] + 1 and after["declined"] == before["declined"]
    assert y.dtype == torch.float32 and torch.equal(_bits(y), _bits(V.mm_batch_invariant(x.float(), w.t())))
    assert not fp32_tiles.supported(x, w.t().bfloat16()) and not fp32_tiles.supported(x.double(), w.t())


@pytest.mark.parametrize("which", ["a", "w", "both"])
@pytest.mark.parametrize("offset", [1, 2, 3])
def test_x3_operand_that_starts_inside_its_storage_is_copied_aligned(which, offset):
    """A contiguous FP32 operand whose base is not 16-byte aligned (``buf[1:].view(M, K)``; ``contiguous()`` returns
    it as is) runs the x3 program on an aligned copy: the same bits, never an error and never another program."""
    from isoexec.ops.mm.mm_sm90 import fp32_tiles

    torch.manual_seed(11)
    K, N, M = 2048, 256, 64
    x0 = torch.randn(M, K, device="cuda")
    w0 = torch.randn(N, K, device="cuda") * 0.02
    xbuf = torch.empty(M * K + offset, device="cuda")
    wbuf = torch.empty(N * K + offset, device="cuda")
    x, w = xbuf[offset:].view(M, K), wbuf[offset:].view(N, K)
    x.copy_(x0)
    w.copy_(w0)
    for t in (x, w):
        assert t.is_contiguous() and t.contiguous().data_ptr() == t.data_ptr() and t.data_ptr() % 16 == 4 * offset
    assert fp32_tiles.uses_x3(K, N)
    ref = fp32_tiles.mm_fp32(x0, w0.t())
    assert torch.equal(_bits(ref[:4]), _bits(X.x3_mm(x0[:4], w0)))
    a, b = (x if which in ("a", "both") else x0), (w if which in ("w", "both") else w0)
    before = fp32_tiles.stats()["aligned_copies"]
    got = fp32_tiles.mm_fp32(a, b.t())
    assert torch.equal(_bits(got), _bits(ref))
    assert fp32_tiles.stats()["aligned_copies"] == before + (2 if which == "both" else 1)
    assert torch.equal(x, x0) and torch.equal(w, w0)  # the caller's operands are untouched


def test_x3_operand_with_an_unaligned_row_pitch_is_copied_aligned():
    from isoexec.ops.mm.mm_sm90 import fp32_tiles

    torch.manual_seed(12)
    K, N, M = 1024, 64, 130
    buf = torch.randn(M, K + 1, device="cuda")
    x = buf[:, :K]  # unit inner stride, aligned base, row pitch K + 1 floats
    w = torch.randn(N, K, device="cuda") * 0.02
    assert x.stride(1) == 1 and x.stride(0) % 4 != 0
    assert torch.equal(_bits(fp32_tiles.mm_fp32(x, w.t())), _bits(fp32_tiles.mm_fp32(x.contiguous(), w.t())))


def test_installed_provider_serves_an_offset_router_operand():
    """The production entry (``aten::mm`` -> ``matmul_persistent``) with an operand at a 4-byte offset."""
    from isoexec.ops.mm import mm_batch_invariant as V
    from isoexec.ops.mm.mm_sm90 import integration

    assert integration.install_mm_sm90()
    torch.manual_seed(13)
    x0 = torch.randn(64, 2048, device="cuda")
    w = torch.randn(256, 2048, device="cuda") * 0.02
    buf = torch.empty(64 * 2048 + 1, device="cuda")
    x = buf[1:].view(64, 2048)
    x.copy_(x0)
    before = integration.stats()
    y = V.mm_batch_invariant(x, w.t())
    after = integration.stats()
    assert after["served_fp32"] == before["served_fp32"] + 1 and after["declined"] == before["declined"]
    assert torch.equal(_bits(y), _bits(V.mm_batch_invariant(x0, w.t())))


@pytest.mark.parametrize("K,N", [(1, 256), (1, 1), (3, 1), (2048, 1)])
def test_ffma_operand_with_a_unit_dimension_is_copied_to_unit_rows(K, N):
    """``x.t()`` of a one-row ``x`` (one token's backward: ``x.t() @ g``) and a one-column ``b`` are views torch
    calls contiguous although their inner stride is not 1; ``contiguous()`` returns them as they are, which the
    kernel refuses ("unit inner strides"). They are copied to unit rows and give the chain's bits."""
    from isoexec.ops.mm.mm_sm90 import fp32_tiles

    g = torch.Generator(device="cuda").manual_seed(K * 31 + N)
    M = 2048
    a = torch.randn(K, M, device="cuda", generator=g).t()           # [M, K], inner stride M
    b = torch.randn(N, K, device="cuda", generator=g).t()           # [K, N], rows of w = b.t() are unit-stride
    b_strided = torch.randn(K, N, device="cuda", generator=g)       # w = b.t() has inner stride N
    for bb in (b, b_strided):
        got = fp32_tiles.mm_fp32(a, bb, x3=False)
        want = fp32_tiles.mm_fp32(a.reshape(M, K).clone(), bb.clone(), x3=False)
        assert torch.equal(_bits(got), _bits(want))
    one = torch.randn(1, M, device="cuda", generator=g)             # one token: x.t() is [M, 1] with inner stride M
    grad = torch.randn(1, 256, device="cuda", generator=g)
    assert one.t().is_contiguous() and one.t().stride(1) == M
    got = fp32_tiles.mm_fp32(one.t(), grad, x3=False)
    assert torch.equal(_bits(got), _bits(fp32_tiles.mm_fp32(one.t().clone(memory_format=torch.contiguous_format), grad,
                                                           x3=False)))


def test_installed_provider_serves_a_one_row_backward():
    """Under the unscoped ``aten::mm`` override the backward's GEMMs reach this provider too: one row's
    ``x.t() @ g`` must run (not raise "unit inner strides")."""
    from isoexec.ops.mm import mm_batch_invariant as V
    from isoexec.ops.mm.mm_sm90 import integration

    assert integration.install_mm_sm90()
    torch.manual_seed(15)
    x = torch.randn(1, 2048, device="cuda")
    g = torch.randn(1, 256, device="cuda")
    got = V.matmul_persistent(x.t(), g)
    assert got.shape == (2048, 256) and torch.equal(got, x.t().clone(memory_format=torch.contiguous_format) * g)


def _poison_freed_blocks(nbytes: int, ptrs: list[int]) -> list[torch.Tensor]:
    """Fill free allocator blocks of the current stream with ones until every address in ``ptrs`` that the
    allocator can hand out again has been handed out (bounded)."""
    held, left = [], set(ptrs)
    for _ in range(8192):
        t = torch.ones(nbytes // 4, device="cuda", dtype=torch.int32)
        held.append(t)
        left = {p for p in left if not t.data_ptr() <= p < t.data_ptr() + nbytes}
        if not left:
            break
    return held


@pytest.mark.parametrize("capture_on", ["eager_stream", "default_capture_stream"])
def test_x3_captured_launch_owns_its_tickets(capture_on, monkeypatch):
    """A CUDA graph holds raw pointers. The ticket buffer of a captured x3 launch is the graph's own (allocated in
    the capture, zero-filled by a graph node), never the eager per-stream buffer, which a later, larger eager launch
    replaces: replaying the graph after that growth, with the freed block reused and non-zero, gives the same bits."""
    from isoexec.ops.mm.mm_sm90 import fp32_tiles

    seen: list[torch.Tensor] = []
    real = fp32_tiles.workspace

    def spy(device, cfg, M, N):
        ws, tk = real(device, cfg, M, N)
        seen.append((tk.data_ptr(), tk.numel() * 4))
        return ws, tk

    monkeypatch.setattr(fp32_tiles, "workspace", spy)
    torch.manual_seed(14)
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        x = torch.randn(32, 2048, device="cuda")
        w = torch.randn(256, 2048, device="cuda") * 0.02
        y = fp32_tiles.mm_fp32(x, w.t())  # eager: this stream's ticket buffer now exists
        eager_ptr, eager_bytes = seen[-1]
        graphs, outs, captured = [], [], []
        for _ in range(2):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, **({"stream": s} if capture_on == "eager_stream" else {})):
                z = fp32_tiles.mm_fp32(x, w.t())
            graphs.append(g)
            outs.append(z)
            captured.append(seen[-1][0])
        for p in captured:
            assert not eager_ptr <= p < eager_ptr + eager_bytes, "a captured launch holds the eager ticket buffer"
        assert captured[0] != captured[1], "two graphs share one ticket buffer"
        for g, z in zip(graphs, outs):
            g.replay()
            assert torch.equal(_bits(z), _bits(y))
        # A larger eager launch needs more tickets than the buffer has: it is replaced and the old block is free.
        big = fp32_tiles.mm_fp32(torch.randn(40000, 2048, device="cuda"), torch.randn(1024, 2048, device="cuda").t())
        assert seen[-1][0] != eager_ptr and seen[-1][1] > eager_bytes
        del big
        torch.cuda.synchronize()
        held = _poison_freed_blocks(eager_bytes, [eager_ptr])
        graphs[0].reset()  # one graph going away must not take the other's tickets with it
        held += _poison_freed_blocks(eager_bytes, [captured[0]])
        for _ in range(3):
            outs[1].zero_()
            graphs[1].replay()
            torch.cuda.synchronize()
            assert torch.equal(_bits(outs[1]), _bits(y)), "replay after the eager buffer grew"
        del held
        assert torch.equal(_bits(fp32_tiles.mm_fp32(x, w.t())), _bits(y))  # the eager path, on the grown buffer
