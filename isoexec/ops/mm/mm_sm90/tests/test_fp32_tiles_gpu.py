"""fp32_tiles (the router's FP32 mm on sm90): FP32 operands, one ascending fma.rn.f32 chain per output from +0.

Checked against an independent oracle (a Triton kernel that issues ``tl.fma`` once per K position over a broadcast
outer product, no ``tl.dot``), itself checked against an exact CPU evaluation of the chain on sampled outputs; at
every configuration of the compiled table, every production M bucket, the scalar (unaligned) and K-tail paths.
Negative control: truncating the weight to TF32 (what the vendored Triton kernel's fp32 tl.dot fed the tensor cores)
changes the bits, so the test would catch the old program.
"""

import math
import random
import struct

import pytest
import torch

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
    full = fp32_tiles.mm_fp32(x, w.t())
    assert torch.equal(_bits(full), _bits(ref)), (K, N)
    for M in (1, 3, 17, 64, 100, 129, 256, 512, 513, 812, 1000, 1025, 3000):
        got = fp32_tiles.mm_fp32(x[:M].contiguous(), w.t())
        # batch invariance across the tile buckets: the first M rows of the 3000-row launch
        assert torch.equal(_bits(got), _bits(full[:M])), (K, N, M)
    for cfg in range(len(extension_fp32().configs())):
        assert torch.equal(_bits(fp32_tiles.mm_fp32(x[:700], w.t(), cfg=cfg)), _bits(ref[:700])), (K, N, cfg)


def test_unaligned_rows_take_the_scalar_path_with_the_same_bits():
    from isoexec.ops.mm.mm_sm90 import fp32_tiles

    torch.manual_seed(2)
    K, N = 2048, 256
    buf = torch.randn(300, K + 3, device="cuda")
    x = buf[:, 1:K + 1]  # row pitch K + 3, base offset 4 bytes: no 16-byte loads
    w = torch.randn(N, K, device="cuda") * 0.02
    assert torch.equal(_bits(fp32_tiles.mm_fp32(x, w.t())), _bits(oracle(x.contiguous(), w)))


def test_weights_are_not_truncated_to_tf32():
    """Negative control: TF32 operands (the old program) give other bits; the kernel's do not."""
    from isoexec.ops.mm.mm_sm90 import fp32_tiles

    torch.manual_seed(3)
    K, N, M = 2048, 256, 64
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16).float()
    w = torch.randn(N, K, device="cuda") * 0.02
    w_tf32 = (w.view(torch.int32) & ~0x1FFF).view(torch.float32)
    got = fp32_tiles.mm_fp32(x, w.t())
    assert torch.equal(_bits(got), _bits(oracle(x, w)))
    assert not torch.equal(_bits(got), _bits(oracle(x, w_tf32)))


def test_installed_wrapper_serves_fp32_with_the_chain():
    from isoexec.ops.mm import mm_batch_invariant as V
    from isoexec.ops.mm.mm_sm90 import integration

    assert integration.install_mm_sm90()
    before = integration.stats()["served_fp32"]
    x = torch.randn(64, 2048, device="cuda")
    w = torch.randn(256, 2048, device="cuda")
    y = V.mm_batch_invariant(x, w.t())
    assert integration.stats()["served_fp32"] == before + 1
    assert torch.equal(_bits(y), _bits(oracle(x, w)))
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
