"""GPU gates of the V4.1 dense FP8 projection: quantizer bytes (CPU reference; FlashInfer ``mxfp8_quantize`` when
installed), GEMM bits against the CPU reducer oracle, row invariance across M and CUDA graphs, and ``wo_b``'s fixed
eight-segment tree evaluated whole or as per-shard FP32 roots at every TP degree."""
import pytest
import torch

from isoexec.core.arch import live_device_arch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or live_device_arch() != "sm100",
                                reason="needs a leased SM100 GPU")

from isoexec.ops.mm.deepseek_fp8_sm100 import ops, reference as R  # noqa: E402
from isoexec.ops.quant.deepseek_v41_native import reference as Q  # noqa: E402

DEV = "cuda"


def _bits(t):
    return t.contiguous().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def _edge_rows(k):
    g = torch.Generator().manual_seed(0)
    rows = [torch.randn(k, generator=g) * 3, torch.randn(k, generator=g) * 1e-3, torch.zeros(k), -torch.zeros(k),
            torch.randn(k, generator=g) * 2.0 ** -120, torch.randn(k, generator=g) * 2.0 ** 100,
            (torch.randn(k, generator=g) * 7).round() * 64]
    x = torch.stack(rows)
    x[2, :32] = 448 * 2.0 ** torch.arange(-8, 24).float()
    x[3, 32:64] = 224 * 2.0 ** torch.arange(-8, 24).float()
    spread = torch.randn(57, k, generator=g) * torch.logspace(-6, 6, 57)[:, None]
    return torch.cat([x, spread]).bfloat16()


def _weight(n, k, seed=0):
    g = torch.Generator().manual_seed(seed)
    codes = (torch.randn(n, k, generator=g) * 50).clamp(-448, 448).to(torch.float8_e4m3fn)
    scales = torch.randint(110, 135, (-(-n // 32), k // 32), generator=g).to(torch.uint8)
    return codes.to(DEV), scales.to(DEV)


@pytest.mark.parametrize("k", [1280, 2304, 5120, 8192])
@pytest.mark.parametrize("rule", ["fi", "dg"])
def test_quantizer_bytes_equal_the_reference(k, rule):
    x = _edge_rows(k).to(DEV)
    codes, scales = ops.quantize(x, rule)
    ref_codes, ref_scales = (Q.q_fi if rule == "fi" else Q.q_dg)(x)
    assert torch.equal(codes.view(torch.uint8).cpu(), ref_codes)
    assert torch.equal(ops.scale_bytes(scales, k).cpu(), ref_scales)


@pytest.mark.parametrize("m", [1, 3, 64, 2048, 2051])
def test_q_fi_bytes_equal_flashinfer(m):
    flashinfer = pytest.importorskip("flashinfer")
    g = torch.Generator(device=DEV).manual_seed(m)
    x = (torch.randn(m, 5120, device=DEV, generator=g) * torch.exp(torch.randn(m, 160, 1, device=DEV, generator=g) * 4)
         .expand(m, 160, 32).reshape(m, 5120)).bfloat16()
    codes, scales = ops.quantize(x, "fi")
    fc, fs = flashinfer.mxfp8_quantize(x, is_sf_swizzled_layout=False, alignment=32, backend="cute-dsl")
    assert torch.equal(codes.view(torch.uint8), fc.view(torch.uint8))
    assert torch.equal(ops.scale_bytes(scales, 5120).reshape(-1), fs.view(torch.uint8).reshape(-1)[:m * 160])


@pytest.mark.parametrize("m,n,k,g", [(5, 256, 1280, 1), (64, 128, 5120, 1), (3, 128, 8192, 8), (130, 96, 1024, 8),
                                     (17, 64, 2048, 2), (33, 160, 4096, 4), (1, 1792, 5120, 1)])
def test_projection_bits_equal_the_cpu_reducer(m, n, k, g):
    x = (torch.randn(m, k) * torch.logspace(-2, 2, m)[:, None]).bfloat16().to(DEV)
    codes, scales = _weight(n, k, seed=m + n)
    w = ops.Fp8Weight.from_release(codes, scales)
    qc, qs = ops.quantize(x, "fi")
    y32 = ops.project_codes(qc, qs, w, g, out_dtype=torch.float32)
    y16 = ops.project_codes(qc, qs, w, g)
    ref = R.project(qc.cpu(), ops.scale_bytes(qs, k).cpu(), codes.cpu(), R.rows_of_blocks(scales.cpu(), n), g)
    assert torch.equal(_bits(y32.cpu()), _bits(ref))
    assert torch.equal(_bits(y16.cpu()), _bits(ref.bfloat16()))


@pytest.mark.parametrize("n,k,g,rule", [(1792, 5120, 1, "fi"), (4096, 1280, 1, "fi"), (5120, 2304, 1, "fi"),
                                        (5120, 8192, 8, "dg"), (5120, 1024, 1, "dg")])
def test_rows_are_invariant_across_batch_size_and_graphs(n, k, g, rule):
    torch.manual_seed(0)
    x = torch.randn(1024, k, device=DEV).bfloat16()
    w = ops.Fp8Weight.from_release(*_weight(n, k))
    full = ops.project(x, w, g, rule=rule)
    for m in (1, 2, 7, 16, 64, 129, 333, 1000):
        assert torch.equal(_bits(ops.project(x[:m], w, g, rule=rule)), _bits(full[:m])), m
        assert torch.equal(_bits(ops.project(x[-m:], w, g, rule=rule)), _bits(full[-m:])), m
    static = x[:16].clone()
    ops.project(static, w, g, rule=rule)                        # JIT warm-up before capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = ops.project(static, w, g, rule=rule)
    static.copy_(x[16:32])
    graph.replay()
    assert torch.equal(_bits(out), _bits(full[16:32]))


@pytest.mark.parametrize("m", [1, 8, 64, 1024])
def test_wo_b_tree_is_the_same_at_every_tp_degree(m):
    """TP t evaluates 8 / t segments a rank (one launch, FP32 root) and the cross-rank tree over the t roots; TP 1 is
    the whole eight-segment tree in one launch. All give the same bits."""
    torch.manual_seed(m)
    x = torch.randn(m, 8192, device=DEV).bfloat16()
    w = ops.Fp8Weight.from_release(*_weight(5120, 8192))
    qc, qs = ops.quantize(x, "dg")
    whole = ops.project_codes(qc, qs, w, 8, out_dtype=torch.float32)
    for tp in (2, 4, 8):
        shard_k = 8192 // tp
        roots = []
        for r in range(tp):
            xs = x[:, r * shard_k:(r + 1) * shard_k].contiguous()
            c, s = ops.quantize(xs, "dg")
            roots.append(ops.project_codes(c, s, w.k_shard(r, tp), 8 // tp, out_dtype=torch.float32))
        assert torch.equal(_bits(R.tree(roots)), _bits(whole)), tp
    assert torch.equal(_bits(whole.bfloat16()), _bits(ops.project_codes(qc, qs, w, 8)))


def test_k_shard_quantization_equals_the_whole_rows_quantization():
    """q_dg's blocks are 32 channels, so quantizing a K shard gives the shard of the whole row's bytes."""
    x = torch.randn(64, 8192, device=DEV).bfloat16()
    c, s = ops.quantize(x, "dg")
    whole = ops.scale_bytes(s, 8192)
    for r in range(8):
        cs, ss = ops.quantize(x[:, r * 1024:(r + 1) * 1024].contiguous(), "dg")
        assert torch.equal(cs.view(torch.uint8), c.view(torch.uint8)[:, r * 1024:(r + 1) * 1024])
        assert torch.equal(ops.scale_bytes(ss, 1024), whole[:, r * 32:(r + 1) * 32])
