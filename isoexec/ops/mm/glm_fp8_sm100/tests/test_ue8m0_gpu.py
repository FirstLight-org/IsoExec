"""Bitwise gate of the GLM FP8 projection on the block-scaled chain kernel (``ue8m0.project``) against the
tensor-core-free reference (``reference_ue8m0``), over batch sizes, widths, segment counts and K shards (synthetic
operands; the release-weight check is examples/check_glm53_fp8_ue8m0.py)."""
import pytest
import torch

from isoexec.core.arch import live_device_arch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or live_device_arch() != "sm100",
                                reason="needs a leased SM100 GPU")

from isoexec.ops.mm.glm_fp8_sm100 import merge_partials  # noqa: E402
from isoexec.ops.mm.glm_fp8_sm100 import reference_ue8m0 as reference  # noqa: E402
from isoexec.ops.mm.glm_fp8_sm100 import ue8m0 as kernel  # noqa: E402
from isoexec.ops.mm.glm_fp8_sm100.schedule import ProjectionSchedule  # noqa: E402


def _operands(m, n, k, seed=0):
    g = torch.Generator().manual_seed(seed + m + n + k)
    x = torch.randn(m, k, dtype=torch.bfloat16, generator=g).cuda()
    w = (torch.randn(n, k, generator=g).clamp(-3, 3) / 0.02).to(torch.float8_e4m3fn).cuda()
    sw = (torch.rand(n // 128, k // 128, generator=g) * 0.01 + 1e-3).cuda()
    return x, w, sw


def _same(got, want):
    view = torch.int32 if got.dtype == torch.float32 else torch.int16
    assert got.shape == want.shape and got.dtype == want.dtype
    assert int((got.view(view) != want.view(view)).sum()) == 0
    assert bool(torch.isfinite(got).all()) and int(torch.count_nonzero(got)) > 0


@pytest.mark.parametrize("m,n,k,segments", [(1, 128, 128, 1), (4, 128, 512, 1), (33, 256, 2048, 4), (64, 512, 1024, 1),
                                            (130, 384, 1024, 2), (5, 128, 768, 2), (300, 256, 4096, 8),
                                            (200, 2048, 4096, 4), (512, 1536, 1024, 1)])
def test_projection_equals_reference(m, n, k, segments):
    x, w, sw = _operands(m, n, k)
    weight = kernel.requantize(w, sw)
    a, sa = kernel.quantize(x)
    ra, rea = reference.quantize(x)
    rb, reb = reference.requantize(w, sw)
    assert torch.equal(a.view(torch.uint8), ra) and torch.equal(kernel.scale_bytes(sa, k).int() - 127, rea)
    assert torch.equal(weight.codes.view(torch.uint8), rb) and torch.equal(weight.exponents.int() - 127, reb)
    schedule = ProjectionSchedule(k, n, k // segments, segments, "test")
    want = reference.project_codes(ra, rea, rb, reb, segments)
    _same(kernel.project_codes(a, sa, weight, schedule=schedule), want)
    _same(kernel.project_codes(a, sa, weight, schedule=schedule, dtype=torch.bfloat16), want.bfloat16())


def test_native_quantizer_equals_triton():
    x, _, _ = _operands(37, 128, 1536)
    rows = torch.tensor([5, -1, 36, 0, 0, 7, -1], dtype=torch.int32).cuda()
    for r in (None, rows):
        a, sa = kernel.quantize(x, rows=r, glue="native")
        b, sb = kernel.quantize(x, rows=r, glue="triton")
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)) and torch.equal(sa, sb)


@pytest.mark.parametrize("segments", [1, 4])
def test_batch_invariance(segments):
    x, w, sw = _operands(64, 512, 2048)
    weight = kernel.requantize(w, sw)
    schedule = ProjectionSchedule(2048, 512, 2048 // segments, segments, "test")
    y = kernel.project(x, weight, schedule=schedule)
    _same(kernel.project(x[17:18].contiguous(), weight, schedule=schedule), y[17:18])
    big = torch.randn(700, 2048, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(5)).cuda()
    big[300:364] = x
    _same(kernel.project(big, weight, schedule=schedule)[300:364], y)


@pytest.mark.parametrize("d_max", [2, 4, 8])
def test_k_shards_merge_to_the_one_card_root(d_max):
    x, w, sw = _operands(48, 256, 4096)
    weight = kernel.requantize(w, sw)
    schedule = ProjectionSchedule(4096, 256, 4096 // d_max, d_max, "test")
    y = kernel.project(x, weight, schedule=schedule)
    tp = d_max
    while tp > 1:
        width = 4096 // tp
        parts = torch.stack([kernel.project(x[:, r * width:(r + 1) * width].contiguous(), weight.k_shard(r, tp),
                                            schedule=schedule, tp_degree=tp) for r in range(tp)])
        _same(merge_partials(parts), y)
        tp //= 2


def test_cuda_graph_replay():
    x, w, sw = _operands(64, 256, 2048)
    weight = kernel.requantize(w, sw)
    schedule = ProjectionSchedule(2048, 256, 512, 4, "test")
    buf = x.clone()
    kernel.project(buf, weight, schedule=schedule)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = kernel.project(buf, weight, schedule=schedule)
    for seed in (1, 2):
        batch = torch.randn(64, 2048, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(seed)).cuda()
        buf.copy_(batch)
        graph.replay()
        _same(out, kernel.project(batch, weight, schedule=schedule))


def test_backward_agrees_with_float64_and_is_deterministic():
    x, w, sw = _operands(48, 512, 2048)
    master = (w.float() * sw.repeat_interleave(128, 0).repeat_interleave(128, 1))                 # FP32 master
    weight = kernel.requantize_master(master)
    ck = kernel.requantize(w, sw)
    assert torch.equal(weight.codes.view(torch.uint8), ck.codes.view(torch.uint8)) and torch.equal(weight.scales, ck.scales)
    g = torch.Generator().manual_seed(11)
    dy = (torch.randn(48, 512, generator=g) * torch.logspace(-9, 2, 48)[:, None]).cuda()      # rows of very different size
    dx, dw = kernel.project_backward(dy, weight, x)
    wq, xq = weight.dequantized().double(), kernel.dequantize_rows(*kernel.quantize(x)).double()
    dyb = dy.bfloat16().double()
    row_error = (dx.double() - dyb @ wq).norm(dim=1) / (dyb @ wq).norm(dim=1)
    dw_error = float((dw.double() - dyb.T @ xq).norm() / (dyb.T @ xq).norm())
    print("projection backward vs float64 straight-through: dx max row error %.2e, dW error %.2e" % (float(row_error.max()), dw_error))
    assert float(row_error.max()) < 3e-2 and dw_error < 3e-2
    again = kernel.project_backward(dy, weight, x)
    assert torch.equal(dx.view(torch.int32), again[0].view(torch.int32)) and torch.equal(dw.view(torch.int32), again[1].view(torch.int32))
    alone, _ = kernel.project_backward(dy[7:8].contiguous(), weight)                                 # batch composition (dx)
    assert torch.equal(alone.view(torch.int32), dx[7:8].view(torch.int32))
    # K shards (TP): every rank's shard of dX and dW is the same bits as the slice of the one-card result
    half = weight.k_shard(1, 2)
    dx_s, dw_s = kernel.project_backward(dy, half, x[:, 1024:].contiguous())
    assert torch.equal(dx_s.view(torch.int32), dx[:, 1024:].view(torch.int32)) and torch.equal(dw_s.view(torch.int32), dw[:, 1024:].view(torch.int32))
    xr = x.float().requires_grad_()
    mp = master.clone().requires_grad_()
    schedule = ProjectionSchedule(2048, 512, 512, 4, "test")
    y = kernel.project_train(xr.bfloat16(), mp, weight, schedule=schedule)
    _same(y.detach(), kernel.project(x, weight, schedule=schedule))
    (y * dy).sum().backward()
    assert torch.equal(xr.grad.view(torch.int32), dx.bfloat16().float().view(torch.int32))
    assert torch.equal(mp.grad.view(torch.int32), dw.view(torch.int32))
