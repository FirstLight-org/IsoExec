"""A pair of width-local reductions matches each original width on arbitrary row pitches."""

import pytest
import torch

from isoexec.core.arch import live_device_arch
from isoexec.ops.norms.norms_sm100 import ops

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
SM100 = live_device_arch() == "sm100"
sm100 = pytest.mark.skipif(not SM100, reason="SM100 CUDA required")


def equal(x, y):
    assert x.shape == y.shape and x.dtype == y.dtype
    assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


def check(rows, sizes, packed, active=(True, True)):
    d = {"device": "cuda", "dtype": torch.bfloat16}
    rng = torch.Generator(device="cuda").manual_seed(845617)
    if packed:
        x = torch.randn(rows, sum(sizes) + 8, **d, generator=rng)
        a, b, _ = x.split((*sizes, 8), dim=1)
    else:
        a, b = (torch.randn(rows, n + 1, **d, generator=rng)[:, 1:] for n in sizes)
    lw, rw = (torch.randn(n, **d, generator=rng) for n in sizes)
    a, b, lw, rw = [v.requires_grad_() for v in (a, b, lw, rw)]
    eps = 1.0e-6

    def old(x, w):
        unit = torch.ones_like(w)
        return w * ops.rms_norm(x.contiguous(), unit, eps, False)

    sources = (a, b, lw, rw)
    actual = ops.dual_rms_norm_round_scale(*sources, eps)
    torch.cuda.synchronize()
    expect = (old(a, lw), old(b, rw))
    for x, y in zip(actual, expect):
        equal(x, y)
    dys = tuple(torch.randn(rows, n, **d, generator=rng) for n, enabled in zip(sizes, active) if enabled)

    def grad(out):
        return torch.autograd.grad(tuple(t for t, en in zip(out, active) if en), sources, dys, allow_unused=True)

    da, de = grad(actual), grad(expect)
    torch.cuda.synchronize()
    for u, v in zip(da, de):
        if v is None:
            assert u is None
        else:
            equal(u, v)
    with torch.inference_mode():
        y = ops.dual_rms_norm_round_scale(*sources, eps)
        for i, x in enumerate((a, b)):
            equal(y[i], ops.rms_norm_round_scale(x.contiguous(), (lw, rw)[i], eps))


@pytest.mark.parametrize(
    "rows,sizes,packed",
    [
        (0, (1536, 512), True),
        (1, (1536, 512), False),
        (37, (1536, 512), True),
        (127, (512, 1536), True),
        (193, (4096, 1536), True),
        (37, (128, 384), False),
        (641, (512, 512), True),
        (17, (7168, 5120), True),
    ],
)
def test_all_values_and_both_vjps(rows, sizes, packed):
    if rows and not SM100:
        pytest.skip("SM100 CUDA required")      # an empty input launches nothing and runs on any GPU
    check(rows, sizes, packed)


@sm100
@pytest.mark.parametrize("active", [(True, False), (False, True)])
def test_unused_output_has_no_gradient(active):
    check(11, (1536, 512), True, active)


if __name__ == "__main__":
    check(1, (1536, 512), True)
    print("Synchronized G1 1536/512 pitched pair forward, two dX and two dWeight matched")


@sm100
def test_packed_producer_adjoint_and_live_captured_weights():
    w0, w1 = 1536, 512
    args = dict(device="cuda", dtype=torch.bfloat16)
    rng = torch.Generator(device="cuda").manual_seed(1729)
    packed = torch.randn(37, w0 + w1 + 8, **args, generator=rng).requires_grad_()
    w = [torch.randn(n, **args, generator=rng).requires_grad_() for n in (w0, w1)]
    x = packed[:, :w0], packed[:, w0 : w0 + w1]

    def original():
        return tuple(
            p * ops.rms_norm(v.contiguous(), torch.ones_like(p), 1e-6, False) for v, p in zip(x, w, strict=True)
        )

    pair = lambda: ops.dual_rms_norm_round_scale(*x, *w, 1e-6)
    dy = [torch.randn(v.shape, **args, generator=rng) for v in x]
    for a, b in zip(torch.autograd.grad(pair(), (packed, *w), dy), torch.autograd.grad(original(), (packed, *w), dy)):
        equal(a, b)

    with torch.no_grad():
        eager = pair()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            recorded = pair()
        w[0].add_(0.25)
        w[1].neg_()
        packed.mul_(1.25)
        graph.replay()
        torch.cuda.synchronize()
        for current, wanted, previous in zip(recorded, original(), eager):
            equal(current, wanted)
            assert not torch.equal(current, previous)
