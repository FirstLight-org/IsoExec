"""Whole BF16 clamped-activation outputs and gradients against the real ATen CUDA program."""
from hashlib import sha256
from inspect import getsource

import pytest
import torch

from isoexec.models.glm5_3_flash.seams import Bf16MasterProjections
from isoexec.ops.moe.shared import clamped_rows

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")


# The reference BF16 training activation; its source is pinned by the sha256 check below.
stock = Bf16MasterProjections._swiglu


def check(gate, up, dy, needs=(True, True)):
    gate = gate.detach().requires_grad_(needs[0])
    up = up.detach().requires_grad_(needs[1])
    args = [v for v in (gate, up) if v.requires_grad]
    expected = stock(gate, up)
    reference = torch.autograd.grad(expected, args, dy)
    actual = clamped_rows.swiglu_parts_training(gate, up)
    torch.cuda.synchronize()
    gradient = torch.autograd.grad(actual, args, dy)
    torch.cuda.synchronize()
    for a, b in zip((expected, *reference), (actual, *gradient), strict=True):
        words_a, words_b = a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)
        mask = words_a != words_b
        if mask.any().item():
            pos = mask.nonzero()[0]
            i, j = pos.tolist()
            raise AssertionError((mask.sum().item(), (i, j), gate[i,j].item(), up[i,j].item(), dy[i,j].item(),
                                  words_a[i,j].item(), words_b[i,j].item()))


def test_pinned_bf16_clamp_subgradient_at_exactly_representable_boundaries():
    assert sha256(getsource(stock).encode()).hexdigest() == "9024a0c47c857a40ba588a6f7f540290ff2b92cf36cc208625301431c3f17aed"
    gate = torch.tensor([[-11., -10., -9., 9., 10., 11.]], dtype=torch.bfloat16, requires_grad=True)
    up = gate.detach().clone().requires_grad_()
    dg, du = torch.autograd.grad(stock(gate, up).float().sum(), (gate, up))
    assert torch.equal(dg[:, 4:], torch.zeros_like(dg[:, 4:]))
    assert torch.equal(du[:, [0,1,4,5]], torch.zeros_like(du[:, [0,1,4,5]]))
    assert torch.count_nonzero(dg[:, 1:4]).item() == 3
    assert torch.count_nonzero(du[:, 2:4]).item() == 2


@GPU
@pytest.mark.parametrize("rows,width", [(0,37), (1,0), (37,193), (127,3072), (193,12288), (641,3072)])
def test_odd_shapes_and_one_sided_gradients(rows, width):
    rng = torch.Generator(device="cuda").manual_seed(1991)
    gate, up = (torch.randn((rows,width+7), generator=rng, device="cuda").mul_(9).bfloat16()[:, :width]
                for _ in range(2))
    # Column-major cotangent exercises arbitrary gradient strides.
    dy = torch.randn((width,rows), generator=rng, device="cuda").bfloat16().T
    for needs in ((True,True), (False,True), (True,False)):
        check(gate, up, dy, needs)


@GPU
def test_all_finite_bf16_gates_clamps_subnormals_and_signed_zeros():
    values = torch.arange(65536, device="cuda", dtype=torch.int32).short().view(torch.bfloat16)
    values = values[values.isfinite()].view(1, -1)
    # Cross all finite gate rows with saturated/unclamped up values, signs, and a gradient large
    # enough to expose a flushed fp32 subnormal sigmoid in the negative tail.
    for up_value, dy_value in ((-11., 0.5), (-10., -7.), (-0., 1.), (9.75, 32768.), (10., -1.), (11., 0.125)):
        up = torch.full_like(values, up_value)
        dy = torch.full_like(values, dy_value)
        check(values, up, dy)
    check(torch.full_like(values, -2.25), values, torch.full_like(values, -0.625))


def test_sm100_compiles_ordered_fp32_derivative_offline():
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    job = clamped_rows._swiglu_backward
    for wg, wu in ((True,True), (False,True), (True,False)):
        const = dict(I=3072, GS=3080, US=3080, DS=3072, WRITE_GATE=wg, WRITE_UP=wu, BLOCK=512)
        signature = {n: "constexpr" if n in const else "*bf16" for n in job.arg_names}
        compiled = triton.compile(ASTSource(job,signature,constexprs=const), target=GPUTarget("cuda", 100, 32),
                                  options={"enable_fp_fusion": False, "enable_reflect_ftz": False})
        ptx = compiled.asm["ptx"]
        assert "div.rn.f32" in ptx and "div.rn.ftz" not in ptx and "atom." not in ptx
        if wg:
            assert "fma.rn.f32" in ptx


if __name__ == "__main__":
    g = torch.tensor([[-10., -1.5, -0., 0., 9.5, 10., 11.]], device="cuda").bfloat16()
    check(g, -g, torch.ones_like(g))
    print("ordered clamped SwiGLU forward and both input gradients synchronized", flush=True)
