"""The weight-sync requantizer on the GPU == native SkyRL's export on the GPU (the device native exports on), byte for
byte, on released tensors of every class decoded and perturbed, and the one transcendental step on every BF16 block
maximum. Also the per-layer cost of both (``-s`` prints it). CPU statements: ``test_requant_cpu.py``."""
from __future__ import annotations

import time

import pytest
import torch

from isoexec.ops.quant.deepseek_v41_native import reference as ref
from isoexec.ops.quant.deepseek_v41_native import requant
from isoexec.ops.quant.deepseek_v41_native.tests.test_requant_cpu import (REAL, decoded, native_export, native_module,
                                                                          ours, perturbed, reference, released,
                                                                          same_bytes)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
DEV = "cuda"


@pytest.mark.parametrize("q", [448.0, 6.0])
def test_scale_step_on_the_device_equals_the_exact_statement(q):
    table = requant.scale_table(DEV, q).cpu()
    bits = torch.arange(1 << 15, dtype=torch.int32).to(torch.int16)
    amax = bits.view(torch.bfloat16)
    finite = torch.isfinite(amax.float())
    exact = (ref.ue8m0_ceil_exponent(amax[finite], q) + 127).to(torch.int16)
    assert torch.equal(table[finite], exact)
    assert torch.equal(table, requant.scale_table("cpu", q))


@pytest.mark.parametrize("name", REAL)
def test_released_tensors_equal_native_export_on_the_device(name):
    native = native_module()
    codes, scale = released(name)
    master = decoded(name, codes, scale)
    full = f"{name}.weight"
    for i, m in enumerate((master, perturbed(master, 17), perturbed(master, 18))):
        got = ours(full, m.to(DEV))
        assert same_bytes([t.cpu() for t in got], [t.cpu() for t in native_export(native, full, m.to(DEV))]), (name, i)
        assert same_bytes([t.cpu() for t in got], reference(full, m)), (name, i)


def _timed(fn, reps=3):
    fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps


def test_batched_experts_and_cost_per_layer():
    """16 routed experts of layer 0 (perturbed) requantized at once == native's per-expert export; the cost of one
    layer's experts at EP 1 (384 experts x 3 projections) extrapolated from both."""
    native = native_module()
    E = 16
    masters = {}
    for w in ("w1", "w2", "w3"):
        rows = [perturbed(decoded(f"layers.0.ffn.experts.{e}.{w}", *released(f"layers.0.ffn.experts.{e}.{w}")), e)
                for e in range(E)]
        masters[w] = torch.stack(rows).to(DEV)
    for w, m in masters.items():
        codes, scale = requant.requant_fp4_1x32(m)
        for e in range(E):
            want = native_export(native, f"layers.0.ffn.experts.{e}.{w}.weight", m[e])
            assert same_bytes((codes[e], scale[e]), want), (w, e)
    ours_s = sum(_timed(lambda m=m: requant.requant_fp4_1x32(m)) for m in masters.values())
    native_s = sum(_timed(lambda m=m: [native_export(native, f"layers.0.ffn.experts.{e}.w.weight", m[e])
                                       for e in range(E)], reps=1) for m in masters.values())
    scale_up = 384 / E
    print(f"\nrouted experts per layer (384 x 3, EP 1): ours {ours_s * scale_up * 1e3:.1f} ms, "
          f"native per-expert export {native_s * scale_up * 1e3:.1f} ms")
