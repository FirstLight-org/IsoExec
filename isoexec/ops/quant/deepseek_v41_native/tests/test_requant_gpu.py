"""The weight-sync requantizer on the GPU == native SkyRL's export on the GPU, byte for byte."""
from __future__ import annotations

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


def test_batched_experts_per_layer():
    """16 perturbed routed experts of layer 0 requantized at once == native's per-expert export."""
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
