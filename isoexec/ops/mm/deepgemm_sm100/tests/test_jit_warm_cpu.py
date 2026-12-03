"""CPU contract of the JIT warm's launches: the operands it builds have the kernel's dtypes whatever torch's default
dtype is. An engine warms its list while it loads, under vLLM's BF16 default dtype."""
import pytest
import torch

from isoexec.ops.mm.deepgemm_sm100 import jit_warm
from isoexec.ops.mm.glm_fp8_sm100 import ue8m0


@pytest.mark.parametrize("default", [torch.float32, torch.bfloat16])
def test_glm_fp8_combine_warm_passes_fp32_roots_and_weights(monkeypatch, default):
    seen = []

    class DeepGemm:
        def glm_fp8_combine(self, roots, rows, weights):
            seen.append((roots.dtype, tuple(roots.shape), rows.dtype, tuple(rows.shape), weights.dtype,
                         tuple(weights.shape)))

    monkeypatch.setattr(ue8m0, "_dg", DeepGemm)
    row = {"kind": "glm_fp8_combine", "width": 64, "top_k": 8, "slots": 9, "inference": True}
    previous = torch.get_default_dtype()
    torch.set_default_dtype(default)
    try:
        jit_warm._call(row, 1, {}, "cpu")
        jit_warm._call(row, 2, {}, "cpu")     # one fixed layout: launched at m = 1 only
    finally:
        torch.set_default_dtype(previous)
    assert seen == [(torch.float32, (1, 64), torch.int32, (1, 9), torch.float32, (1, 8))]
