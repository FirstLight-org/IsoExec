"""Psum offsets and gradient ownership for sparse BF16 expert training."""
import torch

from isoexec.ops._vendor import deep_gemm
from isoexec.ops.moe.moe_sm100.grouped_wgrad import weight_grads


def test_active_expert_offsets_skip_unused_fields_and_keep_sinks(monkeypatch):
    class Reference:
        def glm_bf16_grouped_wgrad(self, a, b, out, layout):
            assert layout.tolist() == [2, 131, 386]
            first = 0
            for i, end in enumerate(layout.tolist()):
                out[i].copy_(a[first:end].t().float() @ b[first:end].float())
                first = (end + 127) // 128 * 128

    monkeypatch.setattr(deep_gemm, "load", lambda: Reference())
    x = torch.arange(139 * 8, dtype=torch.float32).reshape(139, 8).remainder(11).bfloat16()
    dy = x.flip((0,))
    bounds = [0, 2, 6, 6, 9, 139]
    needs = [True, True, False, False, True, True, False, True, True, True]
    result = weight_grads(x, dy, bounds, 2, 4, needs, [None]*10)
    for i, grad in enumerate(result):
        e, field = divmod(i, 2)
        lo, hi = bounds[e:e+2]
        if not needs[i] or lo == hi:
            assert grad is None
        else:
            a = dy[lo:hi, 4*field:4*(field+1)]
            assert torch.equal(grad, (a.t().float() @ x[lo:hi].float()).bfloat16())
    sinks = [None]*10
    sinks[7] = object()
    assert weight_grads(x, dy, bounds, 2, 4, needs, sinks) is None
