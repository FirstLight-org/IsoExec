"""The no-grad router's narrow launch geometry gives the trainer's router bits (engine == trainer).

The trainer scores under grad through aten::mm (the batch-invariant persistent kernel, default geometry); the
engine scores without grad and launches the same kernel with ``eager.router_config``'s tiles. Same K
chain per element, so the bits must agree for every M, and a row alone must equal itself inside any batch.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="SM90 only")


@pytest.fixture(scope="module", autouse=True)
def installs():
    from isoexec.ops.moe.moe_sm90 import moe_batch_invariant
    from isoexec.runtimes.precision import pin_fp32_ieee

    pin_fp32_ieee()
    before = moe_batch_invariant._matmul_invariance_lib
    moe_batch_invariant._install_moe_matmul_invariance()
    yield
    if before is None and moe_batch_invariant._matmul_invariance_lib is not None:
        moe_batch_invariant._matmul_invariance_lib._destroy()  # don't leak the global aten::mm override
        moe_batch_invariant._matmul_invariance_lib = None


@pytest.mark.parametrize("experts,hidden", [(256, 2048), (128, 2048), (384, 5120), (64, 1024)])
def test_no_grad_router_equals_grad_router(experts, hidden, monkeypatch):
    from isoexec.ops.mm import mm_batch_invariant as bi
    from isoexec.ops.moe.eager import ROUTER_NARROW_ROWS, route_score_fp32

    narrow = []
    real = bi.matmul_persistent

    def counted(a, b, bias=None, *, config=None):
        narrow.append(config is not None)
        return real(a, b, bias, config=config)

    monkeypatch.setattr(bi, "matmul_persistent", counted)
    from isoexec.ops.moe import router_score

    real_bf16a = router_score.router_score_bf16a

    def counted_bf16a(x, w, config):
        narrow.append(config is not None)
        return real_bf16a(x, w, config)

    monkeypatch.setattr(router_score, "router_score_bf16a", counted_bf16a)

    g = torch.Generator(device="cuda").manual_seed(experts + hidden)
    w = torch.randn(experts, hidden, device="cuda", generator=g) * 0.05
    for m in (1, 2, 3, 17, 64, 100, 129, 256, 257, 512, 513, 812, 1000, ROUTER_NARROW_ROWS, ROUTER_NARROW_ROWS + 1,
              3000, 10240, 12289, 16384):
        x = torch.randn(m, hidden, device="cuda", generator=g).bfloat16()
        with torch.no_grad():
            engine = route_score_fp32(x, w)
            alone = route_score_fp32(x[:1], w)
            again = route_score_fp32(x, w)
        trainer = route_score_fp32(x, w.clone().requires_grad_())
        assert trainer.requires_grad
        assert torch.equal(engine.view(torch.int32), trainer.detach().view(torch.int32)), m
        assert torch.equal(alone.view(torch.int32), engine[:1].view(torch.int32)), m
        assert torch.equal(again.view(torch.int32), engine.view(torch.int32)), m
    assert sum(narrow) >= 3 * 19  # either kernel, both counted  # router_config served every no-grad call
