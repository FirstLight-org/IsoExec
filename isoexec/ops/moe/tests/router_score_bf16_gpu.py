"""GPU regression: the BF16-A router product has the bits of the FP32 cast + persistent kernel (SM90)."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                                reason="SM90 only")


@pytest.mark.parametrize("m", [1, 17, 256, 257, 513, 4096, 10240, 12289])
@pytest.mark.parametrize("kind", ["normal", "wide", "special"])
def test_router_bf16a_matches_cast_then_persistent(m, kind):
    from isoexec.ops.mm import mm_batch_invariant as V
    from isoexec.ops.moe.eager import router_config
    from isoexec.ops.moe.moe_sm90 import moe_batch_invariant  # noqa: F401 -- installs the persistent kernel
    from isoexec.ops.moe.router_score import router_score_bf16a

    stock = getattr(V, "_isoexec_stock_matmul_persistent", V.matmul_persistent)
    torch.manual_seed(m)
    w = (torch.randn(256, 2048, device="cuda") * 0.02).bfloat16().float()
    x = torch.randn(m, 2048, device="cuda")
    if kind == "wide":
        x = x * torch.exp(torch.randn(m, 1, device="cuda") * 8)
    if kind == "special":
        x[0, :7] = torch.tensor([0.0, -0.0, 1e-40, -1e-40, 3e38, -3e38, 1e-38])
    x = x.bfloat16()
    cfg = router_config(m, 256)
    ref = stock(x.float().contiguous(), w.t(), config=cfg)
    for geometry in (cfg, dict(cfg, BLOCK_SIZE_N=32), dict(cfg, BLOCK_SIZE_K=32)):
        got = router_score_bf16a(x, w, geometry)
        assert torch.equal(ref.view(torch.int32), got.view(torch.int32))
    if kind == "wide" and m > 1:
        # Mutation: the same products in another K order (halves swapped) must be observably different,
        # so the equality above is a statement about the chain, not about the values.
        swap = torch.cat([torch.arange(1024, 2048), torch.arange(0, 1024)]).cuda()
        moved = router_score_bf16a(x[:, swap].contiguous(), w[:, swap].contiguous(), cfg)
        assert not torch.equal(ref.view(torch.int32), moved.view(torch.int32))
