"""Run on one allocated B200 with the production fused-glue extension."""
import pytest
import torch

from isoexec.core.arch import live_device_arch

from .test_training_boundaries_cpu import check_embedding, check_hyperhead

pytestmark = pytest.mark.skipif(live_device_arch() != "sm100", reason="needs an SM100 GPU")


def test_packed_order_duplicate_weight_grad():
    check_embedding("cuda")


def test_fused_hyperhead_matches_each_bit():
    check_hyperhead("cuda")



def smoke():
    """Immediately synchronize each new device entry on a single tiny, bounded input."""
    from isoexec.models.glm5_3_flash import layers

    x = torch.arange(4 * 128, device="cuda", dtype=torch.float32).view(1, 4, 128).bfloat16().requires_grad_()
    ref = ((x.detach().float()[:, 0] + x.detach().float()[:, 1] + x.detach().float()[:, 2]
            + x.detach().float()[:, 3]) / 4).bfloat16()
    with torch.inference_mode():
        y = layers.hyperhead(x)
        torch.cuda.synchronize()
        assert torch.equal(y, ref)
        print("hyperhead serving forward 128/128", flush=True)
    y = layers.hyperhead(x)
    torch.cuda.synchronize()
    assert torch.equal(y, ref)
    print("hyperhead training forward 128/128", flush=True)
    dy = torch.ones_like(y)
    (dx,) = torch.autograd.grad(y, x, dy)
    torch.cuda.synchronize()
    assert torch.equal(dx, torch.full_like(x, 0.25))
    print("hyperhead backward 512/512", flush=True)
    w = torch.zeros((4, 128), dtype=torch.bfloat16, device="cuda", requires_grad=True)
    ids = torch.tensor([2, 1, 2], device="cuda")
    streams = layers.embed(w, ids, 4)
    torch.cuda.synchronize()
    assert streams.shape == (3, 4, 128) and not torch.count_nonzero(streams)
    (dw,) = torch.autograd.grad(streams, w, torch.ones_like(streams))
    torch.cuda.synchronize()
    expected = torch.tensor([0, 4, 8, 0], dtype=w.dtype, device=w.device)[:, None].expand_as(w)
    assert torch.equal(dw, expected)
    print("duplicate embedding backward 512/512", flush=True)


if __name__ == "__main__":
    smoke()
