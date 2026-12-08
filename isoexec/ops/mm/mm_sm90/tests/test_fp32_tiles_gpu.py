"""fp32_tiles (the router's fp32 mm on sm90) computes the stock vendored launch's bits at every M and tile."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
                                reason="needs an sm90 device")


def _stock():
    from isoexec.ops.mm import mm_batch_invariant as V

    return getattr(V, "_isoexec_stock_matmul_persistent", V.matmul_persistent)


@pytest.mark.parametrize("K,N", [(2048, 256), (2048, 128), (4096, 512), (5120, 64), (7168, 256), (2056, 72)])
def test_equals_the_stock_launch_every_M_and_tile(K, N):
    from isoexec.ops.mm.mm_sm90 import fp32_tiles

    torch.manual_seed(0)
    w = torch.randn(N, K, device="cuda") * 0.02
    x = torch.randn(3000, K, device="cuda")
    full = fp32_tiles.mm_fp32(x, w.t())
    for M in (1, 3, 17, 64, 100, 129, 512, 513, 812, 1000, 1025, 3000):
        ref = _stock()(x[:M], w.t())
        got = fp32_tiles.mm_fp32(x[:M].contiguous(), w.t())
        assert torch.equal(got.view(torch.int32), ref.view(torch.int32)), (K, N, M)
        # batch invariance across the tile buckets: the first M rows of a 3000-row launch
        assert torch.equal(full[:M].view(torch.int32), got.view(torch.int32)), (K, N, M)
    for t in fp32_tiles.TILES:
        fp32_tiles.TILES, saved = ((1 << 62, *t[1:]),), fp32_tiles.TILES
        try:
            assert torch.equal(fp32_tiles.mm_fp32(x, w.t()).view(torch.int32), full.view(torch.int32)), t
        finally:
            fp32_tiles.TILES = saved


def test_installed_wrapper_serves_fp32_with_the_tiles():
    from isoexec.ops.mm import mm_batch_invariant as V
    from isoexec.ops.mm.mm_sm90 import integration

    assert integration.install_mm_sm90()
    before = integration.stats()["served_fp32"]
    x = torch.randn(64, 2048, device="cuda")
    w = torch.randn(256, 2048, device="cuda")
    y = V.mm_batch_invariant(x, w.t())
    assert integration.stats()["served_fp32"] == before + 1
    assert torch.equal(y.view(torch.int32), _stock()(x, w.t()).view(torch.int32))
