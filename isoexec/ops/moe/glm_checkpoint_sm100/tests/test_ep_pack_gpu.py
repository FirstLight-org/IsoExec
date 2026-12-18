"""Exact correspondence between wire bytes and canonical route slots, including masked peer capacity."""
import os
from types import SimpleNamespace

import pytest
import torch

from isoexec.ops.moe.glm_checkpoint_sm100.ep_pack import pack


@pytest.mark.parametrize("tokens,peers,k,width,skew", [
    (0, 2, 8, 37, False), (1, 4, 3, 4096, True), (32, 4, 8, 37, False),
    (33, 3, 8, 37, True), (133, 2, 7, 37, False), (3, 5, 4, 513, False)])
@pytest.mark.parametrize("fixed", [False, True])
def test_ep_pack(tokens, peers, k, width, skew, fixed):
    if os.getenv("TRITON_INTERPRET") == "1":
        device = "cpu"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        pytest.skip("CUDA or Triton interpreter required")
    gen = torch.Generator().manual_seed(923)
    owners = (torch.randperm(peers * 7, generator=gen) % peers).to(device)
    local = torch.arange(owners.numel(), device=device) // peers
    ids = torch.randint(owners.numel(), (k, tokens), generator=gen, dtype=torch.int32).T.to(device)
    if skew:
        ids = torch.full_like(ids, 1, dtype=torch.int64)
    # Non-contiguous input with arbitrary BF16 bit patterns, including signed zero and NaNs.
    bits = torch.randint(-32768, 32768, (tokens, 2 * width - 1), generator=gen, dtype=torch.int16).to(device)
    x = bits.view(torch.bfloat16)[:, ::2]
    ids_flat = ids.reshape(-1).long()
    owners_per_route = owners[ids_flat]
    lengths = torch.bincount(owners_per_route, minlength=peers).tolist()
    capacity = max(lengths) + 3 if fixed else None
    comm = SimpleNamespace(size=peers, counts_device=lambda counts: counts.flip(0))
    rows, lids, send, recv, home = pack(x, ids, owners, local, comm, capacity)
    expected_send = [capacity] * peers if fixed else lengths
    assert send == expected_send
    assert recv == (expected_send if fixed else expected_send[::-1])
    expected_rows = torch.zeros_like(rows)
    expected_lids = torch.zeros_like(lids)
    expected_home = torch.empty(tokens * k, dtype=torch.int32, device=device)
    offset = 0
    for peer, count in enumerate(lengths):
        order = (owners_per_route == peer).nonzero().flatten()
        expected_rows[offset:offset + count] = x.index_select(0, order // k)
        expected_lids[offset:offset + count] = local[ids_flat[order]]
        expected_home[order] = torch.arange(offset, offset + count, dtype=torch.int32, device=device)
        offset += expected_send[peer]
    assert rows.dtype == torch.bfloat16 and lids.dtype == torch.int64 and home.dtype == torch.int32
    assert torch.equal(rows.view(torch.int16), expected_rows.view(torch.int16))
    assert torch.equal(lids, expected_lids)
    assert torch.equal(home[:, :k].reshape(-1), expected_home)
    assert torch.equal(home[:, k], offset + torch.arange(tokens, dtype=torch.int32, device=device))
