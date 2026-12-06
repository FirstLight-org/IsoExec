"""Check stable grouped rows and exact FP32 bytes from each owner, including skew and empty ranks."""
import os
from types import SimpleNamespace

import pytest
import torch

from isoexec.ops.moe.glm_checkpoint_sm100 import compact, replicated
from isoexec.ops.moe.glm_checkpoint_sm100.ep import contiguous_map


def test_singleton_needs_no_cuda_peer_region():
    # No process group, comm handles or device calls are needed for a one-rank group.
    assert replicated._peer_region(SimpleNamespace(size=1), 4096, 8, torch.device("cpu")) is None


@pytest.mark.parametrize("alignment", [1, 16])
@pytest.mark.parametrize("tokens,world,skew", [(1, 32, True), (1, 4, True), (2, 4, True), (8, 1, False),
                                              (16, 2, False), (46, 4, False), (256, 4, False)])
def test_unique_owner_root_bits(tokens, world, skew, alignment):
    device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or Triton interpreter required")
    k, experts, width = 8, 29, 33
    emap = contiguous_map(experts, world)
    gen = torch.Generator().manual_seed(312)
    ids = torch.randint(experts, (k, tokens), generator=gen, dtype=torch.int32).T.to(device)
    if skew:
        ids.zero_()
    n = tokens * (k + 1)
    bits = torch.randint(-2**31, 2**31, (n, width), dtype=torch.int32, generator=gen).to(device)
    bits[:, 0], bits[:, 1] = -(2**31), 0x7fc00042
    gathered = []
    for rank in range(world):
        owner, local = emap.tables(rank, device)
        groups = len(emap.local_experts(rank))
        ends, src, dest, rows = compact.layout(ids, owner, local, rank, world, groups, alignment)
        tok = torch.arange(tokens, device=device)
        owners = torch.cat((owner[ids.long()], (tok % world)[:, None]), dim=1)
        owns = owners == rank
        assert torch.equal(rows.flatten(), owners.flatten() * n + torch.arange(n, device=device))
        assert torch.equal(dest >= 0, owns.flatten())
        assert torch.equal(src[dest[dest >= 0].long()], tok.repeat_interleave(k + 1)[dest >= 0])
        real = torch.zeros_like(src, dtype=torch.bool)
        real[dest[dest >= 0].long()] = True
        assert (src[~real] == -1).all()
        lids = torch.cat((local[ids.long()], torch.full_like(tok[:, None], groups - 1)), dim=1)
        start = 0
        for g in range(groups):
            assigned = dest.view(tokens, -1)[owns & (lids == g)]
            assert torch.equal(assigned, torch.arange(start, start + assigned.numel(), device=device))
            assert ends[g] == start + assigned.numel()
            start = (start + assigned.numel() + alignment - 1) // alignment * alignment
        roots = bits.new_zeros((src.numel(), width))
        roots[dest[dest >= 0].long()] = bits[dest >= 0]
        gathered.append(replicated.pack_roots(roots.view(torch.float32), dest).view(torch.int32))
    assert torch.equal(torch.cat(gathered)[rows.flatten().long()], bits)


def test_block_major_weight_addresses():
    g, n, k = 3, 384, 512
    bits = torch.randint(256, (g, n, k), dtype=torch.uint8, generator=torch.Generator().manual_seed(984))
    tiled = compact.tile_weight(bits.view(torch.float8_e4m3fn)).view(torch.uint8)
    assert tiled.shape == (g, n // 128, k // 128, 128, 128)
    # Model the two-dimensional TMA descriptor. Its row coordinate folds the expert and both tile indices.
    row = torch.arange(g * n)[:, None]
    col = torch.arange(k)[None, :]
    tma_row = (row // 128 * (k // 128) + col // 128) * 128 + row % 128
    assert torch.equal(tiled.view(-1, 128)[tma_row, col % 128], bits.view(g * n, k))


@pytest.mark.parametrize("tokens,world", [(2, 4), (8, 2), (46, 4), (128, 4)])
def test_ordered_fold_from_peer_expert_rows(tokens, world):
    device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or Triton interpreter required")
    from isoexec.ops.moe.glm_checkpoint_sm100 import ue8m0

    k, hidden = 8, 33
    emap = contiguous_map(29, world)
    groups_per_peer = -(-emap.E // world) + 1
    n = tokens * (k + 1)
    span = compact.row_capacity(n, groups_per_peer, 16)
    rng = torch.Generator().manual_seed(788)
    ids = torch.randint(emap.E, (tokens, k), dtype=torch.int32, generator=rng).to(device)
    scores = torch.randn((tokens, k), generator=rng).to(device)
    canonical = torch.randn((n, hidden), generator=rng).to(device)
    roots = []
    for rank in range(world):
        owner, local = emap.tables(rank, device)
        groups = len(emap.local_experts(rank))
        ends, source, dest, remote = compact.layout(ids, owner, local, rank, world, groups, 16,
                                                    peer_groups=groups_per_peer)
        standard = compact.layout(ids, owner, local, rank, world, groups, 16)
        assert all(torch.equal(a, b) for a, b in zip((ends, source, dest), standard))
        assert torch.equal(remote.flatten()[dest >= 0], (dest + rank * span)[dest >= 0])
        if rank == 0:
            rows = remote
        else:
            assert torch.equal(rows, remote)
        buffer = canonical.new_zeros((span, hidden))
        buffer[dest[dest >= 0].long()] = canonical[dest >= 0]
        roots.append(buffer)
    ptrs = torch.tensor([buf.data_ptr() for buf in roots], device=device)
    result = replicated.peer_combine(ptrs, rows, scores, hidden, span)
    identity = torch.arange(n, dtype=torch.int32, device=device).view(tokens, k + 1)
    expected = ue8m0.combine(canonical, identity, scores, hidden, glue="triton")
    assert torch.equal(result.view(torch.int16), expected.view(torch.int16))
