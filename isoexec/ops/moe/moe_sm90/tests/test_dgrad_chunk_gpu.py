"""FC1's input-gradient leaf tree builds its leaf-major weight a bounded chunk of output columns at a time.

Bits: every chunking equals the one-launch program (each element is the same K chain). Memory: the transient copy
is bounded by ``DGRAD_WEIGHT_CHUNK_BYTES``, not the whole [E, H, 2I] weight (+1032 MiB per FC1 backward at
Qwen3.5-35B-A3B's 256 experts)."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                                reason="SM90 only")


def _case(experts, k2, hidden, rows, seed=0):
    from isoexec.ops.moe.moe_sm90 import ops

    g = torch.Generator(device="cuda").manual_seed(seed)
    di = torch.randn(rows, k2, device="cuda", generator=g).bfloat16()
    gate_up = (torch.randn(experts, k2, hidden, device="cuda", generator=g) * 0.02).bfloat16()
    counts = torch.bincount(torch.randint(0, experts, (rows,), device="cuda", generator=g), minlength=experts)
    counts[0] = 0  # an empty expert
    counts[1] += rows - int(counts.sum())
    return di, gate_up, ops.make_plan_from_counts(counts.to(torch.int32), rows)


@pytest.mark.parametrize("leaves", [1, 2, 4, 8])
@pytest.mark.parametrize("cap_cols", [64, 192, 512])
def test_chunked_dgrad_has_the_one_launch_bits(monkeypatch, leaves, cap_cols):
    from isoexec.ops.moe.moe_sm90 import ops

    di, gate_up, plan = _case(8, 1024, 2048, 700)
    with torch.no_grad():
        whole = ops._gemm(*ops.leaf_major_operands(di, gate_up, leaves), plan, leaves, False)
        monkeypatch.setattr(ops, "DGRAD_WEIGHT_CHUNK_BYTES", 8 * 1024 * 2 * cap_cols)
        assert ops.dgrad_chunk_columns(8, 1024, 2048, 2) == cap_cols
        chunked = ops.fc1_dgrad_leaves(di, gate_up, plan, leaves=leaves)
    torch.cuda.synchronize()
    assert torch.equal(chunked.view(torch.int32), whole.view(torch.int32))


def test_dgrad_transient_memory_is_bounded():
    from isoexec.ops.moe.moe_sm90 import ops

    rows, experts, k2, hidden = 4096, 256, 1024, 2048
    di, gate_up, plan = _case(experts, k2, hidden, rows)
    with torch.no_grad():
        ops.fc1_dgrad_leaves(di, gate_up, plan, leaves=8)  # warm the extension
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out = ops.fc1_dgrad_leaves(di, gate_up, plan, leaves=8)
        torch.cuda.synchronize()
    transient = torch.cuda.max_memory_allocated() - base - out.numel() * out.element_size()
    cols = ops.dgrad_chunk_columns(experts, k2, hidden, 2)
    bound = ops.DGRAD_WEIGHT_CHUNK_BYTES + di.numel() * 2 + rows * cols * 4 + (8 << 20)
    assert transient <= bound, f"{transient / 2**20:.0f} MiB transient > {bound / 2**20:.0f} MiB"
