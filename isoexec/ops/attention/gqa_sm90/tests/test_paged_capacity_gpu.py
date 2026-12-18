"""The engine core sizes its workspace by the bound the kernel plans a paged call by: the block table's capacity.

The kernel takes a paged call's segment count from the block table (columns x page size, the engine's
``max_model_len``), whatever the call's own lengths are: the one bound that holds for every replay of a captured
graph. The Python side checked and sized the workspace by the call's ``max_seqlen_k`` and the policy's G instead,
so a 16-key sequence under a wide table failed inside the kernel ("seg_workspace too small"), and a capacity past
the kernel's 255 segments per row surfaced only there.

* a short sequence under a wide table is served, with the bits it has under a narrow table;
* a reservation that states the engine's limits covers a capture at that capacity (no growth, no allocation);
* a capacity the kernel cannot serve is refused when the workspace is reserved, and by the core, by name.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="requires an SM90 GPU")

D, PAGE = 256, 16


@pytest.fixture
def engine(monkeypatch):
    from isoexec.ops.attention.gqa_sm90 import integration, spec

    def bind(target_batch):
        monkeypatch.setattr(spec, "TARGET_BATCH", target_batch)
        monkeypatch.setattr(integration, "_WORKSPACE", {})  # this test's own workspace
        return integration

    return bind


def _decode_row(n=16, hq=2, hk=1, seed=3):
    g = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g).to(torch.bfloat16)  # noqa: E731
    pages = -(-n // PAGE)
    return r(1, hq, D), r(pages, PAGE, hk, D), r(pages, PAGE, hk, D)


def _call(integration, q, k, v, n, capacity):
    table = torch.zeros((1, capacity // PAGE), dtype=torch.int32, device="cuda")
    table[0, :k.shape[0]] = torch.arange(k.shape[0], dtype=torch.int32, device="cuda")
    out = torch.empty_like(q)
    integration.paged_core(q, k, v, cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
                           seqused_k=torch.tensor([n], dtype=torch.int32, device="cuda"), block_table=table,
                           max_seqlen_q=1, max_seqlen_k=n, scale=D ** -0.5, out=out)
    return out


@pytest.mark.parametrize("target_batch,capacity", [(None, 327680), (32, 262144), (32, 327680), (16, 327680)])
def test_a_short_sequence_under_a_wide_table_is_served_with_the_narrow_table_bits(engine, target_batch, capacity):
    integration = engine(target_batch)
    q, k, v = _decode_row()
    narrow = _call(integration, q, k, v, 16, PAGE)
    wide = _call(integration, q, k, v, 16, capacity)
    assert torch.equal(narrow, wide)
    assert torch.isfinite(wide.float()).all()


def test_a_reservation_from_the_engine_limits_covers_a_capture_at_that_capacity(engine):
    integration = engine(32)
    capacity = 327680
    integration.reserve_paged_workspace(device="cuda", max_tokens=1, max_seqs=1, num_heads=2, head_dim_v=D,
                                        max_context=capacity - 3, page_size=PAGE)
    ws = integration.paged_workspace("cuda")
    q, k, v = _decode_row()
    eager = _call(integration, q, k, v, 16, capacity)
    assert integration.paged_workspace("cuda") is ws, "the reservation did not cover the table's capacity"
    table = torch.zeros((1, capacity // PAGE), dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    used = torch.tensor([16], dtype=torch.int32, device="cuda")
    out = torch.empty_like(q)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        integration.paged_core(q, k, v, cu_seqlens_q=cu, seqused_k=used, block_table=table, max_seqlen_q=1,
                               max_seqlen_k=capacity, scale=D ** -0.5, out=out)
    assert torch.cuda.memory_allocated() == before, "the captured call allocated"
    assert integration.paged_workspace("cuda") is ws
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


def test_a_capture_wider_than_the_reservation_is_refused_by_name(engine):
    integration = engine(32)
    integration.reserve_paged_workspace(device="cuda", max_tokens=1, max_seqs=1, num_heads=2, head_dim_v=D,
                                        max_context=1536, page_size=PAGE)
    q, k, v = _decode_row()
    table = torch.zeros((1, (1 << 20) // PAGE), dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    used = torch.tensor([16], dtype=torch.int32, device="cuda")
    out = torch.empty_like(q)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="reserve it before capture"):
        with torch.cuda.graph(graph):
            integration.paged_core(q, k, v, cu_seqlens_q=cu, seqused_k=used, block_table=table, max_seqlen_q=1,
                                   max_seqlen_k=16, scale=D ** -0.5, out=out)


def test_a_capacity_past_the_kernels_segments_is_refused_at_reservation_and_by_the_core(engine):
    integration = engine(1)  # S = 640 keys: 255 segments cover 163200 keys
    assert integration.core_seg_tokens(D) == 640
    with pytest.raises(ValueError, match="at most 255 per row"):
        integration.reserve_paged_workspace(device="cuda", max_tokens=1, max_seqs=1, num_heads=2, head_dim_v=D,
                                            max_context=262144, page_size=PAGE)
    assert integration.paged_workspace("cuda") is None, "a refused reservation allocated"
    integration.reserve_paged_workspace(device="cuda", max_tokens=1, max_seqs=1, num_heads=2, head_dim_v=D,
                                        max_context=255 * 640, page_size=PAGE)
    q, k, v = _decode_row()
    assert torch.equal(_call(integration, q, k, v, 16, 255 * 640), _call(integration, q, k, v, 16, PAGE))
    with pytest.raises(ValueError, match="at most 255 per row"):
        _call(integration, q, k, v, 16, 262144)
