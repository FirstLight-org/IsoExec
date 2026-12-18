"""The paged core's planning bound, on the host: ``paged_segments`` and what the CUSTOM backend reserves from."""

from __future__ import annotations

import types

import pytest
import torch

from isoexec.ops.attention.gqa_sm90 import integration, ops, schedule, spec


def test_paged_segments_is_the_kernels_count_for_a_table_capacity():
    assert integration.paged_segments(0, 640) == 1
    assert integration.paged_segments(16, 10240) == 1
    assert integration.paged_segments(10240, 10240) == 1
    assert integration.paged_segments(10241, 10240) == 2
    assert integration.paged_segments(262144, 5120) == 52
    assert integration.paged_segments(255 * 640, 640) == spec.MAX_ROW_SEGMENTS == 255
    with pytest.raises(ValueError, match="at most 255 per row"):
        integration.paged_segments(255 * 640 + 1, 640)
    with pytest.raises(ValueError):
        integration.paged_segments(16, 0)


@pytest.mark.parametrize("segments", [1, 2, 3, 26, 52, 255])
def test_the_workspace_for_a_capacity_covers_what_the_kernel_carves(segments):
    """fa3/flash_api_stable.cpp: lse, 4 * round4(b) + 4 metadata ints, b flags, 128, and for more than one segment
    num_sm * kBlockM * (Dv + 8) * tree_slots(n_seg) fold scratch, each region rounded up to 64 floats."""
    r = lambda n: -(-n // 64) * 64  # noqa: E731
    for total_q, heads, seqs, dv, block_m in [(1, 2, 1, 256, 64), (8192, 12, 96, 256, 64), (256, 8, 256, 128, 128),
                                              (512, 4, 64, 64, 192)]:
        slots = 1 if segments <= 2 else segments.bit_length()
        kernel = (r(heads * total_q) + r(4 * (-(-seqs // 4) * 4) + 4) + r(seqs) + 128
                  + (r(132 * block_m * (dv + 8) * slots) if segments > 1 else 0))
        assert integration.paged_workspace_floats(total_q, heads, seqs, dv, 132, segments=segments) >= kernel
        assert ops.workspace_floats(total_q, heads, seqs, dv, 132, segments=segments) >= kernel


def test_a_stated_capacity_never_sizes_below_the_policys_segments(monkeypatch):
    monkeypatch.setattr(spec, "TARGET_BATCH", 1)
    planned = max(schedule.schedule_for(d).G for d in spec.SEG_HEAD_DIMS)
    assert planned == 16
    assert (integration.paged_workspace_floats(1, 2, 1, 256, 132, segments=1)
            == integration.paged_workspace_floats(1, 2, 1, 256, 132)
            == integration.paged_workspace_floats(1, 2, 1, 256, 132, segments=planned))
    assert (integration.paged_workspace_floats(1, 2, 1, 256, 132, segments=255)
            > integration.paged_workspace_floats(1, 2, 1, 256, 132))


def test_the_custom_backend_reserves_from_max_model_len_and_the_block_size(monkeypatch):
    backend = pytest.importorskip("isoexec.ops.attention.varlen_backend")
    seen = {}

    def reserve(*, device, max_tokens, max_seqs, num_heads, head_dim_v, max_context=None, page_size=None):
        seen.update(max_tokens=max_tokens, max_seqs=max_seqs, num_heads=num_heads, head_dim_v=head_dim_v,
                    max_context=max_context, page_size=page_size)

    monkeypatch.setattr(backend, "paged_cache_contract", lambda: types.SimpleNamespace(reserve_paged_workspace=reserve))
    model = types.SimpleNamespace(max_model_len=1536, get_head_size=lambda: 256,
                                  get_num_attention_heads=lambda parallel: 12)
    config = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_batched_tokens=8192, max_num_seqs=96), model_config=model,
        parallel_config=types.SimpleNamespace(prefill_context_parallel_size=1))
    backend._reserve_paged_workspace(types.SimpleNamespace(head_size=256, block_size=64), config, torch.device("cuda"))
    assert seen == {"max_tokens": 8192, "max_seqs": 96, "num_heads": 12, "head_dim_v": 256, "max_context": 1536,
                    "page_size": 64}

    legacy = {}
    monkeypatch.setattr(backend, "paged_cache_contract", lambda: types.SimpleNamespace(
        reserve_paged_workspace=lambda *, device, max_tokens, max_seqs, num_heads, head_dim_v: legacy.update(ok=True)))
    backend._reserve_paged_workspace(types.SimpleNamespace(head_size=256, block_size=64), config, torch.device("cuda"))
    assert legacy == {"ok": True}  # a package whose reservation takes no capacity is called as before
