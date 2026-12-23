"""GDN state rows under SGLang's mamba slot lifecycle: tracked extends, slot copies and clears."""

from types import SimpleNamespace

import pytest
import torch

from isoexec.runtimes.sglang._binding import GDNStateLayer, SlotState
from isoexec.runtimes.sglang._inputs import prefill_plan


class RunningSumPool:
    """A row-addressed pool whose outputs depend on every earlier token of the sequence.

    The convolution row and the record row each carry a running sum, so a wrong resume row, a missed
    snapshot or a wrong split point changes outputs or the stored rows.
    """

    def __init__(self, rows: int) -> None:
        self.conv, self.records = torch.zeros(rows, 1), torch.zeros(rows, 1)

    def row_state(self):
        return self.conv, self.records

    def prefill_rows(self, x, a, b, cu, cu_host, *, conv_rows, has, slot_in, slot_out):
        assert cu.tolist() == list(cu_host)
        out = torch.zeros_like(x)
        for index in range(len(cu_host) - 1):
            window = self.conv[conv_rows[index]].clone() if has[index] else torch.zeros(1)
            record = self.records[slot_in[index]].clone() if slot_in[index] >= 0 else torch.zeros(1)
            for token in range(cu_host[index], cu_host[index + 1]):
                window, record = window + x[token], record + 2 * x[token]
                out[token] = window + record
            if conv_rows[index] >= 0:
                self.conv[conv_rows[index]] = window
            if slot_out[index] >= 0:
                self.records[slot_out[index]] = record
        return out


def _resumed(pool: RunningSumPool, row: int, tokens: torch.Tensor) -> None:
    """Leave ``tokens`` already consumed in ``row`` (an earlier chunk or a copied cache state)."""
    pool.conv[row], pool.records[row] = tokens.sum(), 2 * tokens.sum()


def test_tracked_extend_matches_one_launch_and_leaves_states_at_the_tracked_tokens():
    # Requests: untracked from zero; resumed and tracked 4 tokens in (3 more follow); tracked at its last token.
    query_lens, prefixes, tracked = (5, 7, 4), (0, 3, 0), (0, 4, 4)
    own, track = torch.tensor([1, 2, 3], dtype=torch.int32), torch.tensor([4, 5, 6])
    x = torch.arange(1.0, 17.0).unsqueeze(1)
    prefix = torch.tensor([100.0, 200.0, 300.0])
    cu = [0, 5, 12, 16]
    has = torch.tensor([False, True, False])

    reference = RunningSumPool(7)
    _resumed(reference, 2, prefix)
    expected = reference.prefill_rows(x, x, x, torch.tensor(cu), cu, conv_rows=own, has=has,
                                      slot_in=torch.where(has, own, -1), slot_out=own)

    pool = RunningSumPool(7)
    _resumed(pool, 2, prefix)
    state = SimpleNamespace(gdn_rows=own, has_prefix=has, cu_q=torch.tensor(cu), cu_q_list=cu,
                            prefill_plan=prefill_plan(query_lens, prefixes, tracked, own, track))
    out = GDNStateLayer._prefill(pool, state, x, x, x)

    assert torch.equal(out, expected)
    for tensor, reference_tensor in zip(pool.row_state(), reference.row_state(), strict=True):
        assert torch.equal(tensor[1:4], reference_tensor[1:4])  # every request's own row
    at_track = prefix.sum() + x[5:9].sum()  # the resumed request after 4 tokens of this extend
    assert pool.conv[5].item() == at_track.item() and pool.records[5].item() == 2 * at_track.item()
    assert torch.equal(pool.conv[6], pool.conv[3]) and torch.equal(pool.records[6], pool.records[3])
    assert pool.conv[4].item() == 0 and pool.records[4].item() == 0  # the untracked request names no snapshot


def test_untracked_extend_is_one_launch_that_resumes_prefixes():
    own = torch.tensor([1, 2], dtype=torch.int32)
    x = torch.arange(1.0, 6.0).unsqueeze(1)
    pool = RunningSumPool(3)
    _resumed(pool, 2, torch.tensor([10.0]))
    has = torch.tensor([False, True])
    state = SimpleNamespace(gdn_rows=own, has_prefix=has, cu_q=torch.tensor([0, 2, 5]), cu_q_list=[0, 2, 5],
                            prefill_plan=None)
    out = GDNStateLayer._prefill(pool, state, x, x, x)
    assert out[2].item() == 3 * (10 + 3)  # the resumed request's first token sees its prefix
    assert pool.records[1].item() == 2 * 3 and pool.records[2].item() == 2 * (10 + 12)


def test_slot_state_carries_rows_through_clear_copy_and_host_round_trip():
    layer = SimpleNamespace(rows=lambda: (conv, records))
    conv, records = torch.arange(12.0).view(4, 3), torch.arange(8, dtype=torch.uint8).view(4, 2)
    slots = SlotState([layer])
    slots.copy_slots(torch.tensor([1, 2]), torch.tensor([3, 0]))
    assert torch.equal(conv[3], conv[1]) and torch.equal(records[0], records[2])
    saved = slots.get_cpu_slots(torch.tensor([1]))
    slots.reset_slots(torch.tensor([1, 3]))
    assert not conv[1].any() and not records[3].any() and conv[2].any()
    slots.load_cpu_slots(saved, torch.tensor([3]))
    assert torch.equal(conv[3], torch.tensor([3.0, 4.0, 5.0])) and records[3].tolist() == [2, 3]


def test_server_settings_turn_on_the_radix_cache_only_without_context_parallelism():
    from isoexec.runtimes.sglang.registration import server_settings

    raw = {"architectures": ["Qwen3_5ForConditionalGeneration"]}
    common = {"max_running_requests": 8, "capture_max_tokens": 64}
    plain = server_settings({"package": "isoexec.models.qwen3_5"}, raw, **common)
    assert plain["disable_radix_cache"] and plain["disable_overlap_schedule"] and plain["chunked_prefill_size"] == -1
    assert plain["max_mamba_cache_size"] == 8 and "mamba_radix_cache_strategy" not in plain
    cached = server_settings({"package": "isoexec.models.qwen3_5"}, raw, radix_cache=True, chunked_prefill_size=256,
                             overlap=True, **common)
    assert not cached["disable_radix_cache"] and not cached["disable_overlap_schedule"]
    assert cached["mamba_radix_cache_strategy"] == "extra_buffer" and cached["chunked_prefill_size"] == 256
    assert "max_mamba_cache_size" not in cached  # SGLang sizes the slots that hold cached prefix states
    with pytest.raises(ValueError, match="without context parallelism"):
        server_settings({"package": "isoexec.models.qwen3_5"}, raw, radix_cache=True, dcp_size=2, **common)
