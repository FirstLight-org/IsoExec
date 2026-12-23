"""Normalize padded recurrence slots once per step without changing convolution or snapshot rows."""

from types import SimpleNamespace

import pytest
import torch

from isoexec.runtimes.sglang._binding import GDNStateLayer
from isoexec.runtimes.sglang._inputs import _gdn_decode_slots


@pytest.fixture
def engine_state():
    pytest.importorskip("triton")
    from isoexec.ops.gdn.gdn_cpr_sm90 import engine_state

    return engine_state


def _pool(rows, output, seen, monkeypatch, engine_state):
    def conv(x, conv_state, weight, bias, activation, *, conv_state_indices):
        assert conv_state_indices is rows
        return x

    def decode(q, k, v, a, b, A, dt, records, slot_in):
        seen.append(slot_in)
        return output

    monkeypatch.setattr(engine_state.conv, "causal_conv1d_update", conv)
    monkeypatch.setattr(engine_state.ops, "decode", decode)
    pool = SimpleNamespace(conv_state=None, conv_weight=None, conv_bias=None, activation="silu",
                           A_log=None, dt_bias=None, records=None,
                           _null32=torch.tensor(-1, dtype=torch.int32), accepts_decode_slot_in=True,
                           # decode_rows takes q/k/v as column views of the conv output
                           num_k_heads=1, head_k_dim=128, num_v_heads=1, head_v_dim=128)
    pool._split_qkv_raw = lambda y, a, b: (y, y, y, a, b)
    pool.decode_rows = lambda *args, **kwargs: engine_state.CprSm90GDN.decode_rows(pool, *args, **kwargs)
    return pool


def test_all_gdn_layers_reuse_one_prepared_slot_tensor(monkeypatch, engine_state):
    rows = torch.tensor([0, 7, -4, 2], dtype=torch.int32)
    original = rows.clone()
    shared = _gdn_decode_slots(rows)
    assert shared.tolist() == [-1, 7, -1, 2]
    state = SimpleNamespace(mode="decode", cp_prefill=False, gdn_rows=rows,
                            gdn_slot_in=shared, gdn_order=[], track_mask=None)
    seen, output = [], torch.zeros(4, 1, 128, dtype=torch.bfloat16)
    pools = [_pool(rows, output, seen, monkeypatch, engine_state) for _ in range(2)]

    def refuse(*args, **kwargs):
        raise AssertionError("per-layer slot normalization must not launch")

    monkeypatch.setattr(torch, "where", refuse)
    q, k, v = (torch.randn(4, 1, 128, dtype=torch.bfloat16) for _ in range(3))
    ab = torch.zeros(4, 1, dtype=torch.bfloat16)
    for pool in pools:
        layer = GDNStateLayer.__new__(GDNStateLayer)
        torch.nn.Module.__init__(layer)
        layer._step, layer._pool, layer._defer_ab = lambda: state, pool, lambda _: True
        result = layer(q, k, v, ab, ab, ab, ab, None,
                       conv_weight=torch.zeros(384, 1, 4, dtype=torch.bfloat16))
        assert result is output
    assert len(seen) == 2 and all(slots is shared for slots in seen)
    assert torch.equal(rows, original), "convolution and snapshot rows must retain their original values"


def test_direct_pool_call_keeps_the_existing_normalization_fallback(monkeypatch, engine_state):
    rows = torch.tensor([0, 7, -4, 2], dtype=torch.int32)
    seen, output = [], torch.zeros(4, 1, 128, dtype=torch.bfloat16)
    pool = _pool(rows, output, seen, monkeypatch, engine_state)
    x = torch.zeros(4, 384, dtype=torch.bfloat16)
    assert pool.decode_rows(rows, x, x, x) is output
    assert seen[0].tolist() == [-1, 7, -1, 2]


@pytest.mark.parametrize("rows", [None, torch.empty(0, dtype=torch.int32),
                                  torch.tensor([3, 99, -3, 0, 5, -8], dtype=torch.int32)[::2]])
def test_absent_empty_and_noncontiguous_rows(rows):
    slots = _gdn_decode_slots(rows)
    if rows is None:
        assert slots is None
    else:
        assert slots.dtype == rows.dtype and slots.shape == rows.shape
        assert slots.tolist() == [int(row) if row > 0 else -1 for row in rows]
