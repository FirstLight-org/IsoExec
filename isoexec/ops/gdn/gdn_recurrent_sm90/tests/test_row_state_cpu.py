"""Plumbing of the row-addressed recurrent state (SGLang) on CPU: layout, sizes, index map and slot routing.
The kernels are replaced by recorders; the bitwise claims live in ``test_row_state_gpu.py``."""

from __future__ import annotations

import pytest
import torch

D, HK, HV, W = 4, 2, 6, 4


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("ISOEXEC_GDN_KERNEL", "recurrent")
    monkeypatch.setenv("ISOEXEC_GDN_NATIVE_KERNELS", "1")
    monkeypatch.setenv("ISOEXEC_GDN_NATIVE_STATE", "1")
    monkeypatch.setenv("ISOEXEC_GDN_CPR_MIN_PAGES", "0")
    monkeypatch.delenv("ISOEXEC_GDN_CPR_APC", raising=False)


def _pool(capacity=7):
    from isoexec.ops.gdn.gdn_recurrent_sm90.engine_state import build_row_pool

    dim = (2 * HK + HV) * D
    seen = {}
    pool = build_row_pool(max_num_seqs=capacity, slot_map_hint=capacity + 1, chunk_size=64,
                          on_alloc=lambda name, t: seen.__setitem__(name, t),
                          conv_weight=torch.zeros(dim, W, dtype=torch.bfloat16), conv_bias=None,
                          A_log=torch.zeros(HV), dt_bias=torch.zeros(HV), num_k_heads=HK, head_k_dim=D,
                          num_v_heads=HV, head_v_dim=D, activation="silu", dtype=torch.bfloat16, device="cpu")
    return pool, seen


def test_layout_is_vllm_mamba_pages_with_a_null_row():
    pool, seen = _pool()
    conv, ssm = pool.row_state()
    assert ssm.shape == (8, HV, D, D) and ssm.dtype == torch.float32
    assert conv.shape == (8, (2 * HK + HV) * D, W - 1) and conv.stride(1) == 1  # (W-1, D) storage viewed (D, W-1)
    assert seen["ssm_state"] is ssm and seen["conv_state"] is conv
    assert pool._native and pool._native_kernels


def test_flags_are_skyrls_or_refused(monkeypatch):
    monkeypatch.setenv("ISOEXEC_GDN_NATIVE_STATE", "0")
    with pytest.raises(RuntimeError, match="NATIVE_STATE"):
        _pool()


def test_state_row_bytes():
    from isoexec.ops.gdn.gdn_recurrent_sm90.engine_state import state_row_bytes

    assert state_row_bytes(num_v_heads=24, head_v_dim=128, head_k_dim=128) == 24 * 128 * 128 * 4


def test_prefill_index_map():
    from isoexec.ops.gdn.gdn_recurrent_sm90.engine_state import _prefill_index

    idx = _prefill_index(torch.tensor([3, 5, 0], dtype=torch.int32), (0, 4, 5, 7))
    assert idx.tolist() == [[3, 0, 0, 3], [5, 0, 0, 0], [0, 0, 0, 0]]


def test_prefill_rows_places_the_initial_state_in_the_output_row(monkeypatch):
    from isoexec.ops.gdn.conv_sm90.vendored import causal_conv1d as conv
    from isoexec.ops.gdn.shared import gdn_ops

    pool, _ = _pool()
    _, ssm = pool.row_state()
    for r in range(1, 8):
        ssm[r].fill_(float(r))
    got = {}
    monkeypatch.setattr(conv, "causal_conv1d_fn", lambda x, *a, **k: x)
    monkeypatch.setattr(pool, "_split_qkv_raw", lambda y, a, b: (y, y, y, a, b))

    def core(q, k, v, a, b, A_log, dt_bias, *, ssm_state, state_indices, cu_seqlens):
        got["idx"] = state_indices.clone()
        got["rows"] = {r: float(ssm_state[r, 0, 0, 0]) for r in range(8)}
        return torch.zeros(1, q.shape[1], HV, D)

    monkeypatch.setattr(gdn_ops, "gdn_native_core_kernel", core)
    i32 = lambda *v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    x = torch.zeros(6, (2 * HK + HV) * D, dtype=torch.bfloat16)
    ab = torch.zeros(6, HV, dtype=torch.bfloat16)
    pool.prefill_rows(x, ab, ab, torch.tensor([0, 2, 4, 6], dtype=torch.int32), (0, 2, 4, 6),
                      conv_rows=i32(2, 4, -1), has=torch.tensor([True, False, False]),
                      slot_in=i32(2, -1, -1), slot_out=i32(6, 4, -1))
    rows = got["rows"]
    assert rows[6] == 2.0, "continuation: slot_in's state copied into slot_out"
    assert rows[4] == 0.0, "fresh: the output row starts from zero"
    assert rows[0] == 0.0 and rows[2] == 2.0, "row 0 stays null; the source row is untouched"
    assert got["idx"].tolist() == [[6, 6], [4, 4], [0, 0]]


def test_sglang_binding_selects_the_recurrent_family(monkeypatch):
    from isoexec.ops import _dispatch
    from isoexec.runtimes.sglang import _binding

    monkeypatch.setattr(_dispatch, "selected", lambda family: "gdn.gdn_recurrent_sm90")
    assert _binding.recurrent_state_selected()
