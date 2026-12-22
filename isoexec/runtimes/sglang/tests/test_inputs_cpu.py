"""SGLang batch facts the native model reads before its graph runs."""

from types import SimpleNamespace

import pytest
import torch

from isoexec.runtimes.engine_ops import BindingError


def test_attention_dp_padding_is_not_a_request_token(monkeypatch):
    pytest.importorskip("sglang")
    from sglang.srt import runtime_context
    from sglang.srt.model_executor import forward_context

    from isoexec.runtimes.sglang._inputs import step_state

    backend = SimpleNamespace(req_to_token_pool=SimpleNamespace(req_to_token=torch.arange(32).view(2, 16)),
                              token_to_kv_pool=object())
    monkeypatch.setattr(forward_context, "get_attn_backend", lambda: backend)
    monkeypatch.setattr(runtime_context, "get_parallel", lambda: SimpleNamespace(attn_dcp_size=1))
    # One 1-token request, padded to the attention-TP2 multiple by SGLang's MLP sync.
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(name="EXTEND"), batch_size=1, input_ids=torch.tensor([5, 0]),
        positions=torch.tensor([0, 0]), req_pool_indices=torch.tensor([1]), req_pool_indices_cpu=[1],
        seq_lens=torch.tensor([1]), seq_lens_cpu=[1], extend_seq_lens_cpu=[1], extend_prefix_lens_cpu=[0],
        out_cache_loc=torch.tensor([7, 0]), out_cache_loc_is_physical=False, global_num_tokens_cpu=[2, 2],
    )
    state = step_state(batch, page_size=16)
    assert state.tokens == 1
    assert state.write_loc.loc.tolist() == [7]

    batch.global_num_tokens_cpu = None
    with pytest.raises(BindingError, match="do not cover"):
        step_state(batch, page_size=16)


def test_prefill_cp_context_keeps_the_captured_scalar_types():
    from isoexec.runtimes.sglang._inputs import StepState, sequence_context

    def step(cp_prefill):
        return StepState(mode="extend", batch_size=1, query_lens=(6,), seq_lens_cpu=(6,),
                         req_pool_indices=torch.tensor([1]),
                         cu_q=torch.tensor([0, 6], dtype=torch.int32), seq_lens=torch.tensor([6]),
                         block_table=torch.zeros(1, 1, dtype=torch.int32), max_q=6, max_k=6, kv_pool=None,
                         write_loc=None, forward_batch=None, cp_prefill=cp_prefill)

    full = sequence_context(step(False), None, torch.arange(6), mrope=False)
    # Zigzag prefill CP: this rank holds 3 of the 6 rows.
    local = sequence_context(step(True), None, torch.tensor([0, 1, 5]), mrope=False)
    assert type(local.max_kv) is type(full.max_kv) is int
    assert local.max_kv >= local.max_q


def test_extend_resumes_prefixes_and_plans_the_states_sglang_tracks(monkeypatch):
    pytest.importorskip("sglang")
    from sglang.srt import runtime_context
    from sglang.srt.model_executor import forward_context

    from isoexec.runtimes.sglang._inputs import step_state

    metadata = SimpleNamespace(mamba_cache_indices=torch.tensor([3, 5]), mamba_track_indices=torch.tensor([7, 9]))
    backend = SimpleNamespace(req_to_token_pool=SimpleNamespace(req_to_token=torch.arange(3 * 256).view(3, 256)),
                              token_to_kv_pool=object(),
                              linear_attn_backend=SimpleNamespace(forward_metadata=metadata))
    monkeypatch.setattr(forward_context, "get_attn_backend", lambda: backend)
    monkeypatch.setattr(runtime_context, "get_parallel", lambda: SimpleNamespace(attn_dcp_size=1))
    monkeypatch.setattr(runtime_context, "mamba_cache_chunk_size", lambda: 64)
    # Request 0 resumes a 64-token cached prefix with 100 new tokens and is tracked 64 tokens in (SGLang
    # passes the sequence end, 164); request 1 is a fresh 10-token prompt, too short to track.
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(name="EXTEND"), batch_size=2, input_ids=torch.zeros(110, dtype=torch.long),
        positions=torch.zeros(110, dtype=torch.long), req_pool_indices=torch.tensor([1, 2]),
        seq_lens=torch.tensor([164, 10]), seq_lens_cpu=[164, 10], extend_seq_lens_cpu=[100, 10],
        extend_prefix_lens_cpu=[64, 0], out_cache_loc=torch.arange(110), out_cache_loc_is_physical=False,
        mamba_prefill_track_mask_cpu=[True, False], mamba_track_seqlens_cpu=[164, -1],
    )
    state = step_state(batch, page_size=16)
    assert state.gdn_rows.tolist() == [3, 5] and state.has_prefix.tolist() == [True, False]
    plan = state.prefill_plan
    assert plan.cu_host == (0, 64, 100, 110)  # request 0 splits at its tracked token
    assert plan.slot_in.tolist() == [3, -1, -1] and plan.slot_out.tolist() == [7, -1, 5]
    assert plan.tail_tokens.tolist() == list(range(64, 100)) and plan.tail_track.tolist() == [7]

    batch.mamba_track_seqlens_cpu = [64, -1]  # a tracked length inside the cached prefix
    with pytest.raises(BindingError, match="tracked length"):
        step_state(batch, page_size=16)
