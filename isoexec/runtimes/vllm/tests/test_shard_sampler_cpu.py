"""Eligibility of the Model Runner V2 vocab-parallel sampling head (vllm_patches._v2_shard_sample).

Every step it cannot serve bitwise must decline to vLLM's gathered path; an eligible step must call the
shard head with the request mapping, the sampler's own temperature/seed tensors and the row positions."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from isoexec.runtimes.vllm import vllm_patches as vp


class _Sampler:
    def __init__(self, nreq=4, vocab=128):
        self.compute_nans = False
        self.trace_replay_state = None
        self.return_sampling_mask = False
        self.use_fp64_gumbel = False
        self.logprobs_mode = "raw_logprobs"
        self.needs_logits_processing = np.zeros(nreq, dtype=bool)
        self.dims = (0, 0)
        self.sampling_states = SimpleNamespace(
            vocab_size=vocab,
            top_k=SimpleNamespace(np=np.full(nreq, vocab)),
            top_p=SimpleNamespace(np=np.ones(nreq, dtype=np.float32)),
            temperature=SimpleNamespace(gpu=torch.ones(nreq), np=np.ones(nreq, dtype=np.float32)),
            min_p=SimpleNamespace(np=np.zeros(nreq, dtype=np.float32)),
            seeds=SimpleNamespace(gpu=torch.arange(nreq, dtype=torch.int64)),
            seeds_set=np.ones(nreq, dtype=bool),
        )
        self.req_states = SimpleNamespace(prefill_len=SimpleNamespace(gpu=torch.zeros(nreq, dtype=torch.int64)))

    def get_logprobs_dims(self, idx_np):
        return self.dims


def _setup(monkeypatch):
    calls = []

    def fake_shard_sample(local, **kw):
        calls.append(kw)
        n = local.shape[0]
        return torch.arange(n), torch.zeros(n), torch.ones(n, dtype=torch.int64)

    from isoexec.ops import logprobs

    monkeypatch.setattr(logprobs, "shard_sample", fake_shard_sample, raising=False)
    sampler = _Sampler()
    model = SimpleNamespace(_tp_group=None, isoexec_shard_logits=lambda h: h, isoexec_shard_nan_col=5)
    runner = SimpleNamespace(sampler=sampler, model=model, batch_sharder=None)
    batch = SimpleNamespace(
        num_reqs=3, num_draft_tokens=0, idx_mapping_np=np.array([0, 2, 3]), idx_mapping=torch.tensor([0, 2, 3]),
        logits_indices=torch.tensor([1, 4, 7]), expanded_idx_mapping=torch.tensor([0, 2, 3], dtype=torch.int64),
        positions=torch.arange(8, dtype=torch.int64) * 10, seq_lens=torch.ones(3, dtype=torch.int32),
        cu_num_logits=torch.tensor([0, 1, 2, 3]))
    return runner, batch, calls


def _call(runner, batch, grammar=None):
    return vp._v2_shard_sample(
        runner, torch.randn(8, 16), batch, grammar, sampler_cls=_Sampler,
        sampler_output_cls=lambda **kw: SimpleNamespace(**kw),
        logprobs_tensors_cls=lambda **kw: SimpleNamespace(**kw),
        get_num_sampled_and_rejected=lambda *a: (torch.ones(3, dtype=torch.int64), torch.zeros(3, dtype=torch.int64)),
        temperature_tensor=lambda: None)


def test_eligible_step_is_served(monkeypatch):
    runner, batch, calls = _setup(monkeypatch)
    out = _call(runner, batch)
    assert out is not None and len(calls) == 1
    kw = calls[0]
    assert kw["req_of_row"].dtype == torch.int32 and kw["req_of_row"].tolist() == [0, 2, 3]
    assert kw["row_pos"].tolist() == [10, 40, 70]
    assert kw["req_seed"] is runner.sampler.sampling_states.seeds.gpu and kw["ranks"] is True
    assert kw["nan_col"] == 5
    sampler_output = out[0]
    assert sampler_output.sampled_token_ids.shape == (3, 1)
    assert sampler_output.logprobs_tensors.logprobs.shape == (3, 1)


def test_no_logprobs_skips_the_rank_reduction(monkeypatch):
    runner, batch, calls = _setup(monkeypatch)
    runner.sampler.dims = None
    out = _call(runner, batch)
    assert out[0].logprobs_tensors is None and calls[0]["ranks"] is False


@pytest.mark.parametrize("breaker", [
    "grammar", "batch_sharder", "draft", "expanded", "processing", "top_k", "top_p", "topk_logprobs", "logits_mode",
    "nans", "fp64", "mask", "no_model_head", "head_declines", "not_prepared", "subclass",
])
def test_ineligible_steps_decline(monkeypatch, breaker):
    runner, batch, calls = _setup(monkeypatch)
    s = runner.sampler
    grammar = None
    if breaker == "grammar":
        grammar = object()
    elif breaker == "batch_sharder":
        runner.batch_sharder = object()
    elif breaker == "draft":
        batch.num_draft_tokens = 1
    elif breaker == "expanded":
        batch.logits_indices = torch.tensor([1, 2, 4, 7])
    elif breaker == "processing":
        s.needs_logits_processing[2] = True
    elif breaker == "top_k":
        s.sampling_states.top_k.np[3] = 5
    elif breaker == "top_p":
        s.sampling_states.top_p.np[0] = 0.9
    elif breaker == "topk_logprobs":
        s.dims = (5, 0)
    elif breaker == "logits_mode":
        s.logprobs_mode = "raw_logits"
    elif breaker == "nans":
        s.compute_nans = True
    elif breaker == "fp64":
        s.use_fp64_gumbel = True
    elif breaker == "mask":
        s.return_sampling_mask = True
    elif breaker == "no_model_head":
        runner.model = SimpleNamespace(_tp_group=None)
    elif breaker == "head_declines":
        runner.model = SimpleNamespace(_tp_group=None, isoexec_shard_logits=lambda h: None, isoexec_shard_nan_col=5)
    elif breaker == "not_prepared":
        runner.model.isoexec_shard_nan_col = None
    elif breaker == "subclass":
        runner.sampler = type("Watermark", (_Sampler,), {})()
    assert _call(runner, batch, grammar) is None
    assert not calls


# ------------------------------------------------------------------------- install-time and init-time gates
def test_version_pin_refuses_other_triton(monkeypatch):
    triton = pytest.importorskip("triton")
    pytest.importorskip("vllm.v1.worker.gpu.sample.gumbel")
    monkeypatch.setattr(triton, "__version__", "9.9.0")
    assert "Triton 9.9.0" in vp.shard_sampler_version_refusal()


def test_version_pin_matches_the_installed_vllm():
    """The pinned digest is the installed vLLM's gumbel source (a vLLM bump must re-verify and re-pin)."""
    pytest.importorskip("vllm.v1.worker.gpu.sample.gumbel")
    import triton

    if ".".join(triton.__version__.split(".")[:2]) != vp.SHARD_SAMPLER_TRITON:
        pytest.skip("another Triton")
    assert vp.shard_sampler_version_refusal() is None


def test_version_pin_refuses_a_changed_gumbel_source(monkeypatch):
    gumbel = pytest.importorskip("vllm.v1.worker.gpu.sample.gumbel")
    monkeypatch.setattr(gumbel, "gumbel_sample", lambda *a, **k: None)  # source differs
    refusal = vp.shard_sampler_version_refusal()
    assert refusal is not None


@pytest.mark.parametrize("got,expected", [([1023, 1023], 1023), ([0, 0], 0), ([3, 4], None), ([4096, 4096], None),
                                          ([-1, -1], None)])
def test_all_nan_column_probe_requires_one_in_range_column(monkeypatch, got, expected):
    gumbel = pytest.importorskip("vllm.v1.worker.gpu.sample.gumbel")
    seen = {}

    def fake(logits, req, temp, seed, pos, **kw):
        seen["nan"] = bool(torch.isnan(logits).all())
        seen["temps"] = temp.tolist()
        return torch.tensor(got)

    monkeypatch.setattr(gumbel, "gumbel_sample", fake)
    assert vp.vllm_all_nan_column(4096, "cpu") == expected
    assert seen == {"nan": True, "temps": [0.0, 1.0]}  # one greedy and one noisy all-NaN row


def _agree_rank(rank, world, verdicts):
    import torch.distributed as dist

    vp._shard_head_local_check = lambda head, w: verdicts[rank]
    model = SimpleNamespace(head=SimpleNamespace(vocab=64, padded_vocab=64), _tp_group=dist.group.WORLD)
    return vp.prepare_v2_shard_head(model)


@pytest.mark.parametrize("verdicts,expected", [
    ([(True, 7, ""), (True, 7, "")], 7),
    ([(True, 7, ""), (False, 0, "build/probe failed: boom")], None),  # one rank's build failed: none serve
    ([(False, 0, "build/probe failed: nvcc"), (True, 7, "")], None),
    ([(True, 7, ""), (True, 9, "")], None),  # different probes: decline
])
def test_init_agreement_is_group_wide(verdicts, expected):
    from isoexec.ops._testing import run_gloo

    out = run_gloo(_agree_rank, 2, verdicts)
    assert out == {0: expected, 1: expected}


def test_no_init_collective_when_the_head_is_not_installed(monkeypatch):
    """Flag off (or refused install): nothing to agree on, and no collective at model construction."""
    monkeypatch.setattr(vp, "_shard_head_local_check", lambda head, w: (False, 0, "head not installed"))
    monkeypatch.setattr(vp, "agree_shard_head", lambda *a: pytest.fail("collective issued"))
    model = SimpleNamespace(head=SimpleNamespace(vocab=64, padded_vocab=64), _tp_group=SimpleNamespace(size=lambda: 2))
    assert vp.prepare_v2_shard_head(model) is None and model.isoexec_shard_nan_col is None


# ------------------------------------------------------------------------- the heterogeneous class's draw
@pytest.fixture
def pinned(monkeypatch):
    """``pinned(arch, op_class=None)``: the device arch and ISOEXEC_OP_CLASS, as ops/tests/test_op_class_cpu.py."""
    from isoexec.core import op_class_env as env
    from isoexec.ops import _dispatch, _op_class, _resolve

    def clear():
        _dispatch._assert_proven.cache_clear()
        _resolve._registry.cache_clear()
        _op_class._reset_for_tests()

    def pin(arch, op_class=None):
        monkeypatch.setattr(_dispatch, "ARCH", arch)
        monkeypatch.delenv(env.INCOMPLETE_ENV, raising=False)
        if op_class is None:
            monkeypatch.delenv(env.CLASS_ENV, raising=False)
        else:
            monkeypatch.setenv(env.CLASS_ENV, op_class)
        clear()

    yield pin
    clear()


def _class_refusal(runner, batch, grammar=None):
    return vp.class_draw_refusal(runner, batch, grammar, sampler_cls=_Sampler)


def test_class_admits_greedy_and_seeded_temperature_one(monkeypatch):
    runner, batch, _ = _setup(monkeypatch)
    states = runner.sampler.sampling_states
    states.temperature.np[:] = [0.0, 1.0, 0.0, 1.0]
    states.seeds_set[:] = [False, True, False, True]  # greedy rows need no seed
    assert _class_refusal(runner, batch) is None
    batch.num_reqs = 0
    assert _class_refusal(runner, batch) is None  # nothing drawn


@pytest.mark.parametrize("keeps", ["topk_logprobs", "logits_mode", "nans", "mask", "trace_replay"])
def test_class_admits_steps_the_gathered_path_draws_by_the_recipe(monkeypatch, keeps):
    """Logprob columns, a NaN census, a sampling mask, a replayed trace: the head declines them, vLLM's gathered
    ``gumbel_sample`` (the recipe's other implementation, same bits) draws them, so the class serves them."""
    runner, batch, _ = _setup(monkeypatch)
    s = runner.sampler
    if keeps == "topk_logprobs":
        s.dims = (5, 0)
    elif keeps == "logits_mode":
        s.logprobs_mode = "raw_logits"
    elif keeps == "nans":
        s.compute_nans = True
    elif keeps == "mask":
        s.return_sampling_mask = True
    elif keeps == "trace_replay":
        s.trace_replay_state = object()
    assert _call(runner, batch) is None
    assert _class_refusal(runner, batch) is None


@pytest.fixture
def class_draw(monkeypatch):
    """The class's draw kernel as engine init leaves it (``_prepare_class_draw`` + the ``Sampler.sample`` hook)."""
    monkeypatch.setitem(vp._CLASS_DRAW, "nan_col", 1023)
    monkeypatch.setitem(vp._CLASS_DRAW, "bf16_logits", True)
    monkeypatch.setitem(vp._CLASS_DRAW, "sample_hooked", True)
    return vp._CLASS_DRAW


def _plan(runner, batch, grammar=None):
    return vp.class_draw_plan(runner, batch, grammar, sampler_cls=_Sampler)


@pytest.mark.parametrize("change", ["temperature", "top_k", "top_p", "greedy_top_k", "all"])
def test_class_routes_temperature_top_k_top_p_to_the_draw_kernel(monkeypatch, class_draw, change):
    runner, batch, _ = _setup(monkeypatch)
    st = runner.sampler.sampling_states
    assert _plan(runner, batch) == ("v1", None)
    if change in ("temperature", "all"):
        st.temperature.np[2] = 0.7
    if change in ("top_k", "all"):
        st.top_k.np[3] = 50
    if change in ("top_p", "all"):
        st.top_p.np[0] = 0.9
    if change == "greedy_top_k":  # vLLM masks the whole batch then; the argmax keeps, the kernel draws it so
        st.temperature.np[0], st.seeds_set[0], st.top_k.np[0] = 0.0, False, 20
    assert _plan(runner, batch) == ("draw", None)
    st.min_p.np[0] = 0.1  # min_p on a sampled row: refused; on a greedy row it cannot change the argmax
    assert _plan(runner, batch) == ("refuse", "min_p") or change == "greedy_top_k"
    st.min_p.np[0] = 0.0
    vocab = st.vocab_size  # past the draw kernel's staged keys: refused, not crashed
    st.vocab_size = vp.DRAW_MAX_VOCAB + 64
    assert _plan(runner, batch)[0] == "refuse" and "the draw kernel stages at most" in _plan(runner, batch)[1]
    st.vocab_size = vocab
    # outside the step: no effect
    batch.idx_mapping_np = np.array([1])
    batch.num_reqs, batch.logits_indices = 1, torch.tensor([3])
    assert _plan(runner, batch) == ("v1", None)


@pytest.mark.parametrize("breaker", ["unprepared", "unhooked", "fp32_head", "mask", "processed_mode", "unseeded"])
def test_class_refuses_a_draw_step_it_cannot_state(monkeypatch, class_draw, breaker):
    runner, batch, _ = _setup(monkeypatch)
    s = runner.sampler
    s.sampling_states.top_p.np[2] = 0.9
    if breaker == "unprepared":
        class_draw["nan_col"] = None
    elif breaker == "unhooked":
        class_draw["sample_hooked"] = False
    elif breaker == "fp32_head":
        class_draw["bf16_logits"] = False
    elif breaker == "mask":
        s.return_sampling_mask = True
    elif breaker == "processed_mode":
        s.logprobs_mode, s.dims = "processed_logprobs", (5, 0)
    elif breaker == "unseeded":
        s.sampling_states.seeds_set[2] = False
    plan, why = _plan(runner, batch)
    assert plan == "refuse" and why
    if breaker == "fp32_head":  # temperature alone needs no bf16 key
        s.sampling_states.top_p.np[2] = 1.0
        s.sampling_states.temperature.np[2] = 0.7
        assert _plan(runner, batch) == ("draw", None)
    if breaker == "processed_mode":  # no logprobs asked: the processed row is not read
        s.dims = None
        assert _plan(runner, batch) == ("draw", None)


def test_class_admits_a_min_tokens_mask_past_its_length(monkeypatch, class_draw):
    runner, batch, _ = _setup(monkeypatch)
    s = runner.sampler
    vp._v2_processed_flags(s)[2] = True
    vp._v2_min_only_lens(s)[2] = 4
    batch.num_computed_tokens_np = np.array([5, 2, 9])
    batch.num_scheduled_tokens = np.array([1, 1, 1])
    assert _plan(runner, batch)[0] == "refuse"  # row 1 (slot 2) samples position 3 < 4: the mask is live
    batch.num_computed_tokens_np = np.array([5, 3, 9])
    assert _plan(runner, batch) == ("v1", None)
    s.sampling_states.temperature.np[2] = 0.7
    assert _plan(runner, batch) == ("draw", None)


@pytest.mark.parametrize("breaker", ["grammar", "batch_sharder", "draft", "expanded", "processing", "fp64", "subclass",
                                     "unseeded"])
def test_class_refuses_a_draw_outside_the_recipe(monkeypatch, class_draw, breaker):
    runner, batch, _ = _setup(monkeypatch)
    s = runner.sampler
    grammar = None
    if breaker == "grammar":
        grammar = object()
    elif breaker == "batch_sharder":
        runner.batch_sharder = object()
    elif breaker == "draft":
        batch.num_draft_tokens = 1
    elif breaker == "expanded":
        batch.logits_indices = torch.tensor([1, 2, 4, 7])
    elif breaker == "processing":
        s.needs_logits_processing[3] = True
    elif breaker == "fp64":
        s.use_fp64_gumbel = True
    elif breaker == "subclass":
        runner.sampler = type("Watermark", (_Sampler,), {})()
    elif breaker == "unseeded":
        s.sampling_states.seeds_set[2] = False
    why = _class_refusal(runner, batch, grammar)
    assert why is not None
    if breaker == "unseeded":
        assert "explicit seed" in why
    # a slot outside the step does not count
    if breaker in ("processing", "unseeded"):
        runner2, batch2, _ = _setup(monkeypatch)
        batch2.idx_mapping_np = np.array([1])
        batch2.num_reqs, batch2.logits_indices = 1, torch.tensor([3])
        runner2.sampler.sampling_states.seeds_set[0] = False
        runner2.sampler.needs_logits_processing[3] = True
        runner2.sampler.sampling_states.top_k.np[0] = 5
        assert _class_refusal(runner2, batch2) is None


def _guarded_runner(monkeypatch):
    """A stand-in GPUModelRunner with the class guard installed over a recording ``sample``."""
    v2_runner = pytest.importorskip("vllm.v1.worker.gpu.model_runner")
    sampler_mod = pytest.importorskip("vllm.v1.worker.gpu.sample.sampler")
    seen = []

    class Runner:
        def sample(self, hidden_states, input_batch, grammar_output):
            seen.append((input_batch, self.sampler.__dict__.get("_isoexec_class_v2", False)))
            return "inner"

    monkeypatch.setattr(v2_runner, "GPUModelRunner", Runner)
    monkeypatch.setattr(sampler_mod, "Sampler", _Sampler)
    assert vp.patch_vllm_v2_class_draw() is True and Runner._isoexec_class_draw
    assert vp.patch_vllm_v2_class_draw() is True  # idempotent
    return Runner, seen


@pytest.mark.parametrize("op_class", [None, "sm100_90"])
def test_class_guard_wraps_the_runner(monkeypatch, op_class):
    from isoexec.ops._op_class import OpClassRefusal

    Runner, seen = _guarded_runner(monkeypatch)
    base, batch, _ = _setup(monkeypatch)
    runner = Runner()
    runner.sampler, runner.batch_sharder = base.sampler, None
    runner.model = SimpleNamespace(isoexec_op_class=op_class)
    assert runner.sample(None, batch, None) == "inner" and not seen[-1][1]
    vp._v2_processed_flags(runner.sampler)[2] = True  # a penalty on one request (as the add_request hook records)
    if op_class is None:
        assert runner.sample(None, batch, None) == "inner" and len(seen) == 2
    else:
        with pytest.raises(OpClassRefusal, match="sm100_90.*logits processing"):
            runner.sample(None, batch, None)
        assert len(seen) == 1


def test_class_guard_marks_a_draw_step_for_the_call(monkeypatch, class_draw):
    from isoexec.ops._op_class import OpClassRefusal

    Runner, seen = _guarded_runner(monkeypatch)
    class_draw["sample_hooked"] = True  # the stand-in Sampler has no ``sample`` for the patch to hook
    base, batch, _ = _setup(monkeypatch)
    runner = Runner()
    runner.sampler, runner.batch_sharder = base.sampler, None
    runner.model = SimpleNamespace(isoexec_op_class="sm100_90")
    runner.sampler.sampling_states.temperature.np[2] = 0.7
    runner.sampler.sampling_states.top_k.np[3] = 40
    assert runner.sample(None, batch, None) == "inner" and seen[-1][1] is True
    assert runner.sampler._isoexec_class_v2 is False  # only for the call
    class_draw["nan_col"] = None
    with pytest.raises(OpClassRefusal, match="draw kernel was not prepared"):
        runner.sample(None, batch, None)


def test_shard_head_declines_a_class_draw_step(monkeypatch):
    runner, batch, calls = _setup(monkeypatch)
    runner.sampler._isoexec_class_v2 = True
    assert _call(runner, batch) is None and not calls


class _V2Sampler:
    """vLLM 0.33's ``Sampler.sample`` signature, recording what it was called with."""

    def __init__(self):
        def st(values):
            return SimpleNamespace(gpu=torch.tensor(values), np=np.array(values))

        self.sampling_states = SimpleNamespace(temperature=st([0.7, 1.0]), top_k=st([9, 9]), top_p=st([1.0, 1.0]),
                                               seeds=st([3, 4]), vocab_size=9)

    def sample(self, logits, expanded_idx_mapping, idx_mapping, idx_mapping_np, pos, input_ids, expanded_local_pos,
               seq_lens_upper_bound_np, return_logprobs=False):
        return "vllm", return_logprobs


def test_class_sample_hook_draws_only_marked_steps(monkeypatch, class_draw):
    from isoexec.ops import logprobs

    got = []

    def fake_draw(logits, req, temp, top_k, top_p, seed, pos, nan_col, select):
        got.append((req.dtype, temp, top_k, top_p, seed, pos, nan_col, select))
        return torch.full((logits.shape[0],), 7, dtype=torch.int64)

    monkeypatch.setattr(logprobs, "topkp_draw", fake_draw, raising=False)
    cls = type("S", (_V2Sampler,), {})
    assert vp._hook_v2_class_sample(cls) and vp._hook_v2_class_sample(cls)  # idempotent
    s = cls()
    logits, req, pos = torch.zeros(2, 64), torch.tensor([1, 0], dtype=torch.int64), torch.tensor([11, 12])
    assert s.sample(logits, req, None, None, pos, None, None, None, return_logprobs=True) == ("vllm", True)
    s._isoexec_class_v2 = True
    tokens, rows = s.sample(logits, req, None, np.array([1, 0]), pos, None, None, None)
    assert tokens.tolist() == [7, 7] and rows is logits and len(got) == 1
    dtype, temp, top_k, top_p, seed, p, nan_col, select = got[0]
    st = s.sampling_states
    assert dtype == torch.int32 and temp is st.temperature.gpu and top_k is st.top_k.gpu and top_p is st.top_p.gpu
    assert seed is st.seeds.gpu and p is pos and nan_col == 1023
    assert select is False  # neither request has top-k or top-p: the launch carries no selection storage
    st.top_p.np[1] = 0.9  # request 1 (temperature 1) selects
    s.sample(logits, req, None, np.array([1, 0]), pos, None, None, None)
    assert got[-1][-1] is True
    s.sample(logits, req, None, np.array([0]), pos, None, None, None)
    assert got[-1][-1] is False  # only the step's own requests count
    st.top_k.np[0] = 4  # request 0 (temperature 0.7) selects
    s.sample(logits, req, None, np.array([1, 0]), pos, None, None, None)
    assert got[-1][-1] is True
    st.temperature.np[0] = 0.0  # greedy: top-k does not apply
    s.sample(logits, req, None, np.array([0]), pos, None, None, None)
    assert got[-1][-1] is False

    def other(self, logits, idx, pos):
        return None

    assert vp._hook_v2_class_sample(type("T", (), {"sample": other})) is False  # another signature: not hooked


def test_prepare_class_draw_builds_probes_and_records(monkeypatch):
    from isoexec.ops import logprobs
    from isoexec.ops._op_class import OpClassRefusal

    monkeypatch.setitem(vp._CLASS_DRAW, "nan_col", None)
    built = []
    monkeypatch.setattr(logprobs, "topkp_draw_build", lambda: built.append(1), raising=False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(vp, "vllm_all_nan_column", lambda vocab, device: 1023)
    vp._prepare_class_draw(SimpleNamespace(vocab=248320, logits_dtype="bf16"), 1, None)
    assert built == [1] and vp._CLASS_DRAW["nan_col"] == 1023 and vp._CLASS_DRAW["bf16_logits"] is True
    vp._prepare_class_draw(SimpleNamespace(vocab=248320, logits_dtype="fp32"), 1, None)
    assert vp._CLASS_DRAW["bf16_logits"] is False
    monkeypatch.setattr(vp, "vllm_all_nan_column", lambda vocab, device: None)
    with pytest.raises(OpClassRefusal, match="draw kernel is not ready"):
        vp._prepare_class_draw(SimpleNamespace(vocab=248320), 1, None)


def test_class_guard_lets_vllm_kernel_warmup_through(monkeypatch):
    """vLLM's JIT warmup (before graph capture) draws a synthetic batch with every sampling feature and a grammar
    bitmask, discarded with its requests: the guard lets exactly that call through and refuses the same step outside."""
    from isoexec.ops._op_class import OpClassRefusal

    warmup = pytest.importorskip("vllm.v1.worker.gpu.warmup")
    gpu_worker = pytest.importorskip("vllm.v1.worker.gpu_worker")

    def fake_warmup(model_runner, execute_model, sample_tokens):
        return model_runner.sample(None, batch, "grammar")

    monkeypatch.setattr(warmup, "warmup_kernels", fake_warmup)
    monkeypatch.setattr(gpu_worker, "warmup_kernels", fake_warmup)
    Runner, seen = _guarded_runner(monkeypatch)
    base, batch, _ = _setup(monkeypatch)
    runner = Runner()
    runner.sampler, runner.batch_sharder = base.sampler, None
    runner.model = SimpleNamespace(isoexec_op_class="sm100_90")
    runner.sampler.needs_logits_processing[2] = True  # a penalty on one request
    assert gpu_worker.warmup_kernels is warmup.warmup_kernels is not fake_warmup
    assert gpu_worker.warmup_kernels(runner, None, None) == "inner" and len(seen) == 1
    assert runner._isoexec_kernel_warmup is False
    with pytest.raises(OpClassRefusal, match="sm100_90.*logits processing"):
        runner.sample(None, batch, None)


def test_init_under_the_class_refuses_an_unpinned_draw(monkeypatch, pinned):
    from isoexec.ops._op_class import OpClassRefusal

    pinned("sm100", "sm100_90")
    monkeypatch.setattr(vp, "class_draw_init_refusal", lambda head, world: "Triton 9.9 (the noise reproduces 3.8)")
    monkeypatch.setattr(vp, "_shard_head_local_check", lambda head, w: pytest.fail("checked past a refusal"))
    model = SimpleNamespace(head=SimpleNamespace(vocab=248320, padded_vocab=248320), _tp_group=None)
    with pytest.raises(OpClassRefusal, match="ISOEXEC_OP_CLASS=sm100_90: Triton 9.9"):
        vp.prepare_v2_shard_head(model)
    assert model.isoexec_op_class == "sm100_90"


def test_init_records_the_class_and_no_class(monkeypatch, pinned):
    monkeypatch.setattr(vp, "_shard_head_local_check", lambda head, w: (True, 1023, ""))
    monkeypatch.setattr(vp, "class_draw_init_refusal", lambda head, world: None)
    prepared = []
    monkeypatch.setattr(vp, "_prepare_class_draw", lambda head, world, group: prepared.append(world))
    for arch, op_class in (("sm100", None), ("sm100", "sm100_90"), ("sm90", "hetero")):
        pinned(arch, op_class)
        model = SimpleNamespace(head=SimpleNamespace(vocab=248320, padded_vocab=248320), _tp_group=None)
        assert vp.prepare_v2_shard_head(model) == 1023
        assert model.isoexec_op_class == {None: None, "sm100_90": "sm100_90", "hetero": "sm90_100"}[op_class]
    assert prepared == [1, 1]  # under the class only


def _local_check(monkeypatch):
    v2_runner = pytest.importorskip("vllm.v1.worker.gpu.model_runner")
    monkeypatch.setattr(v2_runner.GPUModelRunner, "_isoexec_shard_sampler", True, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(vp, "vllm_all_nan_column", lambda vocab, device: 1023)
    return vp._shard_head_local_check(SimpleNamespace(vocab=248320, padded_vocab=248320), 2)


def test_blackwell_class_engine_installs_the_head(monkeypatch, pinned):
    """The head is the selected logprobs package's export, not an SM90 capability: under sm100_90 the B200 engine
    builds its side's head (logprobs_sm100_90.shard) and serves it; the sm100 family has none and declines."""
    from isoexec.ops.logprobs.logprobs_sm100_90 import shard as class_shard

    built = []
    monkeypatch.setattr(class_shard, "build", lambda: built.append("sm100_90"))
    pinned("sm100", "sm100_90")
    assert _local_check(monkeypatch) == (True, 1023, "") and built == ["sm100_90"]
    pinned("sm100")
    ok, _, why = _local_check(monkeypatch)
    assert not ok and "logprobs.logprobs_sm100" in why and "no vocab-parallel head" in why and len(built) == 1


def test_a_declined_full_row_refuses_under_the_class(monkeypatch, pinned):
    from isoexec.ops._op_class import OpClassRefusal

    pinned("sm100")
    vp._refuse_declined_rows_under_class()  # no class: vLLM's kernel scores, as before
    pinned("sm100", "sm100_90")
    with pytest.raises(OpClassRefusal, match="log-softmax declined"):
        vp._refuse_declined_rows_under_class()


def test_the_pins_are_the_draw_recipe():
    from isoexec.ops.logprobs import hetero_recipe_draw as draw

    assert vp.SHARD_SAMPLER_TRITON == draw.GATHERED_TRITON
    assert vp.SHARD_SAMPLER_GUMBEL_SHA256 == draw.GATHERED_GUMBEL_SHA256
    assert vp.SHARD_SAMPLER_GUMBEL_FUNCTIONS == draw.GATHERED_GUMBEL_FUNCTIONS


def test_class_init_refusal_names_what_leaves_the_recipes(monkeypatch):
    v2_logprob = pytest.importorskip("vllm.v1.worker.gpu.sample.logprob")
    head = SimpleNamespace(vocab=248320, padded_vocab=248320)
    monkeypatch.setattr(vp, "shard_sampler_version_refusal", lambda: "Triton 9.9.0 (...)")
    assert "draw recipe (hetero_recipe_draw) pins: Triton 9.9.0" in vp.class_draw_init_refusal(head, 2)
    monkeypatch.setattr(vp, "shard_sampler_version_refusal", lambda: None)
    monkeypatch.setattr(v2_logprob, "compute_token_logprobs", lambda logits, ids: None)
    assert "full-row logprob hook is not installed" in vp.class_draw_init_refusal(head, 2)

    def hooked(logits, ids):
        return None

    hooked._isoexec_v2_full_row_hook = True
    monkeypatch.setattr(v2_logprob, "compute_token_logprobs", hooked)
    assert vp.class_draw_init_refusal(head, 2) is None
    assert "does not split vocabulary 248320 over TP 3" in vp.class_draw_init_refusal(head, 3)
    assert "does not split vocabulary 1000" in vp.class_draw_init_refusal(SimpleNamespace(vocab=1000, padded_vocab=1024), 1)
