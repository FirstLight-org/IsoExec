"""The Hopper side's log-softmax battery (``logprobs_sm90_100``). GPU-only: skips without an sm90 device."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="logprobs_sm90_100 runs on sm90 (Hopper) devices only",
)


def _side():
    from isoexec.ops.logprobs.hetero_logprobs import binding

    return binding.side("sm90")


def test_the_kernels_were_built_from_this_tree_for_this_arch():
    from isoexec.ops import _hetero_source as hs
    from isoexec.ops.logprobs import hetero_recipe as recipe
    from isoexec.ops.logprobs.logprobs_sm90_100 import ops, shard

    path = ops.build()
    assert str(hs.build_dir("logprobs", "sm90", recipe.source_digest())) in path and "isoexec_hetero_logprobs_sm90" in path
    assert str(hs.build_dir("logprobs_shard", "sm90", recipe.source_digest())) in shard.build().__file__
    assert ops.extension() is _side().ext() and ops.shard_extension() is _side().shard_ext()


def test_kernels_equal_the_literal_reference():
    from isoexec.ops.logprobs.hetero_logprobs import battery

    out = battery.reference(_side())
    print(f"\n[logprobs_sm90_100] REFERENCE: {out}")
    assert out["checks"] >= 40


def test_invariance_matrix():
    from isoexec.ops.logprobs.hetero_logprobs import battery

    out = battery.invariance(_side())
    print(f"\n[logprobs_sm90_100] INVARIANCE: {out}")
    assert out["checks"] > 100


def test_27b_scenarios_reproduce_the_committed_bundle():
    from isoexec.ops.logprobs.hetero_logprobs import battery

    out = battery.scenarios(_side())
    print(f"\n[logprobs_sm90_100] 27B SCENARIOS: {out}")
    assert out["twin_bundle_hashes_compared"] == out["records"] >= 9


def test_the_op_table_binds_the_class_kernels_and_they_are_the_family_program(monkeypatch):
    """Under ``ISOEXEC_OP_CLASS=sm90_100`` the bound ``logprobs.log_softmax`` (the trainer's chain: temperature
    divide, sampled logprobs) is this package's and equals the engine's full rows at the sampled token; the sm90
    family's bound op (the same source, the family's build) computes the same bits on Hopper."""
    from isoexec.core import op_class_env as env
    from isoexec.ops import _dispatch, _hetero_corpus as C, _op_class, _resolve
    from isoexec.ops import logprobs
    from isoexec.ops.logprobs import hetero_recipe as recipe

    def clear():
        _dispatch._assert_proven.cache_clear()
        _resolve._registry.cache_clear()
        _op_class._reset_for_tests()

    x = C.normal("tbl|lp", (130, 248320), 4.0).to(torch.bfloat16).cuda()
    tg = C.ints("tbl|t", (130,), 0, 248320).cuda()
    monkeypatch.delenv(env.INCOMPLETE_ENV, raising=False)
    monkeypatch.setenv(env.CLASS_ENV, "sm90_100")
    clear()
    try:
        bound = _resolve.resolve("logprobs.log_softmax", site="t")
        assert (bound.impl, bound.provider) == (recipe.IMPL_ID, "ops.logprobs.logprobs_sm90_100")
        with torch.no_grad():
            trainer = bound.fn(x.float(), tg, 0.7)
            engine = logprobs.full_logprobs(x, temperature=torch.tensor([0.7], device="cuda"))
            lp, ent = bound.fn(x.float(), tg, 0.7, with_entropy=True)
        assert logprobs.stats()["full_calls"] >= 1 and logprobs.integration.IMPL == recipe.IMPL_ID
        assert C.same(engine.gather(1, tg[:, None]).squeeze(1), trainer) and C.same(lp, trainer) and ent is not None
        monkeypatch.delenv(env.CLASS_ENV)
        clear()
        native = _resolve.resolve("logprobs.log_softmax", site="t")
        assert native.impl == "sm90_online_leaf8_v1"
        with torch.no_grad():
            assert C.same(native.fn(x.float(), tg, 0.7), trainer)
            assert C.same(logprobs.full_logprobs(x, temperature=torch.tensor([0.7], device="cuda")), engine)
    finally:
        clear()


def test_the_head_under_the_class_is_the_class_gemm_feeding_the_class_log_softmax(monkeypatch):
    """``logprobs.head`` under the class is the class's ``mm`` at the 27B head shape (hidden 5120 -> vocabulary
    248320); its logits and the sampled logprobs computed from them are the same bits whatever rows share the batch."""
    from isoexec.core import op_class_env as env
    from isoexec.ops import _dispatch, _hetero_corpus as C, _op_class, _resolve
    from isoexec.ops.logprobs import hetero_recipe as recipe
    from isoexec.ops.mm import hetero_recipe as mm_recipe

    def clear():
        _dispatch._assert_proven.cache_clear()
        _resolve._registry.cache_clear()
        _op_class._reset_for_tests()

    rows, hidden, vocab = 130, 5120, 248320
    x = C.bf16("head|x", (rows, hidden), 1.0).cuda()
    w = C.normal("head|w", (vocab, hidden), 0.02).to(torch.bfloat16).cuda()
    tg = C.ints("head|t", (rows,), 0, vocab).cuda()
    monkeypatch.delenv(env.INCOMPLETE_ENV, raising=False)
    monkeypatch.setenv(env.CLASS_ENV, "sm90_100")
    clear()
    try:
        head = _resolve.resolve("logprobs.head", site="t")
        lsm = _resolve.resolve("logprobs.log_softmax", site="t")
        assert head.owns == {"mm": mm_recipe.IMPL_ID} and head.inputs["recipe_digest"] == mm_recipe.digest()
        assert lsm.impl == recipe.IMPL_ID and _op_class.fell_back() == {}
        with torch.no_grad():
            logits = head.fn(x, w)
            assert logits.shape == (rows, vocab)
            lp = lsm.fn(logits.float(), tg, 0.7)
            checks = 0
            for sl in (slice(0, 1), slice(0, 64), slice(64, 130), slice(129, 130), slice(37, 101)):
                part = head.fn(x[sl].contiguous(), w)
                assert C.same(part, logits[sl]), sl
                assert C.same(lsm.fn(part.float(), tg[sl], 0.7), lp[sl]), sl
                checks += 2
            mixed = torch.cat([x[100:130], x[5:6], x[0:40]])
            assert C.same(head.fn(mixed, w)[30:31], logits[5:6])
            assert bool(torch.isfinite(lp).all()) and float(lp.max()) <= 0.0
        print(f"\n[logprobs_sm90_100] head (class GEMM {mm_recipe.IMPL_ID}) -> log-softmax at [{rows}, {hidden}] x [{vocab}, {hidden}]: "
              f"{checks + 1} bitwise row-invariance checks, logits dtype {logits.dtype}")
    finally:
        clear()
