"""The class's log-softmax recipe on the CPU: schedule == policy at the 27B vocabulary, the bound kernel source
== the stated lane program, ONE recipe on both sides (v1, where the families differ), registration, the facade
surface each side serves. Builds nothing."""

from __future__ import annotations

import re

import pytest

from isoexec.core import op_class_env as env
from isoexec.ops import _dispatch, _hetero_source as hs, _op_class, _resolve
from isoexec.ops import schedule_policy as policy
from isoexec.ops.logprobs import hetero_recipe as recipe

SIDE = {"sm90": "sm90_100", "sm100": "sm100_90"}
VOCABS = (248320, 154880, 151680, 64, 4096, 129280)
SRC = " ".join((recipe.CSRC / "logprobs.cu").read_text().split())


@pytest.fixture
def live(monkeypatch):
    def pin(arch, op_class=None):
        monkeypatch.setattr(_dispatch, "ARCH", arch)
        monkeypatch.delenv(env.INCOMPLETE_ENV, raising=False)
        monkeypatch.delenv(env.CLASS_ENV, raising=False) if op_class is None else monkeypatch.setenv(env.CLASS_ENV, op_class)
        _dispatch._assert_proven.cache_clear()
        _resolve._registry.cache_clear()
        _op_class._reset_for_tests()

    yield pin
    _dispatch._assert_proven.cache_clear()
    _resolve._registry.cache_clear()
    _op_class._reset_for_tests()


def _const(name: str) -> int:
    m = re.search(r"constexpr int " + name + r" = (\d+);", SRC)
    assert m, name
    return int(m.group(1))


def test_the_schedule_is_the_policy_output_at_the_27b_vocabulary():
    assert policy.VERSION == recipe.POLICY_VERSION == "7.4" and recipe.VOCAB_27B == 248320
    for vocab in VOCABS:
        n = vocab // recipe.VOCAB_SHARDS
        # rule 3, no hardware specification: one segment per shard of the vocabulary axis at d_max = 8
        assert recipe.segment(vocab) == policy.reduce(n) == policy.Segments(n, 1, "tree")
        cols = [c for lane in range(recipe.LANES) for c in recipe.members(n, lane)]
        assert sorted(cols) == list(range(n))
        assert [w for w in range(1, 33) if recipe.supported(vocab, w)] == [1, 2, 4, 8]
    assert recipe.segment(248320) == policy.Segments(31040, 1, "tree")
    assert recipe.members(31040, 3)[:9] == (24, 25, 26, 27, 28, 29, 30, 31, 8 * 259)
    assert recipe.shard_tree() == (((0, 1), (2, 3), (4, 5), (6, 7)), ((0, 2), (4, 6)), ((0, 4),))
    assert recipe.constants()["segment_27b"] == [31040, 1, "tree"]


def test_the_hardware_specification_is_one_value_for_both_sides():
    from isoexec.ops.logprobs.logprobs_sm90 import spec as sm90
    from isoexec.ops.logprobs.logprobs_sm100 import schedule as sm100_schedule, spec as sm100

    assert recipe.ACCUMULATORS == 256 == sm100_schedule.ACCUMULATORS == sm90.LANES == sm100.LANES
    assert recipe.FAMILY_ACCUMULATORS == {"sm90": 256, "sm100": 256}
    assert recipe.LANES == policy.lanes(recipe.ACCUMULATORS) == 256
    assert (recipe.VOCAB_SHARDS, recipe.STRIP) == (sm90.LEAVES, sm90.STRIP) == (sm100.LEAVES, sm100.STRIP) == (8, 8)
    # the class's schedule is the one logprobs_sm100 already states through the policy (its v1 reducer)
    for vocab in VOCABS:
        s = recipe.segment(vocab).S
        assert recipe.segment(vocab) == sm100_schedule.segment(vocab)
        assert all(recipe.members(s, lane) == sm100_schedule.V1.members(s, lane) for lane in (0, 1, 3, 100, 255))
    assert recipe.shard_tree() == sm100_schedule.shard_tree()


def test_one_reducer_where_the_families_bind_two():
    from isoexec.ops.logprobs.logprobs_sm90 import spec as sm90
    from isoexec.ops.logprobs.logprobs_sm100 import schedule as sm100_schedule

    # today: sm90 binds the online recipe v1, sm100 the two-pass v2 for (bf16, 248320)
    assert sm90.IMPL == "sm90_online_leaf8_v1" and sm100_schedule.reducer("bf16", 248320).normalizer == "segment_max"
    assert sm100_schedule.V1.normalizer == recipe.NORMALIZER == "online"
    assert recipe.CSRC.parent.name == "logprobs_sm90" and recipe.SOURCES == ("bindings.cpp", "logprobs.cu")
    assert len({i.impl_id for i in recipe.IMPLS if i.op == "logprobs.log_softmax"}) == 1


def test_the_bound_kernel_source_is_the_stated_lane_program():
    assert _const("LANES") == recipe.LANES and _const("STRIP") == recipe.STRIP and _const("G") == recipe.VOCAB_SHARDS
    assert "int L = V / leaves_local;" in SRC and "dim3 grid(rows, leaves_local);" in SRC
    assert "for (int q = threadIdx.x; q < strips; q += LANES) {" in SRC
    assert "s = __fadd_rn(__fmul_rn(s, expf(__fsub_rn(m, v))), 1.f); m = v;" in SRC
    assert "} else if (v != NINF) { float d = __fsub_rn(v, m); float e = expf(d); s = __fadd_rn(s, e);" in SRC
    assert "lsum[threadIdx.x] = absent ? 0.f : __fmul_rn(s, expf(__fsub_rn(m, M)));" in SRC
    assert "float S = lsum[0]; for (int l = 1; l < LANES; ++l) S = __fadd_rn(S, lsum[l]);" in SRC
    assert "w[g] = double(sg[g]) * exp(double(mg[g]) - double(M));" in SRC
    assert "for (int step = 1; step < G; step *= 2) #pragma unroll for (int g = 0; g + step < G; g += 2 * step) " \
        "w[g] = w[g] + w[g + step];" in SRC
    assert "o.v[j] = __fsub_rn(__fsub_rn(value<T, TEMP>(p.v[j], t), M), L32);" in SRC
    assert "return __fdiv_rn(widen(raw), t);" in SRC


def test_the_source_is_arch_portable_and_digested():
    for name in (*recipe.SOURCES, *recipe.SHARD_SOURCES):
        code = "\n".join(line.split("//")[0] for line in (recipe.CSRC / name).read_text().splitlines())
        for banned in ("wgmma", "tcgen05", "mma.sync", "__fdividef", "__CUDA_ARCH__", "cutlass"):
            assert banned not in code, (name, banned)
    assert len(recipe.digest()) == 24 and recipe.digest() == hs.recipe_digest(recipe.constants(), recipe.source_digest())
    assert hs.recipe_digest({**recipe.constants(), "normalizer": "segment_max"}, recipe.source_digest()) != recipe.digest()


@pytest.mark.parametrize("arch", ["sm90", "sm100"])
def test_both_sides_bind_the_one_recipe(live, arch):
    import importlib

    pkg = f"isoexec.ops.logprobs.logprobs_{SIDE[arch]}"
    spec = importlib.import_module(pkg + ".spec")
    assert spec.IMPLS is recipe.IMPLS and spec.ARCH == arch and spec.OP_CLASS == SIDE[arch]
    assert (spec.LEAVES, spec.STRIP, spec.LANES, spec.IMPL) == (8, 8, 256, recipe.IMPL_ID)
    for op in ("logprobs.head", "logprobs.lm_head_slice", "logprobs.log_softmax"):
        assert _op_class.recipe(op) is recipe
    live(arch, op_class="hetero")
    assert _dispatch.selected("logprobs") == f"logprobs.logprobs_{SIDE[arch]}"
    assert _op_class.record()["recipes"]["logprobs"] == {"recipe": recipe.RECIPE_ID, "impl": recipe.IMPL_ID,
                                                          "version": 1, "digest": recipe.digest()}
    bound = _resolve.resolve("logprobs.log_softmax", site="t")
    assert (bound.impl, bound.version, bound.provider) == (recipe.IMPL_ID, 1, f"ops.logprobs.logprobs_{SIDE[arch]}")
    assert _resolve.resolve("logprobs.lm_head_slice", site="t").impl == "identity"
    # the facade surface the engine and the trainer read, served without building anything
    from isoexec.ops import logprobs

    assert (logprobs.LANES, logprobs.LEAVES, logprobs.STRIP, logprobs.RECIPE_VERSION) == (256, 8, 8, 1)
    assert logprobs.supports(248320, 2) and logprobs.supports(248320, 4) and not logprobs.supports(248320, 3)
    assert logprobs.integration.IMPL == recipe.IMPL_ID and "rowinv_temperature_v1" in logprobs.TEMPERATURE_FUSION_POLICY
    for name in ("full_logprobs", "sampled_logprobs", "full_logprobs_for_check", "full_logprobs_for_check_sharded",
                 "stats", "leaf_states", "shard_sample", "shard_sample_build"):
        assert callable(getattr(logprobs, name)), name
    with pytest.raises(_dispatch.ArchSelectionError):
        logprobs.sampler          # no decode sampler in the class: vLLM's sampler draws, this recipe scores
    live(arch)
    assert _resolve.resolve("logprobs.log_softmax", site="t").impl.startswith(arch)


@pytest.mark.parametrize("arch", ["sm90", "sm100"])
def test_the_head_is_the_class_gemm_on_both_sides(live, arch, monkeypatch):
    """``logprobs.head`` under the class resolves the class's ``mm`` (recorded with its digest) on either device."""
    from isoexec.ops.mm import hetero_recipe as mm_recipe, resolve as mm_resolve

    live(arch, op_class="hetero")
    seen = []

    def fake_mm(op, *, site, **kw):
        seen.append(op)
        return _resolve.resolution("mm", mm_recipe.IMPL_ID, lambda x, w: ("mm", x, w), provider=f"ops.mm.mm_{SIDE[arch]}",
                                   site=site, inputs={"recipe_digest": mm_recipe.digest()})

    monkeypatch.setattr(mm_resolve, "resolve", fake_mm)
    head = _resolve.resolve("logprobs.head", site="t")
    assert seen == ["mm"] and head.impl == "eager" and head.owns == {"mm": mm_recipe.IMPL_ID}
    assert head.inputs == {"recipe_digest": mm_recipe.digest()} and head.fn(1, 2) == ("mm", 1, 2)
