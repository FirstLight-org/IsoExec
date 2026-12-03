"""The K schedule of the heterogeneous class's GEMM is the schedule policy's output (no CUDA, no build).

``ops/mm/hetero_recipe.py`` states the reducer's hardware specification ONCE for both sides; ``mm_sm90_100`` and
``mm_sm100_90`` bind that one module. These tests fail if a segment count, a segment length or the merge the
class runs differs from ``schedule_policy`` rule 3 on a deployed shape of the 27B or the 35B model.
"""

from __future__ import annotations

import ast
import builtins
import inspect
import json
import textwrap
from pathlib import Path

import pytest

from isoexec.ops import schedule_policy as P
from isoexec.ops.mm import hetero_recipe as recipe

ROOT = Path(recipe.__file__).resolve().parents[3]
TPS = (1, 2, 4, 8)
D_MAXES = (1, 2, 4, 8, 16)
_QWEN35 = ROOT / "isoexec/models/qwen3_5/tests/fixtures/qwen3_5_9b.json"
_QWEN35_MOE = ROOT / "isoexec/models/qwen3_5_moe/tests/fixtures/qwen3_5_35b_a3b.json"

#: Row-parallel weights (K is sharded): attention / GDN out-proj and the MLP (shared-expert) down-proj.
#: 27B = Qwen3.8-27B: 24 heads x 256 = 48 value heads x 128 = 6144, MLP 17408. 35B = Qwen3.5-35B-A3B: 16 x 256 =
#: 32 x 128 = 4096, shared expert 512.
ROW_K = {"27B": (6144, 17408), "35B": (4096, 512)}


def _config_27b() -> dict:
    """Qwen3.8-27B's effective config: the 9B fixture's family with the 27B geometry."""
    cfg = json.loads(_QWEN35.read_text())
    text = dict(cfg["text_config"])
    text.update(hidden_size=5120, intermediate_size=17408, num_hidden_layers=64, num_attention_heads=24,
                linear_num_value_heads=48, mtp_num_hidden_layers=0,
                layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 16)
    cfg["text_config"] = text
    cfg["vision_config"] = {**cfg.get("vision_config", {}), "out_hidden_size": 5120}
    return cfg


def _census(model: str):
    from isoexec.compiler.source import ModelSource
    from isoexec.runtimes.trainer_installs import model_gemm_census

    if model == "27B":
        return model_gemm_census(ModelSource("isoexec.models.qwen3_5"), _config_27b())
    return model_gemm_census(ModelSource("isoexec.models.qwen3_5_moe"), json.loads(_QWEN35_MOE.read_text()))


def test_the_reducer_specification_is_stated_once_for_both_sides():
    from isoexec.ops.mm.mm_sm100_90 import ops as blackwell
    from isoexec.ops.mm.mm_sm90_100 import ops as hopper

    assert hopper.recipe is blackwell.recipe is recipe and recipe.schedule_policy is P and P.VERSION == "7.4"
    assert (recipe.REDUCER_BLOCK, recipe.REDUCER_SHORTEST, recipe.REDUCER_MAX_SEGMENTS,
            recipe.REDUCER_ACCUMULATORS) == (16, None, 16, None)
    assert recipe.K_STEP == recipe.REDUCER_BLOCK and recipe.MAX_SEGMENTS == recipe.REDUCER_MAX_SEGMENTS
    assert P.lanes(recipe.REDUCER_ACCUMULATORS) == 1                      # one accumulator: sequential segments
    # neither side's package states a segment count, a block or a table of its own
    for side in ("mm_sm90_100", "mm_sm100_90"):
        for f in (ROOT / "isoexec/ops/mm" / side).glob("*.py"):
            text = f.read_text()
            assert "REDUCER_" not in text and "schedule_policy" not in text and "segments.S(" not in text, f


def test_unsharded_weights_run_the_policys_one_segment_on_every_deployed_shape():
    """Column-parallel / replicated / packed GEMMs of the 27B and the 35B model at TP 1, 2, 4, 8."""
    seen = set()
    for model, want_k in (("27B", 5120), ("35B", 2048)):
        census = _census(model)
        for tp in TPS:
            for site in census.sites(tp, tp):
                assert site.K == want_k, site
                seen.add((model, site.K, site.N))
                want = P.reduce(site.K, b=16, min_segment=None, max_segments=16)
                assert want == P.Segments(site.K, 1, "tree")
                assert recipe.schedule(site.K) == want
                assert recipe.column_segments(site.K) == recipe.segments(site.K, 1) == want.G == recipe.COLUMN_SEGMENTS
    # the 27B sites: attention q|k|v|gate, GDN in-proj, MLP gate|up, lm_head -- each at four TP degrees
    assert {(k, n) for m, k, n in seen if m == "27B"} >= {(5120, n // tp) for tp in TPS
                                                           for n in (14336, 16480, 34816, 248320)}
    assert len(seen) >= 30


@pytest.mark.parametrize("model", sorted(ROW_K))
def test_row_parallel_weights_are_d_max_shards_of_the_policys_segments(model):
    """K sharded: d_max shards of G = 1 segment each, the adjacent tree over them, at every declared d_max and
    every TP degree that divides it; a rank's K shard is an aligned subtree of that one tree."""
    for K in ROW_K[model]:
        for d_max in D_MAXES:
            want = P.reduce(K // d_max, b=16, min_segment=None, max_segments=16)
            assert want == P.Segments(K // d_max, 1, "tree"), (K, d_max)
            assert recipe.schedule(K, d_max) == want
            S = recipe.row_segments(K, d_max)
            assert S == recipe.segments(K, d_max) == d_max * want.G == d_max
            for tp in (t for t in D_MAXES if t <= d_max):
                m, seg_k = recipe.rank_segments(K, tp, d_max)
                assert (m, seg_k) == (S // tp, want.S) and m * seg_k == K // tp and m & (m - 1) == 0
        # the default declaration is pik's ISOEXEC_PIK_LEAVES default
        from isoexec.runtimes.trainer_installs import PIK_LEAVES

        assert recipe.DEFAULT_D_MAX == recipe.ROW_LEAVES == PIK_LEAVES == 8
        assert recipe.row_segments(K) == recipe.row_segments(K, PIK_LEAVES) == 8
        assert recipe.rank_segments(K, 2) == recipe.rank_segments(K, 2, 8) == (4, K // 8)


def test_the_merge_is_the_policys_tree_over_fp32_segment_results():
    inputs = recipe.schedule_inputs()
    assert inputs == {"policy": P.VERSION, "rule": 3, "block": 16, "shortest": None, "max_segments": 16, "lanes": 1,
                      "merge": "tree", "leaves": "fp32", "root": "bf16_rne"}
    assert recipe.schedule(6144, 8).merge == recipe.schedule(5120).merge == "tree"
    assert recipe.constants()["merge"] == "balanced_adjacent_pair_tree.add_rn_f32.lower_index_left"
    assert recipe.constants()["rounding"] == "one_rn_bf16_at_root" and recipe.constants()["schedule"] == inputs


def test_every_K_the_class_serves_gets_the_policys_segment():
    """K % 8 == 0: one segment of whole blocks; K % 16 == 8 is the next whole block (the recipe's zero K tail)."""
    for K in range(8, 32768 + 1, 8):
        sched = recipe.schedule(K)
        assert sched == P.reduce(K, b=16)
        assert (sched.G, sched.merge) == (1, "tree") and sched.S == 16 * -(-K // 16) and 0 <= sched.S - K < 16
    for K in range(256, 32768 + 1, 256):
        for d_max in D_MAXES:
            assert recipe.schedule(K, d_max) == P.reduce(K // d_max, b=16, max_segments=16)
            assert recipe.row_segments(K, d_max) == d_max


def test_what_the_recipe_refuses():
    for bad in (lambda: recipe.schedule(4096, 3),          # a degree that is not a power of two
                lambda: recipe.schedule(5124),             # not whole 16-byte rows
                lambda: recipe.schedule(6144 + 16, 8),     # a padded segment (K % (16 * 8) != 0)
                lambda: recipe.schedule(2056, 2),          # 1028-element shards are not whole blocks
                lambda: recipe.schedule(6144, 32),         # more segments than both arches' kernels hold
                lambda: recipe.rank_segments(6144, 3),     # a TP degree that does not divide the tree
                lambda: recipe.rank_segments(6144, 8, 4),  # a TP degree above the declared d_max
                lambda: recipe.schedule(0)):
        with pytest.raises(recipe.RecipeError):
            bad()


def test_the_schedule_reads_only_K_and_d_max():
    tree = ast.parse(textwrap.dedent(inspect.getsource(recipe.schedule)))
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    allowed = {"K", "d_max", "K_ALIGN", "REDUCER_BLOCK", "REDUCER_SHORTEST", "REDUCER_MAX_SEGMENTS", "schedule_policy",
               "reduce", "Segments", "RecipeError", "sched", "leaves", "G"}
    extra = names - allowed - set(dir(builtins))
    assert not extra, f"schedule reads undeclared names: {sorted(extra)}"
    for fn in (recipe.schedule, recipe.segments, recipe.column_segments):
        params = list(inspect.signature(fn).parameters)
        assert params[0] == "K" and "N" not in params and "M" not in params, fn.__name__
    for fn in (recipe.row_segments, recipe.rank_segments):
        assert "N" not in inspect.signature(fn).parameters and "M" not in inspect.signature(fn).parameters


def test_upstreams_table_is_not_the_policy_and_is_not_what_runs():
    """The vendored S(K, N) reads N: the SAME 27B weight gets another S on a TP-8 column shard than whole, and
    another on the engine's packed projection than on the trainer's separate ones. The bound schedule cannot."""
    from isoexec.ops import _hetero_build as hb
    from isoexec.ops.mm import hetero_gemm

    upstream = hb.vendored_module(hetero_gemm.TREE, "gemm/segments.py")
    assert upstream.table_digest() == recipe.UPSTREAM_TABLE_DIGEST
    assert "N" in inspect.signature(upstream.S).parameters
    # attention q|k|v|gate of the 27B model, K = 5120: whole (N = 14336) vs a TP-8 shard (N = 1792)
    assert upstream.S(5120, 14336) == 1 and upstream.S(5120, 14336 // 8) == 2
    assert recipe.column_segments(5120) == 1                       # at every N, by construction
    # the row-parallel out-proj (N = 5120, K = 6144): upstream 1 segment, the policy d_max shards
    assert upstream.S(6144, 5120) == 1 and recipe.row_segments(6144, 8) == 8
    src = inspect.getsource(recipe)
    assert "segments.S(" not in src and "vendored_module" not in src


def test_the_digests_cover_everything_the_schedule_reads(monkeypatch):
    base, base_recipe = recipe.schedule_digest(), recipe.digest()
    assert recipe.record()["schedule_digest"] == base and recipe.record()["schedule_policy_version"] == P.VERSION
    monkeypatch.setattr(recipe, "REDUCER_SHORTEST", 1024)
    recipe.digest.cache_clear()
    try:
        assert recipe.schedule_digest() != base and recipe.digest() != base_recipe
        # a published shortest segment would cut a long K: rule 3 then reads p, which this reducer does not give
        assert recipe.schedule(17408).G == 1
    finally:
        monkeypatch.undo()
        recipe.digest.cache_clear()
    assert recipe.digest() == base_recipe
    monkeypatch.setattr(recipe.schedule_policy, "VERSION", "0")
    assert recipe.schedule_digest() != base


def test_the_bind_time_record_pins_the_schedule():
    src = (ROOT / "isoexec/ops/mm/resolve.py").read_text()
    assert '"schedule_digest": recipe.schedule_digest()' in src
    assert '"schedule_policy_version": recipe.schedule_policy.VERSION' in src
    assert '"row_leaves"' not in src


def test_the_policy_is_not_on_the_per_call_path():
    """A served GEMM reads its S from a memo: ``schedule_policy`` runs once per K (and once per pik plan)."""
    from isoexec.ops.mm.hetero_gemm import binding

    mm = inspect.getsource(binding.Side.mm)
    assert "recipe.column_segments(" not in mm and "schedule(" not in mm and "_column_segments(" in mm
    assert "lru_cache" in inspect.getsource(binding)[: inspect.getsource(binding).index("class Side")] or \
        hasattr(binding._column_segments, "cache_info")
    # read as text: ``pik.gemm`` asks the CUDA device for its arch at import, and this lane has no device
    src = (Path(binding.__file__).parents[2] / "collectives" / "pik" / "gemm.py").read_text()
    check = src[src.index("def _hetero_plan_check("):src.index("_HETERO_NODE_M: dict")]
    hit, miss = check.split("from isoexec.ops.mm import hetero_recipe", 1)
    assert "_HETERO_PLAN_OK" in hit and "return" in hit and "row_segments" in miss


def test_bf16_leaf_planes_refuse_under_the_class(monkeypatch):
    """``pik.gemm.ti_gemm_leaves`` (the arch family's bf16 leaf planes) had no class check: a hand-built bf16-leaf
    plan at TP 4/8 would have run the sm90 leaf producer under the class without a word."""
    torch = pytest.importorskip("torch")
    from isoexec.ops import _dispatch, _op_class
    from isoexec.ops.collectives.pik_bootstrap import ensure_pik

    ensure_pik()
    if not torch.cuda.is_available():  # ``pik.gemm`` asks the device for its arch at import; the refusal needs none
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    from pik import gemm as pik_gemm  # type: ignore
    from pik.plan import ReductionPlan  # type: ignore

    monkeypatch.setattr(_dispatch, "ARCH", "sm90")
    monkeypatch.setenv("ISOEXEC_OP_CLASS", "sm90_100")
    _op_class._reset_for_tests()
    x, w = torch.zeros((2, 768), dtype=torch.bfloat16), torch.zeros((8, 768), dtype=torch.bfloat16)
    plan = ReductionPlan(num_leaves=8, leaf_dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="not the heterogeneous GEMM recipe's row-parallel tree"):
        pik_gemm.ti_gemm_leaves(x, w, plan=plan, tp_size=8, k_full=6144, out=torch.empty((1, 2, 8), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="not the heterogeneous GEMM recipe's row-parallel tree"):
        pik_gemm.ti_gemm(x, w, plan=plan, tp_size=8, k_full=6144)
    monkeypatch.delenv("ISOEXEC_OP_CLASS")
    assert pik_gemm._hetero_class() is None            # the arch family's path is untouched without the request


#: What each SkyRL recipe DECLARES (``ISOEXEC_PIK_LEAVES`` on the engine and on the trainer): the largest world
#: size of K among its processes. 27B: engine TP 2, trainer TP 4. 35B: 8.
RECIPE_D_MAX = {"27B": 4, "35B": 8}
RECIPE_WORLDS = {"27B": (1, 2, 4), "35B": (1, 2, 4, 8)}
#: The generated schedule per shard for that declaration (rule 3, block 16): (K, n = S = K / d_max, G).
GENERATED = {"27B": ((6144, 1536, 1), (17408, 4352, 1)), "35B": ((4096, 512, 1), (512, 64, 1))}


@pytest.mark.parametrize("model", sorted(RECIPE_D_MAX))
def test_the_recipes_declaration_gives_exactly_the_generated_schedule(model, monkeypatch):
    """Rule 3 on the recipe's declared d_max: ONE segment per shard, the adjacent tree over the d_max shards."""
    d_max = RECIPE_D_MAX[model]
    assert {k for k, _, _ in GENERATED[model]} == set(ROW_K[model])
    for K, n, G in GENERATED[model]:
        assert n == K // d_max
        assert recipe.schedule(K, d_max) == P.reduce(n, b=16) == P.Segments(n, G, "tree")
        assert recipe.row_segments(K, d_max) == d_max * G == d_max          # d_max shards x one segment
        for world in RECIPE_WORLDS[model]:                                   # every process evaluates that tree
            assert recipe.rank_segments(K, world, d_max) == (d_max // world, n)
    # the declaration reaches the class through pik's leaf count, on either side of the class
    torch = pytest.importorskip("torch")
    from isoexec.core.flags import FLAGS  # noqa: F401  (the flag table; shape differs by tree, so read the source)
    from isoexec.ops import _dispatch, _op_class
    from isoexec.ops.collectives import pik_tp_invariant as tp

    for arch, cls in (("sm90", "sm90_100"), ("sm100", "sm100_90")):
        monkeypatch.setattr(_dispatch, "ARCH", arch)
        monkeypatch.setenv("ISOEXEC_OP_CLASS", cls)
        monkeypatch.setenv("ISOEXEC_PIK_LEAVES", str(d_max))
        monkeypatch.delenv("ISOEXEC_PIK_LEAF_DTYPE", raising=False)
        _op_class._reset_for_tests()
        assert tp._num_leaves() == d_max and tp._leaf_dtype() == torch.float32


def test_the_declaration_is_a_function_flag_both_runtimes_must_agree_on():
    src = (ROOT / "isoexec/core/flags.py").read_text()
    i = src.index('"ISOEXEC_PIK_LEAVES",')
    decl = src[i:i + 400]
    assert '("both",)' in decl and "MUST match" in decl and "FUNCTION" in decl
