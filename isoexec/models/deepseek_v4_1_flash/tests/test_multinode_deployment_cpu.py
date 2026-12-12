"""The multi-node low-bit GSM8K declarations (CPU): admission, one program, derived SkyRL settings, named refusals."""
import dataclasses
import json
from pathlib import Path

import pytest

from isoexec.models.deepseek_v4_1_flash import config as C
from isoexec.models.deepseek_v4_1_flash import deployment as D
from isoexec.models.deepseek_v4_1_flash import prebuilt_sweep as ps

FIXTURES = Path(__file__).parent / "fixtures"
#: declaration: (nodes, EP = GPUs, trainer DP at TP4, trainer_max_tokens = 1,536 + (TP - 1) x 384 / DP sequences)
SHAPES = {"node4x8_gsm8k_lowbit.json": (4, 32, 8, 1680), "node3x8_gsm8k_lowbit.json": (3, 24, 6, 1728)}


def release(recipe=C.LOWBIT_RECIPE):
    raw = json.loads((FIXTURES / "config.json").read_text())
    if recipe is not None:
        raw["isoexec_recipe"] = recipe
    return raw


def raw_of(name="node3x8_gsm8k_lowbit.json"):
    return json.loads((D.DEPLOY / name).read_text())


@pytest.mark.parametrize("name", sorted(SHAPES))
def test_declarations_admit_one_program(name):
    nodes, ep, dp, rows = SHAPES[name]
    dep = D.load(D.DEPLOY / name)
    D.admit(dep, release())
    assert (dep.nodes, dep.engine.count, dep.engine.tp, dep.engine.ep) == (nodes, nodes, 8, 8)
    assert (dep.trainer.tp, dep.trainer.ep, dep.trainer.dp, dep.trainer.etp) == (4, ep, dp, 1)
    assert dep.trainer.sequence_parallel is True        # SP in every arm at trainer TP4
    assert dep.trainer.mlp_chunks_for_training == 1     # one MLP chunk in every arm
    assert dep.trainer_max_tokens == rows
    assert C.text_geometry(release()).n_routed_experts % ep == 0
    # the shared part, and so the program both sides run, is the same in every declaration
    assert dep.shared() == D.load(D.DEFAULT).shared()
    assert D.program_digest(dep, release()) == D.program_digest(D.load(D.DEFAULT), release())


def test_declarations_differ_only_in_placement():
    a, b = raw_of("node4x8_gsm8k_lowbit.json"), raw_of("node3x8_gsm8k_lowbit.json")
    placement = {"name", "nodes", "engine", "trainer", "trainer_max_tokens"}
    assert {k for k in a if a[k] != b[k]} == placement
    assert {k: v for k, v in a["engine"].items() if v != b["engine"][k]} == {"count": 4}
    assert {k: v for k, v in a["trainer"].items() if v != b["trainer"][k]} == {"dp": 8, "ep": 32}


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_trainer_tp_inside_a_node_admits(tp):
    raw = raw_of()
    raw["trainer"].update(tp=tp, dp=24 // tp, sequence_parallel=tp > 1)
    D.admit(D.parse(raw), release())


@pytest.mark.parametrize("edit, code", [
    (lambda r: r["trainer"].update(tp=4, dp=24), "DEPLOYMENT_TRAINER"),      # DP x TP must be every GPU
    (lambda r: r["trainer"].update(tp=8, dp=3), "DEPLOYMENT_TRAINER"),       # TP8: not a recipe layout
    (lambda r: r["trainer"].update(tp=3, dp=8), "DEPLOYMENT_TRAINER"),
    (lambda r: r["trainer"].update(ep=12), "DEPLOYMENT_TRAINER"),            # EP over every GPU
    (lambda r: r["trainer"].update(etp=2), "DEPLOYMENT_TRAINER"),
    (lambda r: r["trainer"].update(tp=1, dp=24), "DEPLOYMENT_TRAINER"),     # SP needs TP > 1
    (lambda r: r["trainer"].update(sequence_parallel="yes"), "DEPLOYMENT_TRAINER"),
    (lambda r: r["engine"].update(sequence_parallel=True), "DEPLOYMENT_FORMAT"),    # the engine has no SP
    (lambda r: r["trainer"].update(mlp_chunks_for_training=0), "DEPLOYMENT_TRAINER"),
    (lambda r: r["trainer"].update(mlp_chunks_for_training=True), "DEPLOYMENT_TRAINER"),
    (lambda r: r["trainer"].update(recompute=True), "DEPLOYMENT_TRAINER"),          # declared: none in every arm
    (lambda r: r["trainer"].update(remove_microbatch_padding=False), "DEPLOYMENT_TRAINER"),   # declared: packed
    (lambda r: r.update(workload={"label": "x", "max_generate_length": 512}), "DEPLOYMENT_FORMAT"),
    (lambda r: r.update(workload={"label": " ", "reason": "r", "max_generate_length": 512,
                                  "max_tokens_per_microbatch": 1024}), "DEPLOYMENT_WORKLOAD"),
    (lambda r: r.update(workload={"label": "x", "reason": "r", "max_generate_length": 512,
                                  "max_tokens_per_microbatch": 0}), "DEPLOYMENT_WORKLOAD"),
    (lambda r: r["engine"].update(tp=4, ep=4), "DEPLOYMENT_ENGINE"),
    (lambda r: r["engine"].update(ep=1), "DEPLOYMENT_ENGINE"),
    (lambda r: r.update(cudagraph_mode="FULL_DECODE_ONLY"), "DEPLOYMENT_GRAPHS"),
    (lambda r: r["shared"].update(recipe="fp8"), "DEPLOYMENT_PROGRAM"),
    (lambda r: r.update(rendezvous_timeout_s=300), "DEPLOYMENT_FORMAT"),
    (lambda r: r["shared"].pop("ced_prefill"), "DEPLOYMENT_FORMAT"),
])
def test_refusals_are_named(edit, code):
    raw = raw_of()
    edit(raw)
    with pytest.raises(D.DeploymentError) as got:
        D.admit(D.parse(raw), release())
    assert got.value.code == code


def test_checkpoint_must_declare_the_recipe():
    with pytest.raises(D.DeploymentError) as got:
        D.admit(D.load(D.DEFAULT), release(recipe=None))
    assert got.value.code == "DEPLOYMENT_RECIPE"


def test_two_tp4_engines_per_node_admit():
    raw = raw_of()
    raw["engine"].update(count=6, per_node=2, tp=4, ep=4)
    D.admit(D.parse(raw), release())


def test_skyrl_overrides_and_sweep_args():
    dep = D.load(D.DEFAULT)
    assert D.DEFAULT.name == "node3x8_gsm8k_lowbit.json"
    got = dict(line.split("=", 1) for line in D.skyrl_overrides(dep))
    assert got["trainer.placement.policy_num_nodes"] == "3"
    assert got["trainer.policy.megatron_config.tensor_model_parallel_size"] == "4"
    assert got["trainer.policy.megatron_config.expert_model_parallel_size"] == "24"
    assert got["trainer.policy.megatron_config.expert_tensor_parallel_size"] == "1"
    assert got["trainer.policy.megatron_config.transformer_config_kwargs.sequence_parallel"] == "true"
    assert got["trainer.policy.megatron_config.transformer_config_kwargs.mlp_chunks_for_training"] == "1"
    one = D.load(D.DEPLOY / "node1x4_gsm8k_lowbit.json")       # undeclared: each arm's own setting, no override
    assert not any("mlp_chunks_for_training" in line for line in D.skyrl_overrides(one))
    assert got["generator.inference_engine.num_engines"] == "3"
    assert got["generator.inference_engine.tensor_parallel_size"] == "8"
    assert got["generator.inference_engine.engine_init_kwargs.enable_expert_parallel"] == "true"
    graphs = "generator.inference_engine.engine_init_kwargs.compilation_config.cudagraph_mode"
    assert got[graphs] == "FULL_AND_PIECEWISE"
    assert D.sweep_args(dep) == ["--recipe", C.LOWBIT_RECIPE, "--engine", "8:8", "--max-num-batched-tokens", "4096",
                                 "--max-num-seqs", "128", "--trainer", "4:24", "--trainer-max-tokens", "1728"]


def test_tp8_engine_signatures():
    """The TP8 engine's list: wq_b (64 heads x 512 / 8) has the indexer wq_b's N, wo_a holds one group and wo_b one
    segment of K 1024 -- the two signatures a TP4 store lacks."""
    cfg = C.text_geometry(release())
    rows = ps.bounds(max_num_batched_tokens=4096, max_num_seqs=128)["engine"]
    tp8 = ps.signatures(cfg, C.LOWBIT_RECIPE, side="engine", tp=8, ep=8, rows=rows)
    tp4 = ps.signatures(cfg, C.LOWBIT_RECIPE, side="engine", tp=4, ep=4, rows=rows)
    new = sorted(json.loads(k)["kind"] for k in set(tp8) - set(tp4))
    assert len(tp8) == 14 and new == ["v41_fp8_codes", "v41_woa_fp8"]
    assert {(json.loads(k)["n"], json.loads(k)["k"]) for k in tp8 if json.loads(k)["kind"] == "v41_fp8_proj"} == {
        (1792, 5120), (1280, 5120), (512, 5120), (4096, 1280), (8192, 1280), (25600, 6144)}
    trainer = ps.signatures(cfg, C.LOWBIT_RECIPE, side="trainer", tp=1, ep=32, rows=1536)
    assert trainer == ps.signatures(cfg, C.LOWBIT_RECIPE, side="trainer", tp=1, ep=24, rows=1536)
    assert len(set(tp8) | set(trainer)) == 25


def test_tp4_trainer_signatures():
    """The TP4 trainer's list: wq_b holds 16 heads (N 8192), wo_a two groups, and wo_b a quarter of K as two FP32
    segments that the TP tree adds (the TP1 trainer: one BF16 projection of eight segments)."""
    cfg = C.text_geometry(release())
    tp1 = ps.signatures(cfg, C.LOWBIT_RECIPE, side="trainer", tp=1, ep=24, rows=1728)
    tp4 = ps.signatures(cfg, C.LOWBIT_RECIPE, side="trainer", tp=4, ep=24, rows=1728)
    assert len(tp4) == len(tp1) == 15
    new = sorted((json.loads(k)["kind"], json.loads(k).get("n"), json.loads(k)["k"]) for k in set(tp4) - set(tp1))
    assert new == [("v41_fp8_codes", 5120, 2048), ("v41_fp8_proj", 5120, 2048), ("v41_fp8_proj", 8192, 1280),
                   ("v41_woa_fp8", None, 4096)]
    assert tp4 == ps.signatures(cfg, C.LOWBIT_RECIPE, side="trainer", tp=4, ep=32, rows=1728)


#: the reduced 3x8 declarations: (response length limit, token budget); trainer_max_tokens = budget + 3 x 64
REDUCED = {"node3x8_gsm8k_lowbit_reduced.json": (512, 1024), "node3x8_gsm8k_lowbit_reduced_fallback.json": (384, 768)}


@pytest.mark.parametrize("name", sorted(REDUCED))
def test_reduced_declarations_are_labelled_variants_of_3x8(name):
    """One switch (V41_DEPLOYMENT) for both arms: the 3x8 placement and program, a labelled workload, every arm
    without recomputation and packed, and the trainer's rows for that budget."""
    response, budget = REDUCED[name]
    raw, base = raw_of(name), raw_of()
    assert {k for k in raw.keys() | base.keys() if raw.get(k) != base.get(k)} == {
        "name", "trainer", "trainer_max_tokens", "workload"}
    assert {k: v for k, v in raw["trainer"].items() if base["trainer"].get(k) != v} == {
        "recompute": False, "remove_microbatch_padding": True}
    dep = D.load(D.DEPLOY / name)
    D.admit(dep, release())
    assert D.program_digest(dep, release()) == D.program_digest(D.load(D.DEFAULT), release())
    assert dep.trainer_max_tokens == budget + (dep.trainer.tp - 1) * (96 * 4 // dep.trainer.dp)
    work = D.workload(dep)
    assert (work["max_generate_length"], work["max_tokens_per_microbatch"]) == (response, budget)
    assert work["deviations"] == {"max_generate_length": [1024, response], "max_tokens_per_microbatch": [1536, budget]}
    assert work["label"].startswith("reduced") and "without activation recomputation" in work["reason"]
    got = D.skyrl_overrides(dep)
    assert "trainer.gradient_checkpointing=false" in got and "trainer.remove_microbatch_padding=true" in got
    assert D.sweep_args(dep)[-2:] == ["--trainer-max-tokens", str(dep.trainer_max_tokens)]


@pytest.mark.parametrize("name", sorted(SHAPES))
def test_default_declarations_run_the_recipe_workload(name):
    dep = D.load(D.DEPLOY / name)
    assert D.workload(dep) == dict(D.RECIPE_WORKLOAD, label=None, reason=None, deviations={})
    assert not any(line.startswith(("trainer.gradient_checkpointing", "trainer.remove_microbatch_padding"))
                   for line in D.skyrl_overrides(dep))


@pytest.mark.parametrize("name", sorted(p.name for p in D.DEPLOY.glob("*.json")))
@pytest.mark.parametrize("recipe", C.RECIPES)
def test_every_declaration_admits_under_both_recipes(name, recipe):
    """Every deploy/ file admits under its low-bit recipe and, with a BF16 checkpoint, under the BF16 recipe."""
    dep = D.load(D.DEPLOY / name)
    assert dep.recipe == C.LOWBIT_RECIPE
    if recipe == C.LOWBIT_RECIPE:
        config = release()
    else:
        config = {k: v for k, v in release(None).items() if k != "quantization_config"}
        dep = dataclasses.replace(dep, recipe=recipe)
    D.admit(dep, config)
    assert D.program_digest(dep, config) == D.program_digest(dataclasses.replace(D.load(D.DEFAULT), recipe=recipe),
                                                             config)


def test_prebuilt_labels_name_store_extensions():
    """The store a V4.1 run verifies (``prebuilt verify --only <PREBUILT_LABELS>``) names extensions that exist."""
    from isoexec.ops.prebuilt import EXTENSIONS

    assert set(D.PREBUILT_LABELS) <= {label for label, *_ in EXTENSIONS}
    assert {"sparse_dualrail", "indexer_topk", "v41_quant_sm100"} <= set(D.PREBUILT_LABELS)
