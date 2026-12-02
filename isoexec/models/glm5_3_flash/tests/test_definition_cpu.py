"""CPU contract of the GLM-5.3-Flash model package: the definition both runtimes build, its checkpoint mapping, capture,
identity and admission. Fixtures: the released ``config.json`` and the four-layer slice's, each with the sorted key list
of its checkpoint index."""
import json
import re
from pathlib import Path

import pytest
import torch

from isoexec.compiler.capture.capture import capture
from isoexec.compiler.realization.weights import _conversion_mapping, _find_mapping, package_ignored_patterns
from isoexec.compiler.source import ModelSource
from isoexec.compiler.text import text_inputs
from isoexec.models.glm5_3_flash import config as gcfg
from isoexec.models.glm5_3_flash import runtime, weight
from isoexec.models.glm5_3_flash.model import CONFIG_CLASS, Glm5NextForConditionalGeneration
from isoexec.schema import Axis, Placement
from isoexec.sync import identity

SOURCE = ModelSource("isoexec.models.glm5_3_flash")
FIXTURES = Path(__file__).parent / "fixtures"


def raw(name):
    return json.loads((FIXTURES / name).read_text())


def _placement(tp=1, ep=1, pp=1, cp=1, side="trainer", dp=1, ep_rank=0, tp_rank=0):
    group = object()
    one = Axis(1, 0, None)
    return Placement(tp=Axis(tp, tp_rank, group), ep=Axis(ep, ep_rank, group if ep > 1 else None),
                     dp=Axis(dp, 0, group) if dp > 1 else one,
                     pp=Axis(pp, 0, group) if pp > 1 else one, etp=Axis(tp, tp_rank, group) if ep == 1 else one,
                     cp=Axis(cp, 0, group) if cp > 1 else one, side=side, leaves=8)


DEPLOY = Path(gcfg.__file__).parent / "deploy"
E8, T4 = gcfg.EnginePlacement, gcfg.TrainerPlacement


def _dep(engine=(1, 1), trainer=(1, 1, 1), nodes=1, gpus=None, engines=None, **kw):
    """A deployment with engine (tp, ep) and trainer (tp, ep, dp) on ``nodes`` x ``gpus`` (default: what they need)."""
    gpus = max(engine[0], trainer[0] * trainer[2] // nodes) if gpus is None else gpus
    return gcfg.Deployment(nodes=nodes, gpus_per_node=gpus,
                           engine=E8(count=nodes if engines is None else engines, tp=engine[0], ep=engine[1]),
                           trainer=T4(tp=trainer[0], ep=trainer[1], dp=trainer[2]), **kw)


@pytest.fixture(scope="module")
def slice_model():
    return SOURCE.build_meta(raw("slice_l4_config.json"))


# ------------------------------------------------------------------------------------------- definition
def test_the_source_builds_the_architecture_class_on_meta(slice_model):
    m = slice_model
    assert type(m) is Glm5NextForConditionalGeneration and CONFIG_CLASS.model_type == "glm5_next"
    assert [type(c).__name__ for c in m.members()] == ["GlmEmbed"] + ["GlmLayer"] * 4 + ["GlmFinal"]
    assert [(layer.is_kda, layer.is_dense) for layer in m.layers] == [(True, True)] * 3 + [(False, False)]
    assert all(p.is_meta and not p.requires_grad or name == "head.weight" for name, p in m.named_parameters())
    assert all(type(layer).PLACEMENT_BOUND for layer in m.layers)
    # one parameter per checkpoint tensor; an FP8 projection (codes + block multipliers) is one BF16 master and its
    # registered operand (codes, exponents: raw bytes typed BF16, never trainable)
    keys = raw("slice_l4_keys.json")
    names = dict(m.named_parameters())
    operand = [n for n in names if n.rsplit(".", 1)[1] in weight.OPERAND_SUFFIXES]
    fp8 = [k for k in keys if k.endswith(".weight_scale_inv")]
    assert len(names) - len(operand) == len(keys) - len(fp8) == 972 and len(operand) == 2 * len(fp8) == 2 * 880
    for n in operand:
        stem, kind = n.rsplit(".", 1)
        rows, cols = names[stem + ".weight"].shape
        assert names[n].dtype == torch.bfloat16
        assert tuple(names[n].shape) == ((rows, cols // 2) if kind == "codes" else (rows // 128, cols // 256)), n


def test_the_released_config_builds_45_layers():
    g = runtime.geometry_of(raw("config.json"))
    assert len(g.layers) == 45 and len(g.sparse_layers) == 11 and g.mlp_layers[:3] == ("dense",) * 3
    assert (g.intermediate_size, g.moe_intermediate_size, g.n_routed_experts) == (12288, 2048, 288)


def test_a_config_without_mlp_layer_types_is_refused():
    config = raw("slice_l4_config.json")
    del config["text_config"]["mlp_layer_types"]
    with pytest.raises(Exception, match="GLM_LAYER_TYPE"):
        SOURCE.build_meta(config)


def test_capture_keeps_every_component_one_opaque_call(slice_model):
    ex = text_inputs(slice_model, device="cpu", max_tokens=256, profile="trainer")
    graph = capture(slice_model, ex.args, ex.kwargs, dynamic_shapes=ex.dynamic_shapes, root_layouts=ex.root_layouts,
                    seq=ex.seq)
    assert [layer.path for layer in graph.layers] == [f"layers.{i}" for i in range(4)]
    calls = [str(n.target) for n in graph.program.graph.nodes if n.op == "call_module" and "guard" not in str(n.target)]
    assert calls == ["embed", "layers.0", "layers.1", "layers.2", "layers.3", "norm", "head"]


def test_layer_facts_state_what_megatron_reads(slice_model):
    facts = slice_model.layers[0].facts()
    assert (facts["heads"], facts["head_dim"], facts["experts"], facts["intermediate"]) == (64, 256, 288, 2048)
    assert slice_model.layers[3].facts()["attention"] == gcfg.LAYER_SPARSE


# ---------------------------------------------------------------------------------------------- weights
def _coverage(config, keys):
    hf = SOURCE.build_config(config)
    names = dict(SOURCE.build_meta(config).named_parameters())
    renamings, converters = _conversion_mapping(SOURCE, hf)
    ignored = package_ignored_patterns(SOURCE, hf)
    got, skipped, unknown = {}, [], []
    for key in keys:
        converter, _, logical = _find_mapping(key, renamings, converters)
        if all(n not in names for n in logical):
            (skipped if all(any(re.search(p, n) for p in ignored) for n in logical) else unknown).append(key)
            continue
        for n in logical:
            got.setdefault(n, []).append((key, converter is not None))
    return names, got, skipped, unknown


def test_every_slice_checkpoint_key_lands_on_one_parameter():
    names, got, skipped, unknown = _coverage(raw("slice_l4_config.json"), raw("slice_l4_keys.json"))
    assert not unknown and not skipped and set(got) == set(names)
    two = {n for n, sources in got.items() if len(sources) == 2}
    assert all(sorted(k.rsplit(".", 1)[1] for k, _ in got[n]) == ["weight", "weight_scale_inv"] for n in two)
    # FP8 tensors: the sparse layer's four projections and every MLP / expert projection; each lands on its master
    # and on its registered operand (codes, exponents), from the same two checkpoint tensors
    masters = {n for n in two if n.endswith(".weight")}
    assert len(masters) == 4 + 3 * 3 + 3 * 289
    assert two == {n[: -len("weight")] + kind for n in masters for kind in ("weight", *weight.OPERAND_SUFFIXES)}
    assert "layers.3.sparse.o_proj.weight" in two and "layers.0.kda.o_proj.weight" not in two
    taps = [n for n in got if "_conv1d" in n]
    assert len(taps) == 9 and all(got[n][0][1] for n in taps)


def test_bf16_release_maps_every_projection_directly(monkeypatch):
    monkeypatch.delenv(gcfg.DEPLOYMENT_ENV, raising=False)
    config = raw("slice_l4_config.json")
    del config["quantization_config"]
    keys = [key for key in raw("slice_l4_keys.json") if not key.endswith("_scale_inv")]
    names, sources, skipped, unknown = _coverage(config, keys)
    assert not skipped and not unknown and set(sources) == set(names)
    reference = SOURCE.build_meta(config)
    assert reference.deployment.projection == "bf16_master"
    assert all(not layer.fp8_projections() for layer in reference.layers)
    assert not any(name.endswith((".codes", ".exponents")) for name in names)
    for key in ("layers.3.sparse.o_proj.weight", "layers.3.mlp.experts.0.gate_proj.weight"):
        assert len(sources[key]) == 1 and not sources[key][0][1]
        assert names[key].dtype == torch.bfloat16
    assert not reference.layers[3].sparse.weights("sparse").o_proj.fp8
    assert not reference.layers[3].mlp.experts["0"].weights("mlp").down.fp8
    with pytest.raises(gcfg.GlmConfigError, match="GLM_CHECKPOINT_DTYPE"):
        gcfg.admit(reference.geom, gcfg.Deployment(projection="fp8_checkpoint"))


def test_every_released_checkpoint_key_lands_or_is_a_declared_tower():
    # the fixture keeps routed experts 0 and 287 of every layer (the full index has 76,108 keys)
    names, got, skipped, unknown = _coverage(raw("config.json"), raw("keys.json"))
    held = {n for n in names if not (m := re.search(r"\.experts\.(\d+)\.", n)) or int(m.group(1)) in (0, 287)}
    assert not unknown and set(got) == held
    assert {k.split(".")[1] if k.startswith("model.visual.") else ".".join(k.split(".")[2:4]) for k in skipped} \
        == {"visual", "layers.45"}


def test_a_reduced_depth_checkpoint_maps_released_layer_ids_to_rows():
    """The extended slice (released layers 0, 1, 2, 3, 4, 7; ``isoexec_subset``, layout ``renamed``: the checkpoint
    keeps the released keys): the weight conversion maps ``layers.{released id}`` to its row; every key lands;
    nothing of another layer could be taken for a row."""
    config, keys = raw("slice_x6_config.json"), raw("slice_x6_keys.json")
    g = runtime.geometry_of(config)
    assert g.sources == (0, 1, 2, 3, 4, 7) and g.layout == "renamed" and len(g.layers) == 6
    assert [g.checkpoint_layer(r) for r in range(6)] == [0, 1, 2, 3, 4, 7]
    assert g.layers == (gcfg.LAYER_KDA,) * 3 + (gcfg.LAYER_SPARSE, gcfg.LAYER_KDA, gcfg.LAYER_SPARSE)
    assert g.mlp_layers == ("dense",) * 3 + ("sparse",) * 3
    # a KDA layer followed by an MoE (row 4), two sparse layers (rows 3, 5), three MoE layers (rows 3, 4, 5)
    assert (g.layers[4], g.mlp_layers[4]) == (gcfg.LAYER_KDA, "sparse") and g.sparse_layers == (3, 5)
    names, got, skipped, unknown = _coverage(config, keys)
    held = {n for n in names if not (m := re.search(r"\.experts\.(\d+)\.", n)) or int(m.group(1)) in (0, 287)}
    assert not unknown and not skipped and set(got) == held
    hf = SOURCE.build_config(config)
    renamings, _ = _conversion_mapping(SOURCE, hf)
    for key in keys:
        _, _, logical = _find_mapping(key, renamings, [])
        assert logical == (weight.stack_name(key, g),)
    pre = "model.language_model.layers."
    assert weight.stack_name(pre + "7.self_attn.o_proj.weight", g) == "layers.5.sparse.o_proj.weight"
    assert weight.stack_name(pre + "4.self_attn.q_proj.weight", g) == "layers.4.kda.q_proj.weight"
    assert weight.stack_name(pre + "7.mlp.experts.287.down_proj.weight", g) == "layers.5.mlp.experts.287.down_proj.weight"
    # released layer 5 is not in the slice: it is no row (and would be ignored, never loaded as row 5)
    assert weight.stack_name(pre + "5.hc_attn_fn", g) == "unbuilt.layers.5.hc_attn_fn"
    assert any(re.search(p, "unbuilt.layers.5.hc_attn_fn") for p in weight.ignored_checkpoint_patterns(hf))
    # the hosted layer names its projections by the checkpoint's keys (the released ids)
    model = SOURCE.build_meta(config)
    assert model.layers[5].checkpoint_prefix() == pre + "7" and model.layers[4].checkpoint_prefix() == pre + "4"
    # the identity of the rows is the released layers' (nothing depends on depth), under the shipped declarations
    full = runtime.geometry_of(raw("config.json"))
    dep = gcfg.Deployment.load(DEPLOY / "slice_1gpu.json")
    assert gcfg.layer_identity(g, dep, range(6)) == gcfg.layer_identity(full, dep, [0, 1, 2, 3, 4, 7])
    for bad in ({"layer_sources": [0, 1, 2]}, {"layer_sources": [0, 1, 2, 3, 7, 4]}, {"layer_sources": [0, 1, 2, 3, 4, 7], "layout": "x"},
                {"layer_sources": [0, 1, 2, 3, 4, 7], "rows": 6}):
        with pytest.raises(gcfg.GlmConfigError, match="GLM_SUBSET"):
            gcfg.geometry({**config, "isoexec_subset": bad})


def test_stack_name_is_the_renaming():
    g = runtime.geometry_of(raw("slice_l4_config.json"))
    hf = SOURCE.build_config(raw("slice_l4_config.json"))
    renamings, _ = _conversion_mapping(SOURCE, hf)
    for key in raw("slice_l4_keys.json"):
        _, _, logical = _find_mapping(key, renamings, [])
        assert logical == (weight.stack_name(key, g),)


def test_conversions_decode_exactly():
    codes = torch.randn(256, 512).to(torch.float8_e4m3fn)
    scale = torch.rand(2, 4) + 0.5
    from isoexec.core.checkpoint_quant import decode_checkpoint_weight
    want = decode_checkpoint_weight(codes, scale, "glm_fp8").to(torch.bfloat16)
    shapes = type("M", (), {"get_parameter": staticmethod(lambda name: torch.empty(256, 512, device="meta"))})
    got = weight.DecodeFp8().convert({"a": [codes], "b": [scale]}, ["a", "b"], ["t", "c", "e"], full_layer_name="t",
                                     model=shapes)
    assert torch.equal(got["t"].view(torch.int16), want.view(torch.int16))
    # the registered operand: ``requantize`` of the checkpoint's own codes, as raw bytes typed BF16
    from isoexec.ops.mm.glm_fp8_sm100 import ue8m0
    released = ue8m0.requantize(codes, scale)
    assert got["c"].dtype == got["e"].dtype == torch.bfloat16 and got["c"].shape == (256, 256) and got["e"].shape == (2, 2)
    assert torch.equal(got["c"].view(torch.uint8), released.codes.view(torch.uint8))
    assert torch.equal(got["e"].view(torch.uint8), released.exponents)
    assert bool(got["c"].float().isfinite().all())                      # raw E4M3 bytes are finite BF16 values
    with pytest.raises(TypeError):
        weight.DecodeFp8().convert({"a": [codes.float()], "b": [scale]}, ["a", "b"], ["t"], full_layer_name="t",
                                   model=shapes)
    taps = torch.randn(8, 1, 4).to(torch.bfloat16)
    out = weight.SqueezeTaps().convert({"a": [taps]}, ["a"], ["t"], full_layer_name="t")["t"]
    assert out.dtype == torch.float32 and out.shape == (8, 4) and torch.equal(out, taps.float().squeeze(1))


# --------------------------------------------------------------------------------------------- identity
def test_every_member_states_the_models_identity(slice_model):
    stated = identity.stage_identity(slice_model)
    want = identity._plain(gcfg.program_identity(slice_model.geom, slice_model.deployment))
    assert stated["identity"] == want
    assert all(identity._plain(member.program_identity()) == want for member in slice_model.members())
    assert stated["recorded"]["trainer"]["tp"] == 1 and stated["recorded"]["engine"]["ep"] == 1
    assert "runtime" not in stated["identity"]
    identity.check(stated, identity.decode(identity.encode(stated)))


def test_identity_covers_the_kernel_lane_and_kda_declarations(slice_model, monkeypatch):
    g = slice_model.geom
    base = gcfg.program_identity(g, gcfg.Deployment())
    assert base["projection_schedule"]["declaration"]["d_max"] == 8 and base["kda"]["chunk"] == 64
    from isoexec.ops.mm.glm_fp8_sm100 import deployment as lane
    monkeypatch.setattr(lane, "PRODUCTION", lane.PRODUCTION.with_d_max(4))
    other = gcfg.program_identity(g, gcfg.Deployment())
    diff = identity.differences(identity._plain(base), identity._plain(other))
    # the shared part's d_max IS their declaration's; under fp8_checkpoint the divisible projection's schedule follows
    assert [d.split(":")[0] for d in diff] == [
        "declared.d_max", "digest", "projection_schedule.declaration.d_max",
        "projection_schedule.schedules.self_attn.o_proj.hash", "projection_schedule.schedules.self_attn.o_proj.max_tp",
        "projection_schedule.schedules.self_attn.o_proj.segment"]
    engine = {"identity": identity._plain(base), "recorded": {}}
    with pytest.raises(ValueError, match="PROGRAM_IDENTITY_MISMATCH.*d_max"):
        identity.check(engine, {"identity": identity._plain(other)})


def test_the_deployment_file_reaches_the_model_through_the_environment(monkeypatch, tmp_path):
    path = tmp_path / "d.json"
    assert gcfg.Deployment().latent_cache == "bf16"                 # the default; FP8 records are the switch
    path.write_text(json.dumps({"name": "fp8-latent", "shared": {"latent_cache": "fp8"}, "gpus_per_node": 1}))
    monkeypatch.setenv(gcfg.DEPLOYMENT_ENV, str(path))
    model = SOURCE.build_meta(raw("slice_l4_config.json"))
    assert model.deployment.latent_cache == "fp8"
    assert model.program_identity()["digest"] != gcfg.program_identity(model.geom, gcfg.Deployment())["digest"]


# ------------------------------------------------------------------------------------ the split declaration
def test_identity_covers_the_shared_part_only():
    """An engine at TP 8 / EP 8 and a trainer at TP 4 / EP 64 state the SAME identity; so does every other
    placement; every difference of the shared part states another one."""
    g = runtime.geometry_of(raw("config.json"))
    flash = _dep(engine=(8, 8), trainer=(4, 64, 16), nodes=8, gpus=8)
    assert (flash.engine.tp, flash.engine.ep, flash.trainer.tp, flash.trainer.ep, flash.trainer.etp) == (8, 8, 4, 64, 1)
    gcfg.admit(g, flash)
    digest = gcfg.program_identity(g, flash)["digest"]
    # what an engine process and a trainer process compute from one file is one function of the shared part
    placements = [_dep(), _dep(engine=(4, 4), trainer=(2, 4, 2)), _dep(engine=(8, 1), trainer=(4, 4, 2)),
                  _dep(engine=(2, 2), trainer=(4, 64, 16), nodes=8, gpus=8), flash]
    for d in placements:
        gcfg.admit(g, d)
    assert {gcfg.program_identity(g, d)["digest"] for d in placements} == {digest}
    assert {gcfg.layer_identity(g, d, range(4)) for d in placements} == {gcfg.layer_identity(g, flash, range(4))}
    body = gcfg.program_identity(g, flash)
    assert body["declared"] == {"d_max": 8, "target_batch": 128}
    assert not any(k in json.dumps(body) for k in ('"engine"', '"trainer"', '"tp"', '"ep"', '"dp"'))
    # run switches are not shared either
    assert gcfg.program_identity(g, _dep(cuda_graphs=False, prefix_caching=False, max_num_batched_tokens=512))["digest"] == digest
    shared = [dict(target_batch=64), dict(target_batch=None), dict(latent_cache="fp8"), dict(projection="bf16_master")]
    digests = {gcfg.program_identity(g, _dep(**kw))["digest"] for kw in shared}
    assert len(digests) == len(shared) and digest not in digests
    assert set(gcfg.SHARED_FIELDS) == {"target_batch", "latent_cache", "pooled_keys", "projection"}
    assert flash.shared() == {"target_batch": 128, "latent_cache": "bf16", "pooled_keys": "bf16",
                              "projection": "fp8_checkpoint", "d_max": 8}
    assert gcfg.Deployment().projection == "fp8_checkpoint"


def test_the_shipped_declarations():
    full, part = runtime.geometry_of(raw("config.json")), runtime.geometry_of(raw("slice_l4_config.json"))
    node8, four, one = (gcfg.Deployment.load(DEPLOY / f"{n}.json") for n in ("node8x8", "slice_4gpu", "slice_1gpu"))
    for d in (node8, four, one):
        gcfg.admit(full, d)
        gcfg.admit(part, d)
    # the Flash recipe: 8 engines, one per node, TP 8 with EP = TP inside the node (whole experts per
    # rank, the exchange graphs of a rank in one shared pool); trainer TP 4, EP 64 x ETP 1, DP 16, no SP
    assert node8.engine == E8(count=8, per_node=1, tp=8, ep=8, dp=1, sequence_parallel=False)
    assert node8.trainer == T4(tp=4, ep=64, dp=16, etp=1, sequence_parallel=False) and node8.ranks == 64
    assert four.engine == E8(count=1, per_node=1, tp=4, ep=4) and four.trainer == T4(tp=2, ep=4, dp=2, etp=1)
    assert one.engine == E8() and one.trainer == T4()
    for g in (full, part):
        assert len({gcfg.program_identity(g, d)["digest"] for d in (node8, four, one, gcfg.Deployment())}) == 1
    assert gcfg.layer_identity(part, four, range(4)) == gcfg.layer_identity(full, node8, [0, 1, 2, 3])
    assert "NCCL_IB_HCA" not in json.dumps(node8.extra) and four.extra == {"env": {"NCCL_IB_DISABLE": "1"}}


def test_preflight_passes_engine_ep_with_the_pooled_exchange_graphs_and_refuses_what_does_not_fit(capsys):
    """an engine with EP > 1 and full decode graphs captures every exchange graph of a rank into ONE
    pool; its estimate is the fitted model of that pool (the largest graph's exchanged and
    expert-program rows + fixed, layer, rung and size terms) + the fit's residual, printed with what private pools
    would take, and the check must PASS for the shipped ``node8x8.json`` beside a full-model engine rank's weights
    (no FP8 masters). It still refuses, by the same name, a card the pool and the weights do not fit.
    EP 1 under TP and the trainer capture no exchange graph."""
    import dataclasses

    from isoexec.models.glm5_3_flash import preflight

    full, part = runtime.geometry_of(raw("config.json")), runtime.geometry_of(raw("slice_l4_config.json"))
    node8 = gcfg.Deployment.load(DEPLOY / "node8x8.json")
    assert node8.engine.ep == node8.engine.tp == 8
    ep1 = dataclasses.replace(node8, engine=dataclasses.replace(node8.engine, ep=1))
    est = preflight.exchange_graph_estimate(full, node8)
    assert (est["sizes"], est["graphs_per_layer"], est["moe_layers"], est["graphs"]) == (51, 256, 42, 10752)
    assert abs(est["per_layer"] / 2 ** 30 - 40.8) < 0.05                       # private pools: the measured 40.8 GiB
    assert abs(est["unpooled"] / 2 ** 30 - 1713.6) < 2
    # the pool: the model on the largest graph (512 seats / 8 ranks = 64 home rows x top 8 = capacity 512 per peer,
    # 4096 exchanged rows; 36 owned experts + the shared one -> 8960 expert-program rows) + its residual. The
    # configuration itself was measured (EP 8, 512 seats, the 51 sizes, 1 - 6 MoE layers): 502 MiB.
    assert est["largest_capacity"] == 512
    terms = est["pool_terms"]
    assert terms == preflight.exchange_pool_terms(8, 512, 64, 37, 42, 256, 51)
    assert (terms["exchanged_rows"], terms["program_rows"]) == (4096, 8960)
    assert est["pool"] == terms["estimate"] == terms["model"] + terms["residual"]
    measured = 502 * 2 ** 20
    three = preflight.exchange_pool_terms(8, 512, 64, 37, 3, 256, 51)           # measured as such: 3 layers, 51 sizes
    assert abs(three["model"] - measured) <= three["residual"] and measured <= est["pool"] < 0.6 * 2 ** 30
    # 1 and 42 MoE layers differ by the per-layer term alone: under 64 MiB (measured in this configuration: 0 B
    # between 1, 3, 6 and 20 layers -- the coefficient is the fit's share of a one-time step seen at EP 2)
    one = preflight.exchange_graph_estimate(part, node8)
    assert abs(est["pool"] - one["pool"] - preflight.EXCHANGE_POOL_MODEL["per_layer"] * 41) <= 2
    assert 0 <= est["pool"] - one["pool"] < 64 * 2 ** 20
    assert est["total"] == est["pool"] + est["steps"] and est["steps"] / 2 ** 30 < 10.5
    # a full-model engine rank at TP 8 / EP 8 without FP8 masters (the meta model's own inventory)
    weights = _engine_rank_weights(raw("config.json"), node8)
    assert 35 * 2 ** 30 < weights < 50 * 2 ** 30
    cases = [(full, node8, None, weights, []),                                # shipped: EP 8, pooled -- must pass
             (full, node8, 40 * 2 ** 30, weights, ["ENGINE_EP_GRAPHS_MEMORY"]),   # ... not on a 40 GiB card
             (part, node8, 8 * 2 ** 30, 0, []),                               # one MoE layer, no weights: 8 GiB do
             (part, node8, 1.5 * 2 ** 30, 0, ["ENGINE_EP_GRAPHS_MEMORY"]),    # ... 1.5 GiB do not (pool 0.5 + steps 0.96)
             (full, ep1, None, weights, []),                                  # EP 1 under TP: no exchange graph
             (full, dataclasses.replace(node8, cuda_graphs=False), None, weights, [])]   # eager engine
    for geom, dep, card, held, want in cases:
        rep = preflight.Report()
        preflight.check_engine_graphs(rep, geom, dep, held, card)
        assert rep.failed == want, (dep.engine, dep.max_num_seqs, card, rep.failed)
    out = capsys.readouterr().out
    assert "10752 exchange graphs per rank (256 per MoE layer over 51 capture sizes, 42 MoE layers) in ONE pool" in out
    assert "private pools would take 1713.6 GiB" in out and "(fits)" in out
    # the trainer's EP degree never enters
    assert node8.trainer.ep == 64 and "trainer ep 64 captures none" in out
    # the whole engine budget of the shipped file on a B200: weights + caches + graph pools
    rep = preflight.Report()
    inv = _engine_rank_inventory(raw("config.json"), node8)
    need = preflight.check_memory(rep, full, node8, inv, 1 << 20, "engine", graphs=est["total"],
                                  free_total=(preflight.CARD_BYTES, preflight.CARD_BYTES))
    assert rep.failed == [] and need < 0.9 * preflight.CARD_BYTES


def _engine_rank_inventory(config, dep, rank=0):
    """``preflight.inventory``'s fields for one engine rank, counted on the architecture class itself (meta): the
    experts ``narrow_held`` leaves it, the sharder's shapes, no FP8 master."""
    from isoexec.compiler.realization.tp import shard_parameter_shapes

    e = dep.engine
    model = Glm5NextForConditionalGeneration(SOURCE.build_config(config), device="meta", deployment=dep)
    placement = _placement(tp=e.tp, ep=e.ep, side="engine", ep_rank=rank, tp_rank=rank)
    for i, layer in enumerate(model.layers):
        layer.narrow_held(placement, site=f"layers.{i}")
    shard_parameter_shapes(model, tp_size=e.tp, side="engine", etp_size=1 if e.ep > 1 else e.tp)
    inv = {"fp8_params": 0, "other_bytes": 0, "expert_params": {}, "moe_layers": 0}
    for name, p in model.named_parameters():
        if name.startswith("head."):
            size = p.numel() * p.element_size() // e.tp          # the vocabulary shard of an engine rank
            inv["other_bytes"] += size
        elif name.endswith(".codes"):
            inv["fp8_params"] += 2 * p.numel()
            assert name[:-len("codes")] + "weight" not in dict(model.named_parameters())
        elif not name.endswith(".exponents"):
            inv["other_bytes"] += p.numel() * (2 if "_conv1d" in name else p.element_size())   # taps: BF16 in the file
    return inv


def _engine_rank_weights(config, dep, rank=0):
    from isoexec.models.glm5_3_flash import preflight

    return preflight.weight_bytes(_engine_rank_inventory(config, dep, rank), "engine", dep.projection)["total"]


def test_an_unsplit_declaration_is_refused_by_name():
    old = {"name": "old", "nodes": 1, "gpus_per_node": 4, "tp": 4, "ep": 4, "dp": 1, "tp_max": 8, "ep_max": 64}
    for bad in (old, {"latent_cache": "fp8"}, {"engine": {"tp": 2, "heads": 3}}, {"shared": {"tp": 2}},
                {"trainer": {"count": 2}}):
        with pytest.raises(gcfg.GlmConfigError, match="GLM_DEPLOYMENT_FORMAT"):
            gcfg.Deployment.parse(bad)
    with pytest.raises(gcfg.GlmConfigError, match="GLM_DEPLOYMENT_SIDE"):
        gcfg.Deployment().side("actor")


# -------------------------------------------------------------------------------------------- admission
def test_admission_refuses_by_name(slice_model, monkeypatch):
    g = slice_model.geom
    gcfg.admit(g, _dep(engine=(8, 8), trainer=(4, 8, 2)))               # the FP8 kernel package declares d_max = 8
    gcfg.admit(g, _dep(engine=(4, 1), trainer=(4, 1, 1)))
    from isoexec.ops.mm.glm_fp8_sm100 import deployment as lane
    with monkeypatch.context() as patch:               # the check follows their declaration
        patch.setattr(lane, "PRODUCTION", lane.PRODUCTION.with_d_max(4))
        with pytest.raises(gcfg.GlmConfigError, match="GLM_TP_ABOVE_PROJECTION_SCHEDULE: engine"):
            gcfg.admit(g, _dep(engine=(8, 8), trainer=(4, 8, 2)))
        with pytest.raises(gcfg.GlmConfigError, match="GLM_TP_ABOVE_PROJECTION_SCHEDULE: trainer"):
            gcfg.admit(g, _dep(engine=(4, 4), trainer=(8, 8, 1)))
        gcfg.admit(g, _dep(engine=(4, 4), trainer=(4, 4, 1)))
    assert gcfg.expert_ownership(288, 64)[:3] == ((0, 5), (5, 9), (9, 14))
    assert gcfg.expert_ownership(288, 8) == tuple((36 * r, 36 * r + 36) for r in range(8))
    refused = [(_dep(engine=(3, 1), gpus=4, trainer=(1, 1, 4)), "GLM_TP_DEGREE: engine"),
               (_dep(engine=(8, 8), trainer=(4, 4, 1), gpus=4), "GLM_TP_ACROSS_NODES: engine"),
               (_dep(engine=(4, 2), trainer=(4, 4, 1)), "GLM_ENGINE_EP_GROUP"),
               (_dep(engine=(1, 2), trainer=(1, 1, 1)), "GLM_ENGINE_EP_GROUP"),
               (_dep(engine=(4, 4), trainer=(4, 4, 1), engines=2), "GLM_ENGINE_COUNT"),
               (gcfg.Deployment(gpus_per_node=4, engine=E8(per_node=2, count=2, tp=4), trainer=T4(tp=4)), "GLM_ENGINE_FIT"),
               (gcfg.Deployment(engine=E8(sequence_parallel=True)), "GLM_ENGINE_SP"),
               (gcfg.Deployment(gpus_per_node=4, trainer=T4(tp=4, sequence_parallel=True)), "GLM_TRAINER_SP"),
               (gcfg.Deployment(gpus_per_node=4, trainer=T4(tp=4, ep=4, etp=2)), "GLM_TRAINER_ETP"),
               (_dep(engine=(4, 4), trainer=(2, 4, 1), gpus=4), "GLM_TRAINER_RANKS"),
               (_dep(engine=(4, 4), trainer=(4, 2, 1)), "GLM_TRAINER_EP_GROUP"),
               (_dep(engine=(1, 1), trainer=(2, 6, 4), gpus=8), "GLM_TRAINER_EP_GROUP"),
               (_dep(engine=(1, 1), trainer=(1, 289, 1)), "GLM_EP_DEGREE"),
               (_dep(target_batch=0), "GLM_TARGET_BATCH"),
               (_dep(engine=(2, 2), trainer=(2, 2, 1), projection="bf16_master"), "GLM_PROJECTION_PARALLEL"),
               (_dep(latent_cache="fp16"), "GLM_LATENT_CACHE")]
    for deployment, code in refused:
        with pytest.raises(gcfg.GlmConfigError, match=code):
            gcfg.admit(g, deployment)
    gcfg.admit(g, _dep(engine=(1, 1), trainer=(1, 5, 5), gpus=5))        # uneven ownership: 288 experts over 5 ranks
    gcfg.admit(g, _dep(engine=(8, 8), trainer=(4, 64, 16), nodes=8, gpus=8))


def test_a_runtime_placement_is_admitted_against_its_own_side(slice_model):
    g = slice_model.geom
    admit = runtime.admit_placement
    admit(g, gcfg.Deployment(), _placement(), "layers.0")
    admit(g, gcfg.Deployment(projection="bf16_master"), _placement(), "layers.0")     # both bindings are hosted
    flash = _dep(engine=(8, 8), trainer=(4, 8, 2))
    admit(g, flash, _placement(tp=8, ep=8, side="engine"), "layers.3")
    admit(g, flash, _placement(tp=4, ep=8, dp=2, side="trainer"), "layers.3")
    cases = [(gcfg.Deployment(), _placement(tp=2), "GLM_DEPLOYMENT_PLACEMENT.*trainer at tp = 2"),
             (flash, _placement(tp=4, ep=8, dp=2, side="engine"), "GLM_DEPLOYMENT_PLACEMENT.*engine at tp = 4"),
             (flash, _placement(tp=8, ep=8, side="trainer"), "GLM_DEPLOYMENT_PLACEMENT.*trainer at tp = 8"),
             (flash, _placement(tp=4, ep=8, dp=1, side="trainer"), "GLM_DEPLOYMENT_PLACEMENT.*dp = 1"),
             (flash, _placement(tp=8, ep=1, side="engine"), "GLM_DEPLOYMENT_PLACEMENT.*ep = 1"),
             (gcfg.Deployment(), _placement(pp=2), "GLM_RUNTIME_PP_CP")]
    for deployment, placement, code in cases:
        with pytest.raises(gcfg.GlmConfigError, match=code):
            admit(g, deployment, placement, "layers.0")


# ------------------------------------------------------------------------------- shards and held experts
def test_the_sharder_gives_a_tp_rank_its_heads_and_k_shards():
    from isoexec.compiler.realization.tp import shard_parameter_shapes, slice_weight
    full = dict(SOURCE.build_meta(raw("slice_l4_config.json")).named_parameters())
    for tp in (2, 4, 8):
        model = SOURCE.build_meta(raw("slice_l4_config.json"))
        shard_parameter_shapes(model, tp_size=tp, side="trainer", etp_size=tp)
        local = {n: tuple(p.shape) for n, p in model.named_parameters()}
        every = {n: s for n, s in local.items() if s != tuple(full[n].shape) and not n.startswith("head.")}
        changed = {n: s for n, s in every.items() if n.rsplit(".", 1)[1] not in weight.OPERAND_SUFFIXES}
        # a registered operand is sharded like its master: the bytes of the shard's 128 x 128 blocks
        for n, s in local.items():
            stem, kind = n.rsplit(".", 1)
            if kind in weight.OPERAND_SUFFIXES:
                rows, cols = local[stem + ".weight"]
                assert s == ((rows, cols // 2) if kind == "codes" else (rows // 128, cols // 256)), (n, s)
                assert (n in every) == (stem + ".weight" in every)
        assert changed == {"layers.3.sparse.q_b_proj.weight": (64 * 256 // tp, 1536),
                           "layers.3.sparse.kv_b_proj.weight": (64 * 512 // tp, 512),
                           "layers.3.sparse.o_proj.weight": (4096, 64 * 256 // tp),
                           **{f"layers.{i}.mlp.down_proj.weight": (4096, 12288 // tp) for i in range(3)},
                           # column-parallel gate / up: the rows of the rank's features (its K shard of down)
                           **{f"layers.{i}.mlp.{n}_proj.weight": (12288 // tp, 4096) for i in range(3) for n in ("gate", "up")},
                           # KDA: the rank's heads -- rows of q / k / v / f_b / g_b / b, taps, dt_bias, A_log; columns of o
                           **{f"layers.{i}.kda.{n}_proj.weight": (64 * 128 // tp, 4096) for i in range(3) for n in "qkv"},
                           **{f"layers.{i}.kda.{n}_b_proj.weight": (64 * 128 // tp, 128) for i in range(3) for n in "fg"},
                           **{f"layers.{i}.kda.b_proj.weight": (64 // tp, 4096) for i in range(3)},
                           **{f"layers.{i}.kda.o_proj.weight": (4096, 64 * 128 // tp) for i in range(3)},
                           **{f"layers.{i}.kda.{n}_conv1d.weight": (64 * 128 // tp, 4) for i in range(3) for n in "qkv"},
                           **{f"layers.{i}.kda.A_log": (64 // tp,) for i in range(3)},
                           **{f"layers.{i}.kda.dt_bias": (64 * 128 // tp,) for i in range(3)}}
        sparse, dense = model.layers[3].sparse, model.layers[0].mlp
        assert (sparse.o_proj.k_shards, dense.down_proj.k_shards, sparse.q_b_proj.k_shards, dense.gate_proj.k_shards) \
            == (tp, tp, 1, 1)
        assert model.layers[3].weights().attn.o_proj.shards == tp and model.layers[0].weights().ffn.down.shards == tp
        # the rank's slice: its heads' rows, its K shard's columns (contiguous, head-major)
        rank = tp - 1
        rows = torch.arange(64 * 256)[:, None].expand(-1, 3)
        got = slice_weight(model, "layers.3.sparse.q_b_proj.weight", rows, tp_size=tp, tp_rank=rank, side="trainer")
        assert got[:, 0].tolist() == list(range(rank * 64 * 256 // tp, (rank + 1) * 64 * 256 // tp))
        cols = torch.arange(64 * 256)[None, :].expand(2, -1)
        got = slice_weight(model, "layers.3.sparse.o_proj.weight", cols, tp_size=tp, tp_rank=rank, side="engine")
        assert got[0].tolist() == list(range(rank * 64 * 256 // tp, (rank + 1) * 64 * 256 // tp))
        # a KDA head vector and the dense gate rows: the rank's contiguous heads / features; whole again when gathered
        got = slice_weight(model, "layers.0.kda.A_log", torch.arange(64), tp_size=tp, tp_rank=rank, side="trainer")
        assert got.tolist() == list(range(rank * 64 // tp, (rank + 1) * 64 // tp))
        feats = torch.arange(12288)[:, None].expand(-1, 2)
        got = slice_weight(model, "layers.0.mlp.gate_proj.weight", feats, tp_size=tp, tp_rank=rank, side="engine")
        assert got[:, 0].tolist() == list(range(rank * 12288 // tp, (rank + 1) * 12288 // tp))
        from isoexec.compiler.realization.tp import global_shape
        for name, p in model.named_parameters():
            if not name.startswith("head."):
                assert global_shape(model, name, p, tp_size=tp, side="trainer", etp_size=tp) == tuple(full[name].shape), name


@pytest.mark.parametrize("ep,counts", [(4, [72] * 4), (5, [58, 58, 57, 58, 57]), (64, [5, 4] * 32)])
def test_an_ep_rank_holds_the_experts_of_the_kernel_lanes_map(ep, counts):
    from isoexec.models.glm5_3_flash import parallel
    from isoexec.ops.moe.glm_checkpoint_sm100.ep import contiguous_map
    emap = contiguous_map(288, ep)
    seen = []
    for rank in (0, 1, ep - 1) if ep > 5 else range(ep):
        model = SOURCE.build_meta(raw("slice_l4_config.json"))
        layer = model.layers[3]
        layer.deployment = _dep(engine=(1, 1), trainer=(1, ep, ep), gpus=ep)
        layer.apply_placement(_placement(ep=ep, ep_rank=rank, dp=ep), site="layers.3")
        held = layer.mlp.held_experts()
        assert held == tuple(e for e in emap.local_experts(rank) if e < 288) == parallel.owned_experts(288, ep, rank)
        assert len(held) == counts[rank] and list(held) == list(range(held[0], held[-1] + 1))
        assert layer.narrow_held(layer.placement, site="layers.3") == 0                       # idempotent
        names = {n for n, _ in layer.named_parameters() if ".experts." in n}
        assert names == {f"mlp.experts.{e}.{p}.{t}" for e in held for p in runtime.MLP_PROJ
                         for t in ("weight", *weight.OPERAND_SUFFIXES)}
        w = layer.weights().ffn
        assert w.ids == (*held, 288) and w.count == 288 and len(w.experts) == len(held) + 1
        assert set(w.trainable()) >= {f"experts.{held[0]}.gate_proj", "shared_experts.down_proj", "gate.weight"}
        # the router and the shared expert: summed over the EP group by the FP8 kernel package, reduced as expert tensors
        marked = {n for n, p in layer.named_parameters() if getattr(p, "ep_replicated", False)}
        assert marked == {"mlp.gate.weight", "mlp.gate.e_score_correction_bias",
                          *(f"mlp.shared_experts.{p}.{t}" for p in runtime.MLP_PROJ
                            for t in ("weight", *weight.OPERAND_SUFFIXES))}
        assert all(getattr(p, "allreduce", True) is False for n, p in layer.named_parameters() if n in marked)
        # ... in every backward (ep_moe_train): none is deferred to the finalizer's per-step EP sum
        from isoexec.ops.collectives import ep_step_sum
        assert not any(getattr(p, ep_step_sum.GROUP_ATTR, None) is not None for p in layer.parameters())
        seen += held
    if ep <= 5:
        assert seen == list(range(288))
    # a dense layer holds no expert: nothing to narrow
    dense = SOURCE.build_meta(raw("slice_l4_config.json")).layers[0]
    assert dense.narrow_held(_placement(ep=ep, ep_rank=0), site="layers.0") == 0


def test_a_bf16_checkpoint_defers_its_replicated_gradients_to_the_per_step_ep_sum():
    """Under a BF16 checkpoint the trainer's MoE is ``bf16_training`` (its backward honours the deferral): the
    router and the shared expert are registered for ``ep_step_sum`` over the layer's EP group."""
    from isoexec.ops.collectives import ep_step_sum
    config = raw("slice_l4_config.json")
    config.pop("quantization_config")
    model = SOURCE.build_meta(config)
    layer = model.layers[3]
    layer.deployment = _dep(engine=(1, 1), trainer=(1, 4, 4), gpus=4, projection="bf16_master")
    placement = _placement(ep=4, ep_rank=1, dp=4)
    layer.apply_placement(placement, site="layers.3")
    marked = {n for n, p in layer.named_parameters() if getattr(p, "ep_replicated", False)}
    registered = {n for n, p in layer.named_parameters() if getattr(p, ep_step_sum.GROUP_ATTR, None) is placement.ep.group}
    assert marked and registered == marked and "mlp.gate.weight" in registered


def test_the_ep_marks_survive_allocation_and_the_trainer_build_checks_them():
    """Placement marks the meta Parameters (the trainer binds, then allocates): the allocated router and shared
    expert keep ``allreduce = False``, ``ep_replicated`` and the per-step group, and ``verify_ep_marks`` (run by
    the trainer build after allocation) refuses a layer whose Parameters lost them."""
    import pytest
    from torch import nn

    from isoexec.compiler.realization.storage import allocate_tensors
    from isoexec.ops.collectives import ep_marks, ep_step_sum
    from isoexec.runtimes.megatron._binding import verify_ep_marks
    config = raw("slice_l4_config.json")
    config.pop("quantization_config")
    model = SOURCE.build_meta(config)
    layer = model.layers[3]
    layer.deployment = _dep(engine=(1, 1), trainer=(1, 4, 4), gpus=4, projection="bf16_master")
    placement = _placement(ep=4, ep_rank=1, dp=4)
    layer.apply_placement(placement, site="layers.3")
    for part in (layer.mlp.gate, layer.mlp.shared_experts):      # the experts stay meta (72 of them at EP 4)
        allocate_tensors(part, device=torch.device("cpu"))
    replicated = [*layer.mlp.gate.parameters(), *layer.mlp.shared_experts.parameters()]
    assert len(replicated) == 5 and not any(p.is_meta for p in replicated)   # router weight + bias, 3 shared
    assert all(p.allreduce is False and p.ep_replicated is True
               and getattr(p, ep_step_sum.GROUP_ATTR) is placement.ep.group for p in replicated)
    assert ep_marks.missing_marks(layer.mlp) == [] and verify_ep_marks(layer) == 1
    layer.mlp.gate.weight = nn.Parameter(torch.empty_like(layer.mlp.gate.weight), requires_grad=True)
    assert ep_marks.missing_marks(layer.mlp) == [
        "gate.weight.allreduce", "gate.weight.ep_replicated", f"gate.weight.{ep_step_sum.GROUP_ATTR}"]
    with pytest.raises(RuntimeError, match="lost their placement marks"):
        verify_ep_marks(layer)


def test_home_rows_of_the_ep_exchange():
    from isoexec.models.glm5_3_flash import parallel
    assert parallel.train_spans(10, 4) == [(0, 2), (2, 5), (5, 7), (7, 10)] and parallel.train_spans(2, 4)[0] == (0, 0)
    spans, count = parallel.engine_spans(10, 4)
    assert (spans, count) == ([(0, 3), (3, 6), (6, 9), (9, 10)], 3)
    spans, count = parallel.engine_spans(3, 8)                       # a decode step of three requests at EP 8
    assert count == 1 and spans == [(0, 1), (1, 2), (2, 3)] + [(3, 3)] * 5
    for tokens, world in ((1, 8), (17, 5), (512, 8), (8192, 4)):
        spans, count = parallel.engine_spans(tokens, world)
        assert spans[0][0] == 0 and spans[-1][1] == tokens and all(b - a <= count for a, b in spans)
        assert all(a[1] == b[0] for a, b in zip(spans, spans[1:])) and count * world >= tokens > (count - 1) * world
    assert parallel.tp_transport(Axis(1, 0, None)) is None and parallel.ep_transport(Axis(1, 0, None)) is None
    assert parallel.EpGroup.of(288, None) is None


def test_preflight_lays_out_each_side_from_its_own_placement():
    from isoexec.models.glm5_3_flash import preflight
    four, node8 = (gcfg.Deployment.load(DEPLOY / f"{n}.json") for n in ("slice_4gpu", "node8x8"))
    assert preflight.side_layout(four, "trainer", 4) == (4, [[0, 1], [2, 3]], [[0, 1, 2, 3]])
    assert preflight.side_layout(four, "engine", 4) == (4, [[0, 1, 2, 3]], [[0, 1, 2, 3]])  # EP = TP
    need, tp_groups, ep_groups = preflight.side_layout(node8, "trainer", 64)
    assert need == 64 and len(tp_groups) == 16 and tp_groups[1] == [4, 5, 6, 7] and ep_groups == [list(range(64))]
    need, tp_groups, ep_groups = preflight.side_layout(node8, "engine", 8)          # one engine: one node's cards
    assert need == 8 and tp_groups == [list(range(8))] and ep_groups == [list(range(8))]   # EP 8 = TP 8
    import dataclasses
    ep1 = dataclasses.replace(node8, engine=dataclasses.replace(node8.engine, ep=1))       # legal for a slice that fits
    assert preflight.side_layout(ep1, "engine", 8) == (8, [list(range(8))], [])
    assert preflight.side_layout(gcfg.Deployment(), "trainer", 1) == (1, [[0]], [])


def test_the_prebuilt_list_is_derived_from_the_declaration(tmp_path):
    """``prebuilt_sweep.signatures``: every kernel signature the hosted layers form at the engine's and the trainer's
    placement, with the largest row count of a launch on that side; preflight refuses a store whose sweep record
    lacks one, naming the first."""
    from isoexec.models.glm5_3_flash import preflight, prebuilt_sweep as ps
    geom = runtime.geometry_of(raw("slice_l4_config.json"))
    node8, four = (gcfg.Deployment.load(DEPLOY / f"{n}.json") for n in ("node8x8", "slice_4gpu"))
    assert ps.bounds(node8) == {"trainer": 8192, "engine": 8192, "decode_rows": 512}
    assert ps.bounds(four) == {"trainer": 8192, "engine": 512, "decode_rows": 16}       # the slice files declare 16 seats

    def rows(dep, kind, **match):
        return {tuple(sorted((k, v) for k, v in r.items() if k != "kind")): m
                for r, m in ((json.loads(key), m) for key, m in ps.signatures(geom, dep).items())
                if r["kind"] == kind and all(r.get(k) == v for k, v in match.items())}

    def one(dep, kind, **match):
        (got,) = rows(dep, kind, **match).values()
        return got
    # q_b row shards: engine tp 8 -> 2048 rows of the weight, trainer tp 4 -> 4096; four cards: 4096 / 8192
    assert one(node8, "glm_fp8_proj", n=2048, k=1536, inference=True) == 8192
    assert one(node8, "glm_fp8_proj", n=4096, k=1536, inference=False, dtype="bfloat16") == 8192
    assert one(four, "glm_fp8_proj", n=4096, k=1536, inference=True, dtype="bfloat16") == 512
    assert one(four, "glm_fp8_proj", n=8192, k=1536, inference=False) == 8192
    assert one(node8, "seg_leaf", n=4096, k=1024, leaves=1, out_dtype="float32", inference=True) == 8192
    assert one(node8, "seg_leaf", n=4096, k=2048, leaves=2, out_dtype="float32", inference=False) == 8192
    assert one(four, "seg_leaf", k=2048, leaves=2, inference=True) == 512
    assert one(gcfg.Deployment(), "seg_leaf", k=8192, leaves=8, out_dtype="bfloat16", inference=False) >= 256
    assert ps.grid({"kind": "seg_leaf", "leaves": 1}, 65) == [1, 17, 33, 49, 65]   # one leaf: on chip from 1 row
    assert ps.grid({"kind": "seg_leaf", "leaves": 2}, 31) == []                     # two leaves: from 32 rows
    assert ps.grid({"kind": "seg_leaf", "leaves": 2}, 65) == [32, 48, 64, 80]
    assert ps.grid({"kind": "seg_leaf", "leaves": 8}, 255) == []
    assert ps.grid({"kind": "seg_leaf", "leaves": 8}, 256) == [256]
    # the engine's packed KDA input projection: DeepGEMM from IN_ONCHIP_MIN_ROWS rows, engine side only
    assert list(rows(four, "seg_linear", inference=True).values()) == [512]
    assert not rows(four, "seg_linear", inference=False) and not rows(node8, "seg_linear", inference=False)
    assert ps.grid({"kind": "seg_linear"}, 31) == [] and ps.grid({"kind": "seg_linear"}, 48) == [32, 48]
    # K shards of o_proj / down at d_max / tp segments, FP32 roots; gate / up row shards
    assert one(node8, "glm_fp8_proj", n=4096, k=2048, segments=1, dtype="float32", inference=True) == 8192
    assert one(node8, "glm_fp8_proj", n=4096, k=4096, segments=2, dtype="float32", inference=False) == 8192
    assert one(node8, "glm_fp8_proj", n=4096, k=1536, segments=1, dtype="float32", inference=True) == 8192   # down, tp 8
    assert one(node8, "glm_fp8_proj", n=1536, k=4096, dtype="float32", inference=True) == 8192               # gate / up
    assert one(node8, "glm_fp8_proj", n=3072, k=4096, dtype="float32", inference=False) == 8192
    assert sorted(dict(r)["inter"] for r in rows(node8, "triton_swiglu")) == [1536, 3072]
    # held experts + the shared one: 36 + 1 on an engine rank at EP 8 (the shipped 8-node engine; all
    # 288 + 1 at EP 1 under TP); 5 + 1 and 4 + 1 on a trainer rank at EP 64; 72 + 1 on an engine rank and on a
    # trainer rank of the four-card file
    import dataclasses
    groups = lambda dep, kind, inference: sorted(dict(r)["groups"] for r in rows(dep, kind, inference=inference))
    ep1 = dataclasses.replace(node8, engine=dataclasses.replace(node8.engine, ep=1))
    assert groups(node8, "glm_fp8_moe", True) == [1, 37] and groups(ep1, "glm_fp8_moe", True) == [289]
    assert groups(node8, "glm_fp8_moe", False) == [5, 6]
    assert groups(node8, "glm_fp8_moe_bwd", False) == [5, 6] and groups(node8, "glm_fp8_moe_bwd", True) == []
    assert groups(four, "glm_fp8_moe", True) == [1, 73] and groups(four, "glm_fp8_moe", False) == [73]
    assert groups(gcfg.Deployment(), "glm_fp8_moe", False) == [289]
    # the grid: one launch per ceil(M / 16) class of a plain GEMM, one launch of a grouped kernel
    proj = {"kind": "glm_fp8_proj"}
    assert ps.grid(proj, 8192) == list(range(16, 8193, 16)) and ps.grid(proj, 513)[-1] == ps.covered(513) == 528
    assert ps.grid({"kind": "glm_fp8_moe"}, 1) == [1]
    # the record: a store without one lacks everything; preflight names the first missing signature
    need = ps.signatures(geom, node8)
    assert len(ps.missing(tmp_path, need)) == len(need)
    rep = preflight.Report()
    preflight.check_sweep(rep, tmp_path, geom, node8)
    assert rep.failed == ["PREBUILT_SWEEP_MISSING"]
    entries = {key: (ps.covered(m) if json.loads(key)["kind"] in ps.M_DEPENDENT else m) for key, m in need.items()}
    (tmp_path / ps.RECORD).write_text(json.dumps({"entries": entries}))
    assert len(ps.missing(tmp_path, need)) == len(need)  # old records do not identify the compiler inputs
    metadata = {"schema": 2, "grid": ps.GRID, "build": ps.build_identity()}
    (tmp_path / ps.RECORD).write_text(json.dumps({**metadata, "entries": entries}))
    rep = preflight.Report()
    preflight.check_sweep(rep, tmp_path, geom, node8)
    assert rep.failed == [] and ps.missing(tmp_path, ps.signatures(geom, four))       # another placement: other kernels
    short = dict(entries)
    first = sorted(k for k in short if json.loads(k)["kind"] == "glm_fp8_proj")[0]
    short[first] = 2400                                                             # swept, but not far enough
    (tmp_path / ps.RECORD).write_text(json.dumps({**metadata, "entries": short}))
    assert ps.missing(tmp_path, need) == [(first, 8192, 2400)]


def test_packed_rows_are_each_sequence_from_position_zero():
    from isoexec.schema import make_sequence_context
    cu = torch.tensor([0, 3, 4, 9], dtype=torch.int32)
    seq = make_sequence_context(torch.arange(9), cu, max_q=5, cu_seqlens_cpu=cu)
    packed = runtime.packed_rows(seq, 9, "cpu")
    assert packed.mask.tolist() == [[True] * 3 + [False] * 2, [True] + [False] * 4, [True] * 5]
    assert packed.cu.tolist() == [0, 3, 4, 9] and packed.gather(packed.scatter(torch.arange(9))).tolist() == list(range(9))
    with pytest.raises(ValueError):
        runtime.packed_rows(seq, 10, "cpu")


def test_the_target_batch_is_the_shared_declarations_and_moves_no_schedule():
    """One source for the target batch: the shared part of the deployment declaration (128). The FP8 kernel's
    declaration states it (not ``None``); the policy then has p, and with no shortest segment registered still gives
    G = 1: every projection schedule of the model keeps its segments (only the manifest hash, which covers the
    declaration, differs from the undeclared one); an engine and a trainer of one file state one digest."""
    from isoexec.ops.mm.glm_fp8_sm100 import deployment as lane

    assert lane.PRODUCTION.target_batch == gcfg.Deployment().target_batch == 128
    assert lane.PRODUCTION.declaration()["target_batch"] == 128 and lane.shared_target_batch() == 128
    assert gcfg.kernel_lane_deployment(gcfg.Deployment(target_batch=64)).target_batch == 64
    assert gcfg.kernel_lane_deployment(gcfg.Deployment(target_batch=None)).target_batch is None
    g = runtime.geometry_of(raw("config.json"))
    shapes = {"self_attn.q_a_proj": (g.q_lora_rank, g.hidden), "self_attn.q_b_proj": (g.heads * g.qk_nope_head_dim, g.q_lora_rank),
              "self_attn.kv_a_proj_with_mqa": (g.kv_lora_rank, g.hidden), "self_attn.o_proj": (g.hidden, g.heads * g.v_head_dim),
              "mlp.gate_proj": (g.intermediate_size, g.hidden), "mlp.up_proj": (g.intermediate_size, g.hidden),
              "mlp.down_proj": (g.hidden, g.intermediate_size),
              "mlp.experts.7.gate_proj": (g.moe_intermediate_size, g.hidden),
              "mlp.experts.7.down_proj": (g.hidden, g.moe_intermediate_size),
              "mlp.shared_experts.down_proj": (g.hidden, g.moe_intermediate_size)}
    undeclared = lane.PRODUCTION.with_target_batch(None)
    for name, (n, k) in shapes.items():
        for degree in (None, 4, 2, 1) if lane.is_divisible(lane.PRODUCTION, name) else (None,):
            a = lane.projection_schedule(undeclared, name, n, k, d_max=degree)
            b = lane.projection_schedule(lane.PRODUCTION, name, n, k, d_max=degree)
            assert (a.k, a.n, a.segment_length, a.max_tp) == (b.k, b.n, b.segment_length, b.max_tp), name
            assert a.manifest_hash != b.manifest_hash
    for name in ("node8x8", "slice_4gpu", "slice_1gpu"):
        d = gcfg.Deployment.load(DEPLOY / f"{name}.json")
        ident = gcfg.program_identity(g, d)
        assert ident["projection_schedule"]["declaration"]["target_batch"] == d.target_batch == 128
        assert ident["declared"]["target_batch"] == 128
        # an engine process and a trainer process read the same file: one function of the shared part
        assert gcfg.program_identity(g, gcfg.Deployment.load(DEPLOY / f"{name}.json"))["digest"] == ident["digest"]


def test_engine_dp_experts_across_hosts():
    from dataclasses import replace
    from isoexec.models.glm5_3_flash.preflight import capture_sizes, exchange_graph_estimate, side_layout

    local = gcfg.Deployment.load(DEPLOY / "node8x8.json")
    spanning = replace(local, engine=E8(count=1, per_node=1, tp=8, dp=8, ep=64))
    geom = gcfg.geometry(raw("config.json"))
    gcfg.admit(geom, spanning)
    assert gcfg.program_identity(geom, local) == gcfg.program_identity(geom, spanning)
    need, tp, ep = side_layout(spanning, "engine", 64)
    assert spanning.engine_hosts == 8 and need == 64
    assert tp == [list(range(i, i + 8)) for i in range(0, 64, 8)] and ep == [list(range(64))]
    estimate = exchange_graph_estimate(geom, spanning)
    bound = max(spanning.max_num_batched_tokens, max(capture_sizes(spanning.max_num_seqs)))
    assert estimate["largest_capacity"] == ((bound + 7) // 8) * geom.num_experts_per_tok
