"""An engine retains only the operands of its FP8 tensors. Inventory per side, the loader on a tiny
synthetic checkpoint (the engine registers and receives operands only; nothing is decoded for it), the weight
stream's contents, the trainer's requantization and the engine's receive, the byte-equality check "engine operands
== trainer operands after a sync" and the named refusal of every request to requantize on an engine.

No kernel of the forward runs here (CPU): requantization, the digests and the operand bookkeeping are host-capable;
the forward bits on these operands are the GPU tests' (``test_hosted_definition_gpu``, ``sync_check_gpu``)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch

from isoexec.compiler.realization.storage import allocate_tensors
from isoexec.compiler.realization.tp import shard_parameter_shapes
from isoexec.compiler.realization.weights import load_weights
from isoexec.compiler.source import ModelSource
from isoexec.models.glm5_3_flash import config as gcfg
from isoexec.models.glm5_3_flash import preflight, runtime, seams, weight
from isoexec.models.glm5_3_flash.model import Glm5NextForConditionalGeneration
from isoexec.schema import Axis, Placement
from isoexec.sync.weights import trainer_only

SOURCE = ModelSource("isoexec.models.glm5_3_flash")
FIXTURES = Path(__file__).parent / "fixtures"
ONE = Axis(1, 0, None)


def tiny_config() -> dict:
    """The slice's config shrunk to what a host holds: one KDA + dense row, one sparse + MoE row with 8 routed
    experts, hidden 256 (every FP8 projection still whole 128 x 128 blocks, an even number along K)."""
    raw = copy.deepcopy(json.loads((FIXTURES / "slice_l4_config.json").read_text()))
    t = raw["text_config"]
    t.update(hidden_size=256, intermediate_size=2048, moe_intermediate_size=256, n_routed_experts=8, q_lora_rank=256,
             vocab_size=512, num_hidden_layers=2, layer_types=[gcfg.LAYER_KDA, gcfg.LAYER_SPARSE],
             mlp_layer_types=["dense", "sparse"])
    return raw


def placement(side, tp=1, ep=1, rank=0):
    group = object()
    return Placement(tp=Axis(tp, rank, group) if tp > 1 else ONE, ep=Axis(ep, rank, group) if ep > 1 else ONE, dp=ONE,
                     pp=ONE, etp=(Axis(tp, rank, group) if tp > 1 else ONE) if ep == 1 else ONE, cp=ONE, side=side,
                     leaves=8)


def meta(side, dep=None, tp=1, ep=1, rank=0):
    """The architecture class on meta, taken through the runtimes' steps before allocation: ``narrow_held`` (what
    the side does not hold is removed; the names are the loader's and the stream's ``remote`` set), the sharder,
    ``apply_placement``. Returns ``(model, removed names)``."""
    dep = dep or gcfg.Deployment(nodes=1, gpus_per_node=max(tp, 1),
                                 engine=gcfg.EnginePlacement(tp=tp, ep=ep) if side == "engine" else gcfg.EnginePlacement(),
                                 trainer=gcfg.TrainerPlacement(tp=tp, ep=ep, dp=1) if side == "trainer" else gcfg.TrainerPlacement(tp=1, ep=1, dp=max(tp, 1)))
    m = Glm5NextForConditionalGeneration(SOURCE.build_config(tiny_config()), device="meta", deployment=dep)
    place = placement(side, tp, ep, rank)
    before = {n for n, _ in m.named_parameters()}
    for i, layer in enumerate(m.layers):
        layer.narrow_held(place, site=f"layers.{i}")
    removed = before - {n for n, _ in m.named_parameters()}
    shard_parameter_shapes(m, tp_size=tp, side=side, etp_size=tp if ep == 1 else 1)
    for site, member in (("embed", m.embed), *((f"layers.{i}", layer) for i, layer in enumerate(m.layers)),
                         ("norm", m.norm)):
        member.apply_placement(place, site=site)
    return m, removed


def synthetic_checkpoint(seed=0) -> dict:
    """A released-format checkpoint of the tiny model: E4M3 codes + FP32 block multipliers for every FP8
    projection, BF16 ``[C, 1, K]`` convolution taps, every other tensor in its registered dtype."""
    g = torch.Generator().manual_seed(seed)
    m, _ = meta("trainer")
    geom, out = m.geom, {}
    for name, p in m.named_parameters():
        stem, _, leaf = name.rpartition(".")
        if leaf in weight.OPERAND_SUFFIXES:
            continue
        if name == "embed.weight":
            key = "model.language_model.embed_tokens.weight"
        elif name == "norm.weight":
            key = "model.language_model.norm.weight"
        elif name == "head.weight":
            key = "lm_head.weight"
        else:
            _, row, tail = name.split(".", 2)
            holder, _, rest = tail.partition(".")
            tail = f"self_attn.{rest}" if holder in ("kda", "sparse") else tail
            key = f"model.language_model.layers.{geom.checkpoint_layer(int(row))}.{tail}"
        holder_module = m.get_submodule(stem) if stem else m
        if isinstance(holder_module, runtime.Proj) and holder_module.fp8:
            n, k = p.shape
            out[key] = (torch.randn(n, k, generator=g) * 0.6).to(torch.float8_e4m3fn)
            out[key + "_scale_inv"] = torch.rand(n // 128, k // 128, generator=g) * 0.05 + 0.01
        elif "_conv1d" in name:
            out[key] = torch.randn(p.shape[0], 1, p.shape[1], generator=g).to(torch.bfloat16)
        else:
            out[key] = (torch.randn(p.shape, generator=g) * 0.05).to(p.dtype)
    return out


def loaded(side, ckpt, **kw):
    m, removed = meta(side, **kw)
    allocate_tensors(m, device=torch.device("cpu"))
    names = load_weights(m, iter(ckpt.items()), source=SOURCE, hf_config=m.config, remote=removed)
    return m, removed, names


def fp8_projections(m):
    return {name: proj for i, layer in enumerate(m.layers) for name, proj in
            ((f"layers.{i}.{n}", p) for n, p in layer.fp8_projections())}


@pytest.fixture(scope="module")
def ckpt():
    return synthetic_checkpoint()


@pytest.fixture(scope="module")
def sides(ckpt):
    trainer, _, _ = loaded("trainer", ckpt)
    engine, removed, names = loaded("engine", ckpt)
    return trainer, engine, removed, names


# ----------------------------------------------------------------------------------------------- inventory
@pytest.mark.parametrize("tp,ep", [(1, 1), (2, 1), (2, 2), (8, 8)])
def test_an_engine_registers_operands_only(tp, ep):
    """Engine: no ``weight`` Parameter of any FP8 projection, its ``codes`` / ``exponents`` registered, sharded as
    the master would be; the names removed before allocation are exactly the FP8 masters (and, under EP, the
    experts of other ranks) -- what the loader and the weight stream skip. Trainer: every master."""
    engine, removed = meta("engine", tp=tp, ep=ep, rank=tp - 1)
    trainer, _ = meta("trainer", tp=tp, ep=ep, rank=tp - 1)
    held = fp8_projections(engine)
    assert held and all(p.master is None and "weight" not in p._parameters for p in held.values())
    assert all(set(p._parameters) == {"codes", "exponents"} for p in held.values())
    assert sum(layer.fp8_masters() for layer in engine.layers) == 0
    assert sum(layer.fp8_masters() for layer in trainer.layers) == len(fp8_projections(trainer)) == len(held)
    masters = {f"{name}.weight" for name in held}
    assert masters <= removed and all(".mlp.experts." in n for n in removed - masters)
    assert (len(removed - masters) > 0) == (ep > 1)
    for name, p in held.items():                       # the operand of a shard is sharded like the trainer's master
        n, k = fp8_projections(trainer)[name].weight.shape
        assert tuple(p.codes.shape) == (n, k // 2) and tuple(p.exponents.shape) == (n // 128, k // 256), name
        assert p.k_shards == fp8_projections(trainer)[name].k_shards
    # the body's weights: FP8 tensors without a master, everything else as before
    w = engine.layers[1].weights()
    assert w.attn.o_proj.master is None and w.attn.o_proj.shards == tp and w.attn.o_proj.shape[1] == 64 * 256 // tp
    assert all(p.master is None for e in w.ffn.experts for p in (e.gate, e.up, e.down))
    assert w.ffn.trainable().keys() == {"gate.weight"} and "o_proj" not in w.attn.trainable()
    assert engine.layers[0].weights().ffn.trainable() == {}


def test_an_engine_under_the_bf16_master_binding_keeps_its_masters():
    dep = gcfg.Deployment(projection="bf16_master")
    engine, removed = meta("engine", dep=dep)
    assert not removed and all(p.master is not None for p in fp8_projections(engine).values())


def test_the_stream_carries_operands_and_no_fp8_master(sides):
    """What ``sync/weight_source`` streams (every registered tensor but the roles a holder names in
    ``trainer_only_roles``) is exactly what an engine registers: operands, never an FP8 master."""
    trainer, engine, removed, _ = sides
    stream = {n for n, _ in trainer.named_parameters() if not trainer_only(trainer, n)}
    skipped = {n for n, _ in trainer.named_parameters()} - stream
    assert stream == {n for n, _ in engine.named_parameters()}
    assert skipped == removed == {f"{name}.weight" for name in fp8_projections(trainer)}
    assert not any(trainer_only(engine, n) for n, _ in engine.named_parameters())


def test_narrowing_is_asked_at_ep_1(sides):
    """The engine runtime removes what a side does not hold BEFORE allocation at every EP degree: the layer
    declares ``NARROW_ALWAYS`` (``runtimes/vllm/_binding.narrow_held_experts``)."""
    import inspect

    from isoexec.runtimes.vllm import _binding

    assert runtime.GlmLayer.NARROW_ALWAYS is True
    assert "NARROW_ALWAYS" in inspect.getsource(_binding.narrow_held_experts)
    trainer, _, _, _ = sides
    assert trainer.layers[1].narrow_held(placement("trainer"), site="layers.1") == 0      # a trainer loses nothing
    m, _ = meta("engine")
    assert m.layers[1].narrow_held(placement("engine"), site="layers.1") == 0             # idempotent


# -------------------------------------------------------------------------------------------------- loader
def test_the_loader_gives_an_engine_the_released_operands_and_decodes_nothing_for_it(ckpt, sides, monkeypatch):
    trainer, engine, removed, names = sides
    assert {n for n, _ in engine.named_parameters()} <= names and not (names & removed)
    compared = 0
    for name, proj in fp8_projections(engine).items():
        mine = fp8_projections(trainer)[name]
        for role in weight.OPERAND_SUFFIXES:
            a, b = runtime.raw_bytes(getattr(proj, role)), runtime.raw_bytes(getattr(mine, role))
            assert torch.equal(a, b), (name, role)
            compared += a.numel()
    # ... which are ``requantize`` of the checkpoint's own codes (the released weight), read from the files again
    from isoexec.ops.mm.glm_fp8_sm100 import ue8m0

    key = "model.language_model.layers.1.mlp.experts.3.down_proj.weight"
    released = ue8m0.requantize(ckpt[key], ckpt[key + "_scale_inv"])
    proj = engine.layers[1].mlp.experts["3"].down_proj
    assert torch.equal(runtime.raw_bytes(proj.codes), released.codes.view(torch.uint8))
    assert torch.equal(runtime.raw_bytes(proj.exponents), released.exponents)
    assert compared > 3_000_000
    # the engine's load never decodes a master
    calls = []
    real = seams.ProjWeight.from_checkpoint
    monkeypatch.setattr(seams.ProjWeight, "from_checkpoint", staticmethod(lambda *a, **k: calls.append(1) or real(*a, **k)))
    loaded("engine", ckpt)
    assert calls == []
    loaded("trainer", ckpt)
    assert len(calls) == len(fp8_projections(trainer))


def test_bytes_per_fp8_parameter_per_side(sides):
    """Count physical storage once, including the raw engine parameters aliased by the kernel operands."""
    trainer, engine, _, _ = sides
    for m, side in ((trainer, "trainer"), (engine, "engine")):
        projections = fp8_projections(m).values()
        params = sum(2 * p.codes.numel() for p in projections)
        tensors = [t for p in projections for t in p.parameters()]
        for layer in m.layers:
            body = layer.body()
            tensors.extend(body.p.operand_tensors(body.projection_weights()).values())
        storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}
        per = sum(storages.values()) / params
        want = preflight.fp8_bytes_per_parameter(side)
        assert abs(per - want) < 0.02 and int(per + 0.5) == preflight.FP8_BYTES[side, "fp8_checkpoint"], (side, per, want)
    assert preflight.FP8_BYTES["engine", "fp8_checkpoint"] == 1 and preflight.FP8_BYTES["trainer", "fp8_checkpoint"] == 4


# ---------------------------------------------------------------------- sync: trainer derives, engine receives
def _stream(trainer, engine):
    """One weight update: every streamed tensor copied into the engine's Parameter of the same name."""
    sent = 0
    with torch.no_grad():
        for name, p in trainer.named_parameters():
            if trainer_only(trainer, name):
                continue
            engine.get_parameter(name).copy_(p)
            sent += 1
    return sent


def test_checkpoint_reload_preserves_engine_packed_addresses_and_refreshes_scales(ckpt):
    from isoexec.ops.mm.glm_fp8_sm100.ue8m0 import pack_weight_scales

    engine, _, _ = loaded("engine", ckpt)
    layer = engine.layers[1]
    layer.prepare_engine_execution()
    body = layer.body()
    packed = body.p.packed(body.w.ffn)
    addresses = [t.data_ptr() for t in (packed.gate_up.codes, packed.gate_up.exponents, packed.gate_up.scales)]
    for i, expert in enumerate(body.w.ffn.experts):
        for projection, (codes, exponents) in zip((expert.gate, expert.up, expert.down),
                                                  body.p._expert_slices(packed, i, expert.gate.shape[0])):
            assert projection.operand[0].data_ptr() == codes.data_ptr()
            assert projection.operand[1].data_ptr() == exponents.data_ptr()
    with torch.no_grad():
        runtime.raw_bytes(layer.mlp.experts["0"].gate_proj.exponents)[0, 0] ^= 1
    layer.prepare_engine_execution()
    assert packed is body.p.packed(body.w.ffn)
    assert addresses == [t.data_ptr() for t in (packed.gate_up.codes, packed.gate_up.exponents, packed.gate_up.scales)]
    assert torch.equal(packed.gate_up.scales, pack_weight_scales(packed.gate_up.exponents))


def test_after_a_sync_the_engines_operands_are_the_trainers_byte_for_byte(ckpt):
    """An optimizer step on the trainer (five masters change), its refresh (requantizes exactly those), the stream
    (operands, no master), the engine's refresh (receives, requantizes nothing): ``compare_operands`` finds every
    operand byte equal; an engine operand that differs is found and named."""
    trainer, _, _ = loaded("trainer", ckpt)
    engine, _, _ = loaded("engine", ckpt)
    for m in (trainer, engine):
        for layer in m.layers:
            layer.body()
    start = runtime.compare_operands(trainer.layers, engine.layers)
    assert start["differ"] == 0 and start["bytes"] > 6_000_000 and start["engine_masters"] == 0
    assert start["only_trainer"] == start["only_engine"] == 0
    before = {name: t.clone() for layer in engine.layers for name, t in layer.operand_bytes().items()}
    stepped = ["layers.0.mlp.gate_proj", "layers.1.sparse.o_proj", "layers.1.mlp.experts.2.up_proj",
               "layers.1.mlp.experts.5.down_proj", "layers.1.mlp.shared_experts.gate_proj"]
    with torch.no_grad():
        for name in stepped:
            trainer.get_parameter(f"{name}.weight").mul_(1.0 + 2.0 ** -3)
    assert trainer.refresh_derived_weights() > 0
    stats = [layer.body().p.last_refresh for layer in trainer.layers]
    assert sum(s["requantized"] for s in stats) == len(stepped) and all(s["received"] == 0 for s in stats)
    stale = runtime.compare_operands(trainer.layers, engine.layers)
    assert stale["differ"] > 0                                         # the engine still runs the old bytes
    sent = _stream(trainer, engine)
    assert sent == len(list(engine.named_parameters()))
    assert any(layer.stale_derived_weights() for layer in engine.layers)   # written, not yet refreshed
    assert engine.refresh_derived_weights() > 0
    assert not any(layer.stale_derived_weights() for layer in engine.layers)
    got = [layer.body().p.last_refresh for layer in engine.layers]
    assert sum(s["requantized"] for s in got) == 0 and sum(s["received"] for s in got) == len(fp8_projections(engine))
    after = runtime.compare_operands(trainer.layers, engine.layers)
    assert after["differ"] == 0 and after["first"] is None and after["bytes"] == start["bytes"], after
    # the update moved the engine's operands of the stepped tensors (and only codes of those)
    moved = {name for layer in engine.layers for name, t in layer.operand_bytes().items() if not torch.equal(t, before[name])}
    assert moved and all(any(tag in name for tag in ("mlp.gate_proj", "self_attn.o_proj", "experts.2.", "experts.5.",
                                                    "shared_experts.")) for name in moved), sorted(moved)[:6]
    # the stepped tensors run requantize_master of the trainer's master on BOTH sides
    from isoexec.ops.mm.glm_fp8_sm100 import ue8m0

    want = ue8m0.requantize_master(trainer.get_parameter("layers.1.sparse.o_proj.weight").detach())
    held = engine.layers[1].body().p.operand(engine.layers[1].body().w.attn.o_proj)
    assert torch.equal(held.codes.view(torch.uint8), want.codes.view(torch.uint8)) and torch.equal(held.exponents, want.exponents)
    # the check finds a difference and names the tensor: one registered byte of the engine flipped, refreshed
    with torch.no_grad():
        runtime.raw_bytes(engine.layers[1].mlp.experts["6"].gate_proj.codes)[3, 5] ^= 1
    engine.refresh_derived_weights()
    bad = runtime.compare_operands(trainer.layers, engine.layers)
    assert bad["differ"] == 1 and "experts.6.gate_up.codes" in bad["first"], bad


# ------------------------------------------------------------------------------------------------ refusal
def test_an_engine_asked_to_requantize_refuses_by_name(ckpt):
    engine, _, _ = loaded("engine", ckpt)
    bodies = [layer.body() for layer in engine.layers]                   # adopt(digest=False): fine
    for body in bodies:
        with pytest.raises(seams.EngineRequantizeRefused, match="GLM_ENGINE_REQUANTIZE"):
            body.refresh(derive=True)                                   # requantize_master on an engine
        with pytest.raises(seams.EngineRequantizeRefused, match="GLM_ENGINE_REQUANTIZE"):
            body.adopt(digest=True, renew=True)                         # a deriving side's baseline
    sparse, moe, dense = bodies[1].w.attn, bodies[1].w.ffn, bodies[0].w.ffn
    p = bodies[1].p
    x = torch.zeros(2, 256, dtype=torch.bfloat16, requires_grad=True)
    for call in (lambda: p.linear(x, sparse.q_a_proj), lambda: p.mlp(x, dense), lambda: p.moe(x, moe)):
        with pytest.raises(seams.EngineRequantizeRefused, match="GLM_ENGINE_REQUANTIZE") as err:
            call()                                                      # autograd through a master it does not hold
        assert err.value.code == "GLM_ENGINE_REQUANTIZE" and "autograd" in str(err.value)
    # a weight without a master and without an operand cannot even be stated
    with pytest.raises(ValueError):
        seams.ProjWeight(None, name="x", fp8=True)
    with pytest.raises(ValueError):
        seams.ProjWeight(None, name="x", fp8=False, operand=(torch.zeros(1), torch.zeros(1)))
    # the engine's own refresh (receive) stays admitted and requantizes nothing
    assert engine.refresh_derived_weights() > 0
    assert sum(b.p.last_refresh["requantized"] for b in bodies) == 0
    # the bf16_master binding runs masters: refused on a weight without one
    with pytest.raises(seams.EngineRequantizeRefused):
        seams.Bf16MasterProjections().linear(x.detach(), sparse.q_a_proj)


# --------------------------------------------------------------------------------- the run's digest check
def test_the_operand_digest_lines_state_the_masters_held_and_the_check_reads_them(ckpt, monkeypatch, capsys, tmp_path):
    """``ISOEXEC_GLM53_OPERAND_DIGEST=1``: trainer and engine print the same digest per layer when their operand
    bytes are equal, the engine's lines say ``masters=0``; ``examples/check_glm53_operands.py`` passes on such a
    log and fails when an engine line states masters or another digest."""
    import importlib.util

    monkeypatch.setenv(runtime.OPERAND_DIGEST_ENV, "1")
    trainer, _, _ = loaded("trainer", ckpt)
    engine, _, _ = loaded("engine", ckpt)
    for layer in trainer.layers:
        layer.body()
    with torch.no_grad():
        trainer.get_parameter("layers.1.mlp.experts.2.up_proj.weight").mul_(1.25)
    trainer.refresh_derived_weights()
    for layer in engine.layers:
        layer.body()                                                    # the engine's load: the released codes
    _stream(trainer, engine)
    engine.refresh_derived_weights()
    log = capsys.readouterr().out
    lines = [line for line in log.splitlines() if line.startswith("[GLM53-OPERANDS]")]
    assert len(lines) == 8 and all("masters=0" in line for line in lines if "side=engine" in line)
    assert all("masters=0" not in line for line in lines if "side=trainer" in line)
    spec = importlib.util.spec_from_file_location("check_glm53_operands",
                                                  Path(__file__).parents[4] / "examples" / "check_glm53_operands.py")
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    # the engine loaded BEFORE the trainer's step in a real run; here its load lines come after the trainer's
    # refresh, so only the refresh lines are checked: order the log as a run does
    ordered = [line for line in lines if "side=trainer" in line and "event=load" in line] \
        + [line for line in lines if "side=engine" in line and "event=load" in line and "layer=0" in line] \
        + [line for line in lines if "side=trainer" in line and "event=refresh" in line] \
        + [line for line in lines if "side=engine" in line and "event=refresh" in line]
    good = tmp_path / "good.log"
    good.write_text("\n".join(ordered) + "\n")
    assert check.main(str(good)) == 0
    bad = tmp_path / "masters.log"
    bad.write_text("\n".join(line.replace("masters=0", "masters=3") if "side=engine" in line else line
                             for line in ordered) + "\n")
    assert check.main(str(bad)) == 1
    other = tmp_path / "digest.log"
    other.write_text("\n".join(line.replace("digest=", "digest=0") if "side=engine" in line and "event=refresh" in line
                               else line for line in ordered) + "\n")
    assert check.main(str(other)) == 1


@pytest.mark.parametrize("corruption", [None, "byte", "missing rank", "engine master"])
def test_operand_audit_compares_the_same_bytes_across_tp_and_ep(tmp_path, monkeypatch, capsys, corruption):
    import importlib.util
    from types import SimpleNamespace

    from isoexec.schema.params import col, row

    script = Path(__file__).parents[4] / "examples/check_glm53_operands.py"
    spec = importlib.util.spec_from_file_location("check_glm53_shards", script)
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    monkeypatch.setenv(runtime.OPERAND_DIGEST_ENV, "1")
    prefix = "model.language_model.layers.0"
    grid = torch.arange(128, dtype=torch.uint8).view(16, 8)
    deployment = SimpleNamespace(trainer=SimpleNamespace(tp=2, ep=2), engine=SimpleNamespace(tp=4, ep=4))
    for side, updates in (("trainer", 2), ("engine", 3)):
        size = getattr(deployment, side).tp
        for count in range(updates):
            # The first engine refresh receives the checkpoint, before the first optimizer step.
            version = count if side == "trainer" else max(0, count - 1)
            for rank in range(size):
                last = side == "engine" and rank == size - 1 and count == updates - 1
                if last and corruption == "missing rank":
                    continue
                tensors = {}
                axes = {"sparse.q_b_proj": col(), "mlp.down_proj": row()}
                for path, axis in axes.items():
                    name = path.replace("sparse.", "self_attn.")
                    tensors[f"{prefix}.{name}.codes"] = (grid + version).chunk(size, dim=axis.dim)[rank]
                for expert in range(9):
                    if expert * size // 9 == rank:
                        tensors[f"{prefix}.mlp.experts.{expert}.gate_up.codes"] = grid + expert + version
                tensors[f"{prefix}.mlp.shared_experts.down.codes"] = grid + version
                if last and corruption == "byte":
                    tensors[f"{prefix}.mlp.down_proj.codes"][0, 0] ^= 1
                place = SimpleNamespace(size=size, rank=rank)
                layer = SimpleNamespace(deployment=deployment, geom=SimpleNamespace(n_routed_experts=9, layers=[0]),
                                        placement=SimpleNamespace(side=side, tp=place, ep=place), index=0,
                                        _refreshes=count, _body=(SimpleNamespace(p=SimpleNamespace(operand_tensors=True)),),
                                        checkpoint_prefix=lambda: prefix, operand_bytes=lambda: tensors,
                                        fp8_masters=lambda: int(side == "trainer" or last and corruption == "engine master"),
                                        get_submodule=lambda path: SimpleNamespace(tensor_axes=lambda: {"codes": axes[path]}))
                layer._audit_shards = lambda: runtime.GlmLayer._audit_shards(layer)
                runtime.GlmLayer.report_operands(layer, "load" if count == 0 else "refresh")

    log = tmp_path / "operands.log"
    log.write_text("\n".join(reversed(capsys.readouterr().out.splitlines())))
    assert checker.main(str(log)) == int(corruption is not None)


def test_bf16_engine_allocates_only_held_experts_in_the_execution_banks():
    from isoexec.ops.moe.shared.packing import alias_slices

    raw = tiny_config()
    for cfg in (raw, raw["text_config"]):
        cfg.pop("quantization_config", None)
    geom = gcfg.geometry(raw)
    assert not geom.checkpoint_fp8
    d = gcfg.deployment_from_env(geom)
    layer = runtime.GlmLayer(geom, d, 1)
    layer.mlp.narrow({2, 3})
    assert runtime.GlmLayer(geom, d, 0).engine_parameter_banks() == ()
    assert layer.engine_parameter_banks(overlapping_microbatches=True) == ((layer.sparse.q_a_proj.weight, layer.sparse.kv_a_proj_with_mqa.weight),)
    before = tuple(tuple(p.shape for p in bank) for bank in layer.engine_parameter_banks())
    allocate_tensors(layer, device=torch.device("cpu"), parameter_banks=layer.engine_parameter_banks())
    qkv, gate_up, down = layer.engine_parameter_banks()
    assert tuple(tuple(p.shape for p in bank) for bank in (qkv, gate_up, down)) == before
    w = layer.mlp.weights("mlp")
    assert tuple(w.ids) == (2, 3, 8)
    assert all(p is value for p, value in zip(gate_up, (v.master for e in w.experts for v in (e.gate, e.up))))
    assert all(p is e.down.master for p, e in zip(down, w.experts))
    hidden, intermediate = geom.hidden, geom.moe_intermediate_size
    assert alias_slices(gate_up, (3, 2 * intermediate, hidden)) is not None
    assert alias_slices(down, (3, hidden, intermediate)) is not None


def test_bound_bf16_replicated_pair_restores_replaced_parameters_and_reordered_views():
    from types import SimpleNamespace
    from isoexec.models.glm5_3_flash.bf16 import Bf16CheckpointProjections
    from isoexec.models.glm5_3_flash.seams import ProjWeight
    from isoexec.models.glm5_3_flash.runtime import GlmLayer

    provider = Bf16CheckpointProjections(None, 8, 128)
    bank = torch.empty((1024, 4096), dtype=torch.bfloat16)
    low, high = bank.chunk(2)
    left, right = torch.nn.Parameter(low.fill_(2)), torch.nn.Parameter(high.fill_(3))
    pair = provider.bind_replicated_pair(ProjWeight(left), ProjWeight(right))
    assert pair is not None
    capture_pointer = pair.weight.data_ptr()
    # The original CUDA graphs refer to these views. Publishing an update must retain both addresses.
    sparse = SimpleNamespace(q_a_proj=SimpleNamespace(weight=torch.nn.Parameter(high)),
                             kv_a_proj_with_mqa=SimpleNamespace(weight=torch.nn.Parameter(low)))
    block = SimpleNamespace(attn=SimpleNamespace(qkv_a=pair), p=provider, refresh=lambda *, derive: 0)
    layer = SimpleNamespace(_body=(block,None), placement=SimpleNamespace(side="engine"),
                            sparse=sparse, report_operands=lambda event: None)
    GlmLayer.refresh_derived_weights(layer)
    assert low.eq(3).all() and high.eq(2).all()
    assert sparse.q_a_proj.weight.data_ptr() == low.data_ptr()
    assert sparse.kv_a_proj_with_mqa.weight.data_ptr() == high.data_ptr()
    # A replacement object in distinct storage and later ordinary in-place updates are both visible.
    sparse.q_a_proj.weight = torch.nn.Parameter(torch.full_like(low, 4))
    GlmLayer.refresh_derived_weights(layer)
    assert pair.weight.data_ptr() == capture_pointer and low.eq(4).all() and high.eq(2).all()
    with torch.no_grad():
        sparse.kv_a_proj_with_mqa.weight.add_(5)
    assert high.eq(7).all()
    assert pair.refresh(sparse.q_a_proj.weight,sparse.kv_a_proj_with_mqa.weight) == 0
