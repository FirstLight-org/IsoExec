"""The low-bit recipe's trainer wiring (CPU): a trainable BF16 master beside every FP8 / FP4 projection but the frozen
indexer's, on its codes' shard axis with their marks; after the load each master is the exact decode of its codes and
the requantization operands are adopted, so a step's changed master is re-encoded in place by native's export rule while
an unchanged one keeps the release's bytes; the trainer's MoE seam is the straight-through trainer, whose expert operand
is a zero-copy gradient sink."""
import pytest
import torch

from isoexec.models.deepseek_v4_1_flash import config as C
from isoexec.models.deepseek_v4_1_flash.tests.test_deepseek_v4_1_flash_cpu import placement
from isoexec.models.deepseek_v4_1_flash.tests.test_lowbit_recipe_cpu import SOURCE, raw


def _trainer(tp=1, rank=0, ep=1, ep_rank=0, side="trainer"):
    """The low-bit debug model placed as Megatron places it: TP-local meta shapes first, then the rows' placement."""
    from isoexec.compiler.realization.tp import shard_parameter_shapes
    model = SOURCE.build_meta(raw("debug_config.json", C.LOWBIT_RECIPE))
    shard_parameter_shapes(model, tp_size=tp, side=side, etp_size=1 if ep > 1 else tp)
    p = placement(tp, rank, ep, ep_rank, side)
    for i, block in enumerate(model.layers()):
        block.apply_placement(p, site=f"layers.{i}")
    model.decoder.entry.apply_placement(p, site="decoder.entry")
    return model


def _encoded(model):
    from isoexec.models.deepseek_v4_1_flash.holders import Proj
    return [(name, m) for name, m in model.named_modules() if isinstance(m, Proj) and m.storage != "bf16"]


@pytest.mark.parametrize("tp,ep", [(1, 1), (4, 4), (1, 4)])
def test_trainer_holds_a_master_beside_each_trained_encoding(tp, ep):
    from isoexec.ops.collectives import ep_step_sum
    model = _trainer(tp, 1 % tp, ep, 1 % ep)
    masters = 0
    for name, m in _encoded(model):
        if ".indexer." in f".{name}.":                   # the frozen selector keeps its codes alone
            assert m._parameters.get("master") is None, name
            continue
        w = m.weight
        assert tuple(m.master.shape) == (w.shape[0], w.shape[1] * (2 if m.storage == "fp4" else 1)), name
        assert m.master.dtype == torch.bfloat16 and m.master.requires_grad, name
        assert not w.requires_grad and not m.scale.requires_grad, name
        assert m.tensor_axes()["master"] == m.tensor_axes()["weight"], name
        assert m.tensor_plan_metadata()["master"] == m.tensor_plan_metadata()["weight"], name
        assert m.trainer_only_roles == ("master",)
        masters += 1
    assert masters
    if ep > 1:          # the shared expert's masters are summed over the EP group once per step, as the router
        shared = model.layers()[0].ffn.shared_experts
        assert all(getattr(p.master, ep_step_sum.GROUP_ATTR, None) is not None for p in (shared.w1, shared.w3, shared.w2))
    engine = _trainer(tp, 1 % tp, ep, 1 % ep, side="engine")
    assert not any(m._parameters.get("master") is not None for _, m in _encoded(engine))
    assert all(m.trainer_only_roles == () for _, m in _encoded(engine))
    assert all(b.weight_operands() is None for b in (*engine.layers(), engine.decoder.entry))


def _fill(module, seed=0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, t in module.named_parameters():
            if t.dtype == torch.float8_e8m0fnu:
                t.view(torch.uint8).copy_(torch.randint(118, 127, t.shape, generator=g, dtype=torch.uint8))
            elif t.dtype == torch.float8_e4m3fn:
                t.copy_((torch.randn(t.shape, generator=g) * 3).to(torch.float8_e4m3fn))
            elif t.dtype == torch.int8:
                t.copy_(torch.randint(-128, 128, t.shape, generator=g, dtype=torch.int8))


def test_masters_are_the_decode_and_refresh_reencodes_changed_ones():
    from isoexec.compiler.realization.storage import allocate_tensors
    from isoexec.core.checkpoint_quant import decode_checkpoint_weight
    from isoexec.models.deepseek_v4_1_flash import training
    from isoexec.models.deepseek_v4_1_flash.model import DeepseekV41ForCausalLM
    from isoexec.ops.quant.deepseek_v41_native import requant
    model = _trainer(4, 1, 4, 1)
    blk = model.layers()[2]
    allocate_tensors(blk, device=torch.device("cpu"))
    _fill(blk)
    loaded = {name: (m.weight.detach().clone(), m.scale.detach().clone()) for name, m in _encoded(blk)}
    names = DeepseekV41ForCausalLM.derive_trainer_parameters(blk)
    assert "attn.wq_a.master" in names and "ffn.shared_experts.w2.master" in names
    assert not any(".indexer." in n for n in names)
    held = {}
    for name, m in _encoded(blk):
        if m._parameters.get("master") is None:
            continue
        w, s = loaded[name]
        storage = "deepseek_fp4" if m.storage == "fp4" else "deepseek_fp8"
        want = decode_checkpoint_weight(w, s, storage).to(torch.bfloat16)
        assert torch.equal(m.master.view(torch.int16), want.view(torch.int16)), name
        # the routed experts' FP4 codes are freed at the load and derived on use: the loaded bytes
        assert m.derives_codes == (m.storage in training.DERIVED_STORAGES), name
        assert m.weight.numel() == 0 if m.derives_codes else m.weight.shape == w.shape
        assert torch.equal(m.codes().view(torch.uint8), w.view(torch.uint8)), name
        assert torch.equal(m.values().view(torch.int16), want.view(torch.int16)), name
        held[name] = (m, w, s)
    assert any(m.derives_codes for m, _, _ in held.values())
    assert training.refresh_codes(blk) == 0                             # adopted: the release's bytes stay
    (path, ops), = training.weight_operands(blk)                         # the weight source's view
    assert path == "" and ops is training.requant_operands(blk)
    assert sorted(op.name for op in ops.operands) == sorted(n[:-len(".master")] for n in names)
    for m, w, s in held.values():
        assert torch.equal(m.codes().view(torch.uint8), w.view(torch.uint8))
    proj = blk.attn.wq_a
    expert = blk.ffn.experts[str(blk.ep.local[0])].w2
    with torch.no_grad():                                               # an optimizer step on two masters
        proj.master.add_(proj.master.abs().max() / 64)
        expert.master.mul_(1.25)
    assert blk.refresh_derived_weights() >= 2
    for m, fn in ((proj, requant.requant_fp8_32x32), (expert, requant.requant_fp4_1x32)):
        codes, scale = fn(m.master.detach())
        assert torch.equal(m.codes().view(torch.uint8), codes.view(torch.uint8))
        assert torch.equal(m.scale.view(torch.uint8), scale.view(torch.uint8))
    assert expert.derives_codes and expert.requant_operand.native              # native's sign rule from now on
    for name, (m, w, s) in held.items():
        if m not in (proj, expert):
            assert torch.equal(m.codes().view(torch.uint8), w.view(torch.uint8)), name
            assert not m.derives_codes or not m.requant_operand.native
    assert training.refresh_codes(blk) == 0
    ops.verify()


def test_trainer_moe_seam_and_gradient_sink():
    from isoexec.models.deepseek_v4_1_flash import providers
    from isoexec.ops.moe.deepseek_v41_sm100.packing import EXPERT_PARAMS_ATTR, gradient_sink
    p = providers.PROVIDERS[C.LOWBIT_RECIPE]
    assert p.moe("trainer", 1) is providers._lowbit_train_moe and p.moe("trainer", 4) is providers._lowbit_train_moe
    model = _trainer(1, 0, 4, 2)
    blk = model.layers()[0]
    assert blk.moe_forward is providers._lowbit_train_moe
    held = [blk.ffn.experts[str(e)] for e in blk.ep.local] + [blk.ffn.shared_experts]
    assert [c[0][0] for c in blk.lowbit_codes()] == [e.w1.weight for e in held]
    assert [c[2][1] for c in blk.lowbit_codes()] == [e.w2.scale for e in held]
    params = [torch.nn.Parameter(torch.randn(3, 4)) for _ in range(4)]
    sink = gradient_sink(params, (2, 6, 4), 2)
    assert sink.shape == (2, 6, 4) and sink.stride() == (0, 0, 0)         # no copy, values never read
    assert getattr(sink, EXPERT_PARAMS_ATTR) == ((params[0], params[1]), (params[2], params[3]))
    grad = torch.arange(48, dtype=torch.float32).view(2, 6, 4)
    sink.backward(grad)
    for i, p_ in enumerate(params):
        assert torch.equal(p_.grad, grad.reshape(4, 3, 4)[i])


def _old_pack_inputs(block):
    """The expert-major operands as the pack built them before (one copy per expert projection), for comparison."""
    experts = [block.ffn.experts[str(e)] for e in block.ep.local]
    sh, n = block.ffn.shared_experts, len(experts)
    I, H = block.cfg.moe_intermediate_size, block.cfg.hidden_size
    w13, w2 = torch.empty((n, 2 * I, H // 2), dtype=torch.int8), torch.empty((n, H, I // 2), dtype=torch.int8)
    s13, s2 = torch.empty((n, 2 * I, H // 32), dtype=torch.uint8), torch.empty((n, H, I // 32), dtype=torch.uint8)
    for i, e in enumerate(experts):
        w13[i, :I].copy_(e.w1.weight)
        w13[i, I:].copy_(e.w3.weight)
        s13[i, :I].copy_(e.w1.scale.view(torch.uint8))
        s13[i, I:].copy_(e.w3.scale.view(torch.uint8))
        w2[i].copy_(e.w2.weight)
        s2[i].copy_(e.w2.scale.view(torch.uint8))
    return (w13, s13, w2, s2, torch.cat((sh.w1.weight, sh.w3.weight), 0),
            torch.cat((sh.w1.scale.view(torch.uint8), sh.w3.scale.view(torch.uint8)), 0), sh.w2.weight, sh.w2.scale)


def _vendored_transform():
    """The vendored DeepGEMM's ``transform_weights_for_mega_moe`` and its two helpers, run from their source (importing
    their module loads the CUDA extension)."""
    import ast
    import types
    import typing
    from pathlib import Path

    from isoexec.ops._vendor import deep_gemm
    tree = ast.parse((Path(deep_gemm.__file__).parent / "mega" / "__init__.py").read_text())
    keep = {"_interleave_weights", "_transpose_sf_for_utccp", "transform_weights_for_mega_moe"}
    body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in keep]
    assert {f.name for f in body} == keep
    ns = {"torch": torch, "Tuple": typing.Tuple, "Union": typing.Union}
    exec(compile(ast.Module(body, []), "deep_gemm/mega/__init__.py", "exec"), ns)
    return types.SimpleNamespace(transform_weights_for_mega_moe=ns["transform_weights_for_mega_moe"])


@pytest.mark.parametrize("side", ["trainer", "engine"])
def test_trainer_row_packs_its_expert_operands_per_call_and_keeps_none(monkeypatch, side):
    """A trainer row's MegaMoE operands are packed on every call and never kept (the codes are their only resident
    form); an engine row packs once per version. The operands are the vendored DeepGEMM transform of the holders'
    bytes, expert-major, as the pack built them before (one copy per expert projection, the codes moved as bytes)."""
    from isoexec.ops.moe.deepseek_v41_sm100 import mega_lowbit
    dg = _vendored_transform()
    monkeypatch.setattr(mega_lowbit, "_dg", lambda: dg)
    block = next(iter(_trainer(1, 0, 32, 3, side=side).layers()))
    g = torch.Generator().manual_seed(7)
    for e in [block.ffn.experts[str(x)] for x in block.ep.local] + [block.ffn.shared_experts]:
        for m in (e.w1, e.w3, e.w2):
            for leaf in ("weight", "scale"):
                t = m._parameters[leaf]
                m._parameters[leaf] = torch.nn.Parameter(
                    torch.randint(0, 256, t.shape, dtype=torch.uint8, generator=g).view(t.dtype), requires_grad=False)
    first, second = block.lowbit_experts(), block.lowbit_experts()
    if side == "trainer":
        assert first is not second and block._lowbit_packed is None
    else:
        assert first is second and block._lowbit_packed is not None
    w13, s13, w2, s2, *shared = _old_pack_inputs(block)
    l1, l2 = dg.transform_weights_for_mega_moe((w13, mega_lowbit._sf_words(s13)), (w2, mega_lowbit._sf_words(s2)))
    want = (*l1, *l2, *mega_lowbit.pack_shared(*shared))
    for packed in (first, second):
        got = (*packed.l1, *packed.l2, *packed.sl1, *packed.sl2)
        assert packed.l1[0].dtype == torch.int8 and len(got) == len(want)
        for a, b in zip(got, want):
            assert a.shape == b.shape and a.stride() == b.stride() and a.dtype == b.dtype
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)) if a.element_size() == 1 else torch.equal(a, b)
