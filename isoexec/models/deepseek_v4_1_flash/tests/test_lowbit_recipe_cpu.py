"""The low-bit recipe's declaration and wiring (CPU): the recipe a config declares, the release encodings the holders
hold as stored, the providers, mHC ``fn`` pieces, the BF16 head, the program identity and the engine's native
``nvfp4_ds_mla`` cache layers on vLLM's planner and allocator."""
import json
from pathlib import Path

import pytest
import torch

from isoexec.compiler.source import ModelSource
from isoexec.models.deepseek_v4_1_flash import config as C
from isoexec.models.deepseek_v4_1_flash.weight import DecodeBlocks, checkpoint_conversion_mapping

FIXTURES = Path(__file__).parent / "fixtures"
SOURCE = ModelSource("isoexec.models.deepseek_v4_1_flash")


def raw(name, recipe=None):
    out = json.loads((FIXTURES / name).read_text())
    if recipe is not None:
        out["isoexec_recipe"] = recipe
    return out


def test_recipe_is_declared_never_inferred():
    assert C.recipe_of(raw("debug_config.json")) == C.RECIPE                 # the release, undeclared: BF16 actor
    assert C.recipe_of(raw("debug_config.json", C.LOWBIT_RECIPE)) == C.LOWBIT_RECIPE
    assert C.recipe_of(C.DeepseekV41Config(**raw("debug_config.json", C.LOWBIT_RECIPE))) == C.LOWBIT_RECIPE
    with pytest.raises(ValueError, match="stored in BF16"):
        C.recipe_of(raw("b14_bf16_config.json", C.LOWBIT_RECIPE))
    with pytest.raises(ValueError, match="isoexec_recipe"):
        C.recipe_of(raw("debug_config.json", "fp8_please"))


@pytest.mark.parametrize("name", ["debug_config.json", "config.json"])
def test_lowbit_holders_hold_the_release_encodings(name):
    m = SOURCE.build_meta(raw(name, C.LOWBIT_RECIPE))
    g = m.cfg
    H, I = g.hidden_size, g.moe_intermediate_size
    assert m.recipe == C.LOWBIT_RECIPE and m.head.logits_dtype == "bf16"
    fp8, e8 = torch.float8_e4m3fn, torch.float8_e8m0fnu
    for blk in m.layers():
        assert blk.lowbit and blk.fn_pieces == 2 and blk.facts()["fn_pieces"] == 2
        assert blk.facts()["program"] == C.LOWBIT_FORWARD_PROGRAM
        for proj in ("wq_a", "wq_b", "wo_a", "wo_b"):
            p = getattr(blk.attn, proj)
            assert p.weight.dtype == fp8 and p.scale.dtype == e8
            assert tuple(p.scale.shape) == (-(-p.weight.shape[0] // 32), -(-p.weight.shape[1] // 32))
            assert set(p.tensor_axes()) == {"weight", "scale"}
        e = next(iter(blk.ffn.experts.values()))
        assert e.w1.weight.dtype == torch.int8 and tuple(e.w1.weight.shape) == (I, H // 2)
        assert tuple(e.w1.scale.shape) == (I, H // 32) and tuple(e.w2.scale.shape) == (H, I // 32)
        sh = blk.ffn.shared_experts
        assert sh.w1.weight.dtype == fp8 and tuple(sh.w1.scale.shape) == (I // 32, H // 32)
        assert blk.ffn.gate.weight.dtype == torch.bfloat16                    # stored BF16, read as stored
        if hasattr(blk.attn, "compressor"):
            assert blk.attn.compressor.wkv.weight.dtype == torch.bfloat16
        if blk.engram is not None:
            assert blk.engram.wkv.weight.dtype == fp8
    entry = m.decoder.entry
    assert entry.lowbit and entry.fn_pieces == 2 and entry.attn.wkv.weight.dtype == fp8
    # the loader copies codes and scales as stored: no decode converter
    mapping = checkpoint_conversion_mapping(m.config)
    assert not any(isinstance(op, DecodeBlocks) for w in mapping for op in getattr(w, "operations", ()))
    bf16 = checkpoint_conversion_mapping(SOURCE.build_meta(raw(name)).config)
    assert any(isinstance(op, DecodeBlocks) for w in bf16 for op in getattr(w, "operations", ()))


def test_lowbit_loader_reads_every_release_tensor_as_stored():
    """The released index under the low-bit recipe: every registered tensor receives exactly one checkpoint tensor of
    its own dtype and shape (codes and scales as stored), and every other key is skipped by a declared pattern."""
    import re

    from isoexec.compiler.realization.weights import _conversion_mapping, _find_mapping, package_ignored_patterns
    from isoexec.models.deepseek_v4_1_flash.tests.test_deepseek_v4_1_flash_cpu import DTYPES, checkpoint_index
    model = SOURCE.build_meta(raw("config.json", C.LOWBIT_RECIPE))
    config = SOURCE.build_config(raw("config.json", C.LOWBIT_RECIPE))
    renamings, converters = _conversion_mapping(SOURCE, config)
    mapped = {}
    for key in checkpoint_index():
        names = _find_mapping(key, renamings, converters)[2]
        assert len(names) == 1, key
        mapped.setdefault(names[0], []).append(key)
    registered = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    assert {n for n in mapped if n in registered} == registered.keys()
    ignored = package_ignored_patterns(SOURCE, config)
    assert all(any(re.search(p, n) for p in ignored) for n in mapped.keys() - registered.keys())
    index = checkpoint_index()
    encoded = 0
    for target, tensor in registered.items():
        (key,) = mapped[target]
        dtype, shape = index[key]
        assert (DTYPES[dtype], shape) == (tensor.dtype, tuple(tensor.shape)), target
        encoded += dtype in ("F8_E4M3", "I8", "F8_E8M0")
    assert encoded


def test_lowbit_tp4_ep4_engine_placement_shards_codes_with_their_scales():
    """TP 4 / EP 4 engine rows (the serving layout): every release projection's codes and UE8M0 scales shard on the
    same axis in whole 32-blocks, routed experts are this rank's quarter, and the EP seam is the low-bit MegaMoE."""
    import copy

    from isoexec.compiler.realization.tp import shard_parameter_shapes
    from isoexec.models.deepseek_v4_1_flash import providers
    from isoexec.models.deepseek_v4_1_flash.tests.test_deepseek_v4_1_flash_cpu import placement
    base = SOURCE.build_meta(raw("debug_config.json", C.LOWBIT_RECIPE))
    E = base.cfg.n_routed_experts
    for rank in range(4):
        model = copy.deepcopy(base)
        p = placement(4, rank, 4, rank, "engine")
        for i, block in enumerate(model.layers()):
            block.apply_placement(p, site=f"layers.{i}")
            assert block.moe_forward is providers._lowbit_ep_moe
            assert block.engine_expert_exchange() is block.moe_forward
            assert block.ep.local == tuple(range(rank * E // 4, (rank + 1) * E // 4))
        model.decoder.entry.apply_placement(p, site="decoder.entry")
        shard_parameter_shapes(model, tp_size=4, side="engine", etp_size=1)
        seen = 0
        for name, module in model.named_modules():
            w, s = getattr(module, "weight", None), getattr(module, "scale", None)
            if w is None or s is None or w.dtype != torch.float8_e4m3fn:
                continue
            rows = w.shape[0] if name.endswith("engram.embed") else -(-w.shape[0] // 32)    # the table: 1 x 32
            assert tuple(s.shape) == (rows, -(-w.shape[1] // 32)), name
            seen += 1
        assert seen
        attn = model.layers()[2].attn
        cfg = model.cfg
        assert tuple(attn.wo_b.weight.shape) == (cfg.hidden_size, cfg.o_groups * cfg.o_lora_rank // 4)


def test_lowbit_model_captures_with_its_encodings_held():
    """The engine's and trainer's capture of the low-bit model: the inventory holds the release encodings by name
    (E4M3 codes, UE8M0 scales, packed E2M1 pairs) next to the BF16 / FP32 tensors."""
    from isoexec.compiler.capture.capture import capture
    from isoexec.compiler.text import text_inputs
    from isoexec.nn.inspect import inventory
    model = SOURCE.build_meta(raw("debug_config.json", C.LOWBIT_RECIPE))
    held = {t.dtype for t in inventory(model).tensors.values()}
    assert {"fp8_e4m3", "ue8m0", "int8", "bf16", "fp32"} <= held
    inputs = text_inputs(model, device="cpu", max_tokens=16, profile="trainer")
    captured = capture(model, inputs.args, inputs.kwargs, dynamic_shapes=inputs.dynamic_shapes,
                       root_layouts=inputs.root_layouts, seq=inputs.seq)
    names = set(dict(captured.program.named_parameters(remove_duplicate=False)))
    assert any(n.endswith("attn.wq_a.scale") for n in names) and any(".experts." in n for n in names)


def test_lowbit_identity_settings_and_providers():
    from isoexec.models.deepseek_v4_1_flash import providers
    from isoexec.ops.attention.deepseek_v41_cache_sm100.ops import LOWBIT_RECIPE as ATTN_LOWBIT
    from isoexec.ops.mm.deepseek_fp8_sm100.linear import Fp8Linear
    from isoexec.ops.moe.deepseek_v41_sm100.mega_lowbit import IMPLEMENTATION
    m = SOURCE.build_meta(raw("debug_config.json", C.LOWBIT_RECIPE))
    ident = m.program_identity()
    assert (ident["recipe"], ident["program"], ident["moe"], ident["attention"], ident["logits"], ident["mhc_fn"]) == (
        C.LOWBIT_RECIPE, C.LOWBIT_FORWARD_PROGRAM, IMPLEMENTATION, ATTN_LOWBIT, "bf16", "tf32")
    assert ident["cache_records"]["compressed_kv"] == 288
    assert ident != SOURCE.build_meta(raw("debug_config.json")).program_identity()
    assert m.engine_settings()["kv_cache_dtype"] == "nvfp4_ds_mla"
    assert SOURCE.build_meta(raw("debug_config.json")).engine_settings()["kv_cache_dtype"] == "fp8_ds_mla"
    p = providers.PROVIDERS[C.LOWBIT_RECIPE]
    assert p.program == C.LOWBIT_FORWARD_PROGRAM and isinstance(p.linear(), Fp8Linear) and p.linear().release_codes
    assert p.moe("engine", 1) is providers._lowbit_local_moe and p.moe("engine", 4) is providers._lowbit_ep_moe
    assert p.moe("trainer", 1) is p.moe("trainer", 4) is providers._lowbit_train_moe   # the same forward, + STE
    assert providers._lowbit_ep_moe.graph_capturable


def test_mark_trainable_keeps_encodings_frozen():
    from isoexec.models.deepseek_v4_1_flash.training import mark_trainable
    m = SOURCE.build_meta(raw("debug_config.json", C.LOWBIT_RECIPE))
    blk = m.layers()[0]
    mark_trainable(blk)
    for name, p in blk.named_parameters():
        if p.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu, torch.int8):
            assert not p.requires_grad, name
    assert blk.attn.q_norm.weight.requires_grad and blk.hc_attn_fn.requires_grad


def test_lowbit_cache_layers_on_vllms_allocator(tmp_path, monkeypatch):
    """``bind_row_caches(lowbit=True)``: native's ``nvfp4_ds_mla`` specs (288 B compressed records, the shared 528 B
    window record and its block-stride alignment), and the kernels' record views of vLLM's allocation."""
    pytest.importorskip("vllm")
    from vllm.config import set_current_vllm_config
    from vllm.engine.arg_utils import EngineArgs
    from vllm.models.deepseek_v41 import attention
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.utils import get_supported_kv_cache_layouts, resolve_kv_cache_layout
    from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder
    from vllm.v1.worker.utils import allocate_kv_cache

    from isoexec.models.deepseek_v4_1_flash import engine
    monkeypatch.setattr(attention, "_use_v41_mxfp8_kv_record", lambda: True)
    monkeypatch.setattr(type(current_platform), "is_device_capability_family", lambda self, *a, **k: True,
                        raising=False)
    cfg_raw = raw("debug_config.json", C.LOWBIT_RECIPE)
    (tmp_path / "config.json").write_text(json.dumps(cfg_raw))
    settings = SOURCE.build_meta(cfg_raw).engine_settings()
    vcfg = EngineArgs(model=str(tmp_path), dtype="bfloat16", kv_cache_dtype=settings["kv_cache_dtype"],
                      block_size=settings["block_size"], enable_chunked_prefill=True, max_model_len=8192,
                      max_num_seqs=64, max_num_batched_tokens=2048, enable_prefix_caching=False, enforce_eager=True,
                      skip_tokenizer_init=True).create_engine_config()
    cfg = C.text_geometry(cfg_raw)
    context = vcfg.compilation_config.static_forward_context
    context.clear()
    with set_current_vllm_config(vcfg):
        with pytest.raises(ValueError, match="fp8_ds_mla"):
            engine.bind_row_caches(cfg, 0, vcfg, "body.layers.0")            # the BF16 recipe's pages refuse
        context.clear()
        rows = [engine.bind_row_caches(cfg, i, vcfg, f"body.layers.{i}", lowbit=True)
                for i in range(cfg.num_hidden_layers)]
        specs = {n: layer.get_kv_cache_spec(vcfg) for n, layer in context.items()}
        specs = {n: s for n, s in specs.items() if s is not None}
        backends = list({layer.get_attn_backend() for layer in context.values()})
        names = [layout.name for layout in get_supported_kv_cache_layouts(backends)]
        layout = resolve_kv_cache_layout(vcfg, [names], specs.values())
        builder = DefaultKVCacheConfigBuilder()
        kv = builder.get_kv_cache_config_from_groups(vcfg, builder.get_kv_cache_groups(vcfg, specs), 4)
        caches = allocate_kv_cache(kv, torch.device("cpu"), layout)
    for n, t in caches.items():
        context[n].bind_kv_cache(t)
    seen = 0
    for i, row in enumerate(rows):
        assert row.lowbit
        r = cfg.compress_ratios[i]
        if row.comp is None:
            continue
        spec = row.comp.get_kv_cache_spec(vcfg)
        assert spec.cache_dtype_str == "nvfp4_ds_mla" and spec.page_size_bytes == 128 // r * 288
        view, _ = engine.record_rows(row.comp.kv_cache, engine.LOWBIT_COMP_BYTES)
        assert view.shape[-1] == 288
        seen += 1
    assert seen
