"""Every complete 64-token prefix owns its KDA state and q/k/v window in one physical cache page."""

import ctypes
from types import SimpleNamespace

import torch
from isoexec.models.glm5_3_flash import prefix


def test_uneven_chunks_and_forks_preserve_shared_page(monkeypatch):
    from vllm.v1.worker import mamba_utils

    def copy(src, dst, sizes):
        for s, d, n in zip(src.tolist(), dst.tolist(), sizes.tolist()):
            if n:
                ctypes.memmove(d, s, n)

    monkeypatch.setattr(mamba_utils, "batch_memcpy", copy)
    raw = torch.full((9, 8), 211, dtype=torch.uint8)
    pool = SimpleNamespace(
        raw=raw,
        zero_page=torch.zeros(8, dtype=torch.uint8),
        tile_offsets=torch.tensor([0, 3, 6]),
        tile_sizes=torch.tensor([3, 3, 2]),
    )
    table = torch.tensor([[2, 4, 6, 7], [2, 3, 5, 8]], dtype=torch.int32)

    class Attention:
        def engine_step(self, pool, x, cu, slots, prev, **kwargs):
            out = x.clone()
            for req, (a, b) in enumerate(zip(cu.tolist(), cu.tolist()[1:])):
                state = pool.raw[slots[req]]
                for row in range(a, b):
                    state.add_(x[row, 0])
                    out[row] = state[0]
            return out

    def run(xs, starts, bt):
        cu = torch.tensor([0] + [len(x) for x in xs]).cumsum(0).int()
        step = SimpleNamespace(graph=False, kda_table=bt, cu=cu, before=torch.tensor(starts), page_rounds=None)
        return prefix.attention(Attention(), pool, torch.cat(xs)[:, None], step, 64).flatten()

    x = torch.ones(139, dtype=torch.uint8)
    assert torch.equal(run([x], [0], table[:1]), x.cumsum(0).byte())
    # The scheduler may hand an as-yet unwritten shared page to a second request
    # in the very dispatch that creates it for the first. Clear all old states.
    raw.fill_(211)
    branched = torch.full((11,), 2, dtype=torch.uint8)
    simultaneous = run([x, branched], [0, 64], table)
    assert torch.equal(simultaneous, torch.cat([x.cumsum(0).byte(), (64 + branched.cumsum(0)).byte()]))
    assert raw[2, 0] == 64 and raw[4, 0] == 128 and raw[6, 0] == 139
    a, b = torch.full((75,), 2, dtype=torch.uint8), torch.full((133,), 3, dtype=torch.uint8)
    want = torch.cat([(64 + a.cumsum(0)).byte(), (64 + b.cumsum(0)).byte()])
    got = run([a, b], [64, 64], table)
    assert torch.equal(want, got) and raw[2].tolist() == [64] * 8
    assert torch.equal(
        run([torch.tensor([17], dtype=torch.uint8)], [139], table[:1]),
        torch.tensor([(64 + 150 + 17) % 256], dtype=torch.uint8),
    )


def test_prefix_hash_is_token_and_weight_epoch_only():
    from isoexec.models.glm5_3_flash.runtime import Glm5NextForConditionalGeneration
    from isoexec.runtimes.vllm.prefix_keys import model_prefix_cache_key

    key = model_prefix_cache_key(Glm5NextForConditionalGeneration)
    assert all(key(prompt, 0, 64) is None for prompt in (64, 65, 399))


def test_causal_selector_requires_bounded_native_bf16_geometry(monkeypatch):
    from isoexec.models.glm5_3_flash.attention import GlmSparseAttention
    from isoexec.ops.attention.glm_kpool_sm100 import engine

    layer = object.__new__(GlmSparseAttention)
    layer._weight = lambda: None
    packet = torch.zeros(1, 1)
    calls = []
    def tokens(_x, *, need_scores):
        calls.append(need_scores)
        return (packet,) * 6
    def step(*args, short_members, memo=None):
        calls.append(short_members)
        return packet
    layer.tokens = tokens
    layer.w = SimpleNamespace(ape=None)
    monkeypatch.setattr(engine, "step", step)
    for source_fp8, cache_fp8, pages, expect_short in (
            (False, False, 32, True), (False, False, 33, False),
            (True, False, 32, False), (False, True, 32, False)):
        layer.g = SimpleNamespace(index_topk=2048, checkpoint_fp8=source_fp8)
        layer.fp8 = cache_fp8
        table = torch.zeros(1, pages, dtype=torch.int32)
        layer.engine_step(None, table, None, None, packet, None, project_out=False)
        assert calls == [not expect_short, expect_short]
        calls.clear()


def test_distinct_physical_page_sizes_share_one_scheduler_group():
    import json
    from pathlib import Path

    from isoexec.models.glm5_3_flash import config, engine
    from vllm.v1.core.kv_cache_planning import get_kv_cache_groups

    raw = json.loads((Path(__file__).parent / "fixtures/config.json").read_text())
    raw.pop("quantization_config")
    geom = config.geometry(raw)
    for tp in (1, 2, 4, 8):
        vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(enable_prefix_caching=True, block_size=64),
            parallel_config=SimpleNamespace(tensor_parallel_size=tp),
            compilation_config=SimpleNamespace(static_forward_context={}),
            model_config=SimpleNamespace(max_model_len=2048),
            scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
            speculative_config=None,
        )
        sizes = []
        for i, kind in enumerate(geom.layers):
            paged = SimpleNamespace(latent_cache="bf16", kda_state_cache="token_paged")
            layer = SimpleNamespace(geom=geom, deployment=paged, is_kda=kind == config.LAYER_KDA)
            state = engine.bind_layer_state(layer, vllm_config, f"model.layers.{i}")
            pages = (state.extra["planes"] or {"state": state.layer}).values()
            sizes.append(sum(p.get_kv_cache_spec(vllm_config).page_size_bytes for p in pages))
        context = vllm_config.compilation_config.static_forward_context
        specs = {name: layer.get_kv_cache_spec(vllm_config) for name, layer in context.items()}
        group, = get_kv_cache_groups(vllm_config, specs)
        assert set(group.layer_names) == set(specs)
        assert group.kv_cache_spec.block_size == 64
        assert sizes.count(102400) == 11
        assert sizes.count(12272640 // tp) == 34
        assert group.kv_cache_spec.page_size_bytes == sum(sizes)


def test_sparse_writes_alias_each_scheduler_cache_tensor():
    from isoexec.ops.attention.glm_kpool_sm100 import engine as sparse

    for fp8 in (False, True):
        planes = {}
        for name, (rows, channels, dtype) in sparse.block_shapes(fp8).items():
            data = torch.full((3, rows * channels * dtype.itemsize), 91, dtype=torch.uint8)
            planes[name] = SimpleNamespace(kv_cache=data)
        cache = sparse.bind(planes, fp8=fp8)
        for name, layer in planes.items():
            logical = getattr(cache, name)
            assert logical.is_contiguous() and logical.data_ptr() == layer.kv_cache.data_ptr()
            logical[2].zero_()
            assert torch.all(layer.kv_cache[2] == 0) and torch.all(layer.kv_cache[:2] == 91)
        raw = planes["k"].kv_cache
        planes["k"].kv_cache = torch.empty((6, raw.shape[1]), dtype=torch.uint8)[::2]
        assert sparse.bind(planes, fp8=fp8) is None


def _release_geometry(bf16):
    import json
    from pathlib import Path

    from isoexec.models.glm5_3_flash import config as gcfg

    raw = json.loads((Path(__file__).parent / "fixtures/config.json").read_text())
    if bf16:
        raw.pop("quantization_config", None)
        raw.get("text_config", {}).pop("quantization_config", None)
    geom = gcfg.geometry(raw)
    assert geom.checkpoint_fp8 is not bf16
    return geom


def test_serving_deployments_keep_one_live_kda_record_per_request():
    """The BF16 serving declarations default to vLLM's Mamba manager; FP8 keeps token-paged records."""
    from pathlib import Path

    import pytest

    from isoexec.models.glm5_3_flash import config as gcfg

    root = Path(gcfg.__file__).parent / "deploy"
    examples = Path(gcfg.__file__).parents[3] / "examples/skyrl"
    bf16, fp8 = _release_geometry(True), _release_geometry(False)
    for path in (root / "rollout_1x4_bf16.json", root / "node4x8_gsm8k_bf16.json",
                 root / "rollout_1x1_bf16_qualification.json", examples / "glm53_four_layer_load.json"):
        d = gcfg.Deployment.load(path)
        assert d.kda_state_cache is None
        assert gcfg.kda_state_cache(bf16, d) == "mamba_align", path.name
    d = gcfg.Deployment.load(root / "node4x8_gsm8k.json")
    assert gcfg.kda_state_cache(fp8, d) == "token_paged"
    assert gcfg.kda_state_cache(bf16, gcfg.Deployment(prefix_caching=False)) == "token_paged"
    assert gcfg.kda_state_cache(bf16, gcfg.Deployment(kda_state_cache="token_paged")) == "token_paged"
    with pytest.raises(gcfg.GlmConfigError, match="GLM_KDA_CACHE"):
        gcfg.admit(fp8, gcfg.Deployment(kda_state_cache="mamba_align"))
    with pytest.raises(gcfg.GlmConfigError, match="GLM_KDA_CACHE"):
        gcfg.admit(bf16, gcfg.Deployment(kda_state_cache="ring", projection="bf16_master"))
