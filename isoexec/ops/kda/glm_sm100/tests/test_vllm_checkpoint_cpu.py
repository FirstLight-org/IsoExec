"""Native Mamba allocation, prefix admission, and the policy KDA boundary it publishes."""

from types import SimpleNamespace

import pytest
import torch
from vllm import SamplingParams
from vllm.config import CacheConfig
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointBuilder
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, MLAAttentionSpec
from vllm.v1.request import Request

from isoexec.ops.kda.glm_sm100 import engine, ops, record_layout
from isoexec.ops.kda.glm_sm100.vllm_cache import ScheduledKdaStateLayer


def cache_setup(heads, physical=128, blocks=32):
    config = CacheConfig(block_size=64, enable_prefix_caching=True, mamba_cache_mode="align", prefix_match_unit=64)
    config.mamba_block_size = physical
    config.hash_block_size = config.cache_hit_alignment_tokens = 64
    runtime = SimpleNamespace(cache_config=config, compilation_config=SimpleNamespace(static_forward_context={}),
                              speculative_config=None, num_speculative_tokens=0, num_hash_lookahead_tokens=0)
    layer = ScheduledKdaStateLayer("kda", heads, runtime.compilation_config)
    spec = layer.get_kv_cache_spec(runtime)
    sparse = MLAAttentionSpec(block_size=64, num_kv_heads=1, head_size=512, dtype=torch.bfloat16)
    config = KVCacheConfig(num_blocks=blocks, kv_cache_tensors=[],
                           kv_cache_groups=[KVCacheGroupSpec(["sparse"], sparse), KVCacheGroupSpec(["kda"], spec)])
    manager = KVCacheManager(config, max_model_len=4096, scheduler_block_size=physical, hash_block_size=64)
    return runtime, layer, manager


def request(name, ids):
    init_none_hash(sha256)
    return Request(name, list(ids), SamplingParams(max_tokens=20), None, block_hasher=get_request_block_hasher(64, sha256))


def metadata(runtime, spec, tables, starts, lengths, device):
    cu = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    padded = [table + [0] * (max(map(len, tables)) - len(table)) for table in tables]
    common = SimpleNamespace(query_start_loc_cpu=cu, query_start_loc=cu.to(device),
                             seq_lens_cpu_upper_bound=torch.tensor([a + b for a, b in zip(starts, lengths)]),
                             block_table_tensor=torch.tensor(padded, dtype=torch.int32, device=device))
    checkpoint = MambaPrefillCheckpointBuilder(runtime, spec).build(common, list(range(len(starts))))
    slots = [table[(start + length - 1) // spec.block_size] for table, start, length in zip(tables, starts, lengths)]
    return SimpleNamespace(non_spec_query_start_loc=common.query_start_loc,
                           non_spec_state_indices_tensor=torch.tensor(slots, dtype=torch.int32, device=device),
                           has_initial_state=torch.tensor([start > 0 for start in starts], device=device),
                           num_prefills=len(starts), checkpoint=checkpoint)


@pytest.mark.parametrize("physical,length", [(128, 193), (1920, 2001), (3008, 257), (12032, 193)])
def test_native_manager_retains_aligned_partial_state_and_resets(physical, length, monkeypatch):
    # This test constructs the real metadata on the CPU without a CUDA pin allocator.
    import vllm.utils.torch_utils as vllm_torch
    monkeypatch.setattr(vllm_torch, "PIN_MEMORY", False)
    config, layer, manager = cache_setup(16, physical, blocks=96)
    req = request("cold", range(length))
    assert manager.get_computed_blocks(req)[1] == 0
    from vllm.v1.core.sched.scheduler import Scheduler
    scheduler = SimpleNamespace(cache_config=SimpleNamespace(block_size=physical),
                                mamba_partial_cache_hit=True, block_size=physical, hash_block_size=64,
                                use_eagle_block_drop=False, num_hash_lookahead_tokens=0,
                                mamba_has_prefill_checkpoint_blocks=True, mamba_prefill_checkpoint_alignment=64,
                                mamba_shared_prefix_checkpoint=False)
    scheduled = Scheduler._mamba_block_aligned_split(scheduler, req, length)
    assert manager.allocate_slots(req, scheduled)
    from vllm.v1.kv_cache_interface import compute_layout_strides, compute_layer_kv_cache_shape_bytes
    from vllm.v1.kv_cache_layout import KVCacheLayout
    spec = layer.get_kv_cache_spec(config)
    assert compute_layer_kv_cache_shape_bytes(spec, 96) == (96, 1, 1, spec.state_content_size_bytes)
    assert compute_layout_strides(spec,96,1,KVCacheLayout.BLHNC)[1] == spec.page_size_bytes
    table = manager.get_block_ids(req.request_id)[1]
    packet = metadata(config, layer.get_kv_cache_spec(config), [table], [0], [scheduled], "cpu")
    expected = (length - 1) // 64 * 64
    live, = packet.non_spec_state_indices_tensor.tolist()
    if scheduled < length:
        # The physical block exceeds a request. The stock scheduler stops
        # the first query on the tail and publishes its ordinary live state.
        assert scheduled == expected and packet.checkpoint is None
        checkpoint = live
        req.num_computed_tokens = scheduled
        manager.new_step_starts()
        assert manager.allocate_slots(req, length - scheduled)
        copies, retained = manager.take_kv_cache_block_copies()
        copy, = copies
        assert copy.src_block_id == live and copy.dst_block_id != live
        # Producer continues writing to live. Its previous state and cache
        # hash move to the allocator's immutable copy before the next forward.
        assert manager.get_block_ids(req.request_id)[1][0] == live
        checkpoint = copy.dst_block_id
        manager.block_pool.free_blocks(retained)
    else:
        assert packet.checkpoint.offsets == [expected]
        checkpoint, = packet.checkpoint.state_indices.tolist()
        assert checkpoint > 0 and live > 0 and checkpoint != live
    manager.free(req)
    manager.new_step_starts()
    sibling = request("branch", [*range(expected), 44, 22])
    blocks, hit, _ = manager.get_computed_blocks(sibling)
    assert hit == expected and blocks.get_block_ids()[1][-1] == checkpoint
    assert manager.reset_prefix_cache() and manager.get_computed_blocks(sibling)[1] == 0


def test_device_checkpoint_smoke():
    from isoexec.ops.kda.tests._fixtures import cu_of, make_inputs, require_sm100

    require_sm100()
    heads = 2
    x = make_inputs([193, 65], H=heads, seed=19, state=False)[:5]
    rec = ops.KdaState(6, heads)
    rec.data[2].fill_(117)
    rec.data[3].fill_(153)
    checkpoint = torch.tensor([192, 0], device="cuda", dtype=torch.int32)
    slots = torch.tensor([2, 0], device="cuda", dtype=torch.int32)
    out = ops.prefill(*x, cu_of([193, 65]), rec, [1, 4], checkpoint=(checkpoint, slots))
    expected, final = ops.forward(*x, cu_of([193, 65]), None, output_final_state=True)
    _, selected = ops.forward(*(v[:192] for v in x), cu_of([192]), None, output_final_state=True)
    torch.cuda.synchronize()
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(ops.record_state(rec, [1, 4]).view(torch.int32), final.view(torch.int32))
    assert torch.equal(ops.record_state(rec, [2]).view(torch.int32), selected.view(torch.int32))
    assert rec.positions().tolist()[:3] == [0, 193, 192]
    assert (rec.data[2, :, record_layout.REC["KB"]:record_layout.REC["POS"]] == 117).all()
    assert (rec.data[3] == 153).all()


def test_released_layer_warm_cold_reset_and_refresh():
    import json
    import os
    from pathlib import Path

    from vllm.v1.worker.utils import copy_kv_cache_blocks_inplace
    from isoexec.models.glm5_3_flash import config as model_config
    from isoexec.models.glm5_3_flash.layers import Checkpoint, GlmKda, KdaWeights
    from isoexec.ops.kda.tests._fixtures import require_sm100

    require_sm100()
    directory = os.environ.get("ISOEXEC_TEST_GLM53_BF16_CHECKPOINT")
    if not directory:
        pytest.skip("requires a released GLM BF16 model directory")
    path = Path(directory)
    geom = model_config.geometry(json.loads((path / "config.json").read_bytes()))
    assert not geom.checkpoint_fp8
    released = Checkpoint(path)
    kda = GlmKda(geom, KdaWeights.from_checkpoint(released, "model.language_model.layers.0.self_attn"))
    config, layer, manager = cache_setup(kda.heads, blocks=20)
    spec = layer.get_kv_cache_spec(config)
    # Physical blocks in the hybrid arena can be larger than a layer's payload.
    arena = torch.full((20, spec.page_size_bytes + 256), 117, dtype=torch.uint8, device="cuda")
    raw = arena[:, :spec.page_size_bytes].view(20, 1, 1, spec.page_size_bytes)
    layer.bind_kv_cache(raw)
    pool = layer.pool
    assert all(t.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr() for t in layer.kv_cache)
    assert pool.rec.data.stride(0) == arena.stride(0)
    inputs = torch.randn(257, geom.hidden, device="cuda", dtype=torch.bfloat16,
                         generator=torch.Generator(device="cuda").manual_seed(378109))

    # Use the worker's actual align state migration as well as its copy-on-write.
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncCalculator
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
    worker = object.__new__(MambaHybridModelState)
    worker.vllm_config, worker.device, worker.max_num_reqs = config, inputs.device, 1
    worker._align_mode = True
    worker._mamba_spec = worker._mamba_state_copy_funcs = None
    worker.model = SimpleNamespace(get_mamba_state_copy_funcs=lambda types: {
        t: MambaStateCopyFuncCalculator.kda_state_copy_func() for t in types
    })
    worker_tables = [torch.zeros((1,32), device=inputs.device, dtype=torch.int32) for _ in range(2)]
    worker.initialize_kv_cache(manager.kv_cache_config, SimpleNamespace(
        block_tables=[SimpleNamespace(gpu=t) for t in worker_tables], input_block_tables=worker_tables,
    ))
    worker._mamba_state_idx_gpu = torch.zeros(1, device=inputs.device, dtype=torch.int32)
    worker._mamba_src_col_gpu = torch.full_like(worker._mamba_state_idx_gpu, -1)
    worker._mamba_src_off_gpu = torch.zeros_like(worker._mamba_state_idx_gpu)
    worker.num_accepted_tokens_gpu = torch.ones_like(worker._mamba_state_idx_gpu)

    def trainer(x):
        cu = torch.tensor([0, len(x)], dtype=torch.int32, device=x.device)
        with torch.enable_grad():
            out = kda.forward_train(x.detach().requires_grad_(True), cu).detach()
        assert torch.isfinite(out).all()
        return out

    def run(r, x, start=0, computed=None):
        assert manager.allocate_slots(r, len(x), start, computed) is not None
        copies, held = manager.take_kv_cache_block_copies()
        if start:
            assert copies
        copy_kv_cache_blocks_inplace([raw], len(arena), copies)
        if held:
            manager.block_pool.free_blocks(held)
        table = manager.get_block_ids(r.request_id)[1]
        packet = metadata(config, spec, [table], [start], [len(x)], x.device)
        worker_tables[1][0, :len(table)] = torch.tensor(table, device=x.device)
        worker._mamba_state_idx_gpu.fill_((start - 1) // spec.block_size)
        worker.preprocess_state(
            SimpleNamespace(num_reqs=1, idx_mapping=torch.zeros(1,device=x.device,dtype=torch.int32),
                            query_start_loc=packet.non_spec_query_start_loc),
            tuple(worker_tables), manager.kv_cache_config, torch.tensor([start],device=x.device,dtype=torch.int32),
        )
        with torch.no_grad():
            y = engine.forward(kda._shard(False), x, engine.batch_from_vllm(packet), pool)
        return y, packet

    baseline = trainer(inputs[:193])
    cold = request("cold", range(193))
    assert manager.get_computed_blocks(cold)[1] == 0
    torch.cuda.reset_peak_memory_stats()
    allocation_before = torch.cuda.memory_allocated()
    out, first = run(cold, inputs[:193])
    torch.cuda.synchronize()
    incremental_peak = torch.cuda.max_memory_allocated() - allocation_before
    assert torch.equal(out.view(torch.int16), baseline.view(torch.int16))
    assert first.checkpoint.offsets == [192]
    checkpoint_slot = first.checkpoint.state_indices.item()
    assert pool.rec.positions()[checkpoint_slot].item() == 192
    snapshot = (pool.rec.data[checkpoint_slot].clone(), pool.conv[checkpoint_slot].clone())
    # Compare all live state and convolution bytes with an independent checkpoint
    # produced at the end of an ordinary prefill, continuing no previous cache.
    prefix_pool = kda.allocate(2)
    cu = torch.tensor([0,192], dtype=torch.int32, device="cuda")
    slot = torch.tensor([1], dtype=torch.int32, device="cuda")
    with torch.no_grad():
        ordinary = kda.engine_step(prefix_pool, inputs[:192], cu, slot, slot < 0, decode=False)
    assert torch.equal(ordinary.view(torch.int16), baseline[:192].view(torch.int16))
    assert torch.equal(ops.record_state(pool.rec, [checkpoint_slot]).view(torch.int32),
                       ops.record_state(prefix_pool.rec, [1]).view(torch.int32))
    assert torch.equal(snapshot[0][:,:record_layout.REC["KB"]], prefix_pool.rec.data[1,:,:record_layout.REC["KB"]])
    assert torch.equal(snapshot[1].view(torch.int16), prefix_pool.conv[1].view(torch.int16))

    manager.free(cold)
    manager.new_step_starts()
    sibling = request("sibling", [*range(192), *range(300, 365)])
    computed, hit, _ = manager.get_computed_blocks(sibling)
    assert hit == 192 and computed.get_block_ids()[1][-1] == checkpoint_slot
    full = trainer(inputs)
    warm, warm_meta = run(sibling, inputs[192:], hit, computed)
    assert torch.equal(warm.view(torch.int16), full[192:].view(torch.int16))
    assert torch.equal(pool.rec.data[checkpoint_slot], snapshot[0])
    assert torch.equal(pool.conv[checkpoint_slot].view(torch.int16), snapshot[1].view(torch.int16))
    assert (arena[:, spec.page_size_bytes:] == 117).all()
    manager.free(sibling)
    manager.new_step_starts()
    assert manager.reset_prefix_cache()

    old_pointer = kda._shard(False).w_in.data_ptr()
    with torch.no_grad():
        # A second published KDA projection is a genuine full-width BF16 weight update.
        kda.w.q_proj.copy_(released.get("model.language_model.layers.1.self_attn.q_proj.weight"))
        kda.refresh()
    assert kda._shard(False).w_in.data_ptr() == old_pointer
    next_epoch = request("refreshed", range(193))
    assert manager.get_computed_blocks(next_epoch)[1] == 0
    expected = trainer(inputs[:193])
    assert not torch.equal(expected.view(torch.int16), baseline.view(torch.int16))
    changed, _ = run(next_epoch, inputs[:193])
    assert torch.equal(changed.view(torch.int16), expected.view(torch.int16))
    torch.cuda.synchronize()
    print(json.dumps(dict(
        device=torch.cuda.get_device_name(), arena_bytes=arena.numel(), kda_layer=0, heads=kda.heads,
        cold_rows=193, measured_additional_cuda_allocator_peak=incremental_peak, warm_hit=hit,
        warm_suffix_rows=len(warm), refreshed_rows=len(changed), full_reference="GLM trainer, gradient-enabled",
        raw_device_words_checked=out.numel()+warm.numel()+changed.numel(),
    )), flush=True)


@pytest.mark.parametrize("padded,real", [(1, 1), (8, 5), (128, 128)])
def test_decode_metadata_reads_the_aligned_slots_without_staging(padded, real, monkeypatch, tmp_path):
    """A one-token-per-request step gets the stock GDN metadata, its slots a view of the runner's aligned rows."""
    import dataclasses
    import json
    from pathlib import Path

    import vllm.utils.torch_utils as vllm_torch
    from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
    from vllm.v1.attention.backends.utils import CommonAttentionMetadata

    from isoexec.ops.kda.glm_sm100.vllm_cache import ScheduledKdaMetadataBuilder

    monkeypatch.setattr(vllm_torch, "PIN_MEMORY", False)
    fixture = Path(__file__).parents[4] / "models/glm5_3_flash/tests/fixtures/slice_l4_config.json"
    if not fixture.is_file():
        pytest.skip("four-layer GLM config fixture unavailable")
    raw = json.loads(fixture.read_text())
    raw.pop("quantization_config", None)
    (tmp_path / "config.json").write_text(json.dumps(raw))
    model = ModelConfig(model=str(tmp_path), skip_tokenizer_init=True, max_model_len=2048, dtype="bfloat16")
    config = VllmConfig(model_config=model, cache_config=CacheConfig(block_size=64, mamba_cache_mode="align",
                                                                   enable_prefix_caching=True, prefix_match_unit=64),
                        scheduler_config=SchedulerConfig(max_num_seqs=128, max_num_batched_tokens=4096,
                                                         max_model_len=2048, is_encoder_decoder=False))
    config.cache_config.mamba_block_size = 3072
    runtime, layer, _ = cache_setup(16, 3072)
    spec = layer.get_kv_cache_spec(runtime)
    builder = ScheduledKdaMetadataBuilder(spec, ["kda"], config, torch.device("cpu"))
    groups = torch.zeros(3, 128, 1, dtype=torch.int32)
    groups[1, :real, 0] = torch.arange(1, real + 1, dtype=torch.int32) * 7
    builder.mamba_aligned_state_indices = groups[1, :padded]
    qsl = torch.tensor([0, *range(1, real + 1), *[real] * (padded - real)], dtype=torch.int32)
    common = CommonAttentionMetadata(
        query_start_loc=qsl, query_start_loc_cpu=qsl, seq_lens=torch.full((padded,), 300, dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.full((padded,), 300, dtype=torch.int32), num_reqs=padded,
        num_actual_tokens=padded, max_query_len=1, max_seq_len=300,
        block_table_tensor=torch.zeros(padded, 1, dtype=torch.int32), slot_mapping=torch.zeros(padded, dtype=torch.int64),
        is_prefilling=torch.zeros(padded, dtype=torch.bool))
    fast = builder.build(0, common)
    stock = super(ScheduledKdaMetadataBuilder, builder).build(0, common)
    for field in dataclasses.fields(fast):
        a, b = getattr(fast, field.name), getattr(stock, field.name)
        assert (torch.equal(a, b) if isinstance(a, torch.Tensor) else a == b), field.name
    slots = fast.non_spec_state_indices_tensor
    assert slots.data_ptr() == groups[1].data_ptr() and slots.tolist() == groups[1, :padded, 0].tolist()
    assert slots[real:].eq(0).all()


def test_prompt_split_plans_with_the_mamba_block():
    """With 64-token sparse pages beside a 3,072-token KDA block, the first sample of a prompt stops at its last
    64-token boundary, so the prompt checkpoint is published for the other samples (the stock split, reading the
    64-token page as the Mamba block, expects an in-kernel export the Mamba manager never reserves)."""
    from vllm.v1.core.sched.scheduler import Scheduler

    from isoexec.runtimes.vllm.vllm_patches import patch_vllm_mamba_split_block_size

    def scheduler():
        return SimpleNamespace(cache_config=SimpleNamespace(block_size=64), block_size=3072, hash_block_size=64,
                               mamba_partial_cache_hit=True, use_eagle_block_drop=False, num_hash_lookahead_tokens=0,
                               mamba_has_prefill_checkpoint_blocks=True, mamba_prefill_checkpoint_alignment=64,
                               mamba_shared_prefix_checkpoint=False, max_num_scheduled_tokens=4096,
                               scheduler_config=SimpleNamespace(long_prefill_token_threshold=0))

    prompt = request("first", range(1000, 1079))
    stock = getattr(Scheduler._mamba_block_aligned_split, "__wrapped__", Scheduler._mamba_block_aligned_split)
    assert stock(scheduler(), prompt, 79) == 79
    patch_vllm_mamba_split_block_size()
    s = scheduler()
    assert Scheduler._mamba_block_aligned_split(s, prompt, 79) == 64
    assert s.cache_config.block_size == 64
    aligned = SimpleNamespace(**{**vars(scheduler()), "cache_config": SimpleNamespace(block_size=3072)})
    assert Scheduler._mamba_block_aligned_split(aligned, prompt, 79) == stock(aligned, prompt, 79) == 64
