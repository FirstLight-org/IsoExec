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


@pytest.mark.parametrize("physical,length", [(128, 193), (1920, 2001)])
def test_native_manager_retains_aligned_partial_state_and_resets(physical, length, monkeypatch):
    # This test constructs the real metadata on the CPU without a CUDA pin allocator.
    import vllm.utils.torch_utils as vllm_torch
    monkeypatch.setattr(vllm_torch, "PIN_MEMORY", False)
    config, layer, manager = cache_setup(16, physical, blocks=96)
    req = request("cold", range(length))
    assert manager.get_computed_blocks(req)[1] == 0
    assert manager.allocate_slots(req, length)
    table = manager.get_block_ids(req.request_id)[1]
    packet = metadata(config, layer.get_kv_cache_spec(config), [table], [0], [length], "cpu")
    expected = (length - 1) // 64 * 64
    assert packet.checkpoint.offsets == [expected]
    checkpoint, = packet.checkpoint.state_indices.tolist()
    live, = packet.non_spec_state_indices_tensor.tolist()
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
