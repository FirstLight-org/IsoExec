"""Small page-copy smoke and real four-layer APC correctness under chunked prefill and breakable graphs."""

import json
import os
from pathlib import Path
import struct
import sys

import torch


def micro():
    from isoexec.models.glm5_3_flash.prefix import bind_pages, move
    from isoexec.ops.kda.glm_sm100.engine import KdaStatePool

    conv, rec = KdaStatePool.state_shapes(1, 1)
    width = conv[0] * conv[1] * 2 + rec[0] * rec[1]
    cache = torch.full((6, width), 19, dtype=torch.uint8, device="cuda")
    pool = bind_pages(cache, 1)
    ref = torch.arange(width, device="cuda").byte()
    cache[2].copy_(ref)
    table = torch.tensor([[2, 3], [1, 4]], device="cuda", dtype=torch.int32)
    req = torch.arange(2, device="cuda")
    pos = torch.tensor([64, 0], device="cuda")
    valid = torch.ones(2, dtype=torch.bool, device="cuda")
    move(pool, table, req, pos, 64, valid)
    torch.cuda.synchronize()
    assert torch.equal(cache[3], ref) and torch.count_nonzero(cache[1]).item() == 0
    assert torch.equal(pool.rec.data[2], pool.rec.data[3]) and torch.equal(
        pool.conv[2].view(torch.int16), pool.conv[3].view(torch.int16)
    )
    torch.cuda.synchronize()
    before = cache.clone()
    pos.fill_(1)
    move(pool, table, req, pos, 64, valid)
    torch.cuda.synchronize()
    assert torch.equal(before, cache)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        move(pool, table, req, pos, 64, valid)
    torch.cuda.synchronize()
    cache[3].fill_(199)
    pos[:1].fill_(64)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(cache[3], ref) and torch.equal(cache[2], ref)
    print(f"GPU PAGE SMOKE PASS: KDA record and convolution window, {width} bytes; replays dynamic page transfer")


def run():
    os.environ.update(
        VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_USE_V2_MODEL_RUNNER="1", VLLM_USE_BREAKABLE_CUDAGRAPH="1"
    )
    from vllm import LLM, SamplingParams
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from isoexec.compiler.source import ModelSource
    from isoexec.runtimes.vllm.registration import register_native
    from isoexec.runtimes.vllm.vllm_patches import _V2_GRAPH_STATE as census
    from isoexec.models.glm5_3_flash import config, model as glm

    from collections import defaultdict
    from cuda.bindings import runtime as cudart
    from torch.cuda.graphs import register_graph_capture_end_hook

    kernels_by_capture = defaultdict(list)

    def count_kernel_nodes(graph):
        capture = BreakableCUDAGraphCapture.current()
        if capture is None:
            return
        raw = graph.raw_cuda_graph()
        error, _, n = cudart.cudaGraphGetNodes(raw, numNodes=0)
        assert not int(error)
        error, nodes, _ = cudart.cudaGraphGetNodes(raw, numNodes=n)
        assert not int(error)
        kernels = 0
        for node in nodes:
            error, kind = cudart.cudaGraphNodeGetType(node)
            assert not int(error)
            kernels += kind == cudart.cudaGraphNodeType.cudaGraphNodeTypeKernel
        kernels_by_capture[id(capture)].append(kernels)

    capture_hook = register_graph_capture_end_hook(count_kernel_nodes)
    real_replays = []
    original = BreakableCUDAGraphCapture.replay

    def counted(graph):
        real_replays.append(id(graph))
        return original(graph)

    BreakableCUDAGraphCapture.replay = counted
    checkpoint = os.environ["ISOEXEC_GLM53_SLICE"]
    raw = json.loads(Path(checkpoint, "config.json").read_text())
    kw = dict(
        max_model_len=2048,
        max_num_seqs=16,
        max_num_batched_tokens=256,
        kv_cache_memory_bytes=2 * 2**30,
        enable_prefix_caching=True,
        seed=42,
        gpu_memory_utilization=0.8,
        disable_log_stats=False,
        cudagraph_metrics=True,
        compilation_config=dict(
            mode=0, cudagraph_mode="FULL_AND_PIECEWISE", cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32, 64, 128, 256]
        ),
    )
    kw = register_native(
        ModelSource("isoexec.models.glm5_3_flash"),
        raw,
        checkpoint=checkpoint,
        engine_kwargs=kw,
        cudagraph_mode="FULL_AND_PIECEWISE",
        enable_chunked_prefill=True,
    )
    assert kw["enable_prefix_caching"] and kw["enable_chunked_prefill"]
    llm = LLM(**kw)
    start = len(real_replays)
    g = torch.Generator().manual_seed(41)
    tokens = lambda n: torch.randint(32, 150000, (n,), generator=g).tolist()
    shared = tokens(192)
    priming = shared + tokens(131)
    prompts = [shared + tokens(61), shared + tokens(129)]
    params = SamplingParams(temperature=0, max_tokens=9, ignore_eos=True, logprobs=1)

    def generate(ps):
        outputs = llm.generate([{"prompt_token_ids": p} for p in ps], params, use_tqdm=False)
        results = []
        hits = []
        for o in outputs:
            ids = list(o.outputs[0].token_ids)
            bits = [
                struct.unpack("I", struct.pack("f", l[t].logprob))[0] for t, l in zip(ids, o.outputs[0].logprobs)
            ]
            results.append((ids, bits))
            hits.append(o.num_cached_tokens)
        return results, hits

    _, first = generate([priming])
    warm, hits = generate(prompts)
    assert llm.reset_prefix_cache()
    cold, cold_hits = generate(prompts)
    again, again_hits = generate(prompts)
    print(
        "GLM_APC",
        dict(
            first=first,
            warm=hits,
            after_reset=cold_hits,
            again=again_hits,
            real_piecewise_replays=len(real_replays) - start,
            census=str(census),
        ),
        flush=True,
    )
    assert (
        first == [0]
        and all(n >= 192 for n in hits)
        and any(n == 0 for n in cold_hits)
        and all(n >= 192 for n in again_hits)
    )
    print("GLM_RESULTS", json.dumps(dict(warm=warm, cold=cold, again=again)), flush=True)
    capture_hook.remove()
    kernel_counts = [kernels_by_capture[key] for key in real_replays[start:]]
    print("GLM_PIECEWISE_KERNEL_NODES", kernel_counts, flush=True)
    assert kernel_counts and all(sum(nodes) > 0 for nodes in kernel_counts)
    oracle_results = []
    oracle = glm.GlmModel.load(checkpoint, deployment=config.deployment_from_env())
    with torch.inference_mode():
        for p, (ids, bits) in zip(prompts, warm):
            full = torch.tensor(p + ids, device="cuda")[None]
            logits = oracle.forward_train(full).logits[len(p) - 1 : len(p) - 1 + len(ids)]
            target = torch.tensor(ids, device="cuda")
            expected = oracle.logprobs(logits, target).float().view(torch.int32).tolist()
            oracle_results.append((logits.float().argmax(-1).tolist(), [x % 2**32 for x in expected]))
    print("GLM_ORACLE", json.dumps(oracle_results), flush=True)
    assert oracle_results == warm == cold == again
    print(
        "GLM_APC PASS: cached, cold, reset and full trainer oracle match token and float32 logprob bits",
        flush=True,
    )


if __name__ == "__main__":
    (micro if sys.argv[1:] == ["micro"] else run)()
