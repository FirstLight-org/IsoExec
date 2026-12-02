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


def run(*, checkpoint=None, member_mode=None, gsm_inputs=None, requests=16, kda_mode=None, length_mode=None,
        kda_prefill=None, persistent_moe=False, kda_roots=False, max_batched_tokens=256, gsm_waves=1,
        ablate_kda_root=False, o_control_tree=None, kda_convolution=False, kda_input_gemm=False,
        expect_sparse_backing=False, kda_publication=False):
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
    from vllm.v1.core.sched.scheduler import Scheduler
    from isoexec.ops.attention.glm_kpool_sm100 import engine as sparse

    backing_blocks = []
    if expect_sparse_backing:
        original_bind = sparse.bind

        def checked_bind(planes, *, fp8):
            pool = original_bind(planes, fp8=fp8)
            assert pool is not None
            for name, layer in planes.items():
                operand = getattr(pool, name)
                assert operand.data_ptr() == layer.kv_cache.data_ptr() and operand.is_contiguous()
            backing_blocks.append(pool.num_blocks)
            return pool

        sparse.bind = checked_bind

    member_calls, scheduler_frames = [], []
    def track(name, fn):
        def wrapped(*args, **kwargs):
            table = args[0] if name == "causal" else args[3]
            member_calls.append((name, table.shape[0], table.shape[1], torch.cuda.is_current_stream_capturing()))
            return fn(*args, **kwargs)
        return wrapped
    if member_mode:
        sparse.select = track("scored", sparse.select)
        if hasattr(sparse, "causal_members"):
            sparse.causal_members = track("causal", sparse.causal_members)
        schedule = Scheduler.schedule
        def traced_schedule(self, *args, **kwargs):
            output = schedule(self, *args, **kwargs)
            scheduler_frames.append(list(output.num_scheduled_tokens.values()))
            return output
        Scheduler.schedule = traced_schedule

    kda_calls = []
    convolution_calls = []
    if kda_mode:
        from isoexec.ops.kda.glm_sm100 import ops as kda_ops
        def trace_kda(name, fn):
            def run_step(q, *args, **kwargs):
                capturing = torch.cuda.is_current_stream_capturing()
                kda_calls.append((name, q.shape[0], capturing))
                if kda_convolution:
                    window, taps = kwargs["convolution"]
                    convolution_calls.append((q.shape[0], capturing, window.stride(0), taps.dtype == torch.float32))
                return fn(q, *args, **kwargs)
            return run_step
        kda_ops.decode_step = trace_kda("explicit", kda_ops.decode_step)
        kda_ops.decode_step_fused = trace_kda("fused", kda_ops.decode_step_fused)
    length_calls = []
    if length_mode:
        from isoexec.ops.attention.glm_kpool_sm100 import absorbed
        original_decode = absorbed.glm_abs_decode
        def traced_decode(q, *args, **kwargs):
            lengths = kwargs.get("member_lengths")
            mode = "live" if lengths is not None else "fixed"
            if lengths is not None:
                assert lengths.is_cuda and lengths.dtype == torch.int32 and lengths.shape == (q.shape[0],)
            length_calls.append((mode, q.shape[0], torch.cuda.is_current_stream_capturing()))
            return original_decode(q, *args, **kwargs)
        absorbed.glm_abs_decode = traced_decode

    expert_calls = []
    if persistent_moe:
        from isoexec.models.glm5_3_flash.bf16_mega import BoundExperts
        expert_forward = BoundExperts.__call__
        def trace_experts(bank, x):
            expert_calls.append((x.shape[0], torch.cuda.is_current_stream_capturing(), bank.workspace.world,
                                 bank.workspace.cap, bank.schedule.gate_segments))
            return expert_forward(bank, x)
        BoundExperts.__call__ = trace_experts

    packed_inputs, input_gemms = [], []
    if kda_input_gemm:
        from contextvars import ContextVar
        from isoexec.ops.kda.glm_sm100 import engine as kda_engine
        from isoexec.ops.mm.deepgemm_sm100 import segtree

        current_input = ContextVar("kda_packed_input", default=None)
        original_input, original_chain = kda_engine._packed_input_projection, segtree.linear

        def trace_input(shard, x):
            packed_inputs.append((x.shape[0], torch.cuda.is_current_stream_capturing()))
            previous = current_input.set(shard.w_in_aligned)
            try:
                return original_input(shard, x)
            finally:
                current_input.reset(previous)

        def trace_input_chain(x, weight, segments, **kwargs):
            current = current_input.get()
            if current is not None:
                assert weight is current and segments == 1 and kwargs.get("noswap") is False
                input_gemms.append((x.shape[0], torch.cuda.is_current_stream_capturing()))
            return original_chain(x, weight, segments, **kwargs)

        kda_engine._packed_input_projection, segtree.linear = trace_input, trace_input_chain
    root_calls, projection_calls = [], []
    if kda_roots:
        from contextvars import ContextVar
        from isoexec.ops.kda.glm_sm100 import engine as kda_engine
        from isoexec.ops.mm.deepgemm_sm100 import segtree

        inside_kda = ContextVar("inside_kda_o", default=False)
        original_o, onchip = kda_engine.o_proj_leaves, segtree.leaf_linear
        def scoped_o(x, weight, leaves, root_fp32):
            projection_calls.append((x.shape[0], leaves, torch.cuda.is_current_stream_capturing()))
            previous = inside_kda.set(True)
            try:
                return original_o(x, weight, leaves, root_fp32)
            finally:
                inside_kda.reset(previous)
        def trace_root(x, w, leaves, **kwargs):
            if inside_kda.get():
                root_calls.append((x.shape[0], leaves, str(kwargs["out_dtype"]), torch.cuda.is_current_stream_capturing()))
            return onchip(x, w, leaves, **kwargs)
        kda_engine.o_proj_leaves = scoped_o
        segtree.leaf_linear = trace_root

    publication = {"direct_records": 0, "staged_records": 0, "calls": 0}
    if kda_publication:
        from unittest.mock import patch
        from isoexec.ops.kda.glm_sm100 import ops as kda_ops
        from isoexec.ops.kda.glm_sm100 import record_layout

        prefill = kda_ops.prefill
        def observe_prefill(q, k, v, g, beta, cu, state, si, so=None, **kwargs):
            def call():
                return prefill(q, k, v, g, beta, cu, state, si, so, **kwargs)
            if torch.cuda.is_current_stream_capturing() or (
                    publication["direct_records"] and publication["staged_records"]):
                return call()
            source = si.tolist()
            destination = source if so is None else so.tolist()
            mask = kwargs.get("has_initial")
            active = [s >= 0 and (enabled is True) for s, enabled in
                      zip(source, mask.tolist() if mask is not None else [True] * len(source))]
            length = (cu[1:] - cu[:-1]).tolist()
            pos_field = record_layout.REC["POS"]
            positions = state.data[:, 0, pos_field:pos_field+4].view(torch.int32).flatten()
            before = positions.index_select(0, si.clamp_min(0).long()).tolist()
            # Observe the actual private carry allocated by the ordinary production call.
            # Keep just this allocation alive until its completion word is copied to the host.
            expected = (len(source), q.shape[1], kda_ops.extension().carry_bytes())
            allocate = torch.empty
            observed = []
            def keep_carry(*args, **kwargs):
                buffer = allocate(*args, **kwargs)
                if buffer.dtype == torch.uint8 and tuple(buffer.shape) == expected:
                    observed.append(buffer)
                return buffer
            with patch.object(torch, "empty", keep_carry):
                result = call()
            assert len(observed) == 1
            flags = observed[0][:, :, -16:-12].view(torch.int32).squeeze(-1).tolist()
            readers = {idx for idx, enabled in zip(source, active) if enabled}
            for i, dst in enumerate(destination):
                end = length[i] + (before[i] if active[i] else 0)
                if dst < 0 or not length[i] or end % 64 == 0:
                    continue
                direct = dst not in readers and destination.count(dst) == 1
                assert flags[i] == [int(direct)] * q.shape[1], (source, destination, length, active, flags[i])
                publication["direct_records" if direct else "staged_records"] += 1
            publication["calls"] += 1
            return result
        kda_ops.prefill = observe_prefill

    prefill_calls = []
    if kda_prefill:
        from isoexec.ops.gdn.conv_sm100 import ops as conv_ops
        varlen = conv_ops.varlen
        def trace_conv(x, *args, **kwargs):
            if kwargs.get("conv_state") is not None:
                source = "packed" if x.stride(0) > x.shape[1] else "explicit"
                prefill_calls.append((source, x.shape[0], torch.cuda.is_current_stream_capturing()))
            return varlen(x, *args, **kwargs)
        conv_ops.varlen = trace_conv

    # This diagnostic runs two O evaluators in one live TP1 engine. Its captured
    # decode shapes must use the same evaluator, so waves can switch eager prefill independently.
    control_source_hash = None
    active_o = "onchip"
    qualified_o_rows = []
    if ablate_kda_root:
        from isoexec.ops.kda.glm_sm100 import engine as kda_engine
        import hashlib
        import importlib.util
        import sys

        control_file = Path(o_control_tree) / "isoexec/ops/kda/glm_sm100/engine.py"
        control_source_hash = hashlib.sha256(control_file.read_bytes()).hexdigest()
        assert control_source_hash == "2835efef2d942469b445d9d75594380f4ead987653fe79115108dacefac876e5"
        spec = importlib.util.spec_from_file_location("isoexec.ops.kda.glm_sm100._control_engine", control_file)
        control_module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = control_module
        spec.loader.exec_module(control_module)
        control_o = control_module.o_proj_leaves

        production_o = kda_engine.o_proj_leaves

        def paired_o(x, w, leaves, root_fp32):
            m, k = x.shape
            assert leaves == 8 and not root_fp32
            if m < 256:
                return production_o(x, w, leaves, root_fp32)
            assert not torch.cuda.is_current_stream_capturing(), "qualifying rows captured before wave selection"
            qualified_o_rows.append(m)
            if active_o == "onchip":
                return production_o(x, w, leaves, root_fp32)
            return control_o(x, w, leaves, root_fp32)
        kda_engine.o_proj_leaves = paired_o

    checkpoint = checkpoint or os.environ["ISOEXEC_GLM53_SLICE"]
    raw = json.loads(Path(checkpoint, "config.json").read_text())
    kw = dict(
        max_model_len=2048,
        max_num_seqs=requests,
        max_num_batched_tokens=max_batched_tokens,
        kv_cache_memory_bytes=(24 if requests > 64 else 12 if requests > 16 else 2) * 2**30,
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
    priming = shared + tokens(max(131, max_batched_tokens + 67 - len(shared)))
    prompts = [shared + tokens(61), shared + tokens(129)]
    params = SamplingParams(temperature=0, max_tokens=9, ignore_eos=True, logprobs=1)

    def generate(ps, sampling=None):
        outputs = llm.generate([{"prompt_token_ids": p} for p in ps], sampling or params, use_tqdm=False)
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
    if member_mode:
        # The cold priming prompt alone exceeds the token budget. Observe its scheduling frames.
        assert any(max(frame, default=0) == max_batched_tokens for frame in scheduler_frames), scheduler_frames
    print("GLM_RESULTS", json.dumps(dict(warm=warm, cold=cold, again=again)), flush=True)
    if gsm_inputs:
        import hashlib

        rows = json.loads(Path(gsm_inputs).read_text())["prompts"][:requests]
        math_prompts = [row["ids"] for row in rows]
        assert len(math_prompts) == requests
        import pynvml
        from time import perf_counter

        pynvml.nvmlInit()
        uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
        device = pynvml.nvmlDeviceGetHandleByUUID("GPU-" + uuid.removeprefix("GPU-"))

        def exclusive():
            return all(p.pid == os.getpid() for p in pynvml.nvmlDeviceGetComputeRunningProcesses(device))

        # The decode lifetime allows the scheduler to accumulate requests as it admits token-budgeted prefills.
        gsm_params = SamplingParams(temperature=0, max_tokens=32, ignore_eos=True, logprobs=1)
        # The exact production engine qualifies its bound operators on a full B128 wave.
        # Evidence-only wrappers are removed from both timed arms to preserve equal instrumentation.
        qualified_hash = None
        if ablate_kda_root and (kda_roots or persistent_moe):
            assert llm.reset_prefix_cache()
            start_frame = len(scheduler_frames)
            start_expert, start_roots = len(expert_calls), len(root_calls)
            qualified, hits = generate(math_prompts, gsm_params)
            torch.cuda.synchronize()
            qualified_hash = hashlib.sha256(json.dumps(qualified).encode()).hexdigest()
            assert not any(hits) and max(map(len, scheduler_frames[start_frame:])) == requests
            if kda_roots:
                assert len(root_calls) > start_roots
                # paired_o looks up production_o at call time.
                production_o = original_o
                segtree.leaf_linear = onchip
            if persistent_moe:
                assert len(expert_calls) > start_expert
                BoundExperts.__call__ = expert_forward
            print("GLM_QUALIFIED_BINDINGS", json.dumps(dict(requests=requests, generated=sum(len(ids) for ids, _ in qualified),
                  output_sha256=qualified_hash, o_onchip_calls=len(root_calls)-start_roots,
                  persistent_moe_calls=len(expert_calls)-start_expert, runtime_source=kda_engine.__file__)), flush=True)
        wave_times, clean_waves, wave_modes, qualifying_counts = [], [], [], []
        seen_hash, seen_schedule = None, None
        # Warm both providers, then alternate AB/BA to balance first/second effects.
        for wave in range(gsm_waves):
            if ablate_kda_root:
                active_o = ("separate", "onchip")[wave] if wave < 2 else ("separate", "onchip", "onchip", "separate")[(wave - 2) % 4]
            wave_modes.append(active_o if ablate_kda_root else "production")
            first_o = len(qualified_o_rows)
            start_frame = len(scheduler_frames)
            assert llm.reset_prefix_cache()
            torch.cuda.synchronize()
            clean = exclusive()
            begun = perf_counter()
            gsm, gsm_hits = generate(math_prompts, gsm_params)
            torch.cuda.synchronize()
            wave_times.append(perf_counter() - begun)
            clean_waves.append(clean and exclusive())
            qualifying_counts.append(len(qualified_o_rows) - first_o)
            if ablate_kda_root:
                assert qualifying_counts[-1] > 0 and qualifying_counts[-1] == qualifying_counts[0]
            gframes = scheduler_frames[start_frame:]
            schedule_hash = hashlib.sha256(json.dumps([gframes, qualified_o_rows[first_o:]]).encode()).hexdigest()
            if ablate_kda_root:
                assert seen_schedule is None or schedule_hash == seen_schedule, "admission or O launch shapes differ across waves"
                seen_schedule = schedule_hash
            max_requests = max(map(len, gframes))
            assert max_requests >= (requests if requests > 64 else min(32, requests)), gframes
            output_hash = hashlib.sha256(json.dumps(gsm).encode()).hexdigest()
            assert qualified_hash is None or output_hash == qualified_hash
            assert seen_hash is None or output_hash == seen_hash
            seen_hash = output_hash
            if ablate_kda_root:
                assert not any(gsm_hits), gsm_hits
        print("GLM_GSM8K", json.dumps(dict(requests=len(gsm), generated=sum(len(ids) for ids, _ in gsm),
              input_sha256=hashlib.sha256(Path(gsm_inputs).read_bytes()).hexdigest(),
              output_sha256=seen_hash, max_scheduled_requests=max_requests, max_batched_tokens=max_batched_tokens,
              cached=gsm_hits, seconds=wave_times[-1], wave_times=wave_times, clean_waves=clean_waves, wave_modes=wave_modes,
              qualifying_counts=qualifying_counts, schedule_sha256=seen_schedule,
              control_source_sha256=control_source_hash, qualified_output_sha256=qualified_hash)), flush=True)
        if ablate_kda_root:
            kda_engine.o_proj_leaves = production_o
    if member_mode:
        seen = {name for name, *_ in member_calls}
        assert seen == {member_mode}, (seen, member_mode, member_calls)
        assert any(capture for *_, capture in member_calls) and any(not capture for *_, capture in member_calls)
        print("GLM_MEMBER_CALLS", json.dumps(dict(mode=member_mode, calls=len(member_calls),
              capture=sum(cap for *_,cap in member_calls),
              page_tables=sorted({w for _,_,w,_ in member_calls}),
              max_rows=max(n for _,n,_,_ in member_calls))), flush=True)
    if kda_roots:
        from collections import Counter
        assert projection_calls and all(leaves == 8 for _, leaves, _ in projection_calls)
        expected = Counter((n, cap) for n, _, cap in projection_calls if n >= 256)
        assert expected and Counter((n, cap) for n, _, _, cap in root_calls) == expected
        assert all(leaves == 8 and dtype == "torch.bfloat16" for _, leaves, dtype, _ in root_calls)
        assert any(cap for _, _, cap in projection_calls) and any(not cap for _, _, cap in projection_calls)
        print("GLM_KDA_ROOTS", json.dumps(dict(calls=len(root_calls), captures=sum(cap for _, _, _, cap in root_calls),
              rows=sorted({n for n, _, _, _ in root_calls}), all_calls=len(projection_calls),
              all_captures=sum(cap for _, _, cap in projection_calls))), flush=True)
    if kda_publication:
        assert publication["direct_records"] and publication["staged_records"], publication
        print("GLM_KDA_RECORD_PUBLICATION", json.dumps(publication), flush=True)
    if kda_input_gemm:
        threshold = kda_engine.IN_ONCHIP_MIN_ROWS
        assert input_gemms and input_gemms == [call for call in packed_inputs if call[0] >= threshold]
        assert any(rows < threshold for rows, _ in packed_inputs)
        print("GLM_KDA_INPUT_GEMM", json.dumps(dict(calls=len(input_gemms),
              captures=sum(cap for _, cap in input_gemms), rows=sorted({n for n, _ in input_gemms}),
              all_calls=len(packed_inputs), all_rows=sorted({n for n, _ in packed_inputs}))), flush=True)
    if kda_prefill:
        assert {mode for mode, _, _ in prefill_calls} == {kda_prefill}, prefill_calls
        assert max(rows for _, rows, _ in prefill_calls) >= 128
        print("GLM_KDA_PREFILL", json.dumps(dict(mode=kda_prefill, calls=len(prefill_calls),
              captures=sum(cap for _, _, cap in prefill_calls), rows=sorted({rows for _, rows, _ in prefill_calls}))))
    if kda_mode:
        assert {mode for mode, _, _ in kda_calls} == {kda_mode}, kda_calls
        assert any(cap for _, _, cap in kda_calls), kda_calls
        print("GLM_KDA_DECODE", json.dumps(dict(mode=kda_mode, calls=len(kda_calls),
              captures=sum(cap for _,_,cap in kda_calls), rows=sorted({n for _,n,_ in kda_calls}))), flush=True)
    if kda_convolution:
        assert kda_calls and len(convolution_calls) == len(kda_calls)
        assert {capture for _, capture, _, _ in convolution_calls} == {False, True}
        assert all(fp32 for _, _, _, fp32 in convolution_calls)
        print("GLM_KDA_CONV_ROW", json.dumps(dict(calls=len(convolution_calls),
              captures=sum(cap for _, cap, _, _ in convolution_calls),
              rows=sorted({n for n, _, _, _ in convolution_calls}),
              physical_page_strides=sorted({s for _, _, s, _ in convolution_calls}))), flush=True)
    if length_mode:
        assert {mode for mode, _, _ in length_calls} == {length_mode}
        assert any(cap for _, _, cap in length_calls)
        print("GLM_LEAF_LENGTH", json.dumps(dict(mode=length_mode, calls=len(length_calls),
              captures=sum(cap for _,_,cap in length_calls), rows=sorted({n for _,n,_ in length_calls}))), flush=True)
    if persistent_moe:
        assert expert_calls and {capture for _, capture, *_ in expert_calls} == {False, True}
        assert {leaves for *_, leaves in expert_calls} == {2}
        print("GLM_PERSISTENT_MOE", json.dumps(dict(calls=len(expert_calls), captures=sum(row[1] for row in expert_calls),
              max_rows=max(row[0] for row in expert_calls), workspace=sorted({row[2:] for row in expert_calls}))), flush=True)
    capture_hook.remove()
    kernel_counts = [kernels_by_capture[key] for key in real_replays[start:]]
    print("GLM_PIECEWISE_KERNEL_NODES", kernel_counts, flush=True)
    assert kernel_counts and all(sum(nodes) > 0 for nodes in kernel_counts)
    oracle_results = []
    oracle = glm.GlmModel.load(checkpoint, deployment=config.deployment_from_env(config.geometry(raw)))
    with torch.inference_mode():
        for p, (ids, bits) in zip(prompts, warm):
            full = torch.tensor(p + ids, device="cuda")[None]
            logits = oracle.forward_train(full).logits[len(p) - 1 : len(p) - 1 + len(ids)]
            target = torch.tensor(ids, device="cuda")
            expected = oracle.logprobs(logits, target).float().view(torch.int32).tolist()
            oracle_results.append((logits.float().argmax(-1).tolist(), [x % 2**32 for x in expected]))
    if expect_sparse_backing:
        assert backing_blocks
        print("GLM_SPARSE_CACHE_BACKING", json.dumps(dict(planes=4, physical_blocks=backing_blocks)), flush=True)
    print("GLM_ORACLE", json.dumps(oracle_results), flush=True)
    assert oracle_results == warm == cold == again
    print(
        "GLM_APC PASS: cached, cold, reset and full trainer oracle match token and float32 logprob bits",
        flush=True,
    )


if __name__ == "__main__":
    (micro if sys.argv[1:] == ["micro"] else run)()
