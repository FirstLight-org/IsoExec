"""Official rank-local KDA A/B through O, using stock vLLM forward, _forward and FlashKDA on B200."""

import argparse
import json
from pathlib import Path
import random
import statistics
from types import MethodType, SimpleNamespace

import torch

from bench_glm_flash_bf16_attention import cupti_breakdown, rel_error
from bench_glm_flash_bf16_attention_kda_serving import layer
from bench_glm_flash_sparse import device_occupancy
from isoexec.ops.kda.glm_sm100 import engine, ops


def metadata(lengths, slots, prefill):
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    cpu = torch.tensor(lengths, dtype=torch.int32)
    cu = torch.cat((cpu.new_zeros(1), cpu.cumsum(0).int())).cuda()
    chunks = ((cpu + 7) // 8).tolist()
    batch_ids = torch.arange(len(lengths), dtype=torch.int32).repeat_interleave(torch.tensor(chunks)).cuda()
    offsets = torch.tensor(
        [i for chunks_i in chunks for i in range(chunks_i)], dtype=torch.int32, device="cuda"
    )
    launch = dict(
        tot=len(offsets),
        mlist=batch_ids,
        mlist_len=len(batch_ids),
        offsetlist=offsets,
        batch_ptr=batch_ids,
        token_chunk_offset_ptr=offsets,
    )
    b, n = len(lengths), sum(lengths)
    return GDNAttentionMetadata(
        num_prefills=b if prefill else 0,
        num_prefill_tokens=n if prefill else 0,
        num_decodes=0 if prefill else b,
        num_decode_tokens=0 if prefill else b,
        num_actual_tokens=n,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        non_spec_state_indices_tensor=slots,
        has_initial_state=torch.zeros_like(slots, dtype=torch.bool) if prefill else None,
        non_spec_query_start_loc=cu,
        nums_dict={8: launch},
        batch_ptr=batch_ids,
        token_chunk_offset_ptr=offsets,
    )


def native_layer(model, batch, max_tokens):
    import vllm._flashkda_C  # noqa: F401 -- registers torch.ops._flashkda_C
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    from vllm.model_executor.layers.utils import dispatch_unquantized_gemm
    from vllm.models.glm5next.common.kda import Glm5NextLinearAttention, _resolve_kda_prefill_backend
    from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated
    from vllm.v1.worker.workspace import init_workspace_manager

    h, d, w = model.heads, model.heads * 128, model.w
    b = batch
    gemm = dispatch_unquantized_gemm("auto")

    def linear(weight):
        return lambda x: (gemm(None, x, weight, None), None)

    merged = torch.cat([w.q_proj, w.k_proj, w.v_proj, w.b_proj, w.f_a_proj, w.g_a_proj])
    conv = torch.cat([w.q_conv, w.k_conv, w.v_conv])
    layout = is_conv_state_dim_first()
    conv_cache = merged.new_zeros((b + 1, 3 * d, 3) if layout else (b + 1, 3, 3 * d))
    state = torch.zeros(b + 1, h, 128, 128, device="cuda", dtype=torch.float32)
    state_spec = ((b, h, 128, 128), torch.float32)
    ws = torch.ops._flashkda_C.get_workspace_size(max_tokens, h, b)
    init_workspace_manager(torch.device("cuda"))
    lb = model.g.linear_gate_lower_bound
    backend = _resolve_kda_prefill_backend("auto", 128, torch.bfloat16, lb)
    assert backend == "flashkda", backend
    norm = SimpleNamespace(weight=w.o_norm, bias=None, activation="sigmoid", eps=1e-5)
    native = SimpleNamespace(
        prefix="rank_local_kda",
        head_dim=128,
        local_num_heads=h,
        local_projection_size=d,
        in_proj_qkvbfg_a=linear(merged),
        f_b_proj=linear(w.f_b_proj),
        g_b_proj=linear(w.g_b_proj),
        o_proj=linear(w.o_proj),
        o_norm=MethodType(FusedRMSNormGated.forward_cuda, norm),
        _merged_conv_weight=conv,
        q_conv1d=SimpleNamespace(bias=None),
        _conv_state_dim_first=layout,
        kda_lower_bound=lb,
        kda_safe_gate=True,
        A_log=w.A_log.view(1, 1, h, 1),
        dt_bias=w.dt_bias,
        kv_cache=(conv_cache, state),
        kda_prefill_backend=backend,
        _checkpoint_exporter=None,
        _flashkda_buffer_specs=(
            state_spec,
            state_spec,
            ((ws,), torch.uint8),
            ((1, max_tokens, h, 128), torch.bfloat16),
        ),
    )
    native.forward = MethodType(Glm5NextLinearAttention.forward, native)
    native._forward = MethodType(Glm5NextLinearAttention._forward, native)
    native._flashkda_prefill = MethodType(Glm5NextLinearAttention._flashkda_prefill, native)
    return native, gemm.__name__


@torch.inference_mode()
def main():
    from vllm.forward_context import override_forward_context

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--heads", required=True, type=int, choices=(16, 8))
    p.add_argument("--phase", choices=("prefill", "decode"), required=True)
    p.add_argument("--batch", default=8, type=int)
    p.add_argument("--tokens", default=128, type=int, help="per-request prefill length")
    p.add_argument("--rounds", default=9, type=int)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--graph", action="store_true", help="capture full plain-decode rank-local calls")
    p.add_argument("--decode-history-seed", type=int, help="sample deterministic initial request lengths for decode")
    p.add_argument("--decode-history-range", nargs=2, type=int, metavar=("MIN", "MAX"), default=(1, 191))
    a = p.parse_args()
    lo, hi = a.decode_history_range
    if not 1 <= lo <= hi:
        p.error("--decode-history-range needs 1 <= MIN <= MAX")
    if a.decode_history_seed is not None and a.phase != "decode":
        p.error("--decode-history-seed needs --phase decode")
    if min(a.batch, a.tokens, a.rounds) < 1:
        p.error("batch, tokens and rounds must be positive")
    if a.graph and a.phase != "decode":
        p.error("--graph measures plain decode")
    torch.manual_seed(558)
    model = layer(a.checkpoint, a.heads)
    slots = torch.arange(1, a.batch + 1, dtype=torch.int32, device="cuda")
    lengths = [a.tokens] * a.batch if a.phase == "prefill" else [1 + i % 64 for i in range(a.batch)]
    if a.decode_history_seed is not None:
        rng = random.Random(a.decode_history_seed)
        lengths = [rng.randint(lo, hi) for _ in range(a.batch)]
    native, gemm = native_layer(model, a.batch, sum(lengths))
    shard = model._shard(False)
    pool = model.allocate(a.batch + 1)

    def calls(lens, prefill):
        m = metadata(lens, slots, prefill)
        x = torch.randn(sum(lens), model.g.hidden, device="cuda", dtype=torch.bfloat16)
        batch = engine.EngineBatch(m.non_spec_query_start_loc, slots, m.has_initial_state, not prefill, 0)
        context = SimpleNamespace(attn_metadata={native.prefix: m})

        def stock():
            with override_forward_context(context):
                return native.forward(x, None)

        return dict(isoexec=lambda: engine.forward(shard, x, batch, pool), native=stock)

    pair = calls(lengths, True)

    def check_outputs():
        y, z = (fn() for fn in pair.values())
        state = ops.record_state(pool.rec, slots)
        conv = native.kv_cache[0] if native._conv_state_dim_first else native.kv_cache[0].transpose(1, 2)
        checks = {
            "output_relative_l2": rel_error(y, z),
            "state_relative_l2": rel_error(state, native.kv_cache[1][1:].transpose(-1, -2)),
            "conv_relative_l2": rel_error(pool.conv[1:], conv[1:]),
            "local_dtypes": [str(y.dtype), str(z.dtype)],
        }
        assert all(torch.isfinite(t).all().item() for t in (y, z, state))
        assert max(checks[k] for k in ("output_relative_l2", "state_relative_l2", "conv_relative_l2")) < 0.05, (
            checks
        )
        return checks

    results = {"prefill": check_outputs()}
    if a.phase == "decode":
        pair = calls([1] * a.batch, False)
        with torch.cuda.nvtx.range("glm_kda_matched_decode"):
            results["decode"] = check_outputs()
    graphs, graph_outputs = {}, {}
    if a.graph:
        for name, fn in pair.items():
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_outputs[name] = fn()
            graphs[name] = graph
        for graph in graphs.values():
            graph.replay()
        results["graph_output_relative_l2"] = rel_error(graph_outputs["isoexec"], graph_outputs["native"])
        assert results["graph_output_relative_l2"] < 0.05
    replays = 8 if a.graph else 1
    active = device_occupancy()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    samples = {n: [] for n in pair}
    clean = []
    for i in range(a.rounds):
        busy = active()
        for n in pair if i % 2 == 0 else reversed(pair):
            events[0].record()
            if a.graph:
                for _ in range(replays):
                    graphs[n].replay()
            else:
                pair[n]()
            events[1].record()
            events[1].synchronize()
            samples[n].append(1000 * events[0].elapsed_time(events[1]) / replays)
        clean.append(not (busy or active()))
    profiles = {}
    if a.profile:
        for n, fn in pair.items():
            busy = active()
            profiles[n] = cupti_breakdown(fn, None)
            profiles[n]["clean"] = not (busy or active())
    print(
        json.dumps(
            dict(
                checkpoint=str(a.checkpoint),
                layer=0,
                rank=0,
                heads=a.heads,
                batch=a.batch,
                phase=a.phase,
                prompt_lengths=lengths,
                scope="stock vLLM/explicit CUDA RMSNorm through local BF16 O vs IsoExec FP32 subtree",
                inference_mode=torch.is_inference_mode_enabled(),
                isoexec_operands="fused decode" if shard.w_in is not None else "explicit",
                native_linear=gemm,
                prefill_backend=native.kda_prefill_backend,
                checkpoint_export=False,
                cross_provider=results,
                graph=a.graph,
                repetitions_per_interval=replays,
                rounds_us=samples,
                clean=clean,
                cupti=profiles,
                median_us={
                    n: statistics.median([v for v, c in zip(vals, clean) if c]) if any(clean) else None
                    for n, vals in samples.items()
                },
            )
        )
    )


if __name__ == "__main__":
    main()
