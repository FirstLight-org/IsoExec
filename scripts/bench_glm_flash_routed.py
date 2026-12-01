"""Graph-replay the GLM-5.3-Flash checkpoint routed MoE on one B200. Inputs are hidden rows and router logits."""
import argparse
import json
import statistics
from pathlib import Path

import torch
from flashinfer import autotune
from flashinfer.fused_moe import WeightLayout, trtllm_fp8_block_scale_moe
from safetensors import safe_open
from vllm.model_executor.layers.fused_moe.experts.trtllm_fp8_moe import prepare_deepseek_fp8_x_sf
from vllm.model_executor.layers.quantization.utils.flashinfer_utils import _shuffle_deepseek_fp8_moe_weights
from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8

from isoexec.ops.moe.glm_checkpoint_sm100 import ue8m0 as moe
from isoexec.ops.moe.router_sm100.ops import GROUPED, route_fused, route_select_only
from bench_glm_flash_sparse import capture


def run(checkpoint, batches, layer):
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = f"model.language_model.layers.{layer}.mlp."

    def weight(name):
        key = prefix + name
        with safe_open(checkpoint / index[key], framework="pt") as f:
            return f.get_tensor(key).cuda()

    router, bias = weight("gate.weight"), weight("gate.e_score_correction_bias").float()
    experts, hidden = router.shape
    def expert(e):
        group = "shared_experts" if e == experts else f"experts.{e}"
        return tuple((weight(f"{group}.{p}.weight"), weight(f"{group}.{p}.weight_scale_inv"))
                     for p in ("gate_proj", "up_proj", "down_proj"))

    packed = moe.PackedExperts.pack(expert, range(experts + 1))
    gate_up, gate_up_sf, down, down_sf = [], [], [], []
    for e in range(experts):
        (gw, gs), (uw, us), (dw, ds) = expert(e)
        gate_up.append(torch.cat((uw, gw)))
        gate_up_sf.append(torch.cat((us, gs)))
        down.append(dw)
        down_sf.append(ds)
    gate_up, gate_up_sf, down, down_sf = map(torch.stack, (gate_up, gate_up_sf, down, down_sf))
    inter = down.shape[-1]
    # Already in [up, gate] order, as after vLLM's swap_w13_to_w31.
    gate_up, down = _shuffle_deepseek_fp8_moe_weights(gate_up, down)
    clamp = torch.full((experts,), 10., device="cuda")
    for m in batches:
        x = torch.randn(m, hidden, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(m)).cuda()
        def make_logits():
            return route_fused(x, router, routing=GROUPED, top_k=8, expert_bias=bias, routed_scale=2.5,
                               return_logits=True)[2].contiguous()
        logits = make_logits()
        if x.dtype != torch.bfloat16 or logits.dtype != torch.float32:
            raise ValueError("both arms require BF16 hidden states and FP32 router logits")
        def iso(glue="native"):
            ids, prob = route_select_only(logits, routing=GROUPED, top_k=8, expert_bias=bias, routed_scale=2.5)
            return moe.forward_routed(x, ids, prob, packed, shared=False, glue=glue)
        def native():
            q, sf = per_token_group_quant_fp8(x, 128, use_ue8m0=False)
            o = trtllm_fp8_block_scale_moe(logits, bias, q, prepare_deepseek_fp8_x_sf(q, sf), gate_up, gate_up_sf, down,
                                          down_sf, experts, 8, 1, 1, inter, 0, experts, 2.5, routing_method_type=2,
                                          gemm1_clamp_limit=clamp, tune_max_num_tokens=max(8192, m),
                                          use_shuffled_weight=True, weight_layout=WeightLayout.BlockMajorK)
            return o[0] if isinstance(o, (list, tuple)) else o
        # Profile native tactics outside capture and timing for this measured token bucket.
        with autotune(tuning_buckets=(m,), round_up=True):
            native()
        pair = [capture(iso), capture(native)]
        for iteration in range(2):
            if iteration:
                x.copy_(torch.randn(x.shape, dtype=x.dtype, generator=torch.Generator().manual_seed(m + 1)).cuda())
                logits.copy_(make_logits())
            reference = iso("triton")
            for graph, _ in pair:
                graph.replay()
            torch.cuda.synchronize()
            actual, other = (entry[1] for entry in pair)
            if other.shape != x.shape or other.dtype != x.dtype or not torch.isfinite(other).all().item():
                raise RuntimeError("native output must be finite BF16 hidden states")
            mismatch = (actual.view(torch.int16) != reference.view(torch.int16)).sum().item()
            diff = actual.float() - other.float()
            print(json.dumps(dict(tokens=m, input=iteration, policy_mismatch=mismatch, native_max_abs=diff.abs().max().item(),
                                  native_rel_l2=(diff.norm() / other.float().norm().clamp_min(1e-20)).item())), flush=True)
            if mismatch:
                raise RuntimeError("routed output differs from the reference implementation of the same schedule")
        samples = [[], []]
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        for trial in range(9):
            for idx in (trial % 2, 1 - trial % 2):
                start.record()
                for _ in range(10):
                    pair[idx][0].replay()
                end.record()
                end.synchronize()
                samples[idx].append(start.elapsed_time(end) * 100)
        iso_us, native_us = map(statistics.median, samples)
        print(json.dumps(dict(tokens=m, iso_us=iso_us, vllm_backend_us=native_us, iso_over_native=iso_us / native_us,
                              backend="FlashInfer trtllm_fp8_block_scale_moe", layout="BlockMajorK", autotune=True,
                              iso_round_us=samples[0], native_round_us=samples[1], ep=1, shared=False)), flush=True)
        del pair


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--tokens", type=int, nargs="+", default=[8, 64, 256, 1024, 4096, 8192])
    parser.add_argument("--layer", type=int, default=3)
    args = parser.parse_args()
    run(args.checkpoint, args.tokens, args.layer)
