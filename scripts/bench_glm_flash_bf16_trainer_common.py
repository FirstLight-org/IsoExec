"""Isolate trainable GLM BF16 boundaries with each recipe's real provider and TP token layout.

Launch one arm at a time with torchrun, including TP1. --check-imports runs without a GPU.
Each forward and full adjoint is checked at sampled coordinates before recording synchronized timings.
"""
import argparse
from dataclasses import dataclass
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import time

import torch
import torch.distributed as dist

from isoexec.models.glm5_3_flash import config, layers

SITES = ("embedding", "hyperhead", "mhc", "rms", "lm_head", "sampled_logprob")


def native_imports():
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel.layers import VocabParallelEmbedding, ColumnParallelLinear
    from megatron.core.transformer.hyper_connection import HyperConnectionModule
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.extensions.transformer_engine import TENorm
    from skyrl.backends.skyrl_train.distributed.megatron.model_utils import DistributedLogprob
    from skyrl.backends.skyrl_train.patches.megatron.mcore_ext.hyper_connection import RMSNormInputHyperConnectionModule

    return dict(parallel=parallel_state, embed=VocabParallelEmbedding, head=ColumnParallelLinear,
                streams=HyperConnectionModule, mhc=RMSNormInputHyperConnectionModule, config=TransformerConfig, rms=TENorm, logprob=DistributedLogprob)


@dataclass
class Case:
    forward: object
    inputs: tuple
    dy: torch.Tensor
    oracle: object
    provider: str


def relative_errors(got, want):
    if got.shape != want.shape:
        raise ValueError(f"mismatched oracle shapes {got.shape} and {want.shape}")
    delta = got.double() - want.double()
    return {"max_abs": delta.abs().max().item(),
            "relative_l2": (delta.norm() / want.double().norm().clamp_min(1e-12)).item()}


def sample(tensor):
    # Small fixed coordinates across the first and last rows/columns, including partial TP shards.
    flat = tensor.reshape(-1, tensor.shape[-1])
    return flat[torch.tensor([0, flat.shape[0] // 2, flat.shape[0] - 1], device=flat.device)][:, ::max(1, flat.shape[1] // 17)]


def shard(ck, name, first, stop):
    from safetensors import safe_open

    with safe_open(str(ck.root / ck.index[name]), framework="pt", device="cpu") as handle:
        w = handle.get_slice(name)[first:stop]
    if w.dtype != torch.bfloat16:
        raise TypeError(f"{name} is {w.dtype}, expected published BF16 rows")
    return w.cuda()


def build_case(site, arm, n, geom, ck, native, cfg, group):
    world, rank = dist.get_world_size(group), dist.get_rank(group)
    h, v, streams = geom.hidden, geom.vocab_size, geom.hc_mult
    first, end = v * rank // world, v * (rank + 1) // world
    vlo, vhi = (first, end) if arm == "native" else (0, v)
    sp = arm == "native" and world > 1
    sl = slice(rank * n // world, (rank + 1) * n // world) if sp else slice(None)
    def normal(shape, seed):
        gen = torch.Generator(device="cuda").manual_seed(10147 + n + seed)
        return torch.randn(shape, generator=gen, device="cuda").bfloat16()
    if site == "embedding":
        # Duplicate IDs, both ends of the vocab and a frequent ID on every other row.
        t = torch.arange(n, device="cuda")
        k = min(17, n)
        ids = torch.where(t % 2 == 0, 0, (t % k) * (v - 1) // max(1, k - 1))
        full_dy = normal((n, streams, h), 8)
        dy = full_dy[sl]
        if arm == "native":
            mod = native["embed"](v, h, init_method=lambda _: None, reduce_scatter_embeddings=sp,
                                  config=cfg, tp_group=group)
            with torch.no_grad():
                mod.weight.copy_(shard(ck, "model.language_model.embed_tokens.weight", first, end))
            def run():
                x = mod(ids[None]).reshape(-1, 1, h)
                return native["streams"].input_expand(x, streams).view(-1, streams, h)
            w = mod.weight
            provider = "Megatron VocabParallelEmbedding(deterministic_mode=True) + HyperConnectionModule.input_expand"
        else:
            w = ck.get("model.language_model.embed_tokens.weight").requires_grad_()
            run = lambda: layers.embed(w, ids, streams)
            provider = "GLM layers.embed, packed-order FP32 duplicate fold"
        def oracle(y, grads):
            chosen = ids.unique()
            chosen = chosen[(chosen >= vlo) & (chosen < vhi)]
            # For shards without a touched row, confirm one unused row really has zero gradient.
            if not chosen.numel():
                chosen = torch.tensor([vlo], device="cuda")
            want_dw = torch.zeros((chosen.numel(), h), dtype=torch.float32, device="cuda")
            rowdy = full_dy.sum(1)
            for j, token in enumerate(chosen.tolist()):
                for i in (ids == token).nonzero().flatten().tolist():
                    want_dw[j] += rowdy[i].float()
            fw = y[:, 0].detach()
            # A shard may produce rows which are all owned by a peer. Use released rows for those too.
            from safetensors import safe_open
            key = "model.language_model.embed_tokens.weight"
            with safe_open(str(ck.root / ck.index[key]), framework="pt", device="cpu") as reader:
                expected = reader.get_tensor(key).index_select(0, ids[sl].cpu()).cuda()
            return {"output": relative_errors(sample(fw), sample(expected)),
                    "dW": relative_errors(grads[0][chosen - vlo], want_dw.bfloat16())}
        return Case(run, (w,), dy, oracle, provider)
    if site == "hyperhead":
        x = normal((n, streams, h), 4)[sl].contiguous().requires_grad_()
        dy = normal((n, h), 5)[sl]
        if arm == "native":
            run = lambda: native["streams"].output_contract(x.view(-1, 1, streams * h), streams).view(-1, h)
        else:
            run = lambda: layers.hyperhead(x)
        def oracle(y, grads):
            ref = x.detach().float()[:, 0]
            for j in range(1, streams):
                ref = ref + x.detach().float()[:, j]
            expected = (ref / streams).bfloat16()
            return {"output": relative_errors(sample(y), sample(expected)),
                    "dX": relative_errors(grads[0], (dy.float() / streams).bfloat16()[:, None].expand_as(x))}
        return Case(run, (x,), dy, oracle, "Megatron HyperConnectionModule.output_contract" if arm == "native" else "GLM layers.hyperhead")
    if site == "mhc":
        from isoexec.ops.residual.mhc_sm100 import reference
        x = normal((n, streams, h), 41)[sl].contiguous().requires_grad_()
        dy = normal((n, streams, h), 48)[sl]
        params = layers.MhcWeights.from_checkpoint(ck, "model.language_model.layers.0.hc_attn")
        weights = tuple(t.requires_grad_() for t in (params.fn, params.base, params.scale))
        if arm == "native":
            with torch.device("cuda"):
                mod = native["mhc"](cfg, layer_number=1)
            with torch.no_grad():
                mod.mapping_proj.weight.copy_(params.fn)
                mod.bias.copy_(params.base)
                for a, s in zip((mod.alpha_pre, mod.alpha_post, mod.alpha_res), params.scale):
                    a.copy_(s)
            def run():
                residual = x.view(-1, 1, streams * h)
                collapsed, mix, post = mod(residual)
                return mod.fused_h_res_h_post_bda(mix, residual, post, (collapsed, None), 0.0, True,
                                                 cfg.bias_dropout_fusion).view_as(x)
            inputs = (x, mod.mapping_proj.weight, mod.bias, mod.alpha_pre, mod.alpha_post, mod.alpha_res)
        else:
            from isoexec.ops.mm.mm_sm100 import segments
            region = segments.Region(24, segments.TARGET_BATCH)

            def run():
                post, mix, collapsed = layers.mhc_split(x, params, geom, region)
                return layers.mhc_merge(x, collapsed, post, mix)
            inputs = (x, *weights)
        def oracle(y, grads):
            with torch.enable_grad():
                xr, fn, base, scales = [v.detach().float().requires_grad_() for v in (x, *weights)]
                _, post, mix, collapsed, *_ = reference.split_reference(
                    xr, fn, scales, base, rms_eps=geom.rms_norm_eps, hc_eps=geom.hc_eps,
                    iters=geom.hc_sinkhorn_iters, dtype=torch.float32)
                yr = reference.merge_reference(xr, collapsed, post, mix, dtype=torch.float32)
                ans = torch.autograd.grad(yr, (xr, fn, base, scales), dy.float())
            observed = [grads[0], grads[1], grads[2], grads[3] if arm == "isoexec" else torch.cat(grads[3:])]
            return {"output": relative_errors(sample(y), sample(yr)),
                    **{name: relative_errors(got, want) for name, got, want in
                       zip(("dX", "dFn", "dBase", "dScale"), observed, ans)}}
        return Case(run, inputs, dy, oracle, "SkyRL RMSNormInputHyperConnectionModule split+merge"
                    if arm == "native" else "SM100 mHC split+merge, identity middle")
    if site == "rms":
        x = normal((n, h), 1)[sl].contiguous().requires_grad_()
        dy = normal((n, h), 2)[sl]
        weight = ck.get("model.language_model.norm.weight")
        if arm == "native":
            norm = native["rms"](cfg, h, eps=geom.rms_norm_eps)
            with torch.no_grad():
                norm.weight.copy_(weight)
            w, run = norm.weight, lambda: norm(x)
        else:
            w = weight.requires_grad_()
            run = lambda: layers.rms(x, w, geom.rms_norm_eps)
        def oracle(y, grads):
            a, scale, b = x.detach().double(), w.detach().double(), dy.double()
            r = torch.rsqrt(a.square().mean(1, keepdim=True) + geom.rms_norm_eps)
            unit = a * r
            dx = (b * scale - unit * (unit * b * scale).mean(1, keepdim=True)) * r
            return {"output": relative_errors(sample(y), sample(unit * scale)),
                    "dX": relative_errors(sample(grads[0]), sample(dx)),
                    "dW": relative_errors(grads[1], (unit * b).sum(0))}
        return Case(run, (x, w), dy, oracle, "Megatron TENorm(RMSNorm)" if arm == "native" else "GLM layers.rms (two BF16 roundings)")
    if site == "lm_head":
        full_x = normal((n, h), 3)
        x = full_x[sl].contiguous().requires_grad_()
        w = shard(ck, "lm_head.weight", first, end)
        dy = normal((n, end-first), 20 + rank).float()
        if arm == "native":
            head = native["head"](h, v, config=cfg, init_method=lambda _: None, bias=False, gather_output=False,
                                  tp_group=group, skip_weight_param_allocation=True)
            w = torch.nn.Parameter(w)
            run = lambda: head(x.view(-1, 1, h), weight=w)[0].view(n, -1).float()
        else:
            from isoexec.nn import LMHead
            from isoexec.ops.collectives.pik_tp_invariant import _leaf_dtype, _num_leaves
            from isoexec.schema import Axis, Placement
            one, axis = Axis(1, 0), Axis(world, rank, group)
            head = LMHead(vocab=v, hidden=h)
            head.weight = w = torch.nn.Parameter(w)
            leaf_dtype = "fp32" if _leaf_dtype() == torch.float32 else "bf16"
            head.apply_placement(Placement(axis, one, one, one, axis, one, "trainer", _num_leaves(), leaf_dtype),
                                 site="head")
            run = lambda: head(x)
        def oracle(y, grads):
            ix = torch.tensor([0, n - 1], device="cuda")
            cols = torch.tensor([0, (end - first) // 2, end - first - 1], device="cuda")
            expected = full_x[ix].double() @ w[cols].detach().double().T
            dw = dy[:, cols].double().T @ full_x.double()
            # Evaluate just two hidden columns of every local output gradient. Reduce the vocabulary
            # contributions in FP64 in the independent oracle before slicing the native SP rows.
            dx = dy.double() @ w[:, :2].detach().double()
            dist.all_reduce(dx, group=group)
            return {"output": relative_errors(y[ix][:, cols], expected),
                    "dX": relative_errors(grads[0][:, :2], dx[sl]), "dW": relative_errors(grads[1][cols], dw)}
        return Case(run, (x, w), dy, oracle, "Megatron ColumnParallelLinear" if arm == "native" else "placed isoexec.nn.LMHead")
    logits = normal((n, end-first), 30 + rank).float().requires_grad_()
    target = (torch.arange(n, device="cuda") * 31973 + 11) % v
    dy = normal((n,), 31).float()
    if arm == "native":
        run = lambda: native["logprob"].apply(logits[None], target[None], first, end, group, False)[0]
    else:
        from isoexec.ops.logprobs.logprobs_sm100 import ops as lp
        run = lambda: lp.sampled_logprobs(logits, target, vocab_start_index=first, group=group)
    def oracle(y, grads):
        # Stable inputs are normal logits, so the reference can sum exp in FP64 directly.
        a = logits.detach().double()
        denom = a.exp().sum(1)
        dist.all_reduce(denom, group=group)
        local = (target >= first) & (target < end)
        correct = (a.gather(1, (target - first).clamp(0, end-first-1)[:, None])[:, 0] * local).contiguous()
        dist.all_reduce(correct, group=group)
        cols = torch.tensor([0, (end - first) // 2, end - first - 1], device="cuda")
        dx = (((target[:, None] - first) == cols).double() - a[:, cols].exp()/denom[:, None]) * dy[:, None]
        local_rows = torch.arange(n, device="cuda")[local]
        local_cols = target[local] - first
        if local_rows.numel():
            expected_chosen = (1.0 - a[local_rows, local_cols].exp() / denom[local]) * dy[local]
            chosen = relative_errors(grads[0][local_rows, local_cols], expected_chosen)
        else:
            chosen = {"max_abs": 0.0, "relative_l2": 0.0}
        return {"output": relative_errors(y, correct - denom.log()),
                "dlogits": relative_errors(grads[0][:, cols], dx), "dlogits_chosen": chosen}
    return Case(run, (logits,), dy, oracle, "SkyRL DistributedLogprob" if arm == "native" else "SM100 TP-sharded sampled_logprobs")


def run_case(case, rounds, group, *, occupied=None):
    y = case.forward()
    grads = torch.autograd.grad(y, case.inputs, case.dy)
    with torch.no_grad():
        sampled = case.oracle(y, grads)
    names = list(sampled)
    stats = torch.tensor([[sampled[k]["max_abs"], sampled[k]["relative_l2"]] for k in names],
                         dtype=torch.float64, device="cuda")
    dist.all_reduce(stats, op=dist.ReduceOp.MAX, group=group)
    checks = {k: dict(zip(("max_abs", "relative_l2"), pair)) for k, pair in zip(names, stats.tolist())}
    # BF16 providers can use distinct intra-GEMM reductions and RMSNorm cast points.
    if not all(torch.isfinite(stats).flatten().tolist()) or max(row["relative_l2"] for row in checks.values()) >= 0.04:
        raise RuntimeError(f"{case.provider}: numerical check failed: {checks}")
    del y, grads
    samples, clean = [], []
    for i in range(rounds + 1):
        busy = bool(occupied and occupied())
        dist.barrier(group=group)
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        y = case.forward()
        torch.cuda.synchronize()
        middle = time.perf_counter_ns()
        grads = torch.autograd.grad(y, case.inputs, case.dy)
        torch.cuda.synchronize()
        end = time.perf_counter_ns()
        del y, grads
        busy = busy or bool(occupied and occupied())
        times = torch.tensor([(middle - start) / 1000, (end - middle) / 1000, float(busy)],
                             dtype=torch.float64, device="cuda")
        dist.all_reduce(times, op=dist.ReduceOp.MAX, group=group)
        if i:
            fwd, bwd, other = times.tolist()
            samples.append([fwd, bwd])
            clean.append(not bool(other))
    accepted = [v for v, ok in zip(samples, clean, strict=True) if ok]
    return {"provider": case.provider, "grad_inputs": [list(x.shape) for x in case.inputs],
            "output_grad_shape": list(case.dy.shape), "oracle_max_over_ranks": checks,
            "max_rank_forward_backward_us": samples, "clean_rounds": clean if occupied else None,
            "forward_median_us": median(a for a, _ in accepted) if accepted else None,
            "backward_median_us": median(b for _, b in accepted) if accepted else None}


def native_config(provider, geom, world):
    return provider["config"](num_layers=1, hidden_size=geom.hidden, num_attention_heads=geom.heads,
                              tensor_model_parallel_size=world, sequence_parallel=world > 1,
                              deterministic_mode=True, gradient_accumulation_fusion=False,
                              perform_initialization=False, normalization="RMSNorm",
                              mhc_num_residual_streams=geom.hc_mult, mhc_sinkhorn_iterations=geom.hc_sinkhorn_iters,
                              layernorm_epsilon=geom.rms_norm_eps, use_fused_mhc=False,
                              params_dtype=torch.bfloat16, bf16=True, hidden_dropout=0.0, attention_dropout=0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=("native", "isoexec"), required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--sites", choices=SITES, nargs="+", default=list(SITES))
    ap.add_argument("--rows", nargs="+", type=int, default=[32, 128, 512, 1536])
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--check-imports", action="store_true", help="check geometry and provider imports on the host")
    args = ap.parse_args()
    if min(args.rows + [args.rounds]) < 1:
        ap.error("rows and rounds must be positive")
    raw = (args.checkpoint / "config.json").read_bytes()
    geom = config.geometry(json.loads(raw))
    if geom.checkpoint_fp8:
        ap.error("this comparison needs the BF16 release")
    native = native_imports() if args.arm == "native" else {}
    if args.check_imports:
        if native:
            for world in (1, 2, 4):
                native_config(native, geom, world)
        print(json.dumps({"arm": args.arm, "sites": args.sites, "vocab": geom.vocab_size, "hidden": geom.hidden,
                          "streams": geom.hc_mult, "native_imports": sorted(native)}))
        return
    if args.output is None:
        ap.error("--output is required for timings")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    try:
        world, rank = dist.get_world_size(), dist.get_rank()
        if any(n % world for n in args.rows):
            ap.error("global row counts must divide evenly across native sequence-parallel ranks")
        if args.arm == "native":
            native["parallel"].initialize_model_parallel(tensor_model_parallel_size=world)
            group = native["parallel"].get_tensor_model_parallel_group()
            cfg = native_config(native, geom, world)
        else:
            group, cfg = dist.group.WORLD, None
        ck = layers.Checkpoint(args.checkpoint)
        from isoexec.ops.collectives import node_local
        devices = [None] * world
        dist.all_gather_object(devices, {"rank": rank, "host": node_local.host_identity(),
                                         "gpu_uuid": node_local.device_identity()[0]})
        record = {"arm": args.arm, "checkpoint_config_sha256": sha256(raw).hexdigest(),
                  "checkpoint_index_sha256": sha256((ck.root / "model.safetensors.index.json").read_bytes()).hexdigest(),
                  "scope": "isolated trainable forward and adjoint, without optimizer/DP accumulation or loss",
                  "tp": world, "native_sequence_parallel": args.arm == "native" and world > 1,
                  "torch": str(torch.__version__), "devices": devices, "rows": []}
        for site in args.sites:
            for n in args.rows:
                case = build_case(site, args.arm, n, geom, ck, native, cfg, group)
                result = run_case(case, args.rounds, group)
                del case
                if rank == 0:
                    record["rows"].append({"site": site, "tokens_global": n, **result})
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    args.output.write_text(json.dumps(record, indent=2) + "\n")
                    print(site, n, result["forward_median_us"], result["backward_median_us"], flush=True)
    finally:
        if args.arm == "native" and native["parallel"].model_parallel_is_initialized():
            native["parallel"].destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
