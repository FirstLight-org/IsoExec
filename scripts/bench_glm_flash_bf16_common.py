"""Measure GLM BF16 embedding, mHC, norms and sampled logprobs at matching inference boundaries.

Run each arm in a fresh process so framework dispatch overrides cannot affect the other arm.
Outputs report row permutation repeatability and error against an independent arithmetic oracle.
"""

import argparse
import contextlib
import json
from pathlib import Path
from statistics import median

import torch

from isoexec.models.glm5_3_flash import config, layers
from isoexec.ops.residual.mhc_sm100 import reference


def inputs(ck, geom, m, name):
    hidden = geom.hidden
    gen = torch.Generator(device="cuda").manual_seed(3456 + m)

    def normal(shape):
        return torch.randn(shape, device="cuda", generator=gen).bfloat16()

    def uniform(n):
        return torch.randint(0, n, (m,), device="cuda", generator=gen)

    if name == "embedding":
        weight = ck.get("model.language_model.embed_tokens.weight")
        return (uniform(weight.shape[0]),), (weight,)
    if name.startswith("lm_head_tp"):
        degree = int(name.removeprefix("lm_head_tp"))
        from safetensors import safe_open

        with safe_open(str(ck.root / ck.index["lm_head.weight"]), framework="pt", device="cpu") as f:
            weight = f.get_slice("lm_head.weight")[: geom.vocab_size // degree].to("cuda")
        return (normal((m, geom.hidden)),), (weight,)
    if name in ("sampled_logprob", "gumbel_sample"):
        logits = normal((m, geom.vocab_size)).float()
        if name == "gumbel_sample":
            positions = torch.arange(m, device="cuda", dtype=torch.int32) + 111
            seeds = torch.arange(42, 42 + m, device="cuda", dtype=torch.int64)
            return (logits, positions, seeds), (
                torch.arange(m, device="cuda", dtype=torch.int32),
                torch.ones(m, device="cuda"),
            )
        top = uniform(geom.vocab_size)
        logits.scatter_(1, top[:, None], 16.0)
        return (logits, uniform(geom.vocab_size)), ()
    if name == "hyperhead":
        return (normal((m, 4, hidden)),), ()
    if name.startswith("norm"):
        key = {
            "norm_hidden": "model.language_model.norm.weight",
            "norm_q": "model.language_model.layers.3.self_attn.q_a_layernorm.weight",
            "norm_kv": "model.language_model.layers.3.self_attn.kv_a_layernorm.weight",
        }[name]
        weight = ck.get(key)
        return (normal((m, weight.numel())),), (weight,)
    streams = normal((m, 4, hidden))
    mhc = layers.MhcWeights.from_checkpoint(ck, "model.language_model.layers.0.hc_attn")
    norm = ck.get("model.language_model.layers.0.input_layernorm.weight")
    if name == "mhc_pre_norm":
        return (streams,), (mhc, norm)
    output = normal((m, hidden))
    # Use actual mixing coefficients computed from the checkpoint for both arms' input.
    _, post, comb, *_ = reference.split_reference(
        streams,
        mhc.fn,
        mhc.scale,
        mhc.base,
        rms_eps=geom.rms_norm_eps,
        hc_eps=geom.hc_eps,
        iters=geom.hc_sinkhorn_iters,
    )
    return (streams, output, post.float(), comb.float()), (mhc, norm)


def functions(arm, name, g, weights, *, mhc_region=None):
    import torch.nn.functional as F
    from isoexec.models.glm5_3_flash.attention import _rms

    eps = g.rms_norm_eps

    def norm_ref(x, w):
        return ((x.double() * torch.rsqrt(x.double().square().mean(-1, keepdim=True) + eps)).bfloat16() * w).bfloat16()

    if name == "embedding":
        (w,) = weights

        def ref(ids):
            return w[ids].unsqueeze(1).expand(-1, 4, -1)

        if arm == "native":
            from vllm.model_executor.layers.mhc import hc_expand

            return lambda ids: hc_expand(F.embedding(ids, w), 4), ref, 0.0
        return lambda ids: layers.embed(w, ids, 4), ref, 0.0
    if name == "hyperhead":
        if arm == "native":
            from vllm.model_executor.layers.mhc import hc_contract

            run = lambda x: hc_contract(x, 4)
        else:
            run = layers.hyperhead
        return run, lambda x: x.double().mean(1).bfloat16(), 0.005
    if name.startswith("lm_head_tp"):
        (weight,) = weights
        if arm == "native":
            from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

            layer = torch.nn.Module()
            layer.weight = torch.nn.Parameter(weight, requires_grad=False)
            quant = UnquantizedEmbeddingMethod()
            run = lambda x: quant.apply(layer, x)
        else:
            from isoexec.nn import LMHead
            from isoexec.schema import Axis, Placement

            head = LMHead(
                vocab=weight.shape[0],
                hidden=weight.shape[1],
                logits_dtype="bf16",
                tied_to=torch.nn.Parameter(weight, requires_grad=False),
            )
            axis = Axis(1, 0, None)
            head.apply_placement(
                Placement(tp=axis, ep=axis, dp=axis, pp=axis, etp=axis, cp=axis, side="engine", leaves=8), site="head"
            )
            run = lambda x: head.head_output(x, replicated_tokens=True)

        def oracle(x):
            # Accumulate in FP64 outside the timed region. Bound the FP64 working set per block.
            return torch.cat([(x.double() @ w.double().T).bfloat16() for w in weight.split(2048)], dim=-1)

        return run, oracle, 0.005
    if name == "gumbel_sample":
        from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

        req, temp = weights

        def draw(x, pos, seeds):
            return gumbel_sample(
                x, req[: x.shape[0]], temp[: x.shape[0]], seeds, pos, apply_temperature=False, is_drafting=False
            )

        # Evaluate each request in isolation. The seed and absolute position belong to the request.
        def singletons(x, pos, seeds):
            return torch.cat([draw(a, b, c) for a, b, c in zip(x.split(1), pos.split(1), seeds.split(1))])

        return draw, singletons, 0.0
    if name == "sampled_logprob":
        from vllm.v1.worker.gpu.sample import logprob

        if arm == "isoexec":
            from isoexec.runtimes.vllm.vllm_patches import patch_vllm_v2_sampler_logprobs_rowinv

            if not patch_vllm_v2_sampler_logprobs_rowinv():
                raise RuntimeError("V2 full-row scoring hook unavailable")

        def run(x, targets):
            out = logprob.compute_topk_scores(x, 1, targets)
            return out.logprob_token_ids, out.logprobs, out.selected_token_ranks

        def scoring_oracle(x, targets):
            ids = torch.stack((targets, x.argmax(1)), dim=1)
            scores = x.double().gather(1, ids) - x.double().logsumexp(1, keepdim=True)
            ranks = (x >= x.gather(1, targets[:, None])).sum(1)
            return ids, scores, ranks

        return run, scoring_oracle, 1e-5
    if name.startswith("norm"):
        (w,) = weights
        if arm == "native":
            from vllm.model_executor.layers.layernorm import RMSNorm

            norm = RMSNorm(w.numel(), eps=eps, dtype=w.dtype).to(w.device)
            norm.weight.data.copy_(w)
            run = norm
        else:
            run = lambda x: _rms(x, w, eps)
        return run, lambda x: norm_ref(x, w), 0.012
    mhc, norm = weights

    def split_reference(x):
        _, p, c, z, *_ = reference.split_reference(
            x, mhc.fn, mhc.scale, mhc.base, rms_eps=eps, hc_eps=g.hc_eps, iters=g.hc_sinkhorn_iters
        )
        return p, c, norm_ref(z.bfloat16(), norm)

    # vLLM exposes prev-post and next-pre+RMSNorm as a fused block boundary.
    if arm == "native":
        from vllm.model_executor.layers.mhc import MHCPreOp, MHCPostOp, MHCFusedPostPreOp

        pre, post, both = MHCPreOp(), MHCPostOp(), MHCFusedPostPreOp()
        kw = dict(
            fn=mhc.fn.float(),
            hc_scale=mhc.scale,
            hc_base=mhc.base,
            rms_eps=eps,
            hc_pre_eps=g.hc_eps,
            hc_sinkhorn_eps=g.hc_eps,
            hc_post_mult_value=2.0,
            sinkhorn_repeat=g.hc_sinkhorn_iters,
            norm_weight=norm,
            norm_eps=eps,
        )

        def split(s):
            a, b, c = pre(residual=s, **kw)
            return a.view(-1, 4), b.view(-1, 4, 4), c

        def merge(s, o, p, c):
            return post(o, s, p.view(-1, 4, 1), c)

        def fused(s, o, p, c):
            x, a, b, y = both(x=o, residual=s, post_layer_mix=p.view(-1, 4, 1), comb_res_mix=c, **kw)
            return x, a.view(-1, 4), b.view(-1, 4, 4), y
    else:

        def split(s):
            a, b, z = layers.mhc_split(s, mhc, g, mhc_region)
            return a, b, _rms(z, norm, eps)

        merge = layers.mhc_merge

        def fused(s, o, p, c):
            x = merge(s, o, p, c)
            return (x, *split(x))

    if name == "mhc_post":
        return merge, reference.merge_declared, 0.015
    if name == "mhc_pre_norm":
        return split, split_reference, 0.015

    def reference_block(s, o, p, c):
        x = reference.merge_declared(s, o, p, c)
        return (x, *split_reference(x))

    return fused, reference_block, 0.025


def as_tuple(x):
    return x if isinstance(x, tuple) else (x,)


def measure(fn, args, rounds, iters):
    from bench_glm_flash_sparse import device_occupancy

    occupied = device_occupancy()
    fn(*args)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        retained_output = fn(*args)
    result = {"eager": [], "graph": []}
    rejected = 0
    for r in range(rounds):
        busy = occupied()
        pair = {}
        for mode in ("graph", "eager") if r % 2 == 0 else ("eager", "graph"):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                if mode == "graph":
                    graph.replay()
                else:
                    fn(*args)
            end.record()
            end.synchronize()
            pair[mode] = start.elapsed_time(end) * 1000 / iters
        if occupied() or busy:
            rejected += 1
        else:
            for mode, us in pair.items():
                result[mode].append(us)
    if len(result["graph"]) < 3:
        raise SystemExit(5)
    # The outputs captured in the CUDA graph must remain live through replay.
    del retained_output
    return result, rejected


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("arm", choices=("native", "isoexec"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--rows", nargs="+", type=int, default=[1, 8, 32, 128, 256])
    ap.add_argument(
        "--ops",
        nargs="+",
        default="embedding norm_hidden norm_q norm_kv hyperhead sampled_logprob gumbel_sample lm_head_tp4 lm_head_tp8 mhc_post mhc_pre_norm mhc_post_pre_norm".split(),
    )
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--replays", type=int, default=15)
    ap.add_argument("--mhc-program", choices=("policy", "legacy"), default="policy",
                    help="IsoExec BF16 mHC forward program; native keeps its released kernel")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    raw = json.loads((a.checkpoint / "config.json").read_text())
    geom = config.geometry(raw)
    assert not geom.checkpoint_fp8
    ctx = contextlib.ExitStack()
    if a.arm == "native":
        from vllm.config import VllmConfig, ModelConfig, set_current_vllm_config

        cfg = VllmConfig(model_config=ModelConfig(model=str(a.checkpoint), dtype="bfloat16", max_model_len=2048))
        cfg.kernel_config.set_platform_defaults(cfg)
        assert cfg.kernel_config.ir_op_priority.rms_norm[0] == "vllm_c", cfg.kernel_config.ir_op_priority
        ctx.enter_context(set_current_vllm_config(cfg))
        ctx.enter_context(cfg.kernel_config.ir_op_priority.set_priority())
    from isoexec.ops.mm.mm_sm100 import segments
    from isoexec.ops.residual.mhc_sm100 import policy_split

    mhc_region = segments.Region(24, segments.TARGET_BATCH) if a.arm == "isoexec" and a.mhc_program == "policy" else None
    ck = layers.Checkpoint(a.checkpoint)
    with ctx, torch.inference_mode(), a.output.open("x") as out:
        for name in a.ops:
            for m in a.rows:
                xs, weights = inputs(ck, geom, m, name)
                fn, oracle, tolerance = functions(a.arm, name, geom, weights, mhc_region=mhc_region)
                y = as_tuple(fn(*xs))
                torch.cuda.synchronize()
                want = as_tuple(oracle(*xs))
                perm = torch.arange(m - 1, -1, -1, device="cuda")
                permuted = as_tuple(fn(*(x.index_select(0, perm) for x in xs)))
                torch.cuda.synchronize()
                assert len(want) == len(y) == len(permuted)
                errors = []
                diffs = []
                for actual, ref, r in zip(y, want, permuted):
                    assert actual.shape == ref.shape and actual.dtype == r.dtype
                    if not actual.dtype.is_floating_point:
                        assert torch.equal(actual, ref), f"integer output mismatch in {name}"
                    diff = (actual.double() - ref.double()).norm()
                    errors.append((diff / ref.double().norm().clamp_min(1e-20)).item())
                    diffs.append(
                        (
                            actual.contiguous().view(torch.uint8)
                            != r.index_select(0, perm).contiguous().view(torch.uint8)
                        )
                        .sum()
                        .item()
                    )
                policy_diffs = None
                policy_check = (
                    "stock native control"
                    if a.arm == "native"
                    else "equation, row permutation and fixed 32-slice implementation; policy-generator integration pending"
                )
                if a.arm == "isoexec":
                    declared = None
                    if name.startswith("norm"):
                        from isoexec.ops.norms.norms_sm100 import schedule
                        from isoexec.ops.norms.norms_sm100.reference import inv_rms

                        (x,) = xs
                        (w,) = weights
                        rstd = inv_rms(schedule.evaluate(x), x.shape[-1], geom.rms_norm_eps)
                        declared = ((x.float() * rstd[:, None]).bfloat16() * w,)
                        policy_check = schedule.reducer(x.shape[-1]).impl_id + " emitted DAG and both BF16 cast points"
                    elif name == "hyperhead":
                        (x,) = xs
                        z = x.float()
                        declared = (((((z[:, 0] + z[:, 1]) + z[:, 2]) + z[:, 3]) / 4).bfloat16(),)
                        policy_check = "ascending four-stream FP32 sum, division and BF16 output"
                    elif name.startswith("lm_head_tp"):
                        from isoexec.ops.mm.mm_sm100 import ops as mm, segments

                        (x,) = xs
                        (wt,) = weights
                        nr, k = x.shape
                        cols = wt.shape[0]
                        program = segments.schedule(k)
                        plan = segments.plan_for(nr, k, cols, x.dtype)
                        if not (program.G == 1 and program.S == k and plan.segment_k == k):
                            raise ValueError(f"unexpected BF16 head reduction program {program}, {plan}")
                        root = mm.run_plan(x, wt.T, plan, root_dtype=torch.float32)
                        declared = (root.bfloat16(),)
                        policy_check = (
                            f"policy G={program.G}, S={program.S}; independently published FP32 root rounded once"
                        )
                    elif name == "sampled_logprob":
                        from isoexec.ops.logprobs.logprobs_sm100 import reference as lp_ref, ops as lp_ops

                        x, targets = xs
                        ids, _, ranks = want
                        parts = [
                            lp_ref.full_logprobs(block, lp_ops.RECIPE).gather(1, columns)
                            for block, columns in zip(x.split(8), ids.split(8), strict=True)
                        ]
                        declared = (ids, torch.cat(parts), ranks)
                        policy_check = f"{lp_ops.impl_id()}: sampled and top-1 scores, token IDs and ranks"
                    elif name in ("embedding", "mhc_post", "gumbel_sample"):
                        declared = want
                        policy_check = {
                            "embedding": "exact gather and all four copies",
                            "mhc_post": "declared FP32 four-stream sum and intermediate BF16 casts",
                            "gumbel_sample": "shared vLLM Philox draws matched by request seed and position",
                        }[name]
                    if declared is not None:
                        policy_diffs = [
                            int((got.contiguous().view(torch.uint8) != expected.contiguous().view(torch.uint8)).sum())
                            for got, expected in zip(y, declared, strict=True)
                        ]
                passed = (
                    all(e <= tolerance for e in errors)
                    and (a.arm == "native" or not any(diffs))
                    and not any(policy_diffs or [])
                )
                rec = dict(
                    op=name,
                    arm=a.arm,
                    rows=m,
                    hidden=geom.hidden,
                    shape=[list(x.shape) for x in xs],
                    policy_check=policy_check,
                    declared_program_different_bytes=policy_diffs,
                    relative_l2=errors,
                    tolerance=tolerance,
                    permutation_different_bytes=diffs,
                    correctness=passed,
                )
                if name in ("mhc_pre_norm", "mhc_post_pre_norm"):
                    rec["mhc_program"] = (policy_split.declaration(geom.hidden, mhc_region) if mhc_region
                                          else "native" if a.arm == "native" else "legacy_32_slices")
                if passed and not a.check_only:
                    times, rejected = measure(fn, xs, a.rounds, a.replays)
                    rec.update(
                        cuda_graph_replay_us=times["graph"],
                        median_us=median(times["graph"]),
                        eager_us=times["eager"],
                        eager_median_us=median(times["eager"]),
                        rejected_rounds=rejected,
                    )
                print(json.dumps(rec), file=out, flush=True)
                print(name, m, passed, rec.get("median_us"), flush=True)
                if not passed:
                    raise RuntimeError(f"{a.arm} {name} {m} failed: {rec}")


if __name__ == "__main__":
    main()
