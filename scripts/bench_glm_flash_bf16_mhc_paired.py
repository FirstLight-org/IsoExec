"""Paired, interleaved CUDA-graph timing of the GLM mHC boundaries: stock vLLM vs IsoExec four-launch (old) vs
IsoExec fused (new). Bitwise checks (new vs old, every output word) run before any timing; a failing shape is not
timed. Each graph holds CHAIN consecutive boundaries (the decode layer pattern), so launch gaps and PDL overlap are
inside the measurement; the per-boundary time is interval / (replays * CHAIN)."""
import argparse, contextlib, json, os, sys, time
from statistics import median
from pathlib import Path

import torch

CK = "/tmp/akj2-glm53-rollout-20261201/GLM-5.3-Flash-BF16-L4"


def u(t):
    return t.contiguous().view({1: torch.uint8, 2: torch.int16, 4: torch.int32}[t.element_size()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 8, 32, 128])
    ap.add_argument("--ops", nargs="+", default=["post_pre_norm", "pre_norm", "post"])
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--replays", type=int, default=20)
    ap.add_argument("--chain", type=int, default=16)
    ap.add_argument("--target", type=int, default=128)
    ap.add_argument("--arms", nargs="+", default=["native", "old", "new", "newd"])
    ap.add_argument("--filler", action="store_true",
                    help="post_pre_norm only: a bf16 [hidden, hidden] GEMM consumes each boundary's x and produces the "
                         "next boundary's sublayer output (the decode dependency); a filler-only graph is timed too")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from vllm.config import VllmConfig, ModelConfig, set_current_vllm_config
    cfg = VllmConfig(model_config=ModelConfig(model=CK, dtype="bfloat16", max_model_len=2048))
    cfg.kernel_config.set_platform_defaults(cfg)
    ctx = contextlib.ExitStack()
    ctx.enter_context(set_current_vllm_config(cfg))
    ctx.enter_context(cfg.kernel_config.ir_op_priority.set_priority())
    from vllm.model_executor.layers.mhc import MHCPreOp, MHCPostOp, MHCFusedPostPreOp

    from isoexec.models.glm5_3_flash import config, layers
    from isoexec.ops.mm.mm_sm100 import segments
    from isoexec.ops.residual.mhc_sm100 import policy_split, reference

    raw = json.loads((Path(CK) / "config.json").read_text())
    g = config.geometry(raw)
    ck = layers.Checkpoint(CK)
    w = layers.MhcWeights.from_checkpoint(ck, "model.language_model.layers.0.hc_attn")
    norm = ck.get("model.language_model.layers.0.input_layernorm.weight")
    region = segments.Region(24, a.target)
    eps = g.rms_norm_eps
    kw = dict(fn=w.fn.float(), hc_scale=w.scale, hc_base=w.base, rms_eps=eps, hc_pre_eps=g.hc_eps,
              hc_sinkhorn_eps=g.hc_eps, hc_post_mult_value=2.0, sinkhorn_repeat=g.hc_sinkhorn_iters,
              norm_weight=norm, norm_eps=eps)
    npre, npost, nboth = MHCPreOp(), MHCPostOp(), MHCFusedPostPreOp()

    def iso_split(s, fused, defer=False):
        os.environ[policy_split.FUSED_ENV] = "1" if fused else "0"
        try:
            return layers.mhc_split_norm(s, w, g, norm, region, defer_comb=defer)
        finally:
            os.environ[policy_split.FUSED_ENV] = "1"

    def arm_fns(arm):
        if arm == "native":
            def pre(s):
                p, c, x = npre(residual=s, **kw)
                return p.view(-1, 4), c.view(-1, 4, 4), x
            def post(s, o, p, c):
                return npost(o, s, p.view(-1, 4, 1), c)
            def both(s, o, p, c):
                s2, p2, c2, x = nboth(x=o, residual=s, post_layer_mix=p.view(-1, 4, 1), comb_res_mix=c, **kw)
                return s2, p2.view(-1, 4), c2.view(-1, 4, 4), x
        else:
            fused = arm in ("new", "newd")
            defer = arm == "newd"
            def pre(s):
                return iso_split(s, fused, defer)
            def post(s, o, p, c):
                return layers.mhc_merge(s, o, p, c)
            def both(s, o, p, c):
                s2 = layers.mhc_merge(s, o, p, c)
                return (s2, *iso_split(s2, fused, defer))
        return pre, post, both

    wf = (torch.randn(g.hidden, g.hidden, device="cuda") * 0.02).bfloat16()

    def chain_fn(arm, op):
        if arm == "filler":
            def run(s, o, p, c):
                outs, x = [], o
                for _ in range(a.chain):
                    x = torch.mm(x, wf); outs.append(x)
                return outs
            return run
        pre, post, both = arm_fns(arm)
        def run(s, o, p, c):
            outs = []
            for _ in range(a.chain):
                if op == "post_pre_norm" and a.filler:
                    s, p, c, x = both(s, o, p, c); outs.append((s, p, c, x))
                    o = torch.mm(x, wf)
                elif op == "pre_norm":
                    r = pre(s); outs.append(r)
                elif op == "post":
                    s = post(s, o, p, c); outs.append(s)
                else:
                    s, p, c, x = both(s, o, p, c); outs.append((s, p, c, x))
            j = lambda t: t.join() if hasattr(t, "join") else t
            return [tuple(j(t) for t in r) if isinstance(r, tuple) else j(r) for r in outs]
        return run

    results = []
    torch.manual_seed(0)
    with ctx, torch.inference_mode():
        for rows in a.rows:
            gen = torch.Generator(device="cuda").manual_seed(4242 + rows)
            s = torch.randn(rows, 4, g.hidden, device="cuda", generator=gen).bfloat16()
            o = torch.randn(rows, g.hidden, device="cuda", generator=gen).bfloat16()
            _, p0, c0, *_ = reference.split_reference(s, w.fn, w.scale, w.base, rms_eps=eps, hc_eps=g.hc_eps,
                                                      iters=g.hc_sinkhorn_iters)
            p0, c0 = p0.float(), c0.float()
            for op in a.ops:
                # bitwise: new vs old over the whole chain (every output word)
                flat = lambda outs: [t for r in outs for t in (r if isinstance(r, tuple) else (r,))]
                ref = flat(chain_fn("old", op)(s, o, p0, c0))
                got = flat(chain_fn("new", op)(s, o, p0, c0))
                gotd = flat(chain_fn("newd", op)(s, o, p0, c0))
                torch.cuda.synchronize()
                diff = sum(int((u(x) != u(y)).sum()) for x, y in zip(ref, got, strict=True))
                diff += sum(int((u(x) != u(y)).sum()) for x, y in zip(ref, gotd, strict=True))
                words = sum(x.numel() for x in ref)
                rec = dict(op=op, rows=rows, chain=a.chain, target=a.target, words=words, new_vs_old_diff_words=diff)
                if diff:
                    rec["status"] = "BITWISE MISMATCH - not timed"
                    results.append(rec); print(json.dumps(rec), flush=True)
                    continue
                graphs = {}
                for arm in a.arms + (["filler"] if a.filler else []):
                    fn = chain_fn(arm, op)
                    fn(s, o, p0, c0); torch.cuda.synchronize()
                    gph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gph):
                        keep = fn(s, o, p0, c0)
                    gph.replay(); torch.cuda.synchronize()
                    graphs[arm] = (gph, keep)
                # captured-graph outputs equal eager outputs (new arm)
                rec["graph_vs_eager_diff_words"] = {
                    arm: sum(int((u(x) != u(y)).sum()) for x, y in zip(ref, flat(graphs[arm][1])))
                    for arm in graphs if arm not in ("native", "filler")}
                if any(rec["graph_vs_eager_diff_words"].values()):
                    raise SystemExit(f"captured graph output differs from eager: {rec}")
                samples = {arm: [] for arm in graphs}
                names = list(graphs)
                for rnd in range(a.rounds):
                    order = names[rnd % len(names):] + names[:rnd % len(names)]
                    for arm in order:
                        gph = graphs[arm][0]
                        gph.replay()
                        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        st.record()
                        for _ in range(a.replays):
                            gph.replay()
                        en.record(); en.synchronize()
                        samples[arm].append(st.elapsed_time(en) * 1000 / (a.replays * a.chain))
                rec["us_per_boundary"] = {k: dict(median=median(v), min=min(v), max=max(v), rounds=v)
                                          for k, v in samples.items()}
                if "filler" in samples:
                    f = median(samples["filler"])
                    rec["us_per_boundary_minus_filler"] = {k: median(v) - f for k, v in samples.items() if k != "filler"}
                    samples = {k: [x - f for x in v] for k, v in samples.items() if k != "filler"}
                if "native" in samples:
                    rec["ratio_vs_native"] = {k: median(v) / median(samples["native"]) for k, v in samples.items()}
                results.append(rec)
                print(op, rows, {k: round(median(v), 2) for k, v in samples.items()},
                      {k: round(x, 3) for k, x in rec.get("ratio_vs_native", {}).items()}, "diff", diff, flush=True)
                del graphs
    json.dump(dict(device=torch.cuda.get_device_name(), runs=results), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
