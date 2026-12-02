"""Smoke + bitwise checks: the two-launch mHC split vs the four-launch path (DeepGEMM segment roots, side-stream
sumsq, policy tail) and vs mm_sm100's independently published roots."""
import argparse, json, os, sys
import torch
import torch.nn.functional as F

from isoexec.models.glm5_3_flash import layers
from isoexec.ops.mm.mm_sm100 import segments
from isoexec.ops.norms.norms_sm100 import schedule as norms
from isoexec.ops.residual.mhc_sm100 import policy_split
from isoexec.ops.residual.mhc_sm100._extension import extension

RMS_EPS, HC_EPS, ITERS = 1e-5, 1e-6, 20
CK = "/tmp/akj2-glm53-rollout-20261201/GLM-5.3-Flash-BF16-L4"


def u(t):
    return t.contiguous().view({2: torch.int16, 4: torch.int32}[t.element_size()])


def same(a, b):
    return a.shape == b.shape and torch.equal(u(a), u(b))


def old_split(x, w, region, norm, stats):
    os.environ[policy_split.FUSED_ENV] = "0"
    try:
        return policy_split.split_forward(x, w.fn, w.scale, w.base, region=region, rms_eps=RMS_EPS, eps=HC_EPS,
                                          iters=ITERS, stats=stats, norm_weight=norm)
    finally:
        os.environ[policy_split.FUSED_ENV] = "1"


def new_split(x, w, region, norm, stats):
    return policy_split.split_forward(x, w.fn, w.scale, w.base, region=region, rms_eps=RMS_EPS, eps=HC_EPS,
                                      iters=ITERS, stats=stats, norm_weight=norm)


def mm_roots(x, w, region):
    from isoexec.ops.mm.mm_sm100 import ops as mm
    rows, _, hidden = x.shape
    m = max(16, rows)
    a = F.pad(x.flatten(1), (0, 0, 0, m - rows))
    weight = F.pad(w.fn, (0, 0, 0, 40))
    plan = segments.root_plan_for(m, 4 * hidden, 64, torch.bfloat16, region)
    return mm.run_plan(a, weight.T, plan, root_dtype=torch.float32)[:rows, :24].contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 33, 64, 100, 128, 129, 256, 1000])
    ap.add_argument("--out", default=None)
    ap.add_argument("--merged", action="store_true")
    a = ap.parse_args()
    if a.merged:
        sys.exit(1 if check_merged([1, 2, 3, 7, 8, 9, 16, 17, 31, 32, 64, 100, 128, 129, 200, 256, 257, 300]) else 0)
    dev = torch.device("cuda")
    ext = extension()
    ck = layers.Checkpoint(CK)
    sites = {"l0.hc_attn": layers.MhcWeights.from_checkpoint(ck, "model.language_model.layers.0.hc_attn"),
             "l3.hc_ffn": layers.MhcWeights.from_checkpoint(ck, "model.language_model.layers.3.hc_ffn")}
    norm = ck.get("model.language_model.layers.0.input_layernorm.weight")
    if a.smoke:
        w = sites["l0.hc_attn"]
        x = torch.randn(1, 4, 4096, device=dev).bfloat16()
        for rb in (8, 16, 32, 64):
            r = ext.policy_proj(x, w.fn, 4, rb, False); torch.cuda.synchronize()
            r = ext.policy_proj(x, w.fn, 4, rb, True); torch.cuda.synchronize()
        out = ext.policy_fused_tail(x, r, w.scale, w.base, RMS_EPS, HC_EPS, ITERS, norm, False); torch.cuda.synchronize()
        out = ext.policy_fused_tail(x, r, w.scale, w.base, RMS_EPS, HC_EPS, ITERS, None, True); torch.cuda.synchronize()
        out = ext.policy_fused_tail(x, r, w.scale, w.base, RMS_EPS, HC_EPS, ITERS, norm, False, True); torch.cuda.synchronize()
        cm = ext.policy_sinkhorn(out[2], w.scale, w.base, HC_EPS, ITERS); torch.cuda.synchronize()
        print("SMOKE OK", r[:, 0, :4].tolist())
        return
    results = []
    words = 0
    gen = torch.Generator(device=dev).manual_seed(1234)
    for site, w in sites.items():
        for tb in (128, None):
            region = segments.Region(24, tb)
            G = policy_split.program(4096, region)[0].G
            for rows in a.rows:
                for pattern in ("normal", "scaled", "zeros"):
                    x = torch.randn(rows, 4, 4096, device=dev, generator=gen)
                    if pattern == "scaled":
                        x = x * torch.logspace(-3, 3, rows, device=dev)[:, None, None]
                    if pattern == "zeros":
                        x[:, 1] = 0
                        x[::3] = -x[::3]
                    x = x.bfloat16()
                    old_roots = policy_split.projection_partials(x, w.fn, G)[:, :, :24]
                    ok = True
                    for rb in (0, 8, 16, 32, 64):
                        for pf in (False, True):
                            nr = ext.policy_proj(x, w.fn, G, rb, pf)[:, :, :24]
                            ok &= same(nr, old_roots)
                    ref = mm_roots(x, w, region) if rows <= 256 else None
                    for nm in (norm, None):
                        for stats in ((False, True) if nm is None else (False,)):
                            o = old_split(x, w, region, nm, stats)
                            n = new_split(x, w, region, nm, stats)
                            o = list(o[:4]) + (list(o[4]) if stats else [])
                            n = list(n[:4]) + (list(n[4]) if stats else [])
                            for t1, t2 in zip(o, n, strict=True):
                                ok &= same(t1, t2)
                                words += t1.numel()
                            if stats and ref is not None:
                                ok &= same(n[4], ref)   # folded root vs mm_sm100's published root
                    # batch invariance: each row alone equals its row in the batch
                    if rows in (17, 129):
                        full = new_split(x, w, region, norm, False)
                        for i in (0, rows // 2, rows - 1):
                            single = new_split(x[i:i + 1], w, region, norm, False)
                            for t1, t2 in zip(full, single):
                                ok &= same(t1[i:i + 1], t2)
                    torch.cuda.synchronize()
                    results.append(dict(site=site, target=tb, G=G, rows=rows, pattern=pattern, ok=bool(ok)))
                    print(site, tb, rows, pattern, "OK" if ok else "MISMATCH", flush=True)
    bad = [r for r in results if not r["ok"]]
    print(f"{len(results) - len(bad)}/{len(results)} cases bitwise equal; output words compared {words}")
    if a.out:
        json.dump({"cases": results, "words": words, "device": torch.cuda.get_device_name()}, open(a.out, "w"), indent=1)
    sys.exit(1 if bad else 0)



def check_merged(rows_list):
    """merge (with and without a valid mask) + split (with and without the deferred Sinkhorn) vs merge + the
    four-launch split."""
    from isoexec.models.glm5_3_flash import config
    import json as _j
    from pathlib import Path
    g = config.geometry(_j.loads((Path(CK) / "config.json").read_text()))
    ck = layers.Checkpoint(CK)
    w = layers.MhcWeights.from_checkpoint(ck, "model.language_model.layers.0.hc_ffn")
    norm = ck.get("model.language_model.layers.0.post_attention_layernorm.weight")
    region = segments.Region(24, 128)
    gen = torch.Generator(device="cuda").manual_seed(99)
    bad = 0
    total = 0
    for rows in rows_list:
        for masked in (False, True):
            for defer in (False, True):
                prev = torch.randn(rows, 4, 4096, device="cuda", generator=gen).bfloat16()
                out = torch.randn(rows, 4096, device="cuda", generator=gen).bfloat16()
                post = (torch.rand(rows, 4, device="cuda", generator=gen) * 2).float()
                comb = torch.softmax(torch.randn(rows, 4, 4, device="cuda", generator=gen), -1).float()
                valid = None
                if masked:
                    valid = torch.arange(rows, device="cuda") % 3 != 1
                    out[~valid] = float("nan")
                with torch.inference_mode():
                    os.environ[policy_split.FUSED_ENV] = "0"
                    merged = layers.mhc_merge(prev, out, post, comb, valid)
                    want = (merged,) + tuple(layers.mhc_split_norm(merged, w, g, norm, region))
                    os.environ[policy_split.FUSED_ENV] = "1"
                    merged2 = layers.mhc_merge(prev, out, post, comb, valid)
                    got = layers.mhc_split_norm(merged2, w, g, norm, region, defer_comb=defer)
                    got = (merged2,) + tuple(t.join() if hasattr(t, "join") else t for t in got)
                    torch.cuda.synchronize()
                ok = all(same(a, b) for a, b in zip(want, got, strict=True))
                total += sum(t.numel() for t in want)
                bad += not ok
                print("merge+split", rows, "masked" if masked else "", "defer" if defer else "",
                      "OK" if ok else "MISMATCH", flush=True)
    print(f"merged checks: {bad} mismatching cases; words {total}")
    return bad


if __name__ == "__main__":
    main()
