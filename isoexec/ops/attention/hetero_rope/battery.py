"""The RoPE / fused q/k-norm battery both sides run (``rope_sm90_100`` on Hopper, ``rope_sm100_90`` on Blackwell).

``reference``   kernels == the literal CPU evaluation of the recipe (``reference.py``) on the recipe's CPU table
``invariance``  bitwise: repeats, batch size, token position in the batch, batch composition, the packed
                projection views the model passes, head shards of TP 1 / 2 / 4, engine path == trainer path,
                decode rows == the same tokens inside a prefill
``scenarios``   output hashes of a fixed corpus at the 27B shapes, compared with (or written to) the twin bundle
"""

from __future__ import annotations

import torch

from isoexec.ops import _hetero_corpus as C
from isoexec.ops.attention import hetero_recipe_rope as recipe
from isoexec.ops.attention.hetero_rope import ORACLE, reference as R
from isoexec.ops.attention.hetero_rope.binding import Side, cpu_table

EPS = 1e-6
M = recipe.ROPE_27B
D, HQ, HK = recipe.HEAD_DIM_27B, 24, 4
#: (q heads, kv heads) one rank holds at TP 1 / 2 / 4
SHARDS = {1: (24, 4), 2: (12, 2), 4: (6, 1)}


def table(side: Side, mrope: bool = True):
    return side.build_table(M["theta"], M["rotary_dim"], M["positions"], "cuda",
                            mrope_section=M["mrope_section"] if mrope else None, mrope_interleaved=mrope and M["mrope_interleaved"])


def _qk(tag, t, hq=HQ, hk=HK, d=D, scale=2.0):
    return (C.bf16(f"rope|q|{tag}|{t}|{hq}|{d}", (t, hq, d), scale).cuda(), C.bf16(f"rope|k|{tag}|{t}|{hk}|{d}", (t, hk, d), scale).cuda())


def _w(tag, d=D):
    return (C.normal(f"rope|wq|{tag}|{d}", (d,), 0.3).to(torch.bfloat16).cuda(),
            C.normal(f"rope|wk|{tag}|{d}", (d,), 0.3).to(torch.bfloat16).cuda())


def _pos(tag, t, mrope: bool, hi: int = M["positions"]):
    """Text rows carry one position on every axis; image rows differ per axis: both are exercised."""
    p = C.ints(f"rope|p|{tag}|{t}", (3, t) if mrope else (t,), 0, hi)
    if mrope:
        p[:, ::2] = p[0, ::2]
    return p.cuda()


def reference(side: Side) -> dict:
    O, t = side.ops, C.Tally("rope reference")
    cpu = cpu_table(M["theta"], M["rotary_dim"], M["positions"])
    with torch.no_grad():
        for mrope in (True, False):
            tab = table(side, mrope)
            t.eqv(tab.table.cpu(), cpu, "the device holds the CPU-built table")
            for tp, (hq, hk) in SHARDS.items():
                for tok in (1, 33, 257):
                    q, k = _qk(f"ref{mrope}", tok, hq, hk)
                    wq, wk = _w("ref")
                    pos = _pos(f"ref{mrope}{tp}", tok, mrope)
                    yq, yk = O.qk_norm_rope(q, k, wq, wk, pos, tab, EPS, zero_centered=True)
                    t.eqv(yq.cpu(), R.qk_norm_rope(q, wq, pos, cpu, EPS, tab.m1, tab.m2), f"q mrope={mrope} tp={tp} T={tok}")
                    t.eqv(yk.cpu(), R.qk_norm_rope(k, wk, pos, cpu, EPS, tab.m1, tab.m2), f"k mrope={mrope} tp={tp} T={tok}")
            # magnitudes: tiny (eps dominates), huge (sum of squares overflows to inf)
            for scale in (1e-20, 1e3, 1e19):
                q, k = _qk(f"mag{scale}", 17, scale=scale)
                wq, wk = _w("ref")
                pos = _pos("mag", 17, mrope)
                yq, yk = O.qk_norm_rope(q, k, wq, wk, pos, tab, EPS, zero_centered=True)
                t.eqv(yq.cpu(), R.qk_norm_rope(q, wq, pos, cpu, EPS, tab.m1, tab.m2), f"q scale {scale} mrope={mrope}")
                t.eqv(yk.cpu(), R.qk_norm_rope(k, wk, pos, cpu, EPS, tab.m1, tab.m2), f"k scale {scale} mrope={mrope}")
            # the standalone rotation (rows without a q/k norm)
            q, k = _qk("rot", 65)
            pos = _pos("rot", 65, mrope)
            yq, yk = O.rope(q, k, pos, tab, style="neox")
            t.eqv(yq.cpu(), R.rope(q, pos, cpu, tab.m1, tab.m2), f"standalone rope q mrope={mrope}")
            t.eqv(yk.cpu(), R.rope(k, pos, cpu, tab.m1, tab.m2), f"standalone rope k mrope={mrope}")
        # other head dimensions of the recipe (64, 128): the same tree at L = D
        small, tab = cpu_table(M["theta"], 64, 4096), side.build_table(M["theta"], 64, 4096, "cuda")
        for d in (64, 128):
            q, k = _qk("d", 33, 8, 2, d)
            wq, wk = _w("d", d)
            pos = _pos("d", 33, False, 4096)
            yq, yk = O.qk_norm_rope(q, k, wq, wk, pos, tab, EPS, zero_centered=True)
            t.eqv(yq.cpu(), R.qk_norm_rope(q, wq, pos, small, EPS), f"q head_dim {d}")
            t.eqv(yk.cpu(), R.qk_norm_rope(k, wk, pos, small, EPS), f"k head_dim {d}")
    return t.done()


def invariance(side: Side) -> dict:
    O, t = side.ops, C.Tally("rope invariance")
    tab = table(side)
    wq, wk = _w("inv")
    T = 1024

    def f(q, k, pos):
        return O.qk_norm_rope(q, k, wq, wk, pos, tab, EPS, zero_centered=True)

    with torch.no_grad():
        q, k = _qk("inv", T)
        pos = _pos("inv", T, True)
        wantq, wantk = f(q, k, pos)
        gq, gk = f(q, k, pos)
        t.eq(gq, wantq, "repeat q")
        t.eq(gk, wantk, "repeat k")
        for b in (1, 2, 3, 7, 64, 65, 127, 128, 256, 257):
            for start in sorted({0, (T - b) // 2, T - b}):
                sl = slice(start, start + b)
                gq, gk = f(q[sl], k[sl], pos[:, sl])
                t.eq(gq, wantq[sl], f"q batch {b} at {start}")
                t.eq(gk, wantk[sl], f"k batch {b} at {start}")
        for name, fill in (("zeros", 0.0), ("nan", float("nan")), ("inf", float("inf")), ("huge", 3e38)):
            oq, ok = torch.full_like(q[:16], fill), torch.full_like(k[:16], fill)
            op = torch.zeros(3, 16, dtype=torch.int64, device="cuda")
            gq, gk = f(torch.cat([oq[:8], q[5:6], oq[8:]]), torch.cat([ok[:8], k[5:6], ok[8:]]),
                       torch.cat([op[:, :8], pos[:, 5:6], op[:, 8:]], dim=1))
            t.eq(gq[8:9], wantq[5:6], f"q composition {name}")
            t.eq(gk[8:9], wantk[5:6], f"k composition {name}")
        # head shards: a TP rank holds adjacent q heads and kv heads; a head's row does not see the others
        for tp, (hq, hk) in SHARDS.items():
            qs, ks = [], []
            for r in range(tp):
                gq, gk = f(q[:256, r * hq:(r + 1) * hq], k[:256, r * hk:(r + 1) * hk], pos[:, :256])
                qs.append(gq)
                ks.append(gk)
            t.eq(torch.cat(qs, 1), wantq[:256], f"q head shards tp={tp}")
            t.eq(torch.cat(ks, 1), wantk[:256], f"k head shards tp={tp}")
        # the model's operands: q | k | v | gate are adjacent column views of ONE packed projection output
        packed = torch.cat([q[:256].reshape(256, -1), k[:256].reshape(256, -1),
                            torch.zeros(256, (HK + HQ) * D, dtype=torch.bfloat16, device="cuda")], dim=1).contiguous()
        pq, pk = packed[:, : HQ * D].view(256, HQ, D), packed[:, HQ * D: (HQ + HK) * D].view(256, HK, D)
        t.true(not pq.is_contiguous() and not pk.is_contiguous(), "packed q / k views are strided")
        gq, gk = f(pq, pk, pos[:, :256])
        t.eq(gq, wantq[:256], "q as a packed projection view")
        t.eq(gk, wantk[:256], "k as a packed projection view")
        # text rows given as 1-D positions == the same positions on all three axes
        p1 = pos[0, :129].contiguous()
        gq, gk = f(q[:129], k[:129], p1)
        hq3, hk3 = f(q[:129], k[:129], p1.expand(3, 129).contiguous())
        t.eq(gq, hq3, "q 1-D positions == equal 3-axis positions")
        t.eq(gk, hk3, "k 1-D positions == equal 3-axis positions")
        # decode: one token per sequence at its own position == that token inside a prefill
        order = torch.arange(255, -1, -1, device="cuda")
        gq, gk = f(q[order], k[order], pos[:, order])
        t.eq(gq, wantq[order], "q decode order (permuted rows)")
        t.eq(gk, wantk[order], "k decode order (permuted rows)")
        edge = torch.tensor([0, 1, M["positions"] - 2, M["positions"] - 1], device="cuda")
        a = f(q[:4], k[:4], edge)
        b = f(q[:4].clone(), k[:4].clone(), edge.clone())
        t.eq(a[0], b[0], "q at the table's first / last rows")
        # standalone rotation: in place (engine) == out of place (trainer)
        rq, rk = O.rope(q[:256], k[:256], pos[:, :256], tab, style="neox")
        iq, ik = q[:256].clone(), k[:256].clone()
        O.rope(iq, ik, pos[:, :256], tab, style="neox", inplace=True)
        t.eq(iq, rq, "standalone rope q: in place == out of place")
        t.eq(ik, rk, "standalone rope k: in place == out of place")
    # engine path (no grad) == trainer path (autograd Function, saved inverse norms)
    qg, kg = q[:300].clone().requires_grad_(True), k[:300].clone().requires_grad_(True)
    wqg, wkg = wq.clone().requires_grad_(True), wk.clone().requires_grad_(True)
    yq, yk = O.qk_norm_rope(qg, kg, wqg, wkg, pos[:, :300], tab, EPS, zero_centered=True)
    t.eq(yq.detach(), wantq[:300], "trainer q == engine q")
    t.eq(yk.detach(), wantk[:300], "trainer k == engine k")
    (yq.float().sum() + yk.float().sum()).backward()
    t.true(all(g is not None and bool(torch.isfinite(g.float()).all()) for g in (qg.grad, kg.grad, wqg.grad, wkg.grad)),
           "trainer backward produced finite q / k / weight gradients")
    return t.done()


def _cases():
    out = []
    for tp, (hq, hk) in SHARDS.items():
        for tok in ((1, 64, 256, 2048) if tp == 1 else (64, 256)):
            out.append((f"qk|tp={tp}|hq={hq}|hk={hk}|T={tok}", C.bf16(f"sc|q|{hq}|{tok}", (tok, hq, D), 2.0),
                        C.bf16(f"sc|k|{hk}|{tok}", (tok, hk, D), 2.0), _pos(f"sc|{tok}", tok, True).cpu()))
    out.append(("qk|tp=1|T=256|last-positions", C.bf16("sc|q|last", (256, HQ, D), 2.0), C.bf16("sc|k|last", (256, HK, D), 2.0),
                torch.arange(M["positions"] - 256, M["positions"]).expand(3, 256).contiguous()))
    return out


def run_scenarios(side: Side) -> dict:
    O, records, tab = side.ops, {}, table(side)
    wq, wk = _w("sc")
    records["table"] = {"in": C.sha(torch.tensor([M["theta"], M["rotary_dim"], M["positions"]], dtype=torch.float64)),
                        "out": C.sha(tab.table)}
    with torch.no_grad():
        for case, q, k, pos in _cases():
            yq, yk = O.qk_norm_rope(q.cuda(), k.cuda(), wq, wk, pos.cuda(), tab, EPS, zero_centered=True)
            records[case] = {"in": C.sha(q, k, wq, wk, pos), "out": C.sha(yq, yk)}
    return records


def recipe_record() -> dict:
    return {"recipe": recipe.RECIPE_ID, "version": recipe.VERSION, "digest": recipe.digest()}


def scenarios(side: Side) -> dict:
    t = C.Tally("rope scenarios")
    records = run_scenarios(side)
    n = C.compare_bundle(t, C.read_bundle(ORACLE), records, recipe_record())
    return t.done(records=len(records), twin_bundle_hashes_compared=n)


def write_bundle(side: Side) -> dict:
    records = run_scenarios(side)
    C.write_bundle(ORACLE, suite="isoexec_hetero_rope_scenarios", recipe=recipe_record(), records=records,
                   written_by=f"rope_sm90_100 on {side.arch} (isoexec.ops.attention.hetero_rope.battery.write_bundle)")
    return {"records": len(records), "path": str(ORACLE)}


__all__ = ["invariance", "recipe_record", "reference", "run_scenarios", "scenarios", "table", "write_bundle"]
