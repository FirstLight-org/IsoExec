"""The ``mlp.act`` battery both sides run: literal reference (the whole bf16 gate domain included), invariance
(repeats, batch, position, composition, the packed-projection views the engine passes, the column shards of
TP 1 / 2 / 4 / 8, engine path == trainer path) and the 27B scenario hashes of the twin bundle."""

from __future__ import annotations

import torch

from isoexec.ops import _hetero_corpus as C
from isoexec.ops.mlp import hetero_recipe as recipe
from isoexec.ops.mlp.hetero_act import ORACLE, reference as R
from isoexec.ops.mlp.hetero_act.binding import Side

I = recipe.INTERMEDIATE_27B


def _gu(tag, m, n, gscale=4.0):
    return (C.bf16(f"act|g|{tag}|{m}|{n}", (m, n), gscale).cuda(), C.bf16(f"act|u|{tag}|{m}|{n}", (m, n), 2.0).cuda())


def _all_gates():
    """Every bf16 gate value against 8 up values (two signed zeros, a subnormal, ordinary and huge values)."""
    g = C.all_bf16().view(-1, 1).expand(65536, 8).contiguous()
    u = torch.tensor([0.0, -0.0, 1.0, -1.5, 3.0e-39, 7.25, -1e30, 255.0]).to(torch.bfloat16).expand(65536, 8).contiguous()
    return g, u


def reference(side: Side) -> dict:
    t = C.Tally("mlp.act reference")
    with torch.no_grad():
        g, u = _all_gates()
        t.eqv(side.silu_mul(g.cuda(), u.cuda()).cpu(), R.silu_mul(g, u), "all 65536 gate values x 8 up values")
        for m, n in ((1, I), (64, I), (257, 4352), (33, 2176), (5, 131)):
            for scale in (1.0, 30.0, 2.0 ** -120):
                g, u = _gu(f"ref{scale}", m, n, scale)
                t.eqv(side.silu_mul(g, u).cpu(), R.silu_mul(g, u), f"[{m},{n}] gate scale {scale}")
    return t.done()


def invariance(side: Side) -> dict:
    t = C.Tally("mlp.act invariance")
    f = side.silu_mul
    with torch.no_grad():
        g, u = _gu("inv", 1024, I)
        want = f(g, u)
        t.eq(f(g, u), want, "repeat")
        for b in (1, 2, 3, 7, 64, 65, 127, 128, 256, 257):
            for start in sorted({0, (1024 - b) // 2, 1024 - b}):
                t.eq(f(g[start:start + b], u[start:start + b]), want[start:start + b], f"batch {b} at {start}")
        for name, fill in (("zeros", 0.0), ("nan", float("nan")), ("inf", float("inf")), ("huge", 3e38)):
            og, ou = torch.full_like(g[:16], fill), torch.full_like(u[:16], fill)
            mix = f(torch.cat([og[:8], g[5:6], og[8:]]), torch.cat([ou[:8], u[5:6], ou[8:]]))
            t.eq(mix[8:9], want[5:6], f"composition {name}")
        # column shards: a TP rank holds I / tp adjacent columns of gate and of up
        for tp, width in recipe.SHARD_WIDTHS_27B.items():
            parts = [f(g[:256, r * width:(r + 1) * width], u[:256, r * width:(r + 1) * width]) for r in range(tp)]
            t.eq(torch.cat(parts, dim=1), want[:256], f"column shards tp={tp}")
        # the engine's operands: gate | up are adjacent column views of ONE packed fc1 output (never copies)
        for tp, width in ((1, I), (2, I // 2)):
            packed = torch.cat([g[:256, :width], u[:256, :width]], dim=1).contiguous()
            t.eq(f(packed[:, :width], packed[:, width:]), want[:256, :width], f"packed fc1 views tp={tp}")
        t.eq(f(g[:8].reshape(2, 4, I), u[:8].reshape(2, 4, I)).reshape(8, I), want[:8], "3-D operands")
        odd = torch.empty(4 * I + 1, dtype=torch.bfloat16, device="cuda")
        odd[1:].view(4, I).copy_(g[:4])
        t.eq(f(odd[1:].view(4, I), u[:4]), want[:4], "misaligned storage")
    # engine path (no grad) == trainer path (autograd Function), packed stream == decode batch
    gg, ug = g[:300].clone().requires_grad_(True), u[:300].clone().requires_grad_(True)
    y = f(gg, ug)
    t.eq(y.detach(), want[:300], "trainer == engine")
    y.float().sum().backward()
    t.true(bool(torch.isfinite(gg.grad.float()).all() and torch.isfinite(ug.grad.float()).all()), "trainer backward is finite")
    return t.done()


def _cases():
    out = [("act|all-bf16-gates", _all_gates())]
    for tp, width in sorted(recipe.SHARD_WIDTHS_27B.items()):
        for m in ((1, 64, 256, 2048) if tp in (1, 2, 4) else (64,)):
            if m * width <= 2048 * 8704:
                out.append((f"act|I={width}|tp={tp}|M={m}", (C.bf16(f"sc|g|{width}|{m}", (m, width), 4.0),
                                                           C.bf16(f"sc|u|{width}|{m}", (m, width), 2.0))))
    return out


def run_scenarios(side: Side) -> dict:
    records = {}
    with torch.no_grad():
        for case, (g, u) in _cases():
            records[case] = {"in": C.sha(g, u), "out": C.sha(side.silu_mul(g.cuda(), u.cuda()))}
    return records


def recipe_record() -> dict:
    return {"recipe": recipe.RECIPE_ID, "version": recipe.VERSION, "digest": recipe.digest()}


def scenarios(side: Side) -> dict:
    t = C.Tally("mlp.act scenarios")
    records = run_scenarios(side)
    n = C.compare_bundle(t, C.read_bundle(ORACLE), records, recipe_record())
    return t.done(records=len(records), twin_bundle_hashes_compared=n)


def write_bundle(side: Side) -> dict:
    records = run_scenarios(side)
    C.write_bundle(ORACLE, suite="isoexec_hetero_mlp_act_scenarios", recipe=recipe_record(), records=records,
                   written_by=f"mlp_sm90_100 on {side.arch} (isoexec.ops.mlp.hetero_act.battery.write_bundle)")
    return {"records": len(records), "path": str(ORACLE)}


__all__ = ["invariance", "recipe_record", "reference", "run_scenarios", "scenarios", "write_bundle"]
