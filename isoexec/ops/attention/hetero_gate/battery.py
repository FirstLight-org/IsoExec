"""The ``attention.gate`` battery both sides run: literal reference (the whole bf16 gate domain included),
invariance (repeats, batch, position, composition, the packed-projection gate view the model passes, the head
shards of TP 1 / 2 / 4 / 8, engine path == trainer path) and the 27B scenario hashes of the twin bundle."""

from __future__ import annotations

import torch

from isoexec.ops import _hetero_corpus as C
from isoexec.ops.attention import hetero_recipe_gate as recipe
from isoexec.ops.attention.hetero_gate import ORACLE, reference as R
from isoexec.ops.attention.hetero_gate.binding import Side

D, HQ = recipe.HEAD_DIM_27B, recipe.HEADS_27B[1]


def _xg(tag, t, hq, gscale=4.0):
    return (C.bf16(f"gate|x|{tag}|{t}|{hq}", (t, hq, D), 2.0).cuda(), C.bf16(f"gate|g|{tag}|{t}|{hq}", (t, hq, D), gscale).cuda())


def _all_gates():
    g = C.all_bf16().view(-1, 1, 1).expand(65536, 1, 8).contiguous()
    x = torch.tensor([0.0, -0.0, 1.0, -1.5, 3.0e-39, 7.25, -1e30, 255.0]).to(torch.bfloat16).expand(65536, 1, 8).contiguous()
    return x, g


def reference(side: Side) -> dict:
    t, f = C.Tally("attention.gate reference"), side.sigmoid_gate
    with torch.no_grad():
        x, g = _all_gates()
        t.eqv(f(x.cuda(), g.cuda()).cpu(), R.sigmoid_gate(x, g), "all 65536 gate values x 8 operand values")
        for tok, hq in ((1, HQ), (64, HQ), (257, 12), (33, 6), (5, 3)):
            for scale in (1.0, 30.0, 2.0 ** -120):
                x, g = _xg(f"ref{scale}", tok, hq, scale)
                t.eqv(f(x, g).cpu(), R.sigmoid_gate(x, g), f"[{tok},{hq},{D}] gate scale {scale}")
        x = C.bf16("gate|odd", (7, 3, 5), 2.0).cuda()   # not a multiple of 8: the scalar launch, same program
        g = C.bf16("gate|oddg", (7, 3, 5), 4.0).cuda()
        t.eqv(f(x, g).cpu(), R.sigmoid_gate(x, g), "ragged shape (scalar launch)")
    return t.done()


def invariance(side: Side) -> dict:
    t, f = C.Tally("attention.gate invariance"), side.sigmoid_gate
    with torch.no_grad():
        x, g = _xg("inv", 1024, HQ)
        want = f(x, g)
        t.eq(f(x, g), want, "repeat")
        for b in (1, 2, 3, 7, 64, 65, 127, 128, 256, 257):
            for start in sorted({0, (1024 - b) // 2, 1024 - b}):
                t.eq(f(x[start:start + b], g[start:start + b]), want[start:start + b], f"batch {b} at {start}")
        for name, fill in (("zeros", 0.0), ("nan", float("nan")), ("inf", float("inf")), ("huge", 3e38)):
            ox, og = torch.full_like(x[:16], fill), torch.full_like(g[:16], fill)
            mix = f(torch.cat([ox[:8], x[5:6], ox[8:]]), torch.cat([og[:8], g[5:6], og[8:]]))
            t.eq(mix[8:9], want[5:6], f"composition {name}")
        # head shards: a TP rank holds HQ / tp adjacent heads
        for tp, hq in recipe.HEADS_27B.items():
            parts = [f(x[:256, r * hq:(r + 1) * hq], g[:256, r * hq:(r + 1) * hq]) for r in range(tp)]
            t.eq(torch.cat(parts, dim=1), want[:256], f"head shards tp={tp}")
        # the model's operand: the gate is the last column block of ONE packed q|k|v|gate projection output
        for tp, hq in ((1, HQ), (2, 12), (4, 6)):
            packed = torch.cat([torch.zeros(256, 3 * 8 * D, dtype=torch.bfloat16, device="cuda"),
                                g[:256, :hq].reshape(256, hq * D)], dim=1).contiguous()
            view = packed[:, 3 * 8 * D:].view(256, hq, D)
            t.true(not view.is_contiguous(), "the packed gate view is strided")
            t.eq(f(x[:256, :hq], view), want[:256, :hq], f"packed projection gate view tp={tp}")
        t.eq(f(x[:8].reshape(8, HQ * D), g[:8].reshape(8, HQ * D)).view(8, HQ, D), want[:8], "2-D operands")
        t.eq(f(x[:8], g[:8].reshape(8, 1, HQ * D)), want[:8], "megatron's [T, 1, hq * d] gate view")
        odd = torch.empty(4 * HQ * D + 1, dtype=torch.bfloat16, device="cuda")
        odd[1:].view(4, HQ, D).copy_(x[:4])
        t.eq(f(odd[1:].view(4, HQ, D), g[:4]), want[:4], "misaligned storage (scalar launch)")
        t.eq(f(x[:64].transpose(0, 1), g[:64].transpose(0, 1)).transpose(0, 1), want[:64], "transposed operands")
    xg, gg = x[:300].clone().requires_grad_(True), g[:300].clone().requires_grad_(True)
    y = f(xg, gg)
    t.eq(y.detach(), want[:300], "trainer == engine")
    y.float().sum().backward()
    t.true(bool(torch.isfinite(xg.grad.float()).all() and torch.isfinite(gg.grad.float()).all()), "trainer backward is finite")
    # backward == the stated VJP evaluated by ATen in fp32 (sigmoid as 1 / (1 + exp(-g)))
    with torch.no_grad():
        dy = torch.ones_like(want[:300])
        sg = 1.0 / (1.0 + torch.exp(-g[:300].float()))
        t.eq(xg.grad, (dy.float() * sg).bfloat16(), "dx == rn_bf16(dy * sg)")
        t.eq(gg.grad, ((dy.float() * x[:300].float()) * (sg * (1.0 - sg))).bfloat16(), "dg == rn_bf16((dy * x) * (sg * (1 - sg)))")
    return t.done()


def _cases():
    out = [("gate|all-bf16-gates", _all_gates())]
    for tp, hq in sorted(recipe.HEADS_27B.items()):
        for tok in ((1, 64, 256, 2048) if tp in (1, 2, 4) else (64,)):
            out.append((f"gate|hq={hq}|tp={tp}|T={tok}", (C.bf16(f"sc|x|{hq}|{tok}", (tok, hq, D), 2.0),
                                                         C.bf16(f"sc|g|{hq}|{tok}", (tok, hq, D), 4.0))))
    return out


def run_scenarios(side: Side) -> dict:
    records = {}
    with torch.no_grad():
        for case, (x, g) in _cases():
            records[case] = {"in": C.sha(x, g), "out": C.sha(side.sigmoid_gate(x.cuda(), g.cuda()))}
    return records


def recipe_record() -> dict:
    return {"recipe": recipe.RECIPE_ID, "version": recipe.VERSION, "digest": recipe.digest()}


def scenarios(side: Side) -> dict:
    t = C.Tally("attention.gate scenarios")
    records = run_scenarios(side)
    n = C.compare_bundle(t, C.read_bundle(ORACLE), records, recipe_record())
    return t.done(records=len(records), twin_bundle_hashes_compared=n)


def write_bundle(side: Side) -> dict:
    records = run_scenarios(side)
    C.write_bundle(ORACLE, suite="isoexec_hetero_attention_gate_scenarios", recipe=recipe_record(), records=records,
                   written_by=f"gate_sm90_100 on {side.arch} (isoexec.ops.attention.hetero_gate.battery.write_bundle)")
    return {"records": len(records), "path": str(ORACLE)}


__all__ = ["invariance", "recipe_record", "reference", "run_scenarios", "scenarios", "write_bundle"]
