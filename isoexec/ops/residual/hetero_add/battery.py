"""The residual-join battery, one code path for both devices: the bound op (resolved through the op table)
against the literal statement on the CPU, invariance, and the 27B scenario hashes of the twin bundle."""

from __future__ import annotations

import torch

from isoexec.ops import _hetero_corpus as C
from isoexec.ops.residual import hetero_recipe as recipe
from isoexec.ops.residual.hetero_add import ORACLE

H = 5120


def literal(h: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``rn_bf16(add_rn(fl32(h), fl32(cast(y, h.dtype))))`` on the CPU, one statement per rounding."""
    h, y = h.detach().cpu(), y.detach().cpu()
    y = y.to(h.dtype)
    s = h.float() + y.float()
    return s.to(h.dtype)


def _pairs():
    """Every bf16 value against 64 partners: zeros, subnormals, values at every exponent distance, inf, NaN."""
    a = C.all_bf16().view(-1, 1).expand(65536, 64).contiguous()
    b = torch.cat([torch.tensor([0.0, -0.0, 1.0, -1.0, float("inf"), float("-inf"), float("nan"), 3.0e-39, -3.0e-39,
                                 1e-30, -1e30, 3.3e38, -3.3e38, 0.5, 1.5, 255.0]),
                   C.normal("res|partners", (48,), 1.0) * torch.logspace(-20, 20, 48)]).to(torch.bfloat16)
    return a, b.expand(65536, 64).contiguous()


def reference(fn) -> dict:
    t = C.Tally("residual.add reference")
    with torch.no_grad():
        a, b = _pairs()
        got, want = fn(a.cuda(), b.cuda()).cpu(), literal(a, b)
        t.true(C.sha(got) == C.sha(want), "all 65536 bf16 values x 64 partners (NaN positions equal)")
        t.eq(torch.nan_to_num(got.float()), torch.nan_to_num(want.float()), "all 65536 x 64, finite values bitwise")
        for m in (1, 64, 257):
            for scale in (1e-3, 3.0, 1e4):
                h, y = C.bf16(f"res|h|{m}|{scale}", (m, H), scale), C.bf16(f"res|y|{m}|{scale}", (m, H), 3.0)
                t.eq(fn(h.cuda(), y.cuda()).cpu(), literal(h, y), f"[{m},{H}] scale {scale}")
        h, y = C.bf16("res|h|cast", (33, H), 3.0), C.normal("res|y|cast", (33, H), 3.0)   # fp32 sublayer output
        t.eq(fn(h.cuda(), y.cuda()).cpu(), literal(h, y), "fp32 sublayer output is cast to bf16, then added")
    return t.done()


def invariance(fn) -> dict:
    t = C.Tally("residual.add invariance")
    with torch.no_grad():
        h, y = C.bf16("res|inv|h", (1024, H), 3.0).cuda(), C.bf16("res|inv|y", (1024, H), 3.0).cuda()
        want = fn(h, y)
        t.eq(fn(h, y), want, "repeat")
        t.eq(fn(y, h), want, "commutes")
        for b in (1, 2, 7, 64, 128, 256, 257):
            for start in sorted({0, (1024 - b) // 2, 1024 - b}):
                t.eq(fn(h[start:start + b], y[start:start + b]), want[start:start + b], f"batch {b} at {start}")
        t.eq(fn(h[::3], y[::3]), want[::3], "strided rows")
        t.eq(fn(h.view(32, 32, H), y.view(32, 32, H)).view(1024, H), want, "3-D operands")
        for tp in (2, 4, 8):   # the hidden axis is not sharded in the model; a column shard is still the columns
            w = H // tp
            t.eq(torch.cat([fn(h[:64, r * w:(r + 1) * w], y[:64, r * w:(r + 1) * w]) for r in range(tp)], 1), want[:64],
                 f"column blocks {tp}")
    hg, yg = h[:65].clone().requires_grad_(True), y[:65].clone().requires_grad_(True)
    t.eq(fn(hg, yg).detach(), want[:65], "trainer (autograd) == engine (no grad)")
    return t.done()


def run_scenarios(fn) -> dict:
    records = {}
    with torch.no_grad():
        a, b = _pairs()
        records["add|all-bf16-x-64"] = {"in": C.sha(a, b), "out": C.sha(fn(a.cuda(), b.cuda()))}
        for m in (1, 64, 256, 2048):
            h, y = C.bf16(f"sc|res|h|{m}", (m, H), 3.0), C.bf16(f"sc|res|y|{m}", (m, H), 3.0)
            records[f"add|N={H}|M={m}"] = {"in": C.sha(h, y), "out": C.sha(fn(h.cuda(), y.cuda()))}
    return records


def recipe_record() -> dict:
    return {"recipe": recipe.RECIPE_ID, "version": recipe.VERSION, "digest": recipe.digest()}


def scenarios(fn) -> dict:
    t = C.Tally("residual.add scenarios")
    records = run_scenarios(fn)
    n = C.compare_bundle(t, C.read_bundle(ORACLE), records, recipe_record())
    return t.done(records=len(records), twin_bundle_hashes_compared=n)


def write_bundle(fn) -> dict:
    records = run_scenarios(fn)
    C.write_bundle(ORACLE, suite="isoexec_hetero_residual_add_scenarios", recipe=recipe_record(), records=records,
                   written_by="residual.add under ISOEXEC_OP_CLASS=sm90_100 (isoexec.ops.residual.hetero_add.battery.write_bundle)")
    return {"records": len(records), "path": str(ORACLE)}


__all__ = ["invariance", "literal", "recipe_record", "reference", "run_scenarios", "scenarios", "write_bundle"]
