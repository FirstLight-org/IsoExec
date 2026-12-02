"""The norm battery both sides run (``norms_sm90_100`` on Hopper, ``norms_sm100_90`` on Blackwell): one code path.

``reference``   kernels == the literal CPU evaluation of the recipe (``reference.py``)
``invariance``  bitwise: repeats, batch size, row position, batch composition, views, engine path == trainer path,
                fused == unfused, the GDN value-head shards of TP 1 / 2 / 4
``scenarios``   output hashes of a fixed corpus at the 27B shapes, compared with (or written to) the twin bundle
"""

from __future__ import annotations

import torch

from isoexec.ops import _hetero_corpus as C
from isoexec.ops.norms import hetero_recipe as recipe
from isoexec.ops.norms.hetero_norms import ORACLE, reference as R
from isoexec.ops.norms.hetero_norms.binding import Side

EPS = 1e-6
H, DV, HV = recipe.WIDTHS_27B["hidden"], recipe.WIDTHS_27B["gdn_value_head"], 48
#: Rows per call: decode batches 1..256, prefill / trainer packed streams.
BATCHES = (1, 2, 3, 7, 8, 31, 32, 33, 64, 127, 128, 129, 255, 256, 257, 1024, 4096)


def _x(tag, m, n, scale=3.0):
    return C.bf16(f"norms|x|{tag}|{m}|{n}", (m, n), scale).cuda()


def _w(tag, n, zero_centered):
    w = C.normal(f"norms|w|{tag}|{n}", (n,), 0.5)
    return (w if zero_centered else 1.0 + w).to(torch.bfloat16).cuda()


def reference(side: Side) -> dict:
    """Kernel == literal DAG. RMS / fused add on the CPU alone; the gate's expf table from the device."""
    O, t = side.ops, C.Tally("norms reference")
    with torch.no_grad():
        for n in (H, 2048, 768, DV, 384):
            for zc in (False, True):
                x, w = _x("ref", 257, n), _w("ref", n, zc)
                t.eqv(O.rms_norm(x, w, EPS, zc).cpu(), R.rms_norm(x, w, EPS, zc), f"rms N={n} zc={zc}")
        for scale in (1e-3, 3.0, 1e3):
            x, r, w = _x(f"add{scale}", 129, H, scale), _x(f"res{scale}", 129, H, scale), _w("add", H, True)
            y, h = O.add_rms_norm_fused(x, r, w, EPS, True)
            ry, rh = R.add_rms_norm(x, r, w, EPS, True)
            t.eqv(h.cpu(), rh, f"add h scale={scale}")
            t.eqv(y.cpu(), ry, f"add y scale={scale}")
        expf = lambda v: R.device_expf(v, "cuda")  # noqa: E731
        for hv in (HV, 24, 12):
            x, z, w = _x("gx", 33 * hv, DV).view(33, hv, DV), _x("gz", 33 * hv, DV, 4.0).view(33, hv, DV), _w("g", DV, True)
            t.eqv(O.gated_rms_norm(x, z, w, EPS, True).cpu(), R.gated_rms_norm(x, z, w, EPS, True, expf=expf),
                 f"gated hv={hv}")
        # every bf16 gate value (the whole domain of the gate's expf), against the literal DAG
        z = C.all_bf16().view(512, 1, DV).cuda()
        x = _x("gx-all", 512, DV).view(512, 1, DV)
        t.eqv(O.gated_rms_norm(x, z, _w("g", DV, True), EPS, True).cpu(),
             R.gated_rms_norm(x, z, _w("g", DV, True), EPS, True, expf=expf), "gated, all 65536 gate values")
    return t.done()


def invariance(side: Side) -> dict:
    O, t = side.ops, C.Tally("norms invariance")
    zc = True
    with torch.no_grad():
        w, big = _w("inv", H, zc), _x("inv", 4096, H)
        res = _x("inv-res", 4096, H)
        want = O.rms_norm(big, w, EPS, zc)
        want_y, want_h = O.add_rms_norm_fused(big, res, w, EPS, zc)
        t.eq(O.rms_norm(big, w, EPS, zc), want, "repeat rms")
        t.eq(O.add_rms_norm_fused(big, res, w, EPS, zc)[0], want_y, "repeat add")
        # fused == unfused (the trainer keeps the separate add and norm when the pass does not fuse)
        t.eq(want_h, res + big, "fused h == bf16 add")
        t.eq(want_y, O.rms_norm(res + big, w, EPS, zc), "fused y == rms(add)")
        for b in BATCHES:
            for start in sorted({0, (4096 - b) // 2, 4096 - b}):
                sl = slice(start, start + b)
                t.eq(O.rms_norm(big[sl], w, EPS, zc), want[sl], f"rms batch {b} at {start}")
                y, h = O.add_rms_norm_fused(big[sl], res[sl], w, EPS, zc)
                t.eq(y, want_y[sl], f"add batch {b} at {start}")
                t.eq(h, want_h[sl], f"add h batch {b} at {start}")
        # composition: a row among other neighbours (zeros, huge, inf / NaN rows)
        probe = big[100:101]
        for name, other in (("zeros", torch.zeros_like(big[:63])), ("huge", big[:63] * 1e30),
                            ("nan", torch.full_like(big[:63], float("nan"))), ("inf", torch.full_like(big[:63], float("inf")))):
            mix = torch.cat([other[:31], probe, other[31:]])
            t.eq(O.rms_norm(mix, w, EPS, zc)[31:32], want[100:101], f"rms composition {name}")
            t.eq(O.add_rms_norm_fused(mix, torch.cat([other[:31], res[100:101], other[31:]]), w, EPS, zc)[0][31:32],
                 want_y[100:101], f"add composition {name}")
        # views: [B, S, N], a strided row view, a misaligned (odd element offset) copy
        t.eq(O.rms_norm(big.view(64, 64, H), w, EPS, zc).view(4096, H), want, "3-D view")
        t.eq(O.rms_norm(big[::3], w, EPS, zc), want[::3], "strided rows")
        pad = torch.empty(64 * H + 1, dtype=torch.bfloat16, device="cuda")
        pad[1:].view(64, H).copy_(big[:64])
        t.eq(O.rms_norm(pad[1:].view(64, H), w, EPS, zc), want[:64], "misaligned storage")
        t.eq(O.rms_norm(big[:64], w.float().bfloat16().float(), EPS, zc), want[:64], "fp32 weight with the bf16 value")
    # engine path (no grad) == trainer path (autograd Functions, saved rstd) on the same rows
    xg, rg, wg = big[:513].clone().requires_grad_(True), res[:513].clone().requires_grad_(True), w.clone().requires_grad_(True)
    t.eq(O.rms_norm(xg, wg, EPS, zc).detach(), want[:513], "trainer rms == engine rms")
    y, h = O.add_rms_norm_fused(xg, rg, wg, EPS, zc)
    t.eq(y.detach(), want_y[:513], "trainer fused add == engine")
    t.eq(h.detach(), want_h[:513], "trainer fused h == engine")
    (y.float().sum() + h.float().sum()).backward()
    t.true(all(g is not None and bool(torch.isfinite(g.float()).all()) for g in (xg.grad, rg.grad, wg.grad)),
           "trainer backward produced finite x / residual / weight gradients")
    # gated out-norm: the GDN value heads are sharded across TP ranks (rows are (token, head))
    with torch.no_grad():
        T = 257
        x, z, wd = _x("gi", T * HV, DV).view(T, HV, DV), _x("gzi", T * HV, DV, 4.0).view(T, HV, DV), _w("gi", DV, True)
        full = O.gated_rms_norm(x, z, wd, EPS, True)
        t.eq(O.gated_rms_norm(x, z, wd, EPS, True), full, "repeat gated")
        for tp in (2, 4, 8):  # engine TP2, trainer TP4 (and 8): each rank holds HV / tp heads
            hv = HV // tp
            parts = [O.gated_rms_norm(x[:, r * hv:(r + 1) * hv], z[:, r * hv:(r + 1) * hv], wd, EPS, True) for r in range(tp)]
            t.eq(torch.cat(parts, dim=1), full, f"gated head shards tp={tp}")
        for b in (1, 2, 64, 128, 256):
            for start in (0, T - b):
                t.eq(O.gated_rms_norm(x[start:start + b], z[start:start + b], wd, EPS, True), full[start:start + b],
                     f"gated batch {b} at {start}")
        # the gate as the strided slice of a packed projection output it is in the model
        packed = torch.cat([z, torch.zeros(T, HV, 8, dtype=z.dtype, device="cuda")], dim=2)
        t.eq(O.gated_rms_norm(x, packed[:, :, :DV], wd, EPS, True), full, "gate as a strided view")
    xg, zg, wg = x[:65].clone().requires_grad_(True), z[:65].clone().requires_grad_(True), wd.clone().requires_grad_(True)
    t.eq(O.gated_rms_norm(xg, zg, wg, EPS, True).detach(), full[:65], "trainer gated == engine gated")
    return t.done()


def _cases():
    """The fixed corpus: (case id, kind, operands on CPU)."""
    out = []
    for m in (1, 64, 256, 2048):
        for zc in (True, False):
            out.append((f"rms|N={H}|M={m}|zc={int(zc)}", "rms", (C.bf16(f"sc|x|{m}", (m, H), 3.0), None,
                                                              _w(f"sc{int(zc)}", H, zc).cpu(), zc)))
        out.append((f"add|N={H}|M={m}", "add", (C.bf16(f"sc|x|{m}", (m, H), 3.0), C.bf16(f"sc|r|{m}", (m, H), 3.0),
                                               _w("sc1", H, True).cpu(), True)))
    for hv, tok in ((HV, 1), (HV, 64), (HV, 256), (24, 64), (12, 64)):
        out.append((f"gated|N={DV}|hv={hv}|T={tok}", "gated",
                    (C.bf16(f"sc|gx|{hv}|{tok}", (tok, hv, DV), 3.0), C.bf16(f"sc|gz|{hv}|{tok}", (tok, hv, DV), 4.0),
                     _w("scg", DV, True).cpu(), True)))
    out.append((f"gated|N={DV}|all-bf16-gates", "gated",
                (C.bf16("sc|gx|all", (512, 1, DV), 3.0), C.all_bf16().view(512, 1, DV), _w("scg", DV, True).cpu(), True)))
    return out


def run_scenarios(side: Side) -> dict:
    O, records = side.ops, {}
    with torch.no_grad():
        for case, kind, (x, other, w, zc) in _cases():
            ins = C.sha(x, w) if other is None else C.sha(x, other, w)
            xd, wd = x.cuda(), w.cuda()
            if kind == "rms":
                out = C.sha(O.rms_norm(xd, wd, EPS, zc))
            elif kind == "add":
                y, h = O.add_rms_norm_fused(xd, other.cuda(), wd, EPS, zc)
                out = C.sha(y, h)
            else:
                out = C.sha(O.gated_rms_norm(xd, other.cuda(), wd, EPS, zc))
            records[case] = {"in": ins, "out": out}
    return records


def recipe_record() -> dict:
    return {"recipe": recipe.RECIPE_ID, "version": recipe.VERSION, "digest": recipe.digest()}


def scenarios(side: Side) -> dict:
    """Run the corpus and compare with the committed twin bundle (when there is one)."""
    t = C.Tally("norms scenarios")
    records = run_scenarios(side)
    n = C.compare_bundle(t, C.read_bundle(ORACLE), records, recipe_record())
    return t.done(records=len(records), twin_bundle_hashes_compared=n)


def write_bundle(side: Side) -> dict:
    records = run_scenarios(side)
    C.write_bundle(ORACLE, suite="isoexec_hetero_norms_scenarios", recipe=recipe_record(), records=records,
                   written_by=f"norms_sm90_100 on {side.arch} (isoexec.ops.norms.hetero_norms.battery.write_bundle)")
    return {"records": len(records), "path": str(ORACLE)}


__all__ = ["invariance", "recipe_record", "reference", "run_scenarios", "scenarios", "write_bundle"]
