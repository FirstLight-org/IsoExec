"""Oracles for the GLM pooled selector and the absorbed attention (CPU or GPU, torch / numpy).

* ``pool_oracle``      -- GLM's pooling equation in float64 with the equation's own dtype boundaries
                          (probability -> bf16, product -> bf16, sum -> bf16), i.e. the source
                          program without fp32 intermediate rounding.
* ``score_oracle``     -- float64 pooled scores from given pooled keys.
* ``table_from_scores``-- the exact declared selection (tie policy, fixed-slot layout) from given
                          scores; the top-k stage's bitwise oracle.
* ``canonical_reference_table`` -- the module oracle's table re-laid into the fixed-slot layout.
* ``score_interpreter``-- the policy-generated score schedule executed term by term on the CPU (the K16 chain
                          through the fitted tensor-core model, the 32-head sum as one segment on 8 lanes):
                          the bitwise oracle of the score kernel, independent of its source.
* ``abs_oracle``       -- float64 absorbed attention over member lists (zero on empty).
"""

from __future__ import annotations

import torch


def _extent(mask):
    count = mask.sum(-1)
    first = torch.where(count > 0, mask.long().argmax(-1), torch.full_like(count, mask.shape[1]))
    return first.long(), count.long()


def pool_oracle(k, gate, ape, mask, pool_size):
    """bf16 [B, Tk//P, D]: float64 arithmetic, bf16 at the equation's two cast points; rows past a
    row's complete pools are zero."""
    b, tk, d = k.shape
    p = pool_size
    first, count = _extent(mask)
    npmax = tk // p
    out = torch.zeros(b, max(npmax, 1), d, dtype=torch.bfloat16, device=k.device)
    for r in range(b):
        n = int(count[r]) // p
        if n == 0:
            continue
        f = int(first[r])
        kk = k[r, f:f + n * p].double().view(n, p, d)
        gg = gate[r, f:f + n * p].double().view(n, p, d) + ape.double()[None]
        prob = gg.softmax(dim=1).to(torch.bfloat16).double()
        prod = (prob * kk).to(torch.bfloat16).double()
        out[r, :n] = prod.sum(1).to(torch.bfloat16)
    return out


def pool_emulation(k, gate, ape, mask, pool_size):
    """The declared fp32 pooling program re-stated in torch (same rounding points and fold order;
    torch.exp may differ from the kernel's expf by an ulp)."""
    b, tk, d = k.shape
    p = pool_size
    first, count = _extent(mask)
    out = torch.zeros(b, max(tk // p, 1), d, dtype=torch.bfloat16, device=k.device)
    for r in range(b):
        n = int(count[r]) // p
        if n == 0:
            continue
        f = int(first[r])
        kk = k[r, f:f + n * p].float().view(n, p, d)
        lg = gate[r, f:f + n * p].float().view(n, p, d) + ape.float()[None]
        m = lg.max(1, keepdim=True).values
        e = torch.exp(lg - m)
        tot = e[:, 0]
        for s in range(1, p):
            tot = tot + e[:, s]
        acc = torch.zeros(n, d, device=k.device, dtype=torch.float32)
        for s in range(p):
            pb = (e[:, s] / tot).to(torch.bfloat16).float()
            acc = acc + (pb * kk[:, s]).to(torch.bfloat16).float()
        out[r, :n] = acc.to(torch.bfloat16)
    return out


def pool_error_bound(k, gate, ape, mask, pool_size):
    """Per element: what one flipped bf16 rounding of each probability and product can move the
    output by (2^-8 relative per term), plus the final rounding (half an ulp at 2^-8)."""
    b, tk, d = k.shape
    p = pool_size
    first, count = _extent(mask)
    out = torch.zeros(b, max(tk // p, 1), d, dtype=torch.float64, device=k.device)
    for r in range(b):
        n = int(count[r]) // p
        if n == 0:
            continue
        f = int(first[r])
        kk = k[r, f:f + n * p].double().view(n, p, d)
        gg = gate[r, f:f + n * p].double().view(n, p, d) + ape.double()[None]
        terms = (gg.softmax(dim=1) * kk).abs()
        val = (gg.softmax(dim=1) * kk).sum(1).abs()
        out[r, :n] = 2.0 ** -7 * terms.sum(1) + 2.0 ** -8 * val
    return out


def score_oracle(q, weights, pooled, mask, tk, pool_size):
    """float64 [B, Tq, NP] with -inf at pools a query may not select."""
    b, tq, h, d = q.shape
    first, count = _extent(mask)
    w = weights.double() * (h ** -0.5)
    dot = torch.einsum("bthd,bpd->bthp", q.double(), pooled.double()) * (d ** -0.5)
    s = torch.einsum("bth,bthp->btp", w, dot.clamp_min(0))
    pos = tk - tq + torch.arange(tq, device=q.device)
    valid = (pos[None] >= first[:, None]) & (pos[None] < (first + count)[:, None]) & (count[:, None] > 0)
    nc = torch.where(valid, (pos[None] - first[:, None] + 1) // pool_size, 0)
    j = torch.arange(pooled.shape[1], device=q.device)
    return s.masked_fill(j[None, None] >= nc[..., None], float("-inf")), nc, valid


def _mono(scores):
    x = (scores.float() + 0.0).view(torch.int32).long() & 0xFFFFFFFF
    key = torch.where((x & 0x80000000) != 0, (~x) & 0xFFFFFFFF, x | 0x80000000)
    return torch.where(scores.isnan(), torch.full_like(key, 0xFFFFFFFF), key)


def table_from_scores(scores, mask, tq, tk, pool_size, topk):
    """The declared selection from given fp32 scores (bitwise oracle of the top-k stage)."""
    b = scores.shape[0]
    p = pool_size
    kp = topk // p
    first, count = _extent(mask)
    out = torch.full((b, tq, topk + p - 1), -1, dtype=torch.int32, device="cpu")
    for r in range(b):
        f, c = int(first[r]), int(count[r])
        for i in range(tq):
            pos = tk - tq + i
            if c == 0 or pos < f or pos >= f + c:
                continue
            nc = (pos - f + 1) // p
            if nc:
                key = _mono(scores[r, i, :nc].cpu())
                order = torch.sort(key, descending=True, stable=True).indices[:kp]   # ties: low id
                toks = (f + order[:, None] * p + torch.arange(p)[None]).flatten()
                out[r, i, :toks.numel()] = toks.int()
            nvis = pos - f + 1
            nt = nvis % p
            out[r, i, kp * p:kp * p + nt] = torch.arange(f + nc * p, f + nc * p + nt, dtype=torch.int32)
    return out


def canonical_reference_table(table, mask, pool_size, topk):
    """Re-lay a module-oracle table into the fixed-slot layout.

    The oracle concatenates ``k' = min(topk/P, kept)`` pool slots (``kept`` = the batch's largest
    complete-pool count, a batch-dependent width) with the P-1 tail slots, then pads. The fixed-slot
    layout puts the pools at [0, topk) and the tail at [topk, topk+P-1) for every row."""
    p, kp = pool_size, topk // pool_size
    _, count = _extent(mask)
    kprime = min(kp, int((count // p).max()) if count.numel() else 0)
    out = torch.full_like(table, -1)
    out[..., :kprime * p] = table[..., :kprime * p]
    out[..., kp * p:kp * p + p - 1] = table[..., kprime * p:kprime * p + p - 1]
    return out


def table_sets(table):
    """Per-query sorted lists of selected token ids (the set the attention consumes)."""
    return [[sorted(v for v in row if v >= 0) for row in rows] for rows in table.tolist()]


def head_sum_lanes(v, lanes=8):
    """The policy's sum of one segment on ``lanes`` interleaved lanes: lane l is the chain from +0 over terms
    l, l + lanes, ...; the lanes fold by the adjacent tree; fp32 throughout. ``v`` float32 numpy [..., n]."""
    import numpy as np

    v = np.asarray(v, np.float32)
    parts = []
    for l in range(lanes):
        acc = np.zeros(v.shape[:-1], np.float32)
        for h in range(l, v.shape[-1], lanes):
            acc = (acc + v[..., h]).astype(np.float32)
        parts.append(acc)
    while len(parts) > 1:
        parts = [(parts[i] + parts[i + 1]).astype(np.float32) for i in range(0, len(parts), 2)]
    return parts[0]


def score_interpreter(q, weights, pooled):
    """fp32 numpy [NP]: one query's index scores over ``pooled`` [NP, D] by the generated schedule.

    ``q`` bf16 [H, D], ``weights`` bf16 or fp32 [H]. idot: one chain of D / 16 K16 steps from +0 (the tensor-core
    step model fitted to the device, ``sparse_sm100.reference.CpuPrims.mma_f16``); the term
    ``(fp32(w) * fp32(H**-0.5)) * relu(idot * fp32(D**-0.5))``; iscore: ``head_sum_lanes`` then ``+ 0``."""
    import numpy as np

    from isoexec.ops.attention.sparse_sm100.reference import CpuPrims

    h, d = q.shape
    qn = q.float().cpu().numpy().astype(np.float64)
    pn = pooled.float().cpu().numpy().astype(np.float64)
    acc = np.zeros((h, pn.shape[0]), np.float32)
    for c0 in range(0, d, 16):
        acc = CpuPrims.mma_f16(acc, qn[:, c0:c0 + 16], pn[:, c0:c0 + 16])
    ds, hs = np.float32(d ** -0.5), np.float32(h ** -0.5)
    r = (acc * ds).astype(np.float32)
    r = np.where(r < 0, np.float32(0), r).astype(np.float32)
    w = (weights.float().cpu().numpy().astype(np.float32) * hs).astype(np.float32)
    v = (w[:, None] * r).astype(np.float32)                       # [H, NP]
    return (head_sum_lanes(v.T) + np.float32(0)).astype(np.float32)


def abs_oracle(q, latent, weight, lists, *, d_head=256):
    """float64 [R, H, d_head]: the absorbed attention's value over the reals. ``q`` [R, H, d_head], ``latent``
    [S, 512], ``weight`` = kv_b_proj.weight [H * 2 * d_head, 512] (head h: d_head rows W_k then d_head rows W_v),
    ``lists`` int [R, K] latent rows (-1 pads)."""
    r, h, _ = q.shape
    w = weight.double().view(h, 2 * d_head, -1)
    wk, wv = w[:, :d_head], w[:, d_head:]
    out = torch.zeros(r, h, d_head, dtype=torch.float64, device=q.device)
    for i in range(r):
        ids = lists[i][lists[i] >= 0].long()
        if ids.numel() == 0:
            continue
        c = latent[ids].double()                                       # [n, 512]
        qa = torch.einsum("hd,hdc->hc", q[i].double(), wk)
        s = (qa @ c.T) * d_head ** -0.5
        p = torch.softmax(s, -1)
        out[i] = torch.einsum("hc,hdc->hd", p @ c, wv)
    return out


# =================================================================================================
# The absorbed attention's generated schedule, executed term by term (numpy). Independent of the kernels' sources:
# written from the region (qa, sc, ol, O) and the schedule policy's output (schedule.generate), with the reducers'
# interiors as the policy validation transcribed them. Device primitives (exp2f, the approximate division) come from
# ``prims`` (sparse_sm100's ``tests/_prims.DevicePrims`` on a GPU; ``CpuPrims`` gives the structure only).
# =================================================================================================
def _f32(x):
    import numpy as np
    return np.asarray(x, np.float32)


def _fma32(a, b, c):
    """fl32(a * b + c): the product of two fp32 values is exact in the 64-bit significand of x87 long double."""
    import numpy as np
    return (np.asarray(a, np.longdouble) * np.asarray(b, np.longdouble) + np.asarray(c, np.longdouble)).astype(np.float32)


def _bf16(x):
    from isoexec.ops.attention.sparse_sm100.reference import bf16_round
    return bf16_round(_f32(x))


def k16_zero_chain(a, b, prims):
    """One segment, one lane: ``sum_k a[m, k] b[n, k]`` as ascending K16 steps from +0. fp32 [M, N]."""
    import numpy as np
    acc = np.zeros((a.shape[0], b.shape[0]), np.float32)
    for c0 in range(0, a.shape[1], 16):
        acc = prims.mma_f16(acc, a[:, c0:c0 + 16].astype(np.float64), b[:, c0:c0 + 16].astype(np.float64))
    return acc


def qk_two_rails(q, k, prims, lanes=2, unit=64):
    """``sc``: one segment of 512 dims on two interleaved lanes of 64-dim units (rail r: chunks r, r + 2, ...), each
    rail a K16 chain whose first step has no accumulator; the rails added once. fp32 [H, N]."""
    import numpy as np
    rails = []
    for r in range(lanes):
        acc = None
        for u in range(r, q.shape[1] // unit, lanes):
            for c0 in range(u * unit, (u + 1) * unit, 16):
                acc = prims.mma_f16(acc, q[:, c0:c0 + 16].astype(np.float64), k[:, c0:c0 + 16].astype(np.float64))
        rails.append(acc)
    return (rails[0] + rails[1]).astype(np.float32)


def dualrail_rows(q_abs, latent, ids, scale, prims, tile=64):
    """``ol`` for one query row: ``q_abs`` fp32 numpy [H, 512] (bf16 values), ``latent`` [S, 512], ``ids`` int [K]
    (-1 pads, K a multiple of the tile). Rule 1: tiles of 64 list positions, one continued chain. Returns the bf16
    values [H, 512] as fp32."""
    import numpy as np
    h = q_abs.shape[0]
    c = np.float32(float(scale) * 1.4426950408889634)
    m = np.full(h, -1e30, np.float32)
    l0 = np.zeros(h, np.float32)
    l1 = np.zeros(h, np.float32)
    real = np.full(h, -np.inf, np.float32)
    o = None
    ninf = np.float32(-np.inf)
    for t0 in range(0, len(ids), tile):
        idx = np.asarray(ids[t0:t0 + tile])
        valid = idx >= 0
        rows = np.where(valid[:, None], latent[np.where(valid, idx, 0)], np.float32(0)).astype(np.float32)
        s = qk_two_rails(q_abs, rows, prims)
        s = np.where(valid[None, :], s, ninf).astype(np.float32)

        def hmax(b):
            acc = np.full(h, ninf, np.float32)
            for i in range(16):
                acc = np.fmax(acc, s[:, b + i])
            return acc
        with np.errstate(invalid="ignore", over="ignore"):
            cur = np.fmax((np.fmax(hmax(0), hmax(16)) * c).astype(np.float32),
                          (np.fmax(hmax(32), hmax(48)) * c).astype(np.float32))
            real = np.fmax(real, cur)
            resc = (cur - m).astype(np.float32) > np.float32(6.0)
            m2 = np.where(resc, np.fmax(cur, m), m).astype(np.float32)
            a = np.where(resc, prims.exp2f((m - m2).astype(np.float32)), np.float32(1)).astype(np.float32)
            x = prims.exp2f(_fma32(s, c, -m2[:, None]))

        def lane(b):
            acc = np.zeros(h, np.float32)
            for i in range(16):
                acc = (acc + x[:, b + 2 * i]).astype(np.float32)
            return acc
        l0 = _fma32(l0, a, (lane(0) + lane(1)).astype(np.float32))
        l1 = _fma32(l1, a, (lane(32) + lane(33)).astype(np.float32))
        p = _bf16(x).astype(np.float64)
        v = rows.astype(np.float64)
        acc = None if o is None else np.where(resc[:, None], (o * a[:, None]).astype(np.float32), o).astype(np.float32)
        for c0 in range(0, tile, 16):
            acc = prims.mma_f16(acc, p[:, c0:c0 + 16], v[c0:c0 + 16, :].T)
        m, o = m2, acc
    empty = real == ninf
    l = (np.where(empty, 0, l0) + np.where(empty, 0, l1)).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(l == 0, np.float32(0), prims.divf(np.ones_like(l), np.where(l == 0, np.float32(1), l))).astype(np.float32)
    return _bf16((o * inv[:, None]).astype(np.float32))


def abs_interpreter(q, latent, weight, ids, prims, *, d_head=256, stages=False):
    """One query row of the absorbed attention by the generated schedule: ``q`` bf16 [H, d_head], ``latent`` bf16
    [S, 512], ``weight`` bf16 [H * 2 * d_head, 512], ``ids`` int [KCAP]. Returns the bf16 output values, fp32 numpy
    [H, d_head] (and ``(q_abs, o_lat)`` with ``stages``)."""
    import numpy as np
    h = q.shape[0]
    qn = q.float().cpu().numpy()
    w = weight.float().cpu().numpy().reshape(h, 2 * d_head, -1)
    lat = latent.float().cpu().numpy()
    # qa: one segment of d_head dims, K16 steps from +0, one cast
    q_abs = np.stack([_bf16(k16_zero_chain(qn[i:i + 1], w[i, :d_head].T, prims))[0] for i in range(h)])
    o_lat = dualrail_rows(q_abs, lat, list(ids), d_head ** -0.5, prims)
    # O: one segment of 512 dims, K16 steps from +0, one cast
    out = np.stack([_bf16(k16_zero_chain(o_lat[i:i + 1], w[i, d_head:], prims))[0] for i in range(h)])
    return (out, q_abs, o_lat) if stages else out
