"""The LITERAL reference of the heterogeneous class's GDN recipes: the stated DAG, one operation at a time.

This is the oracle a host is checked against (``battery.py``): the fast kernels must reproduce it bit for bit.
It shares no code with them. Every step below is a single call into ``kernels/reference/prims.cu`` -- one
explicitly rounded fp32 operation per element (``add`` / ``sub`` / ``mul`` / ``fma`` / ``div`` / ``rsqrt``, the
toolkit's ``expf`` / ``log1pf``, ``fdividef``, the bf16 narrowing ``rn``) or one tensor-core chain for ONE output
element (``dot``: ascending ``m16n8k16`` updates with a single live row and column, every other operand element
+0). The ORDER of every reduction is written here, in Python, and it is the order ``ops/gdn/hetero_recipe.py``
states: FOLD (32 lanes of 4-term fma leaves, adjacent-pair tree), the chunk-interior solve (4-term fma leaves,
adjacent-pair trees), ascending K16 chains, one continued chain over the chunks of a sequence.

The statement is CAUSAL: row ``j`` of a chunk reads rows ``<= j`` of that chunk and the chunk-start state, and
every operand a later row would supply is the literal +0 (``nvalid`` in the chains; the zero tails of the solve).
A chain over the rows of a chunk is ALWAYS its ``BLOCK / K_STEP`` = 4 steps, whatever the row -- the schedule
policy's program: one continued chain, no step keyed on the row's position -- so the steps past row j's own
16-row block run on +0 operands; they are not skipped. That is what makes one-shot prefill, chunked prefill and
token-by-token decode one function.

A tensor-core update has no scalar model here (its internal rounding is the instruction's), so ``dot`` executes
the instruction itself. What the comparison against the fast kernels therefore establishes on a device is: the
kernels' order, operand placement, pruning and launch structure are the stated ones, GIVEN that device's K16.
That K16 is the same function on both devices is the cross-device evidence's job (``kernels/RECIPE.md``
section 4; ``battery.py::mma_probe`` fingerprints the instruction alone).

Slow on purpose (hundreds of small launches per chunk); corpus-sized inputs only.
"""

from __future__ import annotations

import math

import torch

from isoexec.ops.gdn import hetero_recipe as recipe
from isoexec.ops.gdn import hetero_recipe_conv as conv_recipe
from isoexec.ops.gdn.hetero_gdn import _extension

D = recipe.HEAD_DIM
C = recipe.BLOCK
KS = recipe.K_STEP
LANES = recipe.L2_ACCUMULATORS
LEAF = recipe.L2_LEAF
XLEAF = recipe.X_LEAF
BLK = 16                         # rows of one block of the chunk-interior solve (one m16 tile)
SCALE = 1.0 / math.sqrt(D)


class Lit:
    """The primitives, with broadcasting. Every method is ONE operation per output element."""

    def __init__(self, device, arch: str | None = None):
        self.dev = torch.device(device)
        self.p = _extension.reference(arch or _extension.live_arch())

    def c(self, value: float) -> torch.Tensor:
        return torch.tensor(float(value), dtype=torch.float32, device=self.dev)

    def _args(self, *xs):
        ts = [x if torch.is_tensor(x) else self.c(x) for x in xs]
        assert all(t.dtype == torch.float32 for t in ts), [t.dtype for t in ts]
        return [t.contiguous() for t in torch.broadcast_tensors(*ts)]

    def add(self, x, y):
        return self.p.ew("add", *self._args(x, y))

    def sub(self, x, y):
        return self.p.ew("sub", *self._args(x, y))

    def mul(self, x, y):
        return self.p.ew("mul", *self._args(x, y))

    def fma(self, x, y, z):
        """rn(x * y + z), one rounding."""
        return self.p.ew("fma", *self._args(x, y, z))

    def div(self, x, y):
        return self.p.ew("div", *self._args(x, y))

    def fdividef(self, x, y):
        return self.p.ew("fdividef", *self._args(x, y))

    def rsqrt(self, x):
        return self.p.ew("rsqrt", *self._args(x))

    def exp(self, x):
        return self.p.ew("exp", *self._args(x))

    def log1p(self, x):
        return self.p.ew("log1p", *self._args(x))

    def rn(self, x):
        """fp32 -> bf16, round to nearest even."""
        return self.p.rn(x.contiguous())

    @staticmethod
    def widen(x):
        """bf16 -> fp32, exact."""
        assert x.dtype == torch.bfloat16
        return x.float()

    @staticmethod
    def neg(x):
        """Sign flip, exact."""
        return torch.neg(x)

    def dot(self, A, B, ia, ib, nsteps, nvalid, seed=None):
        """out[p] = K16 chain over steps ``0 .. nsteps[p] - 1`` of A[ia[p]] (the A operand's row) against
        B[ib[p]] (the B operand's column), from ``seed[p]`` (+0 without one); elements at or past
        ``nvalid[p]`` of both vectors are +0."""
        assert A.dtype == torch.bfloat16 and B.dtype == torch.bfloat16 and A.dim() == 2 and B.dim() == 2
        i32 = lambda t: t.to(device=self.dev, dtype=torch.int32).contiguous().view(-1)  # noqa: E731
        ia, ib, nsteps, nvalid = (i32(t) for t in torch.broadcast_tensors(ia, ib, nsteps, nvalid))
        s = None if seed is None else seed.contiguous().view(-1)
        return self.p.dot(A.contiguous(), B.contiguous(), ia, ib, s, nsteps, nvalid)


def _tree(lit: Lit, parts: list[torch.Tensor]) -> torch.Tensor:
    """Adjacent-pair tree: ((p0 + p1) + (p2 + p3)) + ..."""
    assert len(parts) & (len(parts) - 1) == 0
    while len(parts) > 1:
        parts = [lit.add(parts[i], parts[i + 1]) for i in range(0, len(parts), 2)]
    return parts[0]


# ------------------------------------------------------------------------------------------ token preparation
def l2norm(lit: Lit, x: torch.Tensor, *, query: bool, scale: float = SCALE):
    """``x`` bf16 [..., 128] -> (x^ bf16, inv fp32 [...]).  FOLD: lane l is the fma chain over elements
    [4 l, 4 l + 4) from +0; the 32 lanes merge by the adjacent-pair tree."""
    xf = lit.widen(x)
    lanes = []
    for lane in range(LANES):
        ss = torch.zeros(xf.shape[:-1], dtype=torch.float32, device=xf.device)
        for e in range(LEAF):
            xe = xf[..., LEAF * lane + e]
            ss = lit.fma(xe, xe, ss)
        lanes.append(ss)
    inv = lit.rsqrt(lit.add(_tree(lit, lanes), recipe.L2_EPS))
    factor = lit.mul(inv, lit.c(scale)) if query else inv
    return lit.rn(lit.mul(xf, factor.unsqueeze(-1))), inv


def gates(lit: Lit, a: torch.Tensor, b: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor):
    """``a``, ``b`` bf16 [n, hv]; parameters [hv] (fp32, or bf16 widened exactly) -> (lg, beta) fp32 [n, hv]."""
    A = lit.widen(A_log) if A_log.dtype == torch.bfloat16 else A_log.float()
    dt = lit.widen(dt_bias) if dt_bias.dtype == torch.bfloat16 else dt_bias.float()
    x = lit.add(lit.widen(a), dt)
    sp = torch.where(x <= recipe.SOFTPLUS_THRESHOLD, lit.log1p(lit.exp(x)), x)
    lg = lit.neg(lit.mul(lit.exp(A), sp))
    beta = lit.div(1.0, lit.add(1.0, lit.exp(lit.neg(lit.widen(b)))))
    return lg, beta


# ------------------------------------------------------------------------------------------ one chunk
def _x_block(lit: Lit, a: list, b: list) -> torch.Tensor:
    """-T4(CH4): sixteen products in four 4-term fma leaves from +0, adjacent-pair tree, negated."""
    parts = []
    for c in range(BLK // XLEAF):
        part = torch.zeros_like(torch.broadcast_tensors(a[0], b[0])[0]).contiguous()
        for e in range(XLEAF):
            part = lit.fma(a[XLEAF * c + e], b[XLEAF * c + e], part)
        parts.append(part)
    return lit.neg(_tree(lit, parts))


def solve(lit: Lit, L: torch.Tensor) -> torch.Tensor:
    """X = (I + L)^-1 for strictly lower ``L`` fp32 [hv, 64 j, 64 i], by 16-row blocks, row-causal.

    Own block (columns m of row j's block B, r = j - 16 B): X_jm = -T4 CH4(L_j,16B+e ; X_16B+e,m) for m < j,
    1 at m = j, +0 past it -- sixteen terms whose tail (e >= r) is +0 x +0.
    Earlier blocks (m < 16 B): P_jm = T16 CH4(L_j,i ; X_i,m) over i < 16 B (leaves past 4 B are +0), then
    X_jm = -T4 CH4(X_j,16B+e ; P_16B+e,m) with the P rows past j read as +0.

    Elements that do not read each other are evaluated in one call (the four own blocks side by side, the rows
    of a block's earlier-block part side by side); every element is still its own chain of single operations.
    """
    hv, dev, nb = L.size(0), L.device, C // BLK
    f32 = torch.float32
    X = torch.zeros(hv, C, C, dtype=f32, device=dev)
    # ---- own blocks: row r of every block reads rows < r of its block
    Lb = torch.stack([L[:, BLK * B:BLK * B + BLK, BLK * B:BLK * B + BLK] for B in range(nb)], 1)   # [hv, B, r, e]
    Xb = torch.zeros(hv, nb, BLK, BLK, dtype=f32, device=dev)                                    # [hv, B, r, m]
    m = torch.arange(BLK, device=dev)
    for r in range(BLK):
        l = [Lb[:, :, r, e].unsqueeze(-1) for e in range(BLK)]
        xb = [(Xb[:, :, e, :] if e < r else torch.zeros(hv, nb, BLK, dtype=f32, device=dev)) for e in range(BLK)]
        x = _x_block(lit, l, xb)
        Xb[:, :, r, :] = torch.where(m < r, x, (m == r).float().expand(hv, nb, BLK))
    for B in range(nb):
        X[:, BLK * B:BLK * B + BLK, BLK * B:BLK * B + BLK] = Xb[:, B]
    # ---- earlier blocks, block by block (block B reads every row before it)
    rr = torch.arange(BLK, device=dev).view(1, BLK, 1)
    for B in range(1, nb):
        lo = BLK * B
        leaves = []
        for c in range(BLK):
            acc = torch.zeros(hv, BLK, lo, dtype=f32, device=dev)
            if c < 4 * B:
                for e in range(XLEAF):
                    i = XLEAF * c + e
                    acc = lit.fma(L[:, lo:lo + BLK, i].unsqueeze(-1), X[:, i, :lo].unsqueeze(1), acc)
            leaves.append(acc)
        P = _tree(lit, leaves)                                                       # [hv, r, m < lo]
        y = [X[:, lo:lo + BLK, lo + e].unsqueeze(-1) for e in range(BLK)]            # [hv, r, 1]
        pc = [torch.where(e <= rr, P[:, e, :].unsqueeze(1), torch.zeros((), dtype=f32, device=dev)) for e in range(BLK)]
        X[:, lo:lo + BLK, :lo] = _x_block(lit, y, pc)
    return X


def chunk(lit: Lit, q, k, v, a, b, A_log, dt_bias, S, n: int, *, scale: float = SCALE):
    """One chunk of one sequence. ``q``, ``k`` bf16 [64, hk, 128], ``v`` [64, hv, 128], ``a``, ``b`` [64, hv]
    (rows at or past ``n`` are +0 padding and enter nothing a row < n reads); ``S`` fp32 [hv, 128 v, 128 d] the
    chunk-start state. Returns ``(out bf16 [n, hv, 128], S' or None, parts)``; ``S'`` exists when ``n == 64``."""
    dev = q.device
    hk, hv = q.size(1), v.size(1)
    rep = hv // hk
    ar = lambda count: torch.arange(count, device=dev)  # noqa: E731

    # ---- 1. k^, q^, the gates, the cumulative gate (one chain from +0 at the chunk start)
    kh, _ = l2norm(lit, k, query=False, scale=scale)                 # [64, hk, 128]
    qh, _ = l2norm(lit, q, query=True, scale=scale)
    lg, beta = gates(lit, a, b, A_log, dt_bias)                      # [64, hv]
    G = torch.zeros(C, hv, dtype=torch.float32, device=dev)
    g_prev = torch.zeros(hv, dtype=torch.float32, device=dev)
    for i in range(C):
        g_prev = lit.add(g_prev, lg[i])
        G[i] = g_prev
    G, beta = G.t().contiguous(), beta.t().contiguous()             # [hv, 64]
    gam = lit.exp(G)                                                 # [hv, 64]
    dec = lit.exp(lit.sub(G.unsqueeze(2), G.unsqueeze(1)))           # [hv, j, i] = e(G_j - G_i)

    # ---- 2. KK_ij = <k^_i, k^_j>, KQ_ij = <k^_i, q^_j>: eight ascending K16 steps over d, per key head
    khr = kh.permute(1, 0, 2).reshape(hk * C, D)                     # row hq * 64 + i
    qhr = qh.permute(1, 0, 2).reshape(hk * C, D)
    hq_, j_, i_ = torch.meshgrid(ar(hk), ar(C), ar(C), indexing="ij")                    # [hk, j, i]
    full_d = torch.full_like(i_, D // KS), torch.full_like(i_, D)
    KK = lit.dot(khr, khr, hq_ * C + i_, hq_ * C + j_, *full_d).view(hk, C, C)           # [hk, j, i]
    KQ = lit.dot(khr, qhr, hq_ * C + i_, hq_ * C + j_, *full_d).view(hk, C, C)
    KK = KK.repeat_interleave(rep, 0)                                # value head h reads key head h // rep
    KQ = KQ.repeat_interleave(rep, 0)
    jj, ii = torch.meshgrid(ar(C), ar(C), indexing="ij")
    zero = torch.zeros((), dtype=torch.float32, device=dev)
    L = torch.where(ii < jj, lit.mul(lit.mul(KK, beta.unsqueeze(2)), dec), zero)
    M = lit.rn(torch.where(ii <= jj, lit.mul(KQ, dec), zero))                          # bf16 [hv, j, i]

    # ---- 3. X = (I + L)^-1; xu, xw
    X = solve(lit, L)
    xb_ = lit.mul(X, beta.unsqueeze(1))                              # X_ji * beta_i
    xu = lit.rn(xb_)
    xw = lit.rn(lit.mul(xb_, gam.unsqueeze(1)))

    # ---- 4. u_j = rn(CHAIN_i(xu_ji, v_i)), w_j = rn(CHAIN_i(xw_ji, k^_i)): all four K16 steps, +0 past row j
    h_, j2, c_ = torch.meshgrid(ar(hv), ar(C), ar(D), indexing="ij")                      # [hv, j, col]
    steps_i, valid_i = torch.full_like(j2, C // KS), j2 + 1
    vT = v.permute(1, 2, 0).reshape(hv * D, C)                       # row h * 128 + col, over i
    kT = kh.permute(1, 2, 0).reshape(hk * D, C)                      # row hq * 128 + d, over i
    u = lit.rn(lit.dot(xu.reshape(hv * C, C), vT, h_ * C + j2, h_ * D + c_, steps_i, valid_i)).view(hv, C, D)
    w = lit.rn(lit.dot(xw.reshape(hv * C, C), kT, h_ * C + j2, (h_ // rep) * D + c_, steps_i, valid_i)).view(hv, C, D)

    # ---- 5. d_j = rn(u_j - CHAIN_d(w_j, S^)), S^ = rn(S)
    Sh = lit.rn(S).view(hv * D, D)                                   # row h * 128 + v, over d
    acc = lit.dot(w.reshape(hv * C, D), Sh, h_ * C + j2, h_ * D + c_, torch.full_like(j2, D // KS),
                  torch.full_like(j2, D)).view(hv, C, D)
    dl = lit.rn(lit.sub(lit.widen(u), acc))                          # bf16 [hv, i, v]

    # ---- 6. o_j = rn(CHAIN_i(M_ji, d_i; seed = CHAIN_d(q^_j, S^) * gam_j))
    sq = lit.dot(qhr, Sh, (h_ // rep) * C + j2, h_ * D + c_, torch.full_like(j2, D // KS),
                 torch.full_like(j2, D)).view(hv, C, D)
    seed = lit.mul(sq, gam.unsqueeze(2))
    dT = dl.permute(0, 2, 1).reshape(hv * D, C)                      # row h * 128 + v, over i
    o = lit.dot(M.reshape(hv * C, C), dT, h_ * C + j2, h_ * D + c_, steps_i, valid_i, seed=seed).view(hv, C, D)
    out = lit.rn(o).permute(1, 0, 2)[:n].contiguous()                # [n, hv, 128]

    # ---- 7. the boundary state: S' = CHAIN_i(k^_i, rn(d_i * e(G_63 - G_i)); seed = S * gam_63)
    S_next = None
    if n == C:
        lam = lit.exp(lit.sub(G[:, C - 1:C], G))                     # [hv, i]
        dtil = lit.rn(lit.mul(lit.widen(dl), lam.unsqueeze(2)))      # bf16 [hv, i, v]
        dtT = dtil.permute(0, 2, 1).reshape(hv * D, C)
        hh, v_, d_ = torch.meshgrid(ar(hv), ar(D), ar(D), indexing="ij")                  # [hv, v, d]
        seed_s = lit.mul(S, gam[:, C - 1].view(hv, 1, 1))
        S_next = lit.dot(kT, dtT, (hh // rep) * D + d_, hh * D + v_, torch.full_like(hh, C // KS),
                         torch.full_like(hh, C), seed=seed_s).view(hv, D, D)
    parts = dict(kh=kh, qh=qh, G=G, beta=beta, X=X, u=u, w=w, d=dl, M=M)
    return out, S_next, parts


# ------------------------------------------------------------------------------------------ sequences
def gdn(q, k, v, a, b, A_log, dt_bias, cu_seqlens, *, initial_state=None, arch: str | None = None):
    """The recipe over packed sequences, each from position 0 (``initial_state`` fp32 [N, hv, 128, 128], or +0).

    Returns ``(out bf16 [T, hv, 128], boundary fp32 [N, hv, 128, 128])`` -- ``boundary[s]`` is the state after
    sequence s's last COMPLETE chunk: what a record's ``S`` section holds after the call.
    """
    dev = q.device
    lit = Lit(dev, arch)
    cu = [int(x) for x in (cu_seqlens.tolist() if torch.is_tensor(cu_seqlens) else cu_seqlens)]
    hk, hv = q.size(1), v.size(1)
    recipe.check_geometry(hk, hv, q.size(2), v.size(2), where="hetero GDN reference")
    out = torch.empty(q.size(0), hv, D, dtype=torch.bfloat16, device=dev)
    bound = torch.zeros(len(cu) - 1, hv, D, D, dtype=torch.float32, device=dev)

    def pad(t, lo, n):
        z = torch.zeros(C, *t.shape[1:], dtype=t.dtype, device=dev)
        z[:n] = t[lo:lo + n]
        return z

    for s in range(len(cu) - 1):
        S = (torch.zeros(hv, D, D, dtype=torch.float32, device=dev) if initial_state is None
             else initial_state[s].to(torch.float32).clone())
        for lo in range(cu[s], cu[s + 1], C):
            n = min(C, cu[s + 1] - lo)
            o, S_next, _ = chunk(lit, *(pad(t, lo, n) for t in (q, k, v, a, b)), A_log, dt_bias, S, n)
            out[lo:lo + n] = o
            if S_next is not None:
                S = S_next
        bound[s] = S
    return out, bound


# ------------------------------------------------------------------------------------------ short convolution
def conv(x, weight, cu_seqlens, *, bias=None, initial_state=None, arch: str | None = None):
    """``hetero_conv_v1``: ``x`` bf16 [T, D], ``weight`` bf16 or fp32 [D, 4] (tap 0 the oldest), packed
    sequences; ``initial_state`` [N, D, 3] the three inputs before each sequence (oldest first), or +0.

    acc = +0; acc += w0 h3; acc += w1 h2; acc += w2 h1; acc += w3 x0 (mul_rn / add_rn: the policy's chain over the
    four taps, seeded with the reducer's neutral +0); y = fdividef(acc, 1 + expf(-acc)).
    Returns ``(out, final_state [N, D, 3])``.
    """
    dev = x.device
    lit = Lit(dev, arch)
    W = conv_recipe.WIDTH
    cu = [int(t) for t in (cu_seqlens.tolist() if torch.is_tensor(cu_seqlens) else cu_seqlens)]
    wf = (lit.widen(weight) if weight.dtype == torch.bfloat16 else weight.float()).reshape(-1, W)
    xf = lit.widen(x)
    T, Dc = xf.shape
    hist = torch.zeros(T, Dc, W, dtype=torch.float32, device=dev)   # [t, c, tap]: tap W-1 is x_t itself
    final = torch.zeros(len(cu) - 1, Dc, W - 1, dtype=x.dtype, device=dev)
    for s in range(len(cu) - 1):
        lo, hi = cu[s], cu[s + 1]
        prev = (torch.zeros(W - 1, Dc, dtype=torch.float32, device=dev) if initial_state is None
                else lit.widen(initial_state[s]).t().contiguous())          # [3, D], oldest first
        ext = torch.cat([prev, xf[lo:hi]], 0)                       # positions -3 .. len-1
        for tap in range(W):
            hist[lo:hi, :, tap] = ext[tap:tap + hi - lo]
        final[s] = ext[-(W - 1):].t().to(x.dtype)
    acc = torch.zeros(T, Dc, dtype=torch.float32, device=dev)       # the chain's seed: +0
    for tap in range(W):
        acc = lit.add(acc, lit.mul(wf[:, tap], hist[:, :, tap]))
    if bias is not None:
        acc = lit.add(acc, lit.widen(bias) if bias.dtype == torch.bfloat16 else bias.float())
    y = lit.fdividef(acc, lit.add(1.0, lit.exp(lit.neg(acc))))
    return lit.rn(y), final


__all__ = ["C", "D", "Lit", "SCALE", "chunk", "conv", "gates", "gdn", "l2norm", "solve"]
