"""Large-M row-parallel site with the reduction overlapped behind the producer GEMM (copy engines).

Per token chunk (``chunk_rows`` rows, 128-row aligned) the sm90 segment-tree GEMM writes this rank's fp32 NODE
(the policy tree's rank-subtree root, the same launch ``mm_sm90.ops.leaf_node`` makes), then -- while the next
chunk's GEMM runs on the SMs -- the copy engines push each owner's row block of that node into the owner's
symmetric receive slot [source rank], the owner folds its W slots with the policy's cross-rank tree
(``pik.plan.combine_order``: adjacent pairs in rank order, fp32 RN adds) and ONE bf16 RNE, and every rank pulls
the owners' bf16 roots into its output (csrc/mm_sm90_rp_overlap.cuh). The wire stays fp32, the tree and the
root round are the policy's, so the bits equal the serial site's for every chunking.

Engages only where it was measured to beat the serial owner site: M >= ``ISOEXEC_PIK_CE_MIN_M`` rows, TP in
``_TP`` (2), no bias, bf16 root, fp32 node wire, a P2P (symmetric memory) group, more than one hardware queue
(copy-engine queues must not serialize behind the GEMM), eager (not under capture), and a single-launch node
plan. Every rank takes the same decision: inputs are rank-uniform and the switches are agreed once per group.
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist

ENV_ON = "ISOEXEC_PIK_CE_OVERLAP"
ENV_MIN_M = "ISOEXEC_PIK_CE_MIN_M"
ENV_ROWS = "ISOEXEC_PIK_CE_ROWS"
ENV_TAIL = "ISOEXEC_PIK_CE_TAIL"
ENV_RESERVE = "ISOEXEC_PIK_CE_RESERVE_SMS"
_DEFAULT_RESERVE = 0
_DEFAULT_MIN_M = 2048
_SLOTS = 3
#: TP sizes where the overlap is used. TP8 measured 0.38x of native (35B o_proj, M 10240): at W=8 each chunk is
#: 7 small serialized peer copies per stream and the fp32 wire moves 1.5x NCCL's bytes, so the copy engines lose
#: to the flat owner kernel there; TP4 engine rows do not exist and the trainer runs one hardware queue.
_TP = (2,)
_MIN_M = [_DEFAULT_MIN_M]   # refreshed from ISOEXEC_PIK_CE_MIN_M when a group agrees on it; read only after that
COUNTS = {"sites": 0, "declined": 0}
_AGREED: dict = {}          # group rank tuple -> agreed
_AGREED_ID: dict = {}       # id(group) -> (group, agreed): the per-call lookup (the reference keeps the id unique)
_STATES: dict = {}          # (id(group), device index) -> _State


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "").strip() or default)
    except ValueError:
        return default


_MIN_M[0] = _env_int(ENV_MIN_M, _DEFAULT_MIN_M)


def enabled() -> bool:
    return os.environ.get(ENV_ON, "1").strip().lower() not in ("0", "false", "off", "no")


def chunk_bounds(M: int, W: int) -> tuple[list, int]:
    """Token chunks (speed only; any chunking gives the same bits): start rows ending with M, and the
    largest chunk. Body chunks of ``ISOEXEC_PIK_CE_ROWS`` rows (default 2048: a multiple of 1024 rows keeps
    the swizzled persistent GEMM schedules efficient, 1536 measured 2x slower per row for the swizzle-8
    down_proj plan), then a last chunk of ``ISOEXEC_PIK_CE_TAIL`` rows (default half a chunk) so the
    exposed reduction after the last GEMM is short. Chunk starts are 128-row aligned."""
    step = 128 * W // _gcd(128, W)
    r = _env_int(ENV_ROWS, 0) or 2048
    r = max(step, -(-r // step) * step)
    tail = _env_int(ENV_TAIL, -1)
    tail = r // 2 if tail < 0 else tail
    tail = min(r, max(step, -(-tail // 128) * 128)) if tail else r
    if M <= r:
        return [0, M], r
    if tail == r:
        return list(range(0, M, r)) + [M], r
    body = max(0, (M - tail) // 128 * 128)
    if M - body > r:
        body = -(-(M - r) // 128) * 128
    bounds = list(range(0, body, r)) + [body] if body else [0]
    bounds.append(M)
    return bounds, r


def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


def _agreed(group, device) -> bool:
    """Whether the site may run on ``group``: the SAME answer on every rank. Every rank calls this before any
    rank-local fact (the switch, the M floor, the architecture) decides, so no rank skips the one all-gather its peers
    enter. Ranks whose settings differ turn the site off for the whole group (the owner site serves it, same bits).
    Eager only (a collective, once per group)."""
    hit = _AGREED_ID.get(id(group))
    if hit is not None and hit[0] is group:
        return hit[1]
    from . import lane as _lane

    key = _lane._group_key(group)
    got = _AGREED.get(key)
    if got is None:
        from . import allreduce as _ar

        mine = torch.tensor([int(enabled()), _env_int(ENV_MIN_M, _DEFAULT_MIN_M), _env_int(ENV_ROWS, 0),
                             _env_int(ENV_TAIL, -1), _lane.hw_queues(),
                             int(tuple(torch.cuda.get_device_capability(device)) == (9, 0)),
                             int(bool(_ar.p2p_available(group)))], dtype=torch.int64, device=device)
        world = dist.get_world_size(group)
        allv = torch.empty((world, mine.numel()), dtype=torch.int64, device=device)
        dist.all_gather_into_tensor(allv, mine, group=group)
        rows = allv.cpu().tolist()
        same = all(r[:5] == rows[0][:5] for r in rows)
        got = same and bool(rows[0][0]) and rows[0][4] > 1 and all(r[5] and r[6] for r in rows)
        if not same and any(r[0] for r in rows):
            print(f"[ISOEXEC-PIK] ce_overlap off for group {key}: its ranks hold different settings ({ENV_ON}, "
                  f"{ENV_MIN_M}, {ENV_ROWS}, {ENV_TAIL}, hardware queues) = {[r[:5] for r in rows]}", flush=True)
        _AGREED[key] = got
    if got:
        _MIN_M[0] = _env_int(ENV_MIN_M, _DEFAULT_MIN_M)     # the group's value
    _AGREED_ID[id(group)] = (group, got)
    return got


def _refuse(group) -> None:
    """A setup skew refused the group's first symmetric setup, on every rank alike: the site is off for good."""
    from . import lane as _lane

    key = _lane._group_key(group)
    _AGREED[key] = False
    _AGREED_ID[id(group)] = (group, False)
    print(f"[ISOEXEC-PIK] ce_overlap off for group {key}: symmetric setup refused for a setup skew (every rank of the "
          "group; the owner site runs, same bits)", flush=True)


def release_group(group) -> None:
    """Drop the group's state and the references to it (``rp_chunk.release_group`` calls this)."""
    gid = id(group)
    for k in [k for k in _STATES if k[0] == gid]:
        del _STATES[k]
    _AGREED_ID.pop(gid, None)


class _State:
    """Symmetric staging for one (group, device): receive slots R [S][W][blk][N] fp32, broadcast blocks
    T [S][rows][N] bf16, flags [2][8] u32; local node staging S [S][rows][N] fp32. Grown collectively (every
    rank sees the same shapes in the same order)."""

    def __init__(self, group, device):
        self.group, self.device = group, device
        self.W = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.cap = 0
        self.refused = False        # a growth was refused for a setup skew, on every rank of the group
        self.prep = {}
        from isoexec.ops.mm.mm_sm90._extension import extension

        self.ext = extension()
        pr = torch.cuda.Stream.priority_range()[1] if hasattr(torch.cuda.Stream, "priority_range") else -1
        self.comm = torch.cuda.Stream(device=device, priority=pr)
        self.rs = torch.cuda.Stream(device=device, priority=pr)
        self.ag = torch.cuda.Stream(device=device, priority=pr)
        self.comm_s, self.rs_s, self.ag_s = self.comm.cuda_stream, self.rs.cuda_stream, self.ag.cuda_stream
        from torch.distributed import _symmetric_memory as symm_mem

        self.FL = symm_mem.empty((16,), dtype=torch.int32, device=device)
        self.FL.zero_()
        self.ctr = torch.zeros(4, dtype=torch.int32, device=device)
        from isoexec.ops.collectives.symm_setup import rendezvous

        h = rendezvous(self.FL, group, site="pik.ce_overlap.flags")
        self.flags = [h.get_buffer(p, (16,), torch.int32).data_ptr() for p in range(self.W)]
        torch.cuda.synchronize(device)
        h.barrier()

    def ensure(self, rows_c: int, N: int) -> bool:
        """Room for chunks of ``rows_c`` rows, or False, on every rank alike, when a setup skew refuses the growth (the
        buffers then stay as they are, for the shapes that fit)."""
        need = rows_c * N
        if need <= self.cap:
            return True
        if self.refused:
            return False
        from torch.distributed import _symmetric_memory as symm_mem

        from isoexec.ops.collectives.symm_setup import SymmetricSetupSkew, rendezvous

        torch.cuda.synchronize(self.device)
        W = self.W
        R = symm_mem.empty((_SLOTS * need,), dtype=torch.float32, device=self.device)
        T = symm_mem.empty((_SLOTS * need,), dtype=torch.bfloat16, device=self.device)
        try:
            hR = rendezvous(R, self.group, site="pik.ce_overlap.recv")
            hT = rendezvous(T, self.group, site="pik.ce_overlap.tail")
        except SymmetricSetupSkew:
            self.refused = True
            return False
        self.R, self.T = R, T
        self.S = torch.empty((_SLOTS * need,), dtype=torch.float32, device=self.device)
        self.Rp = [hR.get_buffer(p, (_SLOTS * need,), torch.float32).data_ptr() for p in range(W)]
        self.Tp = [hT.get_buffer(p, (_SLOTS * need,), torch.bfloat16).data_ptr() for p in range(W)]
        self.cap = need
        self.R_ptr, self.T_ptr = self.R.data_ptr(), self.T.data_ptr()
        torch.cuda.synchronize(self.device)
        hR.barrier()
        return True


def row_parallel(x2, w, *, plan, tp_size, group, bias, out_dtype):
    """The overlapped site, or None when it does not apply (the caller runs the serial site; same bits).
    Hot path: everything shape-dependent is prepared once per (M, N, K) and kept on the group state."""
    if (bias is not None or out_dtype is not torch.bfloat16 or tp_size not in _TP or plan.bf16_leaves
            or not x2.is_cuda):
        return None
    if torch.cuda.is_current_stream_capturing() or not _agreed(group, x2.device):
        return None
    M = x2.shape[0]
    if M < _MIN_M[0]:
        return None
    st = _STATES.get((id(group), x2.device.index))
    if st is None:
        from isoexec.ops.collectives.symm_setup import SymmetricSetupSkew

        try:
            st = _STATES[(id(group), x2.device.index)] = _State(group, x2.device)
        except SymmetricSetupSkew:
            _refuse(group)
            return None
    N, kl = w.shape[0], x2.shape[1]
    key = (M, N, kl, plan.leaves_per_rank(tp_size), x2.dtype, w.dtype)
    prep = st.prep.get(key)
    if prep is None:
        prep = st.prep[key] = _prepare(st, M, N, kl, key[3], x2.dtype, w.dtype, tp_size)
    if prep is False:
        COUNTS["declined"] += 1
        return None
    # Memory layout never declines (a rank-local fact: a rank declining alone leaves its peers at the flag barriers).
    if x2.stride(1) != 1:
        x2 = x2.contiguous()
    if w.stride(1) != 1:
        w = w.contiguous()
    from isoexec.ops.mm.mm_sm90 import ops as sm90

    out = torch.empty((M, N), dtype=torch.bfloat16, device=x2.device)
    cid, seg, rl, swz, ras, stash, bounds, rows_c, ctas, fold_blocks = prep
    st.ext.rp_overlap(cid, x2, w, st.S, out, kl, seg, rl, sm90._SM_LIMIT or ctas, swz, ras, stash, bounds, rows_c,
                      rows_c // tp_size, tp_size, st.rank, _SLOTS, st.R_ptr, st.Rp, st.T_ptr, st.Tp, st.flags, st.ctr,
                      st.comm_s, st.rs_s, st.ag_s, fold_blocks)
    # The fold and the all-gather write `out` on side streams, but the driver ends with the caller's stream
    # waiting for both, so every later use or free of `out` on that stream is ordered after them: no
    # record_stream (it made each allocation of the next call wait on allocator event queries, ~0.3 ms host).
    COUNTS["sites"] += 1
    return out


def _prepare(st, M, N, kl, m, xdt, wdt, W):
    """(config id, seg_k_tiles, round_leaf, swizzle, raster, stash, chunk bounds, chunk rows), or False."""
    if xdt is not torch.bfloat16 or wdt is not torch.bfloat16 or N % 8 or m < 1 or kl % m or (kl // m) % 64:
        return False
    from isoexec.ops.mm.mm_sm90 import ops as sm90

    launch = sm90.node_launch(M, N, m, kl, torch.float32)
    if launch is None:
        return False
    cid, seg, rl, swz, ras = launch
    bounds, rows_c = chunk_bounds(M, W)
    if not st.ensure(rows_c, N):
        return False
    stash = sm90.stash_for(sm90.config_names()[cid], st.device)
    # SMs withheld from the persistent GEMM so the owner fold (and the barriers) run beside the next chunk's GEMM
    # instead of between two GEMM launches. Schedule only: the GEMM's tile arithmetic does not depend on its CTA
    # count, the fold's on its grid (grid-stride loop, one element per thread per iteration).
    reserve = max(0, _env_int(ENV_RESERVE, _DEFAULT_RESERVE))
    sms = sm90.device_sm_count()
    ctas = sms - reserve if 0 < reserve < sms else 0
    fold_blocks = 8 * reserve if ctas else 0
    return (cid, seg, rl, swz, ras, stash, bounds, rows_c, ctas, fold_blocks)
