"""TP-invariant GEMM kernels.

Layout convention, pinned by the contract and identical across engines: ``x`` is ``[M, K_local]`` and ``w`` is
``[N, K_local]``, both contiguous along K, with an fp32 ``[M, N]`` output because the leaf-combine tree lives
in fp32. Two schedules realize the same balanced binary tree over leaves: ``fused`` walks a CTA's m local
leaves in order, carrying subtree partials in a binary counter of accumulators (peak live is ``log2(m) + 1``,
and m == 1 is a plain GEMM), while ``splitk`` gives one CTA per (output tile, leaf) and applies the combine
tree in a second kernel, costing workspace traffic but winning at small M. Both are fully autotuned, since
block sizes, warps, stages, and grid order do not perturb the K-order.
"""

from __future__ import annotations

import functools
import os

import torch
import triton
import triton.language as tl

from .autotune_cache import register
from .fastlaunch import launch
from .plan import DEFAULT_PLAN, ReductionPlan


def _configs():
    """The autotune space, per architecture. Tuning over it cannot change results, only speed."""
    from .arch import current

    cfgs = []
    for bm, bn, bk, w, s in current().configs:
        for gm in (8,):
            cfgs.append(
                triton.Config(
                    {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": gm},
                    num_warps=w,
                    num_stages=s,
                )
            )
    return cfgs


# The smallest BLOCK_K a ``tl.dot`` will take on bf16 operands. Below it the kernel cannot be emitted at
# all, so a leaf narrower than this has NO legal Triton schedule and must be served by the sm90
# segment-tree producer (``sm90seg``), which zero-pads a narrow leaf to its K block.
MIN_BLOCK_K = 16


def triton_leaf_ok(leaf_k: int) -> bool:
    """Can ANY Triton schedule realize a leaf of this width?

    Every leaf-tree kernel walks its leaf with ``for _ in range(LEAF_K // BLOCK_K)`` -- a FLOOR. A BLOCK_K
    wider than LEAF_K makes that a ZERO-trip loop, and the kernel then stores its untouched zero accumulator:
    a GEMM that returns exact zeros, silently, at full speed. So a Triton schedule is admissible only when
    some legal BLOCK_K divides LEAF_K, and the widest legal BLOCK_K is bounded below by MIN_BLOCK_K.
    """
    return leaf_k >= MIN_BLOCK_K and leaf_k % MIN_BLOCK_K == 0


def _fallback_config(leaf_k: int) -> triton.Config:
    """The config used when the arch's autotune space holds no BLOCK_K that tiles LEAF_K.

    It MUST still satisfy ``BLOCK_K | LEAF_K`` -- that is the whole invariant ``_prune`` exists to enforce,
    and a fallback that violates it is worse than no fallback: see ``triton_leaf_ok``. The arch spaces start
    at BLOCK_K=64, so every leaf narrower than that lands here.
    """
    bk = 32
    while bk > MIN_BLOCK_K and leaf_k % bk:
        bk //= 2
    if not triton_leaf_ok(leaf_k) or leaf_k % bk:
        raise ValueError(
            f"pik: no legal BLOCK_K tiles LEAF_K={leaf_k} (tl.dot needs BLOCK_K >= {MIN_BLOCK_K} and the "
            f"leaf-tree kernels need BLOCK_K | LEAF_K). This shape has no Triton schedule; it must be served "
            f"by the sm90 segment-tree producer (sm90seg). Raising rather than emitting a zero-trip k-loop, "
            f"which would return exact zeros."
        )
    return triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": bk, "GROUP_M": 8},
        num_warps=4,
        num_stages=3,
    )


def _prune(configs, nargs, **kwargs):
    """Keep only configs whose BLOCK_K tiles a leaf exactly.

    Masked k-tails would load exact zeros anyway, but requiring ``BLOCK_K | LEAF_K`` leaves the k-loop trip
    count as the only thing that varies between configs -- and, far more importantly, it is the ONLY thing
    standing between a narrow leaf and a zero-trip k-loop (``triton_leaf_ok``).
    """
    leaf_k = nargs["LEAF_K"]
    out = [c for c in configs if leaf_k % c.kwargs["BLOCK_K"] == 0]
    return out or [_fallback_config(leaf_k)]


# Triton keys its config cache on the exact values of these args, so autotune_cache.register installs a cache
# that buckets M by power of two above PIK_AUTOTUNE_M_BUCKET_FLOOR. Keep M first: the bucketing indexes key[0].
_AUTOTUNE_KEY = ["M", "N", "LEAF_K", "NUM_LOCAL_LEAVES"]


@triton.jit
def _tile_ids(pid, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, GROUP_M: tl.constexpr):
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    return pid_m, pid_n


# The fused-tree kernel is generated per local-leaf count; see pik/codegen.py.


@triton.autotune(configs=_configs(), key=_AUTOTUNE_KEY, prune_configs_by={"early_config_prune": _prune})
@triton.jit
def _leaf_partial_kernel(
    x_ptr,
    w_ptr,
    p_ptr,
    M,
    N,
    LEAF_K,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_pl,
    stride_pm,
    stride_pn,
    NUM_LOCAL_LEAVES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    leaf = tl.program_id(1)
    pid_m, pid_n = _tile_ids(tl.program_id(0), M, N, BLOCK_M, BLOCK_N, GROUP_M)

    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)

    k0 = leaf * LEAF_K
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + (k0 + offs_k)[None, :] * stride_xk
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k)[None, :] * stride_wk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(LEAF_K // BLOCK_K):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, tl.trans(b), acc)
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    om = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    on = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    tl.store(
        p_ptr + leaf * stride_pl + om[:, None] * stride_pm + on[None, :] * stride_pn,
        acc,
        mask=(om[:, None] < M) & (on[None, :] < N),
    )


register("_leaf_partial", _leaf_partial_kernel)


# The elementwise tree-reduce epilogue comes from the same emitter as the fused kernel, so the two
# schedules cannot drift apart.


_WORKSPACE: dict = {}
# Only captured generations need permanent ownership: graphs hold their raw pointers. Geometric growth
# bounds their combined capacity below the current buffer. Eager-only generations use PyTorch's ordinary
# stream-aware allocator lifetime and must not accumulate over a run's increasing sequence lengths.
_WORKSPACE_RETIRED: list = []


def _workspace(leaves: int, m: int, n: int, device, dtype=torch.float32) -> torch.Tensor:
    """One growable flat buffer per (device, dtype), viewed to shape.

    Deliberately not keyed on (M, N): a serving engine sees a long tail of batch sizes, and a buffer per M
    would leak until OOM.
    """
    need = leaves * m * n
    key = (device, dtype)
    buf = _WORKSPACE.get(key)
    capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    if buf is None or buf.numel() < need:
        if capturing:
            raise RuntimeError("GEMM workspace growth during CUDA capture: warm this shape eagerly first")
        capacity = max(need, 2 * buf.numel() if buf is not None else 0)
        previous = buf
        buf = torch.empty(capacity, device=device, dtype=dtype)
        buf._pik_captured = False
        _WORKSPACE[key] = buf
        if previous is not None and previous._pik_captured:
            _WORKSPACE_RETIRED.append(previous)
    if capturing:
        buf._pik_captured = True
    elif not buf._pik_captured and buf.is_cuda:
        # The cache can be warmed on one stream and used on another. Recording eager use keeps a
        # released generation alive until its queued work finishes, without retaining it forever.
        buf.record_stream(torch.cuda.current_stream(device))
    return buf[:need].view(leaves, m, n)


def _dispatch(x, w, out, leaf_k: int, m_leaves: int, sched: str, leaf_dtype=torch.float32):
    """The one place a schedule is turned into kernel launches.

    Every branch here computes the SAME arithmetic tree and returns the SAME bits;
    they differ only in where the intermediate subtree partials live (fp32 workspace,
    registers/TMEM, or the sm90 segment-tree producer's registers).
    """
    M, _ = x.shape
    N, _ = w.shape

    if sched == "sm90seg":
        # ops/mm/mm_sm90 leaf mode: one launch writes this rank's node (the bf16 leaf itself at m == 1),
        # each leaf one ascending wgmma chain over its leaf_k slice, the tree over the m leaves in fp32.
        from isoexec.ops.mm.mm_sm90 import ops as sm90

        node_dtype = sm90_node_dtype(m_leaves, leaf_dtype)
        if out.dtype == node_dtype:
            return sm90.leaf_node(x, w, leaf_k, out, leaf_dtype=leaf_dtype)
        if (out.dtype == torch.bfloat16 and leaf_dtype == torch.float32 and out.is_contiguous()
                and sm90.choose_root_config(M, N, m_leaves, x.shape[1]) is not None):
            # TP1 with the whole tree local: the producer stores the bf16 root itself -- the onchip fold rounds
            # it in its epilogue, or the combine kernel does after a split -- one fp32 -> bf16 RNE of the same
            # fp32 root the node + copy below rounds, without the fp32 node or the copy.
            return sm90.leaf_root(x, w, leaf_k, out)
        # The caller holds the ROOT in another dtype (TP1: the whole tree is local and pik/linear.py hands a
        # bf16 root). The producer writes its node where it must, in its own dtype, and the root is rounded
        # once into the caller's buffer: one fp32 -> bf16 RNE, the rounding every other schedule applies
        # where it stores the root -- the same bits.
        node = _workspace(1, M, N, x.device, dtype=node_dtype)[0]
        sm90.leaf_node(x, w, leaf_k, node, leaf_dtype=leaf_dtype)
        out.copy_(node)
        return out

    if sched == "sm100dg":
        from isoexec.ops.mm.deepgemm_sm100 import segtree

        if not _on_sm100() or leaf_dtype != torch.float32 or m_leaves not in (1, 2, 4, 8):
            raise ValueError("the SM100 on-chip row tree requires 1, 2, 4 or 8 FP32 leaves")
        if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16 or out.dtype not in (torch.float32, torch.bfloat16):
            raise TypeError("the SM100 on-chip row tree requires BF16 operands and a BF16 or FP32 root")
        if not segtree.serves(N, x.shape[1], m_leaves) or x.shape[1] != leaf_k * m_leaves:
            raise ValueError("unsupported SM100 on-chip row-tree geometry")
        # Same ascending tcgen05 K16 chains and adjacent FP32 tree. Store the root straight to
        # the caller's BF16 output or FP32 peer-visible transport buffer.
        return segtree.leaf_linear(_sm100_operand(x), _sm100_operand(w), m_leaves,
                                   out_dtype=out.dtype, out=out, mutable_weight=True)

    if sched != "sm100seg" and sched != "sm90seg" and _on_sm100():
        raise ValueError(f"pik: the Triton leaf schedule {sched!r} is not a Blackwell schedule; the leaf tree is "
                         f"produced by the sm100 segment-tree GEMM (sm100seg) there")

    if sched == "sm100seg":
        # ops/mm/mm_sm100 (Blackwell): each segment one ascending tcgen05 K16 chain from zero over its leaf_k
        # slice, FP32, mm_sm100's own adjacent tree over them, rounded once where the root is stored.
        from isoexec.ops.mm.mm_sm100 import ops as mm100

        if M == 0:
            return out
        x, w = _sm100_operand(x), _sm100_operand(w)
        wt = w.t()
        if leaf_dtype == torch.bfloat16:
            raise ValueError("pik: a bf16-leaf tree is not a Blackwell program; the row-parallel recipe keeps FP32 "
                             "partial sums and rounds once at the root")
        if out.dtype == torch.bfloat16:
            return mm100.run_plan(x, wt, _sm100_tree_plan(M, x.shape[1], N, m_leaves), out=out)
        plan = _sm100_root_plan(M, x.shape[1], N, m_leaves)
        if plan.groups == 1:
            return mm100.run_plan(x, wt, plan, out=out, root_dtype=torch.float32)
        # an fp32 node from a cut launch: the groups' fp32 subtree roots, folded by the tree-reduce launch
        from .codegen import tree_reduce_kernel

        p = _workspace(plan.groups, M, N, x.device, dtype=torch.float32)
        mm100.run_plan(x, wt, plan, workspace=p, combine=False)
        n_elem = M * N
        launch(tree_reduce_kernel(plan.groups, in_bf16=False, out_bf16=False),
               (triton.cdiv(n_elem, 1024),), p, out, n_elem, p.stride(0), BLOCK=1024, num_warps=4)
        return out

    if sched == "fused":
        from .codegen import fused_tree_kernel

        grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),)  # noqa: E731
        launch(
            fused_tree_kernel(m_leaves, leaf_dtype == torch.bfloat16),
            grid,
            x,
            w,
            out,
            M,
            N,
            leaf_k,
            x.stride(0),
            x.stride(1),
            w.stride(0),
            w.stride(1),
            out.stride(0),
            out.stride(1),
            NUM_LOCAL_LEAVES=m_leaves,
        )
        return out

    if sched.startswith("split"):
        # "splitk" splits all the way (s = m); "split<s>" splits s ways, each CTA carrying m/s leaves.
        from .codegen import split_tree_kernel, tree_reduce_kernel

        s = m_leaves if sched == "splitk" else int(sched[5:])
        assert m_leaves % s == 0 and (s & (s - 1)) == 0, f"bad split {s} for m={m_leaves}"
        g = m_leaves // s

        bl = leaf_dtype == torch.bfloat16
        store_bf16 = bl and g == 1  # a g==1 partial is a LEAF; leaves may be bf16
        p = _workspace(s, M, N, x.device, dtype=torch.bfloat16 if store_bf16 else torch.float32)
        grid = lambda META: (  # noqa: E731
            triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
            s,
        )
        launch(
            split_tree_kernel(g, bl, store_bf16),
            grid,
            x,
            w,
            p,
            M,
            N,
            leaf_k,
            x.stride(0),
            x.stride(1),
            w.stride(0),
            w.stride(1),
            p.stride(0),
            p.stride(1),
            p.stride(2),
            NUM_LOCAL_LEAVES=m_leaves,
        )
        if s == 1:
            out.copy_(p[0])
            return out
        n_elem = M * N
        launch(
            tree_reduce_kernel(s, in_bf16=store_bf16, out_bf16=(out.dtype == torch.bfloat16)),
            (triton.cdiv(n_elem, 1024),),
            p,
            out,
            n_elem,
            p.stride(0),
            BLOCK=1024,
            num_warps=4,
        )
        return out

    raise ValueError(f"unknown schedule {sched!r}")


_SCHED_CACHE: dict = {}
_BF16_LEAVES = [False]  # set by ti_gemm from the plan; see _pick_schedule


def _sched_key(M, N, leaf_k, m_leaves):
    # Bucket M by power of two so a serving engine does not re-time per batch size. Every schedule produces
    # the same bits, so a mis-bucketed choice costs time and never correctness.
    mb = 1 << max(0, (M - 1).bit_length())
    return (mb, N, leaf_k, m_leaves)


def sm90_node_dtype(m_leaves: int, leaf_dtype) -> torch.dtype:
    """The dtype the sm90 segment-tree producer writes a rank's node in (``mm_sm90.ops.leaf_node``): the bf16
    leaf itself at m == 1 under bf16 leaves, otherwise the fp32 tree node."""
    return torch.bfloat16 if (m_leaves == 1 and leaf_dtype == torch.bfloat16) else torch.float32


#: Where the sm90 producer's static decode-node plan is served without a race (measured on H100 at the RL
#: row-parallel sites: there it is at least as fast as every admitted Triton schedule). Outside it -- larger M,
#: or leaves narrower than this (the 35B shared-expert fc2 at TP 2/4, leaf_k = 64) -- ``_pick_schedule``'s other
#: rules decide; all admitted schedules produce the same bits.
_SM90_STATIC_NODE_M_MAX = 256
_SM90_STATIC_NODE_MIN_LEAF_K = 256


def _sm90_decode_node(M: int, m_leaves: int, leaf_k: int, leaf_dtype, out_dtype) -> bool:
    """FP32 leaves, an FP32 node (a rank's wire plane), m in (2, 4), leaves of whole K blocks at least
    ``_SM90_STATIC_NODE_MIN_LEAF_K`` wide, M <= ``_SM90_STATIC_NODE_M_MAX``: shapes whose schedule is the sm90
    producer with its static decode-node plan (``mm_sm90.ops.choose_node_config``)."""
    from isoexec.ops.mm.mm_sm90 import segments as seg

    return (leaf_dtype == torch.float32 and out_dtype == torch.float32 and m_leaves in (2, 4)
            and leaf_k % seg.SEGMENT_ALIGN == 0 and leaf_k >= _SM90_STATIC_NODE_MIN_LEAF_K
            and M <= _SM90_STATIC_NODE_M_MAX)


def _sm90seg_ok(m_leaves: int, leaf_k: int) -> bool:
    """The sm90 segment-tree GEMM can produce this leaf tree (Hopper, built, leaf in whole K blocks)."""
    try:
        from isoexec.ops.mm.mm_sm90 import ops as sm90
        from isoexec.ops.mm.mm_sm90 import segments as seg
    except Exception:  # noqa: BLE001
        return False
    return (m_leaves in (1, 2, 4, 8) and leaf_k % seg.EXECUTION_ALIGN == 0 and sm90.available())


def _sm90seg_planned(M: int, N: int, k_local: int, m_leaves: int, out: torch.Tensor, leaf_dtype) -> bool:
    """Whether ``mm_sm90`` has a measured plan for this call that the Triton schedules do not beat, at M >=
    ``ops.LARGE_M``: the bf16 root of FP32 leaves at TP1 (``ops.choose_root_config``) or an FP32 node -- unless the
    offline table measured that very plan against the Triton schedules and names one of them
    (``_sm90_plan_yields``): then the table's row decides, as it does for every M the rule does not cover."""
    if leaf_dtype != torch.float32 or M == 0 or out.dtype not in (torch.bfloat16, torch.float32):
        return False
    bf16_root = out.dtype == torch.bfloat16
    return (_sm90_plan_covers(M, N, k_local, m_leaves, bf16_root)
            and not _sm90_plan_yields(M, N, k_local, m_leaves, bf16_root))


def _sm90_plan_first(m_leaves: int, bf16_root: bool) -> int:
    """The first M the producer's measured plans cover (``_sm90_plan_covers``)."""
    from isoexec.ops.mm.mm_sm90 import ops as sm90

    first = getattr(sm90, "LARGE_M", 1 << 62)
    if not bf16_root and hasattr(sm90, "large_node_from"):
        first = sm90.large_node_from(m_leaves)
    return first


@functools.lru_cache(maxsize=4096)
def _sm90_plan_covers(M: int, N: int, k_local: int, m_leaves: int, bf16_root: bool) -> bool:
    from isoexec.ops.mm.mm_sm90 import ops as sm90

    if M < _sm90_plan_first(m_leaves, bf16_root):
        return False  # below it the measured race stands (sm90seg runs its own faster plans inside it)
    if bf16_root:
        return getattr(sm90, "choose_root_config", lambda *a: None)(M, N, m_leaves, k_local) is not None
    return sm90._large_node_plan(M, N, m_leaves, k_local // m_leaves) is not None


def sm90_table_timed_rows(mb: int) -> int:
    """The M a table bucket is timed at (``tune_sm90_schedules`` measures every row there). Up to 1024 the bucket
    bound itself (decode / mixed-batch sizes); above it the bucket ``(mb/2, mb]`` holds chunked-prefill and trainer
    token counts spread over the whole range, so it is timed at 3/4 of its bound (1536 for the 1025..2048 bucket),
    inside the range rather than at its edge -- at M >= ``mm_sm90.ops.LARGE_M`` the producer switches plan, and the
    bound 2048 would time the plan 1025..2047 never runs."""
    return mb if mb <= 1024 else (3 * mb) // 4


#: [the table the memo below was computed from, {(M, N, k_local, m_leaves, bf16_root): the table outranks the rule}]
_PLAN_YIELDS: list = [None, {}]


def _sm90_plan_yields(M: int, N: int, k_local: int, m_leaves: int, bf16_root: bool) -> bool:
    """Whether the offline table outranks the producer's rule for a call the rule covers: the call's bucket has a
    row, the row was timed at an M inside the rule's range -- so it raced the plan the rule would run against every
    Triton schedule, on this tree's kernels -- and it names a Triton schedule. The row then decides for the bucket
    through the table path of ``_pick_schedule`` (admitted bit for bit against the producer, counted, the producer
    inside a capture). Above the table (``_SM90_STATIC_M_MAX``) and wherever the row was timed below the rule's
    range, the rule stands: there the table never measured the plan. A pure function of the shape and the in-tree
    table, so every process decides alike. Memoized per shape for the table in use (one dict lookup per call)."""
    table = _sm90_table()
    if _PLAN_YIELDS[0] is not table:
        _PLAN_YIELDS[0], _PLAN_YIELDS[1] = table, {}
    memo = _PLAN_YIELDS[1]
    k = (M, N, k_local, m_leaves, bf16_root)
    hit = memo.get(k)
    if hit is None:
        mb = _sched_key(M, N, 0, m_leaves)[0]
        hit = False
        if mb <= _SM90_STATIC_M_MAX and sm90_table_timed_rows(mb) >= _sm90_plan_first(m_leaves, bf16_root):
            row = table.get(sm90_schedule_key(mb, N, k_local // m_leaves, m_leaves,
                                              torch.bfloat16 if bf16_root else torch.float32, torch.float32))
            hit = row is not None and row != "sm90seg"
        memo[k] = hit
    return hit


def _sm90seg_why(m_leaves: int, leaf_k: int) -> str:
    """Why ``_sm90seg_ok`` is False, for the log (it answers silently by design)."""
    try:
        from isoexec.ops.mm.mm_sm90 import ops as sm90
        from isoexec.ops.mm.mm_sm90 import segments as seg

        if m_leaves not in (1, 2, 4, 8):
            return f"m={m_leaves} local leaves, the producer takes 1, 2, 4 or 8"
        if leaf_k % seg.EXECUTION_ALIGN:
            return f"leaf_k={leaf_k} is not a multiple of {seg.EXECUTION_ALIGN}"
        sm90.require_sm90()
        sm90.config_ids()
    except Exception as e:  # noqa: BLE001 -- the reason is the answer
        return f"extension unavailable: {type(e).__name__}: {e}"[:300]
    return "available"


def _on_sm100() -> bool:
    """Whether the leaf tree is produced on Blackwell, where the segment-tree GEMM is its one producer."""
    try:
        from isoexec.ops._dispatch import current_arch

        return current_arch() == "sm100"
    except Exception:  # noqa: BLE001 -- no arch resolved (a CPU-only import)
        return False


def _sm100seg_refusal(x, w, m_leaves: int, leaf_k: int) -> str | None:
    """Why the sm100 segment-tree GEMM cannot produce this leaf tree, or ``None`` when it can: bf16 2-D operands,
    a power of two (at most 32) of local segments of whole K16 blocks, a weight at least one tile wide with whole 16-byte rows."""
    from isoexec.ops.mm.mm_sm100 import segments as seg

    K, N = x.shape[1], w.shape[0]
    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16 or x.dim() != 2 or w.dim() != 2:
        return f"operands must be 2-D bf16 (got {x.dtype} {tuple(x.shape)}, {w.dtype} {tuple(w.shape)})"
    if m_leaves not in (1, 2, 4, 8, 16, 32):
        return f"{m_leaves} local segments (a power of two up to 32 is compiled)"
    if not seg.execution_supported(K, N, leaf_k) or N % seg.PITCH_ALIGN_N:
        return (f"K_local={K}, N={N}, leaf_k={leaf_k}: a leaf is whole {seg.EXECUTION_ALIGN}-term blocks and the "
                f"weight at least {seg.DECODE_TILE_N} columns, a multiple of {seg.PITCH_ALIGN_N}")
    return None


def _sm100_operand(t: torch.Tensor) -> torch.Tensor:
    """The operand as the leaf reads it: row-major, dense along K, 16-byte aligned. A strided or offset view is
    copied (bytes move; the leaf tree does not)."""
    if t.stride(1) == 1 and t.stride(0) == t.shape[1] and t.data_ptr() % 16 == 0:
        return t
    return torch.empty(t.shape, dtype=t.dtype, device=t.device).copy_(t)


def _resident_leaf_wave(rows, width, leaves, leaf_k, sm_count):
    """Use the resident tree when two independent K partitions cannot fit in one wave
    (``segments.resident_leaf_wave``)."""
    from isoexec.ops.mm.mm_sm100 import segments as seg

    return seg.resident_leaf_wave(rows, width, leaves, leaf_k, sm_count)


def _sm100_cut(M: int, N: int, split: int) -> tuple[str, int]:
    """(tile family, CTA groups) for an FP32 tree of ``split`` segments: ``segments.cut_for``'s rule with the waves a
    tile needs counted (a 128 x 64 launch that needs two waves runs its chain twice as long)."""
    from isoexec.ops.mm.mm_sm100 import segments as seg

    slots = seg.TARGET_SM_COUNT // 2
    best = None
    for fam in ("narrow", "wide"):
        bm, bn, ctas = seg._TILE_GEOM[fam]
        items = -(-M // (bm * ctas)) * -(-N // bn)
        groups = 1
        while groups * 2 <= min(split, 8) and groups * 2 * items <= slots:
            groups *= 2
        waves = -(-items * groups // slots)
        cost = waves * (split // groups) * seg._CUT_STEP_NS[fam]
        if best is None or cost < best[0]:
            best = (cost, fam, groups)
    return best[1], best[2]


def _sm100_root_plan(M: int, K: int, N: int, m_leaves: int):
    """Select the kernel that publishes a rank's FP32 subtree root. A narrow CTA pair
    publishes one or two segments in a single launch while it fits within two waves.
    """
    from isoexec.ops.mm.mm_sm100 import segments as seg

    if m_leaves > 2:
        return _sm100_tree_plan(M, K, N, m_leaves)
    bm, bn, ctas = seg._TILE_GEOM["narrow"]
    items = -(-M // (bm * ctas)) * -(-N // bn)
    name = seg._CONFIGS.get(("narrow", 0, m_leaves, seg.ONCHIP))
    if M > seg.DECODE_M_MAX and name is not None and items <= 2 * (seg.TARGET_SM_COUNT // 2):
        return seg.Plan(config=name, segment_k=K // m_leaves, split=m_leaves, spc=m_leaves, mode=seg.ONCHIP)
    return _sm100_tree_plan(M, K, N, m_leaves, cut=False)


def _sm100_tree_plan(M: int, K: int, N: int, m_leaves: int, *, cut: bool = True):
    """Select a launch for the fixed FP32 tree. Split across CTA groups when the cut
    fits in one wave. Larger launches prefer an on-chip tree to limit root traffic.
    """
    from isoexec.ops.mm.mm_sm100 import segments as seg

    if m_leaves == 1:
        return seg.plan_for(M, K, N, "bf16")
    fam, groups = _sm100_cut(M, N, m_leaves) if cut else ("narrow", 1)
    if groups > 1 and (fam, 0, m_leaves // groups, seg.COMBINE) in seg._CONFIGS:
        return seg.Plan(config=seg._CONFIGS[(fam, 0, m_leaves // groups, seg.COMBINE)], segment_k=K // m_leaves,
                        split=m_leaves, spc=m_leaves // groups, mode=seg.COMBINE)
    if M <= seg.DECODE_M_MAX:
        fams = ["narrow", "wide"]
    else:
        pf = seg._prefill_family(M, N, min(m_leaves, 4), K)
        fams = [pf if pf in ("wide", "vwide") else "wide", "wide"]   # eight: two groups of four, below
    for f in fams:
        name = seg._CONFIGS.get((f, 0, m_leaves, seg.ONCHIP))
        if name is not None:
            return seg.Plan(config=name, segment_k=K // m_leaves, split=m_leaves, spc=m_leaves, mode=seg.ONCHIP)
    for f, spc in (("wide", 4), ("narrow", 4), ("wide", 2), ("narrow", 2), ("wide", 1), ("narrow", 1)):
        name = seg._CONFIGS.get((f, 0, spc, seg.COMBINE))
        if name is not None and m_leaves % spc == 0 and m_leaves // spc in (2, 4, 8):
            return seg.Plan(config=name, segment_k=K // m_leaves, split=m_leaves, spc=spc, mode=seg.COMBINE)
    raise ValueError(f"pik: no mm_sm100 plan for {m_leaves} fp32 leaves")


def _sched_candidates(m_leaves: int, leaf_k: int) -> list[str]:
    """Every schedule the picker may choose from, in bench order.

    Every power-of-two split factor: s=1 is the fused tree, s=m is full split-K, and the
    interesting ones are usually in between.

    A leaf too narrow for any legal BLOCK_K (``triton_leaf_ok``) offers NO Triton schedule: the k-loop would
    run zero trips and store zeros. The sm90 segment-tree producer has no such constraint -- it zero-pads a
    leaf to its K block -- so it is the only candidate there, and where it is unavailable this raises
    instead of returning a schedule that computes nothing.
    """
    if _on_sm100():
        return ["sm100seg"]
    cands = []
    if triton_leaf_ok(leaf_k):
        cands = ["fused"] + [f"split{s}" for s in (1, 2, 4, 8, 16, 32) if s <= m_leaves and m_leaves % s == 0]
    if _sm90seg_ok(m_leaves, leaf_k):
        cands.insert(0, "sm90seg")
    if not cands:
        raise ValueError(
            f"pik: LEAF_K={leaf_k} admits no Triton schedule (needs BLOCK_K | LEAF_K with "
            f"BLOCK_K >= {MIN_BLOCK_K}) and the sm90 segment-tree producer is unavailable (needs a Hopper "
            f"device and LEAF_K % 8 == 0) -- there is no way to evaluate this leaf. Widen K or lower "
            f"ReductionPlan(num_leaves=...)."
        )
    return cands


# How far an admitted schedule may sit from the EAGER reference, relative to the reference's own
# magnitude. Loose on purpose: this bound is only ever consulted where no exact producer is available, and it
# exists to reject a schedule that computes something ELSE (a zero-trip k-loop stores an untouched zero
# accumulator, i.e. relative error 1.0), not to arbitrate last-bit differences between two backends.
_ADMIT_RTOL = 0.05


def _eager_leaf_reference(x, w, leaf_k: int, m_leaves: int, leaf_dtype) -> torch.Tensor:
    """The leaf tree computed with torch's own GEMM, in fp32, in the same combine order.

    NOT a bitwise reference -- torch's matmul is not pik's leaf kernel, and the two round differently --
    but a numerically faithful one, which is all `_admit_schedules` asks of it when there is no exact
    producer to compare against.
    """
    leaves = [
        x[:, j * leaf_k : (j + 1) * leaf_k].float() @ w[:, j * leaf_k : (j + 1) * leaf_k].float().T
        for j in range(m_leaves)
    ]
    if leaf_dtype == torch.bfloat16:
        # the leaf is the rounding point the plan pins; the tree above it is fp32
        leaves = [t.bfloat16().float() for t in leaves]
    while len(leaves) > 1:  # the same balanced binary tree every schedule realizes
        leaves = [leaves[i] + leaves[i + 1] for i in range(0, len(leaves), 2)]
    return leaves[0]


def _admit_schedules(x, w, out, leaf_k: int, m_leaves: int, cands: list[str], leaf_dtype) -> list[str]:
    """Drop every candidate whose output is not the reference's, BEFORE anything is timed.

    A kernel that computes nothing is the fastest kernel there is, so a picker that ranks candidates by
    wall clock alone will always choose it. That is exactly how the zero-trip k-loop shipped: at
    LEAF_K=16 `fused` and every `split*` returned exact zeros and won every bench, deterministically,
    for as long as pik has existed. The (since retired) cuBLASLt small-M path had an on-device bit-compare
    admission and therefore could never have shipped that bug; this is the same admission, for the schedule
    picker, which had no equivalent.

    The reference is the sm90 segment-tree producer (``sm90seg``, ``ops/mm/mm_sm90`` leaf mode) whenever it
    can serve the shape -- a different backend realizing the same tree -- and the comparison against it is
    BIT FOR BIT. That is not a new demand: it is the cross-backend equality `_pick_schedule`'s own docstring
    already relies on, and the one `pik_narrow_leaf_battery_gpu.py` measures. Without it there is no bitwise
    reference to be had, so `_eager_leaf_reference` stands in at `_ADMIT_RTOL` -- still decisive against a
    schedule that computes nothing, and silent about backend rounding it has no standing to judge.

    Runs once per shape bucket, on the caller's live operands, into scratch buffers: `out` is not
    touched, and the winner is re-dispatched into it afterwards exactly as before. The scratch has the
    caller's dtype and shape: every schedule, the sm90 producer included (``_dispatch`` stages its node in
    the producer's own dtype), writes the caller's dtype, so candidates are judged on the bits they
    would actually store.
    """
    ref = torch.empty(out.shape, dtype=out.dtype, device=out.device)
    got = torch.empty(out.shape, dtype=out.dtype, device=out.device)
    if _sm90seg_ok(m_leaves, leaf_k):
        ref_name, exact = "sm90seg", True
        _dispatch(x, w, ref, leaf_k, m_leaves, "sm90seg", leaf_dtype)
    else:
        ref_name, exact = "eager", False
        ref.copy_(_eager_leaf_reference(x, w, leaf_k, m_leaves, leaf_dtype))
    scale = float(ref.float().abs().max()) if not exact else 0.0

    admitted, rejected = [], {}
    for s in cands:
        try:
            _dispatch(x, w, got, leaf_k, m_leaves, s, leaf_dtype)
        except Exception as e:  # noqa: BLE001 -- a schedule may not support this shape; that is a
            # rejection like any other, and the bench used to swallow it silently
            rejected[s] = f"raised: {e!r}"
            continue
        if exact:
            ok = torch.equal(got.contiguous().view(torch.uint8), ref.contiguous().view(torch.uint8))
            why = "not bitwise equal to the sm90 segment-tree leaf producer on this shape"
        else:
            d = float((got.float() - ref.float()).abs().max())
            rel = d / scale if scale > 0 else d
            ok = rel <= _ADMIT_RTOL
            why = f"max|d| vs the eager leaf tree is {d:.6g} ({rel:.3g} relative) > {_ADMIT_RTOL}"
        (admitted.append(s) if ok else rejected.setdefault(s, why))

    if rejected:
        print(
            f"[ISOEXEC-PIK] schedule(s) REJECTED for shape (M={x.shape[0]}, N={w.shape[0]}, "
            f"leaf_k={leaf_k}, m={m_leaves}, leaf_dtype={leaf_dtype}) against the {ref_name} "
            f"reference, before any timing: "
            + "; ".join(f"{s}: {r}" for s, r in rejected.items())
            + f". Admitted: {admitted}.",
            flush=True,
        )
    if not admitted:
        raise ValueError(
            f"pik: no schedule agrees with the {ref_name} reference at (M={x.shape[0]}, N={w.shape[0]}, "
            f"leaf_k={leaf_k}, m={m_leaves}, leaf_dtype={leaf_dtype}): {rejected}. Refusing to pick one "
            f"by wall clock -- a kernel that computes nothing is the fastest kernel there is."
        )
    return admitted


def _bench_schedules(x, w, out, leaf_k: int, m_leaves: int, cands: list[str], leaf_dtype) -> str:
    """Wall-clock pick among candidate schedules. Every candidate here has already been admitted by
    `_admit_schedules`, so this decides speed only -- it never decides correctness."""
    best, best_t = None, float("inf")
    failed = {}
    for s in cands:
        try:
            t = triton.testing.do_bench(
                lambda s=s: _dispatch(x, w, out, leaf_k, m_leaves, s, leaf_dtype),
                warmup=5,
                rep=20,
                quantiles=(0.5,),
            )
        except Exception as e:  # noqa: BLE001 -- admitted a moment ago: a failure while timed is said, not skipped
            failed[s] = f"{type(e).__name__}: {e}"[:200]
            continue
        if t < best_t:
            best, best_t = s, t
    if failed:
        print(f"[ISOEXEC-PIK] WARNING: admitted schedule(s) raised while raced at (M={x.shape[0]}, N={w.shape[0]}, "
              f"leaf_k={leaf_k}, m={m_leaves}): {failed}; picked {best or cands[0]!r} from the rest.", flush=True)
    # Never fall back to a schedule that is not in `cands`: at a narrow leaf "splitk" is exactly the
    # zero-trip kernel `_sched_candidates` refused to offer, and it would win any wall-clock bench.
    return best or cands[0]


#: M range whose Hopper schedule is the static table: decode / mixed batches, chunked prefill up to the engine's
#: max_num_batched_tokens (8192 in the RL cells) and trainer micro-batch token counts. Above it the top bucket's
#: row decides; wherever the table has no admitted entry the schedule is the sm90 producer (logged,
#: ``SCHED_COUNTS``); on Hopper nothing is ever raced at bind time.
_SM90_STATIC_M_MAX = 8192

_SM90_TABLE_PATH = __import__("pathlib").Path(__file__).resolve().parent / "sm90_schedules.json"


def _dtype_tag(dt) -> str:
    return {torch.float32: "f32", torch.bfloat16: "bf16"}.get(dt, str(dt))


def sm90_schedule_key(mb: int, N: int, leaf_k: int, m_leaves: int, out_dtype, leaf_dtype) -> str:
    """Key of ``sm90_schedules.json``: (power-of-two M bucket, N, leaf_k, local leaves, out dtype, leaf dtype)."""
    return f"{mb},{N},{leaf_k},{m_leaves},{_dtype_tag(out_dtype)},{_dtype_tag(leaf_dtype)}"


_SM90_TABLE: list = []
_SM90_TABLE_SCHEMA = "isoexec_pik_sm90_schedules_v1"
#: Opt-in to the wall-clock race among admitted schedules where no static rule decides (non-Hopper devices,
#: Hopper shapes the sm90 producer cannot serve). Off by default: the region contract forbids bind-time
#: autotuning, so without it the pick is the first admitted candidate in ``_sched_candidates`` order.
ENV_SCHED_RACE = "ISOEXEC_PIK_SCHED_RACE"
#: How each pick was decided (process-local census; every decision below is a pure function of the shape, the
#: device's arch and the in-tree table, so it is the same on every rank and in every process).
SCHED_COUNTS = {"table": 0, "sm90seg_no_entry": 0, "above_table": 0, "sm90seg_capture": 0,
                "sm90seg_unadmitted": 0, "first_admitted": 0, "hopper_no_sm90seg": 0, "raced": 0}
_SCHED_SAID: set = set()


def _say_once(tag, msg: str, warn: bool = False) -> None:
    if tag in _SCHED_SAID:
        return
    _SCHED_SAID.add(tag)
    import logging

    print(msg, flush=True)
    (logging.getLogger(__name__).warning if warn else logging.getLogger(__name__).info)(msg)


def _sm90_table() -> dict:
    """The offline Hopper table's picks, {key: schedule}. A missing, unreadable or foreign table is reported (once,
    as a warning) and reads as empty: every Hopper pick is then the sm90 producer -- the admission reference, so
    the same bits -- and the census counts each such pick as ``sm90seg_no_entry``."""
    if not _SM90_TABLE:
        import json

        rows = {}
        why = None
        if not _SM90_TABLE_PATH.is_file():
            why = "missing"
        else:
            try:
                data = json.loads(_SM90_TABLE_PATH.read_text())
                if data.get("schema") != _SM90_TABLE_SCHEMA:
                    why = f"schema {data.get('schema')!r}, expected {_SM90_TABLE_SCHEMA!r}"
                else:
                    rows = {k: v[0] for k, v in data.get("rows", {}).items()}
            except (OSError, ValueError, TypeError, KeyError, IndexError) as e:
                why = f"unreadable ({type(e).__name__}: {e})"
        if why is not None:
            _say_once(("table",), f"[ISOEXEC-PIK] WARNING: Hopper schedule table {_SM90_TABLE_PATH} is {why}: every "
                      "Hopper pik schedule is the sm90 producer (same bits; slower where the table would pick a "
                      "Triton schedule).", warn=True)
        _SM90_TABLE.append(rows)
    return _SM90_TABLE[0]


def _capturing(device) -> bool:
    """Whether the current stream is capturing a CUDA graph (False off CUDA)."""
    return device.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _is_sm90(device) -> bool:
    return (device.type == "cuda" and torch.cuda.is_available()
            and torch.cuda.get_device_capability(device)[0] == 9)


def _pick_schedule(x, w, out, leaf_k: int, m_leaves: int, leaf_dtype=None) -> str:
    """The schedule of this shape bucket, decided at its first call and cached.

    On Hopper and Blackwell the pick is a fixed function of the shape (the sm100 producers; on Hopper the sm90
    producer's static rules, then ``sm90_schedules.json`` -- its top bucket's row above ``_SM90_STATIC_M_MAX`` --
    and the sm90 producer wherever the table has no admitted row):
    nothing is timed at bind time, every fallback is logged and counted (``SCHED_COUNTS``), and every process
    lands on the same schedule. Elsewhere the first admitted candidate runs; the wall-clock race among admitted
    candidates (``_bench_schedules``) runs only when declared, ``ISOEXEC_PIK_SCHED_RACE=1``.

    All schedules realize the same combine tree by construction; whether they are also bitwise identical
    across backends (the sm90 segment-tree leaf vs Triton ``tl.dot`` chain) is a property of the (arch,
    toolchain) pair -- and `_admit_schedules` measures it, bit for bit, before a Triton schedule is used.

    Which one is fastest is shape-dependent (the offline table records it): m == 1 is a single GEMM; decode M
    favours the sm90 producer; small leaf_k with big M favours the fused Triton kernel, which keeps the tree in
    TMEM and touches no workspace; small M favours split-K, whose leaf parallelism fills the machine.
    """

    if _on_sm100():
        # Both producers execute the declared K16 chains and adjacent FP32 tree.
        why = _sm100seg_refusal(x, w, m_leaves, leaf_k)
        if why is not None:
            raise ValueError(f"pik: no Blackwell leaf-tree producer for this call: {why}")
        if (m_leaves in (2, 4, 8) and leaf_dtype == torch.float32 and out.dtype in (torch.float32, torch.bfloat16)
                and out.is_contiguous() and out.data_ptr() % 16 == 0
                and _resident_leaf_wave(x.shape[0], w.shape[0], m_leaves, leaf_k,
                                              torch.cuda.get_device_properties(x.device).multi_processor_count)):
            return "sm100dg"
        return "sm100seg"
    if leaf_dtype is None:
        leaf_dtype = out.dtype if out.dtype == torch.bfloat16 else torch.float32
    # The output of multiple BF16 leaves is FP32; output dtype alone does not identify the plan.
    # Admission and timings belong to this device and precision, not just the GEMM dimensions.
    key = (
        *_sched_key(x.shape[0], w.shape[0], leaf_k, m_leaves),
        x.device,
        x.dtype,
        w.dtype,
        out.dtype,
        leaf_dtype,
    )
    if _sm90seg_planned(x.shape[0], w.shape[0], x.shape[1], m_leaves, out, leaf_dtype) and _sm90seg_ok(m_leaves, leaf_k):
        # A measured sm90 plan covers this exact call (the TP1 bf16 root, or an FP32 node at M >= LARGE_M) and the
        # offline table does not name a Triton schedule that beat it (_sm90_plan_yields): nothing to time, and the
        # choice reads M, N, K and the in-tree table only, so every process picks the same schedule. Not cached: the
        # cache is keyed by an M bucket that also holds sizes this rule does not cover.
        return "sm90seg"
    hit = _SCHED_CACHE.get(key)
    if hit is not None:
        return hit

    cands = _sched_candidates(m_leaves, leaf_k)
    if m_leaves == 1 and "sm90seg" in cands:
        # Degenerates to one plain GEMM; nothing to measure, and the sm90 producer IS the reference.
        best = "sm90seg"
    elif "sm90seg" in cands and _sm90_decode_node(x.shape[0], m_leaves, leaf_k, leaf_dtype, out.dtype):
        # Decode/small M on Hopper with an FP32 node: the sm90 producer serves it from a static per-shape plan
        # (mm_sm90.ops.choose_node_config), so the schedule is fixed -- no wall-clock race at bind time, and
        # the same backend in every process.
        best = "sm90seg"
    elif "sm90seg" in cands and _is_sm90(x.device):
        # Hopper: the schedule is a fixed function of the shape -- the offline table (``sm90_schedules.json``; above
        # ``_SM90_STATIC_M_MAX`` its top row), the sm90 producer where it has no row -- never a wall-clock race at
        # bind time (the region contract forbids bind-time autotuning even among bit-identical candidates). Only the
        # schedule the table names is admitted, against the sm90 producer: admitting every Triton candidate would run
        # each one once, i.e. run Triton's own autotuner over its whole config space (do_bench, 25 + 100 ms per
        # config, an L2-flush fill per rep) for schedules the table does not pick -- ~5 s per new M bucket per
        # site, in every process, inside serving and scoring. An unadmitted or absent table
        # entry resolves to the sm90 producer, which is the admission reference itself.
        # Above the table its top bucket's row stands for every larger M (trainer micro-batches reach 16K-20K rows):
        # the ranking of the schedules is stable there, and the sm90 producer is 2-3x slower
        # than the tabled Triton pick at the 35B fc2 / o_proj sites. Still a fixed function of the shape; the
        # schedule is admitted bit for bit at this bucket like any tabled pick.
        tkey = sm90_schedule_key(min(key[0], _SM90_STATIC_M_MAX), w.shape[0], leaf_k, m_leaves, out.dtype, leaf_dtype)
        hit = _sm90_table().get(tkey)
        if key[0] > _SM90_STATIC_M_MAX:
            SCHED_COUNTS["above_table"] += 1
            _say_once(("above", key[0], tkey), f"[ISOEXEC-PIK] pik schedule: M bucket {key[0]} is above the Hopper "
                      f"table (M <= {_SM90_STATIC_M_MAX}): its top row {tkey} decides "
                      f"({hit!r}; static rule, no timing).")
        if hit is None or hit not in cands:
            best = "sm90seg"
            SCHED_COUNTS["sm90seg_no_entry"] += 1
            _say_once(("noentry", tkey), f"[ISOEXEC-PIK] WARNING: pik schedule {tkey}: no Hopper table entry"
                      + (f" (table names {hit!r}, not a candidate here)" if hit is not None else "")
                      + ": the sm90 producer (same bits; tabulate it with tune_sm90_schedules).", warn=True)
        elif hit == "sm90seg":
            best = "sm90seg"
            SCHED_COUNTS["table"] += 1
        elif _capturing(x.device):
            # Admitting the tabled Triton schedule compares bits on the host, which a capture forbids. The sm90
            # producer IS the admission reference: same bits, and nothing is cached, so the first eager call of
            # this bucket still admits and takes the table's pick.
            SCHED_COUNTS["sm90seg_capture"] += 1
            _say_once(("capture", tkey), f"[ISOEXEC-PIK] pik schedule {tkey}: first seen inside a CUDA graph "
                      f"capture; the tabled {hit!r} needs an eager admission, so the capture runs the sm90 producer "
                      "(same bits).")
            return "sm90seg"
        else:
            admitted = _admit_schedules(x, w, out, leaf_k, m_leaves, ["sm90seg", hit], leaf_dtype)
            best = hit if hit in admitted else "sm90seg"
            SCHED_COUNTS["table" if best == hit else "sm90seg_unadmitted"] += 1
            if best != hit:
                _say_once(("unadmitted", tkey), f"[ISOEXEC-PIK] WARNING: pik schedule {tkey}: the tabled {hit!r} is "
                          "not bit-equal to the sm90 producer on this shape (REJECTED above): the sm90 producer "
                          "runs. The table row is stale for this build.", warn=True)
    else:
        # No static rule (a non-Hopper device, or a Hopper shape the sm90 producer cannot serve). Correctness
        # first, speed second: a candidate that does not compute the reference's answer is not a slower
        # candidate, it is not a candidate. See `_admit_schedules`.
        if _capturing(x.device):
            raise RuntimeError(
                f"pik: schedule for (M={x.shape[0]}, N={w.shape[0]}, leaf_k={leaf_k}, m={m_leaves}) first requested "
                "inside a CUDA graph capture, where its candidates cannot be admitted (a host-side bit compare). "
                "Run one eager call of this shape before capturing.")
        if _is_sm90(x.device):
            # A Hopper device whose peers run the sm90 producer for this shape: a rank that lost the extension
            # (``mm_sm90.ops.available`` never raises) would otherwise drift to a Triton schedule with one quiet
            # line. Triton schedules are admitted against the eager leaf tree at rtol here, not bit for bit.
            SCHED_COUNTS["hopper_no_sm90seg"] += 1
            _say_once(("nosm90", key[1:4]), f"[ISOEXEC-PIK] WARNING: pik schedule {key[:4]} on Hopper {x.device}: the "
                      f"sm90 producer cannot serve this leaf tree ({_sm90seg_why(m_leaves, leaf_k)}); a Triton "
                      f"schedule runs, admitted against the eager leaf tree at rtol {_ADMIT_RTOL}, not bit for bit. "
                      "Every rank and both runtimes must see the same build.", warn=True)
        cands = _admit_schedules(x, w, out, leaf_k, m_leaves, cands, leaf_dtype)
        if os.environ.get(ENV_SCHED_RACE, "").strip() == "1":
            # Declared: admission has made every survivor agree with the reference, so the race decides speed only.
            best = _bench_schedules(x, w, out, leaf_k, m_leaves, cands, leaf_dtype)
            SCHED_COUNTS["raced"] += 1
            _say_once(("race", key[:4]), f"[ISOEXEC-PIK] pik schedule {key[:4]}: wall-clock race "
                      f"({ENV_SCHED_RACE}=1) picked {best!r} of {cands}.")
        else:
            best = cands[0]
            SCHED_COUNTS["first_admitted"] += 1
            _say_once(("first", key[:4]), f"[ISOEXEC-PIK] pik schedule {key[:4]} on {x.device}: no static rule; "
                      f"the first admitted candidate {best!r} of {cands} (no timing; {ENV_SCHED_RACE}=1 races them).")

    _SCHED_CACHE[key] = best
    return best


def ti_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    plan: ReductionPlan = DEFAULT_PLAN,
    tp_size: int = 1,
    tp_rank: int = 0,
    k_full: int | None = None,
    schedule: str | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Row-parallel TP-invariant GEMM returning this rank's subtree partial.

    ``x: [M, K_local]``, ``w: [N, K_local]`` -> ``[M, N]``. At tp_size == 1 this is already the final result;
    above it, feed the output to ``pik.allreduce.tree_all_reduce``, which applies the remaining tree levels.
    """
    assert x.ndim == 2 and w.ndim == 2, "expected 2-D x [M,K] and w [N,K]"
    M, k_local = x.shape
    N, k_local_w = w.shape
    assert k_local == k_local_w, f"K mismatch: x has {k_local}, w has {k_local_w}"

    k_full = k_full if k_full is not None else k_local * tp_size
    plan.validate(k_full, tp_size)
    assert (
        k_local == k_full // tp_size
    ), f"x/w have K_local={k_local} but plan says {k_full}//{tp_size}={k_full // tp_size}"

    leaf_k = plan.leaf_k(k_full)
    m_leaves = plan.leaves_per_rank(tp_size)

    # With bf16 leaves, a rank whose partial is itself a leaf (m == 1) stays bf16 all the way, wire included.
    # With m > 1 the partial is an internal tree node, and internal nodes are always fp32: rounding one would
    # make the result depend on where the rank boundary fell.
    if out is None:
        out_dtype = torch.bfloat16 if (plan.bf16_leaves and m_leaves == 1) else torch.float32
        out = torch.empty((M, N), device=x.device, dtype=out_dtype)

    _BF16_LEAVES[0] = plan.bf16_leaves
    sched = schedule or _pick_schedule(x, w, out, leaf_k, m_leaves, plan.leaf_dtype)
    return _dispatch(x, w, out, leaf_k, m_leaves, sched, plan.leaf_dtype)


def node_launch_for(x, w, out, *, plan: ReductionPlan, tp_size: int):
    """What ``ti_gemm`` settled on for this call's FP32 node: the one sm90 launch, for ``run_node_launch``, or the
    schedule's name (``ti_gemm(schedule=...)``) when another schedule or a two-launch plan serves the shape. Pure in
    the shapes, dtypes and strides once the schedule of the shape is decided (call it after ``ti_gemm``, outside a
    capture). None: not an FP32 node on Hopper."""
    if plan.leaf_dtype != torch.float32 or out.dtype != torch.float32 or x.shape[0] == 0 or not _is_sm90(x.device):
        return None
    k_local, m = x.shape[1], plan.leaves_per_rank(tp_size)
    sched = _pick_schedule(x, w, out, k_local // m, m, plan.leaf_dtype)
    if sched != "sm90seg":
        return sched
    from isoexec.ops.mm.mm_sm90 import ops as sm90

    launch = sm90.node_launch(x.shape[0], w.shape[0], m, k_local, plan.leaf_dtype)
    return sched if launch is None else (*launch, sm90.stash_for(sm90.config_names()[launch[0]], x.device))


def run_node_launch(launch, x, w, out) -> None:
    from isoexec.ops.mm.mm_sm90 import ops as sm90

    sm90.run_node(launch, x, w, out)


# bf16-leaf wire for the owner all-reduce: the m leaves themselves, not their fold. On Hopper one launch of the
# sm90 segment-tree GEMM in leaf mode writes all m planes (each one ascending chain over its leaf_k slice,
# rounded once to bf16 -- the leaves every schedule's fold consumes). Elsewhere, the per-leaf Triton loop.


def ti_gemm_leaves(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    plan: ReductionPlan = DEFAULT_PLAN,
    tp_size: int = 1,
    k_full: int | None = None,
    out: torch.Tensor,
) -> torch.Tensor:
    """This rank's m bf16 LEAF partials ``out[j] = round_bf16(x_leaf_j @ w_leaf_j.T)``, ``out: [m, M, N]``.

    The fold itself is left to the consumer's tree, which is the same tree every schedule uses.
    """
    assert plan.bf16_leaves and out.dtype == torch.bfloat16, "leaf planes exist only under a bf16-leaf plan"
    M, k_local = x.shape
    N = w.shape[0]
    k_full = k_full if k_full is not None else k_local * tp_size
    plan.validate(k_full, tp_size)
    leaf_k = plan.leaf_k(k_full)
    m = plan.leaves_per_rank(tp_size)
    assert out.shape == (m, M, N) and out.is_contiguous(), f"leaf planes must be [m={m}, {M}, {N}] contiguous"
    if M == 0:
        return out
    if _sm90seg_ok(m, leaf_k):
        from isoexec.ops.mm.mm_sm90 import ops as sm90

        if sm90.leaf_supported(k_local, N, leaf_k) and x.stride(1) == 1 and w.stride(1) == 1 \
                and x.stride(0) % 8 == 0 and w.stride(0) % 8 == 0:
            return sm90.leaves(x, w, leaf_k, out)
    if _on_sm100():
        raise ValueError("pik: bf16 leaf planes are not a Blackwell program; a rank hands over the FP32 root of its "
                         "shard (ti_gemm)")
    for j in range(m):
        sl = slice(j * leaf_k, (j + 1) * leaf_k)
        _dispatch(x[:, sl], w[:, sl], out[j], leaf_k, 1, "fused", torch.bfloat16)
    return out


