"""Python API over the vendored FA3 library: varlen forward/backward, paged forward, and the autograd core.

Every entry runs causal attention with an unlimited left window, no softcap, no PackGQA override (FA3's
own per-launch choice, which does not change a row's arithmetic), and ``sm_margin=0``. The KV reduction
is either one pass (``seg_tokens=None``: ``num_splits=1``, the ns1 recipe) or the segment split
(``seg_tokens=SEG``: fixed logical KV segments of SEG keys, merged by the adjacent tree of ``fa3/seg_merge.h``; spec.py).
The segment split has two execution paths with one numerical program, chosen per call (``seg_path``):
``fold`` (the unsplit kernel walks each work tile's segments and folds them in an L2-resident per-CTA slot)
and ``split`` (one work tile per segment; ``fa3/seg_combine.cu`` folds the partials). Callers pass explicit cumulative offsets and host maximum
lengths; under the segment split ``max_seqlen_k`` must bound every sequence's KV length (overstating it
changes no bit; understating it yields NaN rows for the sequences it cuts).

Backward runs FA3's own kernels, deterministic below head dim 256 (spec.DETERMINISTIC_BWD_MAX_HEAD_DIM).
At 256 FA3 has only its atomic backward. When the process requires determinism
(``require_deterministic_backward(True)``, from Megatron's ``deterministic_mode``), head dim 256 runs
IsoExec's atomic-free backward (``fa3/flash_bwd_launch_template.h`` ``run_iso_bwd``: dK/dV per KV head over
(query head, query tile) ascending, dQ per query head over key tiles ascending, each one continued chain;
spec.ISO_BWD) for causal bf16 self-attention: every SEQUENCE whose query and key lengths are equal. That is
every sequence of a CP=1 trainer call, and under context parallelism every sequence of a rank but the one that
arrives with a key prefix (a sequence a cut crosses). The choice follows the sequence semantics of the
boundaries, per sequence, never tensor identity or addresses (``boundary_values`` / ``backward_runs``): the
differentiable entry normalizes the boundaries once, the forward runs on those tensors, and the backward reads
the same ones. A sequence with a key prefix runs torch's FlashAttention-2 deterministic backward on FA3's saved
output and LSE, alone: the sequences next to it keep IsoExec's kernel and with it the bits they have at CP=1.
A geometry the IsoExec kernel does not serve at all (another head dim or dtype) runs FA2 whole. Every call's
paths are counted in ``BACKWARD_PATHS`` and each FA2 reason is logged once.
``allow_nondeterministic=True`` always selects FA3's kernel.
"""

from __future__ import annotations

import logging
import math
import struct
from collections import Counter
from functools import lru_cache

import torch

from isoexec.ops.attention.gqa_sm90 import spec

_REQUIRE_DETERMINISTIC_BWD = False
_LOG = logging.getLogger(__name__)
#: Backward kernels this process ran, by ``(path, reason)``; path is ``fa3-deterministic``, ``iso``, ``fa2`` or
#: ``fa3-atomic``.
BACKWARD_PATHS: Counter = Counter()


def require_deterministic_backward(required: bool) -> None:
    """Set the process-wide backward policy (the trainer install calls this once)."""
    global _REQUIRE_DETERMINISTIC_BWD
    if type(required) is not bool:
        raise TypeError("required must be a bool")
    _REQUIRE_DETERMINISTIC_BWD = required


def round_up_headdim(d: int) -> int:
    """FA3's ``round_up_headdim`` under this build (96 and 192 compiled out)."""
    for h in spec.HEAD_DIMS:
        if d <= h:
            return h
    return spec.HEAD_DIMS[-1]


def forward_kernel(d: int, dv: int, *, where: str = "gqa_sm90") -> tuple[int, int]:
    """The ``(D, DV)`` forward kernel FA3 runs for Q/K width ``d`` and V width ``dv`` in this build.

    FA3's dispatcher takes the first compiled kernel whose Q/K width covers ``d``; a call whose V is
    wider than that kernel's V would leave columns unwritten, so it is refused here.
    """
    if d <= 64 and dv > 64:
        kernel = (64, 256) if dv <= 256 else (64, 512)
    elif d <= 256:
        h = round_up_headdim(d)
        kernel = (h, h)
    else:
        kernel = None
    if kernel is None or d > kernel[0] or dv > kernel[1] or d % 8 or dv % 8:
        raise RuntimeError(f"{where}: no FA3 forward kernel in this build serves Q/K head dim {d} with V head dim {dv} "
                           f"(built: {spec.HEAD_DIMS} and {spec.HDIMDIFF64}, widths multiples of 8)")
    return kernel


def deterministic_backward(d: int, dv: int) -> bool:
    """Whether FA3's deterministic backward exists for this geometry (it is then always used)."""
    return round_up_headdim(max(d, dv)) <= spec.DETERMINISTIC_BWD_MAX_HEAD_DIM


def normalize_boundaries(cu: torch.Tensor, where: str = "gqa_sm90") -> torch.Tensor:
    """The boundary tensor the kernels read: 1-D int32 with at least two entries, densely laid out (a strided view
    is copied). Every forward, backward and dispatch decision of one call uses this tensor."""
    if not isinstance(cu, torch.Tensor) or cu.dtype != torch.int32:
        raise TypeError(f"{where}: cumulative offsets must be an int32 tensor")
    if cu.dim() != 1 or cu.numel() < 2:
        raise ValueError(f"{where}: cumulative offsets must be 1-D with at least two entries (got {tuple(cu.shape)})")
    return cu if cu.is_contiguous() else cu.contiguous()


def same_boundaries(cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor) -> bool:
    """Whether the query and key boundaries describe the same sequences (equal values), by sequence semantics.

    One tensor object passed for both is equal to itself. Distinct tensors are compared by value (shape first,
    then the entries: one device-to-host read). Never by address: two views sharing a data pointer can hold
    different boundaries, and two equal boundary tensors are distinct objects."""
    if cu_seqlens_q is cu_seqlens_k:
        return True
    if cu_seqlens_q.shape != cu_seqlens_k.shape or cu_seqlens_q.device != cu_seqlens_k.device:
        return False
    return bool(torch.equal(cu_seqlens_q, cu_seqlens_k))


def boundary_values(cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The host values of both boundary tensors. A tensor whose creator declared them (a context-parallel plan's
    ``device_tensors``: ``cp_contiguous.declare_host_boundaries``) is not read; otherwise the values come from
    the device, in one device-to-host read for both when they have the same length."""
    from isoexec.ops.collectives.cp_contiguous import host_boundaries

    q_bounds, k_bounds = host_boundaries(cu_seqlens_q), host_boundaries(cu_seqlens_k)
    if q_bounds is not None and k_bounds is not None:
        return q_bounds, k_bounds
    return _read_boundaries(cu_seqlens_q, cu_seqlens_k)


def _read_boundaries(cu_seqlens_q, cu_seqlens_k):
    if cu_seqlens_q.shape == cu_seqlens_k.shape and cu_seqlens_q.device == cu_seqlens_k.device:
        both = torch.stack((cu_seqlens_q, cu_seqlens_k)).tolist()
        return tuple(both[0]), tuple(both[1])
    return tuple(cu_seqlens_q.tolist()), tuple(cu_seqlens_k.tolist())


def backward_runs(q_bounds, k_bounds) -> list[tuple[str, int, int]]:
    """Cut a call's sequences into maximal runs ``(path, first, last + 1)`` for the head-dim-256 deterministic
    backward: ``"iso"`` for sequences whose query and key lengths are equal (self-attention over the sequence's
    own rows: IsoExec's kernel), ``"fa2"`` for the others (keys the queries do not own: a key prefix). The
    decision is per sequence and a function of the boundary values alone, so a sequence takes the same kernel
    whatever shares its call, on every rank."""
    if len(q_bounds) != len(k_bounds):
        raise ValueError(f"gqa_sm90.varlen_bwd: {len(q_bounds) - 1} query sequences but {len(k_bounds) - 1} key "
                         f"sequences")
    runs: list[tuple[str, int, int]] = []
    for i in range(len(q_bounds) - 1):
        path = "iso" if q_bounds[i + 1] - q_bounds[i] == k_bounds[i + 1] - k_bounds[i] else "fa2"
        if runs and runs[-1][0] == path:
            runs[-1] = (path, runs[-1][1], i + 1)
        else:
            runs.append((path, i, i + 1))
    return runs


def _iso_geometry(q, v) -> bool:
    return (q.shape[-1] == spec.ISO_BWD["head_dim"] and v.shape[-1] == spec.ISO_BWD["head_dim"]
            and q.dtype == torch.bfloat16)


def iso_backward(q, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q: int | None = None,
                 max_seqlen_k: int | None = None) -> bool:
    """Whether IsoExec's deterministic head-dim-256 backward serves this WHOLE call (spec.ISO_BWD): head dim 256,
    bf16, and query/key boundaries with equal values (``same_boundaries``). A call it does not serve whole may
    still run it for the sequences without a key prefix (``backward_runs``). The maxima are bounds, not part of
    the decision."""
    del max_seqlen_q, max_seqlen_k
    return _iso_geometry(q, v) and same_boundaries(cu_seqlens_q, cu_seqlens_k)


#: Reasons recorded in ``BACKWARD_PATHS`` for the two head-dim-256 deterministic paths.
ISO_REASON = "head dim 256, sequences with equal query and key lengths"
PREFIX_REASON = "sequences with a key prefix (unequal query and key lengths: a sequence crossing a CP cut)"


def _record_path(path: str, reason: str) -> None:
    key = (path, reason)
    if key not in BACKWARD_PATHS and path == "fa2":
        _LOG.warning("gqa_sm90.varlen_bwd: determinism required; %s run torch's FA2 deterministic backward "
                     "instead of IsoExec's head-dim-256 backward (logged once per reason)", reason)
    BACKWARD_PATHS[key] += 1


@lru_cache(None)
def _is_sm90(index: int) -> bool:
    return torch.cuda.get_device_capability(index) == (9, 0)


def _require_sm90(t: torch.Tensor, where: str) -> None:
    if t.device.type != "cuda" or not _is_sm90(t.device.index if t.device.index is not None else torch.cuda.current_device()):
        raise RuntimeError(f"{where}: gqa_sm90 runs on SM90 CUDA devices only (got {t.device})")


def _contig(t):
    return t if t is None or t.stride(-1) == 1 else t.contiguous()


def _check(q, k, v, where):
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        raise RuntimeError(f"{where}: bf16 Q/K/V only (got {q.dtype}, {k.dtype}, {v.dtype})")
    if q.shape[-2] % k.shape[-2]:
        raise RuntimeError(f"{where}: {q.shape[-2]} query heads are not a multiple of {k.shape[-2]} kv heads")
    _require_sm90(q, where)
    forward_kernel(q.shape[-1], v.shape[-1], where=where)


def _ops():
    from isoexec.ops.attention.gqa_sm90._extension import extension

    return extension()


#: The segment split's execution paths (one numerical program): ``fold`` walks every segment of a work tile in
#: one CTA and folds them in an L2-resident slot (the saturated path); ``split`` runs one work tile per segment
#: and folds the partials in ``seg_combine.cu``; ``hybrid`` splits the decode-like sequences (queries fit one
#: m-block) and folds the others, in one launch; ``auto`` picks per call: decode-like launches fold once
#: saturated (b * h_k >= 2.9 SMs) and split below; others run hybrid. All three run the Split instantiation.
SEG_PATHS = {"auto": 0, "split": 1, "fold": 2, "hybrid": 3}


def num_splits_arg(seg_tokens: int | None, seg_path: str = "auto") -> int:
    """FA3's ``num_splits`` for this build: 1 (one pass) or ``-(SEG + path)`` (segment split, flash_api_stable.cpp)."""
    if seg_path not in SEG_PATHS:
        raise ValueError(f"gqa_sm90: seg_path must be one of {sorted(SEG_PATHS)} (got {seg_path!r})")
    if seg_tokens is None:
        return spec.NUM_SPLITS
    # The kernel refuses a span that is not whole KV tiles of the call's head dim (80 keys at 256, 128 at 64/128);
    # both are multiples of 16, which is all this host-side check can know without the head dim.
    if type(seg_tokens) is not int or seg_tokens <= 0 or seg_tokens % 16:
        raise ValueError(f"gqa_sm90: seg_tokens must be a positive multiple of 16 keys and of the head dim's KV "
                         f"tile (got {seg_tokens!r})")
    return -(seg_tokens + SEG_PATHS[seg_path])


def fold_slots(segments: int) -> int:
    """States per CTA of the fold path for ``segments`` segments (fa3/seg_merge.h tree_slots)."""
    return 1 if segments <= 2 else int(segments).bit_length()


def workspace_floats(total_q: int, num_heads: int, num_seqs: int, head_dim_v: int, num_sm: int, *,
                     partial_floats: int = 0, segments: int = 2) -> int:
    """fp32 elements a ``seg_workspace`` needs for a call of this size (fa3/flash_api_stable.cpp carves it):
    the lse, the scheduler metadata, the split flags and the fold scratch (an upper bound over the kernels'
    tile heights, ``fold_slots(segments)`` states per CTA for calls of up to ``segments`` segments), plus
    ``partial_floats`` for the split path's partials. A call whose partials do not fit
    what is left runs the fold path instead: the same bits, no partials."""
    r = lambda n: -(-int(n) // 64) * 64  # noqa: E731  (256-byte regions)
    b4 = -(-int(num_seqs) // 4) * 4
    return (r(num_heads * total_q) + r(4 * b4 + 4) + r(num_seqs) + r(num_sm * 192 * (head_dim_v + 8) * fold_slots(segments))
            + int(partial_floats) + 128)


_FLT_MIN = 2.0 ** -126
_LOG2E = 1.4426950408889634  # M_LOG2E


def _f32(x: float) -> float:
    """x rounded to binary32 (round to nearest even; overflow -> +-inf), as a float."""
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def check_scale(scale, where: str = "gqa_sm90") -> float:
    """The kernels use FP32 ``scale`` and FP32 ``scale * log2(e)`` under flush-to-zero arithmetic: both must be
    finite and normal (>= FLT_MIN). A smaller positive binary64 scale (e.g. 2**-150) becomes FP32 zero and a masked
    ``-inf`` score times zero is NaN. The C++ entries (fa3/flash_api_stable.cpp isoexec_check_scale) refuse the same
    set; this also covers the FA2 backward fallback."""
    s = float(scale)
    s32, l32 = _f32(s), math.nan
    if math.isfinite(s32):
        l32 = _f32(s32 * _LOG2E)  # binary64 product, then FP32 (the host's float(double(s32) * M_LOG2E))
    if not (math.isfinite(s) and math.isfinite(s32) and s32 >= _FLT_MIN and math.isfinite(l32) and l32 >= _FLT_MIN):
        raise ValueError(f"{where}: softmax scale must be positive with a finite, normal FP32 value and FP32 "
                         f"scale*log2(e) (got {scale!r})")
    return s


def _fwd(q, k, v, *, out, q_v, cu_seqlens_q, cu_seqlens_k, seqused_k, max_seqlen_q, max_seqlen_k, block_table,
         scale, seg_tokens=None, seg_path="auto", workspace=None, rotary_interleaved=True):
    check_scale(scale)
    num_splits = num_splits_arg(seg_tokens, seg_path)
    if num_splits != spec.NUM_SPLITS:
        if max_seqlen_k is None:
            raise ValueError("gqa_sm90: the segment split needs max_seqlen_k (a bound on every KV length)")
        if q.shape[-1] != v.shape[-1] or q.shape[-1] not in spec.SEG_HEAD_DIMS:
            raise RuntimeError(f"gqa_sm90: the segment split is built for head dims {spec.SEG_HEAD_DIMS} (Q/K == V), "
                               f"got ({q.shape[-1]}, {v.shape[-1]})")
    o, lse, _, _ = _ops().fwd(
        q, k, v, None, None, q_v, out,
        cu_seqlens_q, cu_seqlens_k, None, None, seqused_k,
        max_seqlen_q, max_seqlen_k, block_table,
        None, None, None, None, None, None, None, None,
        float(scale), True, -1, 0, 0, 0.0, rotary_interleaved, None,
        num_splits, None, 0, workspace,
    )
    return o, lse


def varlen_fwd(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q: int, max_seqlen_k: int, scale: float, *, out=None,
               seg_tokens: int | None = None, seg_path: str = "auto"):
    """Packed THD causal forward: ``q`` [Tq, Hq, D], ``k`` [Tk, Hk, D], ``v`` [Tk, Hk, Dv] ->
    ``(out [Tq, Hq, Dv], lse [Hq, Tq] float32)``."""
    _check(q, k, v, "gqa_sm90.varlen_fwd")
    o, lse = _fwd(_contig(q), _contig(k), _contig(v), out=out, q_v=None, cu_seqlens_q=_contig(cu_seqlens_q),
                  cu_seqlens_k=_contig(cu_seqlens_k), seqused_k=None, max_seqlen_q=int(max_seqlen_q),
                  max_seqlen_k=int(max_seqlen_k), block_table=None, scale=scale, seg_tokens=seg_tokens,
                  seg_path=seg_path)
    return o, lse.contiguous()


def paged_fwd(q, k_cache, v_cache, cu_seqlens_q, seqused_k, block_table, max_seqlen_q: int, max_seqlen_k, scale: float,
              *, out=None, q_v=None, seg_tokens: int | None = None, seg_path: str = "auto", workspace=None):
    """Causal forward over a paged cache ``[num_blocks, page, Hk, D]`` (queries right-aligned to each
    sequence's ``seqused_k`` keys) -> ``(out, lse)``. ``max_seqlen_k=None`` lets FA3 bound it by the block table
    (one-pass only; the segment split needs the bound). With ``workspace`` (fp32, ``workspace_floats``) the
    call allocates nothing but what the caller passes (CUDA-graph capture) and ``lse`` is a flat view of it."""
    _check(q, k_cache, v_cache, "gqa_sm90.paged_fwd")
    o, lse = _fwd(_contig(q), _contig(k_cache), _contig(v_cache), out=out, q_v=q_v,
                  cu_seqlens_q=_contig(cu_seqlens_q), cu_seqlens_k=None, seqused_k=_contig(seqused_k),
                  max_seqlen_q=int(max_seqlen_q), max_seqlen_k=None if max_seqlen_k is None else int(max_seqlen_k),
                  block_table=_contig(block_table), scale=scale, seg_tokens=seg_tokens, seg_path=seg_path,
                  workspace=workspace)
    return o, lse


def varlen_bwd(dout, q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k, max_seqlen_q: int, max_seqlen_k: int,
               scale: float, *, dq=None, dk=None, dv=None, allow_nondeterministic: bool = False,
               boundaries: tuple | None = None):
    """FA3's varlen backward -> ``(dq, dk, dv)``; deterministic wherever FA3 provides it (module docstring).

    ``boundaries``: the host values ``(query bounds, key bounds)`` of ``cu_seqlens_q`` / ``cu_seqlens_k`` when
    the caller has already read them from these same tensors (the differentiable entry reads them once, in the
    forward); ``None`` reads them here when the path depends on them (``boundary_values``)."""
    check_scale(scale, "gqa_sm90.varlen_bwd")
    one = cu_seqlens_q is cu_seqlens_k
    cu_seqlens_q = normalize_boundaries(cu_seqlens_q, "gqa_sm90.varlen_bwd")
    cu_seqlens_k = cu_seqlens_q if one else normalize_boundaries(cu_seqlens_k, "gqa_sm90.varlen_bwd")
    deterministic = deterministic_backward(q.shape[-1], v.shape[-1])
    if deterministic:
        _record_path("fa3-deterministic", f"head dim {q.shape[-1]}/{v.shape[-1]}")
    elif not _REQUIRE_DETERMINISTIC_BWD or allow_nondeterministic:
        _record_path("fa3-atomic", "determinism not required" if not _REQUIRE_DETERMINISTIC_BWD
                     else "allow_nondeterministic")
    else:
        if not _iso_geometry(q, v):
            _record_path("fa2", f"calls outside spec.ISO_BWD's geometry (head dims {q.shape[-1]}/{v.shape[-1]}, "
                                f"{q.dtype})")
            return _fa2_deterministic_bwd(dout, q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
                                          max_seqlen_k, scale)
        if not one:
            if boundaries is None:
                boundaries = boundary_values(cu_seqlens_q, cu_seqlens_k)
            q_bounds, k_bounds = boundaries
            if tuple(q_bounds) != tuple(k_bounds):
                return _mixed_deterministic_bwd(dout, q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k, q_bounds,
                                                k_bounds, scale, dq, dk, dv)
        _record_path("iso", ISO_REASON)
        deterministic = True  # the library runs IsoExec's two-pass kernel (spec.ISO_BWD)
        cu_seqlens_k = cu_seqlens_q  # equal values; the library's iso path reads one offsets tensor
        max_seqlen_q = max_seqlen_k = max(int(max_seqlen_q), int(max_seqlen_k))  # bounds on the same lengths
    q, k, v, out, dout = map(_contig, (q, k, v, out, dout))
    dq = torch.empty_like(q) if dq is None else dq
    dk = torch.empty_like(k) if dk is None else dk
    dv = torch.empty_like(v) if dv is None else dv
    _ops().bwd(dout, q, k, v, out, _contig(lse), dq, dk, dv, cu_seqlens_q, cu_seqlens_k, None, None,
               int(max_seqlen_q), int(max_seqlen_k), float(scale), True, -1, 0, 0.0, deterministic, 0)
    return dq, dk, dv


def _mixed_deterministic_bwd(dout, q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k, q_bounds, k_bounds, scale, dq, dk,
                             dv):
    """The head-dim-256 deterministic backward of a call whose query and key boundaries differ, run by run
    (``backward_runs``): IsoExec's kernel over each run of sequences with equal query and key lengths, torch's
    FA2 deterministic backward over each run with a key prefix. Every run is a call of its own over its rows
    (boundaries rebased to zero on the device, maxima the run's own), so a sequence's gradients do not depend on
    which other sequences its call holds: a sequence no cut crosses has the bits it has at CP=1."""
    q, k, v, out, dout = map(_contig, (q, k, v, out, dout))
    lse = _contig(lse)
    dq = torch.empty_like(q) if dq is None else dq
    dk = torch.empty_like(k) if dk is None else dk
    dv = torch.empty_like(v) if dv is None else dv
    for path, first, last in backward_runs(q_bounds, k_bounds):
        qs, ks = slice(q_bounds[first], q_bounds[last]), slice(k_bounds[first], k_bounds[last])
        if qs.start == qs.stop:  # no query rows in this run: its keys receive no gradient
            dk[ks].zero_()
            dv[ks].zero_()
            continue
        max_q = max(b - a for a, b in zip(q_bounds[first:last], q_bounds[first + 1:last + 1]))
        max_k = max(b - a for a, b in zip(k_bounds[first:last], k_bounds[first + 1:last + 1]))
        cu_q = cu_seqlens_q[first:last + 1] - cu_seqlens_q[first]  # device arithmetic: no host round trip
        run_lse = lse[:, qs].contiguous()
        if path == "iso":
            _record_path("iso", ISO_REASON)
            _ops().bwd(dout[qs], q[qs], k[ks], v[ks], out[qs], run_lse, dq[qs], dk[ks], dv[ks], cu_q, cu_q, None,
                       None, max_q, max_q, float(scale), True, -1, 0, 0.0, True, 0)
        else:
            _record_path("fa2", PREFIX_REASON)
            cu_k = cu_seqlens_k[first:last + 1] - cu_seqlens_k[first]
            gq, gk, gv = _fa2_deterministic_bwd(dout[qs], q[qs], k[ks], v[ks], out[qs], run_lse, cu_q, cu_k, max_q,
                                                max_k, scale)
            dq[qs].copy_(gq)
            dk[ks].copy_(gk)
            dv[ks].copy_(gv)
    return dq, dk, dv


def _fa2_deterministic_bwd(dout, q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, scale):
    """Torch's native FA2 varlen backward (deterministic mode) for a head dim FA3 cannot run deterministically."""
    where = "gqa_sm90.varlen_bwd"
    if q.shape[-1] != v.shape[-1]:
        raise RuntimeError(f"{where}: determinism is required but neither FA3 nor FA2 has a deterministic backward "
                           f"for Q/K head dim {q.shape[-1]} with V head dim {v.shape[-1]}")
    if not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled():
        raise RuntimeError(f"{where}: the FA2 deterministic backward needs torch.use_deterministic_algorithms(True)")
    seed = torch.zeros(2, dtype=torch.uint64, device=q.device)
    offset = torch.zeros((), dtype=torch.uint64, device=q.device)
    dq, dk, dv = torch.ops.aten._flash_attention_backward(
        dout.contiguous(), q, k, v, out, lse.contiguous(), cu_seqlens_q, cu_seqlens_k, int(max_seqlen_q),
        int(max_seqlen_k), 0.0, True, seed, offset, scale=float(scale), window_size_left=-1, window_size_right=0)
    return dq, dk, dv


class _VarlenAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, scale, seg_tokens, boundaries):
        # cu_seqlens_q / cu_seqlens_k arrive normalized (varlen_attention): the forward runs on exactly these
        # tensors and the backward reads the same ones; ``boundaries`` are their host values when already read.
        out, lse = varlen_fwd(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, scale,
                              seg_tokens=seg_tokens)
        ctx.save_for_backward(q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k)
        ctx.args = (max_seqlen_q, max_seqlen_k, scale)
        ctx.one = cu_seqlens_q is cu_seqlens_k
        ctx.boundaries = boundaries
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dout):
        q, k, v, out, lse, cu_q, cu_k = ctx.saved_tensors
        if ctx.one:
            cu_k = cu_q  # one boundary tensor in the forward: unpacking gives two handles of it
        dq, dk, dv = varlen_bwd(dout, q, k, v, out, lse, cu_q, cu_k, *ctx.args, boundaries=ctx.boundaries)
        return dq, dk, dv, None, None, None, None, None, None, None


def varlen_attention(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q: int, max_seqlen_k: int, scale: float, *,
                     seg_tokens: int | None = None):
    """Differentiable packed causal GQA attention (forward + FA3 backward) -> ``out [Tq, Hq, Dv]``.

    The backward reads the forward's saved output and LSE; under the segment split that LSE is the combine's
    (``fa3/seg_combine.cu``), so the backward stays FA3's own and is correct, not a bitwise twin of anything.
    The boundaries are normalized once (``normalize_boundaries``); the forward runs on, and the backward reads,
    those tensors. When the backward's kernel depends on them (required determinism at head dim 256) and two
    distinct tensors were passed, their values are read once here (``boundary_values``): equal values become one
    boundary tensor, unequal ones are kept for the backward's per-sequence choice (``backward_runs``)."""
    check_scale(scale)
    if cu_seqlens_q.dtype != torch.int32 or cu_seqlens_k.dtype != torch.int32:
        raise TypeError("gqa_sm90: cumulative offsets must be int32")
    num_splits_arg(seg_tokens)  # validate before autograd records anything
    one = cu_seqlens_q is cu_seqlens_k
    cu_q = normalize_boundaries(cu_seqlens_q)
    cu_k = cu_q if one else normalize_boundaries(cu_seqlens_k)
    boundaries = None
    if (not one and _REQUIRE_DETERMINISTIC_BWD and torch.is_grad_enabled()
            and (q.requires_grad or k.requires_grad or v.requires_grad)
            and not deterministic_backward(q.shape[-1], v.shape[-1]) and _iso_geometry(q, v)):
        boundaries = boundary_values(cu_q, cu_k)
        if boundaries[0] == boundaries[1]:
            cu_k, boundaries = cu_q, None  # the same sequences: one boundary tensor from here on
    return _VarlenAttention.apply(q, k, v, cu_q, cu_k, int(max_seqlen_q), int(max_seqlen_k), float(scale), seg_tokens,
                                  boundaries)


def flash_attn_paged(*, q, k, v, q_v, max_seqlen_q, cu_seqlens_q, max_seqlen_k, seqused_k, block_table,
                     softmax_scale, causal, window_size, num_splits):
    """Absorbed MLA's paged entry (``mla_absorbed.absorbed_kernel``): FA3 with ``qv`` and the (64, 512) kernel.

    Called the way ``flash_attn_with_kvcache`` calls FA3: the KV bound comes from the block table
    (``max_seqlen_k`` is not passed on), and the LSE is not returned.
    """
    del max_seqlen_k
    if not causal or tuple(window_size) != (-1, 0) or num_splits != spec.NUM_SPLITS:
        raise ValueError("gqa_sm90.flash_attn_paged: absorbed MLA requires causal, window (-1, 0), num_splits=1")
    forward_kernel(q.shape[-1], v.shape[-1], where="absorbed MLA (gqa_sm90 paged forward)")
    out, _ = paged_fwd(q, k, v, cu_seqlens_q, seqused_k, block_table, max_seqlen_q, None, softmax_scale,
                       q_v=_contig(q_v))
    return out


__all__ = ["BACKWARD_PATHS", "ISO_REASON", "PREFIX_REASON", "backward_runs", "boundary_values",
           "deterministic_backward", "flash_attn_paged", "forward_kernel", "iso_backward", "normalize_boundaries",
           "num_splits_arg", "paged_fwd", "require_deterministic_backward", "round_up_headdim", "same_boundaries",
           "varlen_attention", "varlen_bwd", "varlen_fwd", "workspace_floats"]
