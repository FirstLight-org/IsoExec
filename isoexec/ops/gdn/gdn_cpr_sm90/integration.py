"""Deterministic CPR forward with FLA's chunked backward and fused Q/K gradient reduction.

Backward recomputes chunk states by default; ``save_states=True`` retains them instead.
The scalar reverse gate scan uses the backend's explicit native recipe. Other
FLA stages retain their native implementations; complete backward numerical
qualification is separate from the shared deterministic forward recipe.
"""

from __future__ import annotations

from typing import Any, cast

import torch

from isoexec.ops.gdn.gdn_cpr_sm90 import fla_backward, ops

#: The implementation identity selected for this family's trainer and engine core.
IMPL = "cuda_cpr_v1"
_OWNED = ("gdn.l2norm", "gdn.gating")


_CHUNKS: dict = {}


def chunk_indices(cu: torch.Tensor, cu_seqlens_cpu: torch.Tensor | None, chunk: int = 64) -> torch.Tensor:
    """FLA's ``prepare_chunk_indices`` (int64 [chunks, 2]: sequence, chunk within it) on ``cu``'s device.

    From the host boundaries (the trainer builds them once per micro-batch) the pairs are computed on the
    host and uploaded from pinned memory without a stream synchronization; every GDN layer of the
    micro-batch (forward recompute and backward alike) then reuses the one upload, keyed by the host
    tensor. Without host boundaries FLA's own derivation runs, which reads the lengths back (a sync).
    """
    if cu_seqlens_cpu is None:
        return fla_backward.load().prepare_chunk_indices(cu, chunk, cu_seqlens_cpu=cu.cpu())
    key = (id(cu_seqlens_cpu), cu_seqlens_cpu._version, chunk, cu.device)
    hit = _CHUNKS.get(key)
    if hit is not None and hit[0]() is cu_seqlens_cpu:
        return hit[1]
    import weakref

    import numpy as np

    host = cu_seqlens_cpu.numpy().astype(np.int64)
    counts = (np.diff(host) + chunk - 1) // chunk
    seq = np.repeat(np.arange(counts.size, dtype=np.int64), counts)
    within = np.arange(seq.size, dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
    pinned = torch.from_numpy(np.stack([seq, within], 1)).pin_memory()
    out = pinned.to(cu.device, non_blocking=True)
    _CHUNKS.clear()   # one micro-batch at a time; the pinned source lives as long as its upload is cached
    _CHUNKS[key] = (weakref.ref(cu_seqlens_cpu), out, pinned)
    return out


def _fla_inputs(saved, a, b, A_log, dt_bias, cu_seqlens, cu_seqlens_cpu, chunks=None):
    """The FLA-layout operands both FLA passes read: (F, cu, qn, kn, v, A, a4, b4, A_log, dt_bias, beta, chunks, g)."""
    F = fla_backward.load()
    C = 64
    cu = cu_seqlens.to(torch.int64)
    qn, kn, v, A = (saved[n].unsqueeze(0) for n in ("qn", "kn", "v", "A"))
    a4, b4 = (t.unsqueeze(0).contiguous() for t in (a, b))
    A_log, dt_bias = A_log.float().contiguous(), dt_bias.float().contiguous()
    beta = F.fused_beta_sigmoid(b4, scale=1.0)
    if chunks is None:
        chunks = chunk_indices(cu, cu_seqlens_cpu, C)
    g = F.gdn_gate_chunk_cumsum(g=a4, A_log=A_log, chunk_size=C, scale=F.RCP_LN2, dt_bias=dt_bias, cu_seqlens=cu,
                                chunk_indices=chunks)
    return F, cu, qn, kn, v, A, a4, b4, A_log, dt_bias, beta, chunks, g


def _fla_grads(saved, a, b, A_log, dt_bias, cu_seqlens, do, cu_seqlens_cpu=None, h0=None, dht=None):
    """d(q, k, v, a, b, A_log, dt_bias): FLA's ``chunk_gated_delta_rule_bwd`` kernels on the forward's saved
    intermediates (``ops.trainer_forward``), then the group sums + l2norm, gate and beta-sigmoid backward.

    ``h0`` / ``dht`` (fp32 ``[N, HV, V, K]``, FLA's value-first state layout) are the per-sequence initial chunk
    state and final-state cotangent of the context-parallel hand-off (:func:`gdn_core_stateful`); with ``h0``
    the initial state's gradient comes back as an eighth value (else ``None``)."""
    C, scale = 64, ops.SCALE
    F, cu, qn, kn, v, A, a4, b4, A_log, dt_bias, beta, chunks, g = _fla_inputs(saved, a, b, A_log, dt_bias, cu_seqlens,
                                                                              cu_seqlens_cpu)
    do4 = do.unsqueeze(0).contiguous()
    if saved["h"].numel():
        if h0 is not None:
            raise ValueError("gdn_cpr_sm90: the state hand-off backward recomputes the chunk states (lean saves)")
        w, v_new = (saved[n].unsqueeze(0) for n in ("w", "v_new"))
        h = saved["h"][:len(chunks)].unsqueeze(0)
    else:   # lean saves: FLA's own recompute of w, u and the chunk states
        w, u = F.recompute_w_u_fwd(k=kn, v=v, beta=beta, A=A, g=g, cu_seqlens=cu, chunk_indices=chunks)
        h, v_new, _ = F.chunk_gated_delta_rule_fwd_h(k=kn, w=w, u=u, g=g, initial_state=h0, output_final_state=False,
                                                     cu_seqlens=cu, chunk_indices=chunks, state_v_first=True,
                                                     chunk_size=C)
    dv = F.chunk_bwd_dv_local(q=qn, k=kn, g=g, do=do4, scale=scale, cu_seqlens=cu, chunk_indices=chunks, chunk_size=C)
    dh, dh0, dv = F.chunk_gated_delta_rule_bwd_dhu(q=qn, k=kn, w=w, g=g, h0=h0, dht=dht, do=do4, dv=dv, scale=scale,
                                                   cu_seqlens=cu, chunk_indices=chunks, state_v_first=True,
                                                   chunk_size=C)
    dq_hv, dk_hv, dw, dg = fla_backward.dqkwg(F, qn, kn, v_new, w, g, h, dv, do4, dh, scale, cu, chunks)
    dk2_hv, dv, db, dg2 = fla_backward.wy_bwd(F, kn, v, beta, A, dw, dv, g, cu, chunks)
    dg.add_(dg2)
    dg = fla_backward.reverse_cumsum(F, dg, cu, chunks)
    dg, dA_log, ddt_bias = F.gdn_gate_bwd(g=a4, A_log=A_log, dt_bias=dt_bias, dyg=dg)
    # group sums over each key head's value heads and the l2norm backward, one pass (csrc/backward.cu)
    dq, dk = cast(Any, ops.extension()).bwd_qk_finish(dq_hv[0], dk_hv[0], dk2_hv[0], saved["qn"], saved["kn"], saved["q_rstd"],
                                           saved["k_rstd"])
    db = F.fused_beta_sigmoid_bwd(b4, db, scale=1.0)
    if h0 is not None:
        return dq, dk, dv[0], dg[0], db[0], dA_log, ddt_bias, dh0
    return dq, dk, dv[0], dg[0], db[0], dA_log, ddt_bias


class _Core(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, a, b, A_log, dt_bias, cu_seqlens, save_states, cu_seqlens_cpu):
        with torch.no_grad():
            o, saved = ops.trainer_forward(q, k, v, a, b, A_log, dt_bias, cu_seqlens, save_states=save_states,
                                           cu_seqlens_cpu=cu_seqlens_cpu)
        ctx.cu_seqlens_cpu = cu_seqlens_cpu
        ctx.names = tuple(saved)
        ctx.save_for_backward(a, b, A_log, dt_bias, cu_seqlens, *saved.values())
        ctx.dtypes = tuple(t.dtype for t in (q, k, v, a, b, A_log, dt_bias))
        return o

    @staticmethod
    @cast(Any, torch.autograd.function.once_differentiable)
    def backward(ctx: Any, *grad_outputs: torch.Tensor):
        (do,) = grad_outputs
        a, b, A_log, dt_bias, cu_seqlens, *rest = ctx.saved_tensors
        g = _fla_grads(dict(zip(ctx.names, rest)), a, b, A_log, dt_bias, cu_seqlens, do.to(torch.bfloat16),
                       ctx.cu_seqlens_cpu)
        return (*[gr.to(dt) for gr, dt in zip(g, ctx.dtypes)], None, None, None)


def gdn_cpr_sm90_core(q, k, v, a, b, A_log, dt_bias, cu_seqlens, *, max_seqlen=None, save_states=False,
                       cu_seqlens_cpu=None):
    """Trainer forward (packed varlen, zero initial state) with gradients. Returns [T, hv, 128] bf16.

    ``max_seqlen`` is accepted for caller compatibility and is not needed. By default, backward
    recomputes w, u, chunk states and deltas; ``save_states=True`` retains w, h and v_new instead.
    ``cu_seqlens_cpu`` carries the trainer's once-per-batch host boundaries through forward and
    backward, enabling measured prefill plans without a per-layer device-to-host copy.
    """
    del max_seqlen
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (q, k, v, a, b, A_log, dt_bias)):
        return _Core.apply(q, k, v, a, b, A_log, dt_bias, cu_seqlens, save_states, cu_seqlens_cpu)
    with torch.no_grad():
        return ops.prefill(q, k, v, a, b, A_log, dt_bias, cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu)


# ------------------------------------------------------------------------------------------------------------------
# Context-parallel state hand-off (ops/gdn/cp.py, runtimes/context_parallel.py)
# ------------------------------------------------------------------------------------------------------------------

#: Every shard cut of a sequence must sit at an in-sequence offset that is a multiple of this (the chunk): the
#: rank then runs exactly the chunks the CP=1 call runs, its first chunk continuing the CP=1 chain.
CP_CUT_ALIGNMENT = ops.C


def _host_cu(lengths) -> torch.Tensor:
    import itertools

    return torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32)


def _h2d(host: torch.Tensor, device) -> torch.Tensor:
    """A small host tensor on ``device`` with no host sync: pinned, then a non-blocking copy (a non-blocking copy
    from pageable memory may block the host; the caching host allocator keeps the pinned block until the copy ran)."""
    return host.pin_memory().to(device, non_blocking=True)


def _fla_final_state(saved, a, b, A_log, dt_bias, lengths, h0_fla):
    """FLA's fp32 chunk state after the last local sequence (``[HV, V, K]``), from its own recompute of w, u and the
    chunk recurrence -- exactly what ``_fla_grads``' lean recompute computes when that sequence continues into the
    next rank, so the receiving rank's backward starts its chunk chain where the CP=1 backward's chain is.

    Only the last sequence's rows are read: it starts at a chunk boundary (a sequence start or this rank's first
    row), and every FLA kernel here is a function of one (chunk, head) and its predecessors in the sequence."""
    start, n = sum(lengths[:-1]), len(lengths)
    rows = slice(start, None)
    part = {name: saved[name][rows] for name in ("qn", "kn", "v", "A")}
    count = -(-lengths[-1] // 64)
    # one sequence: FLA's (sequence, chunk) pairs are (0, i); built here so the per-micro-batch cache of
    # ``chunk_indices`` (the backward's) is left alone
    pairs = torch.stack((torch.zeros(count, dtype=torch.int64, device="cpu"),
                         torch.arange(count, dtype=torch.int64, device="cpu")), 1)
    cu = _h2d(torch.tensor([0, lengths[-1]], dtype=torch.int32), a.device)
    F, cu, _, kn, v, A, _, _, _, _, beta, chunks, g = _fla_inputs(part, a[rows], b[rows], A_log, dt_bias, cu, None,
                                                                  _h2d(pairs, a.device))
    w, u = F.recompute_w_u_fwd(k=kn, v=v, beta=beta, A=A, g=g, cu_seqlens=cu, chunk_indices=chunks)
    initial = h0_fla.unsqueeze(0) if (h0_fla is not None and n == 1) else None
    _, _, ht = F.chunk_gated_delta_rule_fwd_h(k=kn, w=w, u=u, g=g, initial_state=initial, output_final_state=True,
                                              cu_seqlens=cu, chunk_indices=chunks, state_v_first=True, chunk_size=64)
    return ht[0]


class _StatefulCore(torch.autograd.Function):
    """The CPR trainer core with a hand-off state ``[2, HV, V, K]`` fp32 (value-major, both halves):

    * ``[0]`` the CPR boundary state S (what ``CprState`` stores): the forward kernel's chunk chain;
    * ``[1]`` FLA's fp32 chunk state: the lean backward's recomputed chunk chain (``_fla_grads``).

    The two chains are different arithmetic for one recurrence, and each is carried at the chunk boundary where the
    cut sits, so each rank continues both exactly where the CP=1 calls are. The backward is FLA's chunk VJP, which
    differentiates the FLA chain: the cotangent of half ``[1]`` is its initial-state gradient, half ``[0]`` gets
    zeros and its incoming cotangent is never read."""

    @staticmethod
    def forward(ctx, q, k, v, a, b, A_log, dt_bias, h0, cu_seqlens, lengths, want_last, cu_seqlens_cpu):
        n, hv = len(lengths), v.size(1)
        with torch.no_grad():
            pool = slot_in = slot_out = None
            if h0 is not None or want_last:
                pool = ops.CprState.allocate(2, hv, v.device)
                into = [-1] * n
                into[0] = 0 if h0 is not None else -1
                outof = [-1] * n
                outof[-1] = 1 if want_last else -1
                slot_in = _h2d(torch.tensor(into, dtype=torch.int32), v.device)
                slot_out = _h2d(torch.tensor(outof, dtype=torch.int32), v.device)
                if h0 is not None:
                    pool.load_initial(torch.zeros(1, dtype=torch.int32, device=v.device), h0[0].unsqueeze(0))
            o, saved = ops.trainer_forward(q, k, v, a, b, A_log, dt_bias, cu_seqlens, save_states=False,
                                           cu_seqlens_cpu=cu_seqlens_cpu, state=pool, slot_in=slot_in,
                                           slot_out=slot_out)
            h0_fla = None if h0 is None else h0[1].contiguous()
            h_last = o.new_zeros(0, dtype=torch.float32)
            if want_last:
                h_last = torch.stack((pool.S[1], _fla_final_state(saved, a, b, A_log, dt_bias, lengths, h0_fla)))
        ctx.cu_seqlens_cpu, ctx.n, ctx.want_last, ctx.has_h0 = cu_seqlens_cpu, n, want_last, h0 is not None
        ctx.names = tuple(saved)
        ctx.save_for_backward(a, b, A_log, dt_bias, cu_seqlens, *(() if h0_fla is None else (h0_fla,)),
                              *saved.values())
        ctx.dtypes = tuple(t.dtype for t in (q, k, v, a, b, A_log, dt_bias))
        return o, h_last

    @staticmethod
    @cast(Any, torch.autograd.function.once_differentiable)
    def backward(ctx: Any, do, dht):
        a, b, A_log, dt_bias, cu_seqlens, *rest = ctx.saved_tensors
        h0_fla = rest.pop(0) if ctx.has_h0 else None
        saved = dict(zip(ctx.names, rest))
        hv, vd, kd = saved["v"].size(1), saved["v"].size(2), saved["qn"].size(2)
        state = lambda: torch.zeros(ctx.n, hv, vd, kd, dtype=torch.float32, device=a.device)  # noqa: E731
        h0 = None
        if h0_fla is not None:
            h0 = state()
            h0[0].copy_(h0_fla)
        last = None
        if ctx.want_last:
            last = state()
            if dht is not None:
                last[-1].copy_(dht[1])
        if do is None:
            do = torch.zeros(saved["v"].shape, dtype=torch.bfloat16, device=a.device)
        g = _fla_grads(saved, a, b, A_log, dt_bias, cu_seqlens, do.to(torch.bfloat16), ctx.cu_seqlens_cpu, h0=h0,
                       dht=last)
        dh0 = None
        if ctx.has_h0:
            dh0 = torch.zeros(2, hv, vd, kd, dtype=torch.float32, device=a.device)
            dh0[1].copy_(g[7][0])
        return (*[gr.to(dt) for gr, dt in zip(g[:7], ctx.dtypes)], dh0, None, None, None, None)


def gdn_cpr_sm90_stateful(q, k, v, a, b, A_log, dt_bias, *, cu_seqlens, lengths, h0=None, want_last=False,
                          cu_seqlens_cpu=None):
    """``(o [T, hv, 128] bf16, h_last [2, hv, 128, 128] fp32 | None)``: :func:`gdn_cpr_sm90_core` whose first
    sequence starts from the hand-off state ``h0`` and, with ``want_last``, whose last sequence's final state comes
    back (layout: :class:`_StatefulCore`). ``lengths`` are the host lengths of ``cu_seqlens``; every sequence
    that receives or hands off a state must be cut at a chunk boundary (:data:`CP_CUT_ALIGNMENT`, checked by
    ``ops/gdn/cp.make_cp_gdn_core`` against the plan; the kernel traps on a mid-chunk record)."""
    lengths = tuple(int(x) for x in lengths)
    if h0 is not None and (h0.dtype != torch.float32 or tuple(h0.shape) != (2, v.size(1), v.size(2), q.size(2))):
        raise ValueError(f"gdn_cpr_sm90 state hand-off: h0 must be fp32 {(2, v.size(1), v.size(2), q.size(2))}, got "
                         f"{tuple(h0.shape)} {h0.dtype}")
    if cu_seqlens_cpu is None:
        cu_seqlens_cpu = _host_cu(lengths)
    o, h_last = _StatefulCore.apply(q, k, v, a, b, A_log, dt_bias, h0, cu_seqlens, lengths, bool(want_last),
                                    cu_seqlens_cpu)
    return o, (h_last if want_last else None)


#: The hand-off contract ``ops/gdn/cp.make_cp_gdn_core`` reads: state shape, cut alignment, host boundaries.
gdn_cpr_sm90_stateful.state_shape = lambda q, v: (2, v.shape[-2], v.shape[-1], q.shape[-1])
gdn_cpr_sm90_stateful.cut_alignment = CP_CUT_ALIGNMENT
gdn_cpr_sm90_stateful.takes_host_boundaries = True


def gdn_core_stateful():
    """The context-parallel (state hand-off) form of this core (``ops/gdn/cp.py``): rank r's first sequence
    continues from the CPR and FLA chunk states rank r-1 ended with, at a chunk-aligned cut."""
    return gdn_cpr_sm90_stateful
