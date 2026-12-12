"""Contiguous context parallelism for the GDN mixer: conv-tail and recurrent-state hand-off.

Rank ``r``'s first local piece continues a sequence from rank ``r - 1`` whenever the shard boundary
cuts a sequence (:class:`~isoexec.ops.collectives.cp_contiguous.ContiguousPlan`). Two values cross
that link, and each makes rank ``r`` compute exactly what a CP=1 forward computes for its rows:

* **conv tail** -- the last ``min(w - 1, rows before the boundary)`` pre-conv rows of the sequence.
  Rank ``r`` prepends them to its first piece and drops their outputs, so every output row reads the
  same taps with the same sequence-start masking.
* **recurrent state** -- the fp32 state ``[HV, V, K]`` after the sequence's last token on rank
  ``r - 1``, loaded as the initial state of rank ``r``'s first piece (``gdn_native_stateful``).

The tail is sent as soon as the in-projection exists and the state as soon as the core finishes, so
rank ``r`` runs layer ``L`` while rank ``r - 1`` runs ``L + 1``. In the backward the cotangents of both
travel the reverse chain. The core is any *stateful* core ``(…, cu_seqlens, lengths, h0, want_last)
-> (o, h_last)``. A core may declare ``state_shape(q, v)`` (its wire state; default ``[HV, V, K]``),
``cut_alignment`` (cuts must fall at multiples of it inside a sequence; CPR: 64, its chunk) and
``takes_host_boundaries`` (it is handed the plan's host ``cu_seqlens_cpu``).
"""

from __future__ import annotations

from typing import Callable

import torch

from isoexec.ops.collectives.cp_contiguous import CpPlanError, require_plan
from isoexec.ops.collectives.cp_transport import recv_from_prev, send_to_next

#: The movement these wrappers perform (``collectives.cp_state``).
CP_STATE_IMPL = "contiguous_p2p_state_chain"


def _lazy(factory: Callable[[], object]) -> Callable[[], object]:
    state: dict = {}

    def get():
        if "t" not in state:
            state["t"] = factory()
        return state["t"]

    return get


def make_cp_conv(conv: Callable[..., torch.Tensor], *, transport_factory: Callable[[], object], cp: int, rank: int,
                 site: str) -> Callable[..., torch.Tensor]:
    """Wrap a packed causal convolution ``conv(x [T, C], w [C, 1, W], cu_seqlens)`` with the tail hand-off."""
    transport = _lazy(transport_factory)
    key = (site, "conv_tail")

    def cp_conv(x, w, cu_seqlens):
        plan = require_plan(cu_seqlens, cp=cp, rank=rank, site=site)
        t = transport()
        h_in, h_out = plan.halo(int(w.shape[-1]))
        rows = x.shape[0]
        if h_out and h_out <= rows:  # the outgoing tail is local: send before waiting on anything
            x = send_to_next(x, x[rows - h_out:], plan, t)
        if h_in:
            halo = recv_from_prev(x, (h_in, *x.shape[1:]), x.dtype, plan, t, key)
            ext = torch.cat((halo, x), dim=0)
            cu = plan.halo_cu_tensor(int(w.shape[-1]), x.device)
        else:
            ext, cu = x, cu_seqlens
        if h_out > rows:  # this rank's rows are fewer than the tail: it passes part of its halo on
            ext = send_to_next(ext, ext[ext.shape[0] - h_out:], plan, t)
        y = conv(ext, w, cu)
        return y[h_in:] if h_in else y

    return cp_conv


def make_cp_gdn_core(stateful: Callable[..., tuple], *, transport_factory: Callable[[], object], cp: int, rank: int,
                     site: str) -> Callable[..., torch.Tensor]:
    """Wrap a stateful core into the ``gdn.core`` signature ``core(q, k, v, a, b, A_log, dt_bias, cu_seqlens)``."""
    transport = _lazy(transport_factory)
    key = (site, "state")

    state_shape = getattr(stateful, "state_shape", None) or (lambda q, v: (v.shape[-2], v.shape[-1], q.shape[-1]))
    align = int(getattr(stateful, "cut_alignment", 1))
    host = bool(getattr(stateful, "takes_host_boundaries", False))

    def cp_core(q, k, v, a, b, A_log, dt_bias, cu_seqlens, *, cu_seqlens_cpu=None, **unused):
        del cu_seqlens_cpu, unused  # the plan holds the host boundaries
        plan = require_plan(cu_seqlens, cp=cp, rank=rank, site=site)
        if align > 1:
            require_aligned_cuts(plan, align, site=site)
        t = transport()
        h0 = None
        if plan.recv_prev:
            h0 = recv_from_prev(v, state_shape(q, v), torch.float32, plan, t, key)
        lengths = [b_ - a_ for a_, b_ in zip(plan.local_cu, plan.local_cu[1:])]
        extra = {"cu_seqlens_cpu": plan.device_tensors(v.device)["local_cu_cpu"]} if host else {}
        o, h_last = stateful(q, k, v, a, b, A_log, dt_bias, cu_seqlens=cu_seqlens, lengths=lengths, h0=h0,
                             want_last=plan.send_next, **extra)
        if plan.send_next:
            o = send_to_next(o, h_last, plan, t)
        return o

    return cp_core


def require_aligned_cuts(plan, align: int, *, site: str) -> None:
    """Refuse a plan whose shard cuts do not fall at in-sequence offsets that are multiples of ``align``.

    A chunked core (CPR: chunks of 64 tokens anchored at each sequence's first token) continues a sequence
    exactly only from a chunk boundary: a mid-chunk cut would make this rank's chunks differ from the CP=1
    call's. The host guarantees aligned cuts by padding (``cp_cut_alignment``; verl's ``contiguous_thd``)."""
    bad = []
    if plan.recv_prev and plan.pieces[0].offset % align:
        bad.append(f"rank {plan.rank} starts at in-sequence offset {plan.pieces[0].offset}")
    if plan.send_next:
        last = plan.pieces[-1]
        if (last.offset + last.length) % align:
            bad.append(f"rank {plan.rank} hands off at in-sequence offset {last.offset + last.length}")
    if bad:
        raise CpPlanError(
            f"{site}: the GDN core continues a sequence across context-parallel ranks only at a multiple of {align} "
            f"tokens (its chunk), but {'; '.join(bad)}. Pad every packed sequence to a multiple of "
            f"lcm(tp*cp, {align}) and the stream to a multiple of cp*{align} (cp_cut_alignment, "
            "integrations/verl/thd.contiguous_thd(cut_align=...)), or use ISOEXEC_GDN_KERNEL=recurrent, whose "
            "token-level hand-off takes any cut"
        )


def native_stateful_core() -> Callable[..., tuple]:
    """The production stateful core of the native recurrent composition."""
    from isoexec.ops.gdn.shared.gdn_native_stateful import gdn_native_stateful

    return gdn_native_stateful


__all__ = ["CP_STATE_IMPL", "make_cp_conv", "make_cp_gdn_core", "native_stateful_core", "require_aligned_cuts"]
