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
travel the reverse chain.

**Conv input gradient across a cut.** At CP=1 the input gradient of a row is ONE pass of the conv VJP over
the outputs that read it. The last ``h`` rows before a cut are read by outputs on both sides, so adding two
per-rank partial input gradients (each already rounded to the activation dtype) would not give CP=1's bits.
Instead, rank ``r`` sends back the output cotangents and the input rows of its first ``k = min(w - 1, rows of
the cut sequence it holds)`` outputs (the ones that read the incoming tail: the tail's last row is read by
``w - 1`` outputs past the cut, whatever ``h`` is), and rank ``r - 1`` recomputes the input gradient of its
last ``h`` rows with the same conv VJP over a window ``[its last rows | rank r's first k rows]`` that spans
the cut. Every
other row is read only by local outputs, so the local VJP already gives it CP=1's bits. The window VJP
also computes a weight gradient, which is dropped, so each output still counts once. Weight gradients
are sums over tokens and stay outside the bitwise contract. This exact form needs every link's tail to be
on the two neighbouring ranks: the lower rank holds the ``h`` tail rows, and the upper rank holds every
output that reads them (``min(w - 1, rows after the cut)`` rows of the sequence). That always holds
under CPR's 64-row cut alignment. A microbatch with a shorter piece, where a tail passes through a rank,
falls back to the cotangent hand-off. That fallback is correct to rounding, but not bitwise. The core is any *stateful* core ``(…, cu_seqlens, lengths, h0, want_last)
-> (o, h_last)``. A core may declare ``state_shape(q, v)`` (its wire state; default ``[HV, V, K]``),
``cut_alignment`` (cuts must fall at multiples of it inside a sequence; CPR: 64, its chunk) and
``takes_host_boundaries`` (it is handed the plan's host ``cu_seqlens_cpu``).
"""

from __future__ import annotations

from typing import Callable

import torch

from isoexec.ops.collectives.cp_contiguous import CpPlanError, require_plan, state_link
from isoexec.ops.collectives.cp_transport import forward_sends_enabled, received, recv_from_prev, send_to_next

#: The movement these wrappers perform (``collectives.cp_state``).
CP_STATE_IMPL = "contiguous_p2p_state_chain"


def _lazy(factory: Callable[[], object]) -> Callable[[], object]:
    state: dict = {}

    def get():
        if "t" not in state:
            state["t"] = factory()
        return state["t"]

    return get


def exact_links(plan, width: int) -> bool:
    """Whether every cut of this microbatch has its conv tail on the two neighbouring ranks: the lower rank holds
    the ``h = min(w - 1, rows before the cut)`` tail rows and the upper rank holds every output that reads them,
    ``min(w - 1, rows after the cut)`` rows. Computed from the global boundaries, so every rank agrees."""
    bounds, local = plan.bounds, plan.local
    for b in range(1, plan.cp):
        n = state_link(bounds, plan.cp, b)
        if n is None:
            continue
        cut = b * local
        h = min(width - 1, cut - bounds[n])
        if cut - max(bounds[n], cut - local) < h or _readers(plan, b) < min(width - 1, bounds[n + 1] - cut):
            return False
    return True


def _readers(plan, boundary_rank: int, width: int | None = None) -> int:
    """Rows of the cut sequence that the rank above ``boundary_rank``'s cut holds (capped at ``w - 1``)."""
    n = state_link(plan.bounds, plan.cp, boundary_rank)
    cut = boundary_rank * plan.local
    rows = min(plan.bounds[n + 1], cut + plan.local) - cut
    return rows if width is None else min(width - 1, rows)


def _last_piece_ext_start(plan, h_in: int) -> int:
    """Row, in ``[halo | local]`` coordinates, where the last local piece's rows start being available."""
    if len(plan.pieces) == 1 and h_in:
        return 0  # the only piece continues from the previous rank: the halo rows belong to it
    return plan.local_cu[-2] + h_in


class _CpConvExact(torch.autograd.Function):
    """The tail hand-off with a per-row exact input gradient (see the module docstring)."""

    @staticmethod
    def forward(ctx, x, w, conv, plan, transport, key, cu_seqlens):  # noqa: D102
        width, rows = int(w.shape[-1]), x.shape[0]
        h_in, h_out = plan.halo(width)
        if h_out and forward_sends_enabled():
            transport.send(x[rows - h_out:].detach(), plan.rank + 1)
        if h_in:
            halo = received(plan, key, lambda: transport.recv((h_in, *x.shape[1:]), x.dtype, x.device, plan.rank - 1))
            ext = torch.cat((halo, x.detach()), dim=0)
            cu = plan.halo_cu_tensor(width, x.device)
        else:
            ext, cu = x.detach(), cu_seqlens
        y = conv(ext, w.detach(), cu)
        ctx.save_for_backward(ext, w, cu)
        ctx.conv, ctx.plan, ctx.transport, ctx.halo, ctx.rows = conv, plan, transport, (h_in, h_out), rows
        return y[h_in:] if h_in else y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):  # noqa: D102
        ext, w, cu = ctx.saved_tensors
        plan, t, conv = ctx.plan, ctx.transport, ctx.conv
        (h_in, h_out), rows = ctx.halo, ctx.rows
        dy = dy.contiguous()
        width = int(w.shape[-1])
        if h_in:  # the outputs that read the incoming tail: their cotangents and input rows go back first
            k = _readers(plan, plan.rank, width)
            t.send(dy[:k].contiguous(), plan.rank - 1)
            t.send(ext[h_in:h_in + k].contiguous(), plan.rank - 1)
        dy_ext = torch.cat((dy.new_zeros((h_in, *dy.shape[1:])), dy), dim=0) if h_in else dy
        want_w = ctx.needs_input_grad[1]
        with torch.enable_grad():
            e = ext.detach().requires_grad_(True)
            wv = w.detach().requires_grad_(want_w)
            y = conv(e, wv, cu)
            got = torch.autograd.grad(y, [e, wv] if want_w else [e], dy_ext)
        dx = got[0][h_in:] if h_in else got[0]
        dw = got[1] if want_w else None
        if h_out:
            k = _readers(plan, plan.rank + 1, width)
            dy_next = t.recv((k, *dy.shape[1:]), dy.dtype, dy.device, plan.rank + 1)
            x_next = t.recv((k, *ext.shape[1:]), ext.dtype, ext.device, plan.rank + 1)
            end = rows + h_in
            start = max(_last_piece_ext_start(plan, h_in), end - h_out - (width - 1))
            win_cu = torch.tensor([0, end - start + k], dtype=cu.dtype, device=cu.device)
            with torch.enable_grad():
                win = torch.cat((ext[start:end], x_next), dim=0).detach().requires_grad_(True)
                yw = conv(win, w.detach(), win_cu)
                (dwin,) = torch.autograd.grad(yw, [win], torch.cat((dy_ext[start:end], dy_next), dim=0))
            dx = dx.clone()
            dx[rows - h_out:] = dwin[end - h_out - start:end - start]
        return dx, dw, None, None, None, None, None


def make_cp_conv(conv: Callable[..., torch.Tensor], *, transport_factory: Callable[[], object], cp: int, rank: int,
                 site: str) -> Callable[..., torch.Tensor]:
    """Wrap a packed causal convolution ``conv(x [T, C], w [C, 1, W], cu_seqlens)`` with the tail hand-off."""
    transport = _lazy(transport_factory)
    key = (site, "conv_tail")

    def cp_conv(x, w, cu_seqlens):
        plan = require_plan(cu_seqlens, cp=cp, rank=rank, site=site)
        t = transport()
        if torch.is_grad_enabled() and (x.requires_grad or w.requires_grad) and exact_links(plan, int(w.shape[-1])):
            return _CpConvExact.apply(x, w, conv, plan, t, key, cu_seqlens)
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


__all__ = ["CP_STATE_IMPL", "exact_links", "make_cp_conv", "make_cp_gdn_core", "native_stateful_core", "require_aligned_cuts"]
