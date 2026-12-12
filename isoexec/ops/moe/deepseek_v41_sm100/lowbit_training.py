"""Trainer form of the V4.1 low-bit MoE (``mega_lowbit``): the forward is the rollout's kernel, the backward the BF16
recipe's straight-through backward at ``W_deq`` (exact decode of the forward's codes; masters are gradient sinks)."""
from __future__ import annotations

import functools

import torch

from isoexec.ops.moe import ep_fixed_order as epf

from . import mega_lowbit as ml
from . import rows as cs
from .ep_lowbit import FixedOrder, route_rows
from .mega import chunks
from .spec import ROUTING

RECIPE = "deepseek_v41_moe_lowbit_ste_v1"
#: router_sm100's weight rule; the rollout's selection (``mega.route_select``) must use the same one.
RENORM = "native"


def _router():
    from isoexec.ops.moe.router_sm100 import ops as router
    return router


def route(x, router_w, bias, *, top_k, routed_scale, renorm=RENORM):
    """router_sm100's fused selection ``(ids, weights, logits)``, shared id E last (the backward reselects)."""
    with torch.no_grad():
        return _router().route_fused(x.contiguous(), router_w, routing=ROUTING, top_k=top_k, expert_bias=bias,
                                     routed_scale=routed_scale, num_shared=1, return_logits=True, renorm=renorm)


def fi_decode(x):
    """``q_fi(x)`` decoded to BF16 (exact): the values the forward's FC1 multiplied (FlashInfer ``mxfp8_quantize``)."""
    from isoexec.ops.mm.deepseek_fp8_sm100 import ops as dense
    M, K = x.shape
    if M == 0:
        return x.clone()
    codes, packed = dense.quantize(x.contiguous(), "fi")
    s = torch.exp2(dense.scale_bytes(packed, K).float() - 127.0)              # UE8M0 [M, K / 32]: exact powers of two
    return (codes.view(M, K // 32, 32).float() * s.unsqueeze(-1)).view(M, K).to(torch.bfloat16)


def decode(weight, scale):
    """``W_deq`` of one release projection (E4M3 or packed E2M1 with UE8M0 scales) as BF16, exact."""
    from isoexec.core.checkpoint_quant import decode_checkpoint_weight
    storage = "deepseek_fp8" if weight.dtype == torch.float8_e4m3fn else "deepseek_fp4"
    return decode_checkpoint_weight(weight, scale.view(torch.float8_e8m0fnu), storage).to(torch.bfloat16)


DECODE_EXPERTS = 8          #: packed E2M1 experts decoded per batch (bounds the index and value temporaries)


@functools.lru_cache(maxsize=None)
def _e2m1_pairs(device):
    """Each code byte's two E2M1 values (low nibble first) in BF16, ``[256, 2]``, once per device."""
    from isoexec.core.checkpoint_quant import _FP4_MAGNITUDES
    values = torch.tensor((*_FP4_MAGNITUDES, *(-v for v in _FP4_MAGNITUDES)), dtype=torch.float32)
    byte = torch.arange(256)
    return torch.stack((values[byte & 15], values[byte >> 4]), dim=-1).to(torch.bfloat16).to(device)


def _derived(entry) -> bool:
    from isoexec.ops.quant.deepseek_v41_native.derive import Derived
    return isinstance(entry, Derived)


def _decode_into(out, pairs):
    """``out[i] = decode(*pairs[i])`` in place; packed E2M1 in one batch (E2M1 x a power of two is exact)."""
    if _derived(pairs[0]):
        from isoexec.ops.quant.deepseek_v41_native.derive import derive_many
        derive_many(pairs, list(out), values=True)
        return
    if pairs[0][0].dtype not in (torch.int8, torch.uint8):
        for o, (w, s) in zip(out, pairs):
            o.copy_(decode(w, s))
        return
    n, N, K = out.shape
    w = torch.stack([w.view(torch.uint8) for w, _ in pairs])                                    # [n, N, K / 2]
    s = torch.stack([s.view(torch.uint8) for _, s in pairs]).view(torch.float8_e8m0fnu)          # [n, N, K / 32]
    values = _e2m1_pairs(w.device)[w.int()].view(n, N, K // 32, 32)
    torch.mul(values, s.float().to(torch.bfloat16).unsqueeze(-1), out=out.view(n, N, K // 32, 32))


def decoded_experts(codes):
    """``(gate_up [G, 2I, H], down [G, H, I])`` bf16 ``W_deq`` of ``codes``, ``DECODE_EXPERTS`` at a time."""
    def kind(e):
        return ("derived", e[0].kind, e[0].native) if _derived(e[0]) else e[0][0].dtype

    G, spans, lo = len(codes), [], 0
    for g in range(1, G + 1):
        if g == G or g - lo == DECODE_EXPERTS or kind(codes[g]) != kind(codes[lo]):
            spans.append((lo, g))
            lo = g
    if _derived(codes[0][0]):
        (I, H), device = codes[0][0].master.shape, codes[0][0].master.device
    else:
        w1 = codes[0][0][0]
        I, H = w1.shape[0], w1.shape[1] * (2 if w1.dtype in (torch.int8, torch.uint8) else 1)
        device = w1.device
    gu = torch.empty((G, 2 * I, H), dtype=torch.bfloat16, device=device)
    dn = torch.empty((G, H, I), dtype=torch.bfloat16, device=device)
    for lo, hi in spans:
        _decode_into(gu[lo:hi, :I], [e[0] for e in codes[lo:hi]])
        _decode_into(gu[lo:hi, I:], [e[1] for e in codes[lo:hi]])
        _decode_into(dn[lo:hi], [e[2] for e in codes[lo:hi]])
    return gu, dn


def _save(ctx, x, router_w, bias, gu, dn, codes):
    """Save rows, router and codes, not the masters (only their geometry is read); derived operands are kept as is."""
    ctx.save_for_backward(x, router_w, bias, *(t for expert in codes for pair in expert if not _derived(pair)
                                                for t in pair))
    ctx.derived = [tuple(pair if _derived(pair) else None for pair in expert) for expert in codes]
    ctx.masters = (gu.shape, gu.dtype, dn.shape, dn.dtype)


def _saved(ctx):
    x, router_w, bias, *flat = ctx.saved_tensors
    held, codes = iter(flat), []
    for expert in ctx.derived:
        codes.append(tuple(pair if pair is not None else (next(held), next(held)) for pair in expert))
    ctx.derived = None
    return x, router_w, bias, codes


def _zero_grads(ctx, device):
    gs, gd, ds, dd = ctx.masters
    return torch.zeros(gs, dtype=gd, device=device), torch.zeros(ds, dtype=dd, device=device)


def pieces(n: int, parts: int) -> list[tuple[int, int]]:
    """``n`` rows in exactly ``parts`` consecutive ranges, as ``Tensor.tensor_split``."""
    if parts < 1:
        raise ValueError(f"parts must be >= 1, got {parts}")
    q, r = divmod(n, parts)
    out, lo = [], 0
    for i in range(parts):
        hi = lo + q + (i < r)
        out.append((lo, hi))
        lo = hi
    return out


def experts_with_outputs(ws, x, ids, weights, packed, *, limit, width=None, parts=1):
    """``(y, y_e [k, n, H])``: ``mega_lowbit.experts`` plus each routed slot's unweighted BF16 output; ``parts``: as
    that many row pieces, the same calls on every EP rank and the same bits per row."""
    n, H, k = x.size(0), ws.hidden, ws.top_k
    width = n if width is None else int(width)
    y = torch.empty((n, H), dtype=torch.bfloat16, device=x.device)
    ye = torch.empty((k, n, H), dtype=torch.bfloat16, device=x.device)
    per_piece = -(-width // parts)
    for lo, hi in pieces(n, parts):
        if parts > 1 and lo == hi and ws.world == 1:
            continue
        start = lo
        for per in chunks(per_piece, ws.cap):
            take = max(0, min(hi, start + per) - start)
            sl = slice(start, start + take)
            out = ml.experts(ws, x[sl], ids[sl], weights[sl], packed, limit=limit, width=per)
            if take:
                y[sl].copy_(out[:take])
                ye[:, sl].copy_(ml.expert_outputs(ws, take)[:k])
            start += per
    return y, ye


def weight_grads(dy, ye):
    """``dp[t, s] = <g[t], y_e[s, t]>``: one ascending K chain per output, batch-independent."""
    T, k = dy.size(0), ye.size(0)
    if T == 0:
        return torch.empty((0, k), dtype=torch.float32, device=dy.device)
    return cs._general().bmm(dy.unsqueeze(1), ye.permute(1, 2, 0), out_dtype=torch.float32).view(T, k)


def expert_grad(dY, gp):
    """``dE = bf16(w g)``: each route's expert-output gradient (the weight applies after FC2), one rounding."""
    return torch.mul(dY.float(), gp.view(-1, 1)).to(torch.bfloat16)


def expert_backward(x_rows, dE, gu, dn, offsets, limit):
    """Straight-through expert backward on grouped pre-quantization BF16 rows at ``W_deq``."""
    G = gu.size(0)
    proj = cs.dgrad(fi_decode(x_rows), gu.transpose(1, 2), offsets)          # FC1 recompute, FP32 [R, 2I]
    ones = torch.ones(dE.size(0), dtype=torch.float32, device=dE.device)
    dgu, h, _ = cs.act_backward_weighted(cs.dgrad(dE, dn, offsets), proj, ones, limit)
    del proj
    d_dn = cs.wgrad_into(dE, h, offsets, G, dn.dtype)
    d_gu = cs.wgrad_into(dgu, x_rows, offsets, G, gu.dtype)
    return cs.dgrad(dgu, gu, offsets), d_gu, d_dn


def _check(x, gate_up, down, packed, ws, codes, transports=(ml.Workspace,)):
    from .ops import check
    check(x, gate_up, down)
    if not isinstance(packed, ml.Packed) or not isinstance(ws, transports):
        raise TypeError("the low-bit MoE trainer takes mega_lowbit.Packed operands and a mega_lowbit.Workspace "
                        "(EP > 1: or an ep_lowbit.FixedOrder)")
    if len(codes) != gate_up.size(0) or any(len(e) != 3 or any(not _derived(p) and len(p) != 2 for p in e)
                                            for e in codes):
        raise ValueError("codes: per expert of the masters, ((w1, s1), (w3, s3), (w2, s2)) or derived operands, "
                         "shared last")


class _LowbitTrain(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, router_w, bias, gate_up, down, cfg):
        packed, ws, top_k, routed_scale, limit, renorm, codes, parts = cfg
        T, H = x.shape
        with torch.no_grad():
            x = x.contiguous()
            if T:
                ids, w, logits = route(x, router_w, bias, top_k=top_k, routed_scale=routed_scale, renorm=renorm)
                y, ye = experts_with_outputs(ws, x, ids, w, packed, limit=limit, parts=parts)
            else:
                ids = w = logits = ye = None
                y = x.new_empty((0, H))
        ctx.cfg = (top_k, routed_scale, limit, renorm)
        ctx.state = (ids, w, logits, ye)
        _save(ctx, x, router_w, bias, gate_up, down, codes)
        return y

    @staticmethod
    def backward(ctx, dy):
        from isoexec.ops.moe.moe_sm100 import ops as base
        x, router_w, bias, codes = _saved(ctx)
        top_k, routed_scale, limit, renorm = ctx.cfg
        ids, w, logits, ye = ctx.state
        T, H = x.shape
        if T == 0:
            return (torch.zeros_like(x), torch.zeros_like(router_w), None, *_zero_grads(ctx, x.device), None)
        cs.bind_device(dy)
        with torch.no_grad():
            dy = dy.to(torch.bfloat16).contiguous()
            gu, dn = decoded_experts(codes)
            plan = base.route(ids, gu.size(0))
            offsets, R = plan.grouped.offsets, plan.grouped.rows
            x_rows, gp = base.dispatch(x, w, plan)
            dY, _ = base.dispatch(dy, torch.ones_like(w), plan)              # g of each route row (bytes)
            rows = torch.empty((R + T, H), dtype=torch.float32, device=x.device)
            dxe, d_gu, d_dn = expert_backward(x_rows, expert_grad(dY, gp), gu, dn, offsets, limit)
            rows[:R].copy_(dxe.to(torch.bfloat16))      # each route row's dX in BF16, as native and EP > 1 carry it
            del dxe, x_rows, dY, gu, dn
            dxr, dwr, _, _ = _router().route_backward(weight_grads(dy, ye), x, router_w, logits, routing=ROUTING,
                                                      top_k=top_k, expert_bias=bias, routed_scale=routed_scale,
                                                      num_shared=1, renorm=renorm)
            rows[R:].copy_(dxr)                                               # exact bf16 -> fp32 widening
            tail = torch.arange(R, R + T, dtype=torch.int32, device=x.device)[:, None]
            dx = cs.fold_rows(rows, torch.cat((plan.combine_rows, tail), 1).contiguous())
        gd, dd = ctx.masters[1], ctx.masters[3]
        return dx, dwr.to(router_w.dtype), None, d_gu.to(gd), d_dn.to(dd), None


def moe_train_lowbit(x, router_w, bias, gate_up, down, packed, ws, *, codes, top_k, routed_scale, limit,
                     renorm=RENORM, parts=1):
    """EP = 1 training call (``packed`` made from ``codes``, the masters' release bytes); ``parts``: forward pieces."""
    _check(x, gate_up, down, packed, ws, codes)
    if ws.world != 1:
        raise ValueError("moe_train_lowbit is the EP = 1 form; EP > 1 is ep_moe_train_lowbit")
    cfg = (packed, ws, int(top_k), float(routed_scale), float(limit), renorm, tuple(codes), int(parts))
    return _LowbitTrain.apply(x, router_w, bias, gate_up, down, cfg)


# ----------------------------------------------------------------------------------------------------- EP > 1
def _agreed_width(n, group, device):
    import torch.distributed as dist
    t = torch.tensor([n], dtype=torch.int64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
    return int(t.item())


class _LowbitEPTrain(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, router_w, bias, gu, dn, cfg):
        packed, ws, top_k, routed_scale, limit, renorm, emap, comm, codes, parts, homes, width = cfg
        replicated = isinstance(ws, ml.ReplicatedWorkspace)
        with torch.no_grad():
            x = x.contiguous()
            T, H = x.shape
            if isinstance(ws, FixedOrder) or replicated:
                width = None
            elif width is None:
                width = _agreed_width(T, ws.group, x.device)
            elif width < T:
                raise ValueError(f"the agreed MegaMoE width {width} does not cover this rank's {T} rows")
            if T:
                ids, w, logits = route(x, router_w, bias, top_k=top_k, routed_scale=routed_scale, renorm=renorm)
            else:
                ids = torch.empty((0, top_k + 1), dtype=torch.int32, device=x.device)
                w = torch.empty((0, top_k + 1), dtype=torch.float32, device=x.device)
                logits = None
            kept = None
            if isinstance(ws, FixedOrder) and parts > 1:
                # one exchange per piece; the backward exchanges the call's rows once (kept None: route_rows)
                outs = [ws.experts_with_outputs(x[lo:hi], ids[lo:hi], w[lo:hi], packed, limit=limit)
                        for lo, hi in pieces(T, parts)]
                y, ye = torch.cat([o[0] for o in outs], 0), torch.cat([o[1] for o in outs], 1)
                del outs
            elif isinstance(ws, FixedOrder):      # the fixed-order exchange: the same bits, any hosts
                y, ye, kept = ws.experts_with_outputs(x, ids, w, packed, limit=limit, keep=True)
            elif replicated:
                # replicated rows: every rank runs every row; the backward runs this rank's canonical home slice
                y = ml.experts_replicated(ws, x, ids, w, packed, limit=limit)
                lo, hi = homes[0][homes[1]]
                ye = ml.expert_outputs(ws, T)[:top_k, lo:hi].contiguous()
                x, ids, w, logits = x[lo:hi], ids[lo:hi], w[lo:hi], logits[lo:hi]
            else:
                y, ye = experts_with_outputs(ws, x, ids, w, packed, limit=limit, width=width, parts=parts)
        ctx.cfg = (top_k, routed_scale, limit, renorm, emap, comm, homes if replicated else None)
        ctx.state = (ids, w, logits, ye)
        ctx.kept = kept                           # what this rank received as an owner (ep_lowbit.Received)
        ctx.deferral = epf.deferral(comm, emap, router_w, gu, dn)
        _save(ctx, x, router_w, bias, gu, dn, codes)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, router_w, bias, codes = _saved(ctx)
        top_k, routed_scale, limit, renorm, emap, comm, homes = ctx.cfg
        ids, w, logits, ye = ctx.state
        cs.bind_device(dy)
        T, H = x.shape
        dev = x.device
        with torch.no_grad():
            dy = dy.to(torch.bfloat16).contiguous()
            if homes is not None:                                             # replicated rows: this rank's home
                lo, hi = homes[0][homes[1]]
                dy = dy[lo:hi]
            # the owner's routed rows: kept from the fixed-order forward, else (MegaMoE workspace) exchanged once
            got = ctx.kept if ctx.kept is not None else route_rows(comm, emap, x, ids, top_k)
            ctx.kept = None
            rt = got.routes
            # home: each routed route's dE = bf16(w g) in send-buffer order, the only payload out
            tok = torch.div(rt.order, rt.S, rounding_mode="floor")
            dE = expert_grad(dy.index_select(0, tok), w[:, :top_k].reshape(-1).index_select(0, rt.order))
            r_dE = epf.send_ordered(rt, comm, dE)
            del dE
            n_r = got.rows.size(0)
            l_dx = torch.empty((n_r + T, H), dtype=torch.bfloat16, device=dev)
            if n_r + T:
                gu, dn = decoded_experts(codes)                               # W_deq of the forward's bytes
                G = gu.size(0)
                # received routed rows, then home rows for the shared expert (weight 1), grouped stably by local id
                lids = torch.cat((got.lids, torch.full((T,), G - 1, dtype=torch.int32, device=dev)))
                plan = epf.owner_plan(lids, G)
                x_rows = epf.to_grouped(torch.cat((got.rows, x)), plan)
                dE = torch.cat((r_dE, expert_grad(dy, w[:, top_k].contiguous())))
                dxe, d_gu, d_dn = expert_backward(x_rows, epf.to_grouped(dE, plan), gu, dn, plan.grouped.offsets,
                                                  limit)
                l_dx = epf.to_receive_order(dxe.to(torch.bfloat16), plan)    # dX travels home in BF16
                del dxe, x_rows, dE, gu, dn
            else:
                d_gu, d_dn = _zero_grads(ctx, dev)
            del got, r_dE
            dX = epf.ret(rt, comm, l_dx[:n_r])                                # routed slots, send-buffer order
            if T:
                m = dX.size(0)
                hr = rt.home_rows()                                           # [T, k]
                dxr, dwr, _, _ = _router().route_backward(weight_grads(dy, ye), x, router_w, logits, routing=ROUTING,
                                                          top_k=top_k, expert_bias=bias, routed_scale=routed_scale,
                                                          num_shared=1, renorm=renorm)
                rows = torch.cat((dX.float(), l_dx[n_r:].float(), dxr.float()), 0)   # routed, shared, router dx
                at = torch.arange(T, dtype=torch.int32, device=dev)[:, None]
                dx = cs.fold_rows(rows, torch.cat((hr, m + at, m + T + at), 1).contiguous())
            else:
                dx, dwr = torch.empty_like(x), torch.zeros_like(router_w, dtype=torch.float32)
            dwr, d_gu, d_dn = epf.reduce_replicated_grads(comm, emap, dwr, d_gu, d_dn, deferral=ctx.deferral)
            dwr = dwr.to(router_w.dtype)
            if homes is not None:                                             # every rank's home rows, in order
                from isoexec.ops.collectives.parallel_autograd import _gather
                dx = _gather(dx, homes[0], homes[2])
        gd, dd = ctx.masters[1], ctx.masters[3]
        return dx, dwr, None, d_gu.to(gd), d_dn.to(dd), None


def ep_moe_train_lowbit(x, router_w, bias, gate_up_local, down_local, packed, ws, *, codes, top_k, routed_scale,
                        limit, emap, comm, homes=None, renorm=RENORM, width=None, parts=1):
    """EP > 1 training call (COLLECTIVE): forward over ``ws`` (any transport, the same bits), backward over ``comm``.
    ``homes``: replicated rows' canonical home slices; ``width``: the agreed launch rows (None: agreed here)."""
    from .mega import check_expert_map
    _check(x, gate_up_local, down_local, packed, ws, codes, (ml.Workspace, FixedOrder))
    check_expert_map(emap, ws.world, ws.rank)
    if comm.size != ws.world or comm.rank != ws.rank:
        raise ValueError("the exchange and the MegaMoE workspace must be the same EP group")
    if getattr(comm, "static_routes", False) or getattr(getattr(ws, "comm", None), "static_routes", False):
        raise NotImplementedError("fixed-capacity EP transport is inference-only")
    if isinstance(ws, FixedOrder) and (ws.emap.owner != emap.owner or ws.top_k != int(top_k)):
        raise ValueError("the fixed-order transport was prepared for another expert map or top-k")
    if isinstance(ws, ml.ReplicatedWorkspace):
        if homes is None or len(homes[0]) != ws.world or homes[0][-1][1] != x.size(0):
            raise ValueError("the replicated-input transport needs the home slices of all its rows over the EP group")
        if not 1 <= x.size(0) <= ml.REPLICATED_ROWS:
            raise ValueError(f"the replicated-input transport serves 1..{ml.REPLICATED_ROWS} rows")
        if parts != 1:
            raise ValueError("the replicated-input transport runs a call whole (parts = 1)")
    if parts < 1:
        raise ValueError(f"parts must be >= 1, got {parts}")
    cfg = (packed, ws, int(top_k), float(routed_scale), float(limit), renorm, emap, comm, tuple(codes), int(parts),
           homes if isinstance(ws, ml.ReplicatedWorkspace) else None, None if width is None else int(width))
    return _LowbitEPTrain.apply(x, router_w, bias, gate_up_local, down_local, cfg)


__all__ = ["RECIPE", "RENORM", "decode", "decoded_experts", "ep_moe_train_lowbit", "experts_with_outputs",
           "expert_backward", "expert_grad", "fi_decode", "moe_train_lowbit", "pieces", "route", "weight_grads"]
