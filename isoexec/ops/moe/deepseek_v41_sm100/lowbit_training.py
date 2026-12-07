"""Trainer form of the V4.1 low-bit MoE (``mega_lowbit``): the forward IS the rollout's kernel, the backward is the BF16
recipe's straight-through backward on the exact decodes, no atomics.

Forward (bits unchanged): router_sm100 ``route_fused`` (the same ids and weights as the engine's ``route`` / MegaGate
under the same weight rule ``renorm``, default native's) and the canonical FP8 x FP4 MegaMoE (``mega_lowbit.experts``,
one call per workspace chunk). After each call the per-slot UNWEIGHTED BF16 routed outputs ``y_e`` (``expert_outputs``)
are copied out: the routing weight applies after FC2, so ``d w[t, s] = <g[t], y_e[s, t]>`` needs no recompute.

Backward (straight-through at every quantizer: ``q_fi`` of x, the routed FC2 input's rule, the shared FC2 input's
``q_fi``, every BF16 rounding of the forward; ``docs/v41-lowbit-plan.md`` section 5 L3):

* routing plan (moe_sm100 ``route``) over the saved ids, the shared expert as slot k (id E, weight 1.0);
* FC1 RECOMPUTE: gate | up = ``x_q`` @ W13_deq^T in FP32 (``rows.dgrad``: mm_sm100/general, one ascending K chain per
  output), ``x_q`` = the decoded ``q_fi(x)`` the forward's FC1 read (``mx_quantize`` rule fi: FlashInfer's bytes),
  so the SwiGLU derivative is taken at the forward's point up to the FP32 accumulation order;
* each route's expert-output gradient ``dE = bf16(w g)`` (the weight applies after FC2; shared rows ``w = 1``: g), then
  the BF16 recipe's backward body (``training._Train``) on the masters with weight 1: ``dh = dE W2`` (``rows.dgrad``),
  ``act_backward_weighted(dh, gate|up, 1)`` (the clamp masks; ``h = bf16`` of the UNWEIGHTED pre-quantization SwiGLU),
  ``dW2 = dE^T h``, ``dW13 = (dg | du)^T x`` on the pre-quantization BF16 rows (``rows.wgrad``: mm_sm100/general's
  K-segment tree over the token axis), FC1 dgrad (each route row's dX rounded to BF16, the precision native's
  dispatcher carries it in and the EP form ships it home in), router_sm100 ``route_backward(renorm)`` from
  ``dp = <g, y_e>``, and the token gradient as moe_sm100's fixed-order fold over (routed rows in ascending expert id,
  shared row, router dx) widened to FP32, one BF16 rounding.

The straight-through weight is ``W_deq``, the exact decode of the bytes the forward's ``packed`` operands were made
from (``codes``: per local expert in stacking order, shared last, the release's ``(weight, scale)`` of ``w1``, ``w3``,
``w2``; routed packed E2M1 with 1 x 32 UE8M0 blocks, shared E4M3 with 32 x 32 blocks), decoded in the backward
(``decode``: ``core/checkpoint_quant.decode_checkpoint_weight``, every value exact in BF16), as ``Fp8Linear``
differentiates the dense projections at ``decode(codes)``. A projection whose codes the trainer derives on use is
given as its operand read at the forward (``quant/deepseek_v41_native/derive.Derived``: master, scale, sign rule) and
its ``W_deq`` is derived again in the backward (the decode of the same codes: the master itself under the release
rule), so no layer's codes or decodes stay alive between its forward and its backward. The masters ``gate_up [E + 1, 2I, H]`` / ``down [E + 1, H,
I]`` (shared last) are the gradient's destination only (``dL/dmaster = dL/dW_deq``); their values are not read, so a
master the optimizer moved past its codes (the requantization at the next sync, ``quant/deepseek_v41_native.requant``)
changes no gradient of this step. The codes are saved for the backward: an in-place requantization between the
forward and its backward is refused by autograd's version check (by ``Derived``'s own check for a derived operand).

EP > 1 (``ep_moe_train_lowbit``): the forward is the low-bit MegaMoE's function over the EP group on this rank's home
rows, by any of its transports with the same bits: the MegaMoE workspace over symmetric memory (``mega_lowbit.Workspace``,
one host), the fixed-order NCCL exchange (``ep_lowbit.FixedOrder``, any hosts; the one the group's peer admission
picks), or, for a call of at most ``REPLICATED_ROWS`` rows that every EP rank holds whole, the replicated-input
protocol (``mega_lowbit.ReplicatedWorkspace``: every rank computes every row; the backward runs this rank's canonical
home slice of them, the rows the dispatch transport's caller would have homed here, and all-gathers dx). Each owner keeps the BF16 rows it received in the fixed-order forward (``ep_lowbit.Received``: the route plan,
the rows, their local ids), as native's dispatcher keeps its permuted tokens; after a MegaMoE-workspace forward, whose
owners never held BF16 rows, the backward runs that exchange once (``ep_lowbit.route_rows``). Home forms each routed
route's ``dE = bf16(w g)`` and ships it along the kept routes (the only payload out); the owner recomputes ``q_fi``
(row-local, so the same bytes) and FC1 and runs the same body on its received rows and, for the shared expert, on its
home rows (dE = g), grouped exactly as the single-rank plan groups them; the routed BF16 dX rows return home, ``dp``
and the router backward and the fold run at home. The replicated router and shared-expert gradients are summed over
the EP group in fixed rank order: once per optimizer step by the trainer's finalizer when its plan defers them
(``collectives/ep_step_sum``: the router's FP32 partial goes into its ``main_grad``, the shared expert's BF16 partial
to autograd), else in this backward (``reduce_replicated_grads``). dx and every owned expert's gradients are those of
the single-rank program on the concatenated batch (owner rows keep global token order).
"""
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
    """``(ids [T, k+1] int32 (shared id E last), weights [T, k+1] fp32, logits [T, E] fp32)``: router_sm100's fused
    selection (``route``'s table: the same logits program) with the logits its backward recomputes the selection
    from."""
    with torch.no_grad():
        return _router().route_fused(x.contiguous(), router_w, routing=ROUTING, top_k=top_k, expert_bias=bias,
                                     routed_scale=routed_scale, num_shared=1, return_logits=True, renorm=renorm)


def fi_decode(x):
    """``q_fi(x)`` decoded to BF16 (exact: an E4M3 code times its block's power of two): the values the forward's FC1
    multiplied (FlashInfer ``mxfp8_quantize``'s bytes, ``mm/deepseek_fp8_sm100.ops.quantize(rule="fi")``)."""
    from isoexec.ops.mm.deepseek_fp8_sm100 import ops as dense
    M, K = x.shape
    if M == 0:
        return x.clone()
    codes, packed = dense.quantize(x.contiguous(), "fi")
    s = torch.exp2(dense.scale_bytes(packed, K).float() - 127.0)              # UE8M0 [M, K / 32]: exact powers of two
    return (codes.view(M, K // 32, 32).float() * s.unsqueeze(-1)).view(M, K).to(torch.bfloat16)


def decode(weight, scale):
    """``W_deq`` of one release projection as BF16 (exact): E4M3 ``[N, K]`` with UE8M0 ``[N / 32, K / 32]``, or packed
    E2M1 ``[N, K / 2]`` (int8 / uint8, low nibble = even k) with UE8M0 ``[N, K / 32]``; scales as UE8M0 or their
    bytes."""
    from isoexec.core.checkpoint_quant import decode_checkpoint_weight
    storage = "deepseek_fp8" if weight.dtype == torch.float8_e4m3fn else "deepseek_fp4"
    return decode_checkpoint_weight(weight, scale.view(torch.float8_e8m0fnu), storage).to(torch.bfloat16)


DECODE_EXPERTS = 8          #: packed E2M1 experts decoded per batch (bounds the index and value temporaries)


@functools.lru_cache(maxsize=None)
def _e2m1_pairs(device):
    """Each code byte's two E2M1 values (low nibble = even k first) in BF16, ``[256, 2]``, from ``checkpoint_quant``'s
    table, resident once per device."""
    from isoexec.core.checkpoint_quant import _FP4_MAGNITUDES
    values = torch.tensor((*_FP4_MAGNITUDES, *(-v for v in _FP4_MAGNITUDES)), dtype=torch.float32)
    byte = torch.arange(256)
    return torch.stack((values[byte & 15], values[byte >> 4]), dim=-1).to(torch.bfloat16).to(device)


def _derived(entry) -> bool:
    from isoexec.ops.quant.deepseek_v41_native.derive import Derived
    return isinstance(entry, Derived)


def _decode_into(out, pairs):
    """``out[i] = decode(*pairs[i])`` for a BF16 ``out [n, N, K]`` (a view of the stacked weights): packed E2M1
    projections of one geometry as one batch, each code byte's two values from a BF16 table times the block's UE8M0
    scale in BF16 and stored in place. An E2M1 value times a power of two is exact in FP32 and in BF16, so every
    element has ``decode``'s bits. Derived operands (``derive.Derived``): their ``W_deq`` (``derive_many``), the same
    values. Anything else one projection at a time."""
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
    """``(gate_up [G, 2I, H], down [G, H, I])`` bf16: ``W_deq`` of ``codes`` (``G`` experts in stacking order, each
    ``((w1, s1), (w3, s3), (w2, s2))``): the routed (packed E2M1) experts ``DECODE_EXPERTS`` at a time, the shared
    (E4M3) one projection at a time, each stored straight into the stacked weights; every value is ``decode``'s."""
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
    """Save the rows, the router and the codes (not the masters: the backward reads only their geometry); a derived
    operand (``derive.Derived``) is kept as it is (its master and scale are parameters, its versions checked when the
    backward derives ``W_deq``)."""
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
    """The row ranges of ``n`` rows in exactly ``parts`` consecutive pieces (``Tensor.tensor_split``: the first
    ``n % parts`` one row longer, empty pieces when ``parts > n``)."""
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
    """``mega_lowbit.experts`` over ``x [n, H]`` (one call per workspace chunk; every EP rank passes the same
    ``width``), returning ``(y [n, H] bf16, y_e [k, n, H] bf16)``: the output and each routed slot's unweighted BF16
    expert output, copied from the combine buffer after each chunk (``expert_outputs``).

    ``parts`` (Megatron's ``mlp_chunks_for_training``): the rows run as exactly that many consecutive pieces
    (``pieces``), each at ``ceil(width / parts)`` rows, so every EP rank makes the same calls, an empty piece included
    (at EP 1 an empty piece is skipped). Each row's bits are those of one call."""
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
    """``dp [T, k]`` fp32: ``<g[t], y_e[s, t]>`` per routed slot, one batched mm_sm100/general GEMM (batch = token,
    ``[1, H] x [H, k]``): one ascending K chain per output, so each token's value is independent of the batch (EP
    homes give the single-rank bits); no atomics."""
    T, k = dy.size(0), ye.size(0)
    if T == 0:
        return torch.empty((0, k), dtype=torch.float32, device=dy.device)
    return cs._general().bmm(dy.unsqueeze(1), ye.permute(1, 2, 0), out_dtype=torch.float32).view(T, k)


def expert_grad(dY, gp):
    """``dE = bf16(w g)``: each route's expert-output gradient (the weight applies after FC2; shared rows ``w = 1``),
    from ``dY [R, H]`` bf16 (g of the route's token) and ``gp [R]`` fp32; one rounding, row-local."""
    return torch.mul(dY.float(), gp.view(-1, 1)).to(torch.bfloat16)


def expert_backward(x_rows, dE, gu, dn, offsets, limit):
    """The routed / shared experts' straight-through backward on grouped rows: ``x_rows [R, H]`` the pre-quantization
    BF16 rows, ``dE [R, H]`` bf16 each route's expert-output gradient (``expert_grad``), ``W_deq`` ``gu [G, 2I, H]`` /
    ``dn [G, H, I]`` (``decoded_experts``). Returns ``(dx_rows fp32 [R, H], d_gu, d_dn)``."""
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
    """EP = 1: ``[T, H]`` bf16 -> ``[T, H]`` bf16, the rollout's low-bit MegaMoE bits, with the straight-through
    backward of the module docstring. ``packed`` (``mega_lowbit.pack``) is made from ``codes``, the release bytes per
    expert of the masters ``gate_up`` / ``down``; ``ws`` a ``mega_lowbit.Workspace`` of this geometry. ``parts``: the
    forward's experts run over that many row pieces (``experts_with_outputs``); the backward runs once."""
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
                # every rank holds every row: all of them through the replicated-input protocol (the same bits per
                # row); the backward runs this rank's canonical home slice, as the dispatch transport's caller homes it
                y = ml.experts_replicated(ws, x, ids, w, packed, limit=limit)
                lo, hi = homes[0][homes[1]]
                ye = ml.expert_outputs(ws, T)[:top_k, lo:hi].contiguous()
                x, ids, w, logits = x[lo:hi], ids[lo:hi], w[lo:hi], logits[lo:hi]
            else:
                y, ye = experts_with_outputs(ws, x, ids, w, packed, limit=limit, width=width, parts=parts)
        ctx.cfg = (top_k, routed_scale, limit, renorm, emap, comm, homes if replicated else None)
        ctx.state = (ids, w, logits, ye)
        ctx.kept = kept                           # what this rank received as an owner (ep_lowbit.Received)
        # the replicated gradients the trainer sums once per step (read from the stacked copies' parameters here)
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
                # the received routed rows in receive order, then the home rows for the shared expert (last local
                # expert, its slot's weight 1): grouped stably by local id, each expert's rows in global token
                # order as the single-rank plan groups them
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
    """EP = ``ws.world``: this rank's home rows ``x [n, H]`` -> their outputs, the low-bit MegaMoE over the EP group
    (collective: every rank calls it; ``ws`` the group's MegaMoE workspace or its ``ep_lowbit.FixedOrder``, the same
    bits), with the straight-through backward over the fixed-order exchange (``comm``, a ``moe/ep_fixed_order.DistComm``
    of the same group). Local masters / ``packed`` / ``codes``: this rank's contiguous experts, shared last
    (``mega.check_expert_map``). Replicated router and shared gradients are complete on return (summed in fixed EP-rank
    order); callers must not reduce them over the EP group again.

    ``ws`` a ``mega_lowbit.ReplicatedWorkspace``: ``x`` holds EVERY row of the call on every EP rank (at most
    ``REPLICATED_ROWS``) and so does the output; ``homes = (spans, index, group)`` names the canonical home slices of
    those rows over the EP group's ranks (``spans[index]`` this rank's), whose backward this rank runs as the
    dispatch transport's would, and the group whose rank-ordered all-gather returns the replicated dx.

    ``width``: on the dispatch workspace, the row count every EP rank launches (the group's largest ``n``); None: agreed
    here (``_agreed_width``, a collective with a host read). A caller that has agreed it already passes it.

    ``parts`` (Megatron's ``mlp_chunks_for_training``): the forward's experts run over exactly that many row pieces,
    one MegaMoE call (or exchange) each on every EP rank (``experts_with_outputs``; the replicated-input transport
    takes one); the router (row-local) and the backward run once over the call's rows, so the forward bits and the
    gradients are those of ``parts = 1``. The backward's transient is set by the local experts' decoded weights and
    weight gradients, not by the rows, so running it per piece would repeat that work without lowering the peak."""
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
