"""GLM FP8 MoE on the block-scaled chain GEMM (production path; reducer ``mxchain32.e4m3_e4m3.ue8m0``).

The single-rank expert program (``expert_rows``) takes a k = 1 batch -- BF16 token rows, each with the local index of
its expert -- and returns the FP32 down-projection root of every row:

    codes, scales = mm.glm_fp8_sm100.ue8m0.quantize(row)                    per row, per 128 channels
    g | u         = one m-grouped GEMM over the expert's fused gate|up weight ([2I, H]; FP32 roots)
    h             = BF16(silu(min(g, 10)) * clamp(u, -10, 10))               ``glm_fp8_swiglu``
    codes, scales = quantize(h)
    root          = one m-grouped GEMM over the expert's down weight         FP32

A row reads only its own token row and its expert's weights, and its chain is the projection's (``ue8m0.py``): the
root is the same bits whatever else is in the batch, whichever rank owns the expert, and under any row layout or
tile. The combine (``glm_fp8_expert_combine``) is done at the token's home: one FP32 chain over the routed experts
in ascending global expert id, ``acc = acc + root * route_weight``, then the shared expert's root, one rounding to
BF16. The shared expert is an expert like the others (local index last, every token routed to it).

Rows are laid out expert-major in DeepGEMM's psum layout (every expert starts at a multiple of the token tile); the
layout is formed on the device, so the forward has no host synchronisation. Tiles never change a value.
"""
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from isoexec.ops.mm.glm_fp8_sm100 import ue8m0 as mm
from isoexec.ops.moe.router_sm100.ops import GROUPED, route_fused


@dataclass(frozen=True)
class PackedExperts:
    """Requantized experts in local order. ``ids``: their global expert ids, ascending (the shared expert's id is
    the number of routed experts and comes last). ``gate_up``: codes ``[G, 2I, H]`` (gate rows, then up rows);
    ``down``: codes ``[G, H, I]``."""
    ids: tuple
    gate_up: mm.Ue8m0Weight
    down: mm.Ue8m0Weight
    segments: tuple[int, int] = (1, 1)

    @property
    def count(self):
        return len(self.ids)

    @classmethod
    def pack(cls, expert_weights, ids):
        """``expert_weights(id)`` -> the checkpoint's ((gate, scale), (up, scale), (down, scale))."""
        ids = tuple(int(i) for i in ids)
        if list(ids) != sorted(set(ids)):
            raise ValueError("local experts in ascending global id")
        gu_codes, gu_exps, dn_codes, dn_exps = [], [], [], []
        for i in ids:
            (gw, gs), (uw, us), (dw, ds) = expert_weights(i)
            g, u, d = mm.requantize(gw, gs), mm.requantize(uw, us), mm.requantize(dw, ds)
            gu_codes.append(torch.cat([g.codes, u.codes]))
            gu_exps.append(torch.cat([g.exponents, u.exponents]))
            dn_codes.append(d.codes)
            dn_exps.append(d.exponents)
        return cls._stack(ids, gu_codes, gu_exps, dn_codes, dn_exps)

    @classmethod
    def _stack(cls, ids, gu_codes, gu_exps, dn_codes, dn_exps):
        gu_e, dn_e = torch.stack(gu_exps), torch.stack(dn_exps)
        return cls(ids, mm.Ue8m0Weight(torch.stack(gu_codes).contiguous(), gu_e, mm.pack_weight_scales(gu_e)),
                   mm.Ue8m0Weight(torch.stack(dn_codes).contiguous(), dn_e, mm.pack_weight_scales(dn_e)))

    @classmethod
    def from_masters(cls, gate_up, down, ids):
        """Master weights of the local experts -- ``gate_up [G, 2I, H]`` (gate rows, then up rows) and ``down
        [G, H, I]``, BF16 or FP32 -- to the forward's operands by ``mm.requantize_master`` (the single function the
        trainer and the engine share), one expert at a time. Call it again after every optimizer step / weight sync."""
        ids = tuple(int(i) for i in ids)
        if gate_up.shape[0] != len(ids) or down.shape[0] != len(ids):
            raise ValueError("one master per local expert")
        gu = [mm.requantize_master(gate_up[i]) for i in range(len(ids))]
        dn = [mm.requantize_master(down[i]) for i in range(len(ids))]
        return cls._stack(ids, [w.codes for w in gu], [w.exponents for w in gu], [w.codes for w in dn], [w.exponents for w in dn])

    def dequantized(self):
        """``(gate_up [G, 2I, H], down [G, H, I])`` BF16: the forward's weight operands (exact), built once and
        kept; the weights the straight-through backward differentiates."""
        cached = self.__dict__.get("_dequantized")
        if cached is None:
            cached = (torch.stack([mm.Ue8m0Weight(self.gate_up.codes[i], self.gate_up.exponents[i], None).dequantized()
                                   for i in range(self.count)]),
                      torch.stack([mm.Ue8m0Weight(self.down.codes[i], self.down.exponents[i], None).dequantized()
                                   for i in range(self.count)]))
            object.__setattr__(self, "_dequantized", cached)
        return cached

    def select(self, ids):
        """The experts ``ids`` (global ids held here) as their own pack (a copy)."""
        ids = tuple(int(i) for i in ids)
        at = [self.ids.index(i) for i in ids]
        return self._stack(ids, [self.gate_up.codes[i] for i in at], [self.gate_up.exponents[i] for i in at],
                           [self.down.codes[i] for i in at], [self.down.exponents[i] for i in at])


@triton.jit
def _swiglu_quantize(GU, Codes, Scales, I: tl.constexpr, SF_STRIDE):
    _quantize_swiglu_row(GU, Codes, Scales, I, SF_STRIDE, tl.program_id(0).to(tl.int64), tl.program_id(1))


@triton.jit
def _quantize_swiglu_row(GU, Codes, Scales, I: tl.constexpr, SF_STRIDE, row, pack):
    # GLM activation and the down-projection quantizer, one row and four 128-channel groups.
    groups: tl.constexpr = I // 128
    g = pack * 4 + tl.arange(0, 4)
    k = g[:, None] * 128 + tl.arange(0, 128)[None, :]
    inside = (g[:, None] < groups) & (k >= 0)
    gate = tl.load(GU + row * (2 * I) + k, inside, 0.)
    up = tl.load(GU + row * (2 * I) + I + k, inside, 0.)
    gate = tl.where(gate > 10., 10., gate)
    up = tl.where(up < -10., -10., up)
    up = tl.where(up > 10., 10., up)
    silu = tl.div_rn(gate, 1. + libdevice.exp(-gate))
    x = (silu * up).to(tl.bfloat16).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1.e-4)
    raw = amax * (1. / 448.)
    bits = raw.to(tl.int32, bitcast=True)
    byte = ((bits >> 23) & 0xff) + ((bits & 0x7fffff) != 0).to(tl.int32)
    inverse = ((254 - byte) << 23).to(tl.float32, bitcast=True)
    q = x * inverse[:, None]
    tl.store(Codes + row * I + k, tl.minimum(448., tl.maximum(-448., q)), inside)
    byte = tl.where(g < groups, byte, 0)
    tl.store(Scales + pack.to(tl.int64) * SF_STRIDE + row, tl.sum(byte << (8 * tl.arange(0, 4)), axis=0))


@triton.jit
def _swiglu(GU, Out, I: tl.constexpr, BLOCK: tl.constexpr):
    # ``glm_fp8_swiglu`` alone (BF16 rows), the unfused form used by the reference path
    row = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    gate = tl.load(GU + row * (2 * I) + k, k < I, 0.)
    up = tl.load(GU + row * (2 * I) + I + k, k < I, 0.)
    gate = tl.where(gate > 10., 10., gate)
    up = tl.where(up < -10., -10., up)
    up = tl.where(up > 10., 10., up)
    silu = tl.div_rn(gate, 1. + libdevice.exp(-gate))
    tl.store(Out + row * I + k, silu * up, k < I)


@triton.jit
def _read_root(Roots, row, cols, n, WIDTH: tl.constexpr, PEERS: tl.constexpr):
    if PEERS:
        base = tl.load(Roots + row // n).to(tl.pointer_type(tl.float32))
        row = row % n
    else:
        base = Roots
    return tl.load(base + row * WIDTH + cols, cols < WIDTH, 0.)


@triton.jit
def _combine(Roots, Rows, Weights, Out, WIDTH: tl.constexpr, TOPK: tl.constexpr, SLOTS: tl.constexpr,
             BLOCK: tl.constexpr, PEERS: tl.constexpr = False, PEER_SPAN: tl.constexpr = 0):
    # ``glm_fp8_expert_combine`` with the roots read in place through Rows [T, SLOTS] (routed slots in ascending
    # global expert id, then the shared expert's slot when SLOTS == TOPK + 1)
    tok = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    span = PEER_SPAN if PEER_SPAN else tl.num_programs(0) * SLOTS
    acc = tl.full((BLOCK,), 0., tl.float32)
    for slot in tl.static_range(TOPK):
        row = tl.load(Rows + tok * SLOTS + slot).to(tl.int64)
        root = _read_root(Roots, row, col, span, WIDTH, PEERS)
        w = tl.load(Weights + tok * TOPK + slot)
        acc = acc + root * w
    shared = tl.full((BLOCK,), 0., tl.float32)
    if SLOTS > TOPK:
        row = tl.load(Rows + tok * SLOTS + TOPK).to(tl.int64)
        shared = _read_root(Roots, row, col, span, WIDTH, PEERS)
    tl.store(Out + tok * WIDTH + col, acc + shared, col < WIDTH)


def swiglu_quantize(gu):
    """FP32 gate|up roots ``[R, 2I]`` -> the down projection's codes and packed scales."""
    rows, inter = gu.shape[0], gu.shape[1] // 2
    codes = torch.empty((rows, inter), dtype=torch.float8_e4m3fn, device=gu.device)
    scales = mm.packed_scales(rows, inter, gu.device)
    if rows:
        _swiglu_quantize[(rows, -(-inter // 512))](gu, codes, scales, inter, scales.stride(1), num_warps=1,
                                                   enable_fp_fusion=False)
    return codes, scales


def swiglu(gu):
    """FP32 gate|up roots ``[R, 2I]`` -> BF16 ``[R, I]`` (reference path)."""
    rows, inter = gu.shape[0], gu.shape[1] // 2
    h = torch.empty((rows, inter), dtype=torch.bfloat16, device=gu.device)
    if rows:
        _swiglu[(rows, triton.cdiv(inter, 256))](gu, h, inter, 256, enable_fp_fusion=False)
    return h


def combine(roots, rows, weights, width, *, glue="native"):
    """Fold the slots of every token: ``rows [T, top_k]`` or ``[T, top_k + 1]`` (int32 rows of ``roots``)."""
    tokens, slots = rows.shape
    top_k = weights.shape[1]
    if glue == "native":
        if not tokens:
            return torch.empty((0, width), dtype=torch.bfloat16, device=roots.device)
        from isoexec.ops.mm.deepgemm_sm100 import jit_warm
        jit_warm.note("glm_fp8_combine", width=width, top_k=top_k, slots=slots)
        return mm._dg().glm_fp8_combine(roots, rows.contiguous(), weights.contiguous())
    out = torch.empty((tokens, width), dtype=torch.bfloat16, device=roots.device)
    if tokens:
        _combine[(tokens, triton.cdiv(width, 256))](roots, rows, weights, out, width, top_k, slots, 256,
                                                    enable_fp_fusion=False)
    return out


def alignment_for(routes, groups):
    """The token tile of the grouped GEMMs (the psum alignment), a function of the static shape only.
    Measured on a B200 with the layer-4 shapes; a tile never changes a value."""
    mean = routes / max(groups, 1)
    return 128 if mean >= 40 else 32 if mean >= 8 else 16


def expert_rows(x, token, lids, packed, *, alignment=None, segments=(1, 1), ensure_zero_padding=False,
                fused_activation=True, glue="native"):
    """The single-rank expert program on a k = 1 batch: route i is BF16 row ``x[token[i]]`` (``x[i]`` when
    ``token`` is None) through local expert ``lids[i]``. Returns ``(roots, dest)``: FP32 ``[R, H]`` in expert-major
    rows and the row of every route.

    ``glue="native"``: one host call (the vendored DeepGEMM's ``glm_fp8_expert_rows``: layout, quantizer, grouped
    GEMM, SwiGLU + quantizer, grouped GEMM as consecutive kernel launches). ``glue="triton"``: the same programs as
    torch / Triton steps (the reference execution; same bits)."""
    n = lids.shape[0]
    groups = packed.count
    width = packed.down.codes.shape[-2]
    if n == 0:
        return torch.empty((0, width), dtype=torch.float32, device=x.device), lids.new_empty((0,))
    if alignment is None:
        alignment = alignment_for(n, groups)
    # Static row capacity: every route, plus one partial tile of padding per expert that can be active
    capacity = -(-(n + min(groups, n) * (alignment - 1)) // alignment) * alignment
    lids = lids.long().contiguous()
    if glue == "native":
        from isoexec.ops.mm.deepgemm_sm100 import jit_warm
        jit_warm.note("glm_fp8_moe", groups=groups, hidden=x.shape[1], inter=packed.down.k, gate_segments=segments[0],
                      down_segments=segments[1], zero_padding=bool(ensure_zero_padding))
        return mm._dg().glm_fp8_expert_rows(
            x.contiguous(), None if token is None else token.long().contiguous(), lids,
            packed.gate_up.codes, packed.gate_up.scales, packed.down.codes, packed.down.scales,
            alignment, segments[0], segments[1], ensure_zero_padding)
    if token is None:
        token = torch.arange(n, device=x.device)
    sorted_l, order = torch.sort(lids, stable=True)           # expert-major; inside an expert: batch order
    counts = torch.zeros(groups, dtype=torch.int64, device=x.device).scatter_add_(0, lids, torch.ones_like(lids))
    padded = (counts + alignment - 1) // alignment * alignment
    starts = torch.cumsum(padded, 0) - padded                 # an expert starts at the aligned end of the previous
    layout = (starts + counts).int()                          # psum layout: the end row of each expert
    shift = starts - (torch.cumsum(counts, 0) - counts)
    dest_sorted = torch.arange(n, device=x.device) + shift[sorted_l]
    source = torch.full((capacity,), -1, dtype=torch.int64, device=x.device)
    source[dest_sorted] = token.long()[order]
    dest = torch.empty_like(dest_sorted)
    dest[order] = dest_sorted
    dg = mm._dg()
    a, sa = mm.quantize(x, rows=source)                       # padding rows: zero codes
    gu = torch.empty((capacity, packed.gate_up.n), dtype=torch.float32, device=x.device)
    dg.fp8_ue8m0_gemm_nt(a, sa, packed.gate_up.codes, packed.gate_up.scales, gu, num_segments=segments[0],
                         grouped_layout=layout, m_alignment=alignment, ensure_zero_padding=ensure_zero_padding)
    hq, hs = swiglu_quantize(gu) if fused_activation else mm.quantize(swiglu(gu))
    roots = torch.empty((capacity, width), dtype=torch.float32, device=x.device)
    dg.fp8_ue8m0_gemm_nt(hq, hs, packed.down.codes, packed.down.scales, roots, num_segments=segments[1],
                         grouped_layout=layout, m_alignment=alignment, ensure_zero_padding=ensure_zero_padding)
    return roots, dest


def forward_routed(x, ids, scores, packed, *, shared=True, **options):
    """The MoE after the router on one rank holding every expert: ``ids [T, top_k]`` ascending global expert ids,
    ``scores`` their route weights. ``packed.ids`` is ``0 .. E - 1`` (and ``E``, the shared expert, when ``shared``)."""
    tokens, top_k = ids.shape
    experts = packed.count - 1          # the shared expert is the last local expert (unused when not ``shared``)
    if packed.ids != tuple(range(packed.count)):
        raise ValueError("the single-rank forward holds every expert in global order")
    if not tokens:
        return torch.empty_like(x)
    lids = ids.long()
    if shared:
        lids = torch.cat([lids, lids.new_full((tokens, 1), experts)], dim=1)
    slots = lids.shape[1]
    token = torch.arange(tokens, device=x.device).repeat_interleave(slots)
    roots, dest = expert_rows(x, token, lids.reshape(-1), packed, **options)
    return combine(roots, dest.view(tokens, slots).int(), scores, x.shape[1], glue=options.get("glue", "native"))


def moe(x, router_weight, bias, packed, schedule, **options):
    """The GLM MoE forward on one rank (EP = 1): the router, the routed experts, the shared expert, the combine."""
    if not x.shape[0]:
        return torch.empty_like(x)
    ids, scores = route_fused(x, router_weight, routing=GROUPED, top_k=schedule.top_k, expert_bias=bias,
                              routed_scale=2.5)
    return forward_routed(x, ids, scores, packed, **options)


def reference_moe(x, router_weight, bias, expert_weights, shared_weights, schedule, segments=(1, 1)):
    """The same program with every expert run on its own rows by the plain (not grouped) projection kernel, the
    unfused activation and quantizer, and the roots placed per slot: an independently structured execution for
    checks. ``expert_weights(id)`` / ``shared_weights``: ((gate, scale), (up, scale), (down, scale)) of the checkpoint."""
    from isoexec.ops.mm.glm_fp8_sm100.schedule import ProjectionSchedule

    tokens, width = x.shape
    ids, scores = route_fused(x, router_weight, routing=GROUPED, top_k=schedule.top_k, expert_bias=bias,
                              routed_scale=2.5)

    def expert(rows, weights):
        (gw, gs), (uw, us), (dw, ds) = weights
        g, u, d = mm.requantize(gw, gs), mm.requantize(uw, us), mm.requantize(dw, ds)
        gate = ProjectionSchedule(g.k, g.n, g.k // segments[0], segments[0], "reference")
        down = ProjectionSchedule(d.k, d.n, d.k // segments[1], segments[1], "reference")
        a, sa = mm.quantize(rows)
        gu = torch.cat([mm.project_codes(a, sa, g, schedule=gate), mm.project_codes(a, sa, u, schedule=gate)], dim=1)
        hq, hs = mm.quantize(swiglu(gu))
        return mm.project_codes(hq, hs, d, schedule=down)

    slots = schedule.top_k + 1
    local = torch.zeros((tokens * slots + 1, width), dtype=torch.float32, device=x.device)
    by_expert = {}
    for row, routed in enumerate(ids.tolist()):
        for slot, eid in enumerate(routed):
            by_expert.setdefault(eid, []).append((row, slot))
    for eid, where in sorted(by_expert.items()):
        rows, positions = torch.tensor(where, device=x.device).unbind(dim=1)
        local[rows * slots + positions] = expert(x[rows], expert_weights(eid))
    every = torch.arange(tokens, device=x.device)
    local[every * slots + schedule.top_k] = expert(x, shared_weights)
    rows = torch.arange(tokens * slots, device=x.device, dtype=torch.int32).view(tokens, slots)
    return combine(local, rows, scores, width, glue="triton"), ids


# ------------------------------------------------------------------------------------------- backward ---

def _stable_layout(lids, groups, alignment):
    """The psum layout with an expert's rows in batch order (torch ops): ``(capacity, layout, source, dest)``."""
    n = lids.shape[0]
    capacity = -(-(n + min(groups, n) * (alignment - 1)) // alignment) * alignment
    sorted_l, order = torch.sort(lids, stable=True)
    counts = torch.zeros(groups, dtype=torch.int64, device=lids.device).scatter_add_(0, lids, torch.ones_like(lids))
    padded = (counts + alignment - 1) // alignment * alignment
    starts = torch.cumsum(padded, 0) - padded
    dest_sorted = torch.arange(n, device=lids.device) + (starts - (torch.cumsum(counts, 0) - counts))[sorted_l]
    source = torch.full((capacity,), -1, dtype=torch.int64, device=lids.device)
    source[dest_sorted] = order
    dest = torch.empty_like(dest_sorted)
    dest[order] = dest_sorted
    return capacity, (starts + counts).int(), source, dest


BACKWARD_TILE = 128      # the psum alignment of the grouped backward launches (the k-grouped kernel's K alignment)


def _grouped_backward(x, lids, droot, packed, weight_grads, grad_dtype=torch.float32):
    """``expert_rows_backward`` as grouped launches over all local experts, without a host synchronisation: one psum
    layout (an expert's rows in the batch's order, every expert starting at a multiple of 128, zero rows between),
    the forward's grouped kernel for g | u, two m-grouped BF16 launches for dh and dx (FP32 roots) and two k-grouped
    BF16 launches for the weight gradients (FP32 ``[G, ., .]``; an expert without rows gets zeros)."""
    dg = mm._dg()
    groups, width = packed.count, x.shape[1]
    inter = packed.down.k
    capacity, layout, source, dest = _stable_layout(lids, groups, BACKWARD_TILE)
    a, sa = mm.quantize(x.contiguous(), rows=source)                       # padding rows: zero codes
    gu = torch.zeros((capacity, packed.gate_up.n), dtype=torch.float32, device=x.device)
    dg.fp8_ue8m0_gemm_nt(a, sa, packed.gate_up.codes, packed.gate_up.scales, gu, num_segments=1, grouped_layout=layout,
                         m_alignment=BACKWARD_TILE, ensure_zero_padding=False)
    gate_up_q, down_q = packed.dequantized()
    dr = torch.zeros((capacity, width), dtype=torch.bfloat16, device=x.device)
    dr[dest] = droot.bfloat16()
    dh = torch.zeros((capacity, inter), dtype=torch.float32, device=x.device)
    dg.glm_bf16_grouped_dgrad(dr, down_q, dh, layout, BACKWARD_TILE)
    g, u = gu[:, :inter], gu[:, inter:]
    gc, uc = g.clamp(max=10.0), u.clamp(-10.0, 10.0)
    sig = torch.sigmoid(gc)
    d_gu = torch.cat([dh * uc * (sig * (1.0 + gc * (1.0 - sig))) * (g <= 10.0), dh * (gc * sig) * (u.abs() <= 10.0)], dim=1).bfloat16()
    dx_rows = torch.zeros((capacity, width), dtype=torch.float32, device=x.device)
    dg.glm_bf16_grouped_dgrad(d_gu, gate_up_q, dx_rows, layout, BACKWARD_TILE)
    dx = dx_rows.index_select(0, dest)
    if not weight_grads:
        return dx, None, None
    xq = mm.dequantize_rows(a, sa)
    hq = mm.dequantize_rows(*swiglu_quantize(gu))
    # the k-grouped kernel stores the gradient in the requested dtype: FP32 roots, or BF16 (one rounding of the root)
    d_gate_up = torch.empty((groups, 2 * inter, width), dtype=grad_dtype, device=x.device)
    d_down = torch.empty((groups, width, inter), dtype=grad_dtype, device=x.device)
    dg.glm_bf16_grouped_wgrad(d_gu, xq, d_gate_up, layout)
    dg.glm_bf16_grouped_wgrad(dr, hq, d_down, layout)
    return dx, d_gate_up, d_down


def expert_rows_backward(x, lids, droot, packed, *, alignment=None, weight_grads=True, grouped=True,
                         grad_dtype=torch.float32):
    """Straight-through backward of the single-rank expert program on a k = 1 batch, at BF16-operand /
    FP32-accumulation precision: ``x [n, H]`` BF16 rows, ``lids [n]`` their local experts, ``droot [n, H]`` the
    gradient of every row's root. Returns ``(dx [n, H] FP32, d_gate_up [G, 2I, H] FP32, d_down [G, H, I] FP32)``
    (the weight gradients None without ``weight_grads``).

    Operands are the forward's own, dequantized (the two quantizers and the BF16 rounding of the activation are
    passed straight through): ``Xq`` the activation codes of x, ``g | u`` the FP32 roots recomputed by the forward's
    kernel, ``Hq`` the dequantized codes of the activation, ``Wq`` the dequantized weights. With ``dR = BF16(droot)``:
        dh      = dR @ down_q                                      d_down    = dR^T @ Hq
        dg, du  = dh * clamp(u) * silu'(min(g, 10)) * [g <= 10],  dh * silu(min(g, 10)) * [|u| <= 10]
        dx      = BF16([dg | du]) @ gate_up_q                      d_gate_up = BF16([dg | du])^T @ Xq
    every product per expert on ``mm_sm100/general`` (``deepseek_v41_sm100.rows.dgrad`` / ``wgrad``: rows of an
    expert in the batch's order, the token axis of a weight gradient zero-padded to 64). ``dx`` of a row depends only
    on its own row, its ``droot`` row and its expert's weights (same bits in any batch, on any owner, at any EP
    degree); an expert's weight gradient depends on that expert's rows in order (the same at any EP degree when the
    owner receives them in global token order, as ``ep_fixed_order`` delivers them).

    ``grouped=True`` (default): grouped launches over all local experts, no host synchronisation
    (``_grouped_backward``; the vendored DeepGEMM's m-grouped / k-grouped BF16 kernels with FP32 roots).
    ``grad_dtype``: FP32 (the roots) or BF16: the grouped weight-gradient launches then store BF16 directly (one
    rounding of the FP32 root -- the bits of casting the FP32 gradient -- without the FP32 tensor and the cast pass).
    ``grouped=False``: one ``mm_sm100/general`` launch per expert (``deepseek_v41_sm100.rows``), the slower reference
    execution; the two agree to rounding (different kernels), not bit for bit."""
    from isoexec.ops.moe.deepseek_v41_sm100 import rows as per_expert

    n, groups, width = lids.shape[0], packed.count, x.shape[1]
    inter = packed.down.k
    if n == 0:
        zero = lambda *shape: torch.zeros(shape, dtype=torch.float32, device=x.device)
        return zero(0, width), (zero(groups, 2 * inter, width) if weight_grads else None), (zero(groups, width, inter) if weight_grads else None)
    from isoexec.ops.mm.deepgemm_sm100 import jit_warm
    jit_warm.note("glm_fp8_moe_bwd", groups=groups, hidden=width, inter=inter)
    if grad_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("weight gradients in FP32 or BF16")
    if grouped:
        return _grouped_backward(x.contiguous(), lids.long().contiguous(), droot, packed, weight_grads, grad_dtype)
    if alignment is None:
        alignment = alignment_for(n, groups)
    lids = lids.long().contiguous()
    sorted_l, order = torch.sort(lids, stable=True)           # expert-major, an expert's rows in the batch's order
    offsets = torch.cat([lids.new_zeros(1), torch.cumsum(torch.zeros(groups, dtype=torch.int64, device=x.device)
                                                         .scatter_add_(0, lids, torch.ones_like(lids)), 0)]).int()
    capacity, layout, source, dest = _stable_layout(lids, groups, alignment)
    a, sa = mm.quantize(x.contiguous(), rows=source)
    gu = torch.empty((capacity, packed.gate_up.n), dtype=torch.float32, device=x.device)
    mm._dg().fp8_ue8m0_gemm_nt(a, sa, packed.gate_up.codes, packed.gate_up.scales, gu, num_segments=1,
                               grouped_layout=layout, m_alignment=alignment, ensure_zero_padding=False)
    rows_of = dest[order]                                      # layout row of every sorted route
    gu = gu.index_select(0, rows_of)
    xq = mm.dequantize_rows(a, sa).index_select(0, rows_of)
    hq = mm.dequantize_rows(*swiglu_quantize(gu))
    gate_up_q, down_q = packed.dequantized()
    dr = droot.index_select(0, order).bfloat16()
    dh = per_expert.dgrad(dr, down_q, offsets)
    g, u = gu[:, :inter], gu[:, inter:]
    gc, uc = g.clamp(max=10.0), u.clamp(-10.0, 10.0)
    sig = torch.sigmoid(gc)
    d_gu = torch.cat([dh * uc * (sig * (1.0 + gc * (1.0 - sig))) * (g <= 10.0), dh * (gc * sig) * (u.abs() <= 10.0)], dim=1).bfloat16()
    dx = torch.empty((n, width), dtype=torch.float32, device=x.device)
    dx[order] = per_expert.dgrad(d_gu, gate_up_q, offsets)
    if not weight_grads:
        return dx, None, None
    return dx, per_expert.wgrad(d_gu, xq, offsets, groups).to(grad_dtype), per_expert.wgrad(dr, hq, offsets, groups).to(grad_dtype)
