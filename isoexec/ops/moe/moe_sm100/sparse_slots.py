"""Direct BF16 tensor-core projections of routed slots and a concurrent shared expert.

Each grid row evaluates an existing token/expert pair in the supplied policy tree.
The launch does not need a host histogram or a sort of the selected expert IDs.
"""
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait, libdevice
from triton.tools.tensor_descriptor import TensorDescriptor

TILE = 128
STAGES = 3


@triton.jit
def _project(X, WS, Ids, Out, Counters, Scores, Shared, Folded, K: tl.constexpr, WIDTH: tl.constexpr, FIELDS: tl.constexpr,
             LEAVES: tl.constexpr, SLOTS: tl.constexpr, ROUTED: tl.constexpr,
             ROUTED_INPUT: tl.constexpr, IDS_STRIDE: tl.constexpr, SHARED: tl.constexpr,
             FOLD: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    if ROUTED_INPUT:
        route, work = tl.program_id(0), tl.program_id(1)
    else:
        # Adjacent physical CTAs stream the same expert's contiguous gate or up
        # rows, including all its declared K leaves, before advancing to another
        # route. Each CTA retains its original K chain and FP32 output address.
        route = tl.program_id(1)
        work = tl.program_id(2) * tl.num_programs(0) + tl.program_id(0)
    token, slot = route // SLOTS, route % SLOTS
    gdc_wait()
    if SHARED:
        expert = ROUTED
    else:
        expert = tl.load(Ids + token * IDS_STRIDE + slot)
    tile = work % (WIDTH // BN)
    field_leaf = work // (WIDTH // BN)
    field, leaf = field_leaf // LEAVES, field_leaf % LEAVES
    col = tile * BN
    source = route if ROUTED_INPUT else token
    acc = tl.full((BN, 16), 0., tl.float32)
    start = leaf * (K // LEAVES)
    for step in range(K // LEAVES // BK):
        kk = start + step * BK
        w = WS.load([(expert * FIELDS + field) * WIDTH + col, kk])
        # The descriptor supplies the next 16 contiguous rows or zero padding at its
        # physical end. Only column zero is emitted; other input rows cannot contribute
        # to this token, including when they were routed to different experts.
        if ROUTED_INPUT:
            # Tensor-map padding bounds this operand to a single expert row.
            lanes = X.load([source, 0, kk]).reshape((16, BK))
        else:
            lanes = X.load([source, kk])
        acc = tl.dot(w, tl.trans(lanes), acc)
    result = tl.gather(acc, tl.full((BN, 1), 0, tl.int32), axis=1).reshape((BN,))
    base = ((route * FIELDS + field) * LEAVES + leaf) * WIDTH
    cols = col + tl.arange(0, BN)
    if not FOLD:
        gdc_launch_dependents()
    tl.store(Out + base + cols, result)
    if FOLD:
        # Only elect the CTA that sees all rounded roots. Floating-point arithmetic
        # below always follows slot order, independent of block completion order.
        tl.debug_barrier()
        counter = Counters + token * (WIDTH // BN) + tile
        previous = tl.atomic_add(counter, 1, sem="acq_rel", scope="gpu")
        if previous == SLOTS - 1:
            acc_w = tl.full((BN,), 0., tl.float32)
            for idx in tl.static_range(SLOTS):
                root = tl.load(Out + (token * SLOTS + idx) * WIDTH + cols, volatile=True).to(tl.float32)
                score = tl.load(Scores + token * SLOTS + idx)
                acc_w = acc_w + root * score
            shared = tl.load(Shared + token * WIDTH + cols).to(tl.float32)
            tl.store(Folded + token * WIDTH + cols, acc_w + shared)


@triton.jit
def _close_gate(Part, Hidden, Counters, WIDTH: tl.constexpr, LEAVES: tl.constexpr, BLOCK: tl.constexpr,
                RESET: tl.constexpr, SLOTS: tl.constexpr, OUTPUT_TILES: tl.constexpr, LIMIT: tl.constexpr):
    route = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if RESET:
        if (route % SLOTS == 0) & (tl.program_id(1) == 0):
            idx = tl.arange(0, triton.next_power_of_2(OUTPUT_TILES))
            tl.store(Counters + route // SLOTS * OUTPUT_TILES + idx, 0, idx < OUTPUT_TILES)
    p = Part + route * 2 * LEAVES * WIDTH + col
    gdc_wait()
    gate = tl.load(p, col < WIDTH, other=0.)
    up = tl.load(p + LEAVES * WIDTH, col < WIDTH, other=0.)
    if LEAVES == 2:
        gate += tl.load(p + WIDTH, col < WIDTH, other=0.)
        up += tl.load(p + (LEAVES + 1) * WIDTH, col < WIDTH, other=0.)
    gate = gate.to(tl.bfloat16).to(tl.float32)
    up = up.to(tl.bfloat16).to(tl.float32)
    gate = tl.where(gate > LIMIT, LIMIT, gate)
    up = tl.where(up < -LIMIT, -LIMIT, up)
    up = tl.where(up > LIMIT, LIMIT, up)
    silu = tl.div_rn(gate, 1. + libdevice.exp(-gate))
    gdc_launch_dependents()
    tl.store(Hidden + route * WIDTH + col, silu * up, col < WIDTH)


@dataclass
class SlotProjections:
    gate_up: TensorDescriptor
    down: TensorDescriptor
    shared_id: torch.Tensor
    hidden: int
    intermediate: int
    experts: int
    gate_leaves: int
    top_k: int
    limit: float
    shared_stream: torch.cuda.Stream

    @staticmethod
    def fills_projection_wave(hidden, intermediate, top_k, schedule, sms):
        """Both routed projections should expose a full wave of independent tensor-core tiles."""
        return (top_k * (hidden // TILE) >= sms
                and top_k * 2 * schedule.gate_segments * (intermediate // TILE) >= sms)

    @classmethod
    def bind(cls, gate_up, down, top_k, schedule, *, limit):
        banks, double_inter, hidden = gate_up.shape
        inter = double_inter // 2
        if (not schedule.weight_after_down or schedule.gate_segments not in (1, 2)
                or not 0 < top_k < banks or double_inter != 2 * inter
                or hidden % (TILE * schedule.gate_segments) or inter % TILE
                or tuple(down.shape) != (banks, hidden, inter) or gate_up.dtype != torch.bfloat16
                or down.dtype != gate_up.dtype or gate_up.device != down.device
                or not gate_up.is_contiguous() or not down.is_contiguous()):
            return None
        gate_desc = TensorDescriptor.from_tensor(gate_up.view(-1, hidden), [TILE, TILE])
        down_desc = TensorDescriptor.from_tensor(down.view(-1, inter), [TILE, TILE])
        # The statically known shared expert does not load a route ID.
        shared_id = torch.empty((1, 1), device=down.device, dtype=torch.int32)
        return cls(gate_desc, down_desc, shared_id, hidden, inter, banks - 1,
                   schedule.gate_segments, top_k, limit, torch.cuda.Stream(device=down.device))

    def with_router(self, x, route):
        """Fork the independent shared projection before routing and rejoin at the ordered fold."""
        if (x.ndim != 2 or x.shape[1] != self.hidden or x.dtype != torch.bfloat16
                or x.device != self.shared_id.device):
            raise ValueError("routed BF16 rows disagree with the prepared expert weights")
        x = x.contiguous()
        parent = torch.cuda.current_stream(x.device)
        self.shared_stream.wait_stream(parent)
        with torch.cuda.stream(self.shared_stream):
            shared = self._projections(x, self.shared_id, 1, shared_slot=True)
        ids, scores = route(x)
        if (ids.shape != (len(x), self.top_k) or scores.shape != ids.shape or ids.dtype != torch.int32
                or scores.dtype != torch.float32 or ids.device != x.device or scores.device != x.device):
            raise ValueError("each BF16 route requires an int32 expert ID and an FP32 score")
        out = self._projections(x, ids, self.top_k, shared_slot=False, scores=scores.contiguous(), shared=shared)
        shared.record_stream(parent)
        x.record_stream(self.shared_stream)
        return out

    def _projections(self, x, ids, slots, *, shared_slot, scores=None, shared=None):
        m = len(x)
        if ids.stride(1) != 1:
            ids = ids.contiguous()
        bn, bk = TILE, TILE
        r = m * slots
        part = torch.empty((r, 2, self.gate_leaves, self.intermediate), device=x.device, dtype=torch.float32)
        acts = x.new_empty((r, self.intermediate))
        roots = x.new_empty((r, self.hidden))
        fold = shared is not None
        counters = torch.empty((m, self.hidden // bn), device=x.device, dtype=torch.int32) if fold else ids
        out = torch.empty_like(x) if fold else roots
        if not fold:
            scores, shared = x, x
        _project[(self.gate_leaves * (self.intermediate // bn), r, 2)](
            TensorDescriptor.from_tensor(x, [16, bk]), self.gate_up, ids, part, counters, scores, shared, out,
            self.hidden, self.intermediate, 2, self.gate_leaves, slots, self.experts, False, ids.stride(0),
            shared_slot, False, bn, bk, num_stages=STAGES, launch_pdl=True)
        _close_gate[(r, triton.cdiv(self.intermediate, 256))](
            part, acts, counters, self.intermediate, self.gate_leaves, 256, fold, slots, self.hidden // bn, self.limit,
            enable_fp_fusion=False, launch_pdl=True)
        if fold:
            # The shared result is first read in the down kernel's final epilogue.
            # Do not delay the router or routed gate/up projection on the shared stream.
            torch.cuda.current_stream(x.device).wait_stream(self.shared_stream)
        _project[(r, self.hidden // bn)](
            TensorDescriptor.from_tensor(acts.view(r, 1, self.intermediate), [1, 16, bk]), self.down, ids, roots, counters, scores, shared, out,
            self.intermediate, self.hidden, 1, 1, slots, self.experts, True, ids.stride(0), shared_slot, fold,
            bn, bk, num_stages=STAGES, enable_fp_fusion=False, launch_pdl=True)
        return out
