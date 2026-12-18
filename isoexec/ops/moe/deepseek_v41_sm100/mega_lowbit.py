"""DeepSeek V4.1 Flash low-bit MoE forward on vendored DeepGEMM's canonical FP8xFP4 MegaMoE: native vLLM 0.33's
formats, quantization points and roundings (bit model: ``lowbit_reference``) under IsoExec's reduction order."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from . import mega as _mega
from .mega import _LocalGroup, check_expert_map, check_no_grad_pass, chunks, max_rows_per_rank, route_select, skip_rows

IMPLEMENTATION = "vendored_deepgemm_sm100_canonical_lowbit_mega_v1"
MMA_TYPE = "fp8xfp4"
PDL = False

#: Routed FC1 epilogue (``kIsoexecRoutedAct``): ``native`` = TRT-LLM-gen's; ``deepgemm`` = upstream's without the
#: weight, not native, only to compare the GEMMs bit for bit with unmodified DeepGEMM.
ROUTED_ACTS = {"deepgemm": 0, "native": 1}
#: Calls of at most this many rows (all ranks) run the replicated-input protocol where prepared (placement only).
REPLICATED_ROWS = 128


def _dg():
    return _mega._dg()


def _io():
    return _mega._io()


def check_geometry(E, H, I):
    _mega.check_geometry(E, H, I)
    if H % 128 or I % 128:
        raise ValueError("FP8xFP4 MegaMoE needs H % 128 == 0 and I % 128 == 0 (UE8M0 words of 4 x 32 columns)")


class Workspace(_mega.Workspace):
    """``mega.Workspace`` with an ``fp8xfp4`` symmetric buffer (own pool: the pool key has no MMA type)."""

    _POOLS: dict = {}
    mma_type = MMA_TYPE

    def __init__(self, group, device, num_experts, rows_per_rank, top_k, hidden, intermediate, *, fp32_returns=False,
                 replicated=False):
        check_geometry(num_experts, hidden, intermediate)
        if fp32_returns or replicated:
            raise ValueError("the FP8xFP4 MegaMoE buffer has the dispatch layout only (BF16 returns; the low-bit "
                             "replicated protocol runs on ReplicatedWorkspace)")
        super().__init__(group, device, num_experts, rows_per_rank, top_k, hidden, intermediate)


class ReplicatedWorkspace(Workspace):
    """The replicated-input protocol's workspace: own buffer (peers write its combine buffer without a barrier, safe
    only between replicated launches), no gather region; rows per rank = all rows of a call."""

    _POOLS: dict = {}
    out_region = False

    def replicated_block_m(self, rows: int) -> int:
        """The tile of a call of ``rows`` rows: the dispatch protocol's at the same rows (``rows / world`` per rank)."""
        return self.block_m(-(-rows // self.world))

    def replicated_geometries(self) -> list[int]:
        """The first row count of each distinct tile over the calls this workspace serves."""
        seen, out = set(), []
        for rows in range(1, min(REPLICATED_ROWS, self.cap) + 1):
            b = self.replicated_block_m(rows)
            if b not in seen:
                seen.add(b)
                out.append(rows)
        return out


@dataclass
class Packed:
    """MegaMoE operands: (weights, UE8M0 SF) per layer; routed ``l1`` [n, 2I, H/2] int8 (interleaved) / ``l2``
    [n, H, I/2]; shared ``sl1`` [2I, H] / ``sl2`` [H, I] E4M3. SF int32 MN-major, UTCCP-transposed."""
    l1: tuple
    l2: tuple
    sl1: tuple
    sl2: tuple


def _sf_words(s: torch.Tensor) -> torch.Tensor:
    """UE8M0 bytes [..., N, K/32] -> int32 [..., N, K/128] MN-major (byte j of word (n, c) is group 4c + j)."""
    s = s.view(torch.uint8)
    *outer, n, g = s.shape
    if g % 4:
        raise ValueError("UE8M0 scales must cover K in multiples of 128")
    w = s.reshape(*outer, n, g // 4, 4).movedim(-2, -3).contiguous()       # [..., K/128, N, 4]
    return w.view(torch.int32).squeeze(-1).transpose(-1, -2)


def _rows(s: torch.Tensor, n: int) -> torch.Tensor:
    """32x32 block scales [N/32, K/32] -> 1x32 per row [N, K/32] (each row repeats its block's byte: exact)."""
    return s.view(torch.uint8).repeat_interleave(32, dim=0)[:n]


def pack_shared(sw13, ss13, sw2, ss2) -> tuple:
    """The shared expert's operands: E4M3 weights, 32x32 UE8M0 scales broadcast to 1x32 rows (exact), re-laid."""
    sl1, sl2 = _dg().transform_weights_for_mega_moe(
        (sw13.view(torch.float8_e4m3fn), _sf_words(_rows(ss13, sw13.size(0)))),
        (sw2.view(torch.float8_e4m3fn), _sf_words(_rows(ss2, sw2.size(0)))))
    return (*sl1, *sl2)


def pack(w13, s13, w2, s2, sw13, ss13, sw2, ss2) -> Packed:
    """Checkpoint bytes -> MegaMoE operands; the L1 interleave moves whole rows, so codes go through it as int64."""
    (l1w, l1s), l2 = _dg().transform_weights_for_mega_moe((w13.view(torch.int8).view(torch.int64), _sf_words(s13)),
                                                          (w2.view(torch.int8), _sf_words(s2)))
    shared = pack_shared(sw13, ss13, sw2, ss2)
    return Packed((l1w.view(torch.int8), l1s), l2, shared[:2], shared[2:])


_ROUTED_ROWS: dict = {}


def _routed_rows(I: int, H: int, device) -> dict:
    """``{proj: (code rows, SF rows)}``: where ``pack`` puts each checkpoint row, read off the transform of row ids."""
    key = (I, H, str(device))
    rows = _ROUTED_ROWS.get(key)
    if rows is None:
        n13 = torch.arange(2 * I, dtype=torch.int32, device=device).view(1, 2 * I, 1)
        n2 = torch.arange(H, dtype=torch.int32, device=device).view(1, H, 1)
        (w13, sf13), (w2, sf2) = _dg().transform_weights_for_mega_moe((n13, n13), (n2, n2))

        def placed(src):            # packed row r holds checkpoint row src[r] -> the packed row of each checkpoint row
            src = src.reshape(-1).long()
            out = torch.empty_like(src)
            out[src] = torch.arange(src.numel(), device=src.device)
            return out
        w13, sf13, w2, sf2 = (placed(t) for t in (w13, sf13, w2, sf2))
        rows = _ROUTED_ROWS[key] = {"w1": (w13[:I], sf13[:I]), "w3": (w13[I:], sf13[I:]), "w2": (w2, sf2)}
    return rows


class RoutedSlot:
    """One routed expert projection's checkpoint codes or scales inside packed operands, written and read in place at
    ``pack``'s rows (graph addresses stay valid)."""

    def __init__(self, p: Packed, i: int, proj: str, leaf: str, dtype: torch.dtype):
        if proj not in ("w1", "w3", "w2") or leaf not in ("weight", "scale"):
            raise ValueError(f"no routed slot {proj}.{leaf}")
        codes, sf = p.l2 if proj == "w2" else p.l1
        H, I = p.l2[0].shape[1], p.l2[0].shape[2] * 2
        self.target = (codes if leaf == "weight" else sf)[i]
        self.rows = _routed_rows(I, H, codes.device)[proj][leaf == "scale"]
        n, k = (H, I) if proj == "w2" else (I, H)
        self.shape = (n, k // 2) if leaf == "weight" else (n, k // 32)
        self.dtype = dtype

    @torch.no_grad()
    def write(self, tensor: torch.Tensor) -> None:
        if tuple(tensor.shape) != self.shape or tensor.element_size() != 1:
            raise ValueError(f"a routed slot takes {self.shape} bytes, got {tuple(tensor.shape)} {tensor.dtype}")
        src = tensor.to(self.target.device).contiguous().view(torch.uint8)
        if self.target.dtype == torch.int32:                  # UE8M0 words: byte j of word c is group 4c + j
            src = src.view(self.shape[0], -1, 4).view(torch.int32).squeeze(-1)
        self.target.index_copy_(0, self.rows, src.view(self.target.dtype))

    @torch.no_grad()
    def read(self) -> torch.Tensor:
        out = self.target.index_select(0, self.rows).contiguous()
        return out.view(torch.uint8).view(self.shape).view(self.dtype)


def _check_ops(ws: Workspace, p: Packed):
    nl, I, H = ws.E // ws.world, ws.intermediate, ws.hidden
    if tuple(p.l1[0].shape) != (nl, 2 * I, H // 2) or tuple(p.l2[0].shape) != (nl, H, I // 2):
        raise ValueError(f"routed operands must be E2M1 [{nl}, 2I, H/2] / [{nl}, H, I/2]")
    if tuple(p.sl1[0].shape) != (2 * I, H) or tuple(p.sl2[0].shape) != (H, I):
        raise ValueError("shared operands must be E4M3 [2I, H] / [H, I]")
    for t in (*p.l1, *p.l2, *p.sl1, *p.sl2):
        if t.device != ws.device or t.data_ptr() % 16:
            raise ValueError("MegaMoE operands must be 16-byte aligned, on the workspace device")


def _routed_act(routed_act) -> int:
    if routed_act not in ROUTED_ACTS:
        raise ValueError(f"routed_act must name a program of ROUTED_ACTS {sorted(ROUTED_ACTS)}, got {routed_act!r}")
    return ROUTED_ACTS[routed_act]


def _no_shared_sf(ws: Workspace) -> torch.Tensor:
    """prep's shared-expert SF operand of a workspace without the shared expert: empty, MN-major ``[0, H/128]``."""
    t = ws.__dict__.get("_no_shared_sf")
    if t is None:
        t = ws.__dict__["_no_shared_sf"] = torch.empty((ws.hidden // 128, 0), dtype=torch.int32, device=ws.device).t()
    return t


def _call(ws: Workspace, rows_n, x, ids, weights, p: Packed, limit, act: int, y=None):
    """One MegaMoE launch on exactly ``rows_n`` rows per rank (real rows first, then padding) into ``y [rows_n, H]``."""
    dg, buf = _dg(), ws.buffer
    real = x.size(0)
    block = ws.block_m(rows_n)
    key = (block, act)
    if key not in ws.compiled and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(f"low-bit MegaMoE: warm the block_m={block} geometry ({rows_n} rows) before CUDA graph "
                           "capture")
    if y is None:
        y = torch.empty((rows_n, ws.hidden), dtype=torch.bfloat16, device=ws.device)
    if real and ids.dtype != torch.int32:
        raise TypeError("low-bit MegaMoE prep takes the router's int32 ids")
    if not real:
        x = torch.empty((0, ws.hidden), dtype=torch.bfloat16, device=ws.device)
        ids, weights = buf.x[:0], buf.x[:0]
    shared = ws.num_shared > 0
    _io().prep_mxfp8(x, ids, weights, ws.top_k, rows_n, block, buf.x, buf.x_sf, buf.topk_idx, buf.topk_weights,
                     buf.shared_l1_acts_sf if shared else _no_shared_sf(ws), ws.counter, PDL)
    prev = dg.get_pdl()
    dg.set_pdl(PDL)
    try:
        dg.fp8_fp4_mega_moe(y, p.l1, p.l2, buf, shared_l1_weights=p.sl1 if shared else None,
                            shared_l2_weights=p.sl2 if shared else None,
                            activation_clamp=float(limit), isoexec_canonical=True, isoexec_routed_act=act)
    finally:
        dg.set_pdl(prev)
    ws.compiled.add(key)
    return y


def warm(ws: Workspace, p: Packed, limit, *, routed_act="native"):
    """Compile every tile geometry outside capture on all-padding rows (COLLECTIVE at EP > 1, like ``mega.warm``)."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("warm low-bit MegaMoE outside CUDA graph capture")
    act = _routed_act(routed_act)
    _check_ops(ws, p)
    with torch.no_grad():
        for n in ws.geometries():
            if (ws.block_m(n), act) not in ws.compiled:
                _call(ws, n, ws.buffer.x[:0], None, None, p, limit, act)
    torch.cuda.synchronize(ws.device)
    ws.warmed = True


def experts(ws: Workspace, x, ids, weights, p: Packed, *, limit, routed_act="native", width=None, out_rows=None):
    """MegaMoE over routed rows; every EP rank passes the same ``width >= n``; ``out_rows=M``: the reassembled
    replicated ``[M, H]`` (``mega.experts``)."""
    act = _routed_act(routed_act)
    n = x.size(0)
    width = n if width is None else int(width)
    if width < n or (ws.world > 1 and width < 1):
        raise ValueError("MegaMoE width must cover this rank's rows")
    if x.dtype != torch.bfloat16 or x.size(-1) != ws.hidden or (n and ids.size(1) < ws.top_k):
        raise ValueError("MegaMoE call disagrees with its prepared geometry")
    _check_ops(ws, p)
    gather = out_rows is not None
    if gather and ws.world == 1:
        raise ValueError("the replicated gather reassembles home slices at EP > 1")
    if width == 0:
        return x.new_empty((0, ws.hidden))
    x = x.contiguous()
    out = torch.empty((out_rows, ws.hidden), dtype=torch.bfloat16, device=ws.device) if gather else None
    outs, start = [], 0
    for per in chunks(width, ws.cap):
        take = max(0, min(n, start + per) - start)
        sl = slice(start, start + take)
        y = _call(ws, per, x[sl], ids[sl] if take else None, weights[sl] if take else None, p, limit, act,
                  y=ws.out.y[:per] if gather else None)
        if gather:
            _io().gather(ws.out.ptrs, ws.rank, ws.out.flags_off, ws.out.y_off, ws.counter, start, per, out, PDL)
        else:
            outs.append(y[:take])
        start += per
    if gather:
        return out
    return outs[0] if len(outs) == 1 else torch.cat(outs, 0)


def _call_replicated(ws: ReplicatedWorkspace, x, ids, weights, p: Packed, limit, act: int):
    """One replicated-input launch on ALL ``x [m, H]`` rows of the call (the same rows on every rank) -> ``[m, H]``."""
    dg, buf = _dg(), ws.buffer
    m = x.size(0)
    block = ws.replicated_block_m(m)
    key = (block, act)
    if key not in ws.compiled and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(f"low-bit MegaMoE: warm the replicated block_m={block} geometry ({m} rows) before CUDA "
                           "graph capture")
    if ids.dtype != torch.int32:
        raise TypeError("low-bit MegaMoE prep takes the router's int32 ids")
    y = torch.empty((m, ws.hidden), dtype=torch.bfloat16, device=ws.device)
    _io().prep_mxfp8(x, ids, weights, ws.top_k, m, block, buf.x, buf.x_sf, buf.topk_idx, buf.topk_weights,
                     buf.shared_l1_acts_sf, ws.counter, PDL)
    prev = dg.get_pdl()
    dg.set_pdl(PDL)
    try:
        dg.fp8_fp4_mega_moe(y, p.l1, p.l2, buf, shared_l1_weights=p.sl1, shared_l2_weights=p.sl2,
                            activation_clamp=float(limit), isoexec_canonical=True, isoexec_routed_act=act,
                            isoexec_replicated=True)
    finally:
        dg.set_pdl(prev)
    ws.compiled.add(key)
    return y


def warm_replicated(ws: ReplicatedWorkspace, p: Packed, limit, *, routed_act="native"):
    """``warm`` for the replicated-input protocol: every tile geometry on rows routed to no expert. COLLECTIVE."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("warm low-bit MegaMoE outside CUDA graph capture")
    act = _routed_act(routed_act)
    _check_ops(ws, p)
    with torch.no_grad():
        for m in ws.replicated_geometries():
            if (ws.replicated_block_m(m), act) not in ws.compiled:
                x = torch.zeros((m, ws.hidden), dtype=torch.bfloat16, device=ws.device)
                ids = torch.full((m, ws.top_k), -1, dtype=torch.int32, device=ws.device)
                # explicit FP32: vLLM loads the model under a BF16 default dtype
                weights = torch.zeros((m, ws.top_k), dtype=torch.float32, device=ws.device)
                _call_replicated(ws, x, ids, weights, p, limit, act)
    torch.cuda.synchronize(ws.device)
    ws.warmed = True


def experts_replicated(ws: ReplicatedWorkspace, x, ids, weights, p: Packed, *, limit, routed_act="native"):
    """Replicated-input MegaMoE: every rank holds all rows and routes; bitwise ``experts(..., out_rows=m)``."""
    act = _routed_act(routed_act)
    m = x.size(0)
    if not isinstance(ws, ReplicatedWorkspace) or ws.world < 2:
        raise ValueError("experts_replicated needs a replicated-input workspace of an EP group")
    if not 1 <= m <= min(REPLICATED_ROWS, ws.cap):
        raise ValueError(f"the replicated-input protocol serves 1..{min(REPLICATED_ROWS, ws.cap)} rows, got {m}")
    if x.dtype != torch.bfloat16 or x.size(-1) != ws.hidden or ids.size(0) != m or ids.size(1) < ws.top_k:
        raise ValueError("MegaMoE call disagrees with its prepared geometry")
    _check_ops(ws, p)
    return _call_replicated(ws, x.contiguous(), ids, weights, p, limit, act)


def expert_outputs(ws: Workspace, n: int) -> torch.Tensor:
    """The last call's unweighted BF16 expert outputs ``[k + s, n, H]`` (slot k: shared; id -1: stale), a view of the
    combine buffer valid until the next call (single-chunk calls only)."""
    buf, k, H, cap, s = ws.buffer.buffer, ws.top_k, ws.hidden, ws.cap, ws.num_shared
    nbytes = (k + s) * cap * H * 2
    total = int(_dg()._C.get_symm_buffer_size_for_mega_moe(ws.world, ws.E, cap, k, H, ws.intermediate, MMA_TYPE,
                                                            "swiglu", s)[0])
    if n > cap or total > buf.numel():
        raise ValueError("expert_outputs: the call exceeds the workspace")
    return buf[total - nbytes:total].view(torch.bfloat16).view(k + s, cap, H)[:, :n]


__all__ = ["IMPLEMENTATION", "MMA_TYPE", "Packed", "REPLICATED_ROWS", "ROUTED_ACTS", "ReplicatedWorkspace", "RoutedSlot",
           "Workspace", "check_expert_map", "check_geometry", "check_no_grad_pass", "chunks", "expert_outputs", "experts",
           "experts_replicated", "max_rows_per_rank", "pack", "pack_shared", "route_select", "skip_rows", "warm",
           "warm_replicated"]
