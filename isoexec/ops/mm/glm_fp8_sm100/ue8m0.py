"""The GLM FP8 projection with power-of-two scales on the block-scaled tensor-core chain (production path).

Reducer ``mxchain32.e4m3_e4m3.ue8m0`` (``reference_ue8m0.py`` is the
independent statement of every step in integer / binary64 arithmetic):

weights (once, at load; ``requantize``)
    For every 128 x 128 block of the checkpoint: ``d = RN32(value(code) * s)`` with the checkpoint's FP32 block
    multiplier ``s``; ``amax = max(max |d|, 1e-4)``; ``r = RN32(amax / 448)``; the block's scale is the smallest power
    of two ``2^e >= r`` (UE8M0 byte ``e + 127``); the new code is ``RN_E4M3(d * 2^-e)`` (nearest, ties to even).
    This is what native vLLM does at load for DeepGEMM on SM100 (``requant_weight_ue8m0_inplace``).

activations (per call; ``quantize``)
    For every row and every 128 channels of the BF16 input: ``amax = max(max |x|, 1e-4)``;
    ``r = RN32(amax * RN32(1 / 448))``; scale ``2^e`` = the smallest power of two ``>= r``;
    code ``RN_E4M3(x * 2^-e)`` (the scaling is exact).

segment (the reducer)
    One chain over the segment's K positions in ascending order, 32 positions a step:
    ``D <- tcgen05.mma kind::mxf8f6f4.block_scale (D, A[32], 2^ea, B[32], 2^eb)``, the first step not accumulating
    (``D = +0``). ``ea`` is the row's activation exponent and ``eb`` the weight block's exponent of the step's
    128-group. The step's arithmetic is ``reference_ue8m0.tc05_step``.

merge
    The policy's segments (``ProjectionSchedule``; equal lengths, whole 128-groups) are merged by the balanced
    adjacent-pair FP32 tree, lower K on the left, inside the kernel; K shards by ``ops.merge_partials``. The complete
    projection may round the FP32 root once to BF16.

The kernel is the vendored DeepGEMM SM100 FP8 GEMM (``impls/sm100_fp8_fp4_gemm_1d1d.cuh``) with the IsoExec segment
tree. Tiles, clusters and swap-AB are chosen from the static shape and never change a value: every output element
keeps the chain above. Warm up each shape before CUDA graph capture (the kernel is JIT-compiled per shape).
"""
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from .ops import _device


def _dg():
    from isoexec.ops._vendor.deep_gemm import load
    return load()


@triton.jit
def _quantize_ue8m0(X, Rows, Codes, Scales, M, K: tl.constexpr, SF_STRIDE, HAS_ROWS: tl.constexpr):
    # One program: one output row and four 128-channel groups (one packed int32 of UE8M0 bytes)
    out_row = tl.program_id(0)
    pack = tl.program_id(1)
    groups: tl.constexpr = K // 128
    src_row = out_row
    if HAS_ROWS:
        src_row = tl.load(Rows + out_row).to(tl.int32)
    g = pack * 4 + tl.arange(0, 4)
    k = g[:, None] * 128 + tl.arange(0, 128)[None, :]
    inside = (g[:, None] < groups) & (k >= 0)
    x = tl.load(X + src_row.to(tl.int64) * K + k, inside & (src_row >= 0), 0.).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1.e-4)
    raw = amax * (1. / 448.)
    bits = raw.to(tl.int32, bitcast=True)
    # The smallest power of two >= raw: its biased exponent is raw's, plus one when raw has mantissa bits
    byte = ((bits >> 23) & 0xff) + ((bits & 0x7fffff) != 0).to(tl.int32)
    inverse = ((254 - byte) << 23).to(tl.float32, bitcast=True)
    q = x * inverse[:, None]
    tl.store(Codes + out_row.to(tl.int64) * K + k, tl.minimum(448., tl.maximum(-448., q)), inside)
    byte = tl.where(g < groups, byte, 0)
    packed = tl.sum(byte << (8 * tl.arange(0, 4)), axis=0)
    tl.store(Scales + pack.to(tl.int64) * SF_STRIDE + out_row, packed)


def packed_scales(rows, k, device):
    """Zeroed int32 ``[rows, ceil(K / 512)]`` in the kernel's layout: MN-major, row stride 1, TMA-aligned."""
    aligned = -(-rows // 4) * 4
    packs = -(-k // 512)
    # whole aligned columns are allocated and zeroed: padding rows are scale bytes 0
    return torch.zeros(aligned * packs, dtype=torch.int32, device=device).as_strided((rows, packs), (1, aligned))


def quantize(x, *, rows=None, out=None, glue="native"):
    """BF16 ``[M, K]`` -> E4M3 codes ``[R, K]`` and packed UE8M0 scales (see ``packed_scales``).

    With ``rows`` (int32/int64 ``[R]``): output row r encodes input row ``rows[r]``; a negative entry gives a zero
    row (codes +0, scale exponent of the 1e-4 floor). Without it R = M and row r encodes row r. ``out = (codes, scales)`` reuses buffers.
    """
    _device(x)
    if x.ndim != 2 or x.dtype != torch.bfloat16 or x.shape[1] < 128 or x.shape[1] % 128:
        raise ValueError("expected BF16 [M,K] and K divisible by 128")
    m, k = x.shape
    count = m if rows is None else rows.shape[0]
    if glue == "native" and out is None:
        # the same program as the Triton kernel below, launched by the vendored DeepGEMM host (no Python JIT path)
        return _dg().glm_fp8_quantize(x.contiguous(), None if rows is None else rows.int().contiguous())
    if out is None:
        codes = torch.empty((count, k), device=x.device, dtype=torch.float8_e4m3fn)
        scales = packed_scales(count, k, x.device)
    else:
        codes, scales = out
    if count:
        _quantize_ue8m0[(count, -(-k // 512))](x.contiguous(), rows, codes, scales, m, k, scales.stride(1),
                                               rows is not None, num_warps=1, enable_fp_fusion=False)
    return codes, scales


def scale_bytes(scales, k):
    """UE8M0 bytes ``[rows, K / 128]`` (uint8) of packed scales, for references and probes."""
    rows, packs = scales.shape
    words = scales.contiguous().view(rows, packs, 1)
    shifts = torch.arange(0, 32, 8, device=scales.device).view(1, 1, 4)
    return ((words >> shifts) & 0xff).to(torch.uint8).view(rows, packs * 4)[:, :k // 128]


def _ceil_pow2_byte(raw):
    bits = raw.contiguous().view(torch.int32)
    return ((bits >> 23) & 0xff) + ((bits & 0x7fffff) != 0).int()


@dataclass(frozen=True)
class Ue8m0Weight:
    """A requantized weight: codes ``[N, K]`` (or ``[G, N, K]``), UE8M0 bytes per 128 x 128 block, and the scales
    in the kernel's layout (one row per weight row)."""
    codes: torch.Tensor
    exponents: torch.Tensor      # uint8 [.., N / 128, K / 128]
    scales: torch.Tensor         # int32 [.., N, ceil(K / 512)], MN-major

    @property
    def n(self):
        return self.codes.shape[-2]

    @property
    def k(self):
        return self.codes.shape[-1]

    def dequantized(self):
        """The forward's weight operand as BF16 ``[.., N, K]`` (``code * 2^e``: exact in BF16), built once and kept:
        the weight the straight-through backward differentiates."""
        cached = self.__dict__.get("_dequantized")
        if cached is None:
            scale = ((self.exponents.int()) << 23).view(torch.float32)
            scale = scale.repeat_interleave(128, dim=-2).repeat_interleave(128, dim=-1)
            cached = (self.codes.float() * scale).bfloat16().contiguous()
            object.__setattr__(self, "_dequantized", cached)
        return cached

    def transposed(self):
        """``W^T`` as an FP8 weight ``[K, N]`` (same codes and block exponents, transposed), built once and kept:
        the operand of ``project_backward``."""
        cached = self.__dict__.get("_transposed")
        if cached is None:
            if self.codes.ndim != 2:
                raise ValueError("transpose of a plain weight")
            exponents = self.exponents.t().contiguous()
            cached = Ue8m0Weight(self.codes.t().contiguous(), exponents, pack_weight_scales(exponents))
            object.__setattr__(self, "_transposed", cached)
        return cached

    def k_shard(self, rank, degree):
        """The K shard ``rank`` of ``degree`` (whole packed scale words)."""
        k = self.k // degree
        if self.codes.ndim != 2 or self.k % degree or k % 512:
            raise ValueError("K shards hold whole packed scale words (512 channels)")
        return Ue8m0Weight(self.codes[:, rank * k:(rank + 1) * k].contiguous(),
                           self.exponents[:, rank * k // 128:(rank + 1) * k // 128].contiguous(),
                           pack_weight_scales(self.exponents[:, rank * k // 128:(rank + 1) * k // 128]))


def pack_weight_scales(exponents):
    """UE8M0 bytes ``[.., N / 128, K / 128]`` -> the kernel's layout, one row per weight row."""
    *lead, blocks, groups = exponents.shape
    packs = -(-groups // 4)
    padded = torch.zeros((*lead, blocks, packs * 4), dtype=torch.int32, device=exponents.device)
    padded[..., :groups] = exponents.int()
    shifts = torch.arange(0, 32, 8, device=exponents.device)
    words = (padded.view(*lead, blocks, packs, 4) << shifts).sum(-1).int()
    words = words.repeat_interleave(128, dim=-2)                      # [.., N, packs]
    n = blocks * 128
    aligned = -(-n // 4) * 4
    if len(lead) > 1:
        raise ValueError("at most one leading (group) dimension")
    count = lead[0] if lead else 1
    out = torch.zeros(count * packs * aligned, dtype=torch.int32, device=exponents.device)
    out = out.as_strided((*lead, n, packs), ((packs * aligned, 1, aligned) if lead else (1, aligned)))
    out.copy_(words)
    return out


def requantize(w, s):
    """Checkpoint E4M3 codes ``[.., N, K]`` and FP32 block multipliers ``[.., N / 128, K / 128]`` -> ``Ue8m0Weight``
    (the load-time step of the reducer; see the module docstring). N and K are multiples of 128."""
    if w.dtype != torch.float8_e4m3fn or s.dtype != torch.float32 or w.shape[-1] % 128 or w.shape[-2] % 128:
        raise ValueError("expected E4M3 codes with whole 128 x 128 blocks and FP32 block scales")
    *lead, n, k = w.shape
    if tuple(s.shape) != (*lead, n // 128, k // 128):
        raise ValueError("block scales differ from the weight's 128 x 128 blocks")
    return _requantize_blocks(w.float().view(*lead, n // 128, 128, k // 128, 128) * s.view(*lead, n // 128, 1, k // 128, 1))


def requantize_master(master):
    """Master weights ``[.., N, K]`` (BF16 or FP32, N and K multiples of 128) -> ``Ue8m0Weight``: THE function that
    derives the forward's FP8 operands from master weights, called by the trainer after an optimizer step and by the
    engine after a weight sync. Per 128 x 128 block of ``d = FP32(master)`` (exact): ``amax = max(max |d|, 1e-4)``,
    scale ``2^e`` = the smallest power of two ``>= RN32(amax / 448)``, code ``RN_E4M3(d * 2^-e)``. Deterministic
    (elementwise and block maxima only), so equal masters give equal bytes on every rank and host; and
    ``requantize(w, s) == requantize_master(RN32(value(w) * s))``: a master initialised to the dequantized
    checkpoint (FP32) reproduces the load-time operands."""
    if master.dtype not in (torch.bfloat16, torch.float32) or master.shape[-1] % 128 or master.shape[-2] % 128:
        raise ValueError("expected BF16 / FP32 master weights with whole 128 x 128 blocks")
    *lead, n, k = master.shape
    return _requantize_blocks(master.detach().float().view(*lead, n // 128, 128, k // 128, 128))


def _requantize_blocks(blocks):
    *lead, nb, _, kb, _ = blocks.shape
    n, k = nb * 128, kb * 128
    amax = blocks.abs().amax(dim=(-3, -1), keepdim=True).clamp(min=1e-4)
    byte = _ceil_pow2_byte(amax / 448.)
    inverse = ((254 - byte) << 23).view(torch.float32)
    codes = (blocks * inverse).to(torch.float8_e4m3fn).view(*lead, n, k).contiguous()
    exponents = byte.view(*lead, n // 128, k // 128).to(torch.uint8)
    return Ue8m0Weight(codes, exponents, pack_weight_scales(exponents))


def project_codes(a, sa, weight, *, schedule, tp_degree=1, dtype=torch.float32, out=None):
    """Execute the compiled segments on this K shard: ``a`` / ``sa`` from ``quantize``, ``weight`` a ``Ue8m0Weight``
    (of the shard). A K shard returns its FP32 root (merge with ``ops.merge_partials``); the complete projection may
    round to BF16 at the root."""
    _device(a)
    if a.ndim != 2 or weight.codes.ndim != 2 or a.shape[1] != weight.k or a.dtype != torch.float8_e4m3fn:
        raise ValueError("expected E4M3 A[M,K] and W[N,K]")
    segments = schedule.local_segments(weight.n, weight.k, tp_degree)
    if tp_degree > 1 and dtype != torch.float32:
        raise ValueError("cast after merging the FP32 K shards")
    return _project_local_codes(a, sa, weight, segments=segments, dtype=dtype, out=out)


def _project_local_codes(a, sa, weight, *, segments, dtype=torch.float32, out=None):
    """Run the local projection with the segment count supplied by its owning numerical program."""
    m, k = a.shape
    n = weight.n
    if dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("FP32 or BF16 output")
    if out is None:
        out = torch.empty((m, n), dtype=dtype, device=a.device)
    elif out.shape != (m, n) or out.dtype != dtype or out.device != a.device or not out.is_contiguous():
        raise ValueError("out must be a contiguous [M,N] tensor of the requested dtype")
    if m and n:
        from isoexec.ops.mm.deepgemm_sm100 import jit_warm
        jit_warm.note("glm_fp8_proj", n=n, k=k, segments=segments, dtype=str(dtype).removeprefix("torch."))
        _dg().fp8_ue8m0_gemm_nt(a, sa, weight.codes, weight.scales, out, num_segments=segments)
    return out


def project(x, weight, *, schedule, tp_degree=1, dtype=torch.float32, out=None):
    """Project BF16 rows with a requantized weight."""
    a, sa = quantize(x)
    return project_codes(a, sa, weight, schedule=schedule, tp_degree=tp_degree, dtype=dtype, out=out)


def tp_merge(local_root, group=None):
    """Complete the fixed tree across the K shards of a TP group: every rank passes its FP32 shard root (what
    ``project(..., tp_degree=size)`` returns: the subtree of its segments); the roots are gathered in rank order
    (``all_gather``: bytes only, nothing is reduced in transit) and merged by the adjacent-pair tree. Every rank
    returns the complete FP32 root; round to BF16 afterwards if wanted."""
    import torch.distributed as dist

    from .ops import merge_partials
    if local_root.dtype != torch.float32:
        raise ValueError("K shards are merged in FP32")
    size = dist.get_world_size(group)
    parts = [torch.empty_like(local_root) for _ in range(size)]
    dist.all_gather(parts, local_root.contiguous(), group=group)
    return merge_partials(torch.stack(parts))


def dequantize_rows(codes, scales):
    """Activation codes and packed scales (``quantize``) -> the forward's activation operand as BF16 (exact)."""
    k = codes.shape[1]
    scale = (scale_bytes(scales, k).int() << 23).view(torch.float32).repeat_interleave(128, dim=1)
    return (codes.float() * scale).bfloat16()


def _general():
    from isoexec.ops.mm.mm_sm100.general import ops as general
    return general


def project_backward(dy, weight, x=None):
    """Straight-through backward of the projection at BF16-operand / FP32-accumulation precision.

    ``dX = dY @ Wq`` (FP32 ``[M, K]``) and, with ``x`` (the forward's BF16 input rows), ``dW = dY^T @ Xq`` (FP32
    ``[N, K]``), where ``Wq`` / ``Xq`` are the forward's dequantized operands (``weight.dequantized()``,
    ``dequantize_rows(*quantize(x))``: the quantizers are passed straight through) and ``dY`` is rounded once to
    BF16. Both products run on ``mm_sm100/general`` (deterministic, no atomics; one K chain or its K-segment tree
    per output). ``dX`` rows are independent: the same bits in any batch. ``dW`` reduces over the batch's rows in
    row order (token axis zero-padded to 64): deterministic for a batch, a function of the batch by definition.
    The backward does not follow the forward's segment schedule; under TP every rank computes its own K shard of
    both. Returns ``(dX, dW or None)``."""
    if dy.ndim != 2 or dy.shape[1] != weight.n:
        raise ValueError("expected dY[M,N]")
    general = _general()
    dyb = dy.bfloat16().contiguous()
    dx = general.bmm(dyb.unsqueeze(0), weight.dequantized().unsqueeze(0), out_dtype=torch.float32)[0]
    if x is None:
        return dx, None
    xq = dequantize_rows(*quantize(x))
    pad = (-dyb.shape[0]) % 64
    if pad:
        dyb = torch.cat((dyb, dyb.new_zeros((pad, dyb.shape[1]))), 0)
        xq = torch.cat((xq, xq.new_zeros((pad, xq.shape[1]))), 0)
    dw = general.bmm(dyb.t().unsqueeze(0), xq.contiguous().unsqueeze(0), out_dtype=torch.float32)[0]
    return dx, dw


class _Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, master, weight, schedule, tp_degree, dtype):
        ctx.weight, ctx.x = weight, x.detach()
        ctx.dtypes = (x.dtype, master.dtype)
        return project(ctx.x, weight, schedule=schedule, tp_degree=tp_degree, dtype=dtype)

    @staticmethod
    def backward(ctx, dy):
        need_dw = ctx.needs_input_grad[1]
        dx, dw = project_backward(dy, ctx.weight, ctx.x if need_dw else None)
        return dx.to(ctx.dtypes[0]), (dw.to(ctx.dtypes[1]) if need_dw else None), None, None, None, None


def project_train(x, master, weight, *, schedule, tp_degree=1, dtype=torch.float32):
    """``project`` with autograd. ``master``: the trainer's weight (BF16 / FP32 ``[N, K]``, the tensor that receives
    the gradient); ``weight = requantize_master(master)``, refreshed by the caller after every optimizer step (the
    engine derives the same bytes from the synced master with the same function, so the forward's bits are the
    engine's). Gradients: ``project_backward`` (``x`` and ``master``)."""
    return _Project.apply(x, master, weight, schedule, tp_degree, dtype)
