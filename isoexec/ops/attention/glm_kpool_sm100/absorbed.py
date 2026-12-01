"""The absorbed (ABS) program of GLM-5.3's NoPE sparse attention -- the ONLY attention program (README section 3).

Per row and head, with ``W = kv_b_proj.weight`` ``[H*512, 512]`` (head h: rows ``512h .. 512h+255`` = W_k, rows
``512h+256 .. 512h+511`` = W_v) and the shared latent ``c`` (kv_a_layernorm output, 512 wide):

  1. ``q_abs = bf16(W_k^T q)``           head_gemm: per element C = +0 then the ascending K16 steps over 256 dims, one RN
                                          cast (policy: one segment; tcgen05 or mma.sync schedule, identical bytes)
  2. ``o_lat, lse = leaf(q_abs, c, list, scale = 1/16)``
                                          sparse_sm100's dual-rail leaf over the row's member list (the selector's
                                          ascending latent rows, -1 padded to ``schedule.KCAP`` = 2112 = 33 blocks of
                                          64, one continued chain: policy rule 1)
  3. ``out = bf16(W_v o_lat)``           head_gemm over the 512 latent dims

Engine prefill, chunked prefill, decode and the trainer's full sequence all launch exactly this, and every step is a
function of the row's own inputs only, so a position's bits do not depend on its call, its batch or the rank's head
count (``tests/test_absorbed_gpu.py``). There is no projected-key program and no program tag.

The latent is bf16 ``[S, 512]`` (recipe ``sm100_glm_kpool_abs_v3``) or the V4.1 FP8 cache, 528-byte records
(``sm100_glm_kpool_abs_fp8_v3``: per-token quantizer, the leaf dequantizes exactly in shared memory).

Backward (deterministic, no atomics): sparse_sm100's sparse backward for (dq_abs, dc), head_gemm for dq and do_lat,
``wgrad`` (rows in ascending chunks, one chain per element) for dW_k and dW_v.
"""

from __future__ import annotations

import torch

from ._extension import extension
from .schedule import KCAP
from .spec import D_HEAD, D_LAT

SCALE = D_HEAD ** -0.5
PAGE = 64            #: fp8 cache page (tokens)
FP8_BYTES = 528      #: V4.1 fp8 token: 512 e4m3 + 16 ue8m0 (block 32)

#: head_gemm schedule: "tc" (tcgen05, default) or "mma" (mma.sync) -- execution variants, identical bits
HEAD_GEMM_SCHEDULE = "tc"


def _abs():
    return extension("abs")


def head_gemm(x, w, hs, roff, n, nk, *, schedule=None, nc=0):
    """``Y[r, h, :n] = bf16(X[r, h] @ W_h)``: one K16 chain from +0 per element (csrc/absorb.cu). ``W_h(k, n)`` is
    ``W[(h*hs + roff + k), n]`` (``nk=False``) or ``W[(h*hs + roff + n), k]`` (``nk=True``)."""
    ext = _abs()
    if (schedule or HEAD_GEMM_SCHEDULE) == "tc":
        return ext.head_gemm_tc(x, w, hs, roff, n, nk, nc)
    return ext.head_gemm(x, w, hs, roff, n, nk)


def canon_lists(table, base, lo, hi):
    """``table`` int32 [R, S] of absolute key positions (-1 pads) -> int32 [R, KCAP]: the members in
    ``[lo, hi)`` ascending and de-duplicated, as latent rows ``base + position``, -1 padded. Equal to the lists the
    selector's top-k kernel emits (``glm_kpool_select(..., abs_list_stride=)``)."""
    return _abs().canon(table.contiguous(), base.to(torch.int64).contiguous(), lo.to(torch.int32).contiguous(),
                        hi.to(torch.int32).contiguous(), KCAP, 0, 0)


def _check(q, latent, weight):
    h = q.shape[1]
    if q.ndim != 3 or q.shape[2] != D_HEAD or q.dtype != torch.bfloat16:
        raise ValueError("q must be bf16 [R, H, 256]")
    fp8 = latent.dtype == torch.uint8 and latent.numel() % FP8_BYTES == 0
    bf = latent.ndim == 2 and latent.shape[1] == D_LAT and latent.dtype == torch.bfloat16
    if not (fp8 or bf) or not latent.is_contiguous():
        raise ValueError("latent must be contiguous bf16 [S, 512] or the fp8 cache uint8 [..., 528]")
    if weight.shape != (h * 2 * D_HEAD, D_LAT) or weight.dtype != torch.bfloat16:
        raise ValueError(f"kv_b_proj weight must be bf16 [{h * 2 * D_HEAD}, 512] (this rank's heads)")


# ------------------------------------------------------------------ fp8 latent cache
def quantize_latent(latent):
    """bf16 ``[S, 512]`` -> the V4.1 fp8 records ``uint8 [S, 528]`` (FL's V4.1 window-record quantizer, vLLM 0.33
    FLASHMLA_SPARSE_DSV41: scale = 2^ceil(log2(max(amax, 1e-4) * fl(1/448))) per 32 dims; per token, so a token's
    bytes do not depend on its neighbours)."""
    return _abs().quant_v41(latent.contiguous())


def dequantize_latent(cache):
    """The declared conversion point: ``bf16(float(e4m3) * 2^(e8m0 - 127))`` (exact), ``[S, 512]``."""
    raw = cache.reshape(-1, FP8_BYTES)
    codes = raw[:, :D_LAT].contiguous().view(torch.float8_e4m3fn).float().view(-1, 16, 32)
    scale = torch.exp2(raw[:, D_LAT:].float() - 127.0)
    return (codes * scale[:, :, None]).reshape(-1, D_LAT).to(torch.bfloat16)


def launch_width(max_members=None) -> int:
    """List slots a launch runs: the policy capacity, or -- when the host knows that no row of the launch has more
    than ``max_members`` members (a prefill chunk or a trainer batch of short sequences) -- that count in whole
    blocks, at least two. Execution only: the blocks cut off hold nothing but empty positions, and an empty block
    leaves the leaf's state unchanged bit for bit (``tests/test_absorbed_gpu.py::test_launch_width_is_execution_only``)."""
    if max_members is None:
        return KCAP
    return min(KCAP, max(128, -(-int(max_members) // 64) * 64))


def abs_forward(q, latent, weight, lists, *, max_members=None, member_lengths=None):
    """``(out bf16 [R, H, 256], q_abs, o_lat, lse)``; ``lists`` int32 [R, KCAP] latent rows (-1 pads)."""
    from isoexec.ops.attention.sparse_sm100.dualrail import dualrail_attn

    _check(q, latent, weight)
    if lists.shape != (q.shape[0], KCAP) or lists.dtype != torch.int32:
        raise ValueError(f"lists must be int32 [R, {KCAP}]")
    w = weight.contiguous()
    q_abs = head_gemm(q.contiguous(), w, 2 * D_HEAD, 0, D_LAT, False)
    width = launch_width(max_members)
    o_lat, lse = dualrail_attn(q_abs, latent, lists if width == KCAP else lists[:, :width], SCALE,
                               topk_length=member_lengths)
    out = head_gemm(o_lat, w, 2 * D_HEAD, D_HEAD, D_HEAD, True)
    return out, q_abs, o_lat, lse


def abs_backward(q, latent, weight, lists, q_abs, o_lat, lse, dout, *, causal_sequence_length=None):
    """``(dq, dlatent, dW)`` for a bf16 latent [S, 512]."""
    from isoexec.ops.attention.sparse_sm100.bwd import sparse_attn_bwd

    ext = _abs()
    w = weight.contiguous()
    dout = dout.contiguous().to(torch.bfloat16)
    h = q.shape[1]
    d_olat = head_gemm(dout, w, 2 * D_HEAD, D_HEAD, D_LAT, False)                # W_v^T dout
    dq_abs, dlatent = sparse_attn_bwd(q_abs, latent, lists, o_lat, lse, d_olat, SCALE,
                                      causal_sequence_length=causal_sequence_length)
    dq = head_gemm(dq_abs, w, 2 * D_HEAD, 0, D_HEAD, True)                       # W_k dq_abs
    dwk = ext.wgrad(q.contiguous(), dq_abs)                                      # [H, 256, 512]
    dwv = ext.wgrad(dout, o_lat)                                                 # [H, 256, 512]
    dw = torch.cat((dwk, dwv), dim=1).reshape(h * 2 * D_HEAD, D_LAT).to(weight.dtype)
    return dq, dlatent, dw


class _AbsAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, latent, weight, lists, max_members, causal_sequence_length):
        ctx.causal_sequence_length = causal_sequence_length
        out, q_abs, o_lat, lse = abs_forward(q, latent, weight, lists, max_members=max_members)
        ctx.save_for_backward(q, latent, weight, lists[:, :launch_width(max_members)].contiguous(), q_abs, o_lat, lse)
        return out

    @staticmethod
    def backward(ctx, dout):
        return (*abs_backward(*ctx.saved_tensors, dout, causal_sequence_length=ctx.causal_sequence_length), None, None, None)


class _AbsAttnFp8(torch.autograd.Function):
    """The forward reads ``quantize_latent(latent)`` through the fp8 leaf (the engine's kernels on the engine's
    bytes); the backward is ``_AbsAttn``'s on the exact dequantization, and ``dlatent`` passes straight through the
    quantizer."""

    @staticmethod
    def forward(ctx, q, latent, weight, lists, max_members, causal_sequence_length):
        ctx.causal_sequence_length = causal_sequence_length
        cache = quantize_latent(latent)
        out, q_abs, o_lat, lse = abs_forward(q, cache, weight, lists, max_members=max_members)
        ctx.save_for_backward(q, cache, weight, lists[:, :launch_width(max_members)].contiguous(), q_abs, o_lat, lse)
        return out

    @staticmethod
    def backward(ctx, dout):
        q, cache, weight, lists, q_abs, o_lat, lse = ctx.saved_tensors
        kv_q = dequantize_latent(cache).contiguous()
        return (*abs_backward(q, kv_q, weight, lists, q_abs, o_lat, lse, dout,
                              causal_sequence_length=ctx.causal_sequence_length), None, None, None)


def glm_abs_attention(q, latent, weight, lists, *, fp8=False, max_members=None, causal_sequence_length=None):
    """Differentiable ABS rows (the trainer): ``q`` [R, H, 256], ``latent`` bf16 [S, 512], ``lists`` int32 [R, KCAP];
    ``fp8=True`` applies the V4.1 FP8 cache conversion. ``causal_sequence_length`` declares complete sequences in
    position order, with at most position + 1 valid slots for each query. Arbitrary list callers omit it."""
    if causal_sequence_length is not None and (causal_sequence_length <= 0 or q.shape[0] % causal_sequence_length):
        raise ValueError("causal_sequence_length requires complete equal-length sequences in query order")
    return (_AbsAttnFp8 if fp8 else _AbsAttn).apply(q, latent, weight, lists, max_members, causal_sequence_length)


def glm_abs_decode(q, latent_rows, weight, lists, *, max_members=None, member_lengths=None):
    """Engine rows (prefill chunk or decode): ``q`` [R, H, 256], ``latent_rows`` the cache as flat rows (bf16
    [S, 512] or fp8 records), ``lists`` [R, KCAP] cache rows. The same kernels as the trainer's rows."""
    return abs_forward(q, latent_rows, weight, lists, max_members=max_members, member_lengths=member_lengths)[0]


__all__ = ["FP8_BYTES", "HEAD_GEMM_SCHEDULE", "KCAP", "PAGE", "SCALE", "abs_backward", "abs_forward", "canon_lists",
           "dequantize_latent", "glm_abs_attention", "launch_width", "glm_abs_decode", "head_gemm", "quantize_latent"]
