"""DeepSeek-V4.1 dense FP8 projection on SM100: native vLLM 0.33's MXFP8 W8A8 precision on IsoExec's schedule.

Precision (``docs/v41-native-precision.md`` rows 6-11, 23-24, 34-36, 39): the activation is quantized per token per
32 channels by the native producer of that site (``q_fi``: FlashInfer ``mxfp8_quantize``; ``q_dg``: DeepGEMM's
``QuantizeToFP8`` epilogue, for ``wo_b``), the weight is the release's E4M3 codes with their 32 x 32 UE8M0 block scales
broadcast to rows, the product is accumulated in FP32 by block-scaled tensor-core steps, and the result is rounded once
to BF16 (or kept FP32 for a segment root that a TP tree merges).

Schedule (Policy 7.4, ``deployment.py``): reducer ``mxchain32.e4m3_e4m3.ue8m0`` (``reference.py``). A projection of K
positions is G equal segments of whole 128-K blocks, each ONE chain of ``tcgen05.mma kind::mxf8f6f4.block_scale``
over ascending K from +0 in its own FP32 tensor-memory accumulator, merged by the adjacent-pair FP32 tree inside the
kernel. G is a function of the weight and the deployment (1 for every unsharded projection, 8 fixed segments for
``wo_b``), never of M: tiles, swap-AB and clusters, which the kernel picks from M, change ownership only.

Kernel: the vendored DeepGEMM SM100 FP8 GEMM (``impls/sm100_fp8_fp4_gemm_1d1d.cuh`` at ``5081f85``) with IsoExec's
segment tree (GLM, IsoExec-FL ``pr/glm53-fp8-kernels``), gran-K 32; quantizer ``impls/sm100_mx_quant.cuh``. Both are
JIT-compiled per shape: warm up before CUDA graph capture.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

RULES = {"fi": 0, "dg": 1}


def _dg():
    from isoexec.ops._vendor.deep_gemm import load
    return load()


def _device(*ts):
    for t in ts:
        if not t.is_cuda:
            raise ValueError("deepseek_fp8_sm100 runs on CUDA tensors")
        if torch.cuda.get_device_capability(t.device)[0] != 10:
            raise RuntimeError("deepseek_fp8_sm100 requires SM100 (B200)")


def decode_release(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """E4M3 ``codes [N, K]`` times their UE8M0 32 x 32 block ``scale [ceil(N / 32), K / 32]`` as BF16 ``[N, K]``:
    ``torch.ldexp(codes.float(), e).bfloat16()`` bit for bit. Every E4M3 value and every ``2^e`` of a UE8M0 byte is a
    BF16 value, so the BF16 product (FP32 opmath, one rounding) is that FP32 product rounded once, at a fifth of its
    memory traffic (no FP32 [N, K] operands)."""
    n, k = codes.shape
    s = torch.pow(2.0, (scale.view(torch.uint8).int() - 127).float()).to(torch.bfloat16)   # [ceil(N / 32), K / 32]
    s = s.repeat_interleave(32, 0)[:n].unsqueeze(-1)                                         # [N, K / 32, 1]
    return (codes.to(torch.bfloat16).reshape(n, k // 32, 32) * s).view(n, k)


# --------------------------------------------------------------------------------------------- scale layouts
def packed_scales(rows: int, k: int, device) -> torch.Tensor:
    """Zeroed int32 ``[rows, ceil(K / 128)]`` in the kernel's layout: four UE8M0 bytes of ascending 32-channel groups
    per word (little endian), MN-major (row stride 1), TMA-aligned (column stride ``align(rows, 4)``)."""
    aligned, packs = -(-rows // 4) * 4, -(-k // 128)
    return torch.zeros(aligned * packs, dtype=torch.int32, device=device).as_strided((rows, packs), (1, aligned))


def pack_scale_bytes(scale: torch.Tensor) -> torch.Tensor:
    """UE8M0 bytes ``[.., rows, K / 32]`` (uint8 / float8_e8m0fnu) -> the kernel's packed layout (``packed_scales``;
    a leading group dimension gives ``[G, rows, packs]`` with strides ``(packs * align(rows, 4), 1, align(rows, 4))``)."""
    b = scale.view(torch.uint8)
    *lead, rows, groups = b.shape
    packs = -(-groups // 4)
    padded = torch.zeros((*lead, rows, packs * 4), dtype=torch.int32, device=b.device)
    padded[..., :groups] = b.int()
    words = (padded.view(*lead, rows, packs, 4) << torch.arange(0, 32, 8, device=b.device, dtype=torch.int32)).sum(-1)
    aligned = -(-rows // 4) * 4
    if len(lead) > 1:
        raise ValueError("at most one leading (group) dimension")
    count = lead[0] if lead else 1
    out = torch.zeros(count * packs * aligned, dtype=torch.int32, device=b.device)
    out = out.as_strided((*lead, rows, packs), (packs * aligned, 1, aligned) if lead else (1, aligned))
    out.copy_(words.int())
    return out


def scale_bytes(packed: torch.Tensor, k: int) -> torch.Tensor:
    """Packed scales ``[rows, ceil(K / 128)]`` -> UE8M0 bytes ``[rows, K / 32]`` (uint8)."""
    rows, packs = packed.shape
    words = packed.contiguous().view(rows, packs, 1)
    shifts = torch.arange(0, 32, 8, device=packed.device, dtype=torch.int32).view(1, 1, 4)
    return ((words >> shifts) & 0xFF).to(torch.uint8).view(rows, packs * 4)[:, :k // 32]


# --------------------------------------------------------------------------------------------- quantizers
def quantize(x: torch.Tensor, rule: str = "fi", *, out=None):
    """BF16 ``[M, K]`` -> (E4M3 codes ``[M, K]``, packed UE8M0 scales ``[M, K / 128]``) by the native producer
    ``rule``: ``"fi"`` = ``q_fi`` (FlashInfer ``mxfp8_quantize``), ``"dg"`` = ``q_dg`` (DeepGEMM ``QuantizeToFP8`` on
    BF16 values). ``out = (codes, scales)`` reuses buffers (shapes as returned)."""
    _device(x)
    if x.ndim != 2 or x.dtype != torch.bfloat16 or x.shape[1] % 32:
        raise ValueError("expected BF16 [M, K] with K a multiple of 32")
    return _dg().mx_quantize(x.contiguous(), RULES[rule], out)


# --------------------------------------------------------------------------------------------- weights
@dataclass(frozen=True)
class Fp8Weight:
    """A release FP8 weight: E4M3 codes ``[N, K]``, UE8M0 block scales ``[ceil(N / 32), K / 32]`` (the checkpoint's
    bytes, never recomputed here) and the same scales broadcast to rows in the kernel's layout."""
    codes: torch.Tensor
    block_scale: torch.Tensor     # uint8 [ceil(N / 32), K / 32]
    row_scales: torch.Tensor      # int32 [N, K / 128], MN-major

    @classmethod
    def from_release(cls, codes: torch.Tensor, scale: torch.Tensor) -> "Fp8Weight":
        if codes.dtype != torch.float8_e4m3fn or codes.ndim != 2 or codes.shape[1] % 128:
            raise ValueError("expected E4M3 codes [N, K] with K a multiple of 128")
        n, k = codes.shape
        sb = scale.view(torch.uint8)
        if tuple(sb.shape) != (-(-n // 32), k // 32):
            raise ValueError(f"block scales {tuple(sb.shape)} are not the 32 x 32 blocks of {(n, k)}")
        codes = codes.contiguous()
        rows = sb.repeat_interleave(32, 0)[:n].contiguous()
        return cls(codes, sb.contiguous(), pack_scale_bytes(rows))

    @classmethod
    def from_master(cls, master: torch.Tensor) -> "Fp8Weight":
        """The FP8 weight whose values are the BF16 master's, encoded by the fresh scale (the least power of two with
        ``amax <= 448 * 2^e`` per 32 x 32 block). Defined for masters that ARE FP8 blocks
        (a decoded release weight): the encoding is then exact, which is checked; the projection reads values only,
        so it equals the release bytes' projection bit for bit where the release kept a larger scale (3.5% of V4.1's
        blocks; ``tests/test_ops_gpu.py``). A trained master is requantized by native's export rule instead
        (``quant/deepseek_v41_native/requant.py``)."""
        if master.dtype != torch.bfloat16 or master.ndim != 2 or master.shape[1] % 128:
            raise ValueError("expected a BF16 master [N, K] with K a multiple of 128")
        n, k = master.shape
        w = master.detach().float()
        padded = torch.nn.functional.pad(w, (0, 0, 0, -n % 32))
        amax = padded.abs().view(-1, 32, k // 32, 32).amax(dim=(1, 3))
        m, ex = torch.frexp(torch.where(amax > 0, amax, torch.ones_like(amax)))
        e = torch.where(amax > 0, ex - 9 + (2 * m > 1.75).int(), torch.zeros_like(ex))
        if bool(((e < -127) | (e > 127)).any()):
            raise ValueError("scale outside UE8M0")
        rows = e.repeat_interleave(32, 0)[:n].repeat_interleave(32, 1)
        codes = torch.ldexp(w, -rows.float()).to(torch.float8_e4m3fn)
        if not torch.equal(torch.ldexp(codes.float(), rows.float()).bfloat16(), master.detach()):
            raise ValueError("the master is not an FP8 block weight (its values need L4's requantization)")
        return cls.from_release(codes, (e + 127).to(torch.uint8))

    @property
    def n(self) -> int:
        return self.codes.shape[0]

    @property
    def k(self) -> int:
        return self.codes.shape[1]

    def k_shard(self, rank: int, degree: int) -> "Fp8Weight":
        """K columns ``[rank * K / degree, (rank + 1) * K / degree)`` (whole 128-K blocks)."""
        k = self.k // degree
        if self.k % degree or k % 128:
            raise ValueError("K shards hold whole 128-K blocks")
        return Fp8Weight.from_release(self.codes[:, rank * k:(rank + 1) * k],
                                      self.block_scale[:, rank * k // 32:(rank + 1) * k // 32])

    def rows(self, lo: int, hi: int) -> "Fp8Weight":
        """Output rows ``[lo, hi)`` (whole 32-row blocks)."""
        if lo % 32 or (hi % 32 and hi != self.n):
            raise ValueError("row slices hold whole 32-row scale blocks")
        return Fp8Weight.from_release(self.codes[lo:hi], self.block_scale[lo // 32:-(-hi // 32)])

    @staticmethod
    def cat_rows(weights) -> "Fp8Weight":
        """The weights' rows stacked (each but the last a whole number of 32-row blocks): one projection of the
        members' shared input (``fused_wqa_wkv``)."""
        if any(w.n % 32 for w in weights[:-1]):
            raise ValueError("stacked members must hold whole 32-row blocks")
        return Fp8Weight.from_release(torch.cat([w.codes for w in weights]),
                                      torch.cat([w.block_scale for w in weights]))

    def dequantized(self) -> torch.Tensor:
        """``code * 2^e`` as BF16 ``[N, K]`` (exact): the weight a straight-through backward differentiates."""
        return decode_release(self.codes, self.block_scale)


# --------------------------------------------------------------------------------------------- projections
def project_codes(codes: torch.Tensor, scales: torch.Tensor, w: Fp8Weight, segments: int = 1, *,
                  out_dtype=torch.bfloat16, out=None) -> torch.Tensor:
    """``[M, N]`` = the segment tree of the block-scaled chains of quantized rows (``quantize``) and ``w``: BF16 (one
    rounding of the FP32 root) or FP32 (the root, for a TP tree)."""
    _device(codes, w.codes)
    m = codes.shape[0]
    if out is None:
        out = torch.empty((m, w.n), dtype=out_dtype, device=codes.device)
    if m:
        _dg().fp8_ue8m0_gemm_nt(codes, scales, w.codes, w.row_scales, out, num_segments=segments, gran_k=32)
    return out


def project(x: torch.Tensor, w: Fp8Weight, segments: int = 1, *, rule: str = "fi", out_dtype=torch.bfloat16,
            out=None) -> torch.Tensor:
    """BF16 rows ``x [..., K]`` -> ``[..., N]``: quantize by the site's native rule, then ``project_codes``."""
    lead = x.shape[:-1]
    codes, scales = quantize(x.reshape(-1, x.shape[-1]), rule)
    y = project_codes(codes, scales, w, segments, out_dtype=out_dtype, out=out)
    return y.view(*lead, w.n)
