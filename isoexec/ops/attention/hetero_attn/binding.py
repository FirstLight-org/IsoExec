"""Torch-facing glue over the vendored attention kernels, shared by both sides of the heterogeneous class.

Upstream ``kernels/attention/api.py`` restated against IsoExec's build cache: one dense rectangle per call,
``q [B, Sq, Hq, 128]``, ``k, v [B, Sk, Hkv, 128]`` bf16 -> ``out [B, Sq, Hq, 128]`` bf16, ``lse [B, Hq, Sq]`` fp32.
Which kernel serves a call (``choose_impl``: the shared mma.sync decode kernel, or the arch prefill kernel, or
the mma.sync reference) is ownership: every kernel evaluates ``hetero_attn_segtree_v1`` at the recipe's SEG.
The routing rules are upstream's measured ones, copied; upstream's environment overrides are not carried.

``Side("sm90")`` is ``gqa_sm90_100``'s, ``Side("sm100")`` is ``gqa_sm100_90``'s. Nothing builds on import.
"""

from __future__ import annotations

from functools import lru_cache

import torch

from isoexec.ops import _hetero_build as hb
from isoexec.ops.attention import hetero_recipe as recipe
from isoexec.ops.attention.hetero_attn import TREE

#: upstream ``attention/sm90/build_info.py``: ext.cu plus the twenty instantiation units.
_SM90_INST = [f"inst_{v}_{c}{s}.cu" for s in ("", "_seg") for v in ("mufu", "emu25") for c in ("nc", "c", "nc_cl2")]
_SM90_INST += [f"inst_{v}_{c}{s}_pk.cu" for s in ("", "_seg") for v in ("mufu", "emu25") for c in ("nc", "c")]
SM90_SOURCES = ("attention/sm90/ext.cu", *(f"attention/sm90/{f}" for f in _SM90_INST))
SM90_FLAGS = (
    "-DHETERO_SM90_SEPARATE_INST", "-DNDEBUG", "-DCUTLASS_DEBUG_TRACE_LEVEL=0",
    "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__", "-U__CUDA_NO_BFLOAT16_OPERATORS__", "-Xptxas=--warn-on-spills",
)

#: decode kernel limit: Sq * (Hq / Hkv) packed rows per (sequence, kv head) work item
DECODE_MAX_ROWS = 256
IMPLS = ("reference", "decode", "arch")


class UnsupportedAttention(ValueError):
    """The recipe (or the named kernel) does not express this call."""


class Side:
    """The kernels of one device arch (``"sm90"`` or ``"sm100"``)."""

    def __init__(self, arch: str):
        if arch not in hb.ARCHS:
            raise ValueError(f"hetero attention has kernels for {sorted(hb.ARCHS)}, not {arch!r}")
        self.arch = arch

    # ------------------------------------------------------------------ extensions (lazy, cached)
    @lru_cache(None)
    def arch_ext(self):
        """The prefill kernel: FA3-derived wgmma (sm90) or FA4-derived tcgen05 (sm100)."""
        if self.arch == "sm90":
            return hb.build("attn_wgmma", "sm90", TREE, SM90_SOURCES,
                            include_dirs=("attention/sm90", "attention/common"), extra_cuda_flags=SM90_FLAGS,
                            host_opt="-O2")
        return hb.build("attn_tcgen05", "sm100", TREE, ("attention/sm100/ext.cu",),
                        include_dirs=("attention/common", "attention/sm100"), host_opt="-O2")

    @lru_cache(None)
    def decode_ext(self):
        """mma.sync split-KV decode kernel: one source, built for this side's arch."""
        return hb.build("attn_decode", self.arch, TREE, ("attention/decode/ext.cu",),
                        include_dirs=("attention/common", "attention/decode"), host_opt="-O2")

    @lru_cache(None)
    def reference_ext(self):
        """mma.sync reference (the oracle): one source, built for this side's arch."""
        return hb.build("attn_reference", self.arch, TREE, ("attention/reference/ext.cu",),
                        include_dirs=("attention/common", "attention/reference"), host_opt="-O2")

    def ext(self, impl: str):
        return {"arch": self.arch_ext, "decode": self.decode_ext, "reference": self.reference_ext}[impl]()

    def build_all(self) -> dict[str, str]:
        """Compile and load every extension of this side; ``{name: shared object path}``. Needs no GPU."""
        return {impl: hb.built_from(self.ext(impl)) for impl in ("arch", "decode", "reference")}

    def require_device(self, device=None) -> None:
        from isoexec.core.arch import _arch_tag

        got = _arch_tag(*torch.cuda.get_device_capability(device))
        if got != self.arch:
            raise RuntimeError(f"the {self.arch} side of the heterogeneous attention cannot run on a {got} device")

    # ------------------------------------------------------------------ routing (ownership only)
    def sm90_pack(self, Sq: int, Hq: int, Hkv: int) -> bool:
        """sm90 PackGQA (upstream R9): pack iff Hq/Hkv is a power of two >= 2 and packing needs strictly fewer
        128-row tiles."""
        G = Hq // Hkv
        ok = Hkv > 0 and Hq % Hkv == 0 and G <= 128 and (G & (G - 1)) == 0
        return ok and G >= 2 and -(-Sq * G // 128) * Hkv < -(-Sq // 128) * Hq

    def prefer_decode(self, B: int, Sq: int, Sk: int, Hq: int, Hkv: int) -> bool:
        """upstream ``prefer_decode`` at causal, SEG = recipe.SEG_KEYS (its measured route tables, both devices)."""
        rows = Sq * (Hq // Hkv)
        if rows > DECODE_MAX_ROWS:
            return False
        seg, border, items = recipe.SEG_KEYS, Sk, B * Hkv
        if self.arch == "sm90":
            if items > 8 and self.sm90_pack(Sq, Hq, Hkv) and (rows >= 128 or (rows >= 64 and items >= 256)):
                return False
            if rows > 64 and Sq >= 64 and items > 8:
                return False
            return not (rows >= 32 and items <= 8 and border <= seg and border <= 8192)
        if rows > 64:
            return False
        if rows <= 16:
            return True
        if border <= seg:
            return False
        return rows <= 32 or items <= 32

    def choose_impl(self, B: int, Sq: int, Sk: int, Hq: int, Hkv: int) -> str:
        return "decode" if self.prefer_decode(B, Sq, Sk, Hq, Hkv) else "arch"

    # ------------------------------------------------------------------ the call
    def attention(self, q, k, v, *, scale: float, impl: str = "auto", out=None, lse=None, seg_keys: int | None = None,
                  causal: bool = True, variant: int | None = None):
        """One rectangle -> ``(out, lse)``. ``seg_keys`` / ``variant`` / ``causal`` default to the recipe's
        (the overrides exist for the cross-device hash corpus, which also covers SEG = 0 and variant B)."""
        check_operands(q, k, v)
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        B, Sq, Hq, _ = q.shape
        Sk, Hkv = k.shape[1], k.shape[2]
        seg = recipe.SEG_KEYS if seg_keys is None else int(seg_keys)
        if seg < 0 or seg % recipe.KEY_TILE:
            raise UnsupportedAttention(f"seg_keys must be 0 or a positive multiple of {recipe.KEY_TILE} (got {seg})")
        var = recipe.VARIANT_ARG if variant is None else int(variant)
        if impl == "auto":
            impl = self.choose_impl(B, Sq, Sk, Hq, Hkv) if causal else "arch"
        if impl not in IMPLS:
            raise ValueError(f"impl must be auto or one of {IMPLS} (got {impl!r})")
        if impl == "decode" and Sq * (Hq // Hkv) > DECODE_MAX_ROWS:
            raise UnsupportedAttention(f"decode kernel needs Sq * Hq/Hkv <= {DECODE_MAX_ROWS} (got {Sq * (Hq // Hkv)})")
        if out is None:
            out = torch.empty_like(q)
        elif out.shape != q.shape or out.dtype != q.dtype or not out.is_contiguous():
            raise UnsupportedAttention("out must be a contiguous bf16 tensor shaped like q")
        if lse is None:
            lse = torch.empty((B, Hq, Sq), dtype=torch.float32, device=q.device)
        if B == 0 or Sq == 0:
            return out, lse
        bits = recipe.scale_log2_bits(float(scale))
        mod = self.ext(impl)
        if impl == "arch" and self.arch == "sm90" and self.sm90_pack(Sq, Hq, Hkv):
            mod.hetero_attn_fwd_pack(q, k, v, out, lse, bool(causal), bits, var, seg, True)
        elif seg > 0:
            mod.hetero_attn_fwd_seg(q, k, v, out, lse, bool(causal), bits, var, seg)
        else:
            mod.hetero_attn_fwd(q, k, v, out, lse, bool(causal), bits, var)
        return out, lse


def check_operands(q, k, v) -> None:
    if q.dtype is not torch.bfloat16 or k.dtype is not torch.bfloat16 or v.dtype is not torch.bfloat16:
        raise UnsupportedAttention(f"hetero attention: bf16 Q/K/V only (got {q.dtype}, {k.dtype}, {v.dtype})")
    if q.dim() != 4 or k.dim() != 4 or k.shape != v.shape or q.shape[0] != k.shape[0]:
        raise UnsupportedAttention(f"hetero attention: q [B, Sq, Hq, D] and k, v [B, Sk, Hkv, D] required (got "
                                   f"{tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)})")
    if not q.is_cuda:
        raise UnsupportedAttention("hetero attention: CUDA operands required")
    try:
        recipe.check_geometry(q.shape[-1], q.shape[2], k.shape[2], v.shape[-1])
    except recipe.RecipeError as exc:
        raise UnsupportedAttention(str(exc)) from None
    if k.shape[1] < 1:
        raise UnsupportedAttention("hetero attention: Sk >= 1 required")


@lru_cache(None)
def side(arch: str) -> Side:
    return Side(arch)


__all__ = ["DECODE_MAX_ROWS", "IMPLS", "Side", "UnsupportedAttention", "check_operands", "side"]
