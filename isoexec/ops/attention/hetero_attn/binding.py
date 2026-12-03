"""Torch-facing glue over the vendored attention kernels, shared by both sides of the heterogeneous class.

Upstream ``kernels/attention/api.py`` restated against IsoExec's build cache: one dense rectangle per call,
``q [B, Sq, Hq, 128]``, ``k, v [B, Sk, Hkv, 128]`` bf16 -> ``out [B, Sq, Hq, 128]`` bf16, ``lse [B, Hq, Sq]`` fp32
(``Side.attention``: the vendored v1 kernels, head dim 128 and power-of-two ``Hq / Hkv``), and the IsoExec
kernels' variable-length call (``Side.varlen``: the v2 tree, head dims 128 and 256, every ratio of the recipe).
Which kernel serves a call (``choose_impl``: the shared mma.sync decode kernel, or the arch prefill kernel, or
the mma.sync reference) is ownership: every kernel evaluates the recipe at the SEG it is handed.
The routing rules are upstream's measured ones, copied; upstream's environment overrides are not carried.

``Side("sm90")`` is ``gqa_sm90_100``'s, ``Side("sm100")`` is ``gqa_sm100_90``'s. Nothing builds on import.
"""

from __future__ import annotations

from functools import lru_cache

import torch

from isoexec.ops import _hetero_build as hb
from isoexec.ops.attention import hetero_recipe as recipe
from isoexec.ops.attention.hetero_attn import TREE, TREE_V2

#: upstream ``attention/sm90/build_info.py``: ext.cu plus the twenty instantiation units.
_SM90_INST = [f"inst_{v}_{c}{s}.cu" for s in ("", "_seg") for v in ("mufu", "emu25") for c in ("nc", "c", "nc_cl2")]
_SM90_INST += [f"inst_{v}_{c}{s}_pk.cu" for s in ("", "_seg") for v in ("mufu", "emu25") for c in ("nc", "c")]
SM90_SOURCES = ("attention/sm90/ext.cu", *(f"attention/sm90/{f}" for f in _SM90_INST))
SM90_FLAGS = (
    "-DHETERO_SM90_SEPARATE_INST", "-DNDEBUG", "-DCUTLASS_DEBUG_TRACE_LEVEL=0",
    "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__", "-U__CUDA_NO_BFLOAT16_OPERATORS__", "-Xptxas=--warn-on-spills",
)

#: The v2 tree's sm90 extension (``v2/kernels/attention/sm90``): ext.cu plus its instantiation units -- the two exp
#: variants x causal / non-causal x plain / segment-fold x unpacked / PackGQA, cluster M = 1 (the 2-CTA cluster
#: units of the dense kernel are not built: ownership only).
_SM90_INST_V2 = [f"inst_{v}_{c}{s}{p}.cu" for p in ("", "_pk") for s in ("", "_seg") for v in ("mufu", "emu25")
                 for c in ("nc", "c")]
#: head dim 256 (recipe v2, 64-key tile): the same instantiation units at (head dim 256, key tile 64), linked into the
#: SAME module; the entry dispatches on q's head dim.
_SM90_INST_V2_D256 = [f.replace(".cu", "_d256.cu") for f in _SM90_INST_V2]
SM90_SOURCES_V2 = ("attention/sm90/ext.cu", *(f"attention/sm90/{f}" for f in _SM90_INST_V2 + _SM90_INST_V2_D256))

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

    # ------------------------------------------------------------------ v2 extensions (variable-length entry)
    @lru_cache(None)
    def arch_ext_v2(self):
        """The prefill kernel of the v2 tree: per-sequence lengths and paged K/V inside the kernel."""
        if self.arch == "sm90":
            return hb.build("attn2_wgmma", "sm90", TREE_V2, SM90_SOURCES_V2,
                            include_dirs=("attention/sm90", "attention/common"), extra_cuda_flags=SM90_FLAGS,
                            host_opt="-O2")
        return hb.build("attn2_tcgen05", "sm100", TREE_V2, ("attention/sm100/ext.cu",),
                        include_dirs=("attention/common", "attention/sm100"), host_opt="-O2")

    @lru_cache(None)
    def decode_ext_v2(self):
        return hb.build("attn2_decode", self.arch, TREE_V2, ("attention/decode/ext.cu",),
                        include_dirs=("attention/common", "attention/decode"), host_opt="-O2")

    @lru_cache(None)
    def reference_ext_v2(self):
        return hb.build("attn2_reference", self.arch, TREE_V2, ("attention/reference/ext.cu",),
                        include_dirs=("attention/common", "attention/reference"), host_opt="-O2")

    def ext_v2(self, impl: str):
        return {"arch": self.arch_ext_v2, "decode": self.decode_ext_v2, "reference": self.reference_ext_v2}[impl]()

    def build_all_v2(self) -> dict[str, str]:
        """Compile and load every v2 extension of this side; ``{name: shared object path}``. Needs no GPU."""
        return {impl: hb.built_from(self.ext_v2(impl)) for impl in ("arch", "decode", "reference")}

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
        """upstream ``prefer_decode`` at causal and the bound SEG (its measured route tables, both devices)."""
        rows = Sq * (Hq // Hkv)
        if rows > DECODE_MAX_ROWS:
            return False
        seg, border, items = recipe.segment_span(recipe.HEAD_DIM), Sk, B * Hkv
        if self.arch == "sm90":
            if items > 8 and self.sm90_pack(Sq, Hq, Hkv) and (rows >= 128 or (rows >= 64 and items >= 256)):
                return False
            if rows > 64 and Sq >= 64 and items > 8:
                return False
            return not (rows >= 32 and items <= 8 and border <= seg and border <= 8192)
        if rows > 64:
            return False
        # sm_100a, 17..64 rows within one segment (spec decode 3..10 queries, 1..128 sequences, 1 to 4 kv heads):
        # the decode path (split / one-warpgroup leaf) is ahead of the 128-row tile or within 2% of it.
        if rows <= 16 or border <= seg:
            return True
        return rows <= 32 or items <= 32

    def choose_impl(self, B: int, Sq: int, Sk: int, Hq: int, Hkv: int) -> str:
        return "decode" if self.prefer_decode(B, Sq, Sk, Hq, Hkv) else "arch"

    # ------------------------------------------------------------------ the call
    def attention(self, q, k, v, *, scale: float, impl: str = "auto", out=None, lse=None, seg_keys: int | None = None,
                  causal: bool = True, variant: int | None = None):
        """One rectangle -> ``(out, lse)``. ``seg_keys`` (default: the bound span, ``recipe.segment_span``) / ``variant`` / ``causal`` default to the recipe's
        (the overrides exist for the cross-device hash corpus, which also covers SEG = 0 and variant B)."""
        check_operands(q, k, v, impl)
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        B, Sq, Hq, _ = q.shape
        Sk, Hkv = k.shape[1], k.shape[2]
        seg = recipe.segment_span(recipe.HEAD_DIM) if seg_keys is None else int(seg_keys)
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


    # ------------------------------------------------------------------ the variable-length call (v2 kernels)
    def choose_varlen_impl(self, nseq: int, max_q: int, max_k: int, Hq: int, Hkv: int) -> str:
        """Which kernel serves a variable-length call: a function of the host bounds only (never of a length on
        the device), so the choice is the same inside and outside a CUDA-graph capture. Ownership only."""
        if max_q * (Hq // Hkv) > DECODE_MAX_ROWS:
            return "arch"
        return "decode" if self.prefer_decode(nseq, max_q, max_k, Hq, Hkv) else "arch"

    def varlen(self, q, k, v, cu_seqlens_q, seq_k, block_table, *, scale: float, max_seqlen_q: int,
               max_seqlen_k: int, impl: str = "auto", out=None, lse=None, seg_keys: int | None = None,
               causal: bool = True, variant: int | None = None, validate: bool = True):
        """Variable-length causal attention inside the kernels -> ``(out [T, Hq, D] bf16, lse [T, Hq] fp32)``.

        ``q`` packed ``[T, Hq, D]`` over ``cu_seqlens_q`` (int32, ``[nseq + 1]``). K/V either paged
        (``k, v [num_blocks, page, Hkv, D]``, ``block_table [nseq, nb]`` int32, ``seq_k`` = keys per sequence
        ``[nseq]``, ``page % KEY_TILE == 0``) or packed (``k, v [Tk, Hkv, D]``, ``block_table None``, ``seq_k`` =
        cumulative key offsets ``[nseq + 1]``). Sequence b's queries are right-aligned to its keys. The lengths
        are read on the device only: nothing here reads them, so the call can be recorded in a CUDA graph.
        ``max_seqlen_q`` / ``max_seqlen_k`` are host upper bounds (they size grids and workspaces; overstating
        them changes no bit). ``validate=False``: the caller (``cores``) has checked the geometry and the page;
        the extension entry still checks dtypes, shapes and strides."""
        if validate:
            check_varlen_operands(q, k, v, cu_seqlens_q, seq_k, block_table)
        T, Hq, D = q.shape
        Hkv = k.shape[-2]
        nseq = int(cu_seqlens_q.shape[0]) - 1
        seg = recipe.segment_span(D) if seg_keys is None else int(seg_keys)
        tile = recipe.KEY_TILES.get(D, recipe.KEY_TILE)
        if seg < 0 or seg % tile:
            raise UnsupportedAttention(f"seg_keys must be 0 or a positive multiple of the {tile}-key tile (got {seg})")
        var = recipe.VARIANT_ARG if variant is None else int(variant)
        max_q, max_k = max(int(max_seqlen_q), 0), max(int(max_seqlen_k), 0)
        if impl == "auto":
            impl = self.choose_varlen_impl(nseq, max_q, max_k, Hq, Hkv) if causal else "arch"
        if impl not in IMPLS:
            raise ValueError(f"impl must be auto or one of {IMPLS} (got {impl!r})")
        if impl == "decode" and max_q * (Hq // Hkv) > DECODE_MAX_ROWS:
            raise UnsupportedAttention(f"decode kernel needs max_seqlen_q * Hq/Hkv <= {DECODE_MAX_ROWS} "
                                       f"(got {max_q * (Hq // Hkv)})")
        if out is None:
            out = torch.empty_like(q)
        elif out.shape != q.shape or out.dtype != q.dtype or not out.is_contiguous():
            raise UnsupportedAttention("out must be a contiguous bf16 tensor shaped like q")
        if lse is None:
            lse = torch.empty((T, Hq), dtype=torch.float32, device=q.device)
        elif lse.shape != (T, Hq) or lse.dtype != torch.float32 or not lse.is_contiguous():
            raise UnsupportedAttention("lse must be a contiguous fp32 [T, Hq] tensor")
        if T == 0 or nseq <= 0:
            return out, lse
        self.ext_v2(impl).hetero_attn_fwd_varlen(
            q, k, v, out, lse, cu_seqlens_q, seq_k, block_table, bool(causal), recipe.scale_log2_bits(float(scale)),
            var, seg, max_q, max_k)
        return out, lse


def varlen_page_ok(k_cache) -> bool:
    """Whether the kernels can read this paged cache view ``[num_blocks, page, Hkv, D]`` in place: whole key tiles
    per page, and a view one TMA descriptor over (feature, kv head, token, block) can express -- 16-byte aligned,
    contiguous features, every stride a 16-byte multiple, nested head < token < block and a multiple of the
    stride inside it (token-major pages; a size-1 axis is exempt)."""
    if k_cache.dim() != 4 or k_cache.shape[1] % recipe.KEY_TILES.get(k_cache.shape[-1], recipe.KEY_TILE) \
            or k_cache.stride(-1) != 1 or k_cache.data_ptr() % 16:
        return False
    inner, below = k_cache.shape[-1], k_cache.shape[-1]
    for d in (2, 1, 0):                      # kv head, token, block: each stride spans the axes inside it
        if k_cache.shape[d] == 1:
            continue
        st = k_cache.stride(d)
        if (st * 2) % 16 or st < inner or st % below:
            return False
        inner, below = st * k_cache.shape[d], st
    return True


def check_varlen_operands(q, k, v, cu_seqlens_q, seq_k, block_table) -> None:
    if q.dtype is not torch.bfloat16 or k.dtype is not torch.bfloat16 or v.dtype is not torch.bfloat16:
        raise UnsupportedAttention(f"hetero attention: bf16 Q/K/V only (got {q.dtype}, {k.dtype}, {v.dtype})")
    if q.dim() != 3 or not q.is_contiguous() or not q.is_cuda:
        raise UnsupportedAttention(f"hetero attention (varlen): q must be a contiguous packed CUDA [T, Hq, D] tensor "
                                   f"(got {tuple(q.shape)})")
    paged = block_table is not None
    if k.dim() != (4 if paged else 3) or k.shape != v.shape:
        raise UnsupportedAttention(f"hetero attention (varlen): k, v must be [num_blocks, page, Hkv, D] with a block "
                                   f"table, or packed [Tk, Hkv, D] without (got {tuple(k.shape)}, {tuple(v.shape)})")
    try:
        recipe.check_geometry(q.shape[-1], q.shape[1], k.shape[-2], v.shape[-1])
    except recipe.RecipeError as exc:
        raise UnsupportedAttention(str(exc)) from None
    if k.shape[-1] != q.shape[-1]:
        raise UnsupportedAttention(f"hetero attention (varlen): K head dim {k.shape[-1]} != Q head dim {q.shape[-1]}")
    nseq = int(cu_seqlens_q.shape[0]) - 1
    for name, t, n in (("cu_seqlens_q", cu_seqlens_q, nseq + 1), ("seq_k", seq_k, nseq if paged else nseq + 1)):
        if t.dtype is not torch.int32 or t.dim() != 1 or t.shape[0] != n or not t.is_contiguous() or not t.is_cuda:
            raise UnsupportedAttention(f"hetero attention (varlen): {name} must be a contiguous int32 CUDA vector of "
                                       f"{n} entries (got {t.dtype} {tuple(t.shape)})")
    if paged:
        if block_table.dtype is not torch.int32 or block_table.dim() != 2 or block_table.shape[0] != nseq \
                or block_table.stride(1) != 1 or not block_table.is_cuda:
            raise UnsupportedAttention(f"hetero attention (varlen): block_table must be int32 [nseq, blocks] with "
                                       f"contiguous rows (got {block_table.dtype} {tuple(block_table.shape)})")
        if not (varlen_page_ok(k) and varlen_page_ok(v)):
            tile = recipe.KEY_TILES[k.shape[-1]]
            raise UnsupportedAttention(f"hetero attention (varlen): the kernels read whole {tile}-key tiles from a "
                                       f"page, so the page ({k.shape[1]} tokens) must be a multiple of {tile} and "
                                       f"the cache view 16-byte aligned with nested strides")


def check_operands(q, k, v, impl: str = "auto") -> None:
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
    # the vendored reference takes every Hq / Hkv at head dim 128 (it is the oracle for ratios 3 and 6 there);
    # the packed-GQA limit is the vendored prefill kernels'
    why = recipe.rectangle_refuse_reason(q.shape[-1], q.shape[2], k.shape[2] if impl != "reference" else q.shape[2])
    if why is not None:
        raise UnsupportedAttention(f"hetero attention (dense rectangle): {why}; this geometry runs through the "
                                   f"variable-length entry only (Side.varlen)")
    if k.shape[1] < 1:
        raise UnsupportedAttention("hetero attention: Sk >= 1 required")


@lru_cache(None)
def side(arch: str) -> Side:
    return Side(arch)


__all__ = ["DECODE_MAX_ROWS", "IMPLS", "SM90_SOURCES_V2", "Side", "UnsupportedAttention", "check_operands",
           "check_varlen_operands", "side", "varlen_page_ok"]
