"""Torch-facing surface of the Blackwell side over ``ops/attention/hetero_attn``."""

from __future__ import annotations

from isoexec.ops.attention import hetero_recipe as recipe
from isoexec.ops.attention.hetero_attn import cores
from isoexec.ops.attention.hetero_attn.binding import DECODE_MAX_ROWS, UnsupportedAttention, side

ARCH = "sm100"


def _side():
    return side(ARCH)


def attention(q, k, v, *, scale: float, impl: str = "auto", **kw):
    """One dense rectangle (``q [B, Sq, Hq, 128]``, ``k, v [B, Sk, Hkv, 128]``, bottom-right causal) ->
    ``(out, lse [B, Hq, Sq])`` at the recipe's SEG. ``impl``: auto, arch, decode or reference (same bits)."""
    return _side().attention(q, k, v, scale=scale, impl=impl, **kw)


def varlen_fwd(q, k, v, cu_seqlens, scale: float, *, impl: str = "auto"):
    """Packed causal self-attention -> ``(out [T, Hq, 128], lse [T, Hq] fp32 natural log)``."""
    return cores.packed_fwd(_side(), q, k, v, cu_seqlens, scale, impl=impl)


def paged_fwd(q, k_cache, v_cache, cu_seqlens_q, seqused_k, block_table, scale: float, *, out, impl: str = "auto"):
    """Causal attention of packed ``q`` over a paged cache, written into ``out``."""
    cores.paged_fwd(_side(), q, k_cache, v_cache, cu_seqlens_q, seqused_k, block_table, scale, out=out, impl=impl)
    return out


def varlen_attention(q, k, v, cu_seqlens, max_seqlen: int, scale: float):
    """Differentiable packed causal GQA (this forward, the arch family's backward) -> ``out [T, Hq, 128]``."""
    from .integration import SEAM

    return SEAM.trainer_core(q, k, v, cu_seqlens, max_seqlen, scale)


def build_all() -> dict:
    """Compile and load every extension of this side (no GPU needed); ``{name: shared object}``."""
    return _side().build_all()


def available() -> bool:
    """This side's device and loadable extensions. Never raises."""
    try:
        _side().require_device()
        _side().arch_ext()
        _side().decode_ext()
        return True
    except Exception:  # noqa: BLE001 -- unavailability is an answer here
        return False


SEG_KEYS = recipe.SEG_KEYS

__all__ = ["ARCH", "DECODE_MAX_ROWS", "SEG_KEYS", "UnsupportedAttention", "attention", "available", "build_all",
           "paged_fwd", "varlen_attention", "varlen_fwd"]
