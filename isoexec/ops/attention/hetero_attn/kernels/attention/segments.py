"""Deployment segment span for recipe `hetero_attn_segtree_v1` (kernels/RECIPE.md §2.6).

    from kernels.attention.segments import seg_for
    SEG = seg_for(max_context)          # once per deployment, then passed on EVERY attention call

`SEG` (keys, a multiple of 128) is a deployment constant, and since policy 2 (2026-11-11) it is one
fixed value for head dim 128: **SEG = 8192**, for every context length, with no upper limit. It never
depends on batch, Sq, Sk, the grid, the SM count or the deployment's max context, so raising a
deployment's context limit never changes the bits of any row. Rows with <= 8192 keys have exactly
their `hetero_attn_v1` bits. `SEG = 0` means "infinite" (one segment per row) = `hetero_attn_v1`.

Policy 1 (superseded) was IsoExec's table (16 segments at the max context: 2048->128 ... 131072->8192,
refusing past 131072). It was dropped because tying SEG to max context changes bits when the
context limit grows, and small SEG costs prefill (B200 +10-19%, H100 +16-22% at SEG2048 on 8k rows;
SEG8192 ~2%) while large-batch decode (B >= 64) is as fast or faster at 8192
(results/b200/R6-decode-bigbatch).
"""
from __future__ import annotations

KEY_TILE = 128

#: head dim 128: the deployment SEG (keys), policy 2
SEG_D128 = 8192


def seg_for(max_context: int | None = None, head_dim: int = 128) -> int:
    """The deployment SEG (policy 2: 8192 for head dim 128, any context). `max_context` is accepted
    for call-site compatibility and only validated; it does not affect SEG."""
    if head_dim != 128:
        raise ValueError(f"no SEG for head_dim={head_dim} (hetero_attn is head dim 128)")
    if max_context is not None and max_context <= 0:
        raise ValueError(f"max_context must be positive, got {max_context}")
    return SEG_D128


def check_seg(seg_keys: int) -> int:
    """Validate a SEG argument: 0 (= infinity, v1) or a positive multiple of 128."""
    seg_keys = int(seg_keys)
    if seg_keys < 0 or seg_keys % KEY_TILE:
        raise ValueError(f"seg_keys must be 0 or a positive multiple of {KEY_TILE}, got {seg_keys}")
    return seg_keys


def segment_count(border: int, seg_keys: int) -> int:
    """n_r = ceil(B_r / SEG) segments of a row with border B_r (0 for a row without keys; SEG = 0 -> 1)."""
    if border <= 0:
        return 0
    if seg_keys == 0:
        return 1
    return (border + seg_keys - 1) // seg_keys


def max_border(Sq: int, Sk: int, causal: bool) -> int:
    """Largest row border of a call (§2.1, bottom-right causal): the last query row sees all Sk keys."""
    return Sk if Sq > 0 else 0


__all__ = ["KEY_TILE", "SEG_D128", "seg_for", "check_seg", "segment_count", "max_border"]
