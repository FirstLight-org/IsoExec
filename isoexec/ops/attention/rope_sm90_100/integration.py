"""Callable factories of ``rope_sm90_100`` (the names ``ops/attention/resolve.py`` and ``ops/norms/resolve.py``
read off a rope seam package)."""

from __future__ import annotations

from isoexec.ops.attention import hetero_recipe_rope as recipe
from isoexec.ops.attention.hetero_rope.binding import side
from isoexec.ops.attention.rope_sm90_100.spec import ARCH

ROPE_IMPL = recipe.ROPE_IMPL
QK_IMPL = recipe.QK_IMPL


def rope_apply_for(constants):
    return side(ARCH).rope_apply_for(constants)


def qk_norm_rope(cfg=None, *, zero_centered: bool = True):
    return side(ARCH).qk_norm_rope(cfg, zero_centered=zero_centered)


__all__ = ["QK_IMPL", "ROPE_IMPL", "qk_norm_rope", "rope_apply_for"]
