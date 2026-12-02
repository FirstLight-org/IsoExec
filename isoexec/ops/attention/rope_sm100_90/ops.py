"""Kernel entry points of ``rope_sm100_90``: ``rope_sm90``'s binding on the sm100 build of the class, with the
recipe's CPU-built table."""

from __future__ import annotations

from isoexec.ops.attention import hetero_recipe_rope as recipe
from isoexec.ops.attention.hetero_rope.binding import side
from isoexec.ops.attention.rope_sm100_90.spec import ARCH

RECIPE_VERSION = recipe.VERSION


def build() -> str:
    """Compile (or load from the build cache) this side's extension; no GPU needed. Returns the .so path."""
    return side(ARCH).build().__file__


def __getattr__(name: str):
    if name.startswith("__"):
        raise AttributeError(name)
    return getattr(side(ARCH).ops, name)


__all__ = ["RECIPE_VERSION", "build"]
