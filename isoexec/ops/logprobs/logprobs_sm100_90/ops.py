"""Kernel entry points of ``logprobs_sm100_90``: ``logprobs_sm90``'s binding on the sm100 build of the class."""

from __future__ import annotations

from isoexec.ops.logprobs import hetero_recipe as recipe
from isoexec.ops.logprobs.hetero_logprobs.binding import side
from isoexec.ops.logprobs.logprobs_sm100_90.spec import ARCH

RECIPE_VERSION = recipe.VERSION


def supports(vocab: int, world: int = 1) -> bool:
    return recipe.supported(vocab, world)


def build() -> str:
    """Compile (or load from the build cache) this side's two extensions; no GPU needed. Returns the .so path."""
    s = side(ARCH)
    s.build_shard()
    return s.build().__file__


def __getattr__(name: str):
    if name.startswith("__"):
        raise AttributeError(name)
    return getattr(side(ARCH).ops, name)


__all__ = ["RECIPE_VERSION", "build", "supports"]
