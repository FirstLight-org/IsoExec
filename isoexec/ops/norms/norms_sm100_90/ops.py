"""Torch-facing surface of the Blackwell side: ``norms_sm90/ops.py`` instantiated on this side's build
(``rms_norm``, ``add_rms_norm``, ``add_rms_norm_fused``, ``gated_rms_norm``, ``recipe``, ``extension``)."""

from __future__ import annotations

from isoexec.ops.norms import hetero_recipe as _recipe
from isoexec.ops.norms.hetero_norms.binding import side

from .spec import ARCH

RECIPE_VERSION = _recipe.VERSION
supported_width = _recipe.supported


def build():
    """Compile and load this side's extension (no GPU needed); the shared object's path."""
    return str(side(ARCH).build().__file__)


def __getattr__(name: str):
    if name.startswith("__"):
        raise AttributeError(name)
    return getattr(side(ARCH).ops, name)
