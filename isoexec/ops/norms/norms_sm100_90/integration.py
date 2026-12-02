"""The callables ``ops/norms/resolve.py`` binds on the Blackwell side (the seam of ``norms_sm90/integration.py``)."""

from __future__ import annotations

from isoexec.ops.norms import hetero_recipe as recipe
from isoexec.ops.norms.hetero_norms.binding import side

from .spec import ARCH

RMS_IMPL, ADD_RMS_IMPL, GATED_IMPL = recipe.RMS_IMPL, recipe.ADD_RMS_IMPL, recipe.GATED_IMPL


def rms(zero_centered: bool):
    return side(ARCH).rms(zero_centered)


def add_rms(zero_centered: bool):
    return side(ARCH).add_rms(zero_centered)


def gated(zero_centered: bool = True):
    return side(ARCH).gated(zero_centered)


__all__ = ["ADD_RMS_IMPL", "GATED_IMPL", "RMS_IMPL", "add_rms", "gated", "rms"]
