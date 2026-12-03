"""Torch-facing surface of the Blackwell side of the heterogeneous class's short convolution:
``hetero_gdn/conv_ops.py`` bound to this side's device."""

from __future__ import annotations

from isoexec.ops.gdn.hetero_gdn import _extension
from isoexec.ops.gdn.hetero_gdn.conv_ops import RECIPE_VERSION, WIDTH, bwd_plan, conv, fwd_plan, update, varlen  # noqa: F401

ARCH = "sm100"


def extension():
    """This side's loaded conv module (compiled on the first call; needs no GPU)."""
    return _extension.conv(ARCH)
