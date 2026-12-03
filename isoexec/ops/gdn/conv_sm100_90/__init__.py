"""Blackwell side of the heterogeneous op class's GDN short convolution (recipe ``hetero_conv_v1``; twin:
``conv_sm90_100``): ``ops/gdn/hetero_gdn/kernels/conv`` compiled for this side's device. The recipe and its digest
live in ``ops/gdn/hetero_recipe_conv.py``. Importing this package builds nothing."""

from isoexec.ops.gdn.conv_sm100_90.spec import ARCH, IMPLS, OP_CLASS, RECIPE_ID, TWIN_OP_CLASS

__all__ = ["ARCH", "IMPLS", "OP_CLASS", "RECIPE_ID", "TWIN_OP_CLASS"]
