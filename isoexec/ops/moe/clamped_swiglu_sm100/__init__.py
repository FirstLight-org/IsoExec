"""Shared pieces of the GLM clamped-SwiGLU recipes. No expert kernel lives here: the V4.1 experts' BF16 rows and
backward are in ``moe/deepseek_v41_sm100/rows.py``.

* ``packing``: an import alias of ``moe/deepseek_v41_sm100/packing`` (``models/deepseek_v4_1_flash/block.py``
  imports it from here).
* ``csrc/clamped_numerics.cuh``: the scalar programs of the clamped recipes, included by
  ``collectives/detreduce_sm100/csrc/detreduce.cu``, whose GLM FP8 EP-prep kernel uses its activation quantizer.
"""
