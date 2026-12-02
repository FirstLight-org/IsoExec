"""Host adapters of ``logprobs_sm100_90`` (the names ``ops/logprobs/resolve.py`` and the engine's hooks read):
``logprobs_sm90``'s adapters on the class kernels."""

from __future__ import annotations

from isoexec.ops.logprobs import hetero_recipe as recipe
from isoexec.ops.logprobs.hetero_logprobs.binding import side
from isoexec.ops.logprobs.logprobs_sm100_90.spec import ARCH

IMPL = recipe.IMPL_ID


def __getattr__(name: str):
    if name.startswith("__"):
        raise AttributeError(name)
    return getattr(side(ARCH).integration, name)


__all__ = ["IMPL"]
