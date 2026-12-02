"""Install the Blackwell side as the process-wide ``mm`` provider (``ops/mm/hetero_gemm/provider.py``)."""

from __future__ import annotations

from isoexec.ops.mm.hetero_gemm import provider

from .spec import IMPL_ID, OP_CLASS

__all__ = ["IMPL_ID", "OP_CLASS", "install", "installed", "record", "stats"]

installed = provider.installed
record = provider.record
stats = provider.stats


def install() -> bool:
    return provider.install(OP_CLASS)
