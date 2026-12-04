"""Megatron's parallel state for the tiers below the runtime adapters: ``ops/`` may not import Megatron itself
(``isoexec/checks/lint.py``), so it asks here."""

from __future__ import annotations


def tensor_parallel_degree() -> int | None:
    """Megatron's tensor-parallel world size, or ``None`` when Megatron is absent or its model-parallel state is not
    initialized in this process."""
    try:
        from megatron.core import parallel_state as ps
    except Exception:  # noqa: BLE001  (no Megatron in this process)
        return None
    if not ps.model_parallel_is_initialized():
        return None
    return int(ps.get_tensor_model_parallel_world_size())
