"""Scope for a block's large temporaries: a runtime whose pool never gives memory back (vLLM sleep mode) installs one
that frees them on exit. Injected here because ``core`` and model packages may not import a runtime."""

from __future__ import annotations

import contextlib
from typing import Callable, ContextManager

_SCOPE: Callable[[], ContextManager] | None = None


def set_scratch_scope(factory: Callable[[], ContextManager] | None) -> None:
    """Install the process's scratch scope (a context-manager factory); ``None`` restores the empty default."""
    global _SCOPE
    _SCOPE = factory


def scratch_scope() -> ContextManager:
    """The installed scratch scope, or an empty one."""
    return _SCOPE() if _SCOPE is not None else contextlib.nullcontext()


__all__ = ["scratch_scope", "set_scratch_scope"]
