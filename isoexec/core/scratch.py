"""Where the device memory of a block's temporaries goes once they are freed.

Code that allocates and frees large temporaries outside a forward (a kernel warm-up, a one-time re-layout) runs them
in ``scratch_scope()`` and frees them before the block exits. By default the scope does nothing and PyTorch's
caching allocator returns the memory at its next ``empty_cache``. A runtime that routes allocations to a pool which
gives nothing back while it is allocated from (vLLM's load in sleep mode) installs a scope that routes the block to a
pool of its own and gives that pool's free memory back when the block exits (``set_scratch_scope``). Runtime policy is
injected here because ``core`` and the model packages may not import a runtime.
"""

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
