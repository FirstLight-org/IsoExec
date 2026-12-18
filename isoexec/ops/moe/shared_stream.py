"""Engine shared-expert overlap: the shared expert on a side stream while routing and the routed experts run.

Scheduling only. Both branches read ``x`` and write disjoint buffers; the main stream waits for the side stream
before anything reads the shared branch's results. Graph capture records the fork/join as graph edges.
"""

from __future__ import annotations

import os
from typing import Callable, TypeVar

import torch

R = TypeVar("R")
S = TypeVar("S")
_STREAMS: dict = {}


def enabled(x: torch.Tensor) -> bool:
    return (os.environ.get("ISOEXEC_MOE_SHARED_STREAM", "1") == "1" and x.is_cuda
            and not torch.is_grad_enabled())


def _side(device: torch.device) -> torch.cuda.Stream:
    s = _STREAMS.get(device)
    if s is None:
        s = _STREAMS[device] = torch.cuda.Stream(device=device)
    return s


def _record(value, stream) -> None:
    """Tell the caching allocator that side-stream outputs are used on ``stream``."""
    if isinstance(value, torch.Tensor):
        value.record_stream(stream)
    elif isinstance(value, (tuple, list)):
        for v in value:
            _record(v, stream)
    elif hasattr(value, "__dataclass_fields__"):
        for name in value.__dataclass_fields__:
            v = getattr(value, name)
            if isinstance(v, (torch.Tensor, tuple, list)):
                _record(v, stream)


def overlapped(x: torch.Tensor, shared: Callable[[], S], routed: Callable[[], R]) -> tuple[R, S]:
    """``(routed(), shared())`` with ``shared`` on a side stream when enabled, else in this order."""
    if not enabled(x):
        r = routed()
        return r, shared()
    main = torch.cuda.current_stream(x.device)
    side = _side(x.device)
    side.wait_stream(main)
    try:
        with torch.cuda.stream(side):
            s = shared()
        r = routed()
    finally:
        # Joined on every exit, an exception included: whatever the side stream enqueued (it reads ``x``) is
        # ordered before anything the main stream does next -- a caller that catches the error and frees or
        # reuses ``x`` -- and a graph capture never ends with an unjoined side stream.
        main.wait_stream(side)
    _record(s, main)
    return r, s
