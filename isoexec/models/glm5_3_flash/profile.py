"""Per-component time breakdown of the GLM-5.3-Flash model path, behind ``ISOEXEC_GLM53_PROFILE=1``.

Off (the default): nothing is wrapped and no device synchronisation is added. On: the component functions below are
wrapped once per process; every boundary synchronises the device, and the exclusive seconds of each component are
accumulated per

    side       ``rollout`` (engine steps), ``train`` (trainer forward with autograd), ``score`` (trainer forward
               without autograd)
    layer      decoder layer index, or ``-`` (embedding, final norm, head)
    component  ``mhc`` (split + merge), ``norm``, ``kda``, ``projections`` (the sparse layer's token-wise projections
               and o_proj), ``selector``, ``attention``, ``cache`` (engine page writes and pool updates), ``mlp`` /
               ``moe``, ``embedding``, ``final``, ``head``, ``other`` (the rest of a layer call), and ``backward`` (a
               trainer layer's whole backward: between the gradient hooks of its output and its input)

with the first call of each key kept apart from the later ones (first step vs steady state: lazy kernel loads, JIT
and allocator warm-up land in the first). A line ``[GLM53-PROFILE] {...}`` is printed at most every
``ISOEXEC_GLM53_PROFILE_EVERY`` seconds (default 30) and at exit; ``report()`` returns the table.

A profiled run measures synchronised launches, so its total is not the unprofiled wall time.
"""
from __future__ import annotations

import atexit
import functools
import json
import os
import time

import torch

ENV = "ISOEXEC_GLM53_PROFILE"
ON = os.environ.get(ENV, "0") == "1"
EVERY = float(os.environ.get("ISOEXEC_GLM53_PROFILE_EVERY", "30"))

_TABLE: dict = {}          # (side, layer, component) -> [first seconds, later seconds, later calls]
_STACK: list = []          # [component, start, child seconds]
_CONTEXT = {"side": "-", "layer": "-"}
_STATE = {"installed": False, "printed": 0.0, "forwards": {}}


def _now() -> float:
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()
    return time.perf_counter()


def _add(component: str, seconds: float) -> None:
    key = (_CONTEXT["side"], _CONTEXT["layer"], component)
    row = _TABLE.get(key)
    if row is None:
        _TABLE[key] = [seconds, 0.0, 0]
    else:
        row[1] += seconds
        row[2] += 1


class span:
    """Exclusive time of ``component`` (time inside nested spans goes to them)."""

    def __init__(self, component: str) -> None:
        self.component = component

    def __enter__(self):
        _STACK.append([self.component, _now(), 0.0])
        return self

    def __exit__(self, *exc):
        component, start, children = _STACK.pop()
        total = _now() - start
        _add(component, total - children)
        if _STACK:
            _STACK[-1][2] += total
        return False


def timed(component):
    """Wrap ``fn`` in a span; ``component`` may be a function of the call's first argument."""
    def wrap(fn):
        @functools.wraps(fn)
        def call(*args, **kwargs):
            name = component(args[0]) if callable(component) else component
            with span(name):
                return fn(*args, **kwargs)
        call.__glm53_profiled__ = True
        return call
    return wrap


def _patch(owner, name, component) -> None:
    fn = getattr(owner, name)
    if not getattr(fn, "__glm53_profiled__", False):
        setattr(owner, name, timed(component)(fn))


def install() -> None:
    """Wrap the component functions (once per process). Launch structure and arithmetic are untouched."""
    if _STATE["installed"]:
        return
    _STATE["installed"] = True
    from isoexec.ops.attention.glm_kpool_sm100 import absorbed, engine as paged, ops as selector

    from . import attention, layers

    for name in ("mhc_split", "mhc_merge"):
        _patch(layers, name, "mhc")
    _patch(layers, "rms", "norm")
    _patch(attention, "_rms", "norm")
    for name in ("forward_train", "engine_step"):
        _patch(layers.GlmKda, name, "kda")
    _patch(layers.GlmBlock, "ffn", lambda block: "mlp" if block.dense else "moe")
    for name in ("tokens", "_out"):
        _patch(attention.GlmSparseAttention, name, "projections")
    _patch(selector, "glm_kpool_select", "selector")
    _patch(absorbed, "glm_abs_attention", "attention")
    _patch(paged, "select", "selector")
    _patch(paged, "abs_attention", "attention")
    for name in ("write", "update_pools"):
        _patch(paged, name, "cache")
    atexit.register(emit, True)


def side_of(placement) -> str:
    if placement is not None and placement.side == "engine":
        return "rollout"
    return "train" if torch.is_grad_enabled() else "score"


class scope:
    """One component call of the runtime model: sets the side and layer of everything timed inside it; the time not
    claimed by a wrapped function goes to ``component``."""

    def __init__(self, placement, layer, component: str) -> None:
        self.context = {"side": side_of(placement), "layer": "-" if layer is None else str(layer)}
        self.component = component

    def __enter__(self):
        install()
        self.previous = dict(_CONTEXT)
        _CONTEXT.update(self.context)
        self.span = span(self.component)
        self.span.__enter__()
        return self

    def __exit__(self, *exc):
        self.span.__exit__(*exc)
        _CONTEXT.update(self.previous)
        if self.component == "embedding":
            forwards = _STATE["forwards"]
            forwards[self.context["side"]] = forwards.get(self.context["side"], 0) + 1
            emit()
        return False


_BACKWARD: dict = {}


def backward_marks(layer: int, x, out) -> None:
    """Trainer, autograd on: time layer ``layer``'s backward as the interval between the gradient reaching its output
    and the gradient reaching its input (both synchronised)."""
    def at_output(grad):
        _BACKWARD[layer] = _now()
        return None

    def at_input(grad):
        start = _BACKWARD.pop(layer, None)
        if start is not None:
            previous = dict(_CONTEXT)
            _CONTEXT.update(side="train", layer=str(layer))
            _add("backward", _now() - start)
            _CONTEXT.update(previous)
        return None
    if out.requires_grad and x.requires_grad:
        out.register_hook(at_output)
        x.register_hook(at_input)


def report() -> dict:
    """``{side: {"forwards": n, "first": {layer.component: s}, "steady": {layer.component: [mean s, calls]}}}``."""
    out: dict = {}
    for (side, layer, component), (first, later, calls) in sorted(_TABLE.items()):
        entry = out.setdefault(side, {"forwards": _STATE["forwards"].get(side, 0), "first": {}, "steady": {}})
        key = f"{layer}.{component}"
        entry["first"][key] = round(first, 6)
        if calls:
            entry["steady"][key] = [round(later / calls, 6), calls]
    return out


def emit(final: bool = False) -> None:
    now = time.perf_counter()
    if not _TABLE or (not final and now - _STATE["printed"] < EVERY):
        return
    _STATE["printed"] = now
    for side, entry in report().items():
        print("[GLM53-PROFILE] " + json.dumps({"pid": os.getpid(), "side": side, "final": final, **entry},
                                             separators=(",", ":")), flush=True)


__all__ = ["ENV", "ON", "backward_marks", "emit", "install", "report", "scope", "span", "timed"]
