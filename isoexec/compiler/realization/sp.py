"""Primitives for adapting stage graphs to native trainer sequence parallelism (SP).

Under SP the residual stream between components holds this TP rank's equal, rank-ordered token
chunk. The first stage scatters the Embedding output once; component seams gather tokens
and reduce-scatter their outputs, and the LMHead gathers the stream before the head.
"""

from __future__ import annotations

import operator
from collections.abc import Callable

import torch
from torch import fx

from isoexec.nn import GDN, MLP, Attention, Embedding, LMHead, MoE, RMSNorm

# Components whose bound seams read and return this rank's token chunk.
_CHUNKED = (RMSNorm, Attention, GDN, MLP, MoE)


def sequence_parallel_role(owner) -> str | None:
    """How the native SP pass carries ``owner``: ``"source"`` (its output is the whole stream, scattered once),
    ``"chunked"`` (reads and returns this rank's chunk), ``"head"`` (reads the chunk, returns gathered rows) or None
    (refused). The release kinds are listed here; a package's own kind states its form with ``NATIVE_LAYOUT``
    (EMBEDDING, DECODER, PRESERVE) and implements it under ``Placement.sp``."""
    import isoexec.nn as inn
    from isoexec.schema.token_layout import TokenLayoutEffect

    if isinstance(owner, Embedding):
        return "source"
    if isinstance(owner, LMHead):
        return "head"
    if isinstance(owner, _CHUNKED):
        return "chunked"
    if isinstance(owner, tuple(getattr(inn, name) for name in inn.COMPONENTS)):
        return None
    layout = getattr(owner, "NATIVE_LAYOUT", None)
    if layout is None:
        return None
    return {TokenLayoutEffect.EMBEDDING: "source", TokenLayoutEffect.DECODER: "chunked",
            TokenLayoutEffect.PRESERVE: "chunked"}.get(layout.effect)


def _token_axis(owner) -> int:
    layout = getattr(owner, "NATIVE_LAYOUT", None)
    return 0 if layout is None else layout.token_axis


def _declared_outputs(owner) -> tuple[int, ...] | None:
    """The tuple-output positions a package component declares chunked under SP (``Component.
    sequence_parallel_outputs``), or None (the single-stream form)."""
    declare = getattr(owner, "sequence_parallel_outputs", None)
    return None if declare is None else declare()


def _scatter_along(scatter: Callable[[torch.Tensor], torch.Tensor], axis: int):
    """``scatter`` (rows, dim 0) of a stream whose token axis is ``axis``: the dims before it are of size 1."""
    if axis == 0:
        return scatter

    def scatter_tokens(x: torch.Tensor) -> torch.Tensor:
        lead = tuple(x.shape[:axis])
        if any(int(d) != 1 for d in lead):
            raise ValueError(f"native SP scatters along axis {axis} only behind dims of size 1, got {tuple(x.shape)}")
        chunk = scatter(x.reshape(x.shape[axis:]))
        return chunk.view(*lead, *chunk.shape)

    scatter_tokens.__name__ = scatter_tokens.__qualname__ = f"{getattr(scatter, '__name__', 'seq_scatter')}_axis{axis}"
    return scatter_tokens


def _rows_view(node: fx.Node, axis: int) -> bool:
    """``view(chunk, [-1, *width])`` that folds the dims up to the token axis into rows and keeps the ones after it."""
    from isoexec.compiler.capture.export_normalize import _checked_output

    source, target = node.args[0], list(node.args[1])
    if target[:1] != [-1] or not all(isinstance(d, int) and d > 0 for d in target[1:]):
        return False
    if source.op == "call_function" and source.target is _checked_output:
        shape = list(source.args[3])
    else:
        value = source.meta.get("val")
        if value is None:
            return False
        shape = list(value.shape)
    return all(isinstance(d, int) for d in shape[axis + 1:]) and [int(d) for d in shape[axis + 1:]] == target[1:]


def prepare_sequence_parallel_graph(
    module: fx.GraphModule, *, tp_size: int, scatter: Callable[[torch.Tensor], torch.Tensor],
) -> None:
    """Carry this rank's token chunk between the stage's components and adjust captured checks.

    The first PP stage scatters its Embedding output once; a later stage receives the chunk as
    ``hidden_states`` as a ``[T // TP, hidden]`` stream. From there to the LMHead,
    the stream may pass only through RMSNorm, Attention, GDN, MLP, and MoE calls (and a package component
    declaring a chunk-to-chunk ``NATIVE_LAYOUT``, ``sequence_parallel_role``), their tuple outputs, and
    ``aten.add.Tensor`` of two chunks; other operations on it are refused. Checks of
    chunked outputs expect ``T // tp_size`` rows and the gathered LMHead output expects ``T``. A
    stage with an LMHead must return its output; a stage without one returns the chunk.

    A package component may carry several chunked tensors (``Component.sequence_parallel_outputs``: the
    positions of its tuple outputs that hold this rank's chunk, the others complete on every rank, e.g. cross-row
    state) along the token axis its ``NATIVE_LAYOUT`` states (the dims before it of size 1). Such a source has each
    declared output scattered; such a component takes chunks at any argument (it knows which of its inputs are
    chunks), and its declared outputs' checks expect the chunk along that axis (contiguous). A chunk reshaped to
    ``[-1, width...]`` (the head's rows) stays a chunk, along dim 0.
    """
    from isoexec.compiler.capture.export_normalize import _checked_output
    from isoexec.compiler.outputs import model_outputs

    graph = module.graph
    owners = {node: module.get_submodule(str(node.target)) for node in graph.nodes if node.op == "call_module"}
    roles = {node: sequence_parallel_role(owner) for node, owner in owners.items()}
    embeddings = [node for node, role in roles.items() if role == "source"]
    if len(embeddings) > 1:
        raise ValueError(f"Native SP requires at most one Embedding call in the stage, got {len(embeddings)}")
    chunked: dict = {}           # node -> token axis of the chunk it holds
    if embeddings:
        source = embeddings[0]
        owner = owners[source]
        picks, axis = _declared_outputs(owner), _token_axis(owner)
        if picks is None:
            stream = next(iter(source.users))
            if len(source.users) != 1 or stream.target is not _checked_output:
                raise ValueError("Native SP requires the Embedding output to be one captured component output")
            streams = [stream]
        else:
            items = {user.args[1]: user for user in source.users
                     if user.op == "call_function" and user.target is operator.getitem}
            streams = []
            for index in picks:
                checks = [u for u in items[index].users if u.target is _checked_output] if index in items else []
                if len(checks) != 1:
                    raise ValueError(f"{source.name}: output {index} is not one captured component output")
                streams.append(checks[0])
        tokens = streams[0].args[3][axis]
        if not isinstance(tokens, fx.Node):
            raise ValueError("Native SP requires a symbolic captured token count")
        if any(stream.args[3][axis] is not tokens for stream in streams):
            raise ValueError(f"{source.name}: the chunked outputs hold different token counts")
        split = _scatter_along(scatter, axis)
        last = max(streams, key=lambda n: list(graph.nodes).index(n))
        for stream in streams:
            with graph.inserting_after(stream):
                chunk = graph.call_function(split, (stream,))
            stream.replace_all_uses_with(chunk, delete_user_cb=lambda user, chunk=chunk: user is not chunk)
            chunked[chunk] = axis
            if stream is last:
                last = chunk
        with graph.inserting_after(last):
            local = start = graph.call_function(operator.floordiv, (tokens, tp_size))
    else:
        chunk = next((node for node in graph.nodes if node.op == "placeholder" and node.name == "hidden_states"), None)
        # prepare_pipeline_graph derives the token count from the received rows, which are this rank's chunk.
        local = next((node for node in graph.nodes if node.target is torch.ops.aten.sym_size.int
                      and node.args == (chunk, 0)), None)
        if chunk is None or local is None:
            raise ValueError("Native SP requires an Embedding or a hidden_states input sized by its rows")
        with graph.inserting_after(local):
            tokens = start = graph.call_function(operator.mul, (local, tp_size))
        chunked[chunk] = 0

    has_head = any(role == "head" for role in roles.values())
    mixed: dict = {}             # component call -> (its chunked output positions, their token axis)
    nodes = list(graph.nodes)
    for node in nodes[nodes.index(start) + 1:]:
        if node.op == "call_function" and node.target is operator.getitem and node.args[0] in mixed:
            picks, axis = mixed[node.args[0]]
            if node.args[1] in picks:
                chunked[node] = axis
            continue
        inputs = [value for value in node.all_input_nodes if value in chunked]
        if not inputs:
            continue
        if node.op == "call_module":
            owner, role = owners[node], roles[node]
            picks = _declared_outputs(owner)
            if role == "chunked" and picks is not None:
                if all(user.op == "call_function" and user.target is operator.getitem for user in node.users):
                    mixed[node] = (frozenset(picks), _token_axis(owner))
                elif tuple(picks) == (0,):
                    chunked[node] = _token_axis(owner)      # one tensor out: the chunk
                else:
                    raise ValueError(f"{node.name}: {type(owner).__name__} declares chunked outputs {picks} of a "
                                     f"non-tuple output")
                continue
            if role not in ("chunked", "head") or inputs != [node.args[0]]:
                raise ValueError(f"{node.name}: native SP cannot pass the token chunk to {type(owner).__name__}")
            if role == "chunked":
                chunked[node] = _token_axis(owner)
        elif node.op == "call_function" and node.target is _checked_output:
            if node.args[0] not in chunked:
                if roles.get(node.args[0]) == "head":       # the gathered rows
                    shape = list(node.args[3])
                    if shape[0] is not tokens and shape[0] is not local:
                        raise ValueError(f"{node.args[2]}: native SP requires the captured token count as dim 0")
                    node.args = (*node.args[:3], [tokens, *shape[1:]], *node.args[4:])
                continue        # otherwise a complete output of a component that also returns chunks
            axis = chunked[node.args[0]]
            shape, strides = list(node.args[3]), list(node.args[4])
            if shape[axis] is not tokens and shape[axis] is not local:
                raise ValueError(f"{node.args[2]}: native SP requires the captured token count at axis {axis}")
            shape[axis] = local
            for dim in range(axis):
                if shape[dim] != 1 or not isinstance(strides[axis], int):
                    raise ValueError(f"{node.args[2]}: native SP carries a chunk along axis {axis} only behind "
                                     f"dims of size 1 (contiguous), got shape {shape}")
                with graph.inserting_before(node):
                    strides[dim] = graph.call_function(operator.mul, (local, strides[axis]))
                if "isoexec_logical_layer" in node.meta:      # inside its layer's region (full recompute)
                    strides[dim].meta["isoexec_logical_layer"] = node.meta["isoexec_logical_layer"]
            node.args = (*node.args[:3], shape, strides, *node.args[5:])
            chunked[node] = axis
        elif node.op == "output":
            if has_head and model_outputs(node.args[0])[0] in chunked:
                raise ValueError("Native SP requires a stage with an LMHead to return its gathered output")
        elif node.op == "call_function" and (node.target in (operator.getitem, getattr) or (
                node.target is torch.ops.aten.add.Tensor and len(inputs) == len(node.all_input_nodes) == 2)):
            chunked[node] = chunked[node.args[0]]
        elif (node.op == "call_function" and node.target in (torch.ops.aten.view.default, torch.ops.aten.reshape.default)
              and inputs == [node.args[0]] and _rows_view(node, chunked[node.args[0]])):
            chunked[node] = 0    # the dims up to the token axis folded into rows: the chunk's rows
        else:
            raise ValueError(f"{node.name}: native SP does not support {node.target} on the token chunk")
    graph.lint()
    module.recompile()
