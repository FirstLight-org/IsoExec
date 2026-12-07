"""The V4.1 trainer under sequence parallelism (CPU): the native SP pass on the captured trainer graph, the row split
of the decoder rows, and the admission."""
import json
import operator
from pathlib import Path

import pytest
import torch

from isoexec.compiler.source import ModelSource
from isoexec.models.deepseek_v4_1_flash import config as C

FIXTURES = Path(__file__).parent / "fixtures"
SOURCE = ModelSource("isoexec.models.deepseek_v4_1_flash")
TP = 2


def _trainer_graph():
    from isoexec.compiler.capture.capture import capture
    from isoexec.compiler.text import text_inputs
    raw = json.loads((FIXTURES / "debug_config.json").read_text())
    raw["isoexec_recipe"] = C.LOWBIT_RECIPE
    model = SOURCE.build_meta(raw).train(True)
    inputs = text_inputs(model, device="cpu", max_tokens=16, profile="trainer")
    return capture(model, inputs.args, inputs.kwargs, dynamic_shapes=inputs.dynamic_shapes,
                   root_layouts=inputs.root_layouts, seq=inputs.seq).program


def test_sp_pass_scatters_the_embedding_outputs_and_carries_the_chunk_to_the_head():
    """Every per-token output of the embedding is scattered along dim 1; the blocks' carry outputs (x, pre, out, post,
    comb) and the head stage's are checked at this rank's chunk with their contiguous strides; the cross-row state
    (the decoder global KV, compressed KV, top-k) keeps its full captured shape; the LMHead returns every row."""
    from isoexec.compiler.capture.export_normalize import _checked_output
    from isoexec.compiler.realization.sp import prepare_sequence_parallel_graph

    module = _trainer_graph()
    scattered = []

    def seq_scatter(x):
        scattered.append(x)
        return x

    prepare_sequence_parallel_graph(module, tp_size=TP, scatter=seq_scatter)
    nodes = list(module.graph.nodes)
    scatters = [n for n in nodes if n.op == "call_function" and "seq_scatter" in getattr(n.target, "__name__", "")]
    embed = next(n for n in nodes if n.op == "call_module" and n.target == "embed")
    assert len(scatters) == len(embed.users)               # x, pre (and the Engram hashes when the tower has them)
    local = next(n for n in nodes if n.op == "call_function" and n.target is operator.floordiv
                 and n.args[1] == TP)
    checks = [n for n in nodes if n.op == "call_function" and n.target is _checked_output]
    carry = [n for n in checks if n.args[2].startswith(("encoder.", "decoder.")) and len(n.args[3]) >= 3
             and n.args[3][0] == 1]
    assert carry and all(n.args[3][1] is local for n in carry)
    assert all(isinstance(n.args[4][0], torch.fx.Node) and n.args[4][0].args[0] is local for n in carry)
    state = [n for n in checks if n.args[2] == "decoder.entry" and n.args[3][0] != 1]
    assert state and all(n.args[3][0] is not local for n in state)
    norm = next(n for n in checks if n.args[2] == "norm")
    assert norm.args[3][1] is local
    head = next(n for n in checks if n.args[2] == "head")
    assert head.args[3][0] is not local


def test_decoder_rows_split_by_the_equal_chunks():
    from isoexec.models.deepseek_v4_1_flash.sequence_parallel import SpRows
    index = torch.tensor([1, 2, 3, 6, 7, 12, 13, 14, 15])          # ascending decoder rows of 16 tokens, TP 4
    got = [SpRows.subset(index, 16, 4, r) for r in range(4)]
    assert all(s.counts == (3, 2, 0, 4) for s in got)
    assert [s.local.tolist() for s in got] == [[1, 2, 3], [2, 3], [], [0, 1, 2, 3]]
    assert torch.cat([s.local + 4 * s.rank for s in got]).tolist() == index.tolist()
    with pytest.raises(ValueError, match="CED_SP_ROW_ORDER"):
        SpRows.subset(torch.tensor([3, 1]), 16, 4, 0)
    with pytest.raises(ValueError, match="equal chunks"):
        SpRows.chunks(18, 4, 0)


def test_sp_is_admitted_on_the_trainer_with_ep_only():
    """SP runs on the trainer at TP > 1 with EP > 1 (each rank's chunk is its MoE home rows); refused otherwise."""
    from dataclasses import replace

    from isoexec.models.deepseek_v4_1_flash.admission import Refusal, admit
    from isoexec.models.deepseek_v4_1_flash.block import V41Layer
    from isoexec.models.deepseek_v4_1_flash.tests.test_deepseek_v4_1_flash_cpu import placement
    model = SOURCE.build_meta(json.loads((FIXTURES / "debug_config.json").read_text()))
    cfg = next(m.cfg for m in model.modules() if isinstance(m, V41Layer))
    admit(cfg, replace(placement(2, 0, 2, 0, "trainer"), sp=True), "decoder.blocks.0")
    for refused in (placement(2, 0, 1, 0, "trainer"), placement(2, 0, 2, 0, "engine")):
        with pytest.raises(Refusal, match="sequence parallelism"):
            admit(cfg, replace(refused, sp=True), "decoder.blocks.0")


def test_mlp_chunks_split_the_forward_experts_into_exactly_n_calls(monkeypatch):
    """``lowbit_training.experts_with_outputs(parts=n)``: exactly n pieces (``tensor_split``'s sizes), each at
    ``ceil(width / n)`` rows; an empty piece is still called at EP > 1 (every rank enters every exchange) and skipped
    at EP 1; ``parts = 1`` is the unchunked call sequence (workspace chunks of ``width``)."""
    from types import SimpleNamespace

    from isoexec.ops.moe.deepseek_v41_sm100 import lowbit_training as LT
    assert [hi - lo for lo, hi in LT.pieces(10, 4)] == [t.shape[0] for t in torch.arange(10).tensor_split(4)]
    assert LT.pieces(5, 8) == [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 5), (5, 5), (5, 5)]
    calls = []

    def experts(ws, x, ids, w, packed, *, limit, width):
        calls.append((x.shape[0], width))
        ws.last = x
        out = torch.zeros((max(width, x.shape[0]), x.shape[1]), dtype=x.dtype)
        out[:x.shape[0]] = x * 2
        return out
    monkeypatch.setattr(LT.ml, "experts", experts)
    monkeypatch.setattr(LT.ml, "expert_outputs", lambda ws, take: ws.last[:take].unsqueeze(0))
    ws = SimpleNamespace(hidden=2, top_k=1, cap=4, world=2)
    x = torch.arange(10.0).view(5, 2).to(torch.bfloat16)
    ids, w = torch.zeros((5, 2), dtype=torch.int32), torch.zeros((5, 2))
    y, ye = LT.experts_with_outputs(ws, x, ids, w, None, limit=1.0, width=7, parts=8)
    assert torch.equal(y, x * 2) and torch.equal(ye[0], x)
    assert calls == [(1, 1)] * 5 + [(0, 1)] * 3
    calls.clear()
    ws.world = 1
    assert torch.equal(LT.experts_with_outputs(ws, x, ids, w, None, limit=1.0, parts=8)[0], x * 2)
    assert calls == [(1, 1)] * 5
    calls.clear()
    assert torch.equal(LT.experts_with_outputs(ws, x, ids, w, None, limit=1.0, width=7)[0], x * 2)
    assert calls == [(4, 4), (1, 4)]


def test_mlp_chunks_are_refused_for_a_stage_whose_mlp_does_not_chunk():
    from torch import fx, nn

    from isoexec.runtimes.megatron._binding import set_mlp_chunks
    module = fx.GraphModule(nn.Module(), fx.Graph())
    assert set_mlp_chunks(module, 1) == 1
    with pytest.raises(ValueError, match="no chunked MLP"):
        set_mlp_chunks(module, 64)
    with pytest.raises(ValueError, match="positive int"):
        set_mlp_chunks(module, 0)


def test_sp_graph_admits_full_recompute_regions():
    """Full uniform recompute over the SP graph: the strides the SP pass derives for a layer's chunked outputs (rows
    x the token axis's stride) belong to that layer, so every layer's region still takes its inputs from before it
    (``_recompute.checkpoint_layers``)."""
    from isoexec.compiler.realization.sp import prepare_sequence_parallel_graph
    from isoexec.runtimes.megatron._recompute import checkpoint_layers

    module = _trainer_graph()
    prepare_sequence_parallel_graph(module, tp_size=TP, scatter=lambda x: x)
    regions = checkpoint_layers(module, span=1)
    assert len(regions) == len({n.meta["isoexec_logical_layer"] for n in _trainer_graph().graph.nodes
                                if "isoexec_logical_layer" in n.meta
                                and n.op not in ("placeholder", "get_attr", "output")})
