"""The EXTENDED slice on released weights: released layers 0, 1, 2, 3, 4, 7 of GLM-5.3-Flash (``isoexec_subset``,
layout ``renamed``; built by ``examples/prepare_glm53_slice.py``, every tensor the released payload byte for byte).
What it adds to the four-layer slice: a KDA layer followed by an MoE (row 4), a second sparse layer (row 5) and three
MoE layers (rows 3, 4, 5).

In-process model (``model.GlmModel``), ``fp8_checkpoint``, both latent caches: the operands at step 0 are the
checkpoint's own codes; the trainer's whole-sequence pass == the engine's chunked prefill + decode at every position
for several chunkings; captured decode graphs == the eager engine == the trainer. The raw checkpoint codes the
in-process weights carry are released once the operands are held (three copies per FP8 parameter of three MoE layers
do not fit beside the test's own tensors).

The multiplexed TP / EP cells run on this slice through ``test_parallel_gpu.py`` with ``ISOEXEC_GLM53_SLICE`` set to
it; the whole-runtime path is the one-card SkyRL run (README).
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from isoexec.core.arch import live_device_arch

XSLICE = Path(os.environ["ISOEXEC_GLM53_XSLICE"]) if os.environ.get("ISOEXEC_GLM53_XSLICE") else None
pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or live_device_arch() != "sm100" or XSLICE is None or not XSLICE.is_dir(),
                                reason="needs an SM100 GPU and the extended GLM-5.3 slice checkpoint")

from isoexec.models.glm5_3_flash import config as gcfg  # noqa: E402
from isoexec.models.glm5_3_flash import seams  # noqa: E402
from isoexec.models.glm5_3_flash.model import GlmModel, ModelWeights  # noqa: E402
from isoexec.models.glm5_3_flash.seams import Fp8CheckpointProjections  # noqa: E402
from isoexec.models.glm5_3_flash.tests import test_decode_graphs_gpu as graph_tests  # noqa: E402
from isoexec.models.glm5_3_flash.tests import test_slice_model_gpu as slice_tests  # noqa: E402


@pytest.fixture(scope="module")
def world():
    geom = gcfg.geometry(json.loads((XSLICE / "config.json").read_text()))
    weights = ModelWeights.from_checkpoint(XSLICE, geom)
    models = {}

    def model(latent_cache):
        if latent_cache not in models:
            m = models[latent_cache] = GlmModel(geom, weights, Fp8CheckpointProjections(), latent_cache=latent_cache)
            m.release_checkpoint_codes()
        return models[latent_cache]
    yield geom, weights, model
    models.clear()
    seams.EP_DECODE["captured"].clear()
    weights.blocks.clear()
    weights.embed = weights.norm = weights.lm_head = None
    del weights, model
    gc.collect()
    torch.cuda.empty_cache()


def test_the_extended_slice_covers_what_the_four_layer_slice_lacks(world):
    geom, _, _ = world
    assert geom.sources == (0, 1, 2, 3, 4, 7) and geom.layout == "renamed"
    kinds = list(zip(geom.layers, geom.mlp_layers))
    assert kinds[4] == (gcfg.LAYER_KDA, "sparse")                           # a KDA layer followed by an MoE
    assert geom.sparse_layers == (3, 5)                                     # more than one sparse layer
    assert [i for i, k in enumerate(geom.mlp_layers) if k == "sparse"] == [3, 4, 5]     # more than one MoE layer
    assert kinds[:3] == [(gcfg.LAYER_KDA, "dense")] * 3


def test_step_0_operands_are_the_checkpoints_own_codes(world):
    """Decision A on the extended slice: every FP8 operand the forward reads is ``requantize(codes, scale)`` of the
    checkpoint's own tensors, read from the files again (released keys ``layers.{0, 1, 2, 3, 4, 7}``); the MoE of
    the KDA + MoE row and of the second sparse row == ``moe.reference_moe`` on the raw checkpoint tensors."""
    from isoexec.models.glm5_3_flash.layers import Checkpoint
    from isoexec.ops.mm.glm_fp8_sm100 import ue8m0
    from isoexec.ops.moe.glm_checkpoint_sm100 import ue8m0 as moe

    geom, _, model = world
    m = model("bf16")
    ck = Checkpoint(XSLICE)
    raw = lambda name: (ck.get(name + ".weight"), ck.get(name + ".weight_scale_inv"))
    tensors = slice_tests._fp8_tensors(m)
    total = bad = 0
    layers = set()
    for name, p, codes, exps in tensors:
        want = ue8m0.requantize(*raw(name))
        bad += slice_tests._bytes_differing(codes, want.codes) + slice_tests._bytes_differing(exps, want.exponents)
        total += codes.numel() + exps.numel()
        layers.add(int(name.split(".layers.")[1].split(".")[0]))
    ids, mask, _ = slice_tests._batch(2, 70, 77)
    lines = []
    with torch.no_grad():
        for row in (4, 5):
            w = m.blocks[row].w.ffn
            streams, _ = m.streams_train(ids, mask, upto=row)
            x = streams[:, 0].contiguous()
            got = m.p.moe(x, w)
            prefix = f"model.language_model.layers.{geom.checkpoint_layer(row)}.mlp"
            expert = lambda e: tuple(raw(f"{prefix}.experts.{e}.{n}") for n in ("gate_proj", "up_proj", "down_proj"))
            shared = tuple(raw(f"{prefix}.shared_experts.{n}") for n in ("gate_proj", "up_proj", "down_proj"))
            want, _ = moe.reference_moe(x, w.router, w.bias, expert, shared, SimpleNamespace(top_k=w.top_k, experts=w.count))
            d = slice_tests._diff(got, want)
            lines.append(f"row {row} (released layer {geom.checkpoint_layer(row)}) MoE vs reference_moe on the raw "
                         f"tensors: {got.numel()} values, {d} differ")
            assert d == 0
    ck.close()
    print(f"[XSLICE] step 0: operands vs requantize(checkpoint codes, scale) read from the files: {len(tensors)} FP8 "
          f"tensors of released layers {sorted(layers)}, {total} bytes, {bad} differ; " + "; ".join(lines), flush=True)
    assert bad == 0 and len(tensors) == 3 * 3 + 2 * 4 + 3 * 3 * 289 and layers == {0, 1, 2, 3, 4, 7}


@pytest.mark.parametrize("latent_cache", ["bf16", "fp8"])
def test_trainer_equals_engine(world, latent_cache):
    """Logits and log-probs of every valid position: the trainer's whole-sequence pass == the engine's steps, for
    one-chunk prefill, chunked prefill + decode, uneven chunks, and a batch past one pool page."""
    _, _, model = world
    m = model(latent_cache)
    ids, mask, targets = slice_tests._batch(3, 200, 11, pads=[(0, 0), (37, 0), (0, 61)])
    slice_tests._relation(m, ids, mask, targets, ([4096], [64, 1], [7, 13, 1]), f"extended slice, {latent_cache}")
    ids, mask, targets = slice_tests._batch(2, 650, 12, pads=[(0, 0), (0, 233)])
    slice_tests._relation(m, ids, mask, targets, ([256, 1],), f"extended slice, {latent_cache}")


@pytest.mark.parametrize("latent_cache", ["bf16", "fp8"])
def test_decode_graphs_equal_the_eager_engine_and_the_trainer(world, latent_cache):
    """Requests joining (chunked prefill) and finishing at different steps: every decode step replayed from a
    captured graph (sizes 1, 2, 4, 8) == the eager engine's step == the trainer's positions."""
    _, _, model = world
    m = model(latent_cache)
    ids, mask, targets = graph_tests._ids(seed=5)
    steps = graph_tests.schedule()
    with torch.no_grad():
        want = m.forward_train(ids, mask).logits
        eager = graph_tests.run(m.engine(len(graph_tests.PLAN), ids.shape[1], shuffle_blocks=3), ids, steps)
        eng = m.engine(len(graph_tests.PLAN), ids.shape[1], shuffle_blocks=3, decode_graphs=graph_tests.SIZES)
        got = graph_tests.run(eng, ids, steps)
    stats = eng.graph_stats
    bad = {"graph vs eager": graph_tests._differ(got, eager), "graph vs trainer": graph_tests._differ(got, want)}
    print(f"[XSLICE] decode graphs, latent {latent_cache}: {len(steps)} steps, {stats['eager']} eager, replays per "
          f"size {stats['replayed']}, captured (segments, breaks) {stats['captured']}; {want.numel()} logits: "
          f"differing {bad}", flush=True)
    assert not any(bad.values()) and set(stats["replayed"]) == set(graph_tests.SIZES)
    del eng
    seams.EP_DECODE["captured"].clear()
    gc.collect()
    torch.cuda.empty_cache()
