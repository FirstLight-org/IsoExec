"""The sparse-attention layer body on RELEASED weights (layer 3 of the four-layer FP8 slice): the trainer's
full-sequence forward == the engine's chunked prefill + decode through the paged caches, bit for bit at every
position, under both projection bindings of the seam (``bf16_master`` and the FP8 kernel's ``fp8_checkpoint``
forward) and both latent caches; the FP8 projection's rows do not depend on the launch's row count; backward runs and
repeats bitwise (``fp8_checkpoint``: the FP8 kernel's straight-through backward); the program identity of the slice under the 8-node
declaration."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from isoexec.core.arch import live_device_arch

SLICE = Path(os.environ["ISOEXEC_GLM53_SLICE"]) if os.environ.get("ISOEXEC_GLM53_SLICE") else None
pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or live_device_arch() != "sm100" or SLICE is None or not SLICE.is_dir(),
                                reason="needs an SM100 device and the four-layer GLM-5.3-Flash FP8 slice")

from isoexec.models.glm5_3_flash import config as gcfg  # noqa: E402
from isoexec.models.glm5_3_flash.attention import GlmSparseAttention, SparseAttentionWeights  # noqa: E402
from isoexec.models.glm5_3_flash.seams import Bf16MasterProjections, Fp8CheckpointProjections  # noqa: E402

BINDINGS = {"bf16_master": Bf16MasterProjections, "fp8_checkpoint": Fp8CheckpointProjections}


@pytest.fixture(scope="module")
def layer():
    geom = gcfg.geometry(json.loads((SLICE / "config.json").read_text()))
    assert geom.sparse_layers == (3,)
    return geom, SparseAttentionWeights.from_checkpoint(SLICE, 3)


def _x(b, t, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, t, 4096, generator=g)
    return (x / x.square().mean(-1, keepdim=True).sqrt()).to("cuda", torch.bfloat16)


def _engine(att, x, mask, chunks, seed=3):
    b, t, _ = x.shape
    count = mask.sum(-1)
    first = mask.int().argmax(-1)
    nblk = (t + 63) // 64
    bt = torch.randperm(b * nblk, generator=torch.Generator().manual_seed(seed)).to("cuda", torch.int32).view(nblk, b).t().contiguous()
    cache = att.allocate(b * nblk)
    out = torch.zeros(b, t, 4096, dtype=torch.bfloat16, device="cuda")
    done = torch.zeros(b, dtype=torch.long, device="cuda")
    ci = 0
    while bool((done < count).any()):
        n = chunks[min(ci, len(chunks) - 1)]
        ci += 1
        req = torch.cat([torch.full((int(min(n, int(count[r] - done[r]))),), r, device="cuda") for r in range(b)])
        pos = torch.cat([torch.arange(int(done[r]), int(done[r]) + int(min(n, int(count[r] - done[r]))), device="cuda") for r in range(b)])
        src = first[req] + pos
        out[req, src] = att.engine_step(cache, bt, req, pos, x[req, src].contiguous(), (done // 4).int())
        done.scatter_reduce_(0, req, pos + 1, reduce="amax")
    return out


@pytest.mark.parametrize("latent_cache", ["bf16", "fp8"])
@pytest.mark.parametrize("projection", ["bf16_master", "fp8_checkpoint"])
def test_trainer_equals_engine_on_released_weights(layer, projection, latent_cache):
    geom, w = layer
    att = GlmSparseAttention(geom, w, BINDINGS[projection](), latent_cache=latent_cache)
    b, t = 2, 2150
    x = _x(b, t, 1)
    mask = torch.ones(b, t, dtype=torch.bool, device="cuda")
    mask[1, :29] = False
    with torch.no_grad():
        tr = att.forward_train(x, mask)
    assert torch.isfinite(tr.float()).all() and float(tr.float().abs().max()) > 0
    for chunks in ([4096], [512], [100, 1], [2100, 1]):
        e = _engine(att, x, mask, chunks)
        valid = mask[..., None].expand_as(tr)
        bad = int((e.view(torch.int16) != tr.view(torch.int16))[valid].sum())
        print(f"[relation] sparse layer trainer == engine, {projection}, latent {latent_cache}, chunks {chunks}: "
              f"{int(valid.sum())} values, {bad} differ")
        assert bad == 0, (chunks, bad, int(valid.sum()))


def test_fp8_projection_rows_do_not_depend_on_the_launch(layer):
    """Every FP8 projection of the layer through the seam: the same rows inside launches of 1, 2, 100, 512 and 4300
    rows (the engine's decode / chunk sizes and the trainer's whole batch) give the same bits."""
    _, w = layer
    p = Fp8CheckpointProjections()
    for name in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj"):
        pw = getattr(w, name)
        k = pw.codes.shape[1]
        x = (torch.randn(4300, k, generator=torch.Generator().manual_seed(k)) * 0.7).to("cuda", torch.bfloat16)
        full = p.linear(x, pw)
        assert torch.isfinite(full.float()).all() and float(full.float().abs().max()) > 0
        total = bad = 0
        for rows in (1, 2, 100, 512):
            for start in (0, 37, 4300 - rows):
                got = p.linear(x[start:start + rows].contiguous(), pw)
                bad += int((got.view(torch.int16) != full[start:start + rows].view(torch.int16)).sum())
                total += got.numel()
        sch = p.schedule(pw)
        print(f"[relation] fp8 projection {name} {tuple(pw.codes.shape)} segments {k // sch.segment_length}: rows at "
              f"launch sizes 1/2/100/512 vs 4300: {total} values, {bad} differ")
        assert bad == 0, (name, bad, total)


@pytest.mark.parametrize("projection", ["bf16_master", "fp8_checkpoint"])
def test_backward_on_released_weights_repeats(layer, projection):
    geom, w = layer
    att = GlmSparseAttention(geom, w, BINDINGS[projection]())
    x = _x(1, 300, 2)
    leaves = w.trainable()
    grads = []
    for _ in range(2):
        for v in leaves.values():
            v.requires_grad_(True)
            v.grad = None
        xr = x.clone().requires_grad_()
        y = att.forward_train(xr)
        y.float().square().mean().backward()
        grads.append([xr.grad.clone()] + [v.grad.clone() for v in leaves.values()])
        for v in leaves.values():
            v.requires_grad_(False)
    for a, c in zip(*grads):
        assert torch.isfinite(a.float()).all() and float(a.float().abs().max()) > 0
        assert torch.equal(a.view(torch.int16), c.view(torch.int16))


def test_identity_of_the_slice_under_the_8_node_declaration(layer):
    geom, _ = layer
    full = gcfg.geometry(json.loads((Path(__file__).parent / "fixtures" / "config.json").read_text()))
    deploy = Path(gcfg.__file__).parent / "deploy"
    node8, slice_dep = gcfg.Deployment.load(deploy / "node8x8.json"), gcfg.Deployment.load(deploy / "slice_4gpu.json")
    assert (node8.engine.tp, node8.engine.ep, node8.trainer.tp, node8.trainer.ep) == (8, 8, 4, 64)   # engine EP = TP
    gcfg.admit(geom, slice_dep)
    # the FP8 kernel package declares its K-shard schedules for d_max = 8: the engine's TP 8 and the trainer's TP 4 pass
    assert gcfg.kernel_lane_declaration()["d_max"] == 8
    gcfg.admit(full, node8)
    ident = gcfg.program_identity(geom, slice_dep)
    assert ident["projection_schedule"]["declaration"]["d_max"] == 8 and ident["declared"] == {"d_max": 8, "target_batch": 128}
    assert ident["kda"]["manifest"]["reducer"] == "chunk_recurrence.kda" and ident["kda"]["chunk"] == 64
    fp8 = gcfg.program_identity(geom, gcfg.Deployment(projection="fp8_checkpoint"))
    assert fp8["projection_schedule"]["schedules"]["self_attn.o_proj"]["max_tp"] == 8
    assert fp8["projection_schedule"]["schedules"]["self_attn.q_a_proj"]["max_tp"] == 1
    assert fp8["digest"] == gcfg.program_identity(geom, gcfg.Deployment()).get("digest")          # the class default
    assert fp8["digest"] != gcfg.program_identity(geom, gcfg.Deployment(projection="bf16_master")).get("digest")
    assert gcfg.layer_identity(geom, slice_dep, range(4)) == gcfg.layer_identity(full, node8, range(len(full.layers)))
    own = gcfg.expert_ownership(288, 64)
    assert own[0] == (0, 5) and own[1] == (5, 9) and own[-1] == (284, 288) and sorted({hi - lo for lo, hi in own}) == [4, 5]
    with pytest.raises(gcfg.GlmConfigError, match="GLM_TP_DEGREE"):
        gcfg.admit(full, gcfg.Deployment(gpus_per_node=3, engine=gcfg.EnginePlacement(tp=3), trainer=gcfg.TrainerPlacement(tp=3)))
