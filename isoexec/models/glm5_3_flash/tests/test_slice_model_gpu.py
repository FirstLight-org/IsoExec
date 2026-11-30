"""The four-layer slice model on RELEASED weights (layers 0-2 KDA + dense MLP, layer 3 sparse attention + 288-expert
MoE): the trainer's whole-sequence pass == the engine's chunked prefill + decode, logits and log-probs bit for bit at
every position, for several chunkings, both projection bindings and both latent caches; batch composition changes no
bit on either side; the grad-mode forward is the no-grad forward; backward reaches every trainable tensor and repeats
bitwise; under ``fp8_checkpoint`` the MoE's gradients are the FP8 kernel's ``ep_moe_train``'s, and after a simulated
optimizer step and a copy of the masters the trainer's and the engine's requantized FP8 operands and log-probs are
equal bit for bit. Token ids are random (the relation does not need text)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
import torch

from isoexec.core.arch import live_device_arch

SLICE = Path(os.environ["ISOEXEC_GLM53_SLICE"]) if os.environ.get("ISOEXEC_GLM53_SLICE") else None
pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or live_device_arch() != "sm100" or SLICE is None or not SLICE.is_dir(),
                                reason="needs an SM100 device and the four-layer GLM-5.3 FP8 slice")

from isoexec.models.glm5_3_flash import config as gcfg  # noqa: E402
from isoexec.models.glm5_3_flash.model import GlmModel, ModelWeights  # noqa: E402
from isoexec.models.glm5_3_flash.seams import Bf16MasterProjections, Fp8CheckpointProjections  # noqa: E402

BINDINGS = {"bf16_master": Bf16MasterProjections, "fp8_checkpoint": Fp8CheckpointProjections}
VARIANTS = [("bf16_master", "fp8"), ("fp8_checkpoint", "fp8"), ("bf16_master", "bf16"), ("fp8_checkpoint", "bf16")]


@pytest.fixture(scope="module")
def world():
    geom = gcfg.geometry(json.loads((SLICE / "config.json").read_text()))
    weights = ModelWeights.from_checkpoint(SLICE, geom)
    models = {}

    def model(projection, latent_cache="fp8"):
        if (projection, latent_cache) not in models:
            models[projection, latent_cache] = GlmModel(geom, weights, BINDINGS[projection](), latent_cache=latent_cache)
        return models[projection, latent_cache]
    return geom, weights, model


def _batch(b, t, seed, pads=()):
    """Random ids [b, t]; ``pads``: per row (left, right) invalid columns."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 154880, (b, t), generator=g).cuda()
    mask = torch.ones(b, t, dtype=torch.bool, device="cuda")
    for r, (left, right) in enumerate(pads):
        mask[r, :left] = False
        if right:
            mask[r, t - right:] = False
    targets = torch.randint(0, 154880, (b, t), generator=g).cuda()
    return ids, mask, targets


def _engine(model, ids, mask, chunks, *, shuffle=3):
    """Every request advances by ``chunks[i]`` tokens at call i (the last entry repeats). -> logits [N, V] row-major
    over the valid tokens (the trainer's order)."""
    b, t = ids.shape
    count = mask.sum(-1).tolist()
    first = mask.int().argmax(-1).tolist()
    eng = model.engine(b, t, shuffle_blocks=shuffle)
    out = [[] for _ in range(b)]
    done = [0] * b
    i = 0
    while any(done[r] < count[r] for r in range(b)):
        n = chunks[min(i, len(chunks) - 1)]
        i += 1
        feeds = {r: ids[r, first[r] + done[r]:first[r] + min(count[r], done[r] + n)] for r in range(b) if done[r] < count[r]}
        got = eng.step(feeds)
        off = 0
        for r in sorted(feeds):
            k = feeds[r].numel()
            out[r].append(got.logits[off:off + k])
            off += k
            done[r] += k
    return torch.cat([x for r in range(b) for x in out[r]])


def _diff(a, b):
    view = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
    return int(torch.count_nonzero(a.view(view) != b.view(view)))


def _relation(model, ids, mask, targets, plans, tag):
    with torch.no_grad():
        t0 = time.time()
        tr = model.forward_train(ids, mask)
        want = tr.logits
        tgt = tr.seq.gather(targets)
        want_lp = model.logprobs(want, tgt)
        t_train = time.time() - t0
    assert torch.isfinite(want.float()).all() and float(want.float().abs().max()) > 0 and torch.isfinite(want_lp).all()
    for chunks in plans:
        t0 = time.time()
        got = _engine(model, ids, mask, chunks)
        got_lp = model.logprobs(got, tgt)
        bad, bad_lp = _diff(got, want), _diff(got_lp, want_lp)
        print(f"[relation] slice trainer == engine, {tag}, T {ids.shape[1]}, chunks {chunks}: logits {want.numel()} "
              f"values, {bad} differ; log-probs {want_lp.numel()} values, {bad_lp} differ "
              f"(trainer {t_train:.1f} s, engine {time.time() - t0:.1f} s)", flush=True)
        assert bad == 0 and bad_lp == 0, (tag, chunks, bad, bad_lp)
        del got


@pytest.mark.parametrize("projection,latent_cache", VARIANTS)
def test_trainer_equals_engine_short(world, projection, latent_cache):
    _, _, model = world
    ids, mask, targets = _batch(3, 200, 11, pads=[(0, 0), (37, 0), (0, 71)])
    _relation(model(projection, latent_cache), ids, mask, targets, ([4096], [64], [1], [100, 1], [7, 13, 1]),
              f"{projection}, latent {latent_cache}")


@pytest.mark.parametrize("projection,latent_cache", VARIANTS)
def test_trainer_equals_engine_past_the_pool_budget(world, projection, latent_cache):
    """T = 2150 > 2048 + tail: the sparse layer drops pools for the late queries."""
    _, _, model = world
    ids, mask, targets = _batch(2, 2150, 12, pads=[(0, 0), (29, 0)])
    _relation(model(projection, latent_cache), ids, mask, targets, ([4096], [512], [2100, 1], [1500, 300, 37, 5]),
              f"{projection}, latent {latent_cache}")


@pytest.mark.parametrize("projection", ["bf16_master", "fp8_checkpoint"])
def test_batch_composition_changes_no_bit(world, projection):
    """Trainer: a sequence alone == the same sequence beside others under different padding. Engine: a request alone
    == the same request while other requests prefill / decode at their own pace, and after its slot was reused."""
    _, _, model = world
    m = model(projection)
    ids, mask, _ = _batch(3, 300, 13, pads=[(0, 0), (50, 0), (0, 120)])
    with torch.no_grad():
        full = m.forward_train(ids, mask).logits
        rows = mask.sum(-1).tolist()
        cuts = [0, rows[0], rows[0] + rows[1], sum(rows)]
        total = bad = 0
        for r in range(3):
            alone = m.forward_train(ids[r:r + 1, mask[r]].contiguous()).logits
            bad += _diff(alone, full[cuts[r]:cuts[r + 1]])
            total += alone.numel()
        print(f"[relation] trainer batch composition, {projection}: {total} values, {bad} differ", flush=True)
        assert bad == 0
        # engine: request 1 alone (decode only) vs a staggered mix
        seqs = [ids[r, mask[r]] for r in range(3)]
        eng = m.engine(3, 300)
        mixed = [[] for _ in range(3)]
        done = [0, 0, 0]
        pace = [[150, 1, 1, 60, 1], [1, 1, 40, 1, 3], [9, 64, 1, 1, 100]]
        i = 0
        while any(done[r] < rows[r] for r in range(3)):
            feeds = {}
            for r in range(3):
                n = min(pace[r][i % 5], rows[r] - done[r])
                if n > 0 and not (r == 2 and i < 3):                 # request 2 arrives late
                    feeds[r] = seqs[r][done[r]:done[r] + n]
            got = eng.step(feeds)
            off = 0
            for r in sorted(feeds):
                k = feeds[r].numel()
                mixed[r].append(got.logits[off:off + k])
                off += k
                done[r] += k
            i += 1
        bad = _diff(torch.cat([x for r in range(3) for x in mixed[r]]), full)
        print(f"[relation] engine staggered mix == trainer, {projection}: {full.numel()} values, {bad} differ", flush=True)
        assert bad == 0
        eng.reset(0)                                              # slot 0 reused for request 1's tokens
        again = torch.cat([eng.step({0: seqs[1][a:a + 90]}).logits for a in range(0, rows[1], 90)])
        bad = _diff(again, full[cuts[1]:cuts[2]])
        print(f"[relation] engine reused slot == trainer, {projection}: {again.numel()} values, {bad} differ", flush=True)
        assert bad == 0


def _leaves(model, on):
    leaves = model.trainable()
    for v in leaves.values():
        v.requires_grad_(on)
        v.grad = None
    return leaves


@pytest.mark.parametrize("projection", ["bf16_master", "fp8_checkpoint"])
def test_backward_reaches_every_trainable_tensor_and_repeats(world, projection):
    """Loss = -mean log-prob of random targets. The grad-mode forward gives the no-grad logits; every trainable tensor
    gets a finite gradient, non-zero except for experts no token was routed to; a second run gives the same bits."""
    geom, _, model = world
    m = model(projection)
    ids, mask, targets = _batch(2, 160, 14, pads=[(0, 0), (23, 0)])
    with torch.no_grad():
        want = m.forward_train(ids, mask).logits
    runs = []
    try:
        for _ in range(2):
            leaves = _leaves(m, True)
            out = m.forward_train(ids, mask)
            bad = _diff(out.logits.detach(), want)
            loss = -m.logprobs(out.logits, out.seq.gather(targets)).mean()
            loss.backward()
            runs.append((bad, float(loss), {k: None if v.grad is None else v.grad.clone() for k, v in leaves.items()}))
    finally:
        _leaves(m, False)
    bad, loss, grads = runs[0]
    print(f"[relation] grad-mode forward == no-grad forward, {projection}: {want.numel()} values, {bad} differ; loss {loss:.4f}",
          flush=True)
    assert bad == 0
    none = [k for k, g in grads.items() if g is None]
    zero = [k for k, g in grads.items() if g is not None and float(g.float().abs().max()) == 0]
    bad_finite = [k for k, g in grads.items() if g is not None and not bool(torch.isfinite(g.float()).all())]
    unrouted = [k for k in none + zero if ".mlp.experts." in k]
    other = sorted(set(none + zero) - set(unrouted))
    groups = sorted({".".join(p for p in k.split(".") if not p.isdigit()) for k in grads})
    print(f"[backward] {projection}: {len(grads)} trainable tensors in {len(groups)} groups; non-zero finite gradient in "
          f"{len(grads) - len(none) - len(zero)}; no gradient (experts no token was routed to): {len(unrouted)}; "
          f"other tensors without gradient: {other}; non-finite: {bad_finite}", flush=True)
    assert not bad_finite and not other
    assert len(unrouted) < 3 * geom.n_routed_experts          # some routed experts did train
    total = diff = 0
    for k, g in grads.items():
        h = runs[1][2][k]
        assert (g is None) == (h is None), k
        if g is not None:
            diff += _diff(g, h)
            total += g.numel()
    print(f"[relation] backward repeat, {projection}: {total} gradient values, {diff} differ; loss bits equal "
          f"{runs[0][1] == runs[1][1]}", flush=True)
    assert diff == 0 and runs[0][1] == runs[1][1]


def _moe_x(rows, seed):
    x = torch.randn(rows, 4096, generator=torch.Generator().manual_seed(seed))
    return (x / x.square().mean(-1, keepdim=True).sqrt()).to("cuda", torch.bfloat16)


def test_fp8_moe_gradients_are_the_kernel_lanes_training_entry(world):
    """``seams._Moe`` (per-expert master tensors, the hosted layout) against ``ep.ep_moe_train`` at EP = 1 on stacked
    masters, layer 3 of the slice: the output, dx, the router's gradient and every expert's gate | up / down gradient,
    bit for bit; the seam's packed operands are the FP8 kernel's ``PackedExperts.pack`` of the checkpoint's own codes."""
    from types import SimpleNamespace

    from isoexec.ops.moe.glm_checkpoint_sm100 import ep
    from isoexec.ops.moe.glm_checkpoint_sm100 import ue8m0 as moe

    _, weights, _ = world
    w = weights.blocks[3].ffn
    p = Fp8CheckpointProjections()
    x = _moe_x(96, 21)
    seed = torch.randn(96, 4096, generator=torch.Generator().manual_seed(22)).cuda()
    leaves = w.trainable()
    try:
        for v in leaves.values():
            v.requires_grad_(True)
            v.grad = None
        xa = x.clone().requires_grad_()
        ya = p.moe(xa, w)
        (ya.float() * seed).sum().backward()
        mine = {k: v.grad for k, v in leaves.items()}
    finally:
        for v in leaves.values():
            v.requires_grad_(False)
            v.grad = None
    gate_up = torch.stack([torch.cat([e.gate.master, e.up.master]) for e in w.experts]).requires_grad_()
    down = torch.stack([e.down.master for e in w.experts]).requires_grad_()
    router = w.router.detach().clone().requires_grad_()
    # the FP8 kernel's own load-time pack of the checkpoint's codes and multipliers (before any
    # optimizer step the seam holds exactly these operands, not ``from_masters`` of the BF16 masters)
    raw = lambda e: tuple((q.codes, q.scale) for q in (w.experts[e].gate, w.experts[e].up, w.experts[e].down))
    local = moe.PackedExperts.pack(raw, range(len(w.experts)))
    held = p.packed(w)
    operands = bad_operands = 0
    for a, b in ((held.gate_up, local.gate_up), (held.down, local.down)):
        for f in ("codes", "exponents", "scales"):
            ta, tb = getattr(a, f), getattr(b, f)
            view = torch.int32 if ta.dtype == torch.int32 else torch.uint8
            bad_operands += int((ta.contiguous().view(view) != tb.contiguous().view(view)).sum())
            operands += ta.numel()
    xb = x.clone().requires_grad_()
    yb = ep.ep_moe_train(xb, router, w.bias, gate_up, down, local, SimpleNamespace(top_k=w.top_k, experts=w.count))
    (yb.float() * seed).sum().backward()
    inter = w.experts[0].gate.master.shape[0]
    total = bad = 0
    pairs = [(ya.detach(), yb.detach()), (xa.grad, xb.grad), (mine["gate.weight"], router.grad)]
    for i in range(len(w.experts)):
        tag = "shared_experts" if i == w.count else f"experts.{i}"
        pairs += [(mine[f"{tag}.gate_proj"], gate_up.grad[i, :inter]), (mine[f"{tag}.up_proj"], gate_up.grad[i, inter:]),
                  (mine[f"{tag}.down_proj"], down.grad[i])]
    for a, b in pairs:
        assert a is not None and a.dtype == b.dtype and a.shape == b.shape
        bad += _diff(a.contiguous(), b.contiguous())
        total += a.numel()
    routed = sum(1 for i in range(w.count) if float(down.grad[i].float().abs().max()) > 0)
    print(f"[relation] fp8 MoE operands, seam (per expert) == PackedExperts.pack(checkpoint codes): {operands} values, "
          f"{bad_operands} differ; seam MoE == ep_moe_train (output, dx, router, {len(w.experts)} experts' gradients; "
          f"{routed} routed experts with a gradient): {total} values, {bad} differ", flush=True)
    assert bad_operands == 0 and bad == 0 and routed > 8
    assert float(xa.grad.float().abs().max()) > 0 and torch.isfinite(xa.grad.float()).all()


def _operands(model):
    """Every FP8 operand tensor the ``fp8_checkpoint`` forward of ``model`` reads, by name."""
    out = {}
    for i, block in enumerate(model.blocks):
        for w in block.projection_weights():
            if hasattr(w, "experts"):
                packed = model.p.packed(w)
                items = [(f"layers.{i}.mlp.gate_up", packed.gate_up), (f"layers.{i}.mlp.down", packed.down)]
            elif hasattr(w, "gate"):
                items = [(q.name, model.p.operand(q)) for q in (w.gate, w.up, w.down)]
            else:
                items = [(w.name, model.p.operand(w))]
            for name, op in items:
                out[name + ".codes"], out[name + ".exponents"], out[name + ".scales"] = op.codes, op.exponents, op.scales
    return out


def _bytes_differing(a, b):
    view = torch.int32 if a.dtype == torch.int32 else torch.uint8
    return int(torch.count_nonzero(a.contiguous().view(view) != b.contiguous().view(view)))


def _fp8_tensors(model):
    """Every FP8 tensor of ``model`` with the operand bytes its forward reads: ``[(name, ProjWeight, codes view,
    exponents view)]`` (an expert's gate / up / down are slices of the layer's pack)."""
    out = []
    for block in model.blocks:
        for w in block.projection_weights():
            if hasattr(w, "experts"):
                packed = model.p.packed(w)
                inter = w.experts[0].gate.master.shape[0]
                for i, e in enumerate(w.experts):
                    for p, (codes, exps) in zip((e.gate, e.up, e.down), model.p._expert_slices(packed, i, inter)):
                        out.append((p.name, p, codes, exps))
            else:
                for p in ((w.gate, w.up, w.down) if hasattr(w, "gate") else (w,)):
                    op = model.p.operand(p)
                    out.append((p.name, p, op.codes, op.exponents))
    return out


def test_step_0_forward_runs_the_checkpoints_own_codes(world):
    """Decision A, before any optimizer step: the operands of the forward are ``requantize(codes, scale)`` of the
    checkpoint's OWN codes and multipliers, read here from the safetensors files again -- byte for byte, every FP8
    tensor; and the MoE layer's forward is, bit for bit, the FP8 kernel's independently structured execution on
    the raw checkpoint tensors (``moe.reference_moe``: plain projection kernel per expert, unfused activation).
    ``requantize_master`` of the BF16 master would NOT give these bytes (counted: the test is not vacuous)."""
    from types import SimpleNamespace

    from isoexec.models.glm5_3_flash.layers import Checkpoint
    from isoexec.ops.mm.glm_fp8_sm100 import ue8m0
    from isoexec.ops.moe.glm_checkpoint_sm100 import ue8m0 as moe

    geom, _, model = world
    m = model("fp8_checkpoint", "bf16")
    ck = Checkpoint(SLICE)
    raw = lambda name: (ck.get(name + ".weight"), ck.get(name + ".weight_scale_inv"))
    tensors = _fp8_tensors(m)
    total = bad = from_master = from_master_tensors = 0
    for name, p, codes, exps in tensors:
        want = ue8m0.requantize(*raw(name))
        bad += _bytes_differing(codes, want.codes) + _bytes_differing(exps, want.exponents)
        total += codes.numel() + exps.numel()
        other = ue8m0.requantize_master(p.master)
        d = _bytes_differing(codes, other.codes)
        from_master += d
        from_master_tensors += d > 0
    # the MoE layer on rows of the model's own hidden state: the seam's forward vs the reference on raw tensors
    layer = geom.mlp_layers.index("sparse")
    w = m.blocks[layer].w.ffn
    ids, mask, _ = _batch(2, 70, 77)
    with torch.no_grad():
        streams, _ = m.streams_train(ids, mask, upto=layer)
        x = streams[:, 0].contiguous()
        got = m.p.moe(x, w)
        prefix = f"model.language_model.layers.{layer}.mlp"
        expert = lambda e: tuple(raw(f"{prefix}.experts.{e}.{n}") for n in ("gate_proj", "up_proj", "down_proj"))
        shared = tuple(raw(f"{prefix}.shared_experts.{n}") for n in ("gate_proj", "up_proj", "down_proj"))
        want, _ = moe.reference_moe(x, w.router, w.bias, expert, shared, SimpleNamespace(top_k=w.top_k, experts=w.count))
        # one plain projection (the sparse layer's o_proj) on the raw tensors under the declared schedule
        o = m.blocks[layer].w.attn.o_proj
        h = torch.randn(64, o.master.shape[1], generator=torch.Generator().manual_seed(5)).cuda().bfloat16()
        got_o = m.p.linear(h, o)
        want_o = ue8m0.project(h, ue8m0.requantize(*raw(o.name)), schedule=m.p.schedule(o), dtype=torch.bfloat16)
    ck.close()
    bad_moe, bad_o = _diff(got, want), _diff(got_o, want_o)
    print(f"[relation] step 0, in-process model: operands vs requantize(checkpoint codes, checkpoint scale) read "
          f"from the files: {len(tensors)} FP8 tensors, {total} bytes, {bad} differ (requantize_master of the BF16 "
          f"master would differ in {from_master} codes of {from_master_tensors} tensors); MoE layer {layer} forward "
          f"vs reference_moe on the raw checkpoint tensors: {got.numel()} values, {bad_moe} differ; o_proj vs "
          f"project(requantize(raw)): {got_o.numel()} values, {bad_o} differ", flush=True)
    assert bad == 0 and bad_moe == 0 and bad_o == 0 and len(tensors) == 880
    assert from_master > 0


@pytest.mark.parametrize("latent_cache", ["bf16", "fp8"])
def test_requantization_after_an_optimizer_step_trainer_equals_engine(world, latent_cache):
    """Decision A across an optimizer step. Two copies of the model (a trainer's and an engine's), both on the
    checkpoint's own codes. The trainer takes one simulated optimizer step (a real backward on a SHORT batch, so
    that some experts receive no token; the update is a scaled gradient step on every master with a gradient) and
    calls the seam's refresh: a tensor whose master changed gets ``requantize_master`` of it, the others keep the
    checkpoint's codes. The weight transfer copies the masters AND the operands to the engine, which requantizes
    nothing (``receive_operands``). Then: every operand (codes, block exponents, packed scales) is equal on the two
    sides byte for byte; a stepped tensor's operand is ``requantize_master`` of its master; an unstepped tensor's
    operand is still the checkpoint's on BOTH sides (and for some of them ``requantize_master`` of the unchanged
    master would differ); the trainer's log-probs == the engine's (chunked prefill + decode) bit for bit and differ
    from the pre-step log-probs; operands written without a refresh are reported stale."""
    from isoexec.ops.mm.glm_fp8_sm100 import ue8m0

    geom, _, _ = world
    deployment = gcfg.Deployment(projection="fp8_checkpoint", latent_cache=latent_cache)
    trainer = GlmModel.load(SLICE, deployment=deployment)
    engine = GlmModel.load(SLICE, deployment=deployment)
    ids, mask, targets = _batch(2, 180, 31, pads=[(0, 0), (41, 0)])
    with torch.no_grad():
        out = trainer.forward_train(ids, mask)
        tgt = out.seq.gather(targets)
        lp_before = trainer.logprobs(out.logits, tgt)
        lp_engine_before = engine.logprobs(_engine(engine, ids, mask, [64, 1]), tgt)
    assert _diff(lp_before, lp_engine_before) == 0
    before = {k: v.clone() for k, v in _operands(trainer).items()}
    leaves = _leaves(trainer, True)
    fp8_masters = {id(p.master) for _, p, _, _ in _fp8_tensors(trainer)}
    masters_before = {name: v.detach().cpu() for name, v in leaves.items() if id(v) in fp8_masters}   # on the host
    try:
        out = trainer.forward_train(ids[:, :14], mask[:, :14])      # 28 tokens: most experts get no row
        (-trainer.logprobs(out.logits, out.seq.gather(targets[:, :14])).mean()).backward()
        stepped = 0
        with torch.no_grad():
            for name, v in leaves.items():
                g = None if v.grad is None else v.grad.float()
                if g is None or float(g.abs().max()) == 0:
                    continue
                v.copy_((v.float() - 0.02 * float(v.float().abs().max()) * g / g.abs().max()).to(v.dtype))
                stepped += 1
    finally:
        _leaves(trainer, False)
    del out
    stale = [n for b in trainer.blocks for n in b.stale()]
    assert stale, "masters were written: their held operands must be reported stale before the refresh"
    refreshed = trainer.refresh()                                    # the trainer: requantize_master where updated
    stats = dict(trainer.last_refresh)
    with torch.no_grad():
        moved = 0
        for (name, src), dst in zip(trainer.trainable().items(), engine.trainable().values()):
            moved += _diff(src, dst) > 0
            dst.copy_(src)                                           # the weight transfer: the masters ...
    received = engine.receive_operands(trainer)                      # ... and the operands; no requantization here
    assert engine.last_refresh["requantized"] == 0
    assert refreshed > 0 and received == len(before)
    assert not [n for m in (trainer, engine) for b in m.blocks for n in b.stale()]
    a, b = _operands(trainer), _operands(engine)
    assert a.keys() == b.keys() == before.keys()
    total = bad = changed = 0
    for name in a:
        assert a[name].data_ptr() != b[name].data_ptr()
        bad += _bytes_differing(a[name], b[name])
        changed += _bytes_differing(a[name], before[name])
        total += a[name].numel()
    codes = sum(v.numel() for k, v in a.items() if k.endswith(".codes"))
    # per tensor: updated -> requantize_master of the master; not updated -> the checkpoint's codes, on both sides
    switched = kept = bad_switched = bad_kept = would_differ = 0
    for (name, p, c_t, e_t), (_, q, c_e, e_e) in zip(_fp8_tensors(trainer), _fp8_tensors(engine)):
        key = next(k for k, v in leaves.items() if v is p.master)
        was = masters_before[key].cuda()
        fresh = ue8m0.requantize_master(p.master)
        released = ue8m0.requantize(p.codes, p.scale)
        if _diff(p.master, was):
            switched += 1
            bad_switched += _bytes_differing(c_t, fresh.codes) + _bytes_differing(e_t, fresh.exponents) \
                + _bytes_differing(c_e, fresh.codes) + _bytes_differing(e_e, fresh.exponents)
        else:
            kept += 1
            bad_kept += _bytes_differing(c_t, released.codes) + _bytes_differing(e_t, released.exponents) \
                + _bytes_differing(c_e, released.codes) + _bytes_differing(e_e, released.exponents)
            would_differ += _bytes_differing(fresh.codes, released.codes) > 0
    print(f"[relation] one optimizer step, latent {latent_cache}: {stepped} of {len(leaves)} masters stepped ({moved} "
          f"tensors differed from the engine's before the copy); refresh: {stats}; trainer vs engine operands "
          f"({len(a)} tensors, {total} bytes/words, {codes} FP8 codes): {bad} differ; changed by the step: {changed}; "
          f"FP8 tensors whose master changed: {switched}, operand == requantize_master(master) on both sides: "
          f"{bad_switched} bytes differ; FP8 tensors whose master did not change: {kept}, operand == the checkpoint's "
          f"codes on both sides: {bad_kept} bytes differ (requantize_master of the unchanged master would differ for "
          f"{would_differ} of them)", flush=True)
    assert bad == 0 and changed > 0 and stepped > 150
    assert switched > 20 and kept > 100 and bad_switched == 0 and bad_kept == 0 and would_differ > 0
    assert stats["requantized"] == switched and stats["kept"] == kept
    del before, masters_before
    with torch.no_grad():
        want = trainer.forward_train(ids, mask).logits
        lp_trainer = trainer.logprobs(want, tgt)
        for chunks in ([4096], [64, 1], [7, 13, 1]):
            got = _engine(engine, ids, mask, chunks)
            lp_engine = engine.logprobs(got, tgt)
            bad_logits, bad_lp = _diff(got, want), _diff(lp_engine, lp_trainer)
            print(f"[relation] after the step, latent {latent_cache}, chunks {chunks}: trainer vs engine logits "
                  f"{want.numel()} values, {bad_logits} differ; log-probs {lp_trainer.numel()} values, {bad_lp} differ",
                  flush=True)
            assert bad_logits == 0 and bad_lp == 0
    moved_lp = _diff(lp_trainer, lp_before)
    print(f"[relation] log-probs changed by the step: {moved_lp} of {lp_trainer.numel()}", flush=True)
    assert moved_lp > 0 and torch.isfinite(lp_trainer).all()
