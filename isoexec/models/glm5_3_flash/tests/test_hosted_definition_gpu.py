"""The architecture class the runtimes build, allocated on the device, loaded through the package's checkpoint mapping
(``compiler/realization/weights.load_weights``) and placed as a trainer, against the in-process oracle
(``model.GlmModel`` on the same released slice): every loaded tensor, the logits and log-probs of a padded batch, and
the gradient of every trainable tensor, bit for bit."""

from __future__ import annotations

import json
import os
from contextlib import closing
from pathlib import Path

import pytest
import torch

from isoexec.core.arch import live_device_arch

SLICE = Path(os.environ["ISOEXEC_GLM53_SLICE"]) if os.environ.get("ISOEXEC_GLM53_SLICE") else None
pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or live_device_arch() != "sm100" or SLICE is None or not SLICE.is_dir(),
                                reason="needs an SM100 device and the four-layer GLM-5.3-Flash FP8 slice")

from isoexec.compiler.realization.weights import load_weights  # noqa: E402
from isoexec.compiler.source import ModelSource  # noqa: E402
from isoexec.models.glm5_3_flash import config as gcfg  # noqa: E402
from isoexec.models.glm5_3_flash.model import Glm5NextForConditionalGeneration, GlmModel  # noqa: E402
from isoexec.models.glm5_3_flash.weight import stack_name  # noqa: E402
from isoexec.schema import Axis, Placement, make_sequence_context  # noqa: E402
from isoexec.storage import CheckpointStore  # noqa: E402

SOURCE = ModelSource("isoexec.models.glm5_3_flash")


def _bits(t):
    return t.contiguous().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


@pytest.fixture(scope="module", params=["bf16_master", "fp8_checkpoint"])
def world(request):
    raw = json.loads((SLICE / "config.json").read_text())
    hf = SOURCE.build_config(raw)
    deployment = gcfg.Deployment(projection=request.param)
    hosted = Glm5NextForConditionalGeneration(hf, device="cuda", deployment=deployment)
    with closing(CheckpointStore(str(SLICE))) as store:
        loaded = load_weights(hosted, ((name, store.reader(name)[:]) for name in store.keys()), source=SOURCE, hf_config=hf)
    one = Axis(1, 0, None)
    placement = Placement(tp=one, ep=one, dp=one, pp=one, etp=one, cp=one, side="trainer", leaves=8)
    for site, member in (("embed", hosted.embed), *((f"layers.{i}", m) for i, m in enumerate(hosted.layers)),
                         ("norm", hosted.norm), ("head", hosted.head)):
        member.apply_placement(placement, site=site)
    oracle = GlmModel.load(SLICE, deployment=deployment)
    yield hosted, oracle, loaded
    del hosted, oracle, loaded
    import gc

    gc.collect()
    torch.cuda.empty_cache()


def _packed(lengths, seed):
    g = torch.Generator().manual_seed(seed)
    t = max(lengths)
    ids = torch.randint(0, 154880, (len(lengths), t), generator=g).cuda()
    targets = torch.randint(0, 154880, (len(lengths), t), generator=g).cuda()
    mask = (torch.arange(t)[None, :] < torch.tensor(lengths)[:, None]).cuda()
    cu = torch.tensor([0] + lengths, dtype=torch.int32).cumsum(0).to(torch.int32)
    positions = torch.cat([torch.arange(n) for n in lengths]).cuda()
    seq = make_sequence_context(positions, cu.cuda(), max_q=t, max_kv=t, input_ids=ids[mask], cu_seqlens_cpu=cu)
    return ids, mask, targets, seq


def test_every_parameter_holds_the_oracles_tensor(world):
    hosted, oracle, loaded = world
    from isoexec.models.glm5_3_flash.runtime import raw_bytes
    from isoexec.models.glm5_3_flash.seams import MlpWeights, MoeWeights, ProjWeight
    from isoexec.ops.mm.glm_fp8_sm100 import ue8m0

    names = dict(hosted.named_parameters())
    assert set(loaded) == set(names) and len(names) == 972 + 2 * 880
    # the registered operand of every FP8 tensor is requantize(codes, scale) of the checkpoint's own
    # codes -- the oracle's ProjWeight carries them as read from the files -- byte for byte
    def fp8(w):
        if isinstance(w, MoeWeights):
            return [p for e in w.experts for p in (e.gate, e.up, e.down)]
        if isinstance(w, MlpWeights):
            return [w.gate, w.up, w.down]
        return [w] if isinstance(w, ProjWeight) and w.fp8 else []
    operands = operand_bytes = operand_bad = 0
    for layer, block in zip(hosted.layers, oracle.blocks):
        mine = [p for w in (*vars(layer.weights().attn).values(), layer.weights().ffn) for p in fp8(w)]
        theirs = [p for w in (*vars(block.w.attn).values(), block.w.ffn) for p in fp8(w)]
        assert len(mine) == len(theirs)
        for a, b in zip(mine, theirs):
            assert a.name == b.name and a.operand is not None and b.codes is not None
            want = ue8m0.requantize(b.codes, b.scale)
            codes, exps = (raw_bytes(t) for t in a.operand)
            operand_bad += int((codes != want.codes.view(torch.uint8)).sum()) + int((exps != want.exponents).sum())
            operand_bytes += codes.numel() + exps.numel()
            operands += 1
    print(f"[relation] hosted registered operands vs requantize(checkpoint codes, scale): {operands} FP8 tensors, "
          f"{operand_bytes} bytes, {operand_bad} differ", flush=True)
    assert operands == 880 and operand_bad == 0
    want = {"embed.weight": oracle.w.embed, "norm.weight": oracle.w.norm, "head.weight": oracle.w.lm_head.master}
    checked = 0
    for layer, block in zip(hosted.layers, oracle.blocks):
        mine, theirs = layer.weights(), block.w
        for (ka, a), (kb, b) in zip(sorted(mine.trainable().items()), sorted(theirs.trainable().items())):
            assert ka == kb and a.dtype == b.dtype and torch.equal(_bits(a), _bits(b)), (layer.index, ka)
            checked += 1
        if not layer.is_kda:
            for field in ("wq_b", "wk", "weights_proj", "gate"):
                assert torch.equal(_bits(getattr(mine.attn, field).master), _bits(getattr(theirs.attn, field).master))
            for field in ("k_norm_weight", "k_norm_bias", "ape"):
                assert torch.equal(_bits(getattr(mine.attn, field)), _bits(getattr(theirs.attn, field)))
            assert torch.equal(mine.ffn.bias, theirs.ffn.bias)
    for name, tensor in want.items():
        assert torch.equal(_bits(names[name]), _bits(tensor)), name
    assert checked == len(oracle.trainable()) - 3
    g = hosted.geom
    assert stack_name("model.language_model.layers.3.self_attn.o_proj.weight", g) == "layers.3.sparse.o_proj.weight"


def test_the_trainable_set_is_the_oracles(world):
    hosted, oracle, _ = world
    trainable = {name for name, p in hosted.named_parameters() if p.requires_grad}
    assert len(trainable) == len(oracle.trainable()) == 964
    assert not any(".indexer." in n or n.endswith("e_score_correction_bias") for n in trainable)


@pytest.mark.parametrize("lengths", [[200], [37, 130, 5], [300, 64]])
def test_hosted_forward_is_the_oracles_trainer_pass(world, lengths):
    hosted, oracle, _ = world
    ids, mask, targets, seq = _packed(lengths, seed=len(lengths))
    with torch.no_grad():
        logits = hosted(ids[mask], seq=seq)
        want = oracle.forward_train(ids, mask).logits
        assert logits.dtype == torch.float32 and logits.shape == (sum(lengths), 154880)
        mismatched = int((logits.view(torch.int32) != want.float().view(torch.int32)).sum())
        assert mismatched == 0, f"{mismatched} of {logits.numel()} logits differ"
        lp = hosted.head.log_probs(logits, targets[mask])
        want_lp = oracle.logprobs(want, targets[mask])
        differ = int((lp.reshape(-1).view(torch.int32) != want_lp.reshape(-1).view(torch.int32)).sum())
        assert differ == 0, f"{differ} of {lp.numel()} log-probs differ"


def _hidden(hosted, ids, seq):
    x = hosted.embed(ids, seq=seq)
    for layer in hosted.layers:
        x = layer(x, seq=seq)
    return hosted.norm(x)


def test_hosted_body_backward_is_the_oracles(world):
    """Embedding, layers and final norm: with the oracle's head and log-probs on top of the hosted hidden rows, every
    trainable tensor of the body gets the oracle's gradient bits."""
    hosted, oracle, _ = world
    ids, mask, targets, seq = _packed([70, 33], seed=9)
    ours = dict(hosted.named_parameters())
    for p in ours.values():
        p.grad = None
    leaves = oracle.trainable()
    for v in leaves.values():
        v.requires_grad_(True)
        v.grad = None
    oracle.logprobs(oracle.head(_hidden(hosted, ids[mask], seq)), targets[mask]).sum().backward()
    oracle.logprobs(oracle.forward_train(ids, mask).logits, targets[mask]).sum().backward()
    theirs = {"embed.weight": leaves["embed_tokens"], "norm.weight": leaves["norm"]}
    for layer in hosted.layers:
        for key, tensor in layer.weights().trainable().items():
            theirs[id(tensor)] = leaves[f"layers.{layer.index}.{key}"]
    compared = untouched = 0
    differing = []
    for name, p in ours.items():
        if not p.requires_grad or name == "head.weight":
            continue
        ref = theirs.get(name, theirs.get(id(p)))
        assert ref is not None, name
        if ref.grad is None:
            assert p.grad is None, name
            untouched += 1
            continue
        if p.grad is None or not torch.equal(_bits(p.grad), _bits(ref.grad)):
            differing.append(name)
        compared += 1
    # the oracle's head weight saw both backward passes; every other oracle leaf only its own
    for v in leaves.values():
        v.requires_grad_(False)
        v.grad = None
    for p in ours.values():
        p.grad = None
    assert not differing, f"{len(differing)} of {compared} gradients differ: {differing[:6]} ... {differing[-3:]}"
    assert compared + untouched == 963 and compared > 150


def test_head_backward_is_the_runtime_heads(world):
    """``isoexec.nn.LMHead`` is the head, and the in-process model runs the same head program
    (``GlmModel.head``: LMHead's GEMM over the model's own tensor). Forward bits are the oracle's
    (``test_hosted_forward_is_the_oracles_trainer_pass``); here the backward: the head weight's gradient AND the
    gradient entering the body, bit for bit.

    What differed before (``scripts/c_head.py``): only the input-gradient GEMM ``dY [T, 154880] @ W``. LMHead's
    backward (``ops.mm.trainer._MmFn.backward``) calls ``aten::mm.out``, the overload the installed GEMM
    providers do not register (stock cuBLAS BF16); the in-process model's ``DGLinearFn.backward`` called
    ``torch.mm``, which the projection provider serves with ``mm_sm100/general`` (FP32 chain, one rounding): two
    reduction orders over the 154,880 vocabulary rows, about 3,000 of 421,888 BF16 values one rounding apart.
    Logits, log-probs, d(log-prob)/d(logit) (FP32) and dW were already equal. The old in-process program is
    measured here too."""
    from isoexec.models.glm5_3_flash.seams import Bf16MasterProjections

    hosted, oracle, _ = world
    ids, mask, targets, seq = _packed([70, 33], seed=9)
    with torch.no_grad():
        h = _hidden(hosted, ids[mask], seq)
    w = oracle.w.lm_head.master
    assert isinstance(w, torch.nn.Parameter) and oracle._lm_head.weight is w
    hosted.head.weight.grad = None
    w.requires_grad_(True)
    w.grad = None
    ha, hb, hc = (h.clone().requires_grad_() for _ in range(3))
    hosted.head.log_probs(hosted.head(ha), targets[mask]).sum().backward()
    oracle.logprobs(oracle.head(hb), targets[mask]).sum().backward()
    dw = int((_bits(hosted.head.weight.grad) != _bits(w.grad)).sum())
    dh = int((_bits(ha.grad) != _bits(hb.grad)).sum())
    # the previous in-process head program (the seam's BF16 linear), for the record
    w.grad = None
    oracle.logprobs(Bf16MasterProjections().linear(hc, oracle.w.lm_head), targets[mask]).sum().backward()
    old = int((_bits(ha.grad) != _bits(hc.grad)).sum())
    old_dw = int((_bits(hosted.head.weight.grad) != _bits(w.grad)).sum())
    w.requires_grad_(False)
    w.grad = None
    hosted.head.weight.grad = None
    print(f"[GLM53-HEAD-BACKWARD] hosted LMHead vs the in-process model: dW bits differing {dw} of {w.numel()}; dh "
          f"(the gradient into the body) bits differing {dh} of {h.numel()}; the previous in-process head program "
          f"(Projections.linear: torch.mm through the provider chain): dh {old} differ, dW {old_dw}", flush=True)
    assert dw == 0 and dh == 0
    assert torch.isfinite(ha.grad.float()).all() and float(ha.grad.float().abs().max()) > 0


def test_the_head_forward_did_not_move(world):
    """The in-process head is now LMHead's GEMM; before, it was the seam's BF16 linear (``deepgemm_sm100.bf16``:
    the one-chain DeepGEMM kernel, the incumbent kernel at up to 8 rows). Same logits, bit for bit, at every row
    count tried (both kernels are one FP32 chain over the hidden axis per logit, rounded once)."""
    from isoexec.models.glm5_3_flash.seams import Bf16MasterProjections

    hosted, oracle, _ = world
    ids, mask, _, seq = _packed([1300, 850], seed=11)
    old = Bf16MasterProjections()
    with torch.no_grad():
        h = _hidden(hosted, ids[mask], seq)
        total = bad = 0
        counts = (1, 2, 3, 5, 8, 9, 15, 16, 17, 31, 32, 33, 64, 103, 127, 128, 129, 255, 256, 513, 1024, 2150)
        for rows in counts:
            got, was = oracle.head(h[:rows].contiguous()), old.linear(h[:rows].contiguous(), oracle.w.lm_head)
            also = hosted.head.head_output(h[:rows].contiguous())
            bad += int((_bits(got) != _bits(was)).sum()) + int((_bits(got) != _bits(also)).sum())
            total += got.numel()
            del got, was, also
    print(f"[GLM53-HEAD-FORWARD] in-process head (LMHead) vs the previous program (Projections.linear) and vs the "
          f"hosted head, row counts {counts}: {total} logits, {bad} differ", flush=True)
    assert bad == 0


def test_hosted_requantization_hook_follows_the_masters(world):
    """``fp8_checkpoint``: after the hosted parameters and the oracle's masters take the same in-place update of four
    tensors, the runtime hook (``refresh_derived_weights``, what the trainer's ``finish_native_optimizer_step``
    calls) and the oracle's refresh give the same logits, bit for bit, and they differ from the pre-update logits;
    exactly the four updated tensors were requantized from their masters (their registered operands rewritten),
    every other FP8 tensor kept the checkpoint's codes. Masters and operands are put back afterwards
    (the fixture is shared)."""
    from isoexec.models.glm5_3_flash.runtime import raw_bytes
    from isoexec.ops.mm.glm_fp8_sm100 import ue8m0

    hosted, oracle, _ = world
    if hosted.deployment.projection != "fp8_checkpoint":
        pytest.skip("nothing is derived from the masters under bf16_master")
    ids, mask, _, seq = _packed([90, 40], seed=5)
    names = ["layers.0.mlp.gate_proj.weight", "layers.3.sparse.o_proj.weight", "layers.3.mlp.experts.7.down_proj.weight",
             "layers.3.mlp.shared_experts.up_proj.weight"]
    ours = dict(hosted.named_parameters())
    keys = ["layers.0.mlp.gate_proj", "layers.3.self_attn.o_proj", "layers.3.mlp.experts.7.down_proj",
            "layers.3.mlp.shared_experts.up_proj"]
    theirs = oracle.trainable()
    operand = lambda n: [ours[n[: -len("weight")] + kind] for kind in ("codes", "exponents")]
    with torch.no_grad():
        before = hosted(ids[mask], seq=seq)
        registered = {n: p.clone() for n, p in ours.items() if n.rsplit(".", 1)[1] in ("codes", "exponents")}
        saved = [ours[n].clone() for n in names]
        saved_operands = {k: v.clone() for k, v in oracle.operands().items()}
        for n, k in zip(names, keys):
            delta = (ours[n].float() * 1.03125).to(torch.bfloat16)
            ours[n].copy_(delta)
            theirs[k].copy_(delta)
        stale = int((hosted(ids[mask], seq=seq).view(torch.int32) != before.view(torch.int32)).sum())
        count = hosted.refresh_derived_weights()
        stats = {key: sum(layer.body().p.last_refresh[key] for layer in hosted.layers) for key in ("requantized", "kept")}
        oracle.refresh()
        logits = hosted(ids[mask], seq=seq)
        want = oracle.forward_train(ids, mask).logits.float()
        bad = int((logits.view(torch.int32) != want.view(torch.int32)).sum())
        moved = int((logits.view(torch.int32) != before.view(torch.int32)).sum())
        # the registered operands: rewritten for the four updated tensors (requantize_master), untouched elsewhere
        rewritten = wrong = 0
        for n, was in registered.items():
            rewritten += int((raw_bytes(ours[n]) != raw_bytes(was)).any())
        for n in names:
            fresh = ue8m0.requantize_master(ours[n])
            codes, exps = (raw_bytes(t) for t in operand(n))
            wrong += int((codes != fresh.codes.view(torch.uint8)).sum()) + int((exps != fresh.exponents).sum())
        # put everything back: masters and operands together, then the baseline of "updated" again
        for n, k, t in zip(names, keys, saved):
            ours[n].copy_(t)
            theirs[k].copy_(t)
        for n, was in registered.items():
            ours[n].copy_(was)
        for layer in hosted.layers:
            layer.body().refresh(derive=False)
            layer.body().adopt(renew=True)
        mine = oracle.operands()
        for k, v in saved_operands.items():
            mine[k].copy_(v)
        oracle.refresh(derive=False)
        for block in oracle.blocks:
            block.adopt(renew=True)
        restored = int((hosted(ids[mask], seq=seq).view(torch.int32) != before.view(torch.int32)).sum())
        restored += int((oracle.forward_train(ids, mask).logits.float().view(torch.int32) != before.view(torch.int32)).sum())
    print(f"[relation] hosted refresh_derived_weights ({count} entries: {stats}) vs the oracle's refresh on updated "
          f"masters: {logits.numel()} logits, {bad} differ; changed by the update {moved}; changed before the refresh "
          f"{stale}; registered operand tensors rewritten {rewritten} (of {len(registered)}), bytes differing from "
          f"requantize_master of the four updated masters {wrong}; after restoring masters and operands {restored}",
          flush=True)
    assert bad == 0 and moved > 0 and stale == 0 and restored == 0 and count > 0
    assert stats == {"requantized": 4, "kept": 880 - 4} and wrong == 0 and 4 <= rewritten <= 8
