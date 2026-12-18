"""Rollout == trainer on the released MoE layer: one set of bits in every autograd mode (SM90, one GPU).

A token's router scores, the experts they select, their probabilities, the layer's output and the log-probabilities
read off it must not depend on HOW the forward was run:

* the engine's layer under ``inference_mode`` (rollout),
* the trainer's layer under ``no_grad`` (the scoring forward: ``old_log_prob``),
* the trainer's layer under grad (the update forward),
* the trainer's layer inside Megatron's activation checkpoint: its forward (no grad) and its re-forward inside the
  backward (grad), which is where the gradients of the update come from.

``route_score_fp32`` must not branch on ``torch.is_grad_enabled()``: a no-grad path that launches the stock
persistent kernel (or a BF16-A ``tl.dot``) directly, beside the installed provider, while grad goes through
``aten::mm`` to the provider, scores in TF32 where the sm90 FP32 router program (``mm_sm90.fp32_tiles``: FP32
operands) scores in FP32: every score differs and top-8 membership changes on a few rows per thousand, so rollout
and update disagree about which experts a token used. A check that installs only the MoE
``aten::mm`` override cannot see that, so this battery runs the production installs
(``runtimes/trainer_installs.install_trainer_kernels``: ``TRAINER_ENV``, the override scoped to forwards, the
segment-tree ``mm`` provider on top) at the production router shape (Qwen3.5-35B-A3B: 256 experts, top 8,
H 2048 -- the x3 program) and at M = 64, 1024, 1025 and 4096 rows, the old paths' switch points.

A provider that declares ``_isoexec_fp32_bf16_a`` (sm90 ``fp32_tiles``) is handed the BF16 hidden state itself and
runs its BF16-A kernel. That must be an operand format and nothing else: every mode is run a second time with the
declaration withdrawn, which is the FP32-operand router (``torch.mm(x.float(), w.t())`` through ``aten::mm``), and
every tensor of every mode -- and the update's gradients -- must have the same bits. (Without the declaration the
two passes are the same path, and the router's A must reach the provider as FP32.)

Run: ``pytest isoexec/ops/moe/tests/router_modes_gpu.py`` (one H100, in its own process: the installs are global).
"""

from __future__ import annotations

import dataclasses
import os
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="SM90 only")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ep_matrix_gpu as base  # noqa: E402

EXPERTS, TOP_K = 256, 8
ROWS = (64, 1024, 1025, 4096)
VOCAB = 4096
KEYS = ("logits", "ids", "probs", "out", "logprobs")
MODES = ("no_grad", "grad", "megatron_recompute", "inference_mode")


def _bits(t: torch.Tensor) -> torch.Tensor:
    view = {torch.float32: torch.int32, torch.bfloat16: torch.int16}.get(t.dtype)
    return t.contiguous() if view is None else t.contiguous().view(view)


class _Tap:
    """Records what the layer's own ``route_score`` / ``route_select`` bindings computed, once per forward."""

    def __init__(self, module) -> None:
        self.seen: list[dict] = []
        slots = module.slots
        bound = slots.resolved()
        score, select = bound["route_score"], bound["route_select"]

        def rec_score(x, w, *args, **kw):
            y = score.fn(x, w, *args, **kw)
            self.seen.append({"logits": y.detach().clone()})
            return y

        def rec_select(scores, *args, **kw):
            r = select.fn(scores, *args, **kw)
            self.seen[-1].update(ids=r.indices.detach().clone(), probs=r.probs.detach().clone())
            return r

        for name, op, fn in (("route_score", score, rec_score), ("route_select", select, rec_select)):
            slots._values[name] = dataclasses.replace(op, fn=fn)  # same binding identity, a recording callable


def _logprobs(out: torch.Tensor, head: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """The sampled tokens' log-probabilities read off the layer output: BF16 head GEMM, FP32 log-softmax."""
    lp = torch.log_softmax(torch.mm(out.to(head.dtype), head.t()).float(), dim=-1)
    return lp.gather(1, targets[:, None]).squeeze(1)


def _forward(module, tap: _Tap, x, head, targets) -> torch.Tensor:
    out = module(x, None)
    tap.seen[-1]["out"] = out.detach().clone()
    lp = _logprobs(out, head, targets)
    tap.seen[-1]["logprobs"] = lp.detach().clone()
    return lp


def _run(mode: str, module, tap: _Tap, x, head, targets) -> list[dict]:
    tap.seen.clear()
    module.zero_grad(set_to_none=True)
    if mode == "inference_mode":
        with torch.inference_mode():
            _forward(module, tap, x, head, targets)
    elif mode == "no_grad":
        with torch.no_grad():
            _forward(module, tap, x, head, targets)
    elif mode == "grad":
        xr = x.clone().requires_grad_(True)
        _forward(module, tap, xr, head, targets).sum().backward()
        tap.seen[-1].update(_grads(module, xr))
    else:
        from megatron.core import tensor_parallel  # resolved the way Megatron's callers do (the scoped wrapper)

        xr = x.clone().requires_grad_(True)
        tensor_parallel.checkpoint(lambda a: _forward(module, tap, a, head, targets), False, xr).sum().backward()
        assert len(tap.seen) == 2, "the checkpoint did not re-forward"
        assert xr.grad is not None and torch.isfinite(xr.grad.float()).all()
        tap.seen[-1].update(_grads(module, xr))
    return [{k: v.cpu() for k, v in rec.items()} for rec in tap.seen]


def _grads(module, xr) -> dict:
    """The update's gradients: the layer input's, and every parameter's (the router weight's among them)."""
    out = {"grad:x": xr.grad.detach().clone()}
    for name, p in module.named_parameters():
        if p.grad is not None:
            out["grad:" + name] = p.grad.detach().clone()
    return out


@pytest.fixture(scope="module")
def runs():
    """{M: {mode: [records]}} from the production trainer installs, then the engine side's layer."""
    from isoexec.ops.mm import mm_batch_invariant as V
    from isoexec.ops.mm import mm_fwd_scope
    from isoexec.runtimes.parallel import trivial_placement

    saved = base.EXPERTS, base.TOP_K
    base.EXPERTS, base.TOP_K = EXPERTS, TOP_K
    dev = torch.device("cuda", 0)
    out: dict = {m: {} for m in ROWS}
    out["fp32_operand"] = {m: {} for m in ROWS}
    served: dict = {}
    try:
        base.install("trainer")
        assert getattr(V.matmul_persistent, "_isoexec_sm90_segtree", False), "the sm90 mm provider is not installed"
        assert mm_fwd_scope.mm_fwd_only_enabled() and mm_fwd_scope._RECOMPUTE_HOOK_INSTALLED, "not the trainer env"
        provider, calls = V.matmul_persistent, {"n": 0, "a": []}
        bf16_a = bool(getattr(provider, "_isoexec_fp32_bf16_a", False))

        def counted(a, b, bias=None):
            if b.dtype == torch.float32 and tuple(b.shape) == (a.shape[1], EXPERTS) and a.shape[1] == H:
                calls["n"] += 1  # a router score (the backward's FP32 GEMMs have other shapes)
                calls["a"].append(a.dtype)
            return provider(a, b, bias=bias)

        for attr in ("_isoexec_sm90_segtree", "_isoexec_fp32_bf16_a"):
            setattr(counted, attr, getattr(provider, attr, False))
        H = base.text_config()["hidden_size"]
        V.matmul_persistent = counted
        g = torch.Generator(device=dev).manual_seed(20261214)
        head = (torch.randn(VOCAB, H, device=dev, generator=g) * 0.02).bfloat16()
        inputs = {m: (torch.randn(m, H, device=dev, generator=g).bfloat16(),
                      torch.randint(0, VOCAB, (m,), device=dev, generator=g)) for m in ROWS}
        for side, modes in (("trainer", ("no_grad", "grad", "megatron_recompute")), ("engine", ("inference_mode",))):
            if side == "engine":
                base.install("engine")
            module = base.build(trivial_placement(side=side), dev)
            assert module.slots.resolved()["route_score"].impl == "deterministic_fp32_gemm"
            tap = _Tap(module)
            for m in ROWS:
                x, targets = inputs[m]
                for mode in modes:
                    before = calls["n"]
                    out[m][mode] = _run(mode, module, tap, x, head, targets)
                    served[m, mode] = (calls["n"] - before, len(out[m][mode]), set(calls["a"][before:]))
            # the same module, inputs and modes on the FP32-operand router: the provider's BF16-A declaration
            # withdrawn, so route_score_fp32 hands it x.float() through aten::mm
            counted._isoexec_fp32_bf16_a = False
            for m in ROWS:
                x, targets = inputs[m]
                for mode in modes:
                    before = calls["n"]
                    out["fp32_operand"][m][mode] = _run(mode, module, tap, x, head, targets)
                    assert set(calls["a"][before:]) == {torch.float32}, (m, mode, "the reference ran a BF16 A")
            counted._isoexec_fp32_bf16_a = bf16_a
            del module, tap
        out["served"], out["bf16_a"] = served, bf16_a
        out["recompute_marked"] = mm_fwd_scope._recompute_fired["n"]
        V.matmul_persistent = provider
        yield out
    finally:
        base.EXPERTS, base.TOP_K = saved


@pytest.mark.parametrize("M", ROWS)
def test_every_mode_reaches_the_installed_router_provider_once(runs, M):
    for mode in MODES:
        launches, forwards, a_dtypes = runs["served"][M, mode]
        assert forwards == (2 if mode == "megatron_recompute" else 1), (M, mode, forwards)
        assert launches == forwards, f"M={M} {mode}: {launches} provider launches for {forwards} router forwards"
        want = torch.bfloat16 if runs["bf16_a"] else torch.float32  # what the provider declares it takes
        assert a_dtypes == {want}, f"M={M} {mode}: the router's A operand reached the provider as {a_dtypes}"
    assert runs["recompute_marked"] == 1, "Megatron's checkpoint re-forward was never marked as a forward"


@pytest.mark.parametrize("M", ROWS)
def test_trainer_modes_are_bitwise_equal(runs, M):
    """no_grad (old_log_prob) == grad (update) == checkpoint forward == checkpoint re-forward."""
    ref = runs[M]["grad"][0]
    assert tuple(ref["logits"].shape) == (M, EXPERTS) and tuple(ref["ids"].shape) == (M, TOP_K)
    for mode in ("no_grad", "megatron_recompute"):
        for i, got in enumerate(runs[M][mode]):
            for key in KEYS:
                a, b = _bits(ref[key]), _bits(got[key])
                assert a.shape == b.shape and torch.equal(a, b), (M, mode, i, key, int((a != b).sum()))


@pytest.mark.parametrize("M", ROWS)
def test_engine_rollout_equals_the_trainer_update(runs, M):
    """The engine side's layer under inference_mode against the trainer's grad forward."""
    ref, (got,) = runs[M]["grad"][0], runs[M]["inference_mode"]
    for key in KEYS:
        a, b = ref[key], got[key]
        if key == "ids":  # each side's selection order is its own; the selected set and its weights are the claim
            order_a, order_b = a.long().argsort(-1), b.long().argsort(-1)
            assert torch.equal(a.long().gather(1, order_a), b.long().gather(1, order_b)), (M, "expert sets")
            pa, pb = ref["probs"].float().gather(1, order_a), got["probs"].float().gather(1, order_b)
            if ref["probs"].dtype == got["probs"].dtype:
                assert torch.equal(_bits(pa), _bits(pb)), (M, "probs by expert", int((pa != pb).sum()))
            continue
        if key == "probs":
            continue
        assert a.dtype == b.dtype and torch.equal(_bits(a), _bits(b)), (M, key, int((_bits(a) != _bits(b)).sum()))


@pytest.mark.parametrize("M", ROWS)
def test_bf16_a_router_equals_the_fp32_operand_router(runs, M):
    """Every mode, every forward of it, every tensor and the update's gradients: the BF16-A operand changes no bit
    against the router that widens the hidden state on the host first."""
    for mode in MODES:
        got, ref = runs[M][mode], runs["fp32_operand"][M][mode]
        assert len(got) == len(ref), (M, mode)
        for i, (a, b) in enumerate(zip(got, ref)):
            assert set(a) == set(b) and set(KEYS) <= set(a), (M, mode, i, sorted(set(a) ^ set(b)))
            if mode in ("grad", "megatron_recompute") and i == len(got) - 1:
                assert "grad:x" in a and any("router" in k for k in a if k.startswith("grad:")), (M, mode, sorted(a))
            for key in a:
                x, y = _bits(a[key]), _bits(b[key])
                assert a[key].dtype == b[key].dtype and x.shape == y.shape and torch.equal(x, y), (
                    M, mode, i, key, int((x != y).sum()))


def test_batch_invariance_across_the_row_buckets(runs):
    """Not asserted row by row here (each M has its own tokens); the M buckets all passing with one provider
    program is the claim. This test only guards the fixture against silently shrinking."""
    assert set(ROWS) <= set(runs) and all(set(runs[m]) == set(MODES) for m in ROWS)
