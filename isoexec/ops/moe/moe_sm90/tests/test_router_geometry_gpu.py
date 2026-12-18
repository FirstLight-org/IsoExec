"""Router scores, expert IDs, probabilities and the logprobs they feed are the same bits in every autograd mode.

Rollout (engine, inference mode), the trainer's scoring forward (no grad), its update forward (grad) and an
activation-checkpoint recompute (no-grad forward, then a grad re-forward inside backward) must select the same
experts with the same weights, or rollout logprobs != trainer logprobs. The installs are the production ones on
both runtimes (``runtimes/trainer_installs`` and ``runtimes/vllm/factory``): the MoE ``aten::mm`` override and
then the sm90 segment-tree ``mm`` provider on top of it. A test that installs only the first misses a provider
that serves FP32 (the x3 router program) on one path while a no-grad shortcut bypasses it on the other.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="SM90 only")

ROWS = (1, 3, 17, 64, 100, 257, 513, 812, 813, 1000, 1024, 1025, 3000, 4096, 12289)
CHILD = "ROUTER_MODES_TRAINER_ENV_CHILD"


def _megatron_checkpoint():
    """Megatron's activation checkpoint (recompute_granularity=full / selective), resolved the way its callers do;
    None in a process without Megatron (an engine-only install)."""
    try:
        from megatron.core import tensor_parallel
    except ImportError:
        return None
    return lambda fn, *args: tensor_parallel.checkpoint(fn, False, *args)


MODES = ("inference_mode", "no_grad", "grad", "recompute",
         *(("megatron_recompute",) if _megatron_checkpoint() is not None else ()))


@pytest.fixture(scope="module", autouse=True)
def installs():
    from isoexec.ops.mm import mm_batch_invariant as V
    from isoexec.ops.mm.segtree import install_mm_segtree
    from isoexec.ops.moe.moe_sm90 import moe_batch_invariant
    from isoexec.runtimes.precision import pin_fp32_ieee

    pin_fp32_ieee()
    lib_before, provider_before = moe_batch_invariant._matmul_invariance_lib, V.matmul_persistent
    moe_batch_invariant._install_moe_matmul_invariance()
    install_mm_segtree()  # the production order: the sm90 provider outermost on matmul_persistent
    yield
    V.matmul_persistent = provider_before  # don't leak the provider or the global aten::mm override
    if lib_before is None and moe_batch_invariant._matmul_invariance_lib is not None:
        moe_batch_invariant._matmul_invariance_lib._destroy()
        moe_batch_invariant._matmul_invariance_lib = None


def _spec(experts: int, top_k: int):
    from isoexec.schema import Mlp

    return Mlp(intermediate_size=64, num_experts=experts, top_k=top_k, shared_intermediate=0,
               routing="softmax_renorm", routed_scale=1.0, shared_expert_gate=False)


def _layer(x, router_w, scale, vocab_w, spec, seen):
    """A routed layer reduced to what routing decides: scores -> top-k ids + renormalised probs -> the
    probability-weighted per-expert scaling of x -> BF16 logits -> FP32 log-softmax. ``seen`` keeps every
    invocation's routing (a checkpoint calls it twice)."""
    from isoexec.ops.moe.eager import route_mechanics_megatron, route_score_fp32

    logits = route_score_fp32(x, router_w)
    r = route_mechanics_megatron(logits, spec, want_scores_full=False)
    h = (r.probs * scale[r.indices.long()]).sum(1, keepdim=True) * x.float()
    out = torch.mm(h.to(torch.bfloat16), vocab_w.t())
    lp = torch.log_softmax(out.float(), dim=-1)
    seen.append({"logits": logits.detach(), "ids": r.indices.detach(), "probs": r.probs.detach(),
                 "logprobs": lp.detach()})
    return lp


def _run(mode, x, router_w, scale, vocab_w, spec):
    seen: list = []
    if mode == "inference_mode":
        with torch.inference_mode():
            _layer(x, router_w, scale, vocab_w, spec, seen)
        return seen
    if mode == "no_grad":
        with torch.no_grad():
            _layer(x, router_w, scale, vocab_w, spec, seen)
        return seen
    w = router_w.clone().requires_grad_(True)
    xr = x.clone().requires_grad_(True)
    if mode == "grad":
        _layer(xr, w, scale, vocab_w, spec, seen).sum().backward()
    else:  # activation checkpoint: the forward under no_grad, the re-forward under grad inside the backward
        if mode == "recompute":
            from torch.utils.checkpoint import checkpoint

            out = checkpoint(lambda a, b: _layer(a, b, scale, vocab_w, spec, seen), xr, w, use_reentrant=True)
        else:
            out = _megatron_checkpoint()(lambda a, b: _layer(a, b, scale, vocab_w, spec, seen), xr, w)
        out.sum().backward()
        assert len(seen) == 2, "the checkpoint did not recompute"
    assert w.grad is not None and torch.isfinite(w.grad).all()
    return seen


def _bits(t):
    return t.contiguous().view(torch.int32) if t.dtype == torch.float32 else t


@pytest.mark.parametrize("experts,hidden,top_k", [(256, 2048, 8), (128, 2048, 8), (384, 5120, 8), (64, 1024, 4)])
def test_router_bits_equal_across_autograd_modes_and_batch(experts, hidden, top_k, monkeypatch):
    from isoexec.ops.mm import mm_batch_invariant as V

    # Every mode must reach the installed provider, once per score, never a shortcut beside it.
    calls = {"provider": 0}
    provider = V.matmul_persistent
    assert getattr(provider, "_isoexec_sm90_segtree", False), "the sm90 provider is not installed outermost"

    def counted(a, b, bias=None, **kw):
        if b.dtype == torch.float32:  # an FP32 GEMM: the router score (its A is the BF16 hidden state, or FP32)
            calls["provider"] += 1
        return provider(a, b, bias=bias, **kw)

    for attr in ("_isoexec_sm90_segtree", "_isoexec_fp32_bf16_a"):  # the wrapper declares what the provider does
        setattr(counted, attr, getattr(provider, attr, False))
    monkeypatch.setattr(V, "matmul_persistent", counted)

    spec = _spec(experts, top_k)
    g = torch.Generator(device="cuda").manual_seed(experts + hidden)
    router_w = torch.randn(experts, hidden, device="cuda", generator=g) * 0.02
    scale = 1 + 0.5 * torch.randn(experts, device="cuda", generator=g)
    vocab_w = (torch.randn(1024, hidden, device="cuda", generator=g) * 0.02).bfloat16()
    for m in ROWS:
        x = torch.randn(m, hidden, device="cuda", generator=g).bfloat16()
        runs = {}
        for mode in MODES:
            before = calls["provider"]
            runs[mode] = _run(mode, x, router_w, scale, vocab_w, spec)
            assert calls["provider"] - before >= len(runs[mode]), (m, mode, "a score bypassed the provider")
        ref = runs["inference_mode"][0]
        for mode in MODES:
            for i, got in enumerate(runs[mode]):
                for key in ("logits", "ids", "probs", "logprobs"):
                    a, b = _bits(ref[key]), _bits(got[key])
                    assert torch.equal(a, b), (m, mode, i, key, int((a != b).sum()))
        # batch invariance: a row alone scores and routes as inside the batch
        alone = _run("inference_mode", x[:1], router_w, scale, vocab_w, spec)[0]
        for key in ("logits", "ids", "probs", "logprobs"):
            assert torch.equal(_bits(alone[key]), _bits(ref[key][:1])), (m, key)


def test_router_bits_under_the_trainer_env():
    """The same check in a fresh process with the trainer's environment (``runtimes/trainer_installs.TRAINER_ENV``:
    ``ISOEXEC_MM_FWD_ONLY=1`` scopes the ``aten::mm`` override to forwards and marks Megatron's checkpoint
    re-forward), which is installed once per process and therefore cannot be switched on in this one."""
    import os
    import subprocess
    import sys

    if _megatron_checkpoint() is None:
        pytest.skip("the trainer environment needs Megatron")
    if os.environ.get(CHILD) == "1":
        from isoexec.ops.mm import mm_fwd_scope

        assert mm_fwd_scope.mm_fwd_only_enabled() and mm_fwd_scope._RECOMPUTE_HOOK_INSTALLED
        assert mm_fwd_scope._recompute_fired["n"] == 1, "Megatron's checkpoint re-forward was never marked"
        return
    from isoexec.runtimes.trainer_installs import TRAINER_ENV

    env = {**os.environ, **TRAINER_ENV, CHILD: "1"}
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", __file__],
                          env=env, capture_output=True, text=True, timeout=3000)
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]
    assert " passed" in done.stdout and "skipped" not in done.stdout.splitlines()[-1], done.stdout[-600:]
