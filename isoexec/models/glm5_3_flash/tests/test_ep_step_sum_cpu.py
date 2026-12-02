"""The GLM BF16 trainer's EP exchange on real Gloo process groups (CPU reference router and linear):

* the return and both backward payloads are BF16 tensors autograd itself holds (lossless by construction), and the
  shared expert's per-microbatch EP sum carries its BF16 partials;
* with the per-step EP sum (``ep_step_sum``), every rank accumulates its own router / shared-expert partial into an
  FP32 ``main_grad`` over the microbatches, and one ordered sum at the finalizer leaves every replica with the same
  bits: the rank-ordered FP32 sum of the ranks' accumulated partials. Forward outputs, input gradients and the owned
  experts' gradients are bitwise those of the per-microbatch sums; the run repeats bit for bit."""
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from isoexec.models.glm5_3_flash import parallel, seams
from isoexec.models.glm5_3_flash.bf16 import Bf16CheckpointProjections
from isoexec.models.glm5_3_flash.tests.test_bf16_parallel_cpu import (
    _cpu_route_backward, _cpu_route_forward, _leaf_reference,
)
from isoexec.ops.collectives import ep_step_sum
from isoexec.ops.collectives.ordered_sum import sum_partials
from isoexec.ops.moe.ep_fixed_order import DistComm

WIDTH, EXPERTS, TOP_K = 16, 4, 2
#: rows of each rank per microbatch: an empty home on either rank, unequal sizes
MICROBATCHES = ((3, 5), (0, 4), (6, 0), (2, 2))


class TraceComm(DistComm):
    def __init__(self):
        super().__init__(dist.group.WORLD)
        self.payloads, self.sums = [], []

    def a2a(self, x, send_splits, recv_splits):
        self.payloads.append(x.dtype)
        return super().a2a(x, send_splits, recv_splits)

    def sum(self, x):
        self.sums.append(x.dtype)
        return super().sum(x)


def _weights(seed):
    """Router and expert masters as Parameters (the hosted model's), BF16 values of a fixed generator."""
    g = torch.Generator().manual_seed(seed)

    def value(*shape):
        return torch.nn.Parameter((torch.randn(*shape, generator=g) * 0.25).bfloat16())
    experts = [seams.MlpWeights(*(seams.ProjWeight(value(WIDTH, WIDTH), name=f"mlp.experts.{i}.{n}_proj")
                                 for n in ("gate", "up", "down"))) for i in range(EXPERTS + 1)]
    return seams.MoeWeights(value(EXPERTS, WIDTH), torch.zeros(EXPERTS), experts, TOP_K)


def _ddp(params):
    """Megatron DDP's contract on ``params``: an FP32 ``main_grad`` each and the grad-accumulator post-hook that adds
    ``param.grad`` there unless ``grad_added_to_main_grad`` is set (registered first, as DDP's construction does)."""
    keep = []
    for p in params:
        p.main_grad = torch.zeros(p.shape, dtype=torch.float32)
        p.grad_added_to_main_grad = False
        acc = p.expand_as(p).grad_fn.next_functions[0][0]

        def hook(*_unused, p=p):
            if p.grad is not None and not p.grad_added_to_main_grad:
                p.main_grad.add_(p.grad.data)
            p.grad = None
        acc.register_hook(hook)
        keep.append(acc)
    return keep


def _step(rank, *, per_step, comm=None, finalize=True):
    """One optimizer step's microbatches through ``binding.moe`` and backward; returns the outputs, input
    gradients and every trainable tensor's ``main_grad`` after the finalizer's sums."""
    ep = parallel.EpGroup.of(EXPERTS, comm or DistComm())
    binding = Bf16CheckpointProjections(None, 8, 128)
    full = _weights(341)
    local = seams.MoeWeights(full.router, full.bias, [full.experts[i] for i in ep.local], TOP_K, ids=ep.local)
    params = dict(local.trainable())
    for p in params.values():
        for attr in (ep_step_sum.GROUP_ATTR, ep_step_sum.DEFERRED_ATTR):
            if hasattr(p, attr):
                delattr(p, attr)
    keep = _ddp(params.values())
    replicated = [p for name, p in params.items() if name == "gate.weight" or name.startswith("shared_experts.")]
    sites = []
    if per_step:
        ep_step_sum.register(replicated, dist.group.WORLD)
        holder = torch.nn.Module()
        holder.params = torch.nn.ParameterList(params.values())
        sites = ep_step_sum.defer([holder])
        assert sum(len(ps) for _, ps in sites) == 4
    outputs = []
    g = torch.Generator().manual_seed(172)
    for sizes in MICROBATCHES:
        inputs = torch.randn(sum(sizes), WIDTH, generator=g).bfloat16()
        cot = torch.randn(sum(sizes), WIDTH, generator=g).bfloat16()
        span = slice(sum(sizes[:rank]), sum(sizes[:rank + 1]))
        x = inputs[span].detach().requires_grad_()
        y = binding.moe(x, local, ep=ep)
        y.backward(cot[span])
        outputs.append((y.detach(), x.grad, inputs, cot, sizes))
    if finalize:
        ep_step_sum.sum_main_grads(sites)
    del keep
    return outputs, {name: p.main_grad.clone() for name, p in params.items()}, replicated


def _bits(t):
    return t.contiguous().view(torch.int32 if t.dtype == torch.float32 else torch.int16)


def _equal(a, b, what):
    assert torch.equal(_bits(a), _bits(b)), (what, (a != b).sum().item())


def _rank(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        torch.set_num_threads(1)
        with patch.object(seams, "route_forward", _cpu_route_forward), patch.object(
                seams, "route_backward", _cpu_route_backward), patch.object(
                seams.Bf16MasterProjections, "linear", lambda self, x, w, tp=None: torch.nn.functional.linear(x, w.master)):
            trace = TraceComm()
            micro, micro_grads, _ = _step(rank, per_step=False, comm=trace)
            # A: every floating-point payload of the exchange is BF16; the per-microbatch sums are the three BF16
            # shared partials and the FP32 router accumulator, per microbatch
            floats = [d for d in trace.payloads if d.is_floating_point]
            assert floats and set(floats) == {torch.bfloat16}, floats
            assert trace.sums == [torch.float32, torch.bfloat16, torch.bfloat16, torch.bfloat16] * len(MICROBATCHES)

            step, step_grads, replicated = _step(rank, per_step=True)
            again, again_grads, _ = _step(rank, per_step=True)
            _, local_grads, _ = _step(rank, per_step=True, finalize=False)      # each rank's own accumulation
            names = [n for n in step_grads if n == "gate.weight" or n.startswith("shared_experts.")]
            for (y0, dx0, *_), (y1, dx1, *_), (y2, dx2, *_) in zip(micro, step, again):
                _equal(y1, y0, "forward unchanged")
                _equal(dx1, dx0, "input gradient unchanged")
                _equal(y2, y1, "forward repeat")
                _equal(dx2, dx1, "input gradient repeat")
            for name, value in step_grads.items():
                _equal(again_grads[name], value, f"{name} repeat")
                if name not in names:
                    _equal(value, micro_grads[name], f"owned {name} unchanged")
            # every replica the same bits
            for name in names:
                parts = [torch.empty_like(step_grads[name]) for _ in range(2)]
                dist.all_gather(parts, step_grads[name])
                _equal(parts[0], parts[1], f"{name} replicas")
            # the router's FP32 partials reach its main_grad unrounded (the sink), the shared expert's as BF16
            router = local_grads["gate.weight"]
            assert not torch.equal(router, router.bfloat16().float()), "router partials were rounded to BF16"
            # the finalizer's sum is the rank-ordered FP32 sum of the ranks' own accumulated partials
            for name in names:
                parts = [torch.empty_like(local_grads[name]) for _ in range(2)]
                dist.all_gather(parts, local_grads[name])
                _equal(step_grads[name], sum_partials(parts), f"{name} ordered sum")
            # the shared expert's value: per rank its BF16 partials widened and added in microbatch order, then the
            # ranks in order (the independent leaf program's per-rank gradients)
            binding = Bf16CheckpointProjections(None, 8, 128)
            reference = _weights(341)
            per_rank = [{n: torch.zeros(step_grads[n].shape) for n in names} for _ in range(2)]
            for _, _, inputs, cot, sizes in step:
                for r in range(2):
                    span = slice(sum(sizes[:r]), sum(sizes[:r + 1]))
                    _, _, local = _leaf_reference(inputs[span], cot[span], reference, binding)
                    for n in names:
                        per_rank[r][n].add_(local[n].float())
            for n in names:
                want = sum_partials([per_rank[0][n], per_rank[1][n]])
                scale = want.abs().max()
                if n == "gate.weight":
                    # the router's FP32 partial is the kernel's backward, the reference the leaf program's autograd:
                    # the same derivative in another summation order (the per-microbatch path agrees no closer)
                    assert (step_grads[n] - want).abs().max() <= 4e-3 * scale
                else:
                    _equal(step_grads[n], want, f"{n} value")
                # and close to the per-microbatch sums' accumulation (which rounded each microbatch's sum to BF16)
                assert (step_grads[n] - micro_grads[n]).abs().max() <= 1e-2 * scale
    finally:
        dist.destroy_process_group()


def test_bf16_wire_and_per_step_ep_sum_on_gloo(tmp_path):
    mp.spawn(_rank, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=2)


def _sum_rank(rank, world, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world,
                            timeout=timedelta(seconds=60))
    try:
        torch.set_num_threads(1)
        g = torch.Generator().manual_seed(7)
        shapes = ((33, 17), (5,), (64, 9))
        values = [[torch.randn(s, generator=g) for s in shapes] for _ in range(world)]
        params = [torch.nn.Parameter(torch.zeros(s, dtype=torch.bfloat16)) for s in shapes]
        for p, v in zip(params, values[rank]):
            p.main_grad = v.clone()
        ep_step_sum.register(params, dist.group.WORLD)
        holder = torch.nn.Module()
        holder.params = torch.nn.ParameterList(params)
        sites = ep_step_sum.defer([holder])
        assert [len(ps) for _, ps in sites] == [3] and all(ep_step_sum.deferred(p) for p in params)
        assert ep_step_sum.sum_main_grads(sites) == sum(p.numel() for p in params)
        for i, p in enumerate(params):
            want = sum_partials([values[r][i] for r in range(world)])
            _equal(p.main_grad, want, f"param {i}")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4])
def test_sum_main_grads_is_the_rank_ordered_fp32_sum(tmp_path, world):
    mp.spawn(_sum_rank, args=(world, f"file://{tmp_path / 'sum'}"), nprocs=world)


def _holder(*params):
    holder = torch.nn.Module()
    holder.params = torch.nn.ParameterList(params)
    return holder


def test_the_mode_is_resolved_all_or_nothing_and_named(monkeypatch):
    for name in (ep_step_sum.ENV, ep_step_sum.REQUIRE_ENV, ep_step_sum.RECEIPTS_ENV):
        monkeypatch.delenv(name, raising=False)
    p, q = torch.nn.Parameter(torch.zeros(4)), torch.nn.Parameter(torch.zeros(4))
    q.main_grad = torch.zeros(4)
    assert ep_step_sum.plan([_holder(p, q)]).mode == ep_step_sum.NONE           # nothing registered
    group = object()
    ep_step_sum.register([p, q], group)
    # one parameter without an FP32 main_grad (grad_reduce_in_fp32=False): nothing is deferred
    lacking = ep_step_sum.plan([_holder(p, q)])
    assert lacking.mode == ep_step_sum.PER_MICROBATCH and "FP32 main_grad" in lacking.reason
    assert lacking.sites == [] and not ep_step_sum.deferred(q)
    p.main_grad = torch.zeros(4, dtype=torch.bfloat16)
    assert ep_step_sum.plan([_holder(p, q)]).mode == ep_step_sum.PER_MICROBATCH
    p.main_grad = torch.zeros(4)
    overlap = ep_step_sum.plan([_holder(p, q)], overlap_grad_reduce=True)
    assert overlap.mode == ep_step_sum.PER_MICROBATCH and "overlap_grad_reduce" in overlap.reason
    monkeypatch.setenv(ep_step_sum.ENV, "0")
    knob = ep_step_sum.plan([_holder(p, q)])
    assert knob.mode == ep_step_sum.PER_MICROBATCH and "debug" in knob.reason and knob.record()[ep_step_sum.ENV] == "0"
    monkeypatch.delenv(ep_step_sum.ENV)
    resolved = ep_step_sum.plan([_holder(p, q)])
    assert resolved.mode == ep_step_sum.PER_STEP and [ps for _, ps in resolved.sites] == [[p, q]]
    assert ep_step_sum.deferred(p) and ep_step_sum.deferred(q) and (resolved.parameters, resolved.elements) == (2, 8)
    finalize = ep_step_sum.finalizer(lambda model, num_tokens=None: ("done", num_tokens), [])
    assert finalize([], 3) == ("done", 3)


def test_the_mode_is_logged_receipted_and_required(monkeypatch, tmp_path):
    for name in (ep_step_sum.ENV, ep_step_sum.REQUIRE_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(ep_step_sum.RECEIPTS_ENV, str(tmp_path / "receipts"))
    per_microbatch = ep_step_sum.Plan(ep_step_sum.PER_MICROBATCH, "overlap_grad_reduce=True", [], 4, 26345472)
    lines = []
    record = ep_step_sum.report(per_microbatch, log=lines.append)
    assert lines and "mode=per_microbatch (overlap_grad_reduce=True)" in lines[0]
    import json

    stored = json.loads((tmp_path / "receipts" / "trainer-ep-grad-sum-rank00000.json").read_text())
    assert stored == record and stored["ep_grad_sum"] == "per_microbatch" and stored["elements"] == 26345472
    ep_step_sum.require(per_microbatch)                                       # nothing required: any mode
    monkeypatch.setenv(ep_step_sum.REQUIRE_ENV, "per_step")
    with pytest.raises(RuntimeError, match="ISOEXEC_EP_GRAD_SUM_REFUSED.*per_microbatch"):
        ep_step_sum.require(per_microbatch)
    ep_step_sum.require(ep_step_sum.Plan(ep_step_sum.PER_STEP, "ok"))
    monkeypatch.setenv(ep_step_sum.REQUIRE_ENV, "sometimes")
    with pytest.raises(ValueError, match="ISOEXEC_EP_GRAD_SUM_REQUIRE"):
        ep_step_sum.require(per_microbatch)
