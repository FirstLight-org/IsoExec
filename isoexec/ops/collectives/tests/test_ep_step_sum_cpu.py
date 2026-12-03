"""The per-step EP sum (``ep_step_sum``) on real Gloo process groups: the finalizer's sum is the rank-ordered FP32 sum
of every rank's accumulated ``main_grad`` (packed into sites of at most ``BATCH_ELEMENTS``), and the mode is resolved
all or nothing, logged, receipted per rank and required by the trainer."""
import json
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from isoexec.ops.collectives import ep_step_sum
from isoexec.ops.collectives.ordered_sum import sum_partials


def _bits(t):
    return t.contiguous().view(torch.int32 if t.dtype == torch.float32 else torch.int16)


def _holder(*params):
    holder = torch.nn.Module()
    holder.params = torch.nn.ParameterList(params)
    return holder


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
        sites = ep_step_sum.defer([_holder(*params)])
        assert [len(ps) for _, ps in sites] == [3] and all(ep_step_sum.deferred(p) for p in params)
        assert ep_step_sum.sum_main_grads(sites) == sum(p.numel() for p in params)
        for i, p in enumerate(params):
            want = sum_partials([values[r][i] for r in range(world)])
            assert torch.equal(_bits(p.main_grad), _bits(want)), i
        # sites pack consecutive parameters of one group up to BATCH_ELEMENTS: here 2 + 1
        more = [torch.nn.Parameter(torch.zeros(4)) for _ in range(3)]
        for i, p in enumerate(more):
            p.main_grad = torch.full((4,), float(rank * 10 + i))
        ep_step_sum.register(more, dist.group.WORLD)
        saved, ep_step_sum.BATCH_ELEMENTS = ep_step_sum.BATCH_ELEMENTS, 8
        try:
            sites = ep_step_sum.defer([_holder(*more)])
        finally:
            ep_step_sum.BATCH_ELEMENTS = saved
        assert [len(ps) for _, ps in sites] == [2, 1]
        ep_step_sum.sum_main_grads(sites)
        for i, p in enumerate(more):
            assert torch.equal(p.main_grad, torch.full((4,), float(sum(r * 10 + i for r in range(world)))))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4])
def test_sum_main_grads_is_the_rank_ordered_fp32_sum(tmp_path, world):
    mp.spawn(_sum_rank, args=(world, f"file://{tmp_path / 'sum'}"), nprocs=world)


def test_the_mode_is_resolved_all_or_nothing_and_named(monkeypatch):
    monkeypatch.delenv(ep_step_sum.RECEIPTS_ENV, raising=False)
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
    resolved = ep_step_sum.plan([_holder(p, q)])
    assert resolved.mode == ep_step_sum.PER_STEP and [ps for _, ps in resolved.sites] == [[p, q]]
    assert ep_step_sum.deferred(p) and ep_step_sum.deferred(q) and (resolved.parameters, resolved.elements) == (2, 8)
    finalize = ep_step_sum.finalizer(lambda model, num_tokens=None: ("done", num_tokens), [])
    assert finalize([], 3) == ("done", 3)
    # a frozen registered tensor (the router's selection bias) is not summed
    frozen = torch.nn.Parameter(torch.zeros(4), requires_grad=False)
    ep_step_sum.register([frozen], group)
    assert ep_step_sum.plan([_holder(p, q, frozen)]).parameters == 2


def test_the_mode_is_logged_receipted_and_required(monkeypatch, tmp_path):
    monkeypatch.setenv(ep_step_sum.RECEIPTS_ENV, str(tmp_path / "receipts"))
    per_microbatch = ep_step_sum.Plan(ep_step_sum.PER_MICROBATCH, "overlap_grad_reduce=True", [], 4, 37355520)
    lines = []
    record = ep_step_sum.report(per_microbatch, log=lines.append)
    assert lines and "mode=per_microbatch (overlap_grad_reduce=True)" in lines[0]
    stored = json.loads((tmp_path / "receipts" / "trainer-ep-grad-sum-rank00000.json").read_text())
    assert stored == record and stored["ep_grad_sum"] == "per_microbatch" and stored["elements"] == 37355520
    # the trainer runs the per-step sum or refuses, naming the cause and the settings
    with pytest.raises(RuntimeError, match=r"ISOEXEC_EP_GRAD_SUM_REFUSED.*overlap_grad_reduce=True.*grad_reduce_in_fp32"):
        ep_step_sum.require(per_microbatch)
    ep_step_sum.require(ep_step_sum.Plan(ep_step_sum.PER_STEP, "ok"))
    ep_step_sum.require(ep_step_sum.Plan(ep_step_sum.NONE, "nothing registered"))


def test_an_ep_call_reads_the_plan_and_refuses_a_split_decision():
    """``ep_fixed_order.deferral`` (an EP training call's forward) follows the plan: nothing registered sums in the
    backward; a per-step plan defers the router (its FP32 partial sinks into ``main_grad``) and the shared expert
    (read from the stacked operands' Parameters). An operand that hides the shared expert's Parameters while the
    router is deferred, or a partly deferred shared expert, is refused rather than summed twice or never."""
    from types import SimpleNamespace

    from isoexec.ops.mm import wgrad
    from isoexec.ops.moe import ep_fixed_order as epf

    comm, emap = SimpleNamespace(size=2, rank=0), epf.ExpertMap.contiguous(4, 2)

    def row():
        router = torch.nn.Parameter(torch.zeros(4, 8, dtype=torch.bfloat16))
        shared = [torch.nn.Parameter(torch.zeros(s, dtype=torch.bfloat16)) for s in ((6, 8), (6, 8), (8, 6))]
        for p in (router, *shared):
            p.main_grad = torch.zeros(p.shape, dtype=torch.float32)
            p.grad_added_to_main_grad = False
        gate_up, down = torch.zeros(3, 12, 8, dtype=torch.bfloat16), torch.zeros(3, 8, 6, dtype=torch.bfloat16)
        setattr(gate_up, wgrad.EXPERT_PARAMS_ATTR, [(), (), tuple(shared[:2])])
        setattr(down, wgrad.EXPERT_PARAMS_ATTR, [(), (), (shared[2],)])
        return router, shared, gate_up, down

    router, shared, gate_up, down = row()
    assert epf.deferral(comm, emap, router, gate_up, down) == epf.SUM_HERE
    ep_step_sum.register([router, *shared], "ep-group")
    assert ep_step_sum.plan([_holder(router, *shared)]).mode == ep_step_sum.PER_STEP
    d = epf.deferral(comm, emap, router, gate_up, down)
    assert d.router and d.shared and d.router_sink[0] is router.main_grad and d.router_param is router
    assert epf.deferral(SimpleNamespace(size=1, rank=0), emap, router, gate_up, down) is epf.SUM_HERE
    with pytest.raises(RuntimeError, match="cannot see the shared expert"):
        epf.deferral(comm, emap, router, gate_up.clone(), down.clone())
    setattr(shared[2], ep_step_sum.DEFERRED_ATTR, False)
    with pytest.raises(RuntimeError, match="only partly deferred"):
        epf.deferral(comm, emap, router, gate_up, down)
