"""One optimizer step of a V4.1 trainer MoE row over real process groups in Megatron's layout (TP inside EP, ETP 1),
checked against the single-rank recipe; shared by the Gloo (CPU) and NCCL (SM100) gates."""
from __future__ import annotations

from types import SimpleNamespace

import torch

#: Rows per DP replica per microbatch: uneven, empty and one-row replicas (at TP 2 one TP rank homes nothing).
MICROBATCHES = ((5, 3, 7, 1), (0, 4, 2, 6), (1, 0, 3, 3), (6, 2, 0, 1))
GEOMETRY = {"cpu": dict(E=8, k=2, H=32, I=16), "cuda": dict(E=256, k=6, H=512, I=256)}
ROUTED_SCALE, LIMIT = 1.5, 10.0


def megatron_groups(world: int, tp: int, ep: int):
    """``(tp_group, ep_group)`` of this rank (every rank creates every group, in the same order)."""
    import torch.distributed as dist

    rank, out = dist.get_rank(), {}
    for kind, size in (("tp", tp), ("ep", ep)):
        for start in range(0, world, size):
            ranks = list(range(start, start + size))
            group = dist.new_group(ranks)
            if rank in ranks:
                out[kind] = group
    return out["tp"], out["ep"]


def weights(geom, device, seed=11):
    g = torch.Generator().manual_seed(seed)
    E, H, I = geom["E"], geom["H"], geom["I"]

    def value(*shape, scale=0.05):
        return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16).to(device)
    return dict(gate_up=value(E + 1, 2 * I, H), down=value(E + 1, H, I), router=value(E, H),
                bias=(torch.randn(E, generator=g) * 0.01).to(device))


def inputs(geom, replicas, device, seed=172):
    """Per microbatch ``(X, dY, bounds)``: every replica's rows stacked in DP order, the same on every rank."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for sizes in MICROBATCHES:
        sizes = sizes[:replicas]
        X = torch.randn(sum(sizes), geom["H"], generator=g).to(torch.bfloat16).to(device)
        dY = torch.randn(sum(sizes), geom["H"], generator=g).to(torch.bfloat16).to(device)
        bounds = [sum(sizes[:d]) for d in range(replicas + 1)]
        out.append((X, dY, bounds))
    return out


def _cfg(geom):
    return SimpleNamespace(n_routed_experts=geom["E"], hidden_size=geom["H"], moe_intermediate_size=geom["I"],
                           num_experts_per_tok=geom["k"], routed_scaling_factor=ROUTED_SCALE, swiglu_limit=LIMIT)


def build_row(geom, full, *, tp, ep, tp_group, ep_group, device):
    """A trainer-placed MoE row: its experts and the shared expert as BF16 masters, the router bias frozen."""
    import torch.distributed as dist

    from isoexec.models.deepseek_v4_1_flash.block import _EP, V41Layer
    from isoexec.models.deepseek_v4_1_flash.holders import MoEWeights
    from isoexec.ops.moe.ep_fixed_order import ExpertMap
    from isoexec.schema import Axis

    rank = dist.get_rank()
    E, I = geom["E"], geom["I"]
    ep_rank, tp_rank = rank % ep, rank % tp
    lo, hi = ep_rank * E // ep, (ep_rank + 1) * E // ep
    cfg = _cfg(geom)
    ffn = MoEWeights(cfg, device)
    for key in [k for k in ffn.experts._modules if not lo <= int(k) < hi]:
        del ffn.experts._modules[key]
    with torch.no_grad():
        for e, expert in [(e, ffn.experts[str(e)]) for e in range(lo, hi)] + [(E, ffn.shared_experts)]:
            expert.w1.weight.copy_(full["gate_up"][e, :I])
            expert.w3.weight.copy_(full["gate_up"][e, I:])
            expert.w2.weight.copy_(full["down"][e])
        ffn.gate.weight.copy_(full["router"])
        ffn.gate.bias.copy_(full["bias"])
    for name, p in ffn.named_parameters():
        p.requires_grad_(name != "gate.bias")
    row = SimpleNamespace(ffn=ffn, cfg=cfg, placement=SimpleNamespace(side="trainer"), _packed=None, lowbit=False)
    row.ep = _EP(ep, ep_rank, ep_group, partitioned=tp == 1,
                 home=Axis(tp, tp_rank, tp_group) if tp > 1 else None,
                 expert_map=ExpertMap.contiguous(E, ep), local=tuple(range(lo, hi)))
    row.packed_experts = lambda: V41Layer.packed_experts(row)
    return row


def ddp(params):
    """Megatron DDP's contract: an FP32 ``main_grad`` and the accumulator hook that adds ``param.grad`` unless
    ``grad_added_to_main_grad``; ``seen[name]`` records each gradient the hook received."""
    keep, seen = [], {}
    for name, p in params:
        p.main_grad = torch.zeros(p.shape, dtype=torch.float32, device=p.device)
        p.grad_added_to_main_grad = False
        acc = p.expand_as(p).grad_fn.next_functions[0][0]
        seen[name] = []

        def hook(*_unused, p=p, name=name):
            if p.grad is not None and not p.grad_added_to_main_grad:
                seen[name].append(p.grad.detach().float().clone())
                p.main_grad.add_(p.grad.data)
            p.grad = None
        acc.register_hook(hook)
        keep.append(acc)
    return keep, seen


def step(geom, full, batches, *, tp, ep, tp_group, ep_group, device, per_step: bool, finalize: bool = True):
    """One optimizer step on this rank; ``per_step`` defers the router and shared expert to the step's EP sum."""
    import torch.distributed as dist

    from isoexec.models.deepseek_v4_1_flash import providers
    from isoexec.ops.collectives import ep_step_sum
    from isoexec.ops.moe import ep_fixed_order as epf

    d = dist.get_rank() // tp
    row = build_row(geom, full, tp=tp, ep=ep, tp_group=tp_group, ep_group=ep_group, device=device)
    trainable = [(n, p) for n, p in row.ffn.named_parameters() if p.requires_grad]
    keep, seen = ddp(trainable)
    row.ffn.mark_ep_summed(ep_group)                       # V41Layer._place on the trainer at EP > 1
    plan = ep_step_sum.plan([row.ffn], overlap_grad_reduce=not per_step)
    router_partials = []
    accumulate = epf.accumulate_router

    def recorded(deferral, router):
        router_partials.append(router.detach().clone())
        return accumulate(deferral, router)
    epf.accumulate_router = recorded
    ys, dxs = [], []
    try:
        for X, dY, bounds in batches:
            a, b = bounds[d], bounds[d + 1]
            x = X[a:b].clone().requires_grad_()
            y = providers._ep_moe(row, x)
            y.backward(dY[a:b])
            ys.append(y.detach())
            dxs.append(x.grad if x.grad is not None else torch.zeros_like(x))
    finally:
        epf.accumulate_router = accumulate
    if per_step and finalize:
        ep_step_sum.sum_main_grads(plan.sites)
    del keep
    return SimpleNamespace(ys=ys, dxs=dxs, grads={n: p.main_grad.clone() for n, p in trainable},
                           router_partials=router_partials, seen=seen, plan=plan, params=dict(trainable))


def _bits(t):
    return t.contiguous().view({torch.float32: torch.int32, torch.bfloat16: torch.int16}[t.dtype])


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and bool(torch.equal(_bits(a), _bits(b)))


def reference(geom, full, rows, cot):
    """The single-rank recipe on ``rows``: ``(y, dx, d_gate_up [E+1], d_down [E+1], d_router)`` (BF16)."""
    from isoexec.ops.moe.deepseek_v41_sm100 import training

    xr = rows.clone().requires_grad_()
    gu, dn, rw = (full[k].clone().requires_grad_() for k in ("gate_up", "down", "router"))
    y = training.moe_train(xr, rw, full["bias"], gu, dn, top_k=geom["k"], routed_scale=ROUTED_SCALE, limit=LIMIT)
    y.backward(cot)
    grad = lambda t: torch.zeros_like(t) if t.grad is None else t.grad     # an empty batch
    return y.detach(), grad(xr), grad(gu), grad(dn), grad(rw)


def _gather(t, group):
    import torch.distributed as dist

    parts = [torch.empty_like(t) for _ in range(dist.get_world_size(group))]
    dist.all_gather(parts, t.contiguous(), group=group)
    return parts


REPLICATED = ("gate.weight", "shared_experts.w1.weight", "shared_experts.w3.weight", "shared_experts.w2.weight")


def check(geom, *, world, tp, ep, device):
    """Collective: both modes against each other and the single-copy reference. Returns ``(ok, report)``."""
    import torch.distributed as dist

    from isoexec.models.deepseek_v4_1_flash.providers import home_rows
    from isoexec.ops.collectives import ep_step_sum
    from isoexec.ops.collectives.ordered_sum import sum_partials

    rank = dist.get_rank()
    tp_group, ep_group = megatron_groups(world, tp, ep)
    E, I = geom["E"], geom["I"]
    full = weights(geom, device)
    batches = inputs(geom, world // tp, device)
    kw = dict(tp=tp, ep=ep, tp_group=tp_group, ep_group=ep_group, device=device)
    micro = step(geom, full, batches, per_step=False, **kw)
    first = step(geom, full, batches, per_step=True, **kw)
    again = step(geom, full, batches, per_step=True, **kw)
    local = step(geom, full, batches, per_step=True, finalize=False, **kw)
    runs = (micro, first, again)
    ok, report = {}, {"rank": rank, "world": world, "tp": tp, "ep": ep}
    summed = [n for n, p in first.params.items() if any(p is q for _, ps in first.plan.sites for q in ps)]
    ok["plan_defers_router_and_shared"] = (first.plan.mode == ep_step_sum.PER_STEP
                                           and micro.plan.mode == ep_step_sum.PER_MICROBATCH
                                           and summed == list(REPLICATED) and len(first.plan.sites) == 1)
    owned = [n for n in first.grads if n.startswith("experts.")]

    # the single-copy reference: the EP group's rows (replicas in DP order = homes in EP order)
    d, group0 = rank // tp, (rank // ep) * (ep // tp)
    lo, hi = (rank % ep) * E // ep, (rank % ep + 1) * E // ep
    zeros = lambda n: torch.zeros(first.grads[n].shape, dtype=torch.float32, device=device)
    ref_owned = {n: zeros(n) for n in owned}
    ref_local = {n: zeros(n) for n in REPLICATED[1:]}
    y_ok = dx_ok = router_ok = True
    for m, (X, dY, bounds) in enumerate(batches):
        a, b = bounds[group0], bounds[group0 + ep // tp]
        y, dx, dgu, ddn, _ = reference(geom, full, X[a:b], dY[a:b])
        s = slice(bounds[d] - a, bounds[d + 1] - a)
        y_ok &= all(same(run.ys[m], y[s]) for run in runs)
        dx_ok &= all(same(run.dxs[m], dx[s]) for run in runs)
        for e in range(lo, hi):
            ref_owned[f"experts.{e}.w1.weight"].add_(dgu[e, :I].float())
            ref_owned[f"experts.{e}.w3.weight"].add_(dgu[e, I:].float())
            ref_owned[f"experts.{e}.w2.weight"].add_(ddn[e].float())
        # this rank's own partial: the single-rank recipe on its home rows alone
        h0, h1 = home_rows(bounds[d + 1] - bounds[d], tp)[rank % tp]
        rows = slice(bounds[d] + h0, bounds[d] + h1)
        _, _, hgu, hdn, hrw = reference(geom, full, X[rows], dY[rows])
        ref_local["shared_experts.w1.weight"].add_(hgu[E, :I].float())
        ref_local["shared_experts.w3.weight"].add_(hgu[E, I:].float())
        ref_local["shared_experts.w2.weight"].add_(hdn[E].float())
        # the router's partial reaches main_grad in FP32; rounded once, it is the recipe's BF16 router gradient
        router_ok &= len(local.router_partials) > m and same(local.router_partials[m].to(torch.bfloat16), hrw)
    ok["forward_bitwise_single_copy"] = y_ok
    ok["input_grad_bitwise_single_copy"] = dx_ok
    ok["owned_experts_bitwise_single_copy"] = all(same(run.grads[n], ref_owned[n]) for run in runs for n in owned)
    ok["router_partial_is_recipe_fp32"] = router_ok and len(local.router_partials) == len(batches)
    router_acc = zeros("gate.weight")
    for part in local.router_partials:
        router_acc.add_(part)
    ok["router_local_accumulates_partials"] = same(local.grads["gate.weight"], router_acc)
    ok["shared_local_is_recipe_partials"] = all(same(local.grads[n], ref_local[n]) for n in ref_local)
    ok["per_step_is_ordered_sum_of_partials"] = all(
        same(first.grads[n], sum_partials(_gather(local.grads[n], ep_group))) for n in REPLICATED)
    ok["replicas_identical_over_ep"] = all(same(p, run.grads[n]) for run in (micro, first) for n in REPLICATED
                                           for p in _gather(run.grads[n], ep_group))
    ok["repeat_bitwise"] = all(same(first.grads[n], again.grads[n]) for n in first.grads)

    # per step vs per microbatch differ only by each microbatch's BF16 rounding:
    # |diff| <= (2^-8 + 2^-18) * sum_{r,m} |p_rm| for R + M <= 32.
    diffs, bound_ok = {}, True
    for n in REPLICATED:
        parts = local.router_partials if n == "gate.weight" else local.seen[n]
        A = zeros(n)
        for t in parts:
            A.add_(t.abs())
        A = torch.stack(_gather(A, ep_group)).sum(0)
        diff = (first.grads[n] - micro.grads[n]).abs()
        top = first.grads[n].abs().max().item()
        diffs[n] = {"max_abs": diff.max().item(), "max_abs_over_max_grad": diff.max().item() / max(top, 1e-30),
                    "max_over_sum_abs_partials": (diff / A.clamp_min(1e-30)).max().item(),
                    "differing": int((diff > 0).sum()), "elements": diff.numel()}
        bound_ok &= bool((diff <= A * (2.0 ** -8 + 2.0 ** -18)).all())
    ok["per_step_vs_per_microbatch_within_bf16_rounding"] = bound_ok
    report["replicated_per_step_minus_per_microbatch"] = diffs
    return ok, report
