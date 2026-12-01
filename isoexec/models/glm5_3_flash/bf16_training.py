"""Differentiable owner exchange for the published GLM BF16 experts.

Forward ships checkpoint-dtype activations and returns FP32 roots. Backward sends each slot's
weighted gradient to its owner and returns individual FP32 input-gradient rows. Only the home rank
adds a token's rows, in ascending expert order, then the shared expert and the router.
"""
from dataclasses import replace
from functools import lru_cache

import torch

from isoexec.ops.moe import ep_fixed_order as epf
from . import parallel, seams


class _Home(torch.autograd.Function):
    """One adjoint joins the three activation paths and all expert parameter gradients.

    Megatron marks the router and the shared expert as EP-summed. All ranks enter those ordered
    sums after the reverse dispatch, including ranks without a home token or a local expert use.
    The original Parameters receive their gradients through these storage-sharing tensor views.
    """

    @staticmethod
    def forward(ctx, comm, x, *parameters):
        ctx.comm = comm
        ctx.save_for_backward(x, *parameters)
        ctx.set_materialize_grads(False)
        # The routed adjoint is an FP32 sum until it is joined with the other two terms.
        return (x.float(), x.view_as(x), x.view_as(x), *(p.view_as(p) for p in parameters))

    @staticmethod
    def backward(ctx, routed_dx, shared_dx, router_dx, *gradients):
        x, *parameters = ctx.saved_tensors
        dx = routed_dx if routed_dx is not None else torch.zeros_like(x, dtype=torch.float32)
        if shared_dx is not None:
            dx = dx + shared_dx.float()
        if router_dx is not None:
            dx = dx + router_dx.float()
        grads = []
        for i, (p, g) in enumerate(zip(parameters, gradients)):
            if not ctx.needs_input_grad[i + 2]:
                grads.append(None)
                continue
            if g is None:
                g = torch.zeros((), device=p.device, dtype=p.dtype).expand_as(p)
            # Router first and the shared expert's three projections last. Owned experts see
            # every source rank's rows at their owner and need no additional sum over EP.
            if ctx.comm.size > 1 and (i == 0 or i >= len(parameters) - 3):
                g = ctx.comm.sum(g.float()).to(p.dtype)
            grads.append(g)
        return None, dx.to(x.dtype), *grads


class _Dispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, home_fp32, local_ids, layout, comm):
        ctx.layout, ctx.comm = layout, comm
        # The input is the exact widening of a BF16 token. The dispatch sends that token in its
        # original type. The FP32 adjoint travels back without narrowing its accumulator.
        rows, ids = epf.dispatch_all(layout, comm, home_fp32.to(torch.bfloat16), local_ids)
        ctx.mark_non_differentiable(ids)
        return rows, ids

    @staticmethod
    def backward(ctx, drows, _):
        layout = ctx.layout
        ordered = epf.ret(layout, ctx.comm, drows.float())
        slots = layout.pos.reshape(layout.T, layout.S)
        dx = ordered.new_zeros((layout.T, ordered.shape[1]))
        for slot in range(layout.S):
            dx = dx + ordered.index_select(0, slots[:, slot])
        return dx, None, None, None


class _Return(torch.autograd.Function):
    @staticmethod
    def forward(ctx, roots, layout, comm):
        ctx.layout, ctx.comm = layout, comm
        return epf.collect(layout, comm, roots)

    @staticmethod
    def backward(ctx, dslots):
        (local,) = epf.dispatch(ctx.layout, ctx.comm, dslots.contiguous())
        return local, None, None


@lru_cache(maxsize=8)
def _single_group(experts):
    from isoexec.ops.moe.glm_checkpoint_sm100.ep import SelfComm

    return parallel.EpGroup.of(experts, SelfComm())


def train_moe(binding, x, w, ep, tp):
    distributed_experts = ep is not None
    ep = ep if distributed_experts else _single_group(w.count)
    if w.ids != ep.local:
        raise ValueError("GLM BF16 expert weights disagree with the EP ownership map")
    home, finish = parallel.train_home(x, tp if distributed_experts else None)
    projections = [p for expert in w.experts for p in (expert.gate, expert.up, expert.down)]
    routed_x, shared_x, router_x, router, *aliases = _Home.apply(
        ep.comm, home, w.router, *(p.master for p in projections))
    weights = [replace(p, master=a) for p, a in zip(projections, aliases)]
    experts = [seams.MlpWeights(*weights[i:i + 3]) for i in range(0, len(weights), 3)]
    local = replace(w, router=router, experts=experts)
    if home.shape[0]:
        ids, scores = seams.route(router_x, local)
        shared = binding.mlp(shared_x, experts[-1])
    else:
        ids = home.new_empty((0, w.top_k), dtype=torch.int32)
        scores = home.new_empty((0, w.top_k), dtype=torch.float32)
        shared = shared_x
    owners, local_ids = ep.emap.tables(ep.rank, home.device)
    layout = epf._plan_routes(ids, owners, ep.comm)
    rows, lids = _Dispatch.apply(routed_x, local_ids[ids.reshape(-1).long()], layout, ep.comm)
    roots = binding._owned_roots(rows, lids, local)
    slots = _Return.apply(roots, layout, ep.comm).reshape(home.shape[0], w.top_k, home.shape[1])
    acc = torch.zeros_like(home, dtype=torch.float32)
    for i in range(w.top_k):
        acc = acc + slots[:, i] * scores[:, i:i + 1]
    return finish((acc + shared.float()).to(x.dtype))
