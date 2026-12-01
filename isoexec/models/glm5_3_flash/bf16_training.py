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
    def forward(ctx, ep, top_k, x, bias, router, *parameters):
        if x.shape[0]:
            ids, scores, logits = seams.route_forward(x, router, bias, top_k, return_logits=True)
        else:
            ids = x.new_empty((0, top_k), dtype=torch.int32)
            scores = x.new_empty((0, top_k), dtype=torch.float32)
            logits = None
        owners, local_ids = ep.emap.tables(ep.rank, x.device)
        layout = epf._plan_routes(ids, owners, ep.comm)
        rows, lids = epf.dispatch_all(layout, ep.comm, x, local_ids[ids.reshape(-1).long()])
        ctx.comm, ctx.layout, ctx.top_k = ep.comm, layout, top_k
        ctx.save_for_backward(x, bias, router, logits, *parameters)
        ctx.set_materialize_grads(False)
        aliases = tuple(p.view_as(p) for p in parameters)
        ctx.mark_non_differentiable(lids, *(a for a, p in zip(aliases, parameters) if not p.requires_grad))
        return rows, lids, scores, x.view_as(x), layout, *aliases

    @staticmethod
    def backward(ctx, drows, _ids, dscores, shared_dx, _layout, *gradients):
        x, bias, router, logits, *parameters = ctx.saved_tensors
        layout, comm = ctx.layout, ctx.comm
        if drows is None:
            drows = x.new_zeros((sum(layout.recv), x.shape[1]))
        back = epf.ret(layout, comm, drows.float())
        slots = layout.pos.reshape(layout.T, layout.S)
        dx = x.new_zeros(x.shape, dtype=torch.float32)
        for slot in range(layout.S):
            dx = dx + back.index_select(0, slots[:, slot])
        if shared_dx is not None:
            dx = dx + shared_dx.float()
        if logits is not None and dscores is not None:
            router_dx, dr = seams.route_backward(dscores, x, router, bias, logits, ctx.top_k)
            dx = dx + router_dx.float()
        else:
            dr = torch.zeros_like(router, dtype=torch.float32)
        # The router kernel produces an FP32 weight accumulator. Keep it FP32 across the rank fold
        # and round only when handing the completed gradient back to the BF16 parameter.
        dr = comm.sum(dr).to(router.dtype) if ctx.needs_input_grad[4] else None
        grads = []
        for i, (p, g) in enumerate(zip(parameters, gradients)):
            if not ctx.needs_input_grad[i + 5]:
                grads.append(None)
                continue
            if g is None:
                g = torch.zeros((), device=p.device, dtype=p.dtype).expand_as(p)
            # The last three projections are the shared expert. Owned experts have already seen
            # every source rank's rows and need no additional sum over EP.
            if comm.size > 1 and i >= len(parameters) - 3:
                g = comm.sum(g.float()).to(p.dtype)
            grads.append(g)
        return None, None, dx.to(x.dtype), None, dr, *grads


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


def owner_view(w, experts):
    """Bind this microbatch's live parameter aliases to the owner's stream-local TMA map store."""
    store = w.cache.setdefault("training_projection_maps", {})
    return replace(w, experts=experts, cache={"training_projection_maps": store})


def train_moe(binding, x, w, ep, tp):
    distributed_experts = ep is not None
    ep = ep if distributed_experts else _single_group(w.count)
    if w.ids != ep.local:
        raise ValueError("GLM BF16 expert weights disagree with the EP ownership map")
    home, finish = parallel.train_home(x, tp if distributed_experts else None)
    projections = [p for expert in w.experts for p in (expert.gate, expert.up, expert.down)]
    rows, lids, scores, shared_x, layout, *aliases = _Home.apply(
        ep, w.top_k, home, w.bias, w.router, *(p.master for p in projections))
    weights = [replace(p, master=a) for p, a in zip(projections, aliases)]
    experts = [seams.MlpWeights(*weights[i:i + 3]) for i in range(0, len(weights), 3)]
    local = owner_view(w, experts)
    shared = binding.mlp(shared_x, experts[-1]) if home.shape[0] else shared_x
    roots = binding._owned_roots(rows, lids, local)
    slots = _Return.apply(roots, layout, ep.comm).reshape(home.shape[0], w.top_k, home.shape[1])
    acc = torch.zeros_like(home, dtype=torch.float32)
    for i in range(w.top_k):
        acc = acc + slots[:, i] * scores[:, i:i + 1]
    return finish((acc + shared.float()).to(x.dtype))
