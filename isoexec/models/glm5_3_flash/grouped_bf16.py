"""Bind GLM's clamped SwiGLU and post-down FP32 weighting to the shared grouped BF16 linear kernel."""
import torch

from isoexec.ops.moe.moe_sm100 import ops
from isoexec.ops.moe.moe_sm100.grouped_linear import ExpertLinear

from . import seams


def _weights(w, target_batch):
    key = "grouped_bf16"
    cached = w.cache.get(key)
    if cached is None or cached[0] != target_batch:
        gate_up = [p.master for e in w.experts for p in (e.gate, e.up)]
        down = [e.down.master for e in w.experts]
        projections = (ExpertLinear.bind(gate_up, paired=True, target_batch=target_batch),
                       ExpertLinear.bind(down, paired=False, target_batch=target_batch))
        w.cache[key] = (target_batch, projections)
    return w.cache[key][1]


def _roots(x, plan, w, target_batch):
    gate_up, down = _weights(w, target_batch)
    # inverse[g] gives the incoming route row of grouped row g. The owner's source rank and
    # token order within each expert are preserved, including when a rank owns no active routes.
    src = plan.inverse.long() // plan.indices.shape[1]
    grouped = x.index_select(0, src)
    gate, up = gate_up(grouped, plan.grouped).chunk(2, dim=1)
    h = seams.Bf16MasterProjections._swiglu(gate, up)
    result = down(h, plan.grouped)
    return result.index_select(0, plan.restore.view(-1).long())


def owner_roots(rows, local_ids, w, target_batch):
    if not rows.shape[0]:
        return rows.float()
    plan = ops.route(local_ids.reshape(-1, 1).to(torch.int32).contiguous(), len(w.experts))
    return _roots(rows, plan, w, target_batch).float()


def local_moe(x, w, target_batch):
    if not x.shape[0]:
        return x
    ids, scores = seams.route(x, w)
    # Evaluate the single shared expert in the same grouped launch. Its contribution remains last.
    shared = torch.full_like(ids[:, :1], w.count)
    indices = torch.cat((ids, shared), dim=1)
    plan = ops.route(indices, len(w.experts))
    slots = _roots(x, plan, w, target_batch).view(x.shape[0], w.top_k + 1, x.shape[1])
    acc = torch.zeros_like(x, dtype=torch.float32)
    for i in range(w.top_k):
        acc = acc + slots[:, i].float() * scores[:, i:i + 1]
    return (acc + slots[:, -1].float()).to(x.dtype)
