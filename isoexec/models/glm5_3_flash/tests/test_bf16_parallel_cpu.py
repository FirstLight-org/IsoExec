"""Direct BF16 deployment and expert exchange regressions, including ranks with no home tokens."""
from dataclasses import replace
from pathlib import Path
import json

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from isoexec.models.glm5_3_flash import config, parallel, seams
from isoexec.models.glm5_3_flash.bf16 import Bf16CheckpointProjections
from isoexec.ops.mm.mm_sm100 import segments
from isoexec.ops.moe.ep_fixed_order import DistComm


def test_direct_checkpoint_has_one_schedule_across_engine_placements():
    from dataclasses import replace

    raw = json.loads((Path(__file__).parent / "fixtures/config.json").read_text())
    del raw["quantization_config"]
    geometry = config.geometry(raw)
    single = config.Deployment(projection="bf16_master", target_batch=128)
    distributed = replace(single, gpus_per_node=4, engine=config.EnginePlacement(tp=4, ep=4),
                          trainer=config.TrainerPlacement(dp=4))
    config.admit(geometry, distributed)
    assert config.projection_identity(geometry, single) == config.projection_identity(geometry, distributed)
    binding = seams.projections(distributed, geom=geometry)
    assert isinstance(binding, Bf16CheckpointProjections)
    assert segments.schedule(4096, 1, binding.region(2048)).G == 2
    assert segments.schedule(4096, 1, segments.Region(2048, None)).G == 1
    trainer_ep = replace(distributed, trainer=config.TrainerPlacement(tp=4, ep=4))
    config.admit(geometry, trainer_ep)
    assert config.program_identity(geometry, single) == config.program_identity(geometry, trainer_ep)


def _test_rank(rank, rendezvous):
    from unittest.mock import patch
    from datetime import timedelta

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        torch.set_num_threads(1)
        ep = parallel.EpGroup.of(4, DistComm())
        g = torch.Generator().manual_seed(102)
        def tensor(*shape):
            return torch.randn(*shape, generator=g).bfloat16()
        def expert(i):
            return seams.MlpWeights(*(seams.ProjWeight(tensor(16, 16), name=f"mlp.experts.{i}.{name}_proj")
                                      for name in ("gate", "up", "down")))
        global_experts = [expert(i) for i in range(5)]
        full = seams.MoeWeights(tensor(4, 16), torch.zeros(4), global_experts, 2)
        local = seams.MoeWeights(full.router, full.bias, [global_experts[i] for i in ep.local], 2, ids=ep.local)
        binding = Bf16CheckpointProjections(None, 8, 128)
        def router(x, w):
            logits = x.float() @ w.router.float().T
            ids = torch.topk(logits, w.top_k).indices.sort().values
            return ids.int(), logits.gather(1, ids).softmax(1)
        with patch.object(seams, "route", router), patch.object(seams.Bf16MasterProjections, "linear",
                lambda self, x, weight, tp=None: torch.nn.functional.linear(x, weight.master)):
            for counts in ((7, 2), (0, 4), (3, 0), (0, 0)):
                x = tensor(counts[rank], 16)
                actual = binding.moe(x, local, ep=ep)
                expected = binding.moe(x, full)
                assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    finally:
        dist.destroy_process_group()


def test_experts_return_each_root_to_its_slot_on_gloo(tmp_path):
    mp.spawn(_test_rank, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=2)


def _expert_data(generator, count):
    """Real leaf parameters, shared by the router and MLP operations of one reference."""
    def value(*shape):
        return (torch.randn(*shape, generator=generator) * 0.25).bfloat16().requires_grad_()
    experts = [seams.MlpWeights(*(seams.ProjWeight(value(16, 16), name=f"mlp.experts.{i}.{n}_proj")
                                 for n in ("gate", "up", "down"))) for i in range(count + 1)]
    return seams.MoeWeights(value(count, 16), torch.zeros(count), experts, 2)


def _cpu_route(x, w):
    logits = x.float() @ w.router.float().T
    ids = logits.topk(w.top_k).indices.sort().values
    return ids.int(), logits.gather(1, ids).softmax(1)


def _cpu_route_forward(x, router, bias, top_k, *, return_logits=False):
    logits = x.float() @ router.float().T
    ids = logits.topk(top_k).indices.sort().values
    scores = logits.gather(1, ids).softmax(1)
    return (ids.int(), scores, logits) if return_logits else (ids.int(), scores)


def _cpu_route_backward(dp, x, router, bias, logits, top_k):
    with torch.enable_grad():
        a = x.detach().float().requires_grad_()
        w = router.detach().float().requires_grad_()
        _, scores = _cpu_route_forward(a, w, bias, top_k)
        dx, dr = torch.autograd.grad(scores, (a, w), dp)
    return dx.to(x.dtype), dr


def _leaf_reference(x, dy, weights, binding):
    """Independent row program: leaves for each expert's input, the shared branch and the router.

    Accumulate dX in canonical slot order, explicitly avoiding an index-select scatter into a BF16
    token buffer. Local wgrads are plain autograd through independent, full expert projections.
    """
    weights = replace(weights, router=weights.router.detach().float().requires_grad_())
    for p in weights.trainable().values():
        p.grad = None
    r = x.detach().requires_grad_()
    sh = x.detach().requires_grad_()
    if not len(x):
        return x, x, {k: torch.zeros_like(p) for k, p in weights.trainable().items()}
    ids, scores = _cpu_route(r, weights)
    leaves = [x.detach().clone().requires_grad_() for _ in range(weights.top_k)]
    grouped_x = torch.stack(leaves, 1)
    roots = grouped_x.new_empty(grouped_x.shape)
    for i, expert in enumerate(weights.experts[:-1]):
        mask = ids == i
        if mask.any():
            roots[mask] = binding.mlp(grouped_x[mask], expert)
    acc = torch.zeros_like(x, dtype=torch.float32)
    for slot in range(weights.top_k):
        acc = acc + roots[:, slot].float() * scores[:, slot:slot + 1]
    out = (acc + binding.mlp(sh, weights.experts[-1]).float()).to(x.dtype)
    out.backward(dy)
    dx = torch.zeros_like(x, dtype=torch.float32)
    for item in [*leaves, sh, r]:
        dx = dx + item.grad.float()
    params = {k: torch.zeros_like(p) if p.grad is None else p.grad.clone()
              for k, p in weights.trainable().items()}
    return out.detach(), dx.to(x.dtype), params


def _grad_rank(rank, rendezvous):
    from datetime import timedelta
    from unittest.mock import patch

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=35))
    try:
        torch.set_num_threads(1)
        ep = parallel.EpGroup.of(4, DistComm())
        binding = Bf16CheckpointProjections(None, 8, 128)
        def weights():
            return _expert_data(torch.Generator().manual_seed(341), 4)
        def equal(a, b, name):
            assert torch.equal(a.view(torch.int16), b.view(torch.int16)), (name, (a != b).sum().item())
        with patch.object(seams, "route_forward", _cpu_route_forward), patch.object(
                seams, "route_backward", _cpu_route_backward), patch.object(seams.Bf16MasterProjections, "linear", lambda self, x, w, tp=None: torch.nn.functional.linear(x, w.master)):
            for sizes, tp in [((3, 7), None), ((0, 4), None), ((3, 0), None), ((0, 0), None),
                               ((3, 4), parallel.DistTp(dist.group.WORLD)), ((0, 1), parallel.DistTp(dist.group.WORLD))]:
                reference, full = weights(), weights()
                g = torch.Generator().manual_seed(172)
                inputs = torch.randn(sum(sizes), 16, generator=g).bfloat16()
                gradients = torch.randn(sum(sizes), 16, generator=g).bfloat16()
                y, dx, global_grads = _leaf_reference(inputs, gradients, reference, binding)
                replica_grads = []
                for chunk, output_grad in zip(inputs.split(sizes), gradients.split(sizes)):
                    _, _, local_grad = _leaf_reference(chunk, output_grad, reference, binding)
                    replica_grads.append(local_grad)
                local = seams.MoeWeights(full.router, full.bias, [full.experts[i] for i in ep.local], 2, ids=ep.local)
                span = slice(None) if tp is not None else slice(sum(sizes[:rank]), sum(sizes[:rank + 1]))
                x = inputs[span].detach().requires_grad_()
                result = binding.moe(x, local, ep=ep, tp=tp)
                result.backward(gradients[span])
                equal(result, y[span], "forward")
                equal(x.grad, dx[span], "input gradient")
                from isoexec.runtimes.megatron._binding import set_expert_parallel_attributes
                from megatron.core.transformer.module import param_is_not_shared

                # The EP adjoint feeds every replica the complete router/shared
                # gradients. Megatron must see each logical gradient once in the
                # global clipping norm, including on ranks whose input is empty.
                holders = torch.nn.Module()
                logical = {}
                for i, (name, p) in enumerate(local.trainable().items()):
                    replicated = name == "gate.weight" or name.startswith("shared_experts.")
                    if replicated:
                        expected = (replica_grads[0][name].float() + replica_grads[1][name].float()).bfloat16()
                        logical[name] = expected
                    else:
                        expected = global_grads[name]
                    equal(p.grad, expected, name)
                    handle = torch.nn.Parameter(p.detach())
                    handle.grad = p.grad
                    handle.ep_replicated = replicated
                    handle.allreduce = False
                    holders.register_parameter(f"tensor{i}", handle)
                set_expert_parallel_attributes(holders, ep_rank=rank)
                local_norm = sum((p.grad.double().square().sum() for p in holders.parameters()
                                  if param_is_not_shared(p)), start=torch.tensor(0., dtype=torch.float64))
                dist.all_reduce(local_norm)
                expected_norm = sum(logical.get(name, grad).double().square().sum()
                                    for name, grad in global_grads.items())
                assert torch.equal(local_norm, expected_norm)
    finally:
        dist.destroy_process_group()


def test_trainer_owner_gradients_and_tp_restore_on_gloo(tmp_path):
    mp.spawn(_grad_rank, args=(f"file://{tmp_path / 'grad-rendezvous'}",), nprocs=2)
