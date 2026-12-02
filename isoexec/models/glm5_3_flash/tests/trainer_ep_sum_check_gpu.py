"""The per-step EP sum of the replicated gradients (``ops/collectives/ep_step_sum``) on the real Megatron trainer
binding of the BF16 GLM-5.3-Flash slice, TP1 / EP = DP = world (torchrun; not collected by pytest):

    ISOEXEC_GLM53_SLICE=<BF16 slice> torchrun --standalone --nproc-per-node 2 \\
        -m isoexec.models.glm5_3_flash.tests.trainer_ep_sum_check_gpu

1. ``factory.build_model`` + ``wrap_ddp_and_optimizer`` with the 4x8 recipe's DDP settings (FP32 main gradients,
   distributed optimizer, no overlapped reduction) under ``ISOEXEC_EP_GRAD_SUM_REQUIRE=per_step``: the build resolves
   ``per_step`` and defers exactly the router and the shared expert of every MoE layer. The routed experts are frozen
   (``ISOEXEC_GLM53_FREEZE_ROUTED_EXPERTS=1`` unless set) to fit the Adam state; the replicated tensors train.
2. One optimizer step's microbatches per rank (distinct packed sequences on each rank, the same microbatch count
   everywhere), then the installed finalizer: the deferred tensors' ``main_grad`` are the same bits on every rank,
   and a repeat of the step reproduces them bit for bit.
3. The same step with the deferral lifted (each backward sums, ``per_microbatch``): every rank again agrees, and the
   per-step values are within BF16 rounding of the per-microbatch ones.
4. ``optimizer.step`` after the per-step sums: the updated replicated parameters are the same bits on every rank.
5. Magnitude: with ``ISOEXEC_EP_SUM_CHECK_REFERENCE=<file>`` written by a reference run
   (``ISOEXEC_EP_SUM_CHECK_ARM=reference``: the same ranks, data and checkpoint at EP 1 / DP = world, where the router
   and the shared expert are ordinary data-parallel tensors, nothing EP-replicated, Megatron's own reduction), the
   per-step ``main_grad`` equals the reference: the shared expert's to FP32 rounding (the same BF16 partials; a
   two-term sum and a power-of-two scale), the router's within BF16 rounding (EP 1 rounds each microbatch's router
   partial to BF16, the per-step sum accumulates it in FP32), and every tensor's norm ratio is 1 to 1e-3, so an
   EP-fold or DP-fold scaling error fails.
"""
import json
import os
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist

MODEL = os.environ["ISOEXEC_GLM53_SLICE"]


def _bits(t):
    return t.contiguous().reshape(-1).view(torch.int32 if t.dtype == torch.float32 else torch.int16)


def _deployment(world: int, ep: int) -> str:
    """A TP1 / DP = world / EP ``ep`` trainer declaration of the BF16 slice (rank 0 writes it, every rank reads it)."""
    from isoexec.models.glm5_3_flash import config as gcfg

    base = json.loads((Path(gcfg.__file__).parent / "deploy" / "rollout_1x4_bf16.json").read_text())
    base.update(name=f"glm53-ep-sum-check-{world}-ep{ep}", gpus_per_node=world, trainer_max_tokens=1024)
    base["engine"].update(tp=world, ep=world)
    base["trainer"].update(tp=1, dp=world, ep=ep)
    path = Path(tempfile.gettempdir()) / f"glm53-ep-sum-check-{world}-ep{ep}-{os.environ.get('MASTER_PORT', '0')}.json"
    if dist.get_rank() == 0:
        path.write_text(json.dumps(base))
    dist.barrier()
    return str(path)


def _same_on_every_rank(tensors: dict, what: str) -> int:
    bad = 0
    for name, t in tensors.items():
        parts = [torch.empty_like(t) for _ in range(dist.get_world_size())]
        dist.all_gather(parts, t.contiguous())
        differ = sum(int((_bits(p) != _bits(parts[0])).sum()) for p in parts[1:])
        if differ:
            print(f"[EP-SUM-CHECK] rank {dist.get_rank()}: {what} {name}: {differ} values differ between ranks",
                  flush=True)
        bad += differ
    return bad


def _replicated(name: str) -> bool:
    """The router and the shared expert of a MoE layer (EP-replicated at EP > 1, data-parallel at EP 1)."""
    return ".mlp.gate." in name or ".mlp.shared_experts." in name


def main():
    reference_arm = os.environ.get("ISOEXEC_EP_SUM_CHECK_ARM", "ep") == "reference"
    os.environ.setdefault("ISOEXEC_GLM53_FREEZE_ROUTED_EXPERTS", "1")
    if reference_arm:
        os.environ.pop("ISOEXEC_EP_GRAD_SUM_REQUIRE", None)
    else:
        os.environ.setdefault("ISOEXEC_EP_GRAD_SUM_REQUIRE", "per_step")
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    ep = 1 if reference_arm else world
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    os.environ["ISOEXEC_GLM53_DEPLOYMENT"] = _deployment(world, ep)
    import megatron.core.parallel_state as mpu
    from megatron.core.distributed import DistributedDataParallelConfig, finalize_model_grads
    from megatron.core.optimizer import OptimizerConfig
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.process_groups_config import ProcessGroupCollection

    from isoexec.compiler.source import ModelSource
    from isoexec.ops.collectives import ep_step_sum
    from isoexec.runtimes.megatron.factory import build_model, wrap_ddp_and_optimizer
    from isoexec.runtimes.trainer_installs import install_trainer_process

    mpu.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1,
                                  expert_model_parallel_size=ep)
    source = ModelSource("isoexec.models.glm5_3_flash")
    raw = json.loads(Path(MODEL, "config.json").read_text())
    assert not raw.get("quantization_config"), "the per-step EP sum is the BF16 checkpoint's trainer"
    install_trainer_process(MODEL, source=source, raw_config=raw, deterministic_attention_backward=True)
    groups = ProcessGroupCollection.use_mpu_process_groups()
    model = build_model(source, raw, checkpoint_path=MODEL, training=True, max_tokens=1024, pg_collection=groups,
                        transformer_config_kwargs={"tensor_model_parallel_size": 1, "pipeline_model_parallel_size": 1,
                                                   "context_parallel_size": 1, "expert_model_parallel_size": ep,
                                                   "expert_tensor_parallel_size": 1, "sequence_parallel": False,
                                                   "deterministic_mode": True, "recompute_granularity": None,
                                                   "recompute_method": None, "recompute_num_layers": None})
    # the reference all-reduces (no distributed optimizer) so every rank's main_grad holds the whole reduced gradient
    distributed = not reference_arm
    ddp, optimizer = wrap_ddp_and_optimizer(
        model, ddp_config=DistributedDataParallelConfig(use_distributed_optimizer=distributed, grad_reduce_in_fp32=True,
                                                        overlap_grad_reduce=False),
        optimizer_config=OptimizerConfig(optimizer="adam", lr=1e-5, weight_decay=0.0, bf16=True, clip_grad=1.0,
                                         params_dtype=torch.bfloat16, use_distributed_optimizer=distributed))
    from collections import Counter

    marks = Counter(k for p in model.parameters() for k in vars(p) if k in (
        "allreduce", "ep_replicated", "shared", "sequence_parallel", ep_step_sum.GROUP_ATTR, ep_step_sum.DEFERRED_ATTR))
    print(f"[EP-SUM-CHECK] rank {rank}: EP {ep}; parameter marks after the build {dict(marks)}", flush=True)
    deferred = {n: p for n, p in model.named_parameters() if ep_step_sum.deferred(p)}
    registered = {n for n, p in model.named_parameters() if getattr(p, ep_step_sum.GROUP_ATTR, None) is not None
                  and p.requires_grad}
    moe_layers = sorted({n.split(".mlp.")[0] for n in registered})
    print(f"[EP-SUM-CHECK] rank {rank}: deferred {len(deferred)} tensors of {len(moe_layers)} MoE layers: "
          f"{sorted(deferred)[:4]}", flush=True)
    ok_plan = bool(deferred) and set(deferred) == registered and all(
        n.endswith(("gate.weight", "gate_proj.weight", "up_proj.weight", "down_proj.weight")) for n in deferred)

    vocab = raw.get("text_config", raw)["vocab_size"]
    g = torch.Generator().manual_seed(1000 + rank)
    batches = []
    for lengths in ([150 + 13 * rank, 37], [260 - 17 * rank], [5, 90 + 31 * rank, 11]):
        t = sum(lengths)
        ids = torch.randint(0, vocab, (1, t), generator=g).cuda()
        targets = torch.randint(0, vocab, (t,), generator=g).cuda()
        cu = torch.tensor([0] + lengths).cumsum(0).to(torch.int32).cuda()
        packed = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, cu_seqlens_q_padded=cu,
                                 cu_seqlens_kv_padded=cu, max_seqlen_q=max(lengths), max_seqlen_kv=max(lengths))
        batches.append((ids, targets, packed))
    installed = model.config.finalize_model_grads_func
    plain = lambda models: finalize_model_grads(models, None, pg_collection=groups)   # noqa: E731
    if reference_arm:
        return _reference(model, ddp, optimizer, batches, installed, deferred, rank, world)

    def step(finalize):
        return _step(ddp, optimizer, batches, finalize, deferred)

    first = step(installed)
    again = step(installed)
    replicas = _same_on_every_rank(first, "per_step main_grad")
    repeat = sum(int((_bits(first[n]) != _bits(again[n])).sum()) for n in first)
    # the same step with every backward summing (the deferral lifted; Megatron's own finalizer)
    for p in deferred.values():
        setattr(p, ep_step_sum.DEFERRED_ATTR, False)
    micro = step(plain)
    micro_replicas = _same_on_every_rank(micro, "per_microbatch main_grad")
    worst = max(float((first[n] - micro[n]).abs().max() / micro[n].abs().max().clamp_min(1e-30)) for n in first)
    nonzero = all(bool(first[n].abs().max() > 0) for n in first)
    for p in deferred.values():
        setattr(p, ep_step_sum.DEFERRED_ATTR, True)
    step(installed)
    stepped, grad_norm, _ = optimizer.step()
    from isoexec.runtimes.megatron.optimizer import finish_native_optimizer_step

    finish_native_optimizer_step([ddp])
    updated = _same_on_every_rank({n: p.detach() for n, p in deferred.items()}, "updated parameter")
    magnitude = _against_reference(first, rank)
    norms = [torch.zeros(1, dtype=torch.float64, device="cuda") for _ in range(world)]
    dist.all_gather(norms, torch.tensor([float(grad_norm)], dtype=torch.float64, device="cuda"))
    same_norm = all(torch.equal(n, norms[0]) for n in norms)
    print(f"[EP-SUM-CHECK] rank {rank}: plan ok {ok_plan}; per_step replicas differ {replicas}, repeat differs "
          f"{repeat}; per_microbatch replicas differ {micro_replicas}; per_step vs per_microbatch max rel "
          f"{worst:.3g}; non-zero {nonzero}; optimizer step {bool(stepped)} grad_norm {float(grad_norm):.6g} "
          f"(same on every rank {same_norm}); updated replicated parameters differ {updated}", flush=True)
    passed = (ok_plan and replicas == 0 and repeat == 0 and micro_replicas == 0 and worst < 2e-2 and nonzero
              and bool(stepped) and same_norm and updated == 0 and magnitude)
    flags = torch.tensor([int(passed)], device="cuda")
    dist.all_reduce(flags, op=dist.ReduceOp.MIN)
    if rank == 0:
        print("[EP-SUM-CHECK] " + ("PASS" if int(flags) else "FAIL"), flush=True)
    dist.barrier()
    dist.destroy_process_group()
    sys.exit(0 if int(flags) else 1)


def _step(ddp, optimizer, batches, finalize, params: dict) -> dict:
    """One optimizer step's microbatches (DDP syncs on the last), the finalizer, and ``params``' ``main_grad``."""
    ddp.zero_grad_buffer()
    optimizer.zero_grad()
    for i, (ids, targets, packed) in enumerate(batches):
        with ddp.no_sync() if i < len(batches) - 1 else nullcontext():
            logits = ddp(ids, None, None, packed_seq_params=packed)
            logits = logits[0] if isinstance(logits, tuple) else logits
            loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets)
            loss.backward()
    finalize([ddp])
    torch.cuda.synchronize()
    return {n: p.main_grad.detach().clone() for n, p in params.items()}


def _reference(model, ddp, optimizer, batches, installed, deferred, rank, world):
    """EP 1: nothing is EP-replicated or deferred; the router's and the shared expert's ``main_grad`` after
    Megatron's own data-parallel reduction, saved by rank 0 for the EP run to compare with."""
    params = {n: p for n, p in model.named_parameters() if _replicated(n) and p.requires_grad}
    grads = _step(ddp, optimizer, batches, installed, params)
    agree = _same_on_every_rank(grads, "reference main_grad")
    ok = not deferred and len(params) >= 4 and agree == 0 and all(bool(g.abs().max() > 0) for g in grads.values())
    out = os.environ["ISOEXEC_EP_SUM_CHECK_REFERENCE"]
    if rank == 0:
        torch.save({n: g.cpu() for n, g in grads.items()}, out)
    print(f"[EP-SUM-CHECK] rank {rank}: reference EP 1 / DP {world}: {len(params)} router and shared-expert tensors, "
          f"deferred {len(deferred)}, ranks differ {agree}; saved to {out}", flush=True)
    flags = torch.tensor([int(ok)], device="cuda")
    dist.all_reduce(flags, op=dist.ReduceOp.MIN)
    if rank == 0:
        print("[EP-SUM-CHECK] REFERENCE " + ("PASS" if int(flags) else "FAIL"), flush=True)
    dist.barrier()
    dist.destroy_process_group()
    sys.exit(0 if int(flags) else 1)


def _against_reference(per_step: dict, rank: int) -> bool:
    """The per-step ``main_grad`` against the EP 1 reference (module docstring, item 5). Missing reference: fail."""
    path = os.environ.get("ISOEXEC_EP_SUM_CHECK_REFERENCE")
    if not path or not Path(path).exists():
        print(f"[EP-SUM-CHECK] rank {rank}: no reference gradients ({path}); magnitude unchecked: FAIL", flush=True)
        return False
    reference = torch.load(path)
    if set(reference) != set(per_step):
        print(f"[EP-SUM-CHECK] rank {rank}: reference names differ: {sorted(set(reference) ^ set(per_step))[:4]}",
              flush=True)
        return False
    ok = True
    for name in sorted(per_step):
        got, ref = per_step[name].float(), reference[name].to(per_step[name].device).float()
        ratio = float(got.norm() / ref.norm())
        rel = float((got - ref).abs().max() / ref.abs().max())
        same = int((_bits(per_step[name]) != _bits(reference[name].to(per_step[name].device))).sum())
        bound = 1e-2 if name.endswith("mlp.gate.weight") else 1e-6
        good = abs(ratio - 1) < 1e-3 and rel <= bound
        ok &= good
        if rank == 0:
            print(f"[EP-SUM-CHECK] magnitude {name}: norm ratio {ratio:.7f}, max |diff|/max|ref| {rel:.3g} "
                  f"(bound {bound:g}), values differing from the reference {same}/{got.numel()}"
                  f"{'' if good else ' FAIL'}", flush=True)
    return ok


if __name__ == "__main__":
    main()
