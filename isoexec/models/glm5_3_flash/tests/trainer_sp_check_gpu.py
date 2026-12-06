"""Sequence parallelism of the Megatron trainer of the BF16 GLM-5.3-Flash slice against the same trainer at the same
TP without it (torchrun; not collected by pytest). TP = EP = world, DP 1, every tensor trained:

    export ISOEXEC_GLM53_SLICE=<BF16 slice> ISOEXEC_SP_CHECK_DIR=<new directory>
    torchrun --standalone --nproc-per-node 4 -m isoexec.models.glm5_3_flash.tests.trainer_sp_check_gpu --arm tp
    torchrun --standalone --nproc-per-node 4 -m isoexec.models.glm5_3_flash.tests.trainer_sp_check_gpu --arm sp

Both arms run the same microbatches (packed sequences, each padded to a multiple of TP as SkyRL packs): a no-grad
forward of each, then one optimizer step -- the forward / backward of every microbatch, the installed finalizer (the
per-step EP sum, then Megatron's, which under SP sums the ``sequence_parallel`` Parameters over TP) -- run twice, and
``optimizer.step``. The ``tp`` arm writes, per rank, the log-probs and every parameter's ``main_grad`` (fold64 digests;
in full for the tensors SP marks). The ``sp`` arm checks:

1. SP marks exactly the row-wise tensors: every layer's mHC mixers and two norms, and the final norm.
2. The log-probs of the no-grad and of the training forward: bit for bit the ``tp`` arm's.
3. ``main_grad`` after the finalizer: every unmarked tensor's bit for bit the ``tp`` arm's; every marked tensor's the
   same bits on every TP rank, repeated bit for bit by the second identical pass, and the ``tp`` arm's up to the order
   of its row sum.
4. After the optimizer step every replicated parameter is the same bits on all its holders (``replicas``).

Each arm prints the step's forward + backward + finalize time (the first and the second pass) and its memory: allocated
before the step, the peak of forward + backward + finalize, and the peak with the optimizer step (report only).
"""
import argparse
import json
import os
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist

MODEL = os.environ["ISOEXEC_GLM53_SLICE"]
OUT = Path(os.environ["ISOEXEC_SP_CHECK_DIR"])
LENGTHS = ([152, 40], [260], [12, 96, 28, 8])          # multiples of 4: the SP chunks are equal at TP 2 and 4


def _bits(t):
    return t.contiguous().reshape(-1).view(torch.int32 if t.dtype == torch.float32 else torch.int16)


def _deployment(world: int, sp: bool) -> str:
    from isoexec.models.glm5_3_flash import config as gcfg

    base = json.loads((Path(gcfg.__file__).parent / "deploy" / "rollout_1x4_bf16.json").read_text())
    base.update(name=f"glm53-sp-check-{world}", gpus_per_node=world, trainer_max_tokens=1024)
    base["engine"].update(tp=world, ep=world)
    base["trainer"].update(tp=world, dp=1, ep=world, sequence_parallel=sp)
    path = Path(tempfile.gettempdir()) / f"glm53-sp-check-{world}-{int(sp)}-{os.environ.get('MASTER_PORT', '0')}.json"
    if dist.get_rank() == 0:
        path.write_text(json.dumps(base))
    dist.barrier()
    return str(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=("tp", "sp"), required=True)
    args = ap.parse_args()
    sp = args.arm == "sp"
    os.environ.setdefault("ISOEXEC_GLM53_FREEZE_ROUTED_EXPERTS", "0")
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    os.environ["ISOEXEC_GLM53_DEPLOYMENT"] = _deployment(world, sp)
    import megatron.core.parallel_state as mpu
    from megatron.core.distributed import DistributedDataParallelConfig
    from megatron.core.optimizer import OptimizerConfig
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.process_groups_config import ProcessGroupCollection

    from isoexec.compiler.source import ModelSource
    from isoexec.nn import LMHead
    from isoexec.runtimes.megatron.factory import build_model, wrap_ddp_and_optimizer
    from isoexec.runtimes.megatron.optimizer import finish_native_optimizer_step
    from isoexec.runtimes.megatron.replicas import check_replicas, tensor_digest
    from isoexec.runtimes.trainer_installs import install_trainer_process

    mpu.initialize_model_parallel(tensor_model_parallel_size=world, pipeline_model_parallel_size=1,
                                  expert_model_parallel_size=world, expert_tensor_parallel_size=1)
    source = ModelSource("isoexec.models.glm5_3_flash")
    raw = json.loads(Path(MODEL, "config.json").read_text())
    assert not raw.get("quantization_config"), "sequence parallelism is the BF16 checkpoint's trainer"
    install_trainer_process(MODEL, source=source, raw_config=raw, deterministic_attention_backward=True)
    groups = ProcessGroupCollection.use_mpu_process_groups()
    model = build_model(source, raw, checkpoint_path=MODEL, training=True, max_tokens=1024, pg_collection=groups,
                        transformer_config_kwargs={"tensor_model_parallel_size": world, "pipeline_model_parallel_size": 1,
                                                   "context_parallel_size": 1, "expert_model_parallel_size": world,
                                                   "expert_tensor_parallel_size": 1, "sequence_parallel": sp,
                                                   "deterministic_mode": True, "recompute_granularity": None,
                                                   "recompute_method": None, "recompute_num_layers": None})
    ddp, optimizer = wrap_ddp_and_optimizer(
        model, ddp_config=DistributedDataParallelConfig(use_distributed_optimizer=True, grad_reduce_in_fp32=True,
                                                        overlap_grad_reduce=False),
        optimizer_config=OptimizerConfig(optimizer="adam", lr=1e-5, weight_decay=0.0, bf16=True, clip_grad=1.0,
                                         params_dtype=torch.bfloat16, use_distributed_optimizer=True))
    head = next(m for m in model.modules() if isinstance(m, LMHead))
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    marked = sorted(n for n, p in params.items() if getattr(p, "sequence_parallel", False))
    row_wise = _row_wise(model)

    vocab = raw.get("text_config", raw)["vocab_size"]
    g = torch.Generator().manual_seed(2026)
    batches = []
    for lengths in LENGTHS:
        t = sum(lengths)
        ids = torch.randint(0, vocab, (1, t), generator=g).cuda()
        targets = torch.randint(0, vocab, (t,), generator=g).cuda()
        cu = torch.tensor([0] + lengths).cumsum(0).to(torch.int32).cuda()
        packed = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, cu_seqlens_q_padded=cu,
                                 cu_seqlens_kv_padded=cu, max_seqlen_q=max(lengths), max_seqlen_kv=max(lengths))
        batches.append((ids, targets, packed))

    def forward(ids, targets, packed):
        logits = ddp(ids, None, None, packed_seq_params=packed)
        logits = logits[0] if isinstance(logits, tuple) else logits
        return head.log_probs(logits.reshape(-1, logits.shape[-1]), targets)

    with torch.no_grad():
        no_grad = [forward(*b) for b in batches]

    def step():
        ddp.zero_grad_buffer()
        optimizer.zero_grad()
        torch.cuda.synchronize()
        dist.barrier()
        start = time.perf_counter()
        lps = []
        for i, (ids, targets, packed) in enumerate(batches):
            with ddp.no_sync() if i < len(batches) - 1 else nullcontext():
                lp = forward(ids, targets, packed)
                (-lp.mean()).backward()
                lps.append(lp.detach())
        model.config.finalize_model_grads_func([ddp])
        torch.cuda.synchronize()
        return lps, time.perf_counter() - start

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    static = torch.cuda.memory_allocated() / 2 ** 30
    trained, first_s = step()
    step_peak = torch.cuda.max_memory_allocated() / 2 ** 30
    grads = {n: p.main_grad.detach().clone() for n, p in params.items() if n in row_wise}
    digests = {n: tensor_digest(p.main_grad) for n, p in params.items()}
    again, second_s = step()
    repeat_marked = sum(int((_bits(p.main_grad) != _bits(grads[n])).sum()) for n, p in params.items() if n in grads)
    repeat_all = sum(tensor_digest(p.main_grad) != digests[n] for n, p in params.items())
    stepped, grad_norm, _ = optimizer.step()
    finish_native_optimizer_step([ddp])
    verdict = check_replicas(model, label=f"{args.arm} arm after the step", raise_on_mismatch=False)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30  # with the optimizer step's state
    print(f"[SP-CHECK] rank {rank} arm {args.arm}: marked {len(marked)} tensors; step fwd+bwd+finalize {first_s:.3f} s "
          f"/ {second_s:.3f} s; allocated {static:.2f} GiB before the step, peak {step_peak:.2f} GiB in fwd+bwd+finalize, "
          f"{peak:.2f} GiB with the optimizer step; repeat differs {repeat_all} digests "
          f"({repeat_marked} marked words); optimizer step {bool(stepped)} grad_norm {float(grad_norm):.8g}; "
          f"replicas equal {verdict['equal']} ({len(verdict.get('mismatches', []))} differ)", flush=True)
    mine = OUT / f"{args.arm}-rank{rank}.pt"
    torch.save({"no_grad": [t.cpu() for t in no_grad], "trained": [t.cpu() for t in trained],
                "again": [t.cpu() for t in again], "digests": digests, "marked": marked,
                "grads": {n: t.cpu() for n, t in grads.items()}, "grad_norm": float(grad_norm),
                "first_s": first_s, "second_s": second_s, "static_gib": static, "step_peak_gib": step_peak,
                "peak_gib": peak}, mine)
    # the training forward is the no-grad forward's bits, and the second pass repeats the first
    ok = bool(stepped) and verdict["equal"] and repeat_all == 0 and all(
        torch.equal(_bits(a), _bits(b)) and torch.equal(_bits(a), _bits(c)) for a, b, c in zip(trained, again, no_grad))
    if sp:
        ok &= _against_tp(rank, world, marked, row_wise, no_grad, trained, digests, grads)
    else:
        ok &= not marked
    flags = torch.tensor([int(ok)], device="cuda")
    dist.all_reduce(flags, op=dist.ReduceOp.MIN)
    if rank == 0:
        print(f"[SP-CHECK] {args.arm} " + ("PASS" if int(flags) else "FAIL"), flush=True)
    dist.barrier()
    dist.destroy_process_group()
    sys.exit(0 if int(flags) else 1)


def _row_wise(model) -> list:
    """The trained tensors a token's own row reads: each GLM layer's mHC mixers and two norms, the final norm."""
    from isoexec.models.glm5_3_flash.runtime import GlmFinal, GlmLayer

    names = []
    for prefix, module in model.named_modules():
        if isinstance(module, GlmLayer):
            names += [f"{prefix}.{n}" for n in GlmLayer.SEQUENCE_PARTIAL]
        elif isinstance(module, GlmFinal):
            names += [f"{prefix}.{n}" for n, _ in module.named_parameters()]
    return sorted(names)


def _against_tp(rank, world, marked, row_wise, no_grad, trained, digests, grads) -> bool:
    ref = torch.load(OUT / f"tp-rank{rank}.pt")
    marks = marked == row_wise and len(marked) > 0
    d_no_grad = sum(int((_bits(a.cpu()) != _bits(b)).sum()) for a, b in zip(no_grad, ref["no_grad"]))
    d_trained = sum(int((_bits(a.cpu()) != _bits(b)).sum()) for a, b in zip(trained, ref["trained"]))
    differ = sorted(n for n in digests if n not in marked and digests[n] != ref["digests"].get(n))
    missing = sorted(set(digests) ^ set(ref["digests"]))
    across, worst, equal = 0, 0.0, 0
    for name in marked:
        local = grads[name].cuda()
        parts = [torch.empty_like(local) for _ in range(world)]
        dist.all_gather(parts, local)
        across += sum(int((_bits(p) != _bits(parts[0])).sum()) for p in parts[1:])
        a, b = grads[name].cpu(), ref["grads"][name]
        worst = max(worst, float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-30)))
        equal += int(torch.equal(_bits(a), _bits(b)))
    print(f"[SP-CHECK] rank {rank}: marks are the row-wise tensors {marks} ({len(marked)}); log-probs differing from "
          f"tp: no-grad {d_no_grad}, training {d_trained}; unmarked main_grad digests differing {len(differ)} "
          f"{differ[:4]}; names missing {missing[:4]}; marked main_grad words differing across TP ranks {across}; "
          f"marked vs tp: max rel {worst:.3g}, {equal} of {len(marked)} bitwise equal", flush=True)
    return (marks and d_no_grad == 0 and d_trained == 0 and not differ and not missing and across == 0
            and worst < 1e-2)


if __name__ == "__main__":
    main()
