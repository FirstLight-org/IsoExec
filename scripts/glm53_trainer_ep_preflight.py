"""Cluster preflight: the inter-node cost of the GLM-5.3-Flash BF16 trainer's expert-parallel traffic, IsoExec vs the
native-equivalent NCCL baseline, at the deployment's trainer shapes with synthetic tensors (no checkpoint).

Run on every node of the allocation with free GPUs, before the smoke (about a minute at 4x8):

    torchrun --nnodes=4 --nproc-per-node=8 --node-rank=$NODE_RANK --master-addr=$HEAD_IP --master-port=29643 \\
        scripts/glm53_trainer_ep_preflight.py --output $RUN_ROOT/ep-preflight.json

Per MoE layer and microbatch of ``--tokens`` tokens per DP rank (each TP rank homes its contiguous share of the rows,
``parallel.train_spans``; each row goes to its top-k experts, ``--experts`` split contiguously over EP = world):

* IsoExec: the counts exchange and the four BF16 payload all-to-alls of its EP exchange (``ep_fixed_order.DistComm``,
  uneven splits): forward dispatch and return, and the two backward directions;
* native-equivalent: four plain NCCL all-to-alls with equal splits, every rank moving the busiest rank's rows.

Per optimizer step:

* IsoExec: the ordered EP sum of the router's and the shared expert's FP32 ``main_grad`` of every MoE layer
  (``ep_step_sum.plan`` sites and ``sum_main_grads``, the trainer's finalizer path);
* native-equivalent: an NCCL all-reduce over the DP group of the native per-rank shard of the same tensors (the router
  whole, the shared expert's 1/TP shard; Megatron's distributed optimizer reduce-scatters, half of these bytes).

Prints bytes, ms and achieved GB/s (bytes this rank sends to other ranks / time), the projected per-step
communication time of each arm (``--microbatches`` x MoE layers x the forward/backward exchange, the old-logprob
forward passes, and the per-step sum) and a verdict, and writes the JSON to ``--output``. ``FABRIC`` (exit 1): the
native all_to_all at the largest microbatch is below ``--min-native-GBps``, so NCCL is not using the inter-node
fabric as configured. ``REVIEW``: IsoExec's projected per-step communication exceeds native's by more than
``--max-ratio``. ``OK`` otherwise. The exchange and the sums run alone here; in a step they overlap with nothing
either.
"""
import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
DEPLOYMENT = Path(os.environ.get("GLM53_DEPLOYMENT") or ROOT / "isoexec/models/glm5_3_flash/deploy/node4x8_gsm8k_bf16.json")


def args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--deployment", type=Path, default=DEPLOYMENT, help="trainer TP from here (EP = world)")
    ap.add_argument("--tp", type=int, default=None, help="override the deployment's trainer TP (local tests)")
    ap.add_argument("--tokens", type=int, nargs="+", default=[512, 1536],
                    help="tokens of one DP rank's microbatch (one sequence): a typical GSM8K sequence and the maximum")
    ap.add_argument("--microbatches", type=int, default=64, help="microbatches per DP rank per optimizer step")
    ap.add_argument("--logprob-passes", type=int, default=1, help="forward-only passes per step (old log probs)")
    ap.add_argument("--min-native-GBps", type=float, default=8.0,
                    help="fabric floor: the native all_to_all at the largest --tokens must reach this (exit 1 below)")
    ap.add_argument("--max-ratio", type=float, default=1.10,
                    help="IsoExec / native projected per-step communication above this is reported as REVIEW")
    ap.add_argument("--moe-layers", type=int, default=42)
    ap.add_argument("--experts", type=int, default=288)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=4096)
    ap.add_argument("--moe-intermediate", type=int, default=2048)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", type=Path, default=None)
    return ap.parse_args()


def timed(fn, warmup, iters):
    """Median ms of ``fn`` (CUDA events after a barrier), the slowest rank's median."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        dist.barrier()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    worst = torch.tensor([statistics.median(samples)], device="cuda")
    dist.all_reduce(worst, op=dist.ReduceOp.MAX)
    return float(worst)


def worst_int(value: int, device="cuda") -> int:
    t = torch.tensor([value], device=device, dtype=torch.int64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return int(t)


def equal_split_rows(rows_out: int, rows_in: int, world: int, device="cuda") -> int:
    """Rows per peer of the native-equivalent all-to-all. Equal splits must be one size on every rank (a rank's
    receive split is its peer's send split; NCCL waits forever on a mismatch), so the busiest rank's larger
    direction sets them for all: every rank moves what the slowest rank of the uneven exchange moves."""
    return -(-worst_int(max(rows_out, rows_in), device) // world)


def exchange(a, rank, world, tp, tokens):
    """One MoE layer's EP traffic for a microbatch of ``tokens`` per DP rank: IsoExec's and the baseline's."""
    from isoexec.ops.moe.ep_fixed_order import DistComm

    comm = DistComm(dist.group.WORLD)
    r = rank % tp
    home = tokens * (r + 1) // tp - tokens * r // tp
    g = torch.Generator(device="cpu").manual_seed(a.seed * 1000003 + rank * 7919 + tokens)
    experts = torch.rand(home, a.experts, generator=g).topk(a.top_k, dim=1).indices.reshape(-1)
    owner = experts // -(-a.experts // world)
    send = torch.bincount(owner, minlength=world).to(torch.int64)
    recv = comm.counts(send.cuda())
    send = send.tolist()
    rows_out, rows_in = sum(send), sum(recv)
    h = a.hidden
    x_home = torch.randn(rows_out, h, device="cuda", dtype=torch.bfloat16)
    x_owner = torch.randn(rows_in, h, device="cuda", dtype=torch.bfloat16)
    counts = torch.tensor(send, device="cuda", dtype=torch.int64)

    def iso_forward():
        comm.counts_device(counts)
        comm.a2a(x_home, send, recv)            # dispatch: home rows to the owners
        comm.a2a(x_owner, recv, send)           # return: the owners' BF16 roots home

    def iso_backward():
        comm.a2a(x_home, send, recv)            # the slots' gradients to the owners
        comm.a2a(x_owner, recv, send)           # the rows' gradients home

    # native-equivalent: the busiest rank's bytes with equal splits
    per = equal_split_rows(rows_out, rows_in, world)
    y = torch.randn(per * world, h, device="cuda", dtype=torch.bfloat16)
    y_out = torch.empty_like(y)

    def native_pass():
        dist.all_to_all_single(y_out, y)

    off_rank = (rows_out - send[rank]) + (rows_in - recv[rank])    # rows this rank sends to others, both directions
    iso_f = timed(iso_forward, a.warmup, a.iters)
    iso_b = timed(iso_backward, a.warmup, a.iters)
    nat = timed(lambda: [native_pass() for _ in range(4)], a.warmup, a.iters)
    iso_bytes = worst_int(2 * off_rank * h * 2)                        # four passes
    nat_bytes = worst_int(4 * per * (world - 1) * h * 2)
    return {"tokens": tokens, "home_rows_max": worst_int(home), "routed_rows_max": worst_int(rows_out),
            "owner_rows_max": worst_int(rows_in),
            "isoexec": {"forward_ms": iso_f, "backward_ms": iso_b, "layer_ms": iso_f + iso_b,
                        "bytes_off_rank": iso_bytes, "GBps": iso_bytes / (iso_f + iso_b) / 1e6},
            "native": {"layer_ms": nat, "forward_ms": nat / 2, "bytes_off_rank": nat_bytes,
                       "GBps": nat_bytes / nat / 1e6}}


def replicated_sums(a, rank, world, tp):
    """IsoExec's per-step ordered EP sum of every MoE layer's router + shared FP32 main_grad, and the native DP
    all-reduce of the native per-rank shard of the same tensors."""
    from isoexec.ops.collectives import ep_step_sum

    shapes = [(a.experts, a.hidden)] + [(a.moe_intermediate, a.hidden)] * 3
    module = torch.nn.Module()
    params = torch.nn.ParameterList()
    for _ in range(a.moe_layers):
        for shape in shapes:
            p = torch.nn.Parameter(torch.empty(shape, device="meta", dtype=torch.bfloat16))
            p.main_grad = torch.randn(shape, device="cuda", dtype=torch.float32) * 1e-6
            params.append(p)
    module.params = params
    ep_step_sum.register(list(params), dist.group.WORLD)
    plan = ep_step_sum.plan([module])
    assert plan.mode == ep_step_sum.PER_STEP, plan
    elements = plan.elements
    iso_ms = timed(lambda: ep_step_sum.sum_main_grads(plan.sites), 1, max(3, a.iters // 2))
    iso_bytes = 2 * elements * 4 * (world - 1) // world       # owners' columns in, the completed columns out
    for p in params:
        del p.main_grad
    del module, params
    torch.cuda.empty_cache()

    dp_groups = [dist.new_group(list(range(t, world, tp))) for t in range(tp)]
    dp_group, dp = dp_groups[rank % tp], world // tp
    native_elements = a.experts * a.hidden + 3 * a.moe_intermediate * a.hidden // tp
    grads = [torch.randn(native_elements, device="cuda", dtype=torch.float32) * 1e-6 for _ in range(a.moe_layers)]
    nat_ms = timed(lambda: [dist.all_reduce(t, group=dp_group) for t in grads], 1, max(3, a.iters // 2))
    nat_bytes = 2 * a.moe_layers * native_elements * 4 * (dp - 1) // dp     # ring all-reduce
    return {"isoexec": {"sites": len(plan.sites), "elements": elements, "ms": iso_ms, "bytes_off_rank": iso_bytes,
                        "GBps": iso_bytes / iso_ms / 1e6, "group": world},
            "native": {"elements": a.moe_layers * native_elements, "ms": nat_ms, "bytes_off_rank": nat_bytes,
                       "GBps": nat_bytes / nat_ms / 1e6, "group": dp}}


def main():
    a = args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    deployment = json.loads(a.deployment.read_text())
    tp = a.tp or deployment["trainer"]["tp"]
    if world % tp:
        raise SystemExit(f"world {world} is not a multiple of TP {tp}")
    if a.tp is None and deployment["trainer"]["ep"] != world:
        raise SystemExit(f"{a.deployment.name}: trainer EP {deployment['trainer']['ep']} != world {world} "
                         "(run on the whole allocation, or pass --tp for a local test)")
    started = time.time()
    record = {"deployment": deployment.get("name"), "world": world, "tp": tp, "dp": world // tp, "ep": world,
              "nodes": int(os.environ.get("GROUP_WORLD_SIZE", world // int(os.environ.get("LOCAL_WORLD_SIZE", world)))),
              "microbatches": a.microbatches, "moe_layers": a.moe_layers, "experts": a.experts, "top_k": a.top_k,
              "hidden": a.hidden, "exchange": [exchange(a, rank, world, tp, t) for t in a.tokens],
              "replicated_sums": replicated_sums(a, rank, world, tp)}
    sums = record["replicated_sums"]
    record["projection_s"] = [
        {"tokens": e["tokens"],
         "isoexec": {"exchange": a.microbatches * a.moe_layers * e["isoexec"]["layer_ms"] / 1e3,
                     "replicated_sum": sums["isoexec"]["ms"] / 1e3,
                     "forward_only_pass": a.microbatches * a.moe_layers * e["isoexec"]["forward_ms"] / 1e3},
         "native": {"exchange": a.microbatches * a.moe_layers * e["native"]["layer_ms"] / 1e3,
                    "replicated_sum": sums["native"]["ms"] / 1e3,
                    "forward_only_pass": a.microbatches * a.moe_layers * e["native"]["forward_ms"] / 1e3}}
        for e in record["exchange"]]
    for p in record["projection_s"]:
        for arm in ("isoexec", "native"):
            p[arm]["step"] = (p[arm]["exchange"] + a.logprob_passes * p[arm]["forward_only_pass"]
                              + p[arm]["replicated_sum"])
        p["ratio"] = p["isoexec"]["step"] / p["native"]["step"]
    largest = max(record["exchange"], key=lambda e: e["tokens"])
    fabric_ok = largest["native"]["GBps"] >= a.min_native_GBps
    ratio = max(p["ratio"] for p in record["projection_s"])
    record["verdict"] = {"fabric_ok": fabric_ok, "native_all_to_all_GBps": largest["native"]["GBps"],
                         "min_native_GBps": a.min_native_GBps, "max_ratio": ratio, "ratio_bound": a.max_ratio,
                         "result": "FABRIC" if not fabric_ok else ("REVIEW" if ratio > a.max_ratio else "OK")}
    record["elapsed_s"] = round(time.time() - started, 1)
    if rank == 0:
        print(f"[EP-PREFLIGHT] world {world} (TP {tp} / DP {world // tp} / EP {world}), {a.moe_layers} MoE layers, "
              f"{a.microbatches} microbatches per step", flush=True)
        for e in record["exchange"]:
            i, n = e["isoexec"], e["native"]
            print(f"[EP-PREFLIGHT] exchange per MoE layer, {e['tokens']} tokens/microbatch (max home rows "
                  f"{e['home_rows_max']}, routed {e['routed_rows_max']}, owner {e['owner_rows_max']}): IsoExec "
                  f"{i['bytes_off_rank'] / 2**20:.1f} MiB in {i['layer_ms']:.3f} ms (fwd {i['forward_ms']:.3f}, "
                  f"bwd {i['backward_ms']:.3f}) = {i['GBps']:.1f} GB/s; native all_to_all {n['bytes_off_rank'] / 2**20:.1f}"
                  f" MiB in {n['layer_ms']:.3f} ms = {n['GBps']:.1f} GB/s", flush=True)
        i, n = sums["isoexec"], sums["native"]
        print(f"[EP-PREFLIGHT] replicated grads per step: IsoExec ordered EP{world} sum of {i['elements'] / 1e6:.1f}M "
              f"FP32 ({i['sites']} sums) {i['bytes_off_rank'] / 1e9:.2f} GB in {i['ms']:.1f} ms = {i['GBps']:.1f} GB/s; "
              f"native DP{n['group']} all_reduce of {n['elements'] / 1e6:.1f}M FP32 {n['bytes_off_rank'] / 1e9:.2f} GB "
              f"in {n['ms']:.1f} ms = {n['GBps']:.1f} GB/s", flush=True)
        for p in record["projection_s"]:
            i, n = p["isoexec"], p["native"]
            print(f"[EP-PREFLIGHT] projected per step at {p['tokens']} tokens/microbatch: IsoExec {i['step']:.2f} s "
                  f"(F+B exchange {i['exchange']:.2f} + {a.logprob_passes} logprob pass {i['forward_only_pass']:.2f} + "
                  f"sum {i['replicated_sum']:.2f}), native {n['step']:.2f} s (F+B exchange {n['exchange']:.2f} + "
                  f"{a.logprob_passes} logprob pass {n['forward_only_pass']:.2f} + all_reduce "
                  f"{n['replicated_sum']:.2f}); IsoExec/native {p['ratio']:.3f}", flush=True)
        v = record["verdict"]
        print(f"[EP-PREFLIGHT] verdict {v['result']}: native all_to_all {v['native_all_to_all_GBps']:.1f} GB/s at "
              f"{largest['tokens']} tokens (floor {a.min_native_GBps:g}), IsoExec/native per-step communication "
              f"{v['max_ratio']:.3f} (bound {a.max_ratio:g})", flush=True)
        if a.output is not None:
            a.output.parent.mkdir(parents=True, exist_ok=True)
            a.output.write_text(json.dumps(record, indent=1) + "\n")
            print(f"[EP-PREFLIGHT] wrote {a.output} ({record['elapsed_s']} s)", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    if not record["verdict"]["fabric_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
