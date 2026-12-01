"""Measure the GLM BF16 trainer's communication primitives on real torch.distributed groups.

Use torchrun with --backend nccl across allocated nodes. --local-ranks N uses N CPU processes and
Gloo sockets on one host. Every result reports its hosts, devices, input geometry and timed scope.
"""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import statistics
import tempfile
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from isoexec.models.glm5_3_flash.parallel import DistTp, leaf_tree
from isoexec.ops.collectives import node_local
from isoexec.ops.collectives.ordered_sum import ordered_sum, sum_partials
from isoexec.ops.moe import ep_fixed_order as epf
from isoexec.ops.moe.glm_checkpoint_sm100.ep import contiguous_map


def measured(function, args, device):
    samples = []
    for i in range(args.rounds + 1):
        if device.type == "cuda":
            torch.cuda.synchronize()
        dist.barrier()
        start = time.perf_counter_ns()
        result = function()
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = (time.perf_counter_ns() - start) / 1000
        del result
        slowest = torch.tensor(elapsed, dtype=torch.float64, device=device)
        dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
        if i:
            samples.append(slowest.item())
    return {"max_rank_us_per_round": samples, "median_us": statistics.median(samples)}


def raw_exchange(rows, send, recv):
    out = rows.new_empty((sum(recv), *rows.shape[1:]))
    dist.all_to_all_single(out, rows.contiguous(), recv, send)
    return out


def expert_exchange(args, device, tokens, comm, skew):
    # Rank zero can have no home rows. The other ranks own different numbers of token rows.
    local_t = tokens if comm.size == 1 else (0 if comm.rank == 0 else max(1, tokens - comm.rank % 3))
    emap = contiguous_map(288, comm.size)
    slot = torch.arange(8, device=device)
    t = torch.arange(local_t, device=device)
    expert = ((t[:, None] + 11 * comm.rank) * 37 + slot * 29) % emap.E
    if skew:
        expert = torch.where((t % 4 < 3)[:, None], slot[None, :], expert)
    ids = expert.sort(dim=1).values
    owner, local = emap.tables(comm.rank, device)
    x = ((t[:, None] * 17 + 3 * comm.rank + torch.arange(args.width, device=device)) % 59).bfloat16()
    layout = epf._plan_routes(ids, owner, comm)
    local_ids = local[ids.flatten()]
    split_rows = [None] * comm.size
    dist.all_gather_object(split_rows, (local_t, sum(layout.recv)))
    def roundtrip():
        plan = epf._plan_routes(ids, owner, comm)
        rows, lids = epf.dispatch_all(plan, comm, x, local_ids)
        held = torch.tensor(emap.local_experts(comm.rank), device=device)
        # An exact address marker makes a wrong origin, expert or returned slot observable.
        roots = rows.float() + held.index_select(0, lids)[:, None]
        return epf.collect(plan, comm, roots).reshape(local_t, 8, args.width)
    result = roundtrip()
    oracle = x.float()[:, None, :] + ids[:, :, None]
    assert torch.equal(result.view(torch.int32), oracle.view(torch.int32))
    # Match the payload and split vectors of the communication-only substep on both arms.
    # Return FP32 expert roots. Row packing and the count exchange are covered separately above.
    packed = x.index_select(0, layout.order // 8)
    eids = local_ids.index_select(0, layout.order)
    got = raw_exchange(packed, layout.send, layout.recv).float()
    def wires(exchange):
        exchange(packed, layout.send, layout.recv)
        exchange(eids, layout.send, layout.recv)
        return exchange(got, layout.recv, layout.send)
    return dict(kernel="expert_route_exchange", tokens_per_rank_max=tokens, hidden=args.width, skew=skew,
                home_rows_by_rank=[a for a, _ in split_rows], owner_routes_by_rank=[b for _, b in split_rows],
                bitwise_owner_and_slot_oracle=True,
                complete_plan_pack_collect_with_address_marker=measured(roundtrip, args, device),
                isoexec_distcomm_prepacked_three_exchanges=measured(lambda: wires(comm.a2a), args, device),
                torch_distributed_prepacked_three_exchanges=measured(lambda: wires(raw_exchange), args, device))


def check_reductions(args, device, tp_group, world):
    tp = DistTp(tp_group)
    size = args.grad_elements
    vector = torch.arange(size, device=device, dtype=torch.int32).float() % 31 - 15
    # Cancellation makes the fixed-rank chain distinguishable from generic SUM on larger groups.
    mul = [2**24, 1, -(2**24), -1]
    partial = vector * mul[dist.get_rank() % 4]
    def native(x, group=None):
        out = x.clone()
        dist.all_reduce(out, group=group)
        return out
    def reference_rank_sum():
        parts = [torch.empty_like(partial) for _ in range(world)]
        dist.all_gather(parts, partial)
        return sum_partials(parts)
    def former_chunked():
        out = torch.empty_like(partial)
        for i in range(0, size, 262144):
            local = partial[i:i + 262144]
            parts = [torch.empty_like(local) for _ in range(world)]
            dist.all_gather(parts, local)
            out[i:i + local.numel()].copy_(sum_partials(parts))
        return out
    exact = reference_rank_sum()
    assert torch.equal(former_chunked().view(torch.int32), exact.view(torch.int32))
    assert torch.equal(ordered_sum(partial).view(torch.int32), exact.view(torch.int32))
    n_diff = torch.count_nonzero(native(partial).view(torch.int32) != exact.view(torch.int32)).item()
    yield dict(kernel="replicated_gradient", ranks=world, fp32_elements=size, bitwise_rank_chain=True,
               native_different_fp32=n_diff,
               owner_rank_chain=measured(lambda: ordered_sum(partial), args, device),
               prior_chunked_rank_chain=measured(former_chunked, args, device),
               native_sum=measured(lambda: native(partial), args, device))
    for tokens in args.tokens:
        part = ((torch.arange(tokens * args.width, device=device, dtype=torch.int32).reshape(tokens, args.width)
                 % 31).float() - 15) * mul[tp.rank % 4]
        peers = tp.gather(part)
        while len(peers) > 1:
            peers = [a + b for a, b in zip(peers[::2], peers[1::2])]
        expected = peers[0].bfloat16()
        def tree():
            if device.type == "cuda":
                return leaf_tree(part, tp)
            # The production leaf-tree kernel is CUDA. Here the real transport carries the same
            # FP32 subtrees and CPU arithmetic realizes the specified adjacent-pair tree.
            ranks = tp.gather(part)
            while len(ranks) > 1:
                ranks = [a + b for a, b in zip(ranks[::2], ranks[1::2])]
            return ranks[0].bfloat16()
        def default():
            return native(part, tp_group).bfloat16()
        assert torch.equal(tree().view(torch.int16), expected.view(torch.int16))
        mismatches = torch.count_nonzero(default().view(torch.int16) != expected.view(torch.int16)).item()
        yield dict(kernel="kda_o_proj_tp_root", ranks=tp.size, tokens=tokens, hidden=args.width,
                   input="complete FP32 rank subtrees", output="BF16", bitwise_adjacent_tree=True,
                   combine_impl="KDA CUDA leaf tree" if device.type == "cuda" else "CPU arithmetic reference",
                   native_different_bf16=mismatches, isoexec_root_gather_tree=measured(tree, args, device),
                   native_sum_then_bf16=measured(default, args, device))


def worker(rank, args, rendezvous=None):
    nccl = args.backend == "nccl"
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"])) if nccl else torch.device("cpu")
    torch.set_num_threads(1)
    if nccl:
        torch.cuda.set_device(device)
    kwargs = dict(init_method=rendezvous, rank=rank, world_size=args.local_ranks) if rendezvous else {}
    dist.init_process_group(args.backend, timeout=timedelta(seconds=180), **kwargs)
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        size = min(args.tp, world)
        if world % size or size & (size - 1):
            raise ValueError("TP must be a power of two dividing the world")
        hosts = [None] * world
        dist.all_gather_object(hosts, socket.gethostname())
        devices = [None] * world
        identity = node_local.device_identity(device) if nccl else (None, None)
        dist.all_gather_object(devices, {"rank": rank, "host": node_local.host_identity(),
                                         "gpu_uuid": identity[0], "cuda_ordinal": identity[1]})
        group = None
        for first in range(0, world, size):
            new = dist.new_group(list(range(first, first + size)))
            if first <= rank < first + size:
                group = new
        rows = list(check_reductions(args, device, group, world))
        comm = epf.DistComm()
        for tokens in args.tokens:
            for skew in (False, True):
                rows.append(expert_exchange(args, device, tokens, comm, skew))
        if rank == 0:
            record = dict(backend=args.backend, device=str(device), torch_version=str(torch.__version__),
                          ranks=world, tp=size, ep=world, hosts=hosts, node_count=len(set(hosts)), rank_devices=devices,
                          rounds=args.rounds, rows=rows)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(record, indent=2) + "\n")
            print(args.output, flush=True)
    finally:
        dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=("nccl", "gloo"), required=True)
    ap.add_argument("--local-ranks", type=int, help="fork local CPU/Gloo ranks, no torchrun required")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--tokens", type=int, nargs="+", default=[1, 32, 128])
    ap.add_argument("--width", type=int, default=4096)
    ap.add_argument("--grad-elements", type=int, default=1048576)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if min(args.tp, args.width, args.grad_elements, args.rounds, *args.tokens) < 1:
        ap.error("dimensions and rounds must be positive")
    if args.local_ranks is None:
        worker(None, args)
        return
    if args.backend != "gloo" or args.local_ranks < 1:
        ap.error("local mode needs a positive number of Gloo ranks")
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        mp.start_processes(worker, args=(args, (Path(tmp) / "group").as_uri()), nprocs=args.local_ranks,
                           join=True, start_method="fork")


if __name__ == "__main__":
    main()
