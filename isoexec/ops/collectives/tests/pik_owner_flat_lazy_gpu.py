#!/usr/bin/env python
"""The flat owner kernel's generation buffers cost device memory only once the kernel serves a call.

Two NCCL ranks, one GPU each; device memory is read from the driver (``torch.cuda.mem_get_info``: symmetric memory
is not in torch's allocator statistics). Per rank:

  1. agreeing the flat configuration (``flat_state``) allocates nothing;
  2. a reduce-scatter at / above the group-agreed ceiling (``rs_max``) declines and allocates nothing: a trainer
     whose sequence-parallel reduce-scatters are all above the ceiling never pays for the buffers;
  3. the first call the kernel serves allocates the 2 areas x 3 generations x ``gen`` (96 MiB at the default
     16 MiB) once, on every rank; the result equals the tree computed from the seeds;
  4. later calls (reduce-scatter and all-reduce, served and declined) allocate nothing more;
  5. rank-local layout: rank 1 hands over an operand that is not 16-byte aligned (rank 0's is). Serving is
     collective, so rank 1 copies and stays in the call; declining alone would leave rank 0's kernel waiting
     on its pushes (reported here as HANG, exit 2).

    CUDA_VISIBLE_DEVICES=0,1 python isoexec/ops/collectives/tests/pik_owner_flat_lazy_gpu.py
"""

from __future__ import annotations

import argparse
import os
import queue as _queue
import socket
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, *[".."] * 4))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

WORLD = 2
MIB = 1 << 20
SLACK = 8 * MIB          # driver granularity / control words; the buffers are 96 MiB


def _bits(t):
    t = t.contiguous()
    return t.view({2: torch.int16, 4: torch.int32}[t.element_size()])


def _operand(rank, shape, dev):
    g = torch.Generator(device="cpu").manual_seed(4242 + rank)
    return torch.randn(shape, generator=g).to(dev)


def _used(dev) -> int:
    torch.cuda.synchronize(dev)
    free, total = torch.cuda.mem_get_info(dev)
    return total - free


def _worker(rank, port, q):
    try:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(WORLD))
        torch.cuda.set_device(rank)
        dev = torch.device("cuda", rank)
        dist.init_process_group("nccl", rank=rank, world_size=WORLD, device_id=dev)
        group = dist.new_group(list(range(WORLD)))
        from isoexec.ops.collectives.pik_bootstrap import ensure_pik

        ensure_pik()
        import pik.owner as owner  # type: ignore

        fails, mem = [], {}
        # every operand exists before the first reading: torch's pool does not move under the measurements
        big = _operand(rank, (4096, 5120), dev)              # 80 MiB fp32 per rank: above the TP2 ceiling (8 MiB)
        small = [_operand(r, (64, 2048), dev) for r in range(WORLD)]
        want = (small[0] + small[1]).to(torch.bfloat16)
        owner._fext()                                        # the image is loaded before the first reading
        st = owner.state(group, dev)
        assert st is not None, "owner state refused"
        # the paths a declined call falls to hold their own state: warm them so only the flat buffers move below
        owner.legacy(small[rank].view(1, -1), group, torch.bfloat16)
        dist.barrier(group=group)
        base = _used(dev)

        cfg = owner.flat_state(st, group, dev)
        assert cfg is not None, "flat kernel refused"
        buffers = 2 * 3 * (-(-int(cfg.gen) // 16) * 16)
        mem["agreed"] = _used(dev) - base
        if mem["agreed"] > SLACK:
            fails.append(f"agreeing the flat configuration allocated {mem['agreed'] / MIB:.1f} MiB (buffers "
                         f"{buffers / MIB:.0f} MiB) before any call was served")

        assert big.numel() * 4 >= cfg.rs_max
        if owner.flat_reduce_scatter(big, group, torch.bfloat16, st=st) is not None:
            fails.append("reduce-scatter above rs_max was served")
        mem["declined"] = _used(dev) - base
        if mem["declined"] > SLACK:
            fails.append(f"a reduce-scatter above the ceiling left {mem['declined'] / MIB:.1f} MiB allocated")

        got = owner.flat_reduce_scatter(small[rank], group, torch.bfloat16, st=st)
        if got is None:
            fails.append("the served reduce-scatter was refused")
        else:
            ref = want.view(WORLD, -1, want.shape[1])[rank]
            bad = int((_bits(got) != _bits(ref)).sum())
            if bad:
                fails.append(f"served reduce-scatter: {bad}/{ref.numel()} elements differ from the tree")
        mem["served"] = _used(dev) - base
        if not buffers - SLACK <= mem["served"] <= buffers + 4 * SLACK:
            fails.append(f"first served call: {mem['served'] / MIB:.1f} MiB allocated, expected the buffers "
                         f"({buffers / MIB:.0f} MiB)")

        for _ in range(3):
            owner.flat_reduce_scatter(small[rank], group, torch.bfloat16, st=st)
            owner.flat_reduce_scatter(big, group, torch.bfloat16, st=st)
            ar = owner.flat_all_reduce(small[rank].view(1, 64, 2048), group, torch.bfloat16, st=st)
            if ar is None or int((_bits(ar) != _bits(want)).sum()):
                fails.append("all-reduce after the buffers exist differs from the tree / was refused")
        mem["steady"] = _used(dev) - base
        if mem["steady"] > mem["served"] + SLACK:
            fails.append(f"later calls allocated more: {mem['steady'] / MIB:.1f} MiB vs {mem['served'] / MIB:.1f}")
        counts = dict(owner.flat_counts())
        if "buffers" in counts and counts["buffers"] != 1:
            fails.append(f"buffers allocated {counts['buffers']} times")
        q.put(("mem", rank, list(fails), {k: round(v / MIB, 1) for k, v in mem.items()}, buffers / MIB, counts))

        skew = small[rank]
        if rank == 1:
            pad = torch.empty(64 * 2048 + 1, device=dev)
            skew = pad[1:].view(64, 2048)
            skew.copy_(small[rank])
            assert skew.data_ptr() % 16 == 4 and skew.is_contiguous()
        for form in ("rs", "ar"):
            if form == "rs":
                got = owner.flat_reduce_scatter(skew, group, torch.bfloat16, st=st)
                ref = want.view(WORLD, -1, want.shape[1])[rank]
            else:
                got = owner.flat_all_reduce(skew.view(1, 64, 2048), group, torch.bfloat16, st=st)
                ref = want
            if got is None:
                fails.append(f"layout ({form}): this rank declined (operand ptr % 16 = {skew.data_ptr() % 16})")
            elif int((_bits(got) != _bits(ref)).sum()):
                fails.append(f"layout ({form}): result differs from the tree")
        torch.cuda.synchronize(dev)
        q.put(("done", rank, fails, dict(owner.flat_counts())))
        dist.barrier()
        dist.destroy_process_group()
    except Exception as e:  # noqa: BLE001
        import traceback

        q.put(("done", rank, [f"raised {e!r}\n{traceback.format_exc()}"], {}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=float, default=900.0, help="seconds for the whole run (builds included)")
    a = ap.parse_args()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(r, port, q)) for r in range(WORLD)]
    for p in procs:
        p.start()
    mem, done, hang = [], [], False
    deadline = time.monotonic() + a.timeout
    while len(done) < WORLD:
        try:
            m = q.get(timeout=max(1.0, deadline - time.monotonic()))
        except _queue.Empty:
            hang = True
            break
        (mem if m[0] == "mem" else done).append(m)
    for _, rank, _, used, buffers, counts in sorted(mem):
        print(f"rank {rank}: device MiB over the baseline {used}; buffers {buffers:.0f} MiB; flat counts {counts}")
    bad = sorted({f"rank {m[1]}: {f}" for m in mem + done for f in m[2]})
    if hang:
        for p in procs:
            if p.is_alive():
                p.kill()
        print("\n".join(["FAIL"] + bad[:40]))
        print(f"HANG: ranks {sorted(set(range(WORLD)) - {m[1] for m in done})} did not finish within "
              f"{a.timeout:.0f} s (a rank left a served call on a rank-local operand layout, or never started)")
        sys.exit(2)
    for p in procs:
        p.join(60)
    print("flat counts (rank 1):", [m[3] for m in done if m[1] == 1])
    if bad:
        print("FAIL\n" + "\n".join(bad[:40]))
        sys.exit(1)
    print("PASS flat buffers: nothing at agreement or on a declined reduce-scatter, allocated once by the first "
          "served call on every rank; a misaligned operand on one rank is copied, not declined")


if __name__ == "__main__":
    main()
