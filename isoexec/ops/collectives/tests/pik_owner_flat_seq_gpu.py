#!/usr/bin/env python
"""Call-sequence battery for the flat owner kernel: every receive slot is back to the sentinel after every call.

Regression for the one-shot multicast leak (2026-12-10): a one-shot ``multimem.st`` also lands in the SENDER's own
slot of the wire area, which no reducer read or re-armed; a later call on that generation with another layout (other
span, two-shot, reduce-scatter) then read the stale bytes as a peer's arrival. This test runs size sequences that
mix every branch on every generation, with one rank delayed before each call so its peers' readers run before its
pushes land, and checks (a) bits == legacy tree on every call, and (b) after every call, BOTH receive areas of every
generation are entirely the sentinel (the protocol invariant the kernel relies on).

    CUDA_VISIBLE_DEVICES=0,1,2,3 python isoexec/ops/collectives/tests/pik_owner_flat_seq_gpu.py --world 4
"""

from __future__ import annotations

import argparse
import os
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

D_MAX = 8
# (M, N, kind): sizes chosen so one-shot (unicast or multicast), two-shot, tiled two-shot and RS all occur, in an
# order that revisits every generation with a different layout. Includes the harness's 35B TP4 sub-batches.
SEQ = [(4, 2048), (32, 2048), (1, 2048), (3, 5120), (4, 2048), (8, 4096), (2, 2048), (64, 2048), (4, 2048),
       (16, 2048), (4, 2048), (1024, 2048), (4, 2048), (3, 2048), (32, 2048), (4, 2048), (80, 5120), (4, 2048)]


def _bits(t):
    t = t.contiguous()
    return t.view({2: torch.int16, 4: torch.int32}[t.element_size()])


def _tree(xs):
    xs = list(xs)
    while len(xs) > 1:
        xs = [xs[i] + xs[i + 1] for i in range(0, len(xs), 2)]
    return xs[0]


def _worker(rank, world, port, q, rounds):
    try:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world))
        # the kernel is checked at every size: lift the RS speed ceiling (the decline path is checked separately)
        os.environ["ISOEXEC_PIK_OWNER_FLAT_RS_MAX_KB"] = str(1 << 30)
        os.environ["ISOEXEC_PIK_OWNER_FLAT_AR_SKIP_KB"] = "0:0"
        torch.cuda.set_device(rank)
        dev = torch.device("cuda", rank)
        dist.init_process_group("nccl", rank=rank, world_size=world, device_id=dev)
        group = dist.new_group(list(range(world)))
        from isoexec.ops.collectives.pik_bootstrap import ensure_pik

        ensure_pik()
        import pik.owner as owner  # type: ignore

        st = owner.state(group, dev)
        cfg = owner.flat_state(st, group, dev)
        assert cfg is not None, "flat kernel refused"
        b = owner.flat_buffers(cfg, group, dev)  # allocated on first use
        m = D_MAX // world
        fails = []

        def agree(name, bad):
            t = torch.tensor([int(bad)], device=dev)
            dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
            if t.item():
                fails.append(f"{name}: {t.item()}")

        def areas_clean():
            """Every byte of every generation of this rank's recv1 / recv2 is the sentinel (all ones)."""
            torch.cuda.synchronize()
            return sum(int((t != 0xFF).sum()) for t in b._local)

        cases = []
        for i, (M, N) in enumerate(SEQ):
            g = torch.Generator(device=dev).manual_seed(1000 + i)
            L = torch.randn((D_MAX, M, N), generator=g, device=dev)
            L *= torch.exp2(torch.randint(-20, 21, (D_MAX, 1, N), generator=g, device=dev).float())
            part = _tree(L[rank * m:(rank + 1) * m]).contiguous()
            cases.append((M, N, part, _tree(L).to(torch.bfloat16)))
        agree("areas dirty before the first call", areas_clean())
        for rnd in range(rounds):
            for i, (M, N, part, oracle) in enumerate(cases):
                for rs in (False, True):
                    if rs and (M % world or (M * N // world) % 8):
                        continue
                    dist.barrier(group=group)
                    torch.cuda.synchronize()
                    if rank == (i + rnd) % world:
                        time.sleep(0.003)  # this rank pushes late: its peers' readers run first
                    if rs:
                        got = owner.flat_reduce_scatter(part, group, torch.bfloat16, st=st)
                        want = oracle.view(world, M // world, N)[rank]
                    else:
                        got = owner.flat_all_reduce(part.view(1, M, N), group, torch.bfloat16, st=st)
                        want = oracle
                    name = f"round {rnd} call {i} {'RS' if rs else 'AR'} {M}x{N}"
                    if got is None:
                        agree(name + " refused", 1)
                        continue
                    agree(name + " elements != oracle", (_bits(got) != _bits(want)).sum().item())
                    agree(name + " receive bytes not re-armed", areas_clean())
        q.put((rank, fails, owner.flat_counts()))
        dist.barrier()
        dist.destroy_process_group()
    except Exception as e:  # noqa: BLE001
        import traceback

        q.put((rank, [f"raised {e!r}\n{traceback.format_exc()}"], {}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=2)
    a = ap.parse_args()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(r, a.world, port, q, a.rounds)) for r in range(a.world)]
    for p in procs:
        p.start()
    res = [q.get(timeout=1800) for _ in procs]
    for p in procs:
        p.join(60)
    bad = [f for _, fs, _ in res for f in fs]
    print("flat counts (rank 0):", [c for r, _, c in res if r == 0])
    if bad:
        print("FAIL\n" + "\n".join(sorted(set(bad), key=bad.index)[:40]))
        sys.exit(1)
    print(f"PASS world={a.world} (call sequences over every branch and generation: bits == oracle, receive areas "
          "re-armed after every call)")


if __name__ == "__main__":
    main()
