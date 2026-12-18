#!/usr/bin/env python
"""Overlapping groups of the same size: every owner class is admitted per group (pik/owner.py ``_ADMIT`` scope).

Three NCCL ranks, one GPU each, and the three overlapping pairs A = {0, 1}, B = {1, 2}, C = {0, 2}, used in that
order. A gets the P2P transport. B and C get the NCCL transport: their ranks are at different points of the
process-wide symmetric setup sequence (``SymmetricSetupSkew``), which is what overlapping groups look like in
practice. Ranks 1 and 2 admit the NCCL owner class on B; then ranks 0 and 2 use the same class on C.

With verdicts keyed by the class alone, rank 2 found B's verdict and ran the owner kernel's collectives directly,
while rank 0 (no verdict) entered the admission collective (legacy reference, trial run, agree): the two ranks of C
issue different collectives on one communicator -- a deadlock (reported here as HANG, exit 2), an NCCL error, or
ranks on different paths. Scoped to (group ranks, device), both ranks of C enter the admission, and every result
equals the tree computed locally from the seeds. Rank 2 then holds one verdict per group for the same class.

The flat and Lamport classes (P2P only) run on A and are checked wherever a group serves them; their keys carry the
same scope (test_pik_owner_admit_scope_cpu.py; a P2P collision needs four ranks: {0,1} and {2,3}, then {1,2}).

    CUDA_VISIBLE_DEVICES=0,1,2 python isoexec/ops/collectives/tests/pik_owner_admit_scope_gpu.py
"""

from __future__ import annotations

import argparse
import os
import queue as _queue
import socket
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, *[".."] * 4))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

WORLD = 3
GROUPS = {"A": (0, 1), "B": (1, 2), "C": (0, 2)}
M, N = 64, 2048


def _bits(t):
    t = t.contiguous()
    return t.view({2: torch.int16, 4: torch.int32}[t.element_size()])


def _operand(global_rank, dev, salt):
    g = torch.Generator(device="cpu").manual_seed(9001 + 17 * global_rank + salt)
    x = torch.randn((M, N), generator=g)
    x *= torch.exp2(torch.randint(-12, 13, (1, N), generator=g).float())
    return x.to(dev)


def _worker(rank, port, q):
    try:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(WORLD))
        torch.cuda.set_device(rank)
        dev = torch.device("cuda", rank)
        dist.init_process_group("nccl", rank=rank, world_size=WORLD, device_id=dev)
        groups = {name: dist.new_group(list(ranks)) for name, ranks in GROUPS.items()}
        from isoexec.ops.collectives.pik_bootstrap import ensure_pik

        ensure_pik()
        import pik.owner as owner  # type: ignore

        for fn in (owner._ext, owner._lext, owner._fext):   # builds happen before the timed part
            fn()
        dist.barrier()
        q.put(("ready", rank))
        fails, served = [], {}
        for salt, (name, ranks) in enumerate(GROUPS.items()):
            if rank in ranks:
                group = groups[name]
                xs = [_operand(r, dev, salt) for r in ranks]
                mine = xs[ranks.index(rank)].contiguous()
                want32 = xs[0] + xs[1]                       # the 2-rank tree: one fp32 RN add, rank order
                want = want32.to(torch.bfloat16)             # one RNE at the root
                staged = mine.view(1, M, N)
                st = owner.state(group, dev)
                if st is None:
                    fails.append(f"{name}: owner state refused")
                    continue
                for path, fn in (
                    ("flat_ar", lambda: owner.flat_all_reduce(staged, group, torch.bfloat16, st=st)),
                    ("flat_rs", lambda: owner.flat_reduce_scatter(mine, group, torch.bfloat16, st=st)),
                    ("lamport", lambda: owner.lamport_all_reduce(staged, group, torch.bfloat16, st=st)),
                    ("owner", lambda: owner.all_reduce(staged, group, torch.bfloat16, st=st)),
                ):
                    for rep in range(2):                     # the second call is the cached verdict
                        got = fn()
                        if got is None:
                            served[f"{name}.{path}"] = False
                            break
                        served[f"{name}.{path}"] = True
                        ref = want.view(2, M // 2, N)[ranks.index(rank)] if path == "flat_rs" else want
                        got = got.view(ref.shape)
                        bad = int((_bits(got) != _bits(ref)).sum())
                        if bad:
                            fails.append(f"{name}.{path} call {rep}: {bad}/{ref.numel()} elements differ from the tree")
                torch.cuda.synchronize()
            dist.barrier()                                   # the world moves to the next group together
        scopes = sorted({str(k[0]) for k in owner._ADMIT if isinstance(k[0], tuple)})
        transports = {str(k[0]): v.transport for k, v in owner._STATES.items()}
        q.put(("done", rank, fails, served, {"owner": dict(owner.COUNTS), "transports": transports}, scopes,
               len(owner._ADMIT)))
        dist.barrier()
        dist.destroy_process_group()
    except Exception as e:  # noqa: BLE001
        import traceback

        q.put(("done", rank, [f"raised {e!r}\n{traceback.format_exc()}"], {}, {}, [], 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=float, default=180.0, help="seconds for the two phases once every rank is ready")
    ap.add_argument("--build-timeout", type=float, default=1500.0)
    a = ap.parse_args()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(r, port, q)) for r in range(WORLD)]
    for p in procs:
        p.start()

    def stop(code, msg):
        print(msg, flush=True)
        for p in procs:
            if p.is_alive():
                p.kill()
        sys.exit(code)

    res, ready = [], 0
    try:
        while ready < WORLD and len(res) < WORLD:
            m = q.get(timeout=a.build_timeout)
            ready += m[0] == "ready"
            if m[0] == "done":
                res.append(m)
    except _queue.Empty:
        stop(3, "FAIL: ranks did not become ready (extension build / init)")
    try:
        while len(res) < WORLD:
            m = q.get(timeout=a.timeout)
            if m[0] == "done":
                res.append(m)
    except _queue.Empty:
        done = sorted(m[1] for m in res)
        stop(2, f"HANG: ranks {sorted(set(range(WORLD)) - set(done))} did not finish within {a.timeout:.0f} s "
                f"(finished: {done}). A group deadlocked: one of its ranks skipped the admission collective on "
                "a verdict agreed by another group.")
    for p in procs:
        p.join(60)
    bad = [f"rank {m[1]}: {f}" for m in res for f in m[2]]
    by_rank = {m[1]: m for m in res}
    for name, ranks in GROUPS.items():
        for r in ranks:
            if not by_rank[r][3].get(f"{name}.owner"):
                bad.append(f"rank {r}: {name}.owner was not served")
        for path in ("flat_ar", "flat_rs", "lamport"):       # P2P-only paths: served by both ranks or by neither
            if len({bool(by_rank[r][3].get(f"{name}.{path}")) for r in ranks}) != 1:
                bad.append(f"group {name}: ranks disagree on {path}")
    for path in ("flat_ar", "flat_rs"):
        if not by_rank[0][3].get(f"A.{path}"):
            bad.append(f"A.{path} was not served (A is the P2P group)")
    for r in range(WORLD):
        # every rank is in two groups: its verdicts carry both scopes, one admission per group
        mine = sorted(str((ranks, f"cuda:{r}")) for ranks in GROUPS.values() if r in ranks)
        if by_rank[r][5] != mine:
            bad.append(f"rank {r} verdict scopes {by_rank[r][5]} != {mine}")
        print(f"rank {r}: {by_rank[r][6]} verdicts over scopes {by_rank[r][5]}; {by_rank[r][4]}; "
              f"served {sorted(k for k, v in by_rank[r][3].items() if v)}")
    if bad:
        print("FAIL\n" + "\n".join(sorted(set(bad))[:40]))
        sys.exit(1)
    print("PASS overlapping groups {0,1}, {1,2}, {0,2}: every owner class admitted per group, results == the seeded "
          "tree")


if __name__ == "__main__":
    main()
