"""GPU stress of the reduce-scatter form's buffer reuse across calls (pik.rp_chunk, rp_chunk_comm with gather = 0).

The reduce-scatter form has no gather phase, so a rank finishing call N says nothing about an owner having finished
folding call N out of its receive area: a fast rank's call N + 1 pushes may land in an owner's recv while it still
reads call N there. This test issues back-to-back RS calls with different operands per call (no host sync between
them) and skews one rank: the last rank runs every call split (K1, then a GPU sleep, then K2), so its K2 starts late
and its folds run while the other ranks have already moved on to the next call. Every call's rows are compared, bit
for bit, against the TP1 root.

    --form overlapped | serial   the piece-order fused form, or the serial natural form (ISOEXEC_PIK_CHUNK_SERIAL=1)
    --widen 1                    every K2 CTA pushes all its pieces before it folds any (ISOEXEC_PIK_CHUNK_ROLES=0,
                                 ISOEXEC_PIK_CHUNK_LAG=4096,2): the owner's folds start only after the peers have
                                 everything they need, which opens the window to the whole fold

    python isoexec/ops/collectives/tests/pik_rp_chunk_reuse_gpu.py --world 4 --form serial --widen 1
"""
from __future__ import annotations

import argparse
import os
import socket
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, *[".."] * 4))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

BF16, FP32 = torch.bfloat16, torch.float32
# a long fold (M 16384) next to a short call (M 2048), same N so the slots of the two layouts overlap
SEQ = [(16384, 5120, 6144), (2048, 5120, 6144)] * 3


def _bits(t):
    return t.contiguous().view(torch.int16)


def _operands(M, N, K, dev, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    w = torch.randn(N, K, device=dev, generator=g).to(BF16)
    x = torch.randn(M, K, device=dev, generator=g)
    x *= torch.exp2(torch.randint(-6, 7, (M, 1), generator=g, device=dev).float())
    return x.to(BF16), w


def _worker(rank, world, port, form, widen, sleep_cycles, rounds, out_q):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world))
    os.environ["ISOEXEC_PIK_CHUNK"] = "1"
    os.environ["ISOEXEC_PIK_CHUNK_TP"] = str(world)
    if form == "serial":
        os.environ["ISOEXEC_PIK_CHUNK_SERIAL"] = "1"
    if widen:
        os.environ["ISOEXEC_PIK_CHUNK_ROLES"] = "0"
        os.environ["ISOEXEC_PIK_CHUNK_LAG"] = "4096,2"
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=dev)
    group = dist.group.WORLD
    from isoexec.ops.collectives import tp_tree
    from isoexec.ops.collectives.pik import rp_chunk as ce
    from isoexec.ops.collectives.pik_bootstrap import ensure_pik

    pik = ensure_pik()
    from pik.linear import row_parallel_linear

    fails = []
    calls = []
    for i, (M, N, K) in enumerate(SEQ):
        x, w = _operands(M, N, K, dev, 4000 + i)
        kl = K // world
        xs, ws = x[:, rank * kl:(rank + 1) * kl].contiguous(), w[:, rank * kl:(rank + 1) * kl].contiguous()
        plan = tp_tree.site_plan(pik.ReductionPlan(num_leaves=8, leaf_dtype=FP32), K, N)
        ref = row_parallel_linear(x, w, plan=plan, tp_size=1, tp_rank=0, k_full=K, out_dtype=BF16)
        calls.append((xs, ws, plan, ref[rank * (M // world):(rank + 1) * (M // world)].clone()))
        del x, w, ref
    torch.cuda.synchronize()
    slow = rank == world - 1

    def run(c, split):
        xs, ws, plan, _ = c
        if not split:
            return ce.row_parallel_rs(xs, ws, plan=plan, tp_size=world, group=group, out_dtype=BF16)
        a = ce.row_parallel_rs(xs, ws, plan=plan, tp_size=world, group=group, out_dtype=BF16, mode=1)  # K1 only
        if a is None:
            return None
        torch.cuda._sleep(sleep_cycles)
        return ce.row_parallel_rs(xs, ws, plan=plan, tp_size=world, group=group, out_dtype=BF16, mode=2)  # K2

    # warm-up, synchronized: buffers sized, shapes admitted (every rank must take the site for the stress to mean
    # anything)
    for i, c in enumerate(calls[:2]):
        got = run(c, False)
        torch.cuda.synchronize()
        if got is None:
            fails.append(f"warm-up call {i}: the site declined (form {form}, W {world})")
        elif not torch.equal(_bits(got), _bits(c[3])):
            fails.append(f"warm-up call {i}: differs from TP1")
    dist.barrier()
    if not fails:
        for r in range(rounds):
            outs = [run(c, slow) for c in calls]          # back to back: no host sync between the calls
            torch.cuda.synchronize()
            for i, (got, c) in enumerate(zip(outs, calls)):
                if got is None:
                    fails.append(f"round {r} call {i}: declined")
                    continue
                d = int((_bits(got) != _bits(c[3])).sum())
                if d:
                    fails.append(f"round {r} call {i} M={SEQ[i][0]}: {d} elements differ from TP1")
            dist.barrier()
    # K1 -> K2 on a padded tile grid: M 2056 has a partial last row chunk, and the persistent scheduler pads the
    # tile grid to a swizzle multiple (padded tiles run, stores predicated off). Before every call the node plane is
    # filled with NaN, so a push / fold that reads a node row before K1 stored it shows (a counter completed early
    # by padded tiles' counts did, at W = 2, ~1 in 3 first calls). Default knobs only (widen 0).
    if not widen and not fails:
        M, N, K = 2056, 2048, 4096
        x, w = _operands(M, N, K, dev, 4900)
        kl = K // world
        xs, ws = x[:, rank * kl:(rank + 1) * kl].contiguous(), w[:, rank * kl:(rank + 1) * kl].contiguous()
        plan = tp_tree.site_plan(pik.ReductionPlan(num_leaves=8, leaf_dtype=FP32), K, N)
        ref = row_parallel_linear(x, w, plan=plan, tp_size=1, tp_rank=0, k_full=K, out_dtype=BF16)
        mine = ref[rank * (M // world):(rank + 1) * (M // world)]
        got = run((xs, ws, plan, mine), False)
        torch.cuda.synchronize()
        if got is None:
            fails.append(f"padded leg: the site declined M={M} (form {form}, W {world})")
        else:
            st = ce._STATES[(id(group), dev.index, True)]
            for k in range(rounds * 5):
                st.node.fill_(float("nan"))
                torch.cuda.synchronize()
                dist.barrier()
                got = run((xs, ws, plan, mine), False)
                torch.cuda.synchronize()
                d = int((_bits(got) != _bits(mine)).sum())
                if d:
                    fails.append(f"padded leg call {k} M={M}: {d} elements differ from TP1")
    t = torch.tensor([len(fails)], device=dev)
    dist.all_reduce(t)
    out_q.put((rank, fails, int(t.item()), dict(ce.COUNTS)))
    dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--form", choices=("overlapped", "serial"), default="serial")
    ap.add_argument("--widen", type=int, default=1)
    ap.add_argument("--sleep-cycles", type=int, default=4_000_000)
    ap.add_argument("--rounds", type=int, default=4)
    a = ap.parse_args()
    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=_worker, args=(r, a.world, port, a.form, a.widen, a.sleep_cycles, a.rounds, q))
          for r in range(a.world)]
    for p in ps:
        p.start()
    res = sorted(q.get() for _ in ps)
    for p in ps:
        p.join()
    total = res[0][2]
    for rank, fails, _, counts in res:
        for f in fails[:8]:
            print(f"rank {rank}: FAIL {f}")
    print(f"reuse stress world {a.world} form {a.form} widen {a.widen}: {'PASS' if total == 0 else 'FAIL'} "
          f"(counts rank0 {res[0][3]})")
    sys.exit(0 if total == 0 else 1)


if __name__ == "__main__":
    main()
