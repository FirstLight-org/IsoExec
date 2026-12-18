"""Memoized reduce-scatter plans (allreduce.tree_reduce_scatter, ISOEXEC_PIK_PLAN_MEMO) on GPUs
(torchrun --nproc_per_node W, trainer transport):

  * bits: every memoized call equals the undecided path (_tree_reduce_scatter_first, every decision made again) on
    every rank, P2P and NCCL (above the byte cap) classes, bf16 / fp32 partials, bf16 / fp32 roots;
  * the plan is reused (rs_hits) and re-made after an epoch bump (lane.PLAN_EPOCH);
  * pool growth (a larger shape on the same group) re-binds a plan's pool, same bits;
  * CUDA graph capture + replay of a memoized call, same bits;
  * timing: host us per call, memo vs undecided.

Prints PASS / FAIL on rank 0; exit code 1 on any mismatch."""
import os
import sys
import time

import torch
import torch.distributed as dist


def _b(t):
    return t.reshape(-1).view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl", device_id=dev)
    group = dist.new_group(list(range(world)))
    os.environ.setdefault("ISOEXEC_PIK_FASTLAUNCH", "1")
    from isoexec.ops.collectives.pik_tp_invariant import select_trainer_transport

    select_trainer_transport("TRAINER")
    from isoexec.ops.collectives.pik_bootstrap import ensure_pik

    ensure_pik()
    from isoexec.ops.collectives.pik import allreduce as ar
    from isoexec.ops.collectives.pik import lane

    assert ar._PLAN_MEMO, "run with ISOEXEC_PIK_PLAN_MEMO unset or 1"
    bad = []
    g = torch.Generator(device=dev).manual_seed(77 + rank)
    cases = [((world * 64, 5120), torch.bfloat16, torch.bfloat16), ((world * 768, 5120), torch.bfloat16, torch.bfloat16),
             ((world * 96, 2048), torch.float32, None), ((world * 40, 4096), torch.bfloat16, torch.float32),
             ((world * 2048, 5120), torch.float32, None)]          # the last one is above the 32 MiB P2P cap: NCCL
    for shape, dt, root in cases:
        for rep in range(6):
            x = (torch.randn(*shape, device=dev, generator=g) * (10.0 ** (rep % 3 - 1))).to(dt)
            ref = ar._tree_reduce_scatter_first(x.clone(), group, root).clone()
            h0 = ar.PLAN_COUNTS["rs_hits"]
            got = ar.tree_reduce_scatter(x.clone(), group=group, root_dtype=root)
            torch.cuda.synchronize()
            if got.dtype != ref.dtype or not torch.equal(_b(got), _b(ref)):
                bad.append(f"{shape} {dt} root {root} rep {rep}: memo differs")
            if ar.PLAN_COUNTS["rs_hits"] != h0 + 1:
                bad.append(f"{shape} {dt} root {root} rep {rep}: no plan hit")
    # epoch bump: the next call re-decides (a fresh plan), same bits
    shape, dt, root = cases[0]
    x = torch.randn(*shape, device=dev, generator=g).to(dt)
    ref = ar._tree_reduce_scatter_first(x.clone(), group, root).clone()
    b0 = ar.PLAN_COUNTS["rs_built"]
    lane.PLAN_EPOCH[0] += 1
    got = ar.tree_reduce_scatter(x.clone(), group=group, root_dtype=root)
    got2 = ar.tree_reduce_scatter(x.clone(), group=group, root_dtype=root)
    torch.cuda.synchronize()
    if ar.PLAN_COUNTS["rs_built"] != b0 + 1 or not torch.equal(_b(got), _b(ref)) or not torch.equal(_b(got2), _b(ref)):
        bad.append(f"epoch bump: built {ar.PLAN_COUNTS['rs_built'] - b0}, bits {torch.equal(_b(got), _b(ref))}")
    # pool growth: an fp32 shape larger than the fp32 pool replaces it; the fp32 plan of cases[2] re-binds
    fshape, fdt, froot = cases[2]
    xf = torch.randn(*fshape, device=dev, generator=g)
    reff = ar._tree_reduce_scatter_first(xf.clone(), group, froot).clone()
    ar.tree_reduce_scatter(xf.clone(), group=group, root_dtype=froot)       # plan bound to the current pool
    cap = ar._SYM_IN[(dev, ar._group_key(group), torch.float32)].cap
    rows = (2 * cap) // 1024 + world
    rows += (-rows) % world
    ar.tree_reduce_scatter(torch.randn(rows, 1024, device=dev, generator=g), group=group)   # grows the fp32 pool
    r0 = ar.PLAN_COUNTS["rs_pool_rebinds"]
    got = ar.tree_reduce_scatter(xf.clone(), group=group, root_dtype=froot)
    torch.cuda.synchronize()
    if not torch.equal(_b(got), _b(reff)):
        bad.append("after pool growth: differs")
    rebinds = ar.PLAN_COUNTS["rs_pool_rebinds"] - r0
    if rebinds != 1:
        bad.append(f"after pool growth: {rebinds} re-binds, expected 1")
    # capture + replay of a memoized call
    xs = x.clone()
    gs = torch.cuda.Stream()
    gs.wait_stream(torch.cuda.current_stream())
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.stream(gs):
        with torch.cuda.graph(cg, stream=gs):
            gout = ar.tree_reduce_scatter(xs, group=group, root_dtype=root)
    torch.cuda.current_stream().wait_stream(gs)
    for _ in range(3):
        cg.replay()
        torch.cuda.synchronize()
        if not torch.equal(_b(gout), _b(ref)):
            bad.append("graph replay differs")
            break
    del cg
    # timing
    res = {}
    for name, fn in (("undecided", lambda: ar._tree_reduce_scatter_first(x, group, root)),
                     ("memo", lambda: ar.tree_reduce_scatter(x, group=group, root_dtype=root))):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(50):
            fn()
        res[name] = (time.perf_counter() - t0) / 50 * 1e6
        torch.cuda.synchronize()
    t = torch.tensor([len(bad)], device=dev)
    dist.all_reduce(t)
    for m in bad[:8]:
        print(f"rank {rank}: FAIL {m}", flush=True)
    if rank == 0:
        print(f"W{world} host us/call {shape} bf16: undecided {res['undecided']:.0f}, memo {res['memo']:.0f}; "
              f"pool rebinds {rebinds}; counts {ar.plan_counts()} transport {ar.transport_counts()['state']}", flush=True)
        print(f"pik_plan_memo W{world}: {'PASS' if int(t.item()) == 0 else 'FAIL'}", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    sys.exit(0 if int(t.item()) == 0 else 1)


if __name__ == "__main__":
    main()
