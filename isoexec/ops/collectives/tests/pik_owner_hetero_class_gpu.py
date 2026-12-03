#!/usr/bin/env python
"""The row-parallel owner collective under the heterogeneous op class (``ISOEXEC_OP_CLASS``: ``sm90_100`` on a Hopper
device, ``sm100_90`` on a Blackwell device -- the side of the live device): its leaves are the class GEMM's FP32
nodes (``ops/mm/hetero_recipe``), and its fused residual-add + RMSNorm epilogue is admitted for the class norm
(``ops/norms/hetero_recipe.ADD_RMS_IMPL``) by the owner path's own bit compare. On Blackwell the protocol modes run
the row kernel (``owner._rows``), on Hopper the block kernel; both are checked against the same references.

``--sim`` (ONE GPU): for simulated worlds W in {2, 4, 8} (and every declared d_max in {2, 4, 8, 16}), the Lamport
kernel's arithmetic over the class GEMM's per-rank FP32 nodes equals the class's one-device root, and with the
fused epilogue equals that root followed by the CLASS add + RMSNorm kernel (h and y), plain / zero-centred,
bf16 / fp32 gamma, raw-bit residuals. Also (Hopper): the class norm kernel == ``norms_sm90``'s on the same operands.

``--world N`` (one GPU per rank): the live deferred pair (``row_parallel_deferred`` -> ``add_norm_deferred``)
with the class impl id is ADMITTED by ``_lamport_admit`` (group-agreed compare against the legacy tree followed
by the bound class add+norm), runs fused, and equals TP 1 (both Lamport branches, ``--leaves`` = the declared d_max);
launches per decode site and site time, class vs the arch family (Hopper), fused vs unfused.

    CUDA_VISIBLE_DEVICES=0 python isoexec/ops/collectives/tests/pik_owner_hetero_class_gpu.py --sim
    CUDA_VISIBLE_DEVICES=0,1 python isoexec/ops/collectives/tests/pik_owner_hetero_class_gpu.py --world 2
"""

from __future__ import annotations

import argparse
import os
import socket
import statistics
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, *[".."] * 4))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402


def _side() -> tuple[str, str]:
    """(op class, device arch tag) of the live device: the class side this process can run."""
    major = torch.cuda.get_device_capability()[0]
    return ("sm100_90", "sm100") if major >= 10 else ("sm90_100", "sm90")


CLASS, ARCH = "", ""
SHAPES = {"o_proj": (6144, 5120), "fc2": (17408, 5120), "w1024": (2048, 1024)}
EPS = 1e-6


def _bits(t):
    t = t.contiguous()
    return t.view({2: torch.int16, 4: torch.int32}[t.element_size()])


def _diff(a, b) -> int:
    if a.shape != b.shape or a.dtype != b.dtype:
        return -1
    return int((_bits(a) != _bits(b)).sum())


def _operands(K, N, M, seed, dev):
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16, generator=g)
    w = (torch.randn(N, K, device=dev, dtype=torch.bfloat16, generator=g) * 0.02).to(torch.bfloat16)
    return x, w


def _norm_operands(M, N, seed, dev, wdt=torch.bfloat16, raw=False):
    g = torch.Generator(device=dev).manual_seed(seed)
    if raw:
        r = torch.randint(-(1 << 15), 1 << 15, (M, N), device=dev, dtype=torch.int64, generator=g).to(torch.int16)
        r = r.view(torch.bfloat16)
    else:
        r = torch.randn(M, N, device=dev, dtype=torch.bfloat16, generator=g)
    w = (torch.randn(N, device=dev, generator=g) * 0.1).to(wdt)
    return r.contiguous(), w


def _class_norm():
    """The class's bound add+norm: ``fn(zero_centered)(x, residual, w, eps) -> (y, h)`` and its impl id."""
    from isoexec.ops.norms import hetero_recipe as norm_recipe
    from isoexec.ops.norms.hetero_norms import binding as norm_binding

    return norm_binding.side(ARCH).add_rms, norm_recipe.ADD_RMS_IMPL


def _pik():
    from isoexec.ops.collectives.pik_bootstrap import ensure_pik

    ensure_pik()
    from pik import owner  # type: ignore
    from pik.gemm import ti_gemm  # type: ignore
    from pik.linear import row_parallel_linear  # type: ignore
    from pik.plan import ReductionPlan  # type: ignore

    return owner, ti_gemm, row_parallel_linear, ReductionPlan


def _set_side() -> None:
    global CLASS, ARCH
    CLASS, ARCH = _side()
    os.environ["ISOEXEC_OP_CLASS"] = CLASS


def sim() -> int:
    _set_side()
    owner, ti_gemm, row_parallel_linear, ReductionPlan = _pik()
    add_rms, impl = _class_norm()
    assert owner.fuses_norm_impl(impl) and impl not in owner._NORM_IMPLS and impl in owner._CLASS_NORM_IMPLS
    sm90_add_rms = None
    if ARCH == "sm90":  # the arch family's norm runs on Hopper only
        from isoexec.ops.norms.norms_sm90.ops import add_rms_norm_fused as sm90_add_rms

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    fails = checks = 0

    def check(tag, got, ref):
        nonlocal fails, checks
        checks += 1
        d = _diff(got, ref)
        if d:
            fails += 1
            print(f"FAIL {tag}: {d if d >= 0 else 'shape/dtype'} differ", flush=True)

    for sname, (K, N) in SHAPES.items():
        for d_max in (8, 2, 4, 16):
            if K % (16 * d_max):
                continue
            plan = ReductionPlan(num_leaves=d_max, leaf_dtype=None)
            assert not plan.bf16_leaves
            for M in ((1, 3, 64, 128, 300) if d_max == 8 else (3, 64)):
                x, w = _operands(K, N, M, 1234 + M, dev)
                ref = row_parallel_linear(x, w, None, plan=plan, tp_size=1, k_full=K, out_dtype=torch.bfloat16)
                W = 2
                while W <= min(8, d_max):
                    kl = K // W
                    planes, wdt = owner.wire(plan, W)
                    assert (planes, wdt) == (1, torch.float32), "the class wire is one FP32 node plane"
                    ops = [ti_gemm(x[:, r * kl:(r + 1) * kl].contiguous(), w[:, r * kl:(r + 1) * kl].contiguous(),
                                   plan=plan, tp_size=W, tp_rank=r, k_full=K).reshape(1, M, N).contiguous()
                           for r in range(W)]
                    got, _ = owner.lamport_local(ops, torch.bfloat16)
                    check(f"sim-root {sname} d_max={d_max} M={M} W={W}", got, ref)
                    for zc in (True, False):
                        for wt in (torch.bfloat16, torch.float32):
                            for raw in (False, True):
                                r, g = _norm_operands(M, N, 77 + M + W, dev, wt, raw=raw)
                                h, y = owner.lamport_local(ops, torch.bfloat16, resid=r, weight=g, eps=EPS,
                                                           norm_mode=2 if zc else 1)
                                ry, rh = add_rms(zc)(ref, r, g, EPS)
                                tag = f"sim-norm {sname} d_max={d_max} M={M} W={W} zc={zc} w={wt} raw={raw}"
                                check(tag + " h", h, rh)
                                check(tag + " y", y, ry)
                                if sm90_add_rms is not None:
                                    sy, sh = sm90_add_rms(ref, r, g, EPS, zc)
                                    check(tag + " class-norm==sm90-norm h", rh, sh)
                                    check(tag + " class-norm==sm90-norm y", ry, sy)
                    W *= 2
        print(f"sim {sname}: {checks - fails}/{checks} bitwise", flush=True)
    print(f"SIM RESULT (class {CLASS}): {checks - fails}/{checks} bitwise-equal checks", flush=True)
    return 1 if fails else 0


def worker(rank: int, world: int, port: int, args) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dev = torch.device("cuda", rank)
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=dev)
    group = dist.group.WORLD
    _set_side()
    owner, ti_gemm, row_parallel_linear, ReductionPlan = _pik()
    add_rms, impl = _class_norm()
    family = ARCH == "sm90"  # the arch family's site (bf16 leaves, norms_sm90) is timed on Hopper only
    if family:
        from isoexec.ops.norms.norms_sm90.integration import ADD_RMS_IMPL as SM90_IMPL
        from isoexec.ops.norms.norms_sm90.ops import add_rms_norm_fused as sm90_add_rms

    owner.set_enabled(True)
    owner.reset()
    st = owner.state(group, dev)
    assert st is not None and st.transport == "p2p", "owner p2p path did not engage"
    cfg = owner.lamport_state(st, group, dev)
    assert cfg is not None, "Lamport path did not engage"
    if rank == 0:
        print(f"class {CLASS}: Lamport kernel = {'row' if owner._rows(cfg, 5120) else 'block'} (N = 5120), "
              f"blocks <= {cfg.blocks}, one-shot <= {cfg.oneshot_bytes} B/rank", flush=True)
    fails = checks = 0

    def check(tag, got, ref):
        nonlocal fails, checks
        checks += 1
        d = _diff(got, ref)
        if d:
            fails += 1
            print(f"[rank {rank}] FAIL {tag}: {d if d >= 0 else 'shape/dtype'} differ", flush=True)

    def shard(x, w, K):
        kl = K // world
        return x[:, rank * kl:(rank + 1) * kl].contiguous(), w[:, rank * kl:(rank + 1) * kl].contiguous()

    norm_calls = [0]

    def site(xs, ws, plan, K, r, g, zc, *, norm, norm_impl, fuse=True):
        """One decode site: row-parallel projection, residual join, norm. Returns (y, h)."""
        def unfused(a, b, c, d):
            norm_calls[0] += 1
            return norm(a, b, c, d)

        if fuse and owner.fuses_norm_impl(norm_impl):  # what compiler.realization.fusion pairs
            handoff = owner.RootHandoff("class-battery")
            x = owner.row_parallel_deferred(xs, ws, None, plan=plan, tp_size=world, tp_rank=rank, k_full=K,
                                            group=group, out_dtype=torch.bfloat16, handoff=handoff)
            if x is not None:
                return owner.add_norm_deferred(x, r, g, EPS, norm_mode=2 if zc else 1, impl=norm_impl,
                                               unfused=unfused, handoff=handoff)
        x = row_parallel_linear(xs, ws, None, plan=plan, tp_size=world, tp_rank=rank, k_full=K, group=group,
                                out_dtype=torch.bfloat16)
        return unfused(x, r, g, EPS)

    cplan = ReductionPlan(num_leaves=args.leaves, leaf_dtype=None)  # the class: FP32 nodes, declared d_max
    nplan = ReductionPlan(num_leaves=8, leaf_dtype=torch.bfloat16)  # the sm90 family's default plan

    # 1. bits: the fused class site == the unfused class site == TP 1 followed by the class add+norm. On Blackwell
    # both Lamport kernels: the row kernel (what runs) and the block kernel (what Hopper runs), each admitted apart.
    kernels = (True, False) if cfg.rows else (False,)
    for kern in kernels:
        cfg.rows = kern
        for sname, (K, N) in SHAPES.items():
            for M in (1, 3, 26, 64, 128, 256, 300, 2048):
                x, w = _operands(K, N, M, 99 + M, dev)
                xs, ws = shard(x, w, K)
                zc = M % 2 == 1
                r, g = _norm_operands(M, N, 31 + M, dev, torch.float32 if M == 26 else torch.bfloat16)
                ref1 = row_parallel_linear(x, w, None, plan=cplan, tp_size=1, k_full=K, out_dtype=torch.bfloat16)
                ry, rh = add_rms(zc)(ref1, r, g, EPS)
                tag = "row" if kern else "block"
                for rep in range(2):
                    y, h = site(xs, ws, cplan, K, r, g, zc, norm=add_rms(zc), norm_impl=impl)
                    check(f"class fused ({tag}) {sname} M={M} rep={rep} y", y, ry)
                    check(f"class fused ({tag}) {sname} M={M} rep={rep} h", h, rh)
                y, h = site(xs, ws, cplan, K, r, g, zc, norm=add_rms(zc), norm_impl=impl, fuse=False)
                check(f"class unfused ({tag}) {sname} M={M} y", y, ry)
                check(f"class unfused ({tag}) {sname} M={M} h", h, rh)
    cfg.rows = kernels[0]
    counts = owner.lamport_counts()
    if rank == 0:
        print(f"lamport counts after the bit battery (rank 0): {counts}", flush=True)
    if counts["fused_norm"] == 0 or counts["rejected"]:
        fails += 1
        print(f"[rank {rank}] FAIL the class epilogue did not run fused or a class was refused: {counts}", flush=True)

    # 2. launches and time per decode site (rank 0 reports; every rank runs the same calls in lockstep)
    def census(fn, n=20):
        fn(); fn()
        c0, n0 = owner.lamport_counts(), norm_calls[0]
        for _ in range(n):
            fn()
        c1 = owner.lamport_counts()
        return {"collective": (c1["calls"] - c0["calls"]) / n, "fused_norm": (c1["fused_norm"] - c0["fused_norm"]) / n,
                "standalone_norm": (norm_calls[0] - n0) / n}

    def bench(fn, n=200, rounds=5):
        fn(); fn()
        out = []
        for _ in range(rounds):
            dist.barrier(); torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(n):
                fn()
            torch.cuda.synchronize()
            out.append((time.perf_counter() - t) / n * 1e6)
        return statistics.median(out)

    rows = []
    for sname in ("o_proj", "fc2"):
        K, N = SHAPES[sname]
        for M in (1, 8, 64, 256):
            x, w = _operands(K, N, M, 500 + M, dev)
            xs, ws = shard(x, w, K)
            r, g = _norm_operands(M, N, 600 + M, dev)

            def run(kind):
                if kind == "sm90":
                    os.environ.pop("ISOEXEC_OP_CLASS", None)
                    try:
                        return site(xs, ws, nplan, K, r, g, True, norm_impl=SM90_IMPL,
                                    norm=lambda a, b, c, d: sm90_add_rms(a, b, c, d, True))
                    finally:
                        os.environ["ISOEXEC_OP_CLASS"] = CLASS
                return site(xs, ws, cplan, K, r, g, True, norm=add_rms(True), norm_impl=impl, fuse=kind == "class")

            row = {"site": sname, "M": M}
            kinds = ("sm90", "class", "class_unfused") if family else ("class", "class_unfused")
            for kind in kinds:
                row[kind] = census(lambda: run(kind))
            for rnd in range(2):  # interleaved
                for kind in kinds:
                    row.setdefault(kind + "_us", []).append(bench(lambda: run(kind)))
            rows.append(row)
            if rank == 0:
                def launches(c):  # one GEMM launch (the rank's leaves / node) + collective + standalone norm
                    return 1 + c["collective"] + c["standalone_norm"]
                fam = (f"sm90 {launches(row['sm90']):.0f} " if family else "")
                famt = (f"sm90 {min(row['sm90_us']):7.1f} " if family else "")
                print(f"SITE world={world} d_max={args.leaves} {sname:6s} M={M:4d}: launches {fam}"
                      f"class {launches(row['class']):.0f} class-unfused {launches(row['class_unfused']):.0f} | "
                      f"us (eager) {famt}class {min(row['class_us']):7.1f} "
                      f"class-unfused {min(row['class_unfused_us']):7.1f} | fused_norm/site "
                      f"class {row['class']['fused_norm']:.0f}", flush=True)

    t = torch.tensor([fails, checks], device=dev)
    dist.all_reduce(t)
    if rank == 0:
        print(f"MULTIRANK RESULT world={world} (class {CLASS}): {int(t[1] - t[0])}/{int(t[1])} bitwise-equal checks "
              f"({'PASS' if int(t[0]) == 0 else 'FAIL'})", flush=True)
        print(f"lamport counts (rank 0): {owner.lamport_counts()}", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    if int(t[0]):
        sys.exit(1)


def _port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--leaves", type=int, default=8, help="the class's declared d_max (27B recipe: 4)")
    args = ap.parse_args()
    os.environ.setdefault("ISOEXEC_OP_CLASS_INCOMPLETE", "0")
    os.environ.setdefault("ISOEXEC_PIK_OWNER_AR", "1")
    t0 = time.time()
    if args.sim:
        rc = sim()
    else:
        mp.spawn(worker, args=(args.world, _port(), args), nprocs=args.world, join=True)
        rc = 0
    print(f"done in {time.time() - t0:.0f}s")
    return rc


if __name__ == "__main__":
    sys.exit(main())
