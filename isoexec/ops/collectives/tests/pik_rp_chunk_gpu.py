#!/usr/bin/env python
"""Bitwise battery for the fused large-M row-parallel site (pik/rp_chunk.py, mm_sm90_chunk.cuh): node GEMM with the
chunk epilogue + push / owner fold / gather kernel as its programmatic dependent, one stream.

Multi-rank (``--world N``, one GPU per rank). Every call must equal, bit for bit, the TP1 site on the full operands
(the policy tree over 8 fp32 leaves + one bf16 RNE). Covered: M not a multiple of the chunk or of BM (short last
chunk, chunk counts not a multiple of W), buffer growth, repeated calls (epochs, no ring), shapes interleaved,
rank skew (one rank sleeps before its call), infinities (NaN / inf roots), several R / chunk sizes (env, agreed),
CUDA-graph capture and replay (MAX_CONNECTIONS-independent: one stream), and the routing through
``bind_row_parallel``. Run with CUDA_DEVICE_MAX_CONNECTIONS=1 as the trainer does.

    CUDA_DEVICE_MAX_CONNECTIONS=1 CUDA_VISIBLE_DEVICES=0,1,2,3 python isoexec/ops/collectives/tests/pik_rp_chunk_gpu.py --world 4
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
# (M, N, K): production rows (27B o_proj / down_proj, 35B o_proj) and odd M
SHAPES = [(2048, 5120, 6144), (4096, 5120, 6144), (3001, 2048, 4096), (8192, 2048, 4096), (5000, 5120, 17408),
          (2048, 2048, 4096), (16384, 5120, 6144)]


def _bits(t):
    return t.contiguous().view(torch.int16)


def _operands(M, N, K, dev, seed, inf=False):
    g = torch.Generator(device=dev).manual_seed(seed)
    w = torch.randn(N, K, device=dev, generator=g).to(BF16)
    x = torch.randn(M, K, device=dev, generator=g)
    x *= torch.exp2(torch.randint(-6, 7, (M, 1), generator=g, device=dev).float())
    x = x.to(BF16)
    if inf:
        x[::97, ::13] = float("inf")
        x[5::101, 7::17] = float("-inf")
    return x, w


def _flip_form(ce, group, serial):
    """Switch ISOEXEC_PIK_CHUNK_SERIAL, a process constant, on a fresh state. The two forms index the push flags
    differently (the SERIAL_RS comment in pik/rp_chunk.py), so no launch of one may overlap a launch of the other on one
    state: every rank drains its stream, then meets the others, and only then are the buffers and flags dropped."""
    torch.cuda.synchronize()
    dist.barrier(group=group)
    ce.release_group(group)
    if serial:
        os.environ["ISOEXEC_PIK_CHUNK_SERIAL"] = "1"
    else:
        os.environ.pop("ISOEXEC_PIK_CHUNK_SERIAL", None)


def _worker(rank, world, port, out_q):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world))
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=dev)
    group = dist.group.WORLD
    from isoexec.ops.collectives import tp_tree
    os.environ["ISOEXEC_PIK_CHUNK"] = "1"
    os.environ["ISOEXEC_PIK_CHUNK_TP"] = str(world)
    from isoexec.ops.collectives.pik import rp_chunk as ce
    from isoexec.ops.collectives.pik_bootstrap import ensure_pik

    pik = ensure_pik()
    from pik.linear import row_parallel_linear

    fails = []
    site = tp_tree.bind_row_parallel(tp_group=group, site="rp_chunk.test")
    order = SHAPES + SHAPES[::-1][:3]
    for i, (M, N, K) in enumerate(order):
        for inf in ((False, True) if i == 0 else (False,)):
            x, w = _operands(M, N, K, dev, 1000 + i, inf)
            kl = K // world
            xs = x[:, rank * kl:(rank + 1) * kl].contiguous()
            ws = w[:, rank * kl:(rank + 1) * kl].contiguous()
            plan = tp_tree.site_plan(pik.ReductionPlan(num_leaves=8, leaf_dtype=FP32), K, N)
            ref = row_parallel_linear(x, w, plan=plan, tp_size=1, tp_rank=0, k_full=K, out_dtype=BF16)
            n0 = ce.COUNTS["sites"]
            if rank == 0 and i % 2:
                torch.cuda._sleep(20_000_000)  # rank skew: peers wait at the flag barriers
            got = site.fn(xs, ws)
            used = ce.COUNTS["sites"] - n0
            torch.cuda.synchronize()
            ok = torch.equal(_bits(got), _bits(ref))
            want_used = M >= 2048
            if not ok or used != int(want_used):
                bad = int((_bits(got) != _bits(ref)).sum())
                fails.append(f"M={M} N={N} K={K} inf={inf}: {bad} differing elements, overlap used {used}")
            again = site.fn(xs, ws)  # repeat (epochs carried over from the previous call)
            torch.cuda.synchronize()
            if not torch.equal(_bits(again), _bits(ref)):
                fails.append(f"M={M} N={N} K={K} inf={inf}: repeat differs")
            if i in (1, 3):  # graph capture + replay (buffers already sized by the eager calls)
                gs = torch.cuda.Stream()
                gs.wait_stream(torch.cuda.current_stream())
                g = torch.cuda.CUDAGraph()
                with torch.cuda.stream(gs):
                    with torch.cuda.graph(g, stream=gs):
                        gout = site.fn(xs, ws)
                torch.cuda.current_stream().wait_stream(gs)
                for _ in range(3):
                    g.replay()
                    torch.cuda.synchronize()
                    if not torch.equal(_bits(gout), _bits(ref)):
                        fails.append(f"M={M} N={N} K={K}: graph replay differs")
                        break
                del g
        if rank == 0:
            print(f"  step {i} M={M} N={N} K={K}: {len(fails)} fails so far", flush=True)
    # reduce-scatter form (sequence parallel): this rank's contiguous M / W rows of the TP1 root, bit for bit.
    # M / W not a multiple of BM (5000 / 4 = 1250, 2056 / 8 = 257) puts tiles across owner blocks.
    site_rs = tp_tree.bind_row_parallel(tp_group=group, site="rp_chunk.test_rs", sp=True)
    rs_shapes = [(M, N, K) for (M, N, K) in SHAPES if M % world == 0] + [(2056, 2048, 4096), (5000, 5120, 17408)]
    rs_got = {}
    for i, (M, N, K) in enumerate(rs_shapes):
        for inf in ((False, True) if i == 0 else (False,)):
            x, w = _operands(M, N, K, dev, 2000 + i, inf)
            kl = K // world
            xs = x[:, rank * kl:(rank + 1) * kl].contiguous()
            ws = w[:, rank * kl:(rank + 1) * kl].contiguous()
            plan = tp_tree.site_plan(pik.ReductionPlan(num_leaves=8, leaf_dtype=FP32), K, N)
            ref = row_parallel_linear(x, w, plan=plan, tp_size=1, tp_rank=0, k_full=K, out_dtype=BF16)
            mine = ref[rank * (M // world):(rank + 1) * (M // world)]
            n0 = ce.COUNTS["sites"]
            if rank == world - 1 and i % 2:
                torch.cuda._sleep(20_000_000)
            got = site_rs.fn(xs, ws)
            used = ce.COUNTS["sites"] - n0
            torch.cuda.synchronize()
            if not inf:
                rs_got[i] = got.clone()      # by step: a shape can repeat with other operands
            want_rs = int(M >= 2048)
            if tuple(got.shape) != tuple(mine.shape) or not torch.equal(_bits(got), _bits(mine)) or used != want_rs:
                bad = int((_bits(got) != _bits(mine)).sum()) if got.shape == mine.shape else -1
                fails.append(f"RS M={M} N={N} K={K} inf={inf}: {bad} differing, shape {tuple(got.shape)}, used {used}")
            again = site_rs.fn(xs, ws)
            torch.cuda.synchronize()
            if not torch.equal(_bits(again), _bits(mine)):
                fails.append(f"RS M={M} N={N} K={K} inf={inf}: repeat differs")
            if i == 1:
                gs = torch.cuda.Stream()
                gs.wait_stream(torch.cuda.current_stream())
                g = torch.cuda.CUDAGraph()
                with torch.cuda.stream(gs):
                    with torch.cuda.graph(g, stream=gs):
                        gout = site_rs.fn(xs, ws)
                torch.cuda.current_stream().wait_stream(gs)
                for _ in range(3):
                    g.replay()
                    torch.cuda.synchronize()
                    if not torch.equal(_bits(gout), _bits(mine)):
                        fails.append(f"RS M={M} N={N} K={K}: graph replay differs")
                        break
                del g
            # interleave with the all-reduce form (shared counters / epochs / buffers)
            if i == 2:
                xa, wa = _operands(4096, 5120, 6144, dev, 3000)
                kla = 6144 // world
                ga = site.fn(xa[:, rank * kla:(rank + 1) * kla].contiguous(), wa[:, rank * kla:(rank + 1) * kla].contiguous())
                pa = tp_tree.site_plan(pik.ReductionPlan(num_leaves=8, leaf_dtype=FP32), 6144, 5120)
                ra = row_parallel_linear(xa, wa, plan=pa, tp_size=1, tp_rank=0, k_full=6144, out_dtype=BF16)
                torch.cuda.synchronize()
                if not torch.equal(_bits(ga), _bits(ra)):
                    fails.append("AR call between RS calls differs")
        if rank == 0:
            print(f"  RS step {i} M={M} N={N} K={K}: {len(fails)} fails so far", flush=True)
    # the serial form's natural layout (K1 over x in its own row order, no piece-order permutation): the same bits
    # as the TP1 root AND as the overlapped (piece-order) form above, eager, repeat, skew, inf and graph replay
    _flip_form(ce, group, serial=True)
    for i, (M, N, K) in enumerate(rs_shapes):
        for inf in ((False, True) if i == 0 else (False,)):
            x, w = _operands(M, N, K, dev, 2000 + i, inf)
            kl = K // world
            xs = x[:, rank * kl:(rank + 1) * kl].contiguous()
            ws = w[:, rank * kl:(rank + 1) * kl].contiguous()
            plan = tp_tree.site_plan(pik.ReductionPlan(num_leaves=8, leaf_dtype=FP32), K, N)
            ref = row_parallel_linear(x, w, plan=plan, tp_size=1, tp_rank=0, k_full=K, out_dtype=BF16)
            mine = ref[rank * (M // world):(rank + 1) * (M // world)]
            n0, k0 = ce.COUNTS["sites"], ce.COUNTS["natural"]
            if rank == 0 and i % 2:
                torch.cuda._sleep(20_000_000)
            got = site_rs.fn(xs, ws)
            used, nat = ce.COUNTS["sites"] - n0, ce.COUNTS["natural"] - k0
            torch.cuda.synchronize()
            want = int(M >= 2048)
            if tuple(got.shape) != tuple(mine.shape) or not torch.equal(_bits(got), _bits(mine)) or used != want \
                    or nat != want:
                bad = int((_bits(got) != _bits(mine)).sum()) if got.shape == mine.shape else -1
                fails.append(f"RS natural M={M} N={N} K={K} inf={inf}: {bad} differing, used {used}, natural {nat}")
            if not inf and not torch.equal(_bits(got), _bits(rs_got[i])):
                fails.append(f"RS natural M={M} N={N} K={K}: differs from the overlapped (piece-order) form")
            again = site_rs.fn(xs, ws)
            torch.cuda.synchronize()
            if not torch.equal(_bits(again), _bits(mine)):
                fails.append(f"RS natural M={M} N={N} K={K} inf={inf}: repeat differs")
            if i == 1:
                gs = torch.cuda.Stream()
                gs.wait_stream(torch.cuda.current_stream())
                g = torch.cuda.CUDAGraph()
                with torch.cuda.stream(gs):
                    with torch.cuda.graph(g, stream=gs):
                        gout = site_rs.fn(xs, ws)
                torch.cuda.current_stream().wait_stream(gs)
                for _ in range(3):
                    g.replay()
                    torch.cuda.synchronize()
                    if not torch.equal(_bits(gout), _bits(mine)):
                        fails.append(f"RS natural M={M} N={N} K={K}: graph replay differs")
                        break
                del g
        if rank == 0:
            print(f"  RS natural step {i} M={M} N={N} K={K}: {len(fails)} fails so far", flush=True)
    # poison on the serial / natural path: an injected failure raises ProtocolPoisoned on every later call too
    M, N, K = rs_shapes[0]
    x, w = _operands(M, N, K, dev, 8)
    kl = K // world
    xs, ws = x[:, rank * kl:(rank + 1) * kl].contiguous(), w[:, rank * kl:(rank + 1) * kl].contiguous()

    def boom_rs(mode):
        raise RuntimeError("injected failure (serial RS)")

    ce._FAULT[0] = boom_rs
    for k in range(2):
        try:
            site_rs.fn(xs, ws)
            fails.append(f"poison (serial RS): call {k} returned data")
        except ce.ProtocolPoisoned:
            pass
        except Exception as e:  # noqa: BLE001
            fails.append(f"poison (serial RS): call {k} raised {type(e).__name__}, not ProtocolPoisoned")
        ce._FAULT[0] = None
    _flip_form(ce, group, serial=False)        # also drops the poison record: the next leg poisons the group itself
    # poison: a failure inside the site (injected on every rank, so no peer is left waiting on flags) must raise
    # ProtocolPoisoned, and every later call on the group must raise too (never fall back, never return data)
    M, N, K = SHAPES[0]
    x, w = _operands(M, N, K, dev, 7)
    kl = K // world
    xs, ws = x[:, rank * kl:(rank + 1) * kl].contiguous(), w[:, rank * kl:(rank + 1) * kl].contiguous()

    def boom(mode):
        raise RuntimeError("injected failure")

    ce._FAULT[0] = boom
    for k in range(3):
        try:
            site.fn(xs, ws)
            fails.append(f"poison: call {k} returned data")
        except ce.ProtocolPoisoned:
            pass
        except Exception as e:  # noqa: BLE001
            fails.append(f"poison: call {k} raised {type(e).__name__}, not ProtocolPoisoned")
        ce._FAULT[0] = None   # later calls fail because the group is poisoned, not because of the hook
    t = torch.tensor([len(fails)], device=dev)
    dist.all_reduce(t)
    out_q.put((rank, fails, int(t.item()), dict(ce.COUNTS)))
    dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=2)
    a = ap.parse_args()
    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=_worker, args=(r, a.world, port, q)) for r in range(a.world)]
    for p in ps:
        p.start()
    res = sorted(q.get() for _ in ps)
    for p in ps:
        p.join()
    total = res[0][2]
    for rank, fails, _, counts in res:
        for f in fails:
            print(f"rank {rank}: FAIL {f}")
    print(f"world {a.world}: {'PASS' if total == 0 else 'FAIL'} (counts rank0 {res[0][3]})")
    sys.exit(0 if total == 0 else 1)


if __name__ == "__main__":
    main()
