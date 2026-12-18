"""Real-NCCL check of the contiguous-CP conv tail's exact input gradient (torchrun, one rank per GPU).

Every rank runs the trainer's sm90 conv (``gdn_native_conv``) on its own rows with ``DistTransport`` on the world
group; rank 0 also computes CP=1. Claims, per pack and conv width: forward rows and every row's input gradient
bitwise vs CP=1, run-to-run determinism, and a record/replay recompute giving the same bits. Covers the backward
message order over NCCL (two sends back to rank r-1, then two receives from rank r+1).

    torchrun --nproc-per-node N isoexec/ops/collectives/tests/cp_conv_exact_dx_nccl_gpu.py   # N = 2, 4 or 8
"""
from __future__ import annotations

import os
import sys

import torch
import torch.distributed as dist


def main() -> int:
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    from isoexec.ops._testing import bitwise_equal
    from isoexec.ops.collectives.cp_contiguous import ContiguousPlan, register_plan
    from isoexec.ops.collectives.cp_transport import DistTransport, cp_region
    from isoexec.ops.collectives.tests import test_cp_conv_exact_dx_gpu as sim
    from isoexec.ops.gdn.conv_sm90 import integration as conv_integ
    from isoexec.ops.gdn.cp import exact_links, make_cp_conv

    conv_integ.install()
    transport = DistTransport(dist.group.WORLD)
    transport.warmup(torch.device("cuda"))
    claims: dict[str, bool] = {}
    for C in sim.CHANNELS:
        for pack in sorted(sim.PACKS) + ["unaligned"]:
            tag = f"c{C}.{pack}"
            cu = sim._unaligned(world) if pack == "unaligned" else sim._aligned(sim.PACKS[pack], world)
            plan = ContiguousPlan.build(cu, world, rank)
            rows = slice(plan.lo, plan.lo + plan.local)
            local_cu = torch.tensor(plan.local_cu, dtype=torch.int32, device="cuda")
            register_plan(local_cu, plan)
            x, w, dout = sim._inputs(cu[-1], C, seed=world * 7 + len(cu))
            ref_y, ref_dx, _ = sim._ref(cu, x, w, dout)
            cp_conv = make_cp_conv(sim._conv, transport_factory=lambda: transport, cp=world, rank=rank,
                                   site=f"{tag}.conv")

            def run(mode=None):
                leaf = x[rows].detach().clone().requires_grad_(True)
                wp = w.detach().clone().requires_grad_(True)
                if mode == "recompute":
                    with torch.no_grad(), cp_region("record"):
                        cp_conv(leaf, wp, local_cu)
                    with cp_region("replay"):
                        y = cp_conv(leaf, wp, local_cu)
                else:
                    y = cp_conv(leaf, wp, local_cu)
                y.backward(dout[rows])
                return y.detach(), leaf.grad, wp.grad

            y, dx, dw = run()
            y2, dx2, dw2 = run()
            y3, dx3, dw3 = run("recompute")
            claims[f"{tag}.exact_links"] = exact_links(plan, sim.W)
            claims[f"{tag}.fwd"] = bitwise_equal(y, ref_y[rows])
            claims[f"{tag}.dx"] = bitwise_equal(dx, ref_dx[rows])
            claims[f"{tag}.deterministic"] = all(bitwise_equal(a, b) for a, b in ((y2, y), (dx2, dx), (dw2, dw)))
            claims[f"{tag}.replay"] = all(bitwise_equal(a, b) for a, b in ((y3, y), (dx3, dx), (dw3, dw)))
    torch.cuda.synchronize()
    transport.flush()
    dist.barrier()
    failed = sorted(k for k, ok in claims.items() if not ok)
    print(f"CP-CONV-DX-NCCL world={world} rank={rank} claims={len(claims)} passed={len(claims) - len(failed)} "
          f"failed={failed}", flush=True)
    dist.destroy_process_group()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
