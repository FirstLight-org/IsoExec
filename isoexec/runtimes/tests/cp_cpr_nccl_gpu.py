"""Contiguous context parallelism of the sm90 CPR GDN trainer core over real NCCL point-to-point.

Run with ``torchrun --nproc-per-node N isoexec/runtimes/tests/cp_cpr_nccl_gpu.py`` (N = 2, 4 or 8; one
GPU per rank). Every rank runs the CPR core's context-parallel form (``gdn_cpr_sm90.integration.gdn_core_stateful``
through ``ops/gdn/cp.make_cp_gdn_core``, :class:`DistTransport` on the world group) on its own rows of packs
padded with ``integrations/verl/thd.padded_lengths(cut_align=64)``, and compares with the CP=1 core
(``gdn_cpr_sm90_core``) it runs itself on the whole pack, at the per-rank GDN head shapes of Qwen3.5-35B-A3B
(16 key / 32 value heads) and Qwen3.8-27B (16 / 48) under trainer TP 4 and TP 2:

* ``fwd``: the rank's output rows == CP=1's, bit for bit;
* ``bwd``: dq, dk, dv, da, db of the rank's rows == CP=1's, bit for bit;
* ``params``: dA_log, ddt_bias summed over the ranks in rank order within bf16 rounding of CP=1 (weight
  gradients are sums over tokens; a different token split sums them in a different order, and FLA's gate
  backward rounds each partial ddt_bias to bf16);
* ``deterministic``: a second run gives the same bits; ``replay``: a record/replay recompute gives the plain bits;
* ``frozen`` (35B TP4 shape): with only ``A_log``, only ``q``, only ``a, b, dt_bias`` or nothing trainable, every
  backward hand-off still pairs (a missing cotangent would leave a rank waiting: run under ``timeout``), frozen
  inputs get no gradient and the trainable ones' gradients are the all-trainable run's bits (parameters: within
  rounding of CP=1);
* ``layout``: ``select_cp_layout`` binds ``"contiguous"`` for an attention + GDN model at cp=N with the CPR
  kernel selected, and ``cp_cut_alignment`` is 64.

Prints one ``CP-CPR-NCCL`` line per rank (claims, passes, failures) and exits non-zero on any failed claim.
"""

from __future__ import annotations

import os
import sys

import torch
import torch.distributed as dist

SHAPES = {"35b-tp4": (4, 8), "35b-tp2": (8, 16), "27b-tp4": (4, 12), "27b-tp2": (8, 24)}
PACKS = {
    "mixed": [1104, 5200, 344, 2560, 7000, 16],
    "one_long": [16384],
    "many_short": [24, 400, 72, 1032, 8, 600, 2048, 104, 512, 1296],
}


def _layout_claims(world: int) -> dict[str, bool]:
    from torch import fx, nn

    import isoexec.nn as inn
    from isoexec.runtimes.context_parallel import cp_cut_alignment, select_cp_layout

    root = nn.Module()
    root.attn = inn.Attention(hidden=32, heads=4, kv_heads=2, head_dim=8, rope_theta=10000.0, eps=1e-6, device="cpu")
    root.gdn = inn.GDN(hidden=32, key_heads=2, value_heads=4, key_head_dim=8, value_head_dim=8, conv_kernel=4,
                       device="cpu")
    graph = fx.Graph()
    h, s = graph.placeholder("hidden"), graph.placeholder("seq")
    graph.output(graph.call_module("gdn", (graph.call_module("attn", (h, s)), s)))
    gm = fx.GraphModule(root, graph)
    return {"layout.contiguous": select_cp_layout(gm, cp=world) == "contiguous",
            "layout.cut_alignment_64": cp_cut_alignment(gm) == 64}


def main() -> int:
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    os.environ["ISOEXEC_GDN_KERNEL"] = "cpr"
    from isoexec.ops import _dispatch

    _dispatch.ARCH = "sm90"
    from isoexec.ops._testing import bitwise_equal
    from isoexec.ops.collectives.cp_contiguous import ContiguousPlan, register_plan
    from isoexec.ops.collectives.cp_transport import DistTransport, cp_region
    from isoexec.ops.gdn.cp import make_cp_gdn_core
    from isoexec.ops.gdn.gdn_cpr_sm90.integration import gdn_core_stateful, gdn_cpr_sm90_core
    from isoexec.ops.gdn.gdn_cpr_sm90.tests.test_cp_handoff_gpu import LEAVES, PARAMS, inputs, padded_cu

    transport = DistTransport(dist.group.WORLD)
    transport.warmup(torch.device("cuda"))
    claims: dict[str, bool] = dict(_layout_claims(world))
    for shape, (hk, hv) in sorted(SHAPES.items()):
        for name, lens in sorted(PACKS.items()):
            tag = f"{shape}.{name}"
            cu = padded_cu(lens, world)
            plan = ContiguousPlan.build(cu, world, rank)
            rows = slice(plan.lo, plan.lo + plan.local)
            local_cu = torch.tensor(plan.local_cu, dtype=torch.int32, device="cuda")
            register_plan(local_cu, plan)
            d = inputs(cu[-1], hk, hv, seed=world)

            ref = {n: d[n].detach().clone().requires_grad_(True) for n in LEAVES + PARAMS}
            ref_o = gdn_cpr_sm90_core(*(ref[n] for n in LEAVES + PARAMS), torch.tensor(cu, dtype=torch.int32,
                                      device="cuda"), cu_seqlens_cpu=torch.tensor(cu, dtype=torch.int32))
            ref_o.backward(d["do"])
            core = make_cp_gdn_core(gdn_core_stateful(), transport_factory=lambda: transport, cp=world, rank=rank,
                                    site=f"{tag}.core")

            def run(mode=None, train=LEAVES + PARAMS):
                leaves = {n: d[n][rows].detach().clone().requires_grad_(n in train) for n in LEAVES}
                params = {n: d[n].detach().clone().requires_grad_(n in train) for n in PARAMS}
                call = lambda: core(*(leaves[n] for n in LEAVES), params["A_log"], params["dt_bias"], local_cu)  # noqa: E731
                if mode == "recompute":
                    with torch.no_grad(), cp_region("record"):
                        call()
                    with cp_region("replay"):
                        o = call()
                else:
                    o = call()
                if o.requires_grad:
                    o.backward(d["do"][rows])
                return o.detach(), {**{n: t.grad for n, t in leaves.items()}, **{n: t.grad for n, t in params.items()}}

            def rank_sum_error(name, grad):   # rank-ordered sum of the per-rank partials (ordered_sum's order)
                parts = [torch.empty_like(grad) for _ in range(world)]
                dist.all_gather(parts, grad.contiguous())
                total = parts[0].clone()
                for p in parts[1:]:
                    total.add_(p)
                return (total - ref[name].grad).abs().max().item() / max(ref[name].grad.abs().max().item(), 1e-6)

            o, g = run()
            o2, g2 = run()
            o3, g3 = run("recompute")
            claims[f"{tag}.fwd"] = bitwise_equal(o, ref_o.detach()[rows])
            for n in LEAVES:
                claims[f"{tag}.bwd.d{n}"] = bitwise_equal(g[n], ref[n].grad[rows])
            for n in PARAMS:
                claims[f"{tag}.params.d{n}"] = rank_sum_error(n, g[n]) < 2e-2
            claims[f"{tag}.deterministic"] = bitwise_equal(o2, o) and all(bitwise_equal(g2[n], g[n]) for n in g)
            claims[f"{tag}.replay"] = bitwise_equal(o3, o) and all(bitwise_equal(g3[n], g[n]) for n in g)
            if shape == "35b-tp4":
                # Only some (or no) core inputs train: both ends of every link still agree on whether a cotangent
                # travels back. A missing send leaves the lower rank waiting in its backward (this script then
                # never prints: run it under ``timeout``); the trainable inputs' gradients still match CP=1.
                for label, train in (("A_log", ("A_log",)), ("q", ("q",)), ("ab_dt", ("a", "b", "dt_bias")),
                                     ("none", ())):
                    of, gf = run(train=train)
                    ok = bitwise_equal(of, o) and all(gf[n] is None for n in LEAVES + PARAMS if n not in train)
                    ok = ok and all(bitwise_equal(gf[n], g[n]) for n in LEAVES if n in train)
                    ok = ok and all(rank_sum_error(n, gf[n]) < 2e-2 for n in PARAMS if n in train)
                    claims[f"{tag}.frozen.{label}"] = bool(ok)
    torch.cuda.synchronize()
    transport.flush()
    dist.barrier()
    failed = sorted(k for k, ok in claims.items() if not ok)
    print(f"CP-CPR-NCCL world={world} rank={rank} claims={len(claims)} passed={len(claims) - len(failed)} "
          f"failed={failed}", flush=True)
    dist.destroy_process_group()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
