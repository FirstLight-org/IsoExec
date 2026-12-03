"""Real multi-GPU TP reduction of the low-bit recipe's wo_b (the MXFP8 codes path), one process per GPU:

    torchrun --standalone --nproc-per-node W \\
        isoexec/ops/attention/deepseek_v41_cache_sm100/tests/dist_lowbit_wob_tp_run.py [--ckpt DIR --layer 3]

Rank r of W holds wo_a's output groups ``[r G/W, (r+1) G/W)`` and wo_b's matching K columns (release E4M3 bytes with
their UE8M0 32x32 scales: the layer's own with ``--ckpt``, else random ones) and runs ``ops.output_projection_lowbit``
with ``Fp8Linear.codes`` (wo_b reads wo_a's E4M3 codes and UE8M0 words as produced) -> its FP32 subtree root. The
roots are reduced by every transport the actor recipe can take, and each result must equal, bit for bit, the TP = 1
program (all groups, the whole leaf tree on one rank, BF16) that every rank also runs:

* ``tp.DistributedReducer`` (rank-ordered NCCL all-gather + ``leaf_tree``);
* ``providers.ActorTPReducer`` prepared on the group: the symmetric-memory ``TreeReducer`` inside its scope, eager,
  and through a captured CUDA graph (codes path + tree) replayed on changed inputs;
* ``ActorTPReducer`` with the all-gather switch set (``force_all_gather``): the group's agreed all-gather form.

Prints one JSON line; exit status 1 on any mismatch."""
from __future__ import annotations

import argparse
import json
import os
import traceback

ROWS = (1, 37, 300, 2048)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--layer", type=int, default=3)
    args = ap.parse_args()

    import torch
    import torch.distributed as dist
    from torch import nn

    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=dev)
    W, R = dist.get_world_size(), dist.get_rank()
    group = dist.group.WORLD

    from isoexec.models.deepseek_v4_1_flash.providers import ActorTPReducer
    from isoexec.ops.attention.deepseek_v41_cache_sm100 import ops, tp
    from isoexec.ops.attention.deepseek_v41_cache_sm100 import woa_fp8_reference as WR
    from isoexec.ops.attention.deepseek_v41_cache_sm100.tests import _harness as h
    from isoexec.ops.collectives.detreduce_sm100.ops import TreeReducer
    from isoexec.ops.mm.deepseek_fp8_sm100.linear import Fp8Linear

    class Fp8(nn.Module):
        def __init__(self, codes, scale):
            super().__init__()
            self.weight = nn.Parameter(codes, requires_grad=False)
            self.scale = nn.Parameter(scale.view(torch.float8_e8m0fnu), requires_grad=False)

    cfg = h.native_cfg(hidden=5120, heads=64, index_topk=448, candidate_blocks=64)
    G, Rk, hid = cfg.o_groups, cfg.o_lora_rank, cfg.hidden_size
    if W > G or G % W:
        raise SystemExit(f"TP {W} does not divide the {G} output groups")
    if args.ckpt:
        from safetensors import safe_open
        idx = json.load(open(os.path.join(args.ckpt, "model.safetensors.index.json")))["weight_map"]
        pre = f"layers.{args.layer}.attn."
        t = {}
        for name in ("wo_a.weight", "wo_a.scale", "wo_b.weight", "wo_b.scale"):
            with safe_open(os.path.join(args.ckpt, idx[pre + name]), framework="pt", device=str(dev)) as fh:
                t[name] = fh.get_tensor(pre + name)
        wa, wa_sf = t["wo_a.weight"], t["wo_a.scale"].view(torch.uint8)
        wb, wb_sf = t["wo_b.weight"], t["wo_b.scale"].view(torch.uint8)
        source = f"{args.ckpt} layer {args.layer}"
    else:
        g = torch.Generator(device=dev).manual_seed(5)
        wa, wa_sf = ops._e4m3_blocks_32x32(torch.randn((G * Rk, 8 * 512), generator=g, device=dev) / 64)
        wb, wb_sf = ops._e4m3_blocks_32x32(torch.randn((hid, G * Rk), generator=g, device=dev) / 90)
        source = "synthetic"
    full = nn.Module()
    full.wo_a, full.wo_b = Fp8(wa, wa_sf), Fp8(wb, wb_sf)
    gl = G // W
    k0, k1 = R * G * Rk // W, (R + 1) * G * Rk // W
    shard = nn.Module()
    shard.wo_a = Fp8(wa[R * gl * Rk:(R + 1) * gl * Rk].contiguous(), wa_sf[R * gl * Rk // 32:(R + 1) * gl * Rk // 32])
    shard.wo_b = Fp8(wb[:, k0:k1].contiguous(), wb_sf[:, k0 // 32:k1 // 32].contiguous())
    lin = Fp8Linear()
    if getattr(lin, "codes", None) is None:
        raise SystemExit("Fp8Linear has no codes path")

    def inputs(rows, seed):
        g = torch.Generator(device=dev).manual_seed(seed)       # the same leaf output on every rank
        data = (torch.randn((rows, G, 4096), generator=g, device=dev) * 40).clamp(-448, 448).to(torch.float8_e4m3fn)
        sfb = torch.randint(112, 132, (rows, G, 128), generator=g, device=dev, dtype=torch.uint8)
        return data, sfb

    def tp1(data, sfb):
        rows = data.shape[0]
        return ops.output_projection_lowbit(full, (data, WR.pack_act_sf(sfb)), cfg, rows, lin, lin.dequant_fn, tp=1)

    def root(data, sfb):
        rows = data.shape[0]
        mine = (data[:, R * gl:(R + 1) * gl].contiguous(), WR.pack_act_sf(sfb[:, R * gl:(R + 1) * gl]))
        return ops.output_projection_lowbit(shard, mine, cfg, rows, lin, lin.dequant_fn, tp=W)

    checks, bad, errors = 0, [], []

    def same(name, got, want):
        nonlocal checks
        checks += 1
        if got.dtype != want.dtype or got.shape != want.shape or not torch.equal(got.view(torch.int16),
                                                                                 want.view(torch.int16)):
            bad.append(name)

    gather = tp.DistributedReducer(group)
    tree = ActorTPReducer(TreeReducer(group), tp.DistributedReducer(group)).prepare(dev)
    forced = ActorTPReducer(TreeReducer(group), tp.DistributedReducer(group))
    forced.force_all_gather = True
    forced.prepare(dev)
    transports = {"actor_tree_local": tree.tree_local, "forced_tree_local": forced.tree_local}
    if not tree.tree_local or forced.tree_local:
        bad.append(f"transport agreement: {transports}")
    try:
        with torch.no_grad():
            for rows in ROWS:
                data, sfb = inputs(rows, 1000 + rows)
                want = tp1(data, sfb)
                r = root(data, sfb)
                if r.dtype != torch.float32 or want.dtype != torch.bfloat16:
                    bad.append(f"rows={rows}: root {r.dtype}, TP=1 {want.dtype}")
                same(f"rows={rows} all-gather", gather.gather_sum(r), want)
                with tree.scope():
                    transports[rows] = tree.transport()
                    same(f"rows={rows} actor ({transports[rows]})", tree.gather_sum(r), want)
                same(f"rows={rows} actor forced all-gather", forced.gather_sum(r), want)
            # captured codes path + tree reduction, replayed on changed inputs
            rows = 300
            data, sfb = inputs(rows, 7)
            side = torch.cuda.Stream(dev)
            graph = torch.cuda.CUDAGraph()
            with tree.execution_scope(capture=True):
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    tree.gather_sum(root(data, sfb))
                    with torch.cuda.graph(graph, stream=side):
                        captured = tree.gather_sum(root(data, sfb))
                torch.cuda.current_stream().wait_stream(side)
            for k in range(3):
                d2, s2 = inputs(rows, 50 + k)
                data.copy_(d2)
                sfb.copy_(s2)
                with tree.execution_scope():
                    graph.replay()
                torch.cuda.synchronize(dev)
                same(f"graph replay {k}", captured, tp1(d2, s2))
    except Exception as exc:  # noqa: BLE001
        errors.append(f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
    torch.cuda.synchronize(dev)
    res = [None] * W
    dist.all_gather_object(res, (checks, bad, errors, transports))
    ok = all(not b and not e for _, b, e, _ in res)
    if R == 0:
        print(json.dumps({"world": W, "source": source, "pass": ok,
                          "per_rank": [{"checks": c, "bad": b, "errors": e, "transports": t} for c, b, e, t in res]}),
              flush=True)
    dist.destroy_process_group()
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
