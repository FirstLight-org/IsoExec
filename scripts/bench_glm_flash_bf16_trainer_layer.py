"""Per-layer trainer forward / backward of released GLM-5.3-Flash BF16 layers as one rank of the 4-node recipe.

    inputs   real activations of the released first layers for ``S = ep / tp`` GSM8K-packed sequences of each token
             count (one TP 1 model; separate process so its kernels do not enter a measured JIT cache)
    run      for each layer and token count: the rank's no-grad forward (the logprob pass) and its forward +
             backward (the training pass), with ``--jit-report`` the DeepGEMM / Triton / extension cache entries
             each phase added; with ``--rounds`` the timings (CUDA events, medians)

The rank and its stand-in transports: ``glm_flash_bf16_trainer_layer``.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glm_flash_bf16_trainer_layer as tl  # noqa: E402


def cache_entries():
    """Compiled artefacts currently in the process's caches (DeepGEMM JIT, Triton, torch extensions)."""
    from isoexec.ops import prebuilt_env

    root = prebuilt_env.cache_root()
    out = {}
    dg = [Path(p) for p in os.environ.get("ISOEXEC_DG_JIT_CACHE_DIR", str(root / "dg-jit")).split(":")]
    out["dg"] = {e.name for d in dg if (d / "cache").is_dir() for e in (d / "cache").iterdir()}
    tri = Path(os.environ.get("TRITON_CACHE_DIR", str(root / "triton")))
    out["triton"] = {e.name for e in tri.iterdir()} if tri.is_dir() else set()
    ext = root / "ext"
    out["ext"] = {f"{a.name}/{b.name}" for a in ext.iterdir() if a.is_dir() for b in a.iterdir()} if ext.is_dir() else set()
    tx = Path(os.environ.get("TORCH_EXTENSIONS_DIR", ""))
    out["torch_ext"] = {e.name for e in tx.rglob("*.so")} if tx.is_dir() else set()
    from isoexec.core.paths import pik_cache_dir

    pik = pik_cache_dir()
    out["pik"] = {str(e.relative_to(pik)) for e in pik.rglob("*.so")} if pik.is_dir() else set()
    return out


def added(before, after):
    return {k: sorted(after[k] - before.get(k, set())) for k in after if after[k] - before.get(k, set())}


def make_inputs(args):
    ids_all, streams_all, moe_all = [], {}, []
    for t in args.tokens:
        ids = tl.sequences(args.prompts, args.ep // args.tp, t)
        streams, moe = tl.layer_inputs(args.slice, ids, set(args.layers), args.moe_layer)
        for layer, s in streams.items():
            streams_all[f"streams.{layer}.{t}"] = s.cpu().contiguous()
        moe_all.append((t, moe.cpu().contiguous()))
        ids_all.append((t, ids))
    from safetensors.torch import save_file

    tensors = dict(streams_all)
    tensors.update({f"moe.{t}": m for t, m in moe_all})
    tensors.update({f"ids.{t}": i.contiguous() for t, i in ids_all})
    save_file(tensors, str(args.output), metadata={"slice": str(args.slice), "moe_layer": str(args.moe_layer),
                                                    "tp": str(args.tp), "ep": str(args.ep)})
    print(json.dumps({"inputs": str(args.output), "keys": sorted(tensors)}), flush=True)


class Layer:
    def __init__(self, args, geom, dep, layer, inputs):
        self.layer, self.geom = layer, geom
        bw = tl.load_block(args.checkpoint if layer >= 4 else args.slice, geom, layer, ep=args.ep)
        self.bw = tl.shard_block(bw, geom, layer, args.tp)
        self.params = tl.make_trainable(self.bw)
        self.hooks = tl.attach_main_grads(self.params)
        self.args, self.dep, self.inputs = args, dep, inputs
        self.moe = geom.mlp_layers[layer] != "dense"

    def block(self, t):
        rows = lids = None
        if self.moe:
            rows, lids, _ = tl.ep_world(self.inputs[f"moe.{t}"].cuda(), self.bw.ffn, self.args.tp, self.args.ep,
                                        self.geom)
        return tl.build(self.geom, self.dep, self.bw, self.layer, tp=self.args.tp, ep=self.args.ep,
                        peer_rows=rows, peer_lids=lids), rows

    def calls(self, t):
        from isoexec.models.glm5_3_flash.model import Packed

        block, rows = self.block(t)
        streams = self.inputs[f"streams.{self.layer}.{t}"][0].cuda()
        seq = Packed(torch.ones((1, t), dtype=torch.bool, device="cuda"))
        cot = torch.randn(streams.shape, generator=torch.Generator(device="cuda").manual_seed(t), device="cuda",
                          dtype=torch.bfloat16)

        def forward():
            with torch.no_grad():
                return block.forward_train(streams, seq)

        def train():
            x = streams.detach().requires_grad_(True)
            out = block.forward_train(x, seq)
            out.backward(cot)
            return x.grad

        received = sum(int(r.shape[0]) for r in rows) if rows is not None else 0
        return forward, train, received


def run(args):
    from safetensors.torch import load_file

    geom = tl.geometry(args.checkpoint)
    from isoexec.models.glm5_3_flash import config as gcfg

    dep = gcfg.Deployment.load(args.deployment)
    inputs = load_file(str(args.inputs))
    records = []
    for layer in args.layers:
        lay = Layer(args, geom, dep, layer, inputs)
        for t in args.tokens:
            forward, train, received = lay.calls(t)
            rec = {"layer": layer, "kind": f"{geom.layers[layer]}+{geom.mlp_layers[layer]}", "tokens": t,
                   "owner_rows": received, "tp": args.tp, "ep": args.ep}
            for name, fn in (("forward", forward), ("train", train)):
                before = cache_entries()
                t0 = time.time()
                fn()
                torch.cuda.synchronize()
                rec[f"{name}_first_s"] = round(time.time() - t0, 3)
                if args.jit_report:
                    rec[f"{name}_added"] = added(before, cache_entries())
                if args.rounds:
                    times = []
                    for _ in range(args.rounds):
                        samples = []
                        for _ in range(args.replays):
                            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                            torch.cuda.synchronize()
                            a.record()
                            fn()
                            b.record()
                            torch.cuda.synchronize()
                            samples.append(a.elapsed_time(b) * 1000)
                        times.append(statistics.median(samples))
                    rec[f"{name}_us"] = round(statistics.median(times), 1)
                    rec[f"{name}_rounds_us"] = [round(v, 1) for v in times]
            print(json.dumps(rec), flush=True)
            records.append(rec)
        for h in lay.hooks:
            h.remove()
        del lay
        torch.cuda.empty_cache()
    if args.output:
        args.output.write_text("\n".join(json.dumps(r) for r in records) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("inputs", "run"))
    ap.add_argument("--checkpoint", type=Path, default=Path("/var/tmp/akj2-glm53/GLM-5.3-Flash-BF16"))
    ap.add_argument("--slice", type=Path, default=Path("/tmp/akj2-glm53-rollout-20261201/GLM-5.3-Flash-BF16-L4"))
    ap.add_argument("--prompts", type=Path, default=Path("/tmp/akj2-glm53-rollout-20261201/public-gsm8k-tokens.json"))
    ap.add_argument("--deployment", type=Path, default=tl.DEPLOYMENT)
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 3, 4])
    ap.add_argument("--moe-layer", type=int, default=3)
    ap.add_argument("--tokens", type=int, nargs="+", default=[512])
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--ep", type=int, default=32)
    ap.add_argument("--inputs", type=Path)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--jit-report", action="store_true")
    ap.add_argument("--rounds", type=int, default=0)
    ap.add_argument("--replays", type=int, default=3)
    args = ap.parse_args(argv)
    if args.mode == "inputs":
        make_inputs(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
