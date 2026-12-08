#!/usr/bin/env python3
"""Native Megatron-Core GDN host syncs: stock vs sync-free GDN in one native process, plus an IsoExec reference.

Teacher-forced forward over the hetero trace bundle (score.py's packing and model builders), one GPU (TP1).

  native: passes alternate between the stock GDN layer and the same layer with its packed-THD input checks
          removed (_GDNBase._resolve_cu_seqlens -> no checks; the torch.equal(cu_seqlens_q, cu_seqlens_kv)
          assert dropped from GatedDeltaNet.forward_pre_attn_and_core_attn). Nothing else changes.
  enabled: IsoExec's trainer forward (reference timing only).

Every pass records per-forward times (device-synchronised around the forward only), an exact integer
fingerprint of every logits tensor and the sha256 of the sampled-token fp32 logprobs. A census pass counts the
synchronising CUDA ops per forward by call site (torch.cuda.set_sync_debug_mode). NVTX ranges mark passes and
forwards for Nsight Systems.

  xsync.py --mode native|enabled --model CKPT --bundle B --out result.json --configs seqs:2,seqs:8,tokens:4096
           [--repeats 3] [--census-packs 8] [--limit N]
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import inspect
import json
import os
import re
import sys
import textwrap
import time
import traceback
import warnings
from pathlib import Path

HT = Path(__file__).resolve().parents[1]  # examples/hetero_trace
sys.path.insert(0, str(HT))

import numpy as np  # noqa: E402

import bundle  # noqa: E402
import isolation  # noqa: E402
import score  # noqa: E402


def plan(arrays, spec: str, align: int, limit: int | None):
    kind, n = spec.split(":")
    n = int(n)
    pl, gl = np.diff(arrays["prompt_offsets.npy"]), np.diff(arrays["generated_offsets.npy"])
    count = len(pl) if limit is None else min(limit, len(pl))
    if kind == "tokens":
        return score.plan_packs(pl, gl, budget=n, align=align, limit=limit)
    assert kind == "seqs"
    packs = []
    for i in range(0, count, n):
        seqs = list(range(i, min(i + n, count)))
        starts, lengths, total = [], [], 0
        for s in seqs:
            length = int(pl[s]) + int(gl[s]) - 1
            starts.append(total)
            lengths.append(length)
            total += -(-length // align) * align
        packs.append(score.Pack(tuple(seqs), tuple(starts), tuple(lengths), total))
    return packs


class GdnPatch:
    """Toggle between Megatron-Core's stock GDN packed-THD checks and none (class attributes, all instances)."""

    def __init__(self):
        from megatron.core.ssm.gated_delta_net import common as C
        from megatron.core.ssm.gated_delta_net import gdn as G

        self.C, self.G = C, G
        self.stock_resolve = C._GDNBase.__dict__["_resolve_cu_seqlens"]
        self.stock_fwd = G.GatedDeltaNet.__dict__["forward_pre_attn_and_core_attn"]
        src = textwrap.dedent(inspect.getsource(self.stock_fwd))
        new, n = re.subn(r"\n( *)assert torch\.equal\(cu_seqlens_q, cu_seqlens_kv\), \(.*?\n\1\)\n", "\n", src,
                         flags=re.S)
        if n != 1 or "torch.equal" in new or "super(" in new:
            raise RuntimeError(f"could not drop the torch.equal assert (matches={n})")
        self.removed_lines = len(src.splitlines()) - len(new.splitlines())
        ns: dict = {}
        exec(compile(new, f"{G.__file__}[no-sync]", "exec"), G.__dict__, ns)
        self.nosync_fwd = ns["forward_pre_attn_and_core_attn"]

        def nosync_resolve(self_, cu_seqlens_padded, cu_seqlens_actual, total_seq_len, name, cp_size: int = 1):
            return cu_seqlens_padded if cu_seqlens_padded is not None else cu_seqlens_actual

        self.nosync_resolve = nosync_resolve

    def set(self, nosync: bool):
        self.C._GDNBase._resolve_cu_seqlens = self.nosync_resolve if nosync else self.stock_resolve
        self.G.GatedDeltaNet.forward_pre_attn_and_core_attn = self.nosync_fwd if nosync else self.stock_fwd


def fingerprint(logits, rows, targets):
    """(exact int64 fingerprint of the bf16 logits bits, fp32 sampled-token logprobs)."""
    import torch

    x = logits[0]
    t, v = x.shape
    dev = x.device
    width = v * x.element_size() // 2  # int16 words per row, whatever the logits dtype
    colw = (torch.arange(width, device=dev, dtype=torch.int64) * 2654435761 + 12345) % 2147483647
    acc = torch.zeros((), dtype=torch.int64, device=dev)
    for r0 in range(0, t, 256):
        r1 = min(r0 + 256, t)
        bits = x[r0:r1].contiguous().view(torch.int16).to(torch.int64)
        roww = (torch.arange(r0, r1, device=dev, dtype=torch.int64) * 40503 + 7) % 2147483647
        acc += ((bits * colw).sum(1) * roww).sum()
    lps = []
    for c0 in range(0, int(rows.numel()), 512):
        z = x[rows[c0:c0 + 512]].float()
        lps.append(torch.log_softmax(z, -1).gather(1, targets[c0:c0 + 512].unsqueeze(1)).squeeze(1))
    return int(acc.item()), torch.cat(lps)


def frames_key(stack) -> str:
    keep = [f for f in stack if "/torch/" not in f.filename and "warnings" not in f.filename
            and not f.filename.endswith("xsync.py")]
    tail = keep[-3:]
    return " <- ".join(f"{Path(f.filename).parent.name}/{Path(f.filename).name}:{f.lineno}" for f in reversed(tail))


def run(args) -> int:
    import torch
    import torch.distributed as dist

    nvtx = torch.cuda.nvtx
    native = args.mode == "native"
    if native:
        isolation.assert_native_clean("xsync (start)")
    manifest, arrays = bundle.read(args.bundle)
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    score.init_distributed(1)
    configs = args.configs.split(",")
    plans = {c: plan(arrays, c, 1, args.limit) for c in configs}
    longest = -(-max(p.total for ps in plans.values() for p in ps) // 128) * 128
    t0 = time.perf_counter()
    if native:
        model, build_info = score.build_native(args.model, 1, False)
    else:
        model, build_info = score.build_enabled(args.model, 1, False, longest)
    build_s = time.perf_counter() - t0
    inner = score.unwrap(model)
    classes = collections.Counter(type(m).__module__ + "." + type(m).__qualname__ for m in inner.modules())
    gdn_classes = {k: v for k, v in classes.items() if "elta" in k or "GDN" in k}
    patch = GdnPatch() if native else None
    variants = ["stock", "nosync"] if native else ["isoexec"]

    def one_pass(cfg, variant, *, census=False, npacks=None):
        if patch is not None:
            patch.set(variant == "nosync")
        packs = plans[cfg] if npacks is None else plans[cfg][:npacks]
        times, cpu, fps, lps = [], [], [], []
        sites = collections.Counter()
        load = os.getloadavg()[0]
        nvtx.range_push(f"pass:{cfg}:{variant}{':census' if census else ''}")
        for pack in packs:
            data = score.pack_arrays(pack, arrays)
            ids, params = score.packed_inputs(pack, data, device)
            rows = torch.from_numpy(data["rows"]).to(device)
            targets = torch.from_numpy(data["targets"]).to(device)
            torch.cuda.synchronize()
            if census:
                def show(message, category, filename, lineno, file=None, line=None):
                    if "synchroniz" in str(message):
                        sites[frames_key(traceback.extract_stack()[:-1])] += 1
                with warnings.catch_warnings():
                    warnings.simplefilter("always")
                    warnings.showwarning = show
                    torch.cuda.set_sync_debug_mode("warn")
                    with torch.no_grad():
                        logits = model(ids, None, None, packed_seq_params=params)
                    torch.cuda.set_sync_debug_mode("default")
                torch.cuda.synchronize()
            else:
                nvtx.range_push("fwd")
                s = time.perf_counter()
                with torch.no_grad():
                    logits = model(ids, None, None, packed_seq_params=params)
                cpu.append(time.perf_counter() - s)  # host returns once every kernel is enqueued
                torch.cuda.synchronize()
                times.append(time.perf_counter() - s)
                nvtx.range_pop()
            logits_dtype = str(logits.dtype)
            with torch.no_grad():
                fp, lp = fingerprint(logits, rows, targets)
            fps.append(fp)
            lps.append(lp.cpu().numpy())
            del logits
        nvtx.range_pop()
        tokens = sum(p.total for p in packs)
        lp_all = np.concatenate(lps).astype("<f4")
        out = {"config": cfg, "variant": variant, "forwards": len(packs), "tokens": tokens, "load1": load,
               "logits_dtype": logits_dtype,
               "fingerprints_sha256": hashlib.sha256(json.dumps(fps).encode()).hexdigest(),
               "logprobs_sha256": hashlib.sha256(lp_all.tobytes()).hexdigest()}
        if census:
            out["syncs_per_forward"] = sum(sites.values()) / len(packs)
            out["sites_per_forward"] = {k: v / len(packs) for k, v in sites.most_common()}
        else:
            out.update(forward_s_total=sum(times), tokens_per_s=tokens / sum(times),
                       forward_ms_median=1e3 * float(np.median(times)), forward_ms=[1e3 * x for x in times],
                       host_ms_median=1e3 * float(np.median(cpu)), host_ms=[1e3 * x for x in cpu])
        print(json.dumps({k: v for k, v in out.items() if k not in ("forward_ms", "sites_per_forward")}),
              flush=True)
        return out

    results = {"mode": args.mode, "device": torch.cuda.get_device_name(), "build_s": build_s,
               "gdn_classes": gdn_classes, "build": build_info, "passes": [], "census": []}
    if patch is not None:
        results["patch_removed_lines"] = patch.removed_lines
    order = {1: ["stock", "nosync"], 2: ["nosync", "stock"]}
    for cfg in configs:
        for variant in variants:  # full warm-up passes: every packed length autotuned before timing
            one_pass(cfg, variant, npacks=args.warmup_packs)
        for variant in variants:
            results["census"].append(one_pass(cfg, variant, census=True, npacks=args.census_packs))
        for r in range(args.repeats):
            seq = order[1 + r % 2] if native else variants
            for variant in seq:
                results["passes"].append(one_pass(cfg, variant))
    Path(args.out).write_text(json.dumps(results, indent=1, default=str))
    dist.destroy_process_group()
    print(f"wrote {args.out}", flush=True)
    return 0


def launch(args, argv) -> int:
    manifest, _ = bundle.read(args.bundle)
    iso_env = None
    if args.mode == "enabled":
        iso_env = isolation.enabled_setup(args.model, manifest["engine"]["function_flags"])["env"]
    env = isolation.launch_env(args.mode, iso_env)
    env.update(CUDA_DEVICE_MAX_CONNECTIONS="1", OMP_NUM_THREADS=env.get("OMP_NUM_THREADS", "8"))
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes", "1", "--nproc-per-node", "1",
           str(Path(__file__).resolve()), *argv]
    if args.nsys:
        cmd = [args.nsys_bin, "profile", "--trace=cuda,nvtx,osrt", "--sample=none", "--cpuctxsw=none",
               "--force-overwrite=true", "-o", args.nsys, *cmd]
    os.execve(cmd[0], cmd, env)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=("native", "enabled"))
    p.add_argument("--model", required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--configs", default="seqs:2,seqs:8")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--census-packs", type=int, default=8)
    p.add_argument("--warmup-packs", type=int, default=None, help="packs per warm-up pass (default all)")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--nsys", default=None, help="Nsight Systems output prefix (launcher wraps torchrun)")
    p.add_argument("--nsys-bin", default="/usr/local/cuda-13.0/bin/nsys")
    args = p.parse_args()
    if os.environ.get(isolation.STAGE_ENV) != "run":
        argv = [a for a in sys.argv[1:]]
        if args.nsys:  # the profiled child must not wrap itself again
            i = argv.index("--nsys")
            del argv[i:i + 2]
        return launch(args, argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
