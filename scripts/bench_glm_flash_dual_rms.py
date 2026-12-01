"""Measure both Q/KV-A normalization calls on released weights and a real pitched projection."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
from bench_glm_flash_sparse import capture, device_occupancy

from isoexec.models.glm5_3_flash import config, layers
from isoexec.models.glm5_3_flash.attention import _rms
from isoexec.ops.norms.norms_sm100 import ops


@torch.inference_mode()
def main():
    from vllm.models.common.ops import fused_q_kv_rmsnorm

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--rows", nargs="+", type=int, required=True)
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--replays", type=int, default=24)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    g = config.geometry(json.loads((args.checkpoint / "config.json").read_text()))
    ck = layers.Checkpoint(args.checkpoint)
    prefix = "model.language_model.layers.3.self_attn."
    q_w, k_w = (ck.get(prefix + n + ".weight") for n in ("q_a_layernorm", "kv_a_layernorm"))
    fused = torch.cat([ck.get(prefix + n + ".weight") for n in ("q_a_proj", "kv_a_proj_with_mqa")])
    ck.close()
    widths = (len(q_w), len(k_w))
    assert fused.shape == (sum(widths), g.hidden) and fused.dtype == torch.bfloat16
    occupied = device_occupancy()
    result = dict(
        checkpoint=str(args.checkpoint),
        widths=widths,
        gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
        scope="one physical GPU, stock GLM sparse layer 3 BF16 normalized Q/KV-A; projection outside timing",
        runs=[],
    )
    for rows in args.rows:
        rng = torch.Generator(device="cuda").manual_seed(38374)
        x = torch.randn(rows, g.hidden, device="cuda", dtype=torch.bfloat16, generator=rng)
        packed = torch.nn.functional.linear(x, fused)
        q, k = packed.split(widths, dim=-1)
        weights = q_w, k_w, g.rms_norm_eps
        functions = dict(
            native=lambda: fused_q_kv_rmsnorm(q, k, *weights),
            prior=lambda: (_rms(q, q_w, g.rms_norm_eps), _rms(k, k_w, g.rms_norm_eps)),
            dual=lambda: ops.dual_rms_norm_round_scale(q, k, *weights),
        )
        graphs = {name: capture(fn) for name, fn in functions.items()}
        err = []
        for sign in (1, -1):
            packed.mul_(sign)
            for graph, _ in graphs.values():
                graph.replay()
            torch.cuda.synchronize()
            for i in range(2):
                y = graphs["dual"][1][i]
                old = graphs["prior"][1][i]
                native = graphs["native"][1][i]
                if not torch.equal(y.view(torch.int16), old.view(torch.int16)):
                    raise AssertionError("dual != prior")
                e = ((native.float() - y.float()).norm() / y.float().norm().clamp_min(1e-30)).item()
                if not e < 0.015:
                    raise AssertionError(e)
                err.append(e)
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        samples = {n: [] for n in graphs}
        names = list(graphs)
        clean = []
        for i in range(args.rounds):
            busy = occupied()
            for name in names[i % 3 :] + names[: i % 3]:
                start.record()
                for _ in range(args.replays):
                    graphs[name][0].replay()
                end.record()
                end.synchronize()
                samples[name].append(start.elapsed_time(end) * 1000 / args.replays)
            clean.append(not (busy or occupied()))
        med = {
            name: median(v for v, ok in zip(sample, clean) if ok) if any(clean) else None
            for name, sample in samples.items()
        }
        result["runs"].append(
            dict(
                rows=rows,
                median_us=med,
                raw_us=samples,
                clean=clean,
                native_relative_l2=err,
                equal_output_words=2 * packed.numel(),
                q_stride=q.stride(),
                kv_stride=k.stride(),
            )
        )
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(rows, med, flush=True)


if __name__ == "__main__":
    main()
