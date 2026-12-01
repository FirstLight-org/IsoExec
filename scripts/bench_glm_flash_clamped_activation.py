"""Measure the elementwise training work between the two real dense projections on one device."""

import argparse
from hashlib import sha256
import inspect
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import torch
from bench_glm_flash_bf16_dense import checkpoint_metadata, training_spec
from bench_glm_flash_sparse import device_occupancy

from isoexec.models.glm5_3_flash import config, layers, seams
from isoexec.ops.moe.shared.clamped_rows import swiglu_parts_training


class ProjectionBoundary(torch.nn.Module):
    def forward(self, x):
        return x, None


def native_activation(geom, tp):
    from megatron.core import parallel_state
    from megatron.core.transformer.mlp import MLP

    # Only the local activation is measured. FC1 and FC2 are scope boundaries.
    with patch.object(parallel_state, "get_pipeline_model_parallel_rank", return_value=0):
        cfg, spec = training_spec(geom, tp, 0)
    if cfg.use_te_activation_func or cfg.bias_activation_fusion or cfg.activation_func_clamp_value != 10.0:
        raise ValueError("unexpected activation in the pinned native GLM dense trainer")
    if getattr(getattr(spec, "func", None), "__self__", None) is not MLP:
        raise ValueError(f"unexpected native MLP class {spec!r}")
    module = SimpleNamespace(
        config=cfg,
        activation_func=cfg.activation_func,
        linear_fc1=ProjectionBoundary(),
        linear_fc2=ProjectionBoundary(),
    )
    return lambda packed: MLP.forward(module, packed)[0], sha256(inspect.getsource(MLP.forward).encode()).hexdigest()


def run(args, rows, geom, ck, native, occupied):
    width = geom.intermediate_size // args.logical_tp
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    x = torch.randn(rows, geom.hidden, generator=gen, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(rows, width, generator=gen, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        gu = []
        for name in ("gate_proj", "up_proj"):
            w = ck.get(f"model.language_model.layers.0.mlp.{name}.weight")[:width]
            gu.append(torch.nn.functional.linear(x, w))
        packed = torch.cat(gu, dim=-1).requires_grad_()
        gate, up = (v.requires_grad_() for v in gu)
    arms = {
        "megatron": (lambda: native(packed), (packed,)),
        "prior_isoexec": (lambda: seams.Bf16MasterProjections._swiglu(gate, up), (gate, up)),
        "fused_isoexec": (lambda: swiglu_parts_training(gate, up), (gate, up)),
    }
    values = {}
    for name, (fn, params) in arms.items():
        y = fn()
        grad = torch.autograd.grad(y, params, dy)
        if name == "megatron":
            grad = grad[0].chunk(2, -1)
        values[name] = (y.detach(), *grad)
        torch.cuda.synchronize()
    native_relative_l2 = {}
    for key, a, b, c in zip(
        ("y", "dGate", "dUp"), values["prior_isoexec"], values["fused_isoexec"], values["megatron"], strict=True
    ):
        if not torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)):
            raise AssertionError(f"fused and prior IsoExec differ for {key}")
        native_relative_l2[key] = ((c.float() - b.float()).norm() / c.float().norm().clamp_min(1e-20)).item()
        if not native_relative_l2[key] < 0.05:
            raise AssertionError((key, native_relative_l2[key]))
    rounds = {name: {"fwd": [], "bwd": []} for name in arms}
    clean = []
    for i in range(args.rounds):
        names = list(arms)
        busy = occupied()
        for name in names[i % len(names) :] + names[: i % len(names)]:
            fn, params = arms[name]
            torch.cuda.synchronize()
            start = perf_counter_ns()
            y = fn()
            torch.cuda.synchronize()
            middle = perf_counter_ns()
            grad = torch.autograd.grad(y, params, dy)
            torch.cuda.synchronize()
            end = perf_counter_ns()
            rounds[name]["fwd"].append((middle - start) / 1000)
            rounds[name]["bwd"].append((end - middle) / 1000)
        clean.append(not (busy or occupied()))
    med = {
        name: {
            phase: median(v for v, ok in zip(vals, clean, strict=True) if ok) if any(clean) else None
            for phase, vals in item.items()
        }
        for name, item in rounds.items()
    }
    return dict(
        rows=rows,
        logical_tp=args.logical_tp,
        local_width=width,
        seed=args.seed,
        scope="single-device local activation with cutoff FC1/FC2",
        checked_bf16_words=3 * rows * width,
        native_relative_l2=native_relative_l2,
        exact_gate_endpoint=(gate == 10).sum().item(),
        exact_up_endpoints=(up.abs() == 10).sum().item(),
        round_us=rounds,
        clean=clean,
        median_us=med,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--skyrl-source", type=Path, required=True)
    p.add_argument("--rows", type=int, nargs="+", default=[37, 128, 389, 1024, 1536])
    p.add_argument("--logical-tp", type=int, choices=(1, 2, 4, 8), default=4)
    p.add_argument("--seed", type=int, default=10493)
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--check-host", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    sys.path[:0] = [str(args.skyrl_source.resolve()), str((args.skyrl_source / "skyrl-gym").resolve())]
    geom = config.geometry(json.loads((args.checkpoint / "config.json").read_text()))
    ck = layers.Checkpoint(args.checkpoint)
    checkpoint_metadata(ck, geom, 0)
    native, source_hash = native_activation(geom, args.logical_tp)
    if args.check_host:
        packed = torch.tensor([[10.0, -10.0, 3.0, -10.0, 8.0, 0.0]], dtype=torch.bfloat16, requires_grad=True)
        y = native(packed)
        torch.autograd.grad(y, packed, torch.ones_like(y))
        print("Megatron dense activation and VJP on BF16 CPU", source_hash)
        return
    if not args.output or min(*args.rows, args.rounds) < 1:
        p.error("an output path and positive row/round counts are required")
    torch.cuda.set_device(0)
    occupied = device_occupancy()
    data = dict(
        megatron_forward_sha256=source_hash,
        torch_version=torch.__version__,
        device_uuid=str(torch.cuda.get_device_properties(0).uuid),
        runs=[],
    )
    for rows in args.rows:
        reading = run(args, rows, geom, ck, native, occupied)
        data["runs"].append(reading)
        args.output.write_text(json.dumps(data, indent=2) + "\n")
        print(rows, reading["median_us"], flush=True)
    ck.close()


if __name__ == "__main__":
    main()
