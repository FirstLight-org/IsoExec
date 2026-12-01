"""Check real mHC parameter gradients, FP32 AdamW state and graph replay over multiple updates."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from unittest.mock import patch

import torch

from isoexec.models.glm5_3_flash import config, layers, runtime
from isoexec.models.glm5_3_flash.attention import _rms
from isoexec.ops.mm.mm_sm100 import segments
from isoexec.ops.residual.mhc_sm100.tests.test_policy_split import oracle


def exact(left, right, label):
    if left.shape != right.shape or left.dtype != right.dtype:
        raise AssertionError(f"{label}: incompatible shape or dtype")
    a = left.detach().contiguous().view(-1).view(torch.uint8)
    b = right.detach().contiguous().view(-1).view(torch.uint8)
    if not torch.equal(a, b):
        raise AssertionError(f"{label}: {torch.count_nonzero(a != b).item()} different bytes")


def registered(ck, geom, dep, layer_index, site):
    module = runtime.GlmLayer(geom, dep, layer_index)
    key = f"model.language_model.layers.{layer_index}"
    w = layers.MhcWeights.from_checkpoint(ck, f"{key}.hc_{site}")
    values = {}
    for name, source in w.trainable().items():
        path = f"hc_{site}_{name}"
        value = torch.nn.Parameter(source.to(dtype=module.get_parameter(path).dtype).clone())
        setattr(module, path, value)
        values[name] = module.get_parameter(path)
    norm = "input_layernorm" if site == "attn" else "post_attention_layernorm"
    norm_holder = module.get_submodule(norm)
    norm_holder.weight = torch.nn.Parameter(ck.get(f"{key}.{norm}.weight").clone())
    values["norm"] = module.get_parameter(f"{norm}.weight")
    return values


def values(params):
    return layers.MhcWeights(params["fn"], params["base"], params["scale"])


def independent_split(x, fn, scale, base, region, *, rms_eps, eps, iters, stats):
    pre, post, comb, col, root, rs = oracle(x, layers.MhcWeights(fn, base, scale), region)
    return (pre, post, comb, col, (root, rs)) if stats else (pre, post, comb, col)


def run(ck, geom, dep, layer_index, site, rows, steps):
    # The independent oracle has its own projection launcher and stage
    # layout, using exactly this checkpoint's norm epsilons and 20 iterations.
    assert (geom.rms_norm_eps, geom.hc_eps, geom.hc_sinkhorn_iters) == (1e-5, 1e-6, 20)
    region = segments.Region(24, 128)
    operands = [registered(ck, geom, dep, layer_index, site) for _ in range(2)]
    mains = [{name: torch.nn.Parameter(p.detach().float().clone()) for name, p in group.items()} for group in operands]
    opts = [torch.optim.AdamW(group.values(), lr=1e-5, foreach=False, fused=False) for group in mains]
    # Both arms keep the same FP32 mains and round each registered model
    # parameter to its established public dtype when publishing an update.
    gen = torch.Generator(device="cuda").manual_seed(2193 + layer_index)
    x = torch.randn(rows, 4, geom.hidden, device="cuda", generator=gen).bfloat16()
    fixed = x.clone()
    actual = operands[0]
    with torch.no_grad():
        layers.mhc_split_norm(fixed, values(actual), geom, actual["norm"], region)
        torch.cuda.synchronize()
        replay = torch.cuda.CUDAGraph()
        with torch.cuda.graph(replay):
            captured = layers.mhc_split_norm(fixed, values(actual), geom, actual["norm"], region)
    result = []
    for step in range(steps):
        # Gradients are generated from true mHC outputs on the registered
        # parameters in both arms. Only the oracle's projection/saved stats
        # are replaced. The regular public adjoint runs for both.
        xs = [x.clone().requires_grad_() for _ in operands]
        outputs = []
        for arm, (group, activation) in enumerate(zip(operands, xs)):
            context = patch.object(layers, "_split_forward", independent_split) if arm else nullcontext()
            with context:
                outputs.append(layers.mhc_split_norm(activation, values(group), geom, group["norm"], region))
        grad = [torch.randn(o.shape, device="cuda", dtype=o.dtype, generator=gen) for o in outputs[0]]
        for left, right in zip(*outputs):
            exact(left, right, "train forward")
        for out in outputs:
            torch.autograd.backward(out, grad)
        exact(xs[0].grad, xs[1].grad, "dX")
        for name, param in actual.items():
            exact(param.grad, operands[1][name].grad, f"d{name}")
            assert torch.isfinite(param.grad).all() and param.grad.count_nonzero(), name
        before = {name: p.detach().clone() for name, p in actual.items()}
        for group, fp32, opt in zip(operands, mains, opts):
            for name, p in group.items():
                fp32[name].grad = p.grad.float()
            opt.step()
            with torch.no_grad():
                for name, p in group.items():
                    p.copy_(fp32[name])
                    p.grad = None
        for name, p in actual.items():
            exact(p, operands[1][name], f"registered {name}")
            exact(mains[0][name], mains[1][name], f"FP32 main {name}")
            for k in ("step", "exp_avg", "exp_avg_sq"):
                exact(opts[0].state[mains[0][name]][k], opts[1].state[mains[1][name]][k], f"{name}.{k}")
        with torch.no_grad():
            replay.replay()
            _, post, comb, col, *_ = oracle(fixed, values(operands[1]), region)
            expected = post, comb, _rms(col, operands[1]["norm"], geom.rms_norm_eps)
            for left, right in zip(captured, expected):
                exact(left, right, "current weight graph replay")
        changed = {name: int(torch.count_nonzero(p != before[name])) for name, p in actual.items()}
        result.append(dict(step=step + 1, changed_registered_elements=changed))
    assert all(any(row["changed_registered_elements"][n] for row in result) for n in actual)
    return dict(
        layer=layer_index,
        site=site,
        rows=rows,
        steps=result,
        registered={n: str(p.dtype) for n, p in actual.items()},
        bitwise=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--rows", type=int, default=7)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--deployment",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "isoexec/models/glm5_3_flash/deploy/node4x8_gsm8k_bf16.json",
    )
    args = ap.parse_args()
    geom = config.geometry(json.loads((args.checkpoint / "config.json").read_text()))
    dep = config.Deployment.load(args.deployment)
    ck = layers.Checkpoint(args.checkpoint)
    try:
        with args.output.open("x") as f:
            for i, site in ((0, "attn"), (3, "ffn")):
                record = run(ck, geom, dep, i, site, args.rows, args.steps)
                print(json.dumps(record), file=f, flush=True)
    finally:
        ck.close()


if __name__ == "__main__":
    main()
