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
from isoexec.ops.residual.mhc_sm100.reference import split_reference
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


def equation_errors(x, params, geom, cotangents):
    """Independently differentiate the full boundary whose VJP is about to enter Adam."""
    actual = (x, params["fn"], params["base"], params["scale"], params["norm"])
    ref = [v.detach().double().requires_grad_() for v in actual]
    _, post, comb, col, *_ = split_reference(ref[0], ref[1], ref[3], ref[2], rms_eps=geom.rms_norm_eps,
                                             hc_eps=geom.hc_eps, iters=geom.hc_sinkhorn_iters)
    # The GLM boundary publishes its collapsed stream and normalized unit in BF16.
    # Keep their gradient cast boundaries; differentiate the RMS equation in double.
    collapsed = col.to(torch.bfloat16).double()
    inv = torch.rsqrt(collapsed.square().mean(-1, keepdim=True) + geom.rms_norm_eps)
    unit = (collapsed * inv).to(torch.bfloat16)
    normed = unit * ref[4].to(torch.bfloat16)
    wanted = torch.autograd.grad((post, comb, normed), ref,
                                 (cotangents[0].double(), cotangents[1].double(), cotangents[2]))
    result = {}
    for name, p, target in zip(("dX", "dFn", "dBase", "dScale", "dNorm"), actual, wanted, strict=True):
        error = p.grad.detach().double() - target
        relative_l2 = (error.norm() / target.norm().clamp_min(1e-30)).item()
        relative_linf = (error.abs().max() / target.abs().max().clamp_min(1e-30)).item()
        result[name] = dict(relative_l2=relative_l2, relative_linf=relative_linf)
        if max(relative_l2, relative_linf) > 0.02 or not torch.isfinite(error).all():
            raise AssertionError(f"FP64 boundary VJP failed at {name}: {result[name]}")
    return result


def run(ck, geom, dep, layer_index, site, rows, steps, fp64_adjoint=False):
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
        errors = equation_errors(xs[0], actual, geom, grad) if fp64_adjoint else None
        before = {name: p.detach().clone() for name, p in actual.items()}
        before_main = {name: p.detach().clone() for name, p in mains[0].items()}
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
        changed_main = {name: int(torch.count_nonzero(p != before_main[name])) for name, p in mains[0].items()}
        assert all(changed_main.values())
        record = dict(step=step + 1, changed_registered_elements=changed, changed_main_elements=changed_main)
        if errors is not None:
            record["trained_boundary_adjoint_vs_fp64"] = errors
        result.append(record)
    # A few small Adam steps can round to the same BF16 model value. Exercise
    # every registered address with a separate publication large enough to
    # change its visible output and verify capture reads the new bytes.
    mutations = {}
    with torch.no_grad():
        unchanged = [o.clone() for o in captured]
        for name, p in actual.items():
            saved = p.detach().clone()
            p.add_(0.125)
            replay.replay()
            _, post, comb, col, *_ = oracle(fixed, values(actual), region)
            expected = post, comb, _rms(col, actual["norm"], geom.rms_norm_eps)
            for produced, wanted in zip(captured, expected):
                exact(produced, wanted, f"replayed {name} update")
            mutations[name] = sum(
                int(torch.count_nonzero(produced != last)) for produced, last in zip(captured, unchanged)
            )
            assert mutations[name] > 0, name
            p.copy_(saved)
        replay.replay()
        for restored, last in zip(captured, unchanged):
            exact(restored, last, "restored graph input")
    return dict(
        layer=layer_index,
        site=site,
        rows=rows,
        steps=result,
        changed_outputs_per_independent_update=mutations,
        registered={n: str(p.dtype) for n, p in actual.items()},
        bitwise=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--rows", type=int, default=7)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--fp64-adjoint", action="store_true",
                    help="compare the actual gradients entering Adam with independent boundary equations before every update")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--deployment",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "isoexec/models/glm5_3_flash/deploy/node4x8_gsm8k_bf16.json",
    )
    args = ap.parse_args()
    if min(args.rows, args.steps) < 1:
        ap.error("rows and steps must be positive")
    geom = config.geometry(json.loads((args.checkpoint / "config.json").read_text()))
    dep = config.Deployment.load(args.deployment)
    ck = layers.Checkpoint(args.checkpoint)
    try:
        with args.output.open("x") as f:
            for i, site in ((0, "attn"), (3, "ffn")):
                record = run(ck, geom, dep, i, site, args.rows, args.steps, args.fp64_adjoint)
                print(json.dumps(record), file=f, flush=True)
    finally:
        ck.close()


if __name__ == "__main__":
    main()
