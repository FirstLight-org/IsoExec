"""Isolate Megatron and IsoExec BF16 projections on one EP owner's released weights and routed rows."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import pynvml as nv
import tempfile

import torch
import torch.distributed as dist
from megatron.core.extensions.transformer_engine import TEGroupedLinear
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.transformer_config import TransformerConfig

from bench_glm_flash_ep_layer import BenchmarkBindings
from isoexec.models.glm5_3_flash import seams
from isoexec.models.glm5_3_flash.bf16 import Bf16CheckpointProjections
from isoexec.models.glm5_3_flash.layers import Checkpoint
from isoexec.ops.moe.router_sm100 import ops as router
from isoexec.ops.moe.moe_sm100 import ops
from isoexec.ops.moe.moe_sm100.grouped_linear import ExpertLinear


def word_equal(a, b):
    if a is None or b is None:
        return a is b
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def relative_error(native, ref):
    """A zero parameter gradient from Megatron represents an expert with no dispatched rows."""
    total = torch.zeros(2, dtype=torch.float64, device="cuda")
    for a, b in zip(native, ref, strict=True):
        if a is None and b is None:
            continue
        if a is None:
            a = torch.zeros_like(b)
        if b is None:
            b = torch.zeros_like(a)
        if a.shape != b.shape or not torch.isfinite(a).all().item() or not torch.isfinite(b).all().item():
            raise RuntimeError("native or scheduled gradient is nonfinite or has the wrong shape")
        af, bf = a.float(), b.float()
        total[0] += (af - bf).square().sum(dtype=torch.float64)
        total[1] += bf.square().sum(dtype=torch.float64)
    return (total[0] / total[1].clamp_min(1e-30)).sqrt().item()


def measure_backward(arms, rounds, replays):
    # Every real TE forward owns saved tensors which are consumed once by its backward.
    # Prepare the same number of independent forward graphs for either arm, before starting the timer.
    raw = {name: [] for name in arms}
    clean = []
    nv.nvmlInit()
    try:
        uuid = str(torch.cuda.get_device_properties(0).uuid)
        handle = nv.nvmlDeviceGetHandleByUUID("GPU-" + uuid.removeprefix("GPU-"))

        def uncontended():
            return all(p.pid == os.getpid() for p in nv.nvmlDeviceGetComputeRunningProcesses(handle))

        for rnd in range(rounds):
            ok = uncontended()
            names = list(arms)
            for name in names[rnd % len(names) :] + names[: rnd % len(names)]:
                install, forward, backward = arms[name]
                install()
                backward(forward())
                saved = [forward() for _ in range(replays)]
                torch.cuda.synchronize()
                start = perf_counter()
                for graph in saved:
                    backward(graph)
                torch.cuda.synchronize()
                raw[name].append((perf_counter() - start) * 1e6 / replays)
            clean.append(ok and uncontended())
    finally:
        nv.nvmlShutdown()
    if not all(clean):
        raise RuntimeError("a device process overlapped the paired owner comparison")
    return {name: median(times) for name, times in raw.items()}, raw, clean


def time_owner(args, experts, xs, splits, plan, bindings, cfg):
    ref = Bf16CheckpointProjections(None, 8, 128)
    ref.grouped = False
    pg = ProcessGroupCollection(expt_tp=dist.group.WORLD, expt_gtp_remat=None)
    xs = xs.detach().contiguous()
    # Both programs receive the same post-activation rows for FC2. Derive those once using the policy.
    with torch.no_grad():
        bindings.isoexec()
        act = torch.cat(
            [
                ref._swiglu(ref.linear(a, e.gate), ref.linear(a, e.up))
                for e, a in zip(experts, xs.split(splits))
                if len(a)
            ]
        )
    gen = torch.Generator(device=xs.device).manual_seed(1713)
    for op, inputs, fields, parallel_mode in (
        ("fc1", xs, ("gate", "up"), "column"),
        ("fc2", act, ("down",), "row"),
    ):
        weights = [
            [replace(getattr(e, f), master=getattr(e, f).master.detach().requires_grad_()) for f in fields]
            for e in experts
        ]
        a = inputs.detach().requires_grad_()
        iso_params = [p.master for group in weights for p in group]
        projection = ExpertLinear.bind(iso_params, paired=len(fields) == 2, target_batch=128)
        bindings.native()
        native = TEGroupedLinear(
            len(experts),
            inputs.shape[1],
            projection.width * len(fields),
            parallel_mode=parallel_mode,
            config=cfg,
            init_method=lambda p: p,
            bias=False,
            skip_bias_add=False,
            is_expert=True,
            pg_collection=pg,
        )
        native.train()
        nw = tuple(getattr(native, f"weight{i}") for i in range(len(experts)))
        with torch.no_grad():
            for param, ws in zip(nw, weights):
                param.copy_(torch.cat([p.master for p in ws], dim=0))
        native_y = native(a, splits)[0]
        dy = torch.randn(native_y.shape, device=a.device, dtype=a.dtype, generator=gen)

        def native_bwd(graph):
            return torch.autograd.grad(graph, (a, *nw), dy, allow_unused=True)

        bindings.isoexec()
        iso_y = projection(a, plan)
        ref_y = torch.cat(
            [
                torch.cat([ref.linear(part, p) for p in ws], 1)
                for part, ws in zip(a.split(splits), weights)
                if len(part)
            ]
        )

        def iso_bwd(graph):
            return torch.autograd.grad(graph, (a, *iso_params), dy, allow_unused=True)

        if not word_equal(iso_y, ref_y):
            raise AssertionError(f"{op} differs from the forward schedule")
        expected = torch.autograd.grad(ref_y, (a, *iso_params), dy, allow_unused=True)
        ours = iso_bwd(iso_y)
        if not all(word_equal(g, e) for g, e in zip(ours, expected, strict=True)):
            raise AssertionError(f"{op} differs from the dgrad or a named weight-gradient schedule")
        bindings.native()
        theirs = native_bwd(native_y)
        flattened = [theirs[0]]
        for g in theirs[1:]:
            flattened.extend(g.chunk(len(fields), 0) if g is not None else [None] * len(fields))
        y_error = relative_error([native_y], [iso_y])
        grad_error = relative_error(flattened, expected)
        if max(y_error, grad_error) > 0.05:
            raise AssertionError(f"native and scheduled projections disagree beyond BF16 tolerance in {op}")
        arms = {"megatron_te": (bindings.native, lambda: native(a, splits)[0], native_bwd)}
        if args.gradient_ablation:
            for name, mask in (("per_expert", 0), ("wgrad_only", 1), ("dgrad_only", 2), ("both_grouped", 3)):

                def install(mask=mask):
                    bindings.isoexec()
                    os.environ["ISOEXEC_GROUPED_BF16_WGRAD"] = str(mask & 1)
                    os.environ["ISOEXEC_GROUPED_BF16_DGRAD"] = str(mask >> 1)

                install()
                grads = iso_bwd(projection(a, plan))
                if not all(word_equal(g, e) for g, e in zip(grads, expected, strict=True)):
                    raise AssertionError(f"{op} {name} differs from the gradient schedule")
                arms[name] = (install, lambda: projection(a, plan), iso_bwd)
            target = "both_grouped"
            del grads
        else:
            arms["isoexec"] = (bindings.isoexec, lambda: projection(a, plan), iso_bwd)
            target = "isoexec"
        del theirs, flattened, ours, expected, ref_y
        med, raw, clean = measure_backward(arms, args.rounds, args.replays)
        print(
            json.dumps(
                dict(
                    kind="actor_owner_projection_backward",
                    op=op,
                    rank=args.owner,
                    ep=args.ep,
                    tokens=args.tokens,
                    splits=splits,
                    target_batch=128,
                    leaves=projection.leaves,
                    backend=type(native).__module__ + "." + type(native).__qualname__,
                    use_grouped_tensor=native.use_grouped_tensor,
                    fused_main_grad=cfg.gradient_accumulation_fusion,
                    native_relative_l2_y=y_error,
                    native_relative_l2_gradients=grad_error,
                    schedule_mismatch_words=0,
                    median_us=med,
                    round_us=raw,
                    clean_rounds=clean,
                    ratio=med[target] / med["megatron_te"],
                    ratios={name: value / med["megatron_te"] for name, value in med.items()},
                    native_dispatch=bindings.receipt(),
                    device=str(torch.cuda.get_device_properties(0).uuid),
                )
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--ep", type=int, default=32)
    parser.add_argument("--owner", type=int, default=0)
    parser.add_argument("--gradient-ablation", action="store_true")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--replays", type=int, default=5)
    args = parser.parse_args()
    if min(args.ep, args.tokens, args.rounds, args.replays) <= 0 or not 0 <= args.owner < args.ep:
        parser.error("expected positive sizes and an owner rank inside the EP group")
    torch.cuda.set_device(0)
    with tempfile.TemporaryDirectory() as rendezvous:
        dist.init_process_group("nccl", init_method=f"file://{rendezvous}/rdzv", rank=0, world_size=1)
        try:
            bindings = BenchmarkBindings()
            source = Checkpoint(args.checkpoint, device=torch.device("cuda", 0))
            prefix = f"model.language_model.layers.{args.layer}.mlp"
            gate = source.get(f"{prefix}.gate.weight")
            count, hidden = gate.shape
            if count % args.ep or gate.dtype != torch.bfloat16:
                raise ValueError("this owner expects equally sized partitions and released BF16 parameters")
            first = (count // args.ep) * args.owner
            local = count // args.ep
            experts = [source.mlp(f"{prefix}.experts.{i}") for i in range(first, first + local)]
            with torch.no_grad():
                x = torch.randn(
                    (args.tokens, hidden),
                    device=gate.device,
                    dtype=gate.dtype,
                    generator=torch.Generator(device=gate.device).manual_seed(790 + args.tokens),
                )
                bindings.isoexec()
                ids, _ = router.route_fused(
                    x,
                    gate,
                    routing=router.GROUPED,
                    top_k=8,
                    expert_bias=source.get(f"{prefix}.gate.e_score_correction_bias"),
                    routed_scale=seams.ROUTED_SCALE,
                )
                tok, slot = ((ids >= first) & (ids < first + local)).nonzero(as_tuple=True)
                local_ids = (ids[tok, slot] - first).reshape(-1, 1).int().contiguous()
                if not len(local_ids):
                    raise ValueError("the selected owner receives no expert rows at this token count")
                rp = ops.route(local_ids, local)
                xs = x.index_select(0, tok.index_select(0, rp.inverse.long()))
                split = rp.grouped.offsets.diff().tolist()
            source.close()
            # This single-device measurement isolates one production EP32 owner at ETP=1.
            # The outer dispatcher and optimizer are measured by the distributed training recipe.
            cfg = TransformerConfig(
                num_layers=1,
                hidden_size=hidden,
                num_attention_heads=32,
                bf16=True,
                params_dtype=torch.bfloat16,
                num_moe_experts=count,
                expert_model_parallel_size=args.ep,
                expert_tensor_parallel_size=1,
                moe_grouped_gemm=True,
                perform_initialization=False,
            )
            time_owner(args, experts, xs, split, rp.grouped, bindings, cfg)
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
