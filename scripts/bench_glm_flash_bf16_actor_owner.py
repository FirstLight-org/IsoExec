"""Isolate Megatron and IsoExec BF16 projections on one EP owner's released weights and routed rows."""

import argparse
from dataclasses import replace
import hashlib
import importlib
import importlib.util
import json
import subprocess
import sys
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

from bench_glm_flash_bindings import BenchmarkBindings
from isoexec.models.glm5_3_flash import grouped_bf16, seams
from isoexec.models.glm5_3_flash.bf16 import Bf16CheckpointProjections
from isoexec.models.glm5_3_flash.layers import Checkpoint
from isoexec.ops.moe.router_sm100 import ops as router
from isoexec.ops.moe.moe_sm100 import ops
from isoexec.schema import Axis, Placement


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


def measure_backward(arms, rounds, replays, *, include_forward=False):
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
                saved = None if include_forward else [forward() for _ in range(replays)]
                torch.cuda.synchronize()
                start = perf_counter()
                if include_forward:
                    for _ in range(replays):
                        backward(forward())
                else:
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


def time_owner(args, bank, xs, splits, plan, bindings, cfg, incoming, local_ids, inverse):
    one = Axis(1, 0)
    placement = Placement(one, one, one, one, one, one, "trainer", 8, "fp32")
    trainer = Bf16CheckpointProjections(placement, 8, args.target_batch)
    released = None
    release_info = None
    if args.released_trainer_root is not None:
        root = args.released_trainer_root.resolve()
        filename = root / "isoexec/models/glm5_3_flash/bf16.py"
        spec = importlib.util.spec_from_file_location("isoexec.models.glm5_3_flash._measured_release_bf16", filename)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        released = module.Bf16CheckpointProjections(placement, 8, args.target_batch)
        release_info = dict(root=str(root), commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            bf16_sha256=hashlib.sha256(filename.read_bytes()).hexdigest())
    ref = Bf16CheckpointProjections(placement, 8, args.target_batch)
    ref.grouped = False
    pg = ProcessGroupCollection(expt_tp=dist.group.WORLD, expt_gtp_remat=None)
    xs = xs.detach().contiguous()
    # The production owner holds a shared-expert descriptor, but routes its shared rows separately.
    # The empty shared entry must remain in the bank for the real density and gradient selection.
    def trainable(w):
        return replace(w, master=w.master.detach().requires_grad_())

    experts = [seams.MlpWeights(*(trainable(w) for w in (e.gate, e.up, e.down))) for e in bank.experts[:-1]]
    bank = replace(bank, experts=[*experts, bank.experts[-1]], cache={})
    use_grouped = trainer._grouped_for(xs, bank)
    if released is not None and released._grouped_for(xs, bank):
        raise ValueError("the supplied released trainer selects grouped kernels for this shape")
    if args.whole_owner_only:
        return time_complete_owner(args, bank, incoming, local_ids, xs, inverse, splits, bindings,
                                   trainer, released, release_info, ref, cfg, use_grouped)
    projections = grouped_bf16._weights(bank, trainer.target_batch, routes=plan.rows) if use_grouped or args.gradient_ablation else None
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
        weights = [[getattr(e, f) for f in fields] for e in experts]
        a = inputs.detach().requires_grad_()
        iso_params = [p.master for group in weights for p in group]
        projection = projections[0 if op == "fc1" else 1] if projections else None
        width = weights[0][0].master.size(0)
        leaves = trainer._split(inputs.size(1), trainer.region(width))

        def per_expert(binding):
            return torch.cat([
                torch.cat([binding.linear(part, w) for w in ws], 1) if len(ws) == 2 else binding.linear(part, ws[0])
                for part, ws in zip(a.split(splits), weights, strict=True) if len(part)
            ])

        def forward():
            return projection(a, plan) if use_grouped else per_expert(trainer)
        bindings.native()
        native = TEGroupedLinear(
            len(experts),
            inputs.shape[1],
            width * len(fields),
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
        iso_y = forward()
        ref_y = per_expert(ref)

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
            arms["isoexec"] = (bindings.isoexec, forward, iso_bwd)
            target = "isoexec"
        if released is not None:
            bindings.isoexec()
            def released_forward():
                return per_expert(released)
            release_y = released_forward()
            if not word_equal(release_y, ref_y):
                raise AssertionError(f"released {op} does not follow the forward reference")
            if not all(word_equal(g,e) for g,e in zip(iso_bwd(release_y), expected, strict=True)):
                raise AssertionError(f"released {op} does not follow its dX/dW reference")
            arms["released"] = (bindings.isoexec, released_forward, iso_bwd)
        del theirs, flattened, ours, expected, ref_y
        med, raw, clean = measure_backward(arms, args.rounds, args.replays)
        forward_backward = {}
        if args.time_forward_backward:
            step_med, step_raw, step_clean = measure_backward(arms, args.rounds, args.replays, include_forward=True)
            forward_backward = dict(median_us=step_med, round_us=step_raw, clean_rounds=step_clean,
                                    ratios={name: us / step_med["megatron_te"] for name, us in step_med.items()})
        profiles = {}
        if args.cupti:
            from bench_glm_flash_bf16_attention import cupti_breakdown

            for name, (install, get_graph, backward) in arms.items():
                install()
                graph = get_graph()
                profiles[name] = cupti_breakdown(lambda: backward(graph), reset=None)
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
                    activation_source=args.activation_source,
                    upstream_gradient="seeded BF16 cotangent",
                    leaves=leaves,
                    trainer_grouped_owner=use_grouped,
                    released_trainer=release_info,
                    owner_descriptors=len(bank.experts),
                    rows_by_owner=args.rows_by_owner,
                    token_tile=projection.token_tile if use_grouped else None,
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
                    backward_profiles=profiles,
                    projection_forward_backward=forward_backward,
                    device=str(torch.cuda.get_device_properties(0).uuid),
                )
            ),
            flush=True,
        )


class FrozenOwner:
    """Load the selected checkout's entire owner implementation and switch it outside timed calls."""
    names = ("isoexec.ops.moe.moe_sm100.grouped_linear", "isoexec.ops.moe.moe_sm100.grouped_dgrad",
             "isoexec.models.glm5_3_flash.grouped_bf16", "isoexec.models.glm5_3_flash.bf16_training",
             "isoexec.models.glm5_3_flash.bf16")

    def __init__(self, root, placement, target_batch):
        self.current = {name: importlib.import_module(name) for name in self.names}
        self.control = {}
        self.commit = subprocess.check_output(["git","rev-parse","HEAD"], cwd=root, text=True).strip()
        try:
            for name in self.names:
                filename = root / (name.replace(".", "/") + ".py")
                spec = importlib.util.spec_from_file_location(name, filename)
                module = importlib.util.module_from_spec(spec)
                self.install({name: module})
                spec.loader.exec_module(module)
                self.control[name] = module
            self.binding = module.Bf16CheckpointProjections(placement, 8, target_batch)
        finally:
            self.install(self.current)

    @staticmethod
    def install(modules):
        for name, module in modules.items():
            parent, child = name.rsplit(".",1)
            sys.modules[name] = module
            setattr(sys.modules[parent], child, module)


def time_complete_owner(
    args,
    bank,
    incoming,
    ids,
    sorted_rows,
    order,
    splits,
    bindings,
    trainer,
    released,
    release_info,
    ref,
    cfg,
    use_grouped,
):
    """Measure fresh owner descriptors, both GEMMs and the activation on the release's real entry point."""
    from megatron.core.extensions.transformer_engine import (
        TEColumnParallelGroupedLinear,
        TERowParallelGroupedLinear,
    )
    from megatron.core.transformer.moe.experts import GroupedMLPSubmodules, TEGroupedMLP

    if released is None:
        raise ValueError("the whole-owner comparison requires the released checkpoint projection class")
    a = incoming.detach().requires_grad_()
    sorted_rows = sorted_rows.detach().requires_grad_()
    routed = bank.experts[:-1]
    params = [p.master for e in routed for p in (e.gate, e.up, e.down)]

    from isoexec.models.glm5_3_flash.bf16_training import owner_view

    # The dispatcher has already produced the named weight aliases at this boundary.
    def iso_forward(binding, *, reuse=True):
        local = owner_view(bank, bank.experts) if binding is trainer and reuse else replace(bank, cache={})
        return binding._owned_roots(a, ids, local)

    bindings.native()
    pg = ProcessGroupCollection(ep=dist.group.WORLD, expt_tp=dist.group.WORLD, expt_gtp_remat=None)
    native = TEGroupedMLP(
        len(routed), cfg, GroupedMLPSubmodules(TEColumnParallelGroupedLinear, TERowParallelGroupedLinear), pg
    )
    native.train()
    weights = []
    with torch.no_grad():
        for i, e in enumerate(routed):
            gu = getattr(native.linear_fc1, f"weight{i}")
            down = getattr(native.linear_fc2, f"weight{i}")
            gu.copy_(torch.cat([e.gate.master, e.up.master]))
            down.copy_(e.down.master)
            weights.extend([gu, down])
    # Native Megatron's dispatcher delivers sorted rows and counts; its activation consumes route
    # weights. Unit weights isolate the unweighted local expert roots produced by IsoExec's owner.
    unit = sorted_rows.new_ones((len(a),), dtype=torch.float32)

    def native_forward():
        return native(sorted_rows, splits, unit)[0]

    gen = torch.Generator(device=a.device).manual_seed(args.seed + 88023)
    dy = torch.randn(a.shape, device=a.device, dtype=a.dtype, generator=gen)
    sorted_dy = dy.index_select(0, order)
    dy_fp32 = dy.float()

    def iso_backward(y):
        return torch.autograd.grad(y, (a, *params), dy_fp32, allow_unused=True)

    def native_backward(y):
        return torch.autograd.grad(y, (sorted_rows, *weights), sorted_dy, allow_unused=True)

    previous = None
    if args.previous_owner_root is not None:
        old = args.previous_owner_root.resolve() / "isoexec/models/glm5_3_flash/bf16.py"
        spec = importlib.util.spec_from_file_location("isoexec.models.glm5_3_flash._prior_measured_bf16", old)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        local = Axis(1, 0)
        place = Placement(local, local, local, local, local, local, "trainer", 8, "fp32")
        previous = module.Bf16CheckpointProjections(place, 8, args.target_batch)
    bindings.isoexec()
    reference_y = iso_forward(ref)
    expected = iso_backward(reference_y)
    for binding in (trainer, released, previous) if previous else (trainer, released):
        y = iso_forward(binding)
        grad = iso_backward(y)
        if not word_equal(y, reference_y) or not all(
            word_equal(x, e) for x, e in zip(grad, expected, strict=True)
        ):
            raise AssertionError("the complete expert owner differs from the schedule or a named gradient")
    bindings.native()
    ny = native_forward()
    nx, *ng = native_backward(ny)
    flattened = [nx]
    for i in range(len(routed)):
        gu, down = ng[2 * i : 2 * i + 2]
        parts = gu.chunk(2) if gu is not None else (None, None)
        flattened.extend((*parts, down))
    actual_ref = [expected[0].index_select(0, order), *expected[1:]]
    y_error = relative_error([ny], [reference_y.index_select(0, order)])
    grad_error = relative_error(flattened, actual_ref)
    if max(y_error, grad_error) > 0.05:
        raise AssertionError(
            f"native expert owner disagrees with reference beyond BF16 tolerance: {y_error}, {grad_error}"
        )
    del expected, grad, ng, flattened, actual_ref, nx, ny, reference_y, y
    arms = {
        "megatron_te": (bindings.native, native_forward, native_backward),
        "isoexec": (bindings.isoexec, lambda: iso_forward(trainer), iso_backward),
        "released": (bindings.isoexec, lambda: iso_forward(released), iso_backward),
    }
    if previous is not None:
        arms["previous"] = (bindings.isoexec, lambda: iso_forward(previous), iso_backward)
    if args.previous_input_grad_root is not None:
        from isoexec.ops.moe.moe_sm100 import grouped_dgrad

        old = args.previous_input_grad_root / "isoexec/ops/moe/moe_sm100/grouped_dgrad.py"
        spec = importlib.util.spec_from_file_location("isoexec.ops.moe.moe_sm100._previous_input_grad", old)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        current_kernel = grouped_dgrad.input_grad
        def prior_gradient(*args, use_tma=False, map_record=None, route_tiles=None, **kwargs):
            return module.input_grad(*args, **kwargs)
        def install_kernel(kernel):
            bindings.isoexec()
            grouped_dgrad.input_grad = kernel
        for kernel in (prior_gradient, current_kernel):
            install_kernel(kernel)
            checked = iso_backward(iso_forward(trainer))
            install_kernel(prior_gradient)
            expected_step = iso_backward(iso_forward(trainer))
            if not all(word_equal(a,b) for a,b in zip(checked, expected_step, strict=True)):
                raise AssertionError("TMA and the prior loaded input-gradient implementation disagree")
        install_kernel(current_kernel)
        arms["isoexec"] = (lambda: install_kernel(current_kernel), lambda: iso_forward(trainer), iso_backward)
        arms["before_tma"] = (lambda: install_kernel(prior_gradient), lambda: iso_forward(trainer, reuse=False), iso_backward)
        arms["before_maps"] = (lambda: install_kernel(current_kernel), lambda: iso_forward(trainer, reuse=False), iso_backward)
        cached = iso_forward(trainer)
        uncached = iso_forward(trainer, reuse=False)
        if not word_equal(cached, uncached) or not all(
                word_equal(x, y) for x, y in zip(iso_backward(cached), iso_backward(uncached), strict=True)):
            raise AssertionError("the stable map owner differs from binding fresh maps on its named gradients")
    if args.frozen_owner_root is not None:
        one = Axis(1,0)
        rank = Placement(one,one,one,one,one,one,"trainer",8,"fp32")
        frozen = FrozenOwner(args.frozen_owner_root, rank, args.target_batch)
        def install_frozen():
            bindings.isoexec()
            frozen.install(frozen.control)
        def install_current():
            bindings.isoexec()
            frozen.install(frozen.current)
        def frozen_forward():
            owner = frozen.control["isoexec.models.glm5_3_flash.bf16_training"]
            local = (owner.owner_view(frozen_bank, frozen_bank.experts) if hasattr(owner,"owner_view")
                     else replace(frozen_bank,cache={}))
            return frozen.binding._owned_roots(a, ids, local)
        frozen_bank = replace(bank, cache={})
        install_frozen()
        frozen_y = frozen_forward()
        frozen_grads = iso_backward(frozen_y)
        install_current()
        current_y = iso_forward(trainer)
        if not word_equal(frozen_y,current_y) or not all(word_equal(a,b) for a,b in
                zip(frozen_grads, iso_backward(current_y), strict=True)):
            raise AssertionError("the frozen owner and live owner disagree on outputs or named gradients")
        # Hold the same inputs and named weights fixed, with a second, sparse signed cotangent.
        # A zero row and unit/cancelling feature directions probe gradient accumulation separately.
        check_gen = torch.Generator(device=a.device).manual_seed(310993 + args.seed)
        sparse_dy = torch.randint(-1,2,a.shape,device=a.device,generator=check_gen,dtype=torch.int8).float()
        sparse_dy[::7] = 0
        expected_sparse = torch.autograd.grad(iso_forward(ref), (a,*params), sparse_dy, allow_unused=True)
        current_sparse = torch.autograd.grad(iso_forward(trainer), (a,*params), sparse_dy, allow_unused=True)
        if not all(word_equal(x,y) for x,y in zip(expected_sparse,current_sparse,strict=True)):
            raise AssertionError("sparse signed cotangents changed a named gradient under the scheduled owner")
        del expected_sparse, current_sparse, sparse_dy
        arms["isoexec"] = (install_current, lambda: iso_forward(trainer), iso_backward)
        arms["frozen"] = (install_frozen, frozen_forward, iso_backward)
        arms["released"] = (install_current, lambda: iso_forward(released), iso_backward)
    use_dominant = []
    if args.previous_owner_root is not None or args.frozen_owner_root is not None:
        from unittest.mock import patch
        original = grouped_bf16.scheduled_training_roots
        def record(*values):
            result = original(*values)
            use_dominant.append(result is not None)
            return result
        bindings.isoexec()
        with patch.object(grouped_bf16, "scheduled_training_roots",record):
            iso_backward(iso_forward(trainer))
    med, raw, clean = measure_backward(arms, args.rounds, args.replays, include_forward=True)
    profiles = {}
    if args.cupti:
        from bench_glm_flash_bf16_attention import cupti_breakdown

        for name, (install, forward, backward) in arms.items():
            install()
            profiles[name] = cupti_breakdown(lambda: backward(forward()), reset=None)
    print(
        json.dumps(
            dict(
                kind="actor_complete_expert_owner",
                tokens=args.tokens,
                op="complete_owner",
                ep=args.ep,
                rank=args.owner,
                splits=splits,
                rows_by_owner=args.rows_by_owner,
                activation_source=args.activation_source,
                upstream_gradient="seeded BF16 cotangent",
                released_trainer=release_info,
                backend=type(native).__module__ + "." + type(native).__qualname__,
                activation_func_clamp_value=cfg.activation_func_clamp_value,
                bias_activation_fusion=cfg.bias_activation_fusion,
                route_scores="unit unweighted roots",
                native_dispatch=bindings.receipt(),
                native_input="already expert-sorted",
                isoexec_input="incoming order, new route and descriptor tables each call",
                owner_pool_selected=any(use_dominant),
                frozen_control=frozen.commit if args.frozen_owner_root is not None else None,
                fixture=args.route_layout, seed=args.seed, target_batch=args.target_batch,
                sparse_cotangent_seed=310993+args.seed if args.frozen_owner_root else None,
                forward_backward_profiles=profiles,
                trainer_grouped_owner=use_grouped,
                device=str(torch.cuda.get_device_properties(0).uuid),
                native_relative_l2_y=y_error,
                native_relative_l2_gradients=grad_error,
                schedule_mismatch_words=0,
                median_us=med,
                round_us=raw,
                clean_rounds=clean,
                ratio=med["isoexec"] / med["megatron_te"],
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
    parser.add_argument("--previous-input-grad-root",type=Path,help="interleave the archived input-gradient implementation on the same scheduled owner")
    parser.add_argument("--target-batch", type=int, default=128, help="policy declaration independent of run-time rows")
    parser.add_argument("--seed", type=int, default=0, help="independent activation, routing and cotangent seed")
    parser.add_argument("--frozen-owner-root", type=Path, help="freeze all owner projection and gradient modules")
    parser.add_argument("--route-layout", choices=("checkpoint","uniform","skew","cold","single"),default="checkpoint",
                        help="checkpoint top-8, or a controlled local receive-row distribution for an isolated owner")
    parser.add_argument("--previous-owner-root",type=Path,help="interleave the prior production owner on this batch")
    parser.add_argument("--whole-owner-only", action="store_true", help="fresh live owner call versus stock TEGroupedMLP")
    parser.add_argument("--time-forward-backward", action="store_true", help="also interleave a full projection forward and backward")
    parser.add_argument("--activation-corpus", type=Path, help="released-layer BF16 prompt activation safetensors")
    parser.add_argument("--activation-offset", type=int, default=0)
    parser.add_argument("--released-trainer-root", type=Path, help="interleave the supplied released per-expert trainer")
    parser.add_argument("--cupti", action="store_true", help="collect warm backward kernel durations after timing")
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
            bias = source.get(f"{prefix}.gate.e_score_correction_bias")
            shared = source.mlp(f"{prefix}.shared_experts")
            bank = seams.MoeWeights(gate, bias, [*experts, shared], 8, ids=(*range(first, first + local), count))
            with torch.no_grad():
                if args.activation_corpus is None:
                    x = torch.randn((args.tokens, hidden), device=gate.device, dtype=gate.dtype,
                                    generator=torch.Generator(device=gate.device).manual_seed(790 + args.tokens + args.seed))
                    args.activation_source = dict(source="seeded Gaussian hidden rows")
                else:
                    from glm_flash_moe_activations import corpus_rows

                    corpus, meta = corpus_rows(args.activation_corpus, args.checkpoint, args.layer)
                    if not 0 <= args.activation_offset <= len(corpus) - args.tokens or corpus.size(1) != hidden:
                        raise ValueError("the disjoint activation slice must fit inside the original corpus")
                    x = corpus.narrow(0, args.activation_offset, args.tokens).to(gate.device)
                    args.activation_source = dict(meta, first_row=args.activation_offset, rows_used=len(x))
                bindings.isoexec()
                if args.route_layout == "checkpoint":
                    ids, _ = router.route_fused(
                        x,
                        gate,
                        routing=router.GROUPED,
                        top_k=8,
                        expert_bias=bias,
                        routed_scale=seams.ROUTED_SCALE,
                    )
                    args.rows_by_owner = torch.bincount(ids.long().reshape(-1) // local, minlength=args.ep).tolist()
                    tok, slot = ((ids >= first) & (ids < first + local)).nonzero(as_tuple=True)
                    local_ids = (ids[tok, slot] - first).reshape(-1, 1).int().contiguous()
                else:
                    if args.activation_corpus is not None:
                        raise ValueError("controlled layouts use synthetic independent activations")
                    gen = torch.Generator(device=gate.device).manual_seed(51741 + args.seed)
                    tok = torch.arange(len(x), device=x.device)
                    active = torch.randperm(local, device=x.device, generator=gen)
                    lids = active[tok % local]
                    if args.route_layout == "skew":
                        lids = torch.where(torch.rand(len(x),device=x.device,generator=gen) < .68, active[0],lids)
                    elif args.route_layout == "cold":
                        lids = active[tok % min(2,local)]
                    elif args.route_layout == "single":
                        lids = active[0].expand(len(x))
                    local_ids = lids[torch.randperm(len(x),device=x.device,generator=gen)].reshape(-1,1).int()
                    args.rows_by_owner = [None] * args.ep
                    args.rows_by_owner[args.owner] = len(x)
                if not len(local_ids):
                    raise ValueError("the selected owner receives no expert rows at this token count")
                rp = ops.route(local_ids, len(bank.experts))
                incoming = x.index_select(0, tok)
                xs = incoming.index_select(0, rp.inverse.long())
                split = rp.grouped.offsets.diff().tolist()
                if split.pop() != 0:
                    raise AssertionError("shared rows unexpectedly appeared in the routed expert owner")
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
                moe_ffn_hidden_size=bank.experts[0].gate.master.size(0),
                activation_func=torch.nn.functional.silu,
                gated_linear_unit=True,
                add_bias_linear=False,
                activation_func_clamp_value=seams.SWIGLU_LIMIT,
                bias_activation_fusion=False,
                use_te_activation_func=False,
                perform_initialization=False,
            )
            time_owner(args, bank, xs, split, rp.grouped, bindings, cfg, incoming, local_ids, rp.inverse.long())
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
