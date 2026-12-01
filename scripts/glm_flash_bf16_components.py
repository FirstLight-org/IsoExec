"""Stage measurements for the checkpoint layer benchmark. All times are for the published BF16 weights."""
import json
from dataclasses import replace
import os
from collections import defaultdict

import torch

from isoexec.models.glm5_3_flash import grouped_bf16, seams
from isoexec.models.glm5_3_flash.layers import Checkpoint
from isoexec.ops.moe.moe_sm100 import ops
from isoexec.ops.moe.shared.clamped_rows import fold_expert_roots, swiglu
from isoexec.ops.moe.router_sm100 import ops as router
from isoexec.ops.moe.router_sm100 import reference as router_ref


def tensors(x):
    return (x,) if isinstance(x, torch.Tensor) else tuple(x)


def exact(lhs, rhs):
    a, b = tensors(lhs), tensors(rhs)
    if len(a) != len(b):
        raise AssertionError("different numbers of outputs")
    checks = []
    for actual, want in zip(a, b):
        if actual is None and want is None:
            continue
        if actual is None or want is None or actual.dtype != want.dtype or actual.shape != want.shape:
            raise AssertionError("different gradient presence, dtype, or shape")
        if not torch.isfinite(actual).all().item():
            raise AssertionError("nonfinite output")
        wrong = (actual.contiguous().view(torch.uint8) != want.contiguous().view(torch.uint8)).sum().item()
        if wrong:
            raise AssertionError(f"{wrong} unequal bytes across {actual.numel()} {actual.dtype} elements")
        checks.append(actual.numel())
    return sum(checks)


def unpack_linear(y):
    return y[0] if isinstance(y, tuple) else y


def load_dense(checkpoint, cfg, device):
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.glm5next.common.model import Glm5NextMLP
    from vllm.utils.torch_utils import set_default_torch_dtype
    geom = cfg.model_config.hf_text_config
    prefix = "model.language_model.layers.0.mlp"
    ck = Checkpoint(checkpoint, device=device)
    w = ck.mlp(prefix)
    ck.close()
    with set_default_torch_dtype(torch.bfloat16), torch.device(device):
        native = Glm5NextMLP(geom.hidden_size, geom.intermediate_size, geom.hidden_act,
                             prefix=prefix, swiglu_limit=geom.swiglu_limit).eval()
    # Use the vLLM fused-column sharding loader, just as the checkpoint's full model does.
    p = native.gate_up_proj.weight
    p.weight_loader(p, w.gate.master, 0)
    p.weight_loader(p, w.up.master, 1)
    p = native.down_proj.weight
    p.weight_loader(p, w.down.master)
    process_weights_after_loading(native, cfg.model_config, device)
    return w, native


def ordered_fold(slots, scores):
    acc = torch.zeros_like(slots[:, 0], dtype=torch.float32)
    for i in range(scores.shape[1]):
        acc = acc + slots[:, i].float() * scores[:, i:i + 1]
    return (acc + slots[:, -1].float()).to(slots.dtype)


def actual_native_kernels(native, x, info):
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        native(x)
        torch.cuda.synchronize()
    kernels = defaultdict(list)
    for event in prof.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            kernels[event.name].append(event.time_range.elapsed_us())
    if not kernels:
        raise RuntimeError("CUPTI returned no native device activities")
    print(json.dumps(dict(kind="native_device_profile", backend=info["backend"], tokens=len(x),
                          metric="one warm eager invocation; raw CUDA device activities",
                          kernels=dict(kernels))), flush=True)


def run_components(args, cfg, native, iso, w, info, measure, bindings):
    from flashinfer import autotune
    from vllm.forward_context import set_forward_context
    device = w.router.device
    if args.shared_expert_only:
        dense, native_dense = w.experts[-1], native.shared_experts
        if native_dense is None or native.is_fused_shared_expert_enabled:
            raise ValueError("the selected native backend has no separate shared MLP")
    else:
        dense, native_dense = load_dense(args.checkpoint, cfg, device)
    corpus = None
    if args.shared_expert_only and args.activation_corpus:
        from glm_flash_moe_activations import corpus_rows
        corpus, info["activation_corpus"] = corpus_rows(args.activation_corpus, args.checkpoint, args.layer)
    ref = type(iso)(None, 8, iso.target_batch)
    ref.grouped = False
    for tokens in dict.fromkeys([*args.decode, *args.prefill]):
        x = torch.randn((tokens, w.router.shape[1]), dtype=torch.bfloat16, device=device,
                        generator=torch.Generator(device=device).manual_seed(790 + tokens))
        if corpus is not None:
            if len(corpus) < tokens or corpus.size(1) != x.size(1):
                raise ValueError("shared operator fixture does not cover the requested input shape")
            x.copy_(corpus[:tokens])
        with set_forward_context(None, cfg, num_tokens=tokens):
            bindings.isoexec()
            if args.shared_expert_only:
                with torch.inference_mode(args.inference_mode):
                    measure_shape(args, native, iso, ref, w, x, dense, native_dense, measure, info, bindings)
            else:
                measure_shape(args, native, iso, ref, w, x, dense, native_dense, measure, info, bindings)
            if not args.ffn_backward_only and not args.shared_expert_only:
                # Independent dense/owner stages need no native routed tactic. Save them before a
                # potentially long first-use TRT-LLM autotune so a shared-machine preemption is recoverable.
                bindings.native()
                with autotune(cache=args.native_tuning_cache, tuning_buckets=(tokens,), round_up=True):
                    y = native(x)
                if not torch.isfinite(y).all().item():
                    raise AssertionError("nonfinite native full-layer output")
                actual_native_kernels(native, x, info)


def measure_shape(args, native, iso, ref, w, x, dense, native_dense, measure, info, bindings):
    tags = dict(tokens=len(x), hidden=x.shape[1], top_k=w.top_k, experts=w.count,
                target_batch=iso.target_batch, native_backend=info["backend"])
    modes = {"isoexec": os.environ["ISOEXEC_GLM53_EP_OVERLAP"]}

    def stage(name, candidate, expected, *, control=None, label="vllm", captured=True, shared_check=None):
        if name in args.ffn_completed or (args.ffn_backward_only and not name.endswith(".backward")):
            return
        output = candidate()
        verified = exact(output, expected()) if shared_check is None else shared_check
        native_error = None
        if control is not None:
            bindings.native()
            native_output = control()
            bindings.isoexec()
            candidate_fields = tensors(output)
            if len(candidate_fields) > 1 and isinstance(native_output, torch.Tensor):
                candidate_fields = (torch.cat(candidate_fields, dim=-1),)
            native_fields = tensors(native_output)
            if len(candidate_fields) != len(native_fields):
                raise ValueError("wrong number of native outputs")
            native_error = []
            for a, b in zip(candidate_fields, native_fields):
                if a.shape != b.shape or a.dtype != b.dtype or not torch.isfinite(b).all().item():
                    raise ValueError("native output shape, dtype, or finiteness differs")
                native_error.append(dict(relative_l2=((a.float()-b.float()).norm() /
                                         b.float().norm().clamp_min(1e-20)).item(),
                                         unequal=(a != b).sum().item()))
                if args.shared_expert_only and native_error[-1]["relative_l2"] > .05:
                    raise AssertionError("the shared stock output exceeds the BF16 comparison tolerance")
        funcs = {"isoexec": candidate}
        if control is not None:
            funcs[label] = control
        # Each forward graph contains precisely this stage. Outputs survive the measurement.
        if captured:
            graphs = {}
            for key, fn in funcs.items():
                (bindings.native if key == "vllm" else bindings.isoexec)()
                fn()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out = fn()
                g.replay()
                if key == "isoexec":
                    exact(out, candidate())
                graphs[key] = (g, out)
            funcs = {k: g.replay for k, (g, _) in graphs.items()}
        med, samples, clean = measure(funcs, args.rounds, args.replays, modes, bindings=bindings)
        bindings.isoexec()
        print(json.dumps(dict(kind="ffn_component", stage=name, median_us=med, round_us=samples,
                              clean_rounds=clean, graph=captured, reference_elements_checked=verified,
                              compare_native=native_error, replays=args.replays,
                              isoexec_over_native=(med["isoexec"] / med["vllm"]
                                                   if med.get("vllm") and med.get("isoexec") else None),
                              native_dispatch=bindings.receipt(), **tags)), flush=True)

    component = "shared" if args.shared_expert_only else "dense"
    if args.shared_expert_only:
        tags.update(native_module=type(native_dense).__module__+"."+type(native_dense).__name__,
                    candidate_path="standalone named shared expert", fused_with_routed=False,
                    inference_mode=torch.is_inference_mode_enabled(), activation_corpus=info.get("activation_corpus"))
    def dense_fc1():
        return iso.linear(x, dense.gate), iso.linear(x, dense.up)

    def native_fc1():
        return unpack_linear(native_dense.gate_up_proj(x))

    # Canonical reference: execute individual rows through the same declared reduction, so that the
    # validation is independent of M tiling without substituting another backend's reduction order.
    def by_row(fn, inp):
        # Use an independently tiled batch for the isolated shared operator; otherwise retain
        # the original single-row checks of the dense component suite.
        return torch.cat([fn(row) for row in inp.split(17 if args.shared_expert_only else 1)])

    dg, du = dense_fc1()
    dg_u = torch.cat((dg, du), 1)
    stage(component+".fc1_gate_up", dense_fc1, lambda: tuple(by_row(lambda row: ref.linear(row, p), x)
                                                        for p in (dense.gate, dense.up)), control=native_fc1)
    dh = iso._swiglu(dg, du)
    stage(component+".clamped_swiglu", lambda: iso._swiglu(dg, du), lambda: by_row(
        lambda row: ref._swiglu(*row.chunk(2, 1)), dg_u), control=lambda: native_dense.act_fn(dg_u))
    stage(component+".fc2", lambda: iso.linear(dh, dense.down), lambda: by_row(lambda row: ref.linear(row, dense.down), dh),
          control=lambda: unpack_linear(native_dense.down_proj(dh)))

    if args.shared_expert_only:
        stage("shared.complete_mlp", lambda: iso.mlp(x, dense),
              lambda: ref.mlp(x, dense), control=lambda: native_dense(x))
        return

    kw = dict(routing=router.GROUPED, top_k=w.top_k, expert_bias=w.bias, routed_scale=seams.ROUTED_SCALE)
    ids, scores, logits = router.route_fused(x, w.router, return_logits=True, **kw)
    ref_ids, ref_scores = router_ref.route_reference(logits, **kw)
    table_check = exact((ids, scores), (ref_ids, ref_scores))
    stage("router.logits_and_topk", lambda: seams.route(x, w), lambda: (ref_ids, ref_scores))
    stage("router.topk_only_diagnostic", lambda: router.route_select_only(logits, **kw),
          lambda: (ref_ids, ref_scores))
    # vLLM computes the gate logits separately and selects inside the monolithic TRT-LLM call.
    if not args.ffn_backward_only:
        bindings.native()
        def native_gate():
            return unpack_linear(native.gate(x))
        native_logits = native_gate()
        native_gate_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(native_gate_graph):
            native_gate_out = native_gate()
        native_gate_graph.replay()
        native_gate_equal = exact(native_logits, native_gate_out)
        med, samples, clean = measure({"vllm": native_gate_graph.replay}, args.rounds, args.replays, modes,
                                      bindings=bindings)
        print(json.dumps(dict(kind="ffn_component", stage="router.native_logits_only", median_us=med, round_us=samples,
                              clean_rounds=clean, graph=True, native_elements_checked=native_gate_equal, **tags)), flush=True)
        bindings.isoexec()
        if not torch.isfinite(native_logits).all().item():
            raise AssertionError("nonfinite native gate logits")
        native_ids, _ = router.route_select_only(native_logits.float(), **kw)
        print(json.dumps(dict(kind="routing_agreement", different_token_sets=(native_ids != ids).any(1).sum().item(),
                              logits_relative_l2=((native_logits.float() - logits).norm() / logits.norm()).item(), **tags)),
              flush=True)

    def append_shared():
        return torch.cat((ids, torch.full_like(ids[:, :1], w.count)), 1)
    all_ids = append_shared()
    stage("routed.append_shared_slot", append_shared, lambda: torch.nn.functional.pad(ids, (0, 1), value=w.count))
    plan = ops.route(all_ids, len(w.experts))
    order = torch.argsort(all_ids.reshape(-1), stable=True)
    ref_restore = torch.argsort(order).reshape_as(all_ids)
    def dispatch():
        p = ops.route(all_ids, len(w.experts))
        return p.inverse, p.restore
    stage("routed.pack_plan", dispatch, lambda: (order.to(plan.inverse.dtype), ref_restore.to(plan.restore.dtype)))
    def gather():
        return x.index_select(0, plan.inverse.long() // all_ids.shape[1])
    group_x = gather()
    stage("routed.gather_rows", gather, lambda: x.repeat_interleave(all_ids.shape[1], dim=0)[order])
    bounds = plan.grouped.offsets.tolist()
    nonempty = [(w.experts[i], lo, hi) for i, (lo, hi) in enumerate(zip(bounds, bounds[1:])) if hi > lo]
    gate_up, down = grouped_bf16._weights(w, iso.target_batch)
    def routed_fc1():
        return gate_up(group_x, plan.grouped)
    def ref_fc1(inp):
        return torch.cat([torch.cat((ref.linear(inp[lo:hi], e.gate), ref.linear(inp[lo:hi], e.up)), 1)
                          for e, lo, hi in nonempty])
    def ref_fc2(inp):
        return torch.cat([ref.linear(inp[lo:hi], e.down) for e, lo, hi in nonempty])
    gu = routed_fc1()
    if gate_up.token_tile:
        def routed_fc1_swiglu():
            return gate_up.forward(group_x, plan.grouped, clamped_swiglu=True)
        h = routed_fc1_swiglu()
        stage("routed.fc1_gate_up_and_clamped_swiglu", routed_fc1_swiglu,
              lambda: ref._swiglu(*ref_fc1(group_x).chunk(2, 1)))
    else:
        h = swiglu(gu)
        stage("routed.fc1_gate_up", routed_fc1, lambda: ref_fc1(group_x))
        stage("routed.clamped_swiglu", lambda: swiglu(gu),
              lambda: torch.cat([ref._swiglu(*gu[lo:hi].chunk(2, 1)) for _, lo, hi in nonempty]))
    stage("routed.fc2", lambda: down(h, plan.grouped), lambda: ref_fc2(h))
    roots = down(h, plan.grouped)
    reference = ref._moe(x, w)
    stage("routed.restore_and_post_fc2_fp32_combine",
          lambda: fold_expert_roots(roots, plan.restore, scores, x.shape[1]), lambda: reference)
    result = exact(iso._moe(x, w), reference)
    print(json.dumps(dict(kind="ffn_component_correctness", moe_elements_equal=result, route_elements_equal=table_check,
                          max_rows_per_expert=max(hi-lo for _,lo,hi in nonempty),
                          nonempty_experts=len(nonempty), fc1_G=gate_up.leaves, fc2_G=down.leaves,
                          token_tile=gate_up.token_tile, **tags)), flush=True)
    if args.ffn_backward:
        stage_backward(stage, iso, ref, w, x, dense, plan, group_x, gu, h, logits, scores, kw)


@torch.enable_grad()
def stage_backward(stage, iso, ref, w, x, dense, plan, group_x, gu, h, logits, scores, kw):
    """Time only the backward on saved activations, with the normal named-parameter gradient sinks."""
    def trainable(data):
        return data.detach().requires_grad_()

    def grad_fn(y, inputs, dy):
        return lambda: torch.autograd.grad(y, inputs, grad_outputs=dy, retain_graph=True, allow_unused=True)

    def checked_backward(name, y, expected_y, inputs, *, captured=False):
        dy = torch.randn_like(y)
        stage(name + ".backward", grad_fn(y, inputs, dy), grad_fn(expected_y, inputs, dy), captured=captured)

    dp = torch.randn_like(scores)
    stage("router.logits_and_topk.backward", lambda: router.route_backward(dp, x, w.router, logits, **kw),
          lambda: router_ref.route_backward_reference(dp, x, w.router, logits, **kw), captured=False)

    with torch.no_grad():
        dense_gu = torch.cat((iso.linear(x, dense.gate), iso.linear(x, dense.up)), 1)
        dense_h = iso._swiglu(*dense_gu.chunk(2, 1))
    for name, wx, ps in (("dense.fc1_gate_up", x, (dense.gate, dense.up)), ("dense.fc2", dense_h, (dense.down,))):
        a = trainable(wx)
        params = [replace(p, master=trainable(p.master)) for p in ps]
        def dense_projection():
            return torch.cat([iso.linear(a, p) for p in params], 1) if len(params) > 1 else iso.linear(a, params[0])
        y = dense_projection()
        # Op-by-op independent reference for the provider's unsegmented dgrad and wgrad.
        dy = torch.randn_like(y)
        partials = dy.split([p.master.size(0) for p in params], dim=-1)
        @torch.no_grad()
        def dense_ref():
            # The row-parallel and explicit segmented backwards use the stock out= overload.
            def product(a, b, weight):
                if name == "dense.fc2" or iso._split(weight.shape[1], iso.region(weight.shape[0])) > 1:
                    return torch.ops.aten.mm.out(a, b, out=a.new_empty((a.size(0), b.size(1))))
                return torch.mm(a, b)
            dxs = [product(d.contiguous(), p.master, p) for d, p in zip(partials, params)]
            dx = dxs[0] if len(dxs) == 1 else dxs[0] + dxs[1]
            return (dx, *(product(d.contiguous().t(), a, p) for d, p in zip(partials, params)))
        stage(name + ".backward", grad_fn(y, (a, *(p.master for p in params)), dy), dense_ref, captured=False)

    for name, gu_input in (("dense.clamped_swiglu", dense_gu), ("routed.clamped_swiglu", gu)):
        inp = trainable(gu_input)
        y = iso._swiglu(*inp.chunk(2, 1))
        a, b = inp.chunk(2, 1)
        # Independent layout, same BF16 inputs followed by the specified FP32 operations.
        ref_y = torch.cat([ref._swiglu(g, u) for g, u in zip(a.split(32), b.split(32))])
        checked_backward(name, y, ref_y, (inp,))

    def train_expert(e):
        return seams.MlpWeights(*(replace(p, master=trainable(p.master)) for p in (e.gate, e.up, e.down)))
    bank = replace(w, experts=[train_expert(e) for e in w.experts], cache={})
    gate_up, down = grouped_bf16._weights(bank, iso.target_batch)
    offsets = plan.grouped.offsets.tolist()
    spans = [(i, lo, hi) for i, (lo, hi) in enumerate(zip(offsets, offsets[1:])) if lo < hi]
    for name, projection, inp in (("routed.fc1_gate_up", gate_up, group_x), ("routed.fc2", down, h)):
        a = trainable(inp)
        y = projection(a, plan.grouped)
        ys = []
        for i, lo, hi in spans:
            e = bank.experts[i]
            if projection.paired:
                ys.append(torch.cat((ref.linear(a[lo:hi], e.gate), ref.linear(a[lo:hi], e.up)), 1))
            else:
                ys.append(ref.linear(a[lo:hi], e.down))
        checked_backward(name, y, torch.cat(ys), (a, *projection.weights))

    # Actor transport returns FP32 rows and computes the shared BF16 expert on the token home.
    with torch.no_grad():
        roots = down(h, plan.grouped)[plan.restore.long()]
    slots = trainable(roots[:, :-1].float().contiguous())
    shared = trainable(roots[:, -1].contiguous())
    weights = trainable(scores)
    acc = torch.zeros_like(shared, dtype=torch.float32)
    for i in range(weights.shape[1]):
        acc = acc + slots[:, i] * weights[:, i:i + 1]
    combined = (acc + shared.float()).bfloat16()
    dy = torch.randn_like(combined)
    def combine_grads():
        grad = dy.float()
        # Each broadcast score has one batch-shaped reduction over hidden. A separate one-row
        # launch may choose a different FP32 sum tree, unlike the actor's broadcast derivative.
        dscores = torch.stack([(grad * slots[:, i]).sum(dim=1) for i in range(weights.shape[1])], dim=1)
        return grad[:, None] * weights[:, :, None], dscores, dy
    stage("routed.post_fc2_fp32_combine.backward", grad_fn(combined, (slots, weights, shared), dy), combine_grads,
          captured=False)
