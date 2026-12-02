"""Compare a checkpoint MoE layer on one TP=EP group. Launch with torchrun."""
import argparse
import subprocess
import json
import os
import socket
import statistics
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import torch
import torch.distributed as dist
import pynvml
from bench_glm_flash_bindings import BenchmarkBindings
from flashinfer import autotune
from flashinfer.autotuner import AutoTuner
from vllm.config import KernelConfig, ModelConfig, ParallelConfig, SchedulerConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import (destroy_distributed_environment, destroy_model_parallel,
                              get_ep_group, get_tp_group, init_distributed_environment, initialize_model_parallel)
from vllm.distributed.parallel_state import graph_capture
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe import fused_moe_make_expert_params_mapping
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.model_executor.model_loader.weight_utils import default_weight_loader, get_quant_config
from vllm.models.glm5next.common.model import Glm5NextMoE
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.worker.workspace import init_workspace_manager

from isoexec.models.glm5_3_flash import config as glm_config, graphs, parallel
from isoexec.models.glm5_3_flash.seams import MlpWeights, MoeWeights, ProjWeight, projections
from isoexec.ops.moe.ep_fixed_order import DistComm



def native_bf16_tactic(forward):
    """Observe one untimed native call using the same lookup context as graph capture."""
    tuner = AutoTuner.get()
    choose = tuner.choose_one
    choices = []

    def observe(op, *args, **kwargs):
        runner, tactic = choose(op, *args, **kwargs)
        if op == "flashinfer::trtllm_bf16_moe":
            # Freshly profiled tactics can be FFI arrays. Disk-cache hits return Python lists.
            choices.append(tactic if isinstance(tactic, int) else [int(field) for field in tactic])
        return runner, tactic

    with patch.object(tuner, "choose_one", observe):
        forward()
    if len(choices) != 1 or choices[0] == -1 or choices[0] == [-1, -1]:
        raise RuntimeError(f"native BF16 MoE benchmark requires a tuned runtime tactic, observed {choices!r}")
    return choices[0]


def load_layer(path, layer_index, cfg, ep, device, deployment_path=None):
    from isoexec.models.glm5_3_flash.layers import Checkpoint

    checkpoint = Checkpoint(path, device)
    prefix = f"model.language_model.layers.{layer_index}.mlp"
    def read(name):
        return checkpoint.get(f"{prefix}.{name}")

    geom = cfg.model_config.hf_text_config
    fp8 = cfg.model_config.quantization is not None
    quant = get_quant_config(cfg.model_config, cfg.load_config) if fp8 else None
    with set_default_torch_dtype(torch.bfloat16), torch.device(device):
        native = Glm5NextMoE(geom, cfg.parallel_config, quant, prefix=prefix).eval()
    params = dict(native.named_parameters(remove_duplicate=False))
    if native.is_fused_shared_expert_enabled:
        raise ValueError("this checkpoint benchmark requires separately loaded native shared weights")
    mapping = fused_moe_make_expert_params_mapping(native, "gate_proj", "down_proj", "up_proj", geom.n_routed_experts)
    local_mapping = {src: (dst, expert, shard) for dst, src, expert, shard in mapping if expert in ep.owned}
    experts = []
    for expert in ep.local:
        shared = expert == geom.n_routed_experts
        group = "shared_experts" if shared else f"experts.{expert}"
        iso_projections = []
        for proj, part in (("gate_proj", 0), ("up_proj", 1), ("down_proj", None)):
            base = f"{group}.{proj}"
            raw = []
            for suffix in (("weight", "weight_scale_inv") if fp8 else ("weight",)):
                key = f"{base}.{suffix}"
                value = read(key)
                if shared:
                    merged = proj if part is None else "gate_up_proj"
                    target = params[f"{group}.{merged}.{suffix}"]
                    loader = getattr(target, "weight_loader", default_weight_loader)
                    loader(target, value, *(() if part is None else (part,)))
                else:
                    dst, expert_id, shard = local_mapping[base + "."]
                    target_name = dst + suffix
                    target = params[target_name]
                    if not target.weight_loader(target, value, target_name, expert_id=expert_id, shard_id=shard,
                                                return_success=True):
                        raise RuntimeError(f"native rank skipped local weight {key}")
                raw.append(value)
            iso_projections.append(ProjWeight.from_checkpoint(*raw, name=f"{prefix}.{base}"))
        experts.append(MlpWeights(*iso_projections))
    router, bias = read("gate.weight"), read("gate.e_score_correction_bias")
    checkpoint.close()
    for name, value in (("gate.weight", router), ("gate.e_score_correction_bias", bias)):
        target = params[name]
        getattr(target, "weight_loader", default_weight_loader)(target, value)
    process_weights_after_loading(native, cfg.model_config, device)
    kernel = native.experts.routed_experts.quant_method.moe_kernel
    backend = type(kernel.fused_experts).__name__
    if fp8 and "TrtLlmFp8" not in backend:
        raise RuntimeError(f"expected TRT-LLM FP8 experts, got {backend}")
    info = dict(checkpoint_dtype="fp8" if fp8 else "bf16", backend=backend, native_prepare_finalize=type(kernel.prepare_finalize).__name__,
                native_aten_control="restored_and_verified" if not fp8 else None,
                native_ep=native.ep_size, native_tp=native.tp_size, native_local_routed=native.n_local_physical_experts,
                native_sequence_parallel=native.is_sequence_parallel)
    if (native.ep_size, native.tp_size, native.n_local_physical_experts) != (ep.size, ep.size, len(ep.owned)):
        raise RuntimeError(f"native sharding differs from IsoExec: {info}")
    weights = MoeWeights(router, bias, experts, geom.num_experts_per_tok, ids=ep.local)
    explicit_deployment = deployment_path is not None
    if deployment_path is None:
        filename = "node4x8_gsm8k.json" if fp8 else "node4x8_gsm8k_bf16.json"
        deployment_path = Path(glm_config.__file__).parent / "deploy" / filename
    deployment = glm_config.Deployment.load(deployment_path)
    if explicit_deployment:
        from isoexec.ops.mm.mm_sm100 import segments

        if segments.TARGET_BATCH != deployment.target_batch:
            raise ValueError(f"ISOEXEC_TARGET_BATCH bound at import ({segments.TARGET_BATCH}) differs from "
                             f"the deployment declaration ({deployment.target_batch})")
    geometry = glm_config.geometry(json.loads((Path(path) / "config.json").read_bytes()))
    glm_config.admit(geometry, deployment)
    if (deployment.projection == "fp8_checkpoint") != fp8:
        raise ValueError("the benchmark deployment must select the checkpoint's published projection dtype")
    iso = projections(deployment, geom=geometry)
    info["declared_target_batch"] = deployment.target_batch
    info["program_digest"] = glm_config.program_identity(geometry, deployment)["digest"]
    if fp8:
        iso.packed(weights)
    else:
        info["grouped_bf16"] = iso.grouped
    return native, iso, weights, info



def native_router_agreement(native, iso_weights, x, reference, native_reference):
    """Read the ids produced by the actual native monolithic kernel on the same failing or passing input."""
    from vllm.model_executor.layers.fused_moe.routed_experts_capturer import RoutedExpertsSink
    from isoexec.models.glm5_3_flash import seams

    layer = native.experts.routed_experts
    rows = []
    sink = RoutedExpertsSink(layer.quant_method.moe_kernel.fused_experts.moe_config, rows.append)
    with patch.object(layer, "routing_sink", sink):
        replay = native(x)
    if len(rows) != 1 or not torch.equal(replay.view(torch.int16), native_reference.view(torch.int16)):
        raise RuntimeError("native route capture did not reproduce the uninstrumented full-layer output")
    native_ids = rows[0].to(torch.int32).sort(dim=-1).values
    ids, _ = seams.route(x, iso_weights)
    if native_ids.shape != ids.shape:
        raise RuntimeError("native and IsoExec routing tables disagree in shape")
    different = (native_ids != ids).any(dim=1)
    error = (native_reference.float()-reference.float()).square().sum(dim=1)
    indices = torch.nonzero(different).flatten()
    # Include only the largest discrepancies and their actual selected sets.
    worst = error.topk(min(x.shape[0], 3)).indices
    return dict(changed_expert_sets=indices.numel(), tokens=x.shape[0],
                squared_error_fraction_on_changed_routes=(error[different].sum()/error.sum().clamp_min(1e-30)).item(),
                largest_error_rows=[dict(row=int(i),iso=ids[i].tolist(),native=native_ids[i].tolist()) for i in worst])

def replay_sizes(event_paths, capture_sizes=()):
    """Count hosted MoE input sizes and outer graph sizes separately for real rollout replay events."""
    counts = {"decode": Counter(), "prefill": Counter()}
    graphs = {"decode": Counter(), "prefill": Counter()}
    ladder = sorted(set(capture_sizes))
    for path in event_paths:
        with path.open() as events:
            for line in events:
                event = json.loads(line)
                if event.get("event") != "replay" or event.get("mode") not in ("FULL", "PIECEWISE"):
                    continue
                phase = "decode" if event["mode"] == "FULL" else "prefill"
                scheduled = sum(event["requests"].values())
                if scheduled <= 0:
                    continue
                captured = event.get("captured_tokens")
                if captured is None and ladder:
                    captured = next((size for size in ladder if size >= scheduled), None)
                    if captured is None:
                        raise ValueError(f"no supplied capture size covers the {scheduled}-token replay in {path}")
                if captured is not None:
                    graphs[phase][int(captured)] += 1
                # The hosted PIECEWISE eager break slices the decoder layer to the scheduled tokens.
                tokens = captured if phase == "decode" and captured is not None else scheduled
                counts[phase][int(tokens)] += 1
    if not any(counts.values()):
        raise ValueError("the supplied rollout logs contain no FULL or PIECEWISE replay events")
    return counts, graphs


def measure(funcs, rounds, replays, modes, *, bindings=None, prepare_round=None):
    samples = {key: [] for key in funcs}
    clean = []
    pynvml.nvmlInit()
    uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
    handle = pynvml.nvmlDeviceGetHandleByUUID("GPU-" + uuid.removeprefix("GPU-"))
    observed = set()
    def has_other_process():
        processes = [p for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle) if p.pid != os.getpid()]
        for p in processes:
            if p.pid not in observed:
                observed.add(p.pid)
                print(json.dumps(dict(event="other_gpu_process", uuid=uuid, worker_pid=os.getpid(),
                                      other_pid=p.pid, used_bytes=p.usedGpuMemory)), flush=True)
        return bool(processes)
    keys = list(funcs)
    for rnd in range(rounds):
        if prepare_round is not None:
            prepare_round(rnd)
        occupied = has_other_process()
        for key in keys[rnd % len(keys):] + keys[:rnd % len(keys)]:
            if bindings is not None:
                (bindings.native if key.startswith("vllm") else bindings.isoexec)()
            if key in modes:
                os.environ["ISOEXEC_GLM53_EP_OVERLAP"] = modes[key]
            dist.barrier()
            fn = funcs[key]
            fn()
            torch.cuda.synchronize()
            start = perf_counter()
            for _ in range(replays):
                fn()
            torch.cuda.synchronize()
            elapsed = torch.tensor((perf_counter() - start) * 1e6 / replays, dtype=torch.float64, device="cuda")
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            samples[key].append(elapsed.item())
        busy = torch.tensor(int(occupied or has_other_process()), device="cuda")
        dist.all_reduce(busy, op=dist.ReduceOp.MAX)
        clean.append(not bool(busy.item()))
    pynvml.nvmlShutdown()
    os.environ["ISOEXEC_GLM53_EP_OVERLAP"] = modes["isoexec"]
    medians = {key: statistics.median([t for t, ok in zip(times, clean) if ok]) if any(clean) else None
               for key, times in samples.items()}
    return medians, samples, clean


def latency_ratios(phase, samples, clean):
    """Compare like execution modes on exactly the same unoccupied interleaved rounds."""
    pairs = {"decode_graph" if phase == "decode" else "prefill_eager": ("isoexec", "vllm")}
    if phase == "prefill" and "isoexec_graph" in samples:
        pairs["prefill_graph"] = ("isoexec_graph", "vllm_graph")
    ratios = {}
    for label, (candidate, native) in pairs.items():
        paired = [(a, b) for a, b, ok in zip(samples[candidate], samples[native], clean, strict=True) if ok]
        if paired:
            ours, theirs = zip(*paired)
            round_ratios = [a / b for a, b in paired]
            ratios[label] = dict(ratio=statistics.median(ours) / statistics.median(theirs),
                                 min_paired=min(round_ratios), max_paired=max(round_ratios), rounds=len(paired))
        else:
            ratios[label] = None
    return ratios


def run(args, cfg, device):
    tp = parallel.DistTp(get_tp_group().device_group)
    ep = parallel.EpGroup.of(cfg.model_config.hf_text_config.n_routed_experts, DistComm(get_ep_group().device_group))
    engine_ep = ep if ep.size > 1 else None
    engine_tp = tp if tp.size > 1 else None
    native, iso, weights, info = load_layer(args.checkpoint, args.layer, cfg, ep, device, args.deployment)
    ranks = [None] * ep.size
    dist.all_gather_object(ranks, {"host": socket.gethostname(), "gpu": str(torch.cuda.get_device_properties(device).uuid)},
                           group=ep.comm.group)
    info.update(ranks=ranks, cuda=torch.version.cuda, torch_version=torch.__version__, layer=args.layer)
    if tp.rank == 0:
        print(json.dumps(info), flush=True)
    bindings = BenchmarkBindings() if info.get("checkpoint_dtype") == "bf16" else None
    if getattr(args, "ffn_ablation", None):
        from glm_flash_bf16_ablation import run as run_ablation
        run_ablation(args, cfg, weights, native, iso, info, bindings, measure)
        return
    if getattr(args, "ffn_components", False):
        if ep.size != 1 or info["checkpoint_dtype"] != "bf16" or not iso.grouped:
            raise ValueError("--ffn-components requires official BF16, grouped experts, and one rank")
        from glm_flash_bf16_components import run_components
        run_components(args, cfg, native, iso, weights, info, measure, bindings)
        return

    if args.post_down_mega:
        if info["checkpoint_dtype"] != "bf16" or args.control_overlap:
            raise ValueError("persistent expert comparison requires a BF16 checkpoint and one candidate arm")
        iso.prepare_engine_experts(weights, engine_tp, engine_ep, cfg.scheduler_config.max_num_batched_tokens)
        prepared = iso.persistent
        if prepared is None:
            raise ValueError("production engine did not admit the persistent expert implementation on this placement")
        info["post_down_mega"] = dict(gate_leaves=prepared.schedule.gate_segments, down_leaves=1,
                                      rows_per_rank=prepared.workspace.cap, scheduler_tokens=cfg.scheduler_config.max_num_batched_tokens)

    corpus = None
    if args.activation_corpus:
        from glm_flash_moe_activations import corpus_rows
        corpus, info["activation_corpus"] = corpus_rows(args.activation_corpus, args.checkpoint, args.layer)

    def run_shape(phase, tokens):
        # Keep graph objects scoped to a single shape. Releasing an old graph within the next
        # capture invalidates the recording, including when a local name is rebound by a with statement.
        from isoexec.ops.moe.glm_checkpoint_sm100 import replicated

        capture_prefill = args.capture_prefill and phase == "prefill" and (
            info.get("checkpoint_dtype") == "bf16" or ep.size == 1 or (os.environ["ISOEXEC_GLM53_EP_OVERLAP"] in
                             ("replicated_decode", "replicated_direct", "replicated_nccl")
                             and tokens <= replicated.MAX_TOKENS and parallel.colocated_tp_ep(tp, ep)))
        seed = args.seed + tokens
        generator = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn(tokens, weights.router.shape[1], dtype=torch.bfloat16, device=device, generator=generator)
        info["activation_source"] = "captured_hidden_rows" if corpus is not None else "seeded_normal"
        info["activation_seed"] = None if corpus is not None else seed
        samples_from_corpus = None
        if corpus is not None:
            if len(corpus) < 2 * tokens or corpus.shape[1] != x.shape[1]:
                raise ValueError("need two disjoint sets of checkpoint activations of the measured shape")
            starts = args.activation_row_starts or (0, len(corpus) - tokens)
            if min(starts) < 0 or max(starts) + tokens > len(corpus) or abs(starts[0] - starts[1]) < tokens:
                raise ValueError("the two measured blocks must be valid disjoint rows in the activation corpus")
            info["activation_row_starts"] = list(starts)
            samples_from_corpus = tuple(corpus[start:start + tokens].to(device) for start in starts)
            x.copy_(samples_from_corpus[0])
        forward_context = torch.inference_mode if args.inference_mode else nullcontext
        def ours():
            if bindings is not None:
                bindings.isoexec()
            with forward_context():
                return iso.moe(x, weights, ep=engine_ep, tp=engine_tp, decode=phase == "decode")
        def theirs():
            if bindings is not None:
                bindings.native()
            with forward_context():
                return native(x)
        # Keep the lookup geometry active for every native call, including graph capture.
        # Otherwise irregular row counts revert to FlashInfer's default power-of-two buckets.
        with set_forward_context(None, cfg, num_tokens=tokens), autotune(tune_mode=False, tuning_buckets=(tokens,), round_up=True):
            modes = {"isoexec": os.environ["ISOEXEC_GLM53_EP_OVERLAP"]}
            with autotune(cache=getattr(args, "native_tuning_cache", None)):
                theirs()
            if info.get("backend") == "TrtLlmBf16ExpertsMonolithic":
                local_tactic = native_bf16_tactic(theirs)
                tactics = [None] * ep.size
                dist.all_gather_object(tactics, local_tactic, group=ep.comm.group)
                info["native_tactics_by_ep_rank"] = tactics
            ours()
            torch.cuda.synchronize()
            if bindings is not None:
                bindings.native()
            native_graph = torch.cuda.CUDAGraph()
            with graph_capture(device) as capture_context:
                with torch.cuda.graph(native_graph, stream=capture_context.stream):
                    native_out = theirs()
            if bindings is not None:
                bindings.isoexec()
            if phase == "decode":
                with graphs.capture() as chain:
                    iso_out = ours()
                funcs = {"isoexec": chain.replay, "vllm": native_graph.replay}
            else:
                funcs = {"isoexec": ours, "vllm": theirs, "vllm_graph": native_graph.replay}
                if capture_prefill:
                    with graphs.capture() as prefill_chain:
                        iso_graph_out = ours()
                    funcs["isoexec_graph"] = prefill_chain.replay
            if args.compare_direct_slots:
                if phase != "decode" or ep.size != 1 or not args.post_down_mega or not args.inference_mode:
                    raise ValueError("direct slot A/B requires the prepared single-device BF16 decode graph")
                info["direct_slot_kernel_selected"] = iso.persistent.slots is not None and tokens == 1
                slot_controls = {}
                if args.direct_slot_control and (tokens != 1 or iso.persistent.slots is None):
                    raise ValueError("a compiled direct slot control needs a selected production slot layer")
                for label, root in args.direct_slot_control:
                    from importlib.util import module_from_spec, spec_from_file_location
                    import sys
                    root = Path(root).resolve()
                    filename = root / "isoexec/ops/moe/moe_sm100/sparse_slots.py"
                    spec = spec_from_file_location(f"isoexec_slot_ablation_{label}", filename)
                    module = module_from_spec(spec)
                    sys.modules[spec.name] = module
                    spec.loader.exec_module(module)
                    control = module.SlotProjections.bind(iso.persistent.gate_up, iso.persistent.down,
                                                          weights.top_k, iso.persistent.schedule, limit=10.0)
                    if control is None:
                        raise ValueError(f"the direct comparison {label} did not admit these weights")
                    with patch.object(iso.persistent, "slots", control):
                        ours()
                        with graphs.capture() as control_graph:
                            result = ours()
                    name = "isoexec_slots_" + label
                    funcs[name] = control_graph.replay
                    slot_controls[name] = result, control_graph, control
                    info.setdefault("slot_control_sources", {})[name] = subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
                with patch.object(iso.persistent, "slots", None):
                    ours()
                    with graphs.capture() as old_slots_chain:
                        old_slots_output = ours()
                    funcs["isoexec_persistent_control"] = old_slots_chain.replay
            if args.control_overlap:
                modes["isoexec_control"] = args.control_overlap
                with patch.dict(os.environ, ISOEXEC_GLM53_EP_OVERLAP=args.control_overlap):
                    ours()
                    if phase == "decode":
                        with graphs.capture() as control_chain:
                            control_out = ours()
                        funcs["isoexec_control"] = control_chain.replay
                    else:
                        funcs["isoexec_control"] = ours
            checks = []
            for check in range(2):
                if samples_from_corpus is None:
                    x.copy_(torch.randn(x.shape, dtype=x.dtype, device=device, generator=generator))
                else:
                    x.copy_(samples_from_corpus[check])
                # Dynamic exact-size exchange in the serial implementation is the IsoExec reference.
                # The direct-BF16 oracle executes every expert independently on the declared K tree.
                bf16 = info.get("checkpoint_dtype") == "bf16"
                reference = patch.multiple(iso, grouped=False, persistent=None) if bf16 else nullcontext()
                if bindings is not None:
                    bindings.isoexec()
                with reference, patch.dict(os.environ, ISOEXEC_GLM53_EP_OVERLAP="serial"):
                    ref = iso.moe(x, weights, ep=engine_ep, tp=engine_tp, decode=False)
                native_ref = theirs()
                routes = None
                if bf16 and ep.size == 1 and info["backend"] == "TrtLlmBf16ExpertsMonolithic":
                    routes = native_router_agreement(native, weights, x, ref, native_ref)
                if phase == "decode":
                    for name, fn in funcs.items():
                        if bindings is not None:
                            (bindings.native if name.startswith("vllm") else bindings.isoexec)()
                        fn()
                else:
                    iso_out = ours()
                    native_graph.replay()
                    if capture_prefill:
                        prefill_chain.replay()
                        graph_error = (iso_graph_out.view(torch.int16) != ref.view(torch.int16)).sum()
                        dist.all_reduce(graph_error, op=dist.ReduceOp.MAX)
                        if graph_error.item():
                            raise RuntimeError("IsoExec prefill graph differs from ordered serial reference")
                if args.control_overlap:
                    if phase != "decode":
                        with patch.dict(os.environ, ISOEXEC_GLM53_EP_OVERLAP=args.control_overlap):
                            control_out = ours()
                    control_error = (control_out.view(torch.int16) != ref.view(torch.int16)).sum()
                    dist.all_reduce(control_error, op=dist.ReduceOp.MAX)
                    if control_error.item():
                        raise RuntimeError("IsoExec control differs from the ordered serial reference")
                if args.compare_direct_slots:
                    for name, (result, *_) in slot_controls.items():
                        if not torch.equal(result.view(torch.int16), ref.view(torch.int16)):
                            raise RuntimeError(f"{name} differs from the scheduled expert oracle")
                if args.compare_direct_slots and not torch.equal(old_slots_output.view(torch.int16), ref.view(torch.int16)):
                    raise RuntimeError("frozen persistent graph differs from the independently evaluated experts")
                if iso_out.dtype != torch.bfloat16 or native_out.dtype != torch.bfloat16:
                    raise RuntimeError("both arms must return BF16")
                error = torch.stack(((iso_out.view(torch.int16) != ref.view(torch.int16)).sum(),
                                     (native_out.view(torch.int16) != native_ref.view(torch.int16)).sum(),
                                     (~torch.isfinite(iso_out) | ~torch.isfinite(native_out)).sum()))
                dist.all_reduce(error, op=dist.ReduceOp.MAX)
                if error[0].item() or error[2].item() or (args.post_down_mega and error[1].item()):
                    raise RuntimeError(f"schedule or finiteness check failed: {error.tolist()}")
                rel = (iso_out.float() - native_out.float()).norm() / native_out.float().norm().clamp_min(1e-20)
                dist.all_reduce(rel, op=dist.ReduceOp.MAX)
                summary = dict(iso_mismatch=int(error[0]), native_vs_eager_mismatch=int(error[1]),
                               native_relative_l2=rel.item(), native_routes=routes)
                if samples_from_corpus is not None:
                    from isoexec.models.glm5_3_flash import seams
                    if bindings is not None:
                        bindings.isoexec()
                    selected, _ = seams.route(x, weights)
                    counts = torch.bincount(selected.reshape(-1).long(), minlength=weights.count).cpu()
                    summary["expert_rows"] = counts.tolist()
                    summary["active_experts"] = torch.count_nonzero(counts).item()
                    summary["largest_expert_tokens"] = counts.max().item()
                checks.append(summary)
            restore_sample = (lambda rnd: x.copy_(samples_from_corpus[rnd % 2])) if samples_from_corpus is not None else None
            med, samples, clean = measure(funcs, args.rounds, args.replays, modes, bindings=bindings,
                                          prepare_round=restore_sample)
            if tp.rank == 0:
                mode = modes["isoexec"]
                transport = "local" if ep.size == 1 else "dispatch_and_return"
                bf16 = info.get("checkpoint_dtype") == "bf16"
                if (ep.size > 1 and mode.startswith("replicated") and tokens <= replicated.MAX_TOKENS
                        and (not bf16 or iso.grouped) and parallel.colocated_tp_ep(tp, ep)):
                    direct = not bf16 and mode == "replicated_direct"
                    peers = (ep.emap.E + ep.size - 1) // ep.size + 1 if direct else 0
                    key = (x.shape[1], weights.top_k, x.device, peers)
                    region = getattr(ep.comm, "_glm_fp32_regions", {}).get(key)
                    if mode != "replicated_nccl" and region is not None:
                        transport = "symmetric_expert_rows" if direct else "symmetric_route_slots"
                    else:
                        multi_host = len({r["host"] for r in ranks}) > 1
                        transport = ("nccl_ragged_return" if not bf16 and phase == "prefill" and multi_host else
                                     "nccl_all_gather_roots" if tokens < ep.size else "nccl_return_to_home")
                if args.post_down_mega and ep.size > 1:
                    transport = ("replicated_bf16_expert_roots" if getattr(iso.persistent.workspace, "replicated", False)
                                 else "symmetric_fp32_expert_roots")
                graph_transport = transport
                if transport == "nccl_ragged_return":
                    graph_transport = "nccl_all_gather_roots" if tokens < ep.size else "nccl_return_to_home"
                ratios = latency_ratios(phase, samples, clean)
                ratio_key = "isoexec_over_native" if info.get("checkpoint_dtype") == "bf16" else "isoexec_over_trtllm"
                print(json.dumps(dict(phase=phase, tokens=tokens, tp=tp.size, ep=ep.size, shared=True,
                                      transport=transport, graph_transport=graph_transport if phase == "decode" or capture_prefill else None,
                                      graph_replay=phase == "decode", overlap=mode, inference_mode=args.inference_mode,
                                      isoexec_graph_segments=(chain.segments if phase == "decode" else
                                                              prefill_chain.segments if capture_prefill else None),
                                      checks=checks, median_us=med, round_us=samples, clean_rounds=clean,
                                      **{ratio_key: ratios},
                                      replays_per_round=args.replays, control_overlap=args.control_overlap,
                                      rl_replay_count=args.observed.get(phase, {}).get(tokens),
                                      rl_outer_graph_replay_count=args.graph_observed.get(phase, {}).get(tokens),
                                      rl_capture_sizes=args.rl_capture_sizes,
                                      capture_prefill=capture_prefill, native_dispatch=bindings.receipt() if bindings is not None else None,
                                      **info)), flush=True)
            if args.compare_direct_slots:
                from torch.profiler import ProfilerActivity, profile
                for arm, fn in funcs.items():
                    (bindings.native if arm == "vllm" else bindings.isoexec)()
                    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                        fn()
                        torch.cuda.synchronize()
                    kernels = [(event.name, event.device_time_total) for event in prof.events()
                               if event.device_type == torch.autograd.DeviceType.CUDA]
                    print(json.dumps(dict(kind="serving_decode_graph_kernels", arm=arm, tokens=tokens,
                                          kernels=kernels)), flush=True)
            if getattr(args, "kernel_profile", False):
                # Per-kernel device time of each arm (CUPTI), every rank entering each arm together
                from torch.profiler import ProfilerActivity, profile
                for name, fn in funcs.items():
                    if bindings is not None:
                        (bindings.native if name.startswith("vllm") else bindings.isoexec)()
                    fn()
                    torch.cuda.synchronize()
                    dist.barrier()
                    with profile(activities=[ProfilerActivity.CUDA]) as prof:
                        for _ in range(args.replays):
                            fn()
                        torch.cuda.synchronize()
                    kernels = {}
                    for event in prof.events():
                        if event.device_type == torch.autograd.DeviceType.CUDA:
                            kernels.setdefault(event.name[:90], []).append(event.device_time_total)
                    span = sorted((e.time_range.start, e.time_range.end) for e in prof.events()
                                  if e.device_type == torch.autograd.DeviceType.CUDA)
                    record = dict(kind="arm_kernels", arm=name, phase=phase, tokens=tokens, rank=tp.rank,
                                  per_call_us={k: round(sum(v) / args.replays, 1) for k, v in kernels.items()},
                                  calls={k: len(v) / args.replays for k, v in kernels.items()},
                                  span_per_call_us=round((span[-1][1] - span[0][0]) / args.replays, 1) if span else None)
                    gathered = [None] * tp.size
                    dist.all_gather_object(gathered, record)
                    if tp.rank == 0:
                        for item in gathered:
                            print(json.dumps(item), flush=True)
            if args.profile:
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                for name, fn in funcs.items():
                    if bindings is not None:
                        (bindings.native if name.startswith("vllm") else bindings.isoexec)()
                    if name in modes:
                        os.environ["ISOEXEC_GLM53_EP_OVERLAP"] = modes[name]
                    for rep in range(3):
                        dist.barrier()
                        torch.cuda.synchronize()
                        with torch.cuda.nvtx.range(f"glm_layer/{phase}/{tokens}/{name}/{rep}"):
                            fn()
                            torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
                os.environ["ISOEXEC_GLM53_EP_OVERLAP"] = modes["isoexec"]

    for phase, sizes in (("decode", args.decode), ("prefill", args.prefill)):
        for tokens in sizes:
            run_shape(phase, tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--deployment", type=Path, help="IsoExec policy declaration, independent of runtime row counts")
    parser.add_argument("--seed", type=int, default=790, help="base seed for independent synthetic activation sets")
    parser.add_argument("--single-device", action="store_true",
                        help="benchmark one local device using a private rendezvous without torchrun")
    parser.add_argument("--decode", nargs="*", type=int, default=[2, 8, 16])
    parser.add_argument("--prefill", nargs="*", type=int, default=[64, 256])
    parser.add_argument("--activation-row-starts", type=int, nargs=2, metavar=("START1", "START2"),
                        help="test two disjoint blocks at these exact offsets in the activation corpus")
    parser.add_argument("--activation-corpus", type=Path, help="captured BF16 expert input rows from the real checkpoint")
    parser.add_argument("--engine-step-capacity", type=int,
                        help="fixed maximum scheduled tokens for both real engine providers across the shape sweep")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--replays", type=int, default=5)
    parser.add_argument("--control-overlap", help="interleave a second IsoExec mode using the same weights and inputs")
    parser.add_argument("--capture-prefill", action="store_true", help="also time and verify a capturable prefill arm")
    parser.add_argument("--post-down-mega", action="store_true",
                        help="compare the persistent BF16 post-down schedule with stock on one NVLink group")
    parser.add_argument("--ffn-components", action="store_true",
                        help="time and verify individual BF16 FFN/router stages and trace actual native fused kernels")
    parser.add_argument("--ffn-ablation", nargs=4, type=Path, metavar=("OLD_TREE", "OLD_SO", "SEPARATE_TREE", "SEPARATE_SO"),
                        help="interleave legacy host cut, CUDA graph, row fusion, tile change, and FC1 fusion")
    parser.add_argument("--ffn-completed", nargs="*", default=[], metavar="STAGE",
                        help="verified component stages carried forward by the per-shape supervisor")
    parser.add_argument("--shared-expert-only", action="store_true", help="isolate the real stock separate shared MLP and corresponding IsoExec stages")
    parser.add_argument("--ffn-backward", action="store_true", help="include autograd dgrad and wgrad costs")
    parser.add_argument("--ffn-backward-only", action="store_true", help="verify forward and time only its backward")
    parser.add_argument("--native-tuning-cache", help="FlashInfer's persistent tactic JSON for this device, EP and shape")
    parser.add_argument("--inference-mode", action="store_true",
                        help="run both provider forwards under the vLLM inference context, including graph recording")
    parser.add_argument("--direct-slot-control", action="append", default=[], nargs=2, metavar=("LABEL", "ROOT"),
                        help="bind another local slot implementation to the same weights and router for graph comparison")
    parser.add_argument("--compare-direct-slots", action="store_true", help="interleave the released persistent graph with the selected route-slot implementation and stock")
    parser.add_argument("--profile", action="store_true", help="mark per-arm NVTX ranges for an Nsight Systems trace")
    parser.add_argument("--kernel-profile", action="store_true", help="print per-kernel device time of every arm (CUPTI)")
    parser.add_argument("--rl-events", type=Path, nargs="+",
                        help="use shapes observed in these rollout replay logs for decode and prefill")
    parser.add_argument("--rl-capture-sizes", type=int, nargs="+", default=[],
                        help="include padded graph sizes from the rollout's single-DP capture ladder when absent in events")
    args = parser.parse_args()
    if args.ffn_backward_only:
        args.ffn_backward = True
    if args.shared_expert_only:
        args.ffn_components = True
        if args.ffn_backward or args.ffn_backward_only:
            parser.error("the separate stock vLLM shared module provides inference controls")
    if args.ffn_backward and not args.ffn_components:
        parser.error("--ffn-backward requires --ffn-components")
    args.observed, args.graph_observed = replay_sizes(args.rl_events, args.rl_capture_sizes) if args.rl_events else ({}, {})
    if args.observed:
        args.decode = sorted(args.observed["decode"])
        args.prefill = sorted(args.observed["prefill"].keys() | args.graph_observed["prefill"].keys())
    os.environ.setdefault("ISOEXEC_GLM53_EP_OVERLAP", "dispatch_dense")
    if args.single_device:
        if int(os.environ.get("WORLD_SIZE", 1)) != 1:
            parser.error("--single-device cannot run in a multi-rank job")
        size, rank, local = 1, 0, 0
    else:
        size, rank, local = (int(os.environ[key]) for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK"))
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    model = ModelConfig(model=str(args.checkpoint), dtype="bfloat16", max_model_len=1024)
    pc = ParallelConfig(tensor_parallel_size=size, enable_expert_parallel=True)
    # The FP8 comparison pins the existing TRT-LLM control. BF16 uses the native serving backend
    # selected for the published checkpoint; its actual kernel class is retained in every measurement.
    kernels = KernelConfig(moe_backend="flashinfer_trtllm") if model.quantization is not None else KernelConfig()
    largest = max([1, *args.decode, *args.prefill])
    if args.engine_step_capacity is not None and args.engine_step_capacity < largest:
        parser.error("--engine-step-capacity must cover the largest timed step")
    scheduler = SchedulerConfig.default_factory(
        max_model_len=model.max_model_len,
        max_num_batched_tokens=args.engine_step_capacity or max(SchedulerConfig.DEFAULT_MAX_NUM_BATCHED_TOKENS, largest))
    cfg = VllmConfig(model_config=model, parallel_config=pc, kernel_config=kernels, scheduler_config=scheduler)
    rendezvous = TemporaryDirectory(prefix="glm-ffn-rdzv-") if args.single_device else nullcontext(None)
    with rendezvous as directory, set_current_vllm_config(cfg), torch.no_grad():
        init_method = (Path(directory) / "store").as_uri() if directory else "env://"
        init_distributed_environment(size, rank, init_method, local)
        initialize_model_parallel(size)
        init_workspace_manager(device)
        try:
            run(args, cfg, device)
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


if __name__ == "__main__":
    main()
