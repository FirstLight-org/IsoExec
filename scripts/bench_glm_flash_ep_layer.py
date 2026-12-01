"""Compare a checkpoint MoE layer on one TP=EP group. Launch with torchrun."""
import argparse
import json
import os
import statistics
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
import torch.distributed as dist
import pynvml
from flashinfer import autotune
from safetensors import safe_open
from vllm.config import KernelConfig, ModelConfig, ParallelConfig, VllmConfig, set_current_vllm_config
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


def load_layer(path, layer_index, cfg, ep, device):
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = f"model.language_model.layers.{layer_index}.mlp"
    def read(name):
        key = f"{prefix}.{name}"
        with safe_open(path / index[key], framework="pt") as f:
            return f.get_tensor(key)

    geom = cfg.model_config.hf_text_config
    quant = get_quant_config(cfg.model_config, cfg.load_config)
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
            for suffix in ("weight", "weight_scale_inv"):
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
                raw.append(value.to(device))
            iso_projections.append(ProjWeight.from_checkpoint(*raw, name=f"{prefix}.{base}"))
        experts.append(MlpWeights(*iso_projections))
    router, bias = read("gate.weight"), read("gate.e_score_correction_bias")
    for name, value in (("gate.weight", router), ("gate.e_score_correction_bias", bias)):
        target = params[name]
        getattr(target, "weight_loader", default_weight_loader)(target, value)
    process_weights_after_loading(native, cfg.model_config, device)
    kernel = native.experts.routed_experts.quant_method.moe_kernel
    backend = type(kernel.fused_experts).__name__
    if "TrtLlmFp8" not in backend:
        raise RuntimeError(f"expected TRT-LLM FP8 experts, got {backend}")
    info = dict(backend=backend, native_prepare_finalize=type(kernel.prepare_finalize).__name__,
                native_ep=native.ep_size, native_tp=native.tp_size, native_local_routed=native.n_local_physical_experts,
                native_sequence_parallel=native.is_sequence_parallel)
    if (native.ep_size, native.tp_size, native.n_local_physical_experts) != (ep.size, ep.size, len(ep.owned)):
        raise RuntimeError(f"native sharding differs from IsoExec: {info}")
    weights = MoeWeights(router.to(device), bias.to(device), experts, geom.num_experts_per_tok, ids=ep.local)
    declaration = Path(glm_config.__file__).parent / "deploy/node4x8_gsm8k.json"
    iso = projections(glm_config.Deployment.load(declaration))
    iso.packed(weights)
    return native, iso, weights, info


def measure(funcs, rounds, replays, modes):
    samples = {key: [] for key in funcs}
    clean = []
    pynvml.nvmlInit()
    uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
    handle = pynvml.nvmlDeviceGetHandleByUUID("GPU-" + uuid.removeprefix("GPU-"))
    def has_other_process():
        return any(p.pid != os.getpid() for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle))
    keys = list(funcs)
    for rnd in range(rounds):
        occupied = has_other_process()
        for key in keys[rnd % len(keys):] + keys[:rnd % len(keys)]:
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
    medians = {key: statistics.median([t for t, ok in zip(times, clean) if ok] or times)
               for key, times in samples.items()}
    return medians, samples, clean


def run(args, cfg, device):
    tp = parallel.DistTp(get_tp_group().device_group)
    ep = parallel.EpGroup.of(cfg.model_config.hf_text_config.n_routed_experts, DistComm(get_ep_group().device_group))
    if ep.size < 2:
        raise ValueError("at least two B200s are required")
    native, iso, weights, info = load_layer(args.checkpoint, args.layer, cfg, ep, device)
    if tp.rank == 0:
        print(json.dumps(info), flush=True)
    for phase, sizes in (("decode", args.decode), ("prefill", args.prefill)):
        for tokens in sizes:
            generator = torch.Generator(device=device).manual_seed(790 + tokens)
            x = torch.randn(tokens, weights.router.shape[1], dtype=torch.bfloat16, device=device, generator=generator)
            def ours():
                return iso.moe(x, weights, ep=ep, tp=tp, decode=phase == "decode")
            def theirs():
                return native(x)
            with set_forward_context(None, cfg, num_tokens=tokens):
                modes = {"isoexec": os.environ["ISOEXEC_GLM53_EP_OVERLAP"]}
                with autotune(tuning_buckets=(tokens,), round_up=True):
                    theirs()
                ours()
                torch.cuda.synchronize()
                native_graph = torch.cuda.CUDAGraph()
                with graph_capture(device) as capture_context:
                    with torch.cuda.graph(native_graph, stream=capture_context.stream):
                        native_out = theirs()
                if phase == "decode":
                    with graphs.capture() as chain:
                        iso_out = ours()
                    funcs = {"isoexec": chain.replay, "vllm": native_graph.replay}
                else:
                    funcs = {"isoexec": ours, "vllm": theirs, "vllm_graph": native_graph.replay}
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
                for _ in range(2):
                    x.copy_(torch.randn(x.shape, dtype=x.dtype, device=device, generator=generator))
                    # Dynamic exact-size exchange in the serial implementation is the IsoExec reference.
                    with patch.dict(os.environ, ISOEXEC_GLM53_EP_OVERLAP="serial"):
                        ref = iso.moe(x, weights, ep=ep, tp=tp, decode=False)
                    native_ref = theirs()
                    if phase == "decode":
                        for fn in funcs.values():
                            fn()
                    else:
                        iso_out = ours()
                        native_graph.replay()
                    if args.control_overlap:
                        if phase != "decode":
                            with patch.dict(os.environ, ISOEXEC_GLM53_EP_OVERLAP=args.control_overlap):
                                control_out = ours()
                        control_error = (control_out.view(torch.int16) != ref.view(torch.int16)).sum()
                        dist.all_reduce(control_error, op=dist.ReduceOp.MAX)
                        if control_error.item():
                            raise RuntimeError("IsoExec control differs from the ordered serial reference")
                    if iso_out.dtype != torch.bfloat16 or native_out.dtype != torch.bfloat16:
                        raise RuntimeError("both arms must return BF16")
                    error = torch.stack(((iso_out.view(torch.int16) != ref.view(torch.int16)).sum(),
                                         (native_out.view(torch.int16) != native_ref.view(torch.int16)).sum(),
                                         (~torch.isfinite(iso_out) | ~torch.isfinite(native_out)).sum()))
                    dist.all_reduce(error, op=dist.ReduceOp.MAX)
                    if error[0].item() or error[2].item():
                        raise RuntimeError(f"schedule or finiteness check failed: {error.tolist()}")
                    rel = (iso_out.float() - native_out.float()).norm() / native_out.float().norm().clamp_min(1e-20)
                    dist.all_reduce(rel, op=dist.ReduceOp.MAX)
                    checks.append(dict(iso_mismatch=int(error[0]), native_vs_eager_mismatch=int(error[1]),
                                       native_relative_l2=rel.item()))
                med, samples, clean = measure(funcs, args.rounds, args.replays, modes)
                if tp.rank == 0:
                    print(json.dumps(dict(phase=phase, tokens=tokens, tp=tp.size, ep=ep.size, shared=True,
                                          graph_replay=phase == "decode", overlap=os.environ["ISOEXEC_GLM53_EP_OVERLAP"],
                                          checks=checks, median_us=med, round_us=samples, clean_rounds=clean,
                                          replays_per_round=args.replays, control_overlap=args.control_overlap,
                                          **info)), flush=True)
                if args.profile:
                    torch.cuda.synchronize()
                    torch.cuda.cudart().cudaProfilerStart()
                    for name, fn in funcs.items():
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--decode", nargs="*", type=int, default=[2, 8, 16])
    parser.add_argument("--prefill", nargs="*", type=int, default=[64, 256])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--replays", type=int, default=5)
    parser.add_argument("--control-overlap", help="interleave a second IsoExec mode using the same weights and inputs")
    parser.add_argument("--profile", action="store_true", help="mark per-arm NVTX ranges for an Nsight Systems trace")
    args = parser.parse_args()
    os.environ.setdefault("ISOEXEC_GLM53_EP_OVERLAP", "dispatch_dense")
    size, rank, local = (int(os.environ[key]) for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK"))
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    model = ModelConfig(model=str(args.checkpoint), dtype="bfloat16", max_model_len=1024)
    pc = ParallelConfig(tensor_parallel_size=size, enable_expert_parallel=True)
    cfg = VllmConfig(model_config=model, parallel_config=pc, kernel_config=KernelConfig(moe_backend="flashinfer_trtllm"))
    with set_current_vllm_config(cfg), torch.no_grad():
        init_distributed_environment(size, rank, "env://", local)
        initialize_model_parallel(size)
        init_workspace_manager(device)
        try:
            run(args, cfg, device)
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


if __name__ == "__main__":
    main()
