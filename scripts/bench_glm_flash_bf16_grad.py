"""Measure GLM BF16 actor gradients on a single GPU without loading the native inference engine."""
import argparse
import os
import statistics
import time
from pathlib import Path

import pynvml as nv
import torch

from isoexec.models.glm5_3_flash import seams
from isoexec.models.glm5_3_flash.bf16 import Bf16CheckpointProjections
from isoexec.models.glm5_3_flash.layers import Checkpoint
from glm_flash_bf16_components import measure_shape


class ActorBindings:
    @staticmethod
    def isoexec():
        from isoexec.models.deepseek_v4_1_flash.providers import install_projection_gemm

        install_projection_gemm()

    @staticmethod
    def receipt():
        return {"arm": "isoexec_actor", "native_inference_weights_loaded": False}


def measure(funcs, rounds, replays, modes, *, bindings):
    if set(funcs) != {"isoexec"}:
        raise ValueError("the actor backward timer expects a single training provider")
    uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
    handle = nv.nvmlDeviceGetHandleByUUID("GPU-" + uuid.removeprefix("GPU-"))
    def free():
        return all(p.pid == os.getpid() for p in nv.nvmlDeviceGetComputeRunningProcesses(handle))
    times, clean = [], []
    fn = funcs["isoexec"]
    for _ in range(rounds):
        idle = free()
        fn()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(replays):
            fn()
        torch.cuda.synchronize()
        times.append(1e6 * (time.perf_counter()-start) / replays)
        clean.append(idle and free())
    median = statistics.median(t for t, ok in zip(times, clean) if ok) if any(clean) else None
    return {"isoexec": median}, {"isoexec": times}, clean


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--replays", type=int, default=5)
    parser.add_argument("--ffn-completed", nargs="*", default=[])
    args = parser.parse_args()
    if min(args.tokens, args.rounds, args.replays) < 1:
        parser.error("tokens, rounds and replays must be positive")
    args.ffn_backward = args.ffn_backward_only = True
    device = torch.device("cuda", 0)
    source = Checkpoint(args.checkpoint, device=device)
    prefix = f"model.language_model.layers.{args.layer}.mlp"
    router = source.get(f"{prefix}.gate.weight")
    if router.dtype != torch.bfloat16:
        raise ValueError("expected the published BF16 checkpoint")
    experts = [source.mlp(f"{prefix}.experts.{e}") for e in range(router.size(0))]
    experts.append(source.mlp(f"{prefix}.shared_experts"))
    w = seams.MoeWeights(router, source.get(f"{prefix}.gate.e_score_correction_bias"), experts, 8)
    dense = source.mlp("model.language_model.layers.0.mlp")
    source.close()
    x = torch.randn((args.tokens, router.shape[1]), device=device, dtype=torch.bfloat16,
                    generator=torch.Generator(device=device).manual_seed(790 + args.tokens))
    iso = Bf16CheckpointProjections(None, 8, 128)
    if not iso.grouped:
        raise ValueError("actor grouped-gradient profiling requires ISOEXEC_GLM53_GROUPED_BF16=1")
    ref = Bf16CheckpointProjections(None, 8, 128)
    ref.grouped = False
    os.environ.setdefault("ISOEXEC_GLM53_EP_OVERLAP", "dispatch_dense")
    bindings = ActorBindings()
    bindings.isoexec()
    nv.nvmlInit()
    try:
        measure_shape(args, None, iso, ref, w, x, dense, None, measure, {"backend": None}, bindings)
    finally:
        nv.nvmlShutdown()


if __name__ == "__main__":
    main()
