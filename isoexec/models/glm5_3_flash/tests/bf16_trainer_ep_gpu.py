"""Torchrun a physical TP/EP check of the first MoE layer of the published GLM BF16 checkpoint."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
from unittest.mock import patch
import time

import torch
import torch.distributed as dist

from isoexec.models.glm5_3_flash import parallel, seams
from isoexec.models.glm5_3_flash.bf16 import Bf16CheckpointProjections
from isoexec.models.glm5_3_flash.layers import Checkpoint
from isoexec.ops.moe.ep_fixed_order import DistComm
from isoexec.schema import Axis, Placement


def materialize(checkpoint, device, cases):
    config = json.loads((checkpoint / "config.json").read_text())
    assert not config.get("quantization_config") and config["text_config"]["dtype"] == "bfloat16"
    ck = Checkpoint(checkpoint, device)
    mlp = "model.language_model.layers.3.mlp"
    router = ck.get(mlp + ".gate.weight").requires_grad_()
    bias = ck.get(mlp + ".gate.e_score_correction_bias")
    shared = ck.mlp(mlp + ".shared_experts")
    stub = seams.MoeWeights(router, bias, [None] * len(router) + [shared], 8)
    active = set()
    with torch.no_grad():
        for x, _ in cases:
            # Uniform decode may hand an owner a padded zero-valued row.
            ids, _ = seams.route(torch.cat((x, torch.zeros_like(x[:1]))), stub)
            torch.cuda.synchronize()
            active.update(ids.unique().tolist())
    if os.environ.get("ISOEXEC_GLM53_GROUPED_BF16") == "1":
        active = set(range(len(router)))  # grouped launches take a table of all registered pointers
    # An unselected expert carries no valid GEMM operand: an unexpected access fails a shape
    # check. Every row the program executes comes from an actual released checkpoint tensor.
    missing = seams.ProjWeight(torch.empty(0, 0, device=device, dtype=torch.bfloat16))
    unused = seams.MlpWeights(missing, missing, missing)
    experts = [ck.mlp(f"{mlp}.experts.{i}") if i in active else unused for i in range(len(router))]
    experts.append(shared)
    for i in [*sorted(active), len(router)]:
        for weight in experts[i].trainable().values():
            weight.requires_grad_()
    return seams.MoeWeights(router, bias, experts, 8)


def differentiate(binding, weights, x, dy, ep=None, tp=None):
    x = x.detach().requires_grad_()
    y = binding.moe(x, weights, ep=ep, tp=tp)
    torch.cuda.synchronize()
    parameters = {name: p for name, p in weights.trainable().items() if p.requires_grad}
    grads = torch.autograd.grad(y, (x, *parameters.values()), dy.contiguous())
    torch.cuda.synchronize()
    return y.detach(), grads[0], dict(zip(parameters, grads[1:]))


def equal(x, y, label):
    bits = torch.int16 if x.dtype == torch.bfloat16 else torch.int32
    bad = torch.count_nonzero(x.view(bits) != y.view(bits)).item()
    if bad:
        raise AssertionError(f"{label}: {bad} differing words of {x.numel()}")
    return x.numel()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--tokens", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--rounds", type=int, default=0)
    args = ap.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(seconds=180))
    try:
        world = dist.get_world_size()
        tp = parallel.DistTp(dist.group.WORLD)
        ep = parallel.EpGroup.of(288, DistComm())
        axis = Axis(world, tp.rank, dist.group.WORLD)
        one = Axis(1, 0)
        placement = Placement(axis, axis, one, one, one, one, "trainer", 8)
        distributed = Bf16CheckpointProjections(placement, 8, 128)
        baseline = Bf16CheckpointProjections(None, 8, 128)
        cases = []
        for tokens in ([1] if args.smoke else args.tokens):
            gen = torch.Generator(device="cuda").manual_seed(640 + tokens)
            x = torch.randn(tokens, 4096, generator=gen, device="cuda", dtype=torch.bfloat16)
            dy = torch.randn(x.shape, generator=gen, device="cuda", dtype=x.dtype)
            cases.append((x, dy))
        full = materialize(args.checkpoint, f"cuda:{rank}", cases)
        local = seams.MoeWeights(full.router, full.bias, [full.experts[i] for i in ep.local], full.top_k, ids=ep.local)
        torch.cuda.synchronize()
        for x, dy in cases:
            tokens = len(x)
            out, dx, gradients = differentiate(distributed, local, x, dy, ep, tp)
            if args.smoke:
                assert torch.isfinite(out).all() and torch.isfinite(dx).all() and (dx != 0).any()
                assert torch.isfinite(gradients["gate.weight"]).all() and (gradients["gate.weight"] != 0).any()
                print(json.dumps({"stage": "official-bf16-trainer-ep-smoke", "rank": rank,
                                  "world": world, "tokens": tokens, "forward_backward_completed": True}), flush=True)
                continue
            expected, ref_dx, ref_gradients = differentiate(baseline, full, x, dy)
            with torch.no_grad():
                engine = distributed.moe(x, local, ep=ep, tp=tp)
            words = {"forward": equal(out, expected, "distributed trainer forward"),
                     "engine": equal(out, engine, "distributed engine/trainer"),
                     "dx": equal(dx, ref_dx, "token dX"), "owned_weights": 0, "replicated_weights": 0}
            lo, hi = parallel.train_spans(len(x), world)[tp.rank]
            raw_router = []
            original = seams.route_backward
            def keep_raw_router(*args):
                result = original(*args)
                raw_router.append(result[1])
                return result
            with patch.object(seams, "route_backward", keep_raw_router):
                _, _, home_gradients = differentiate(baseline, full, x[lo:hi], dy[lo:hi])
            home_gradients["gate.weight"] = (raw_router[0] if raw_router
                                              else torch.zeros_like(full.router, dtype=torch.float32))
            for key, actual in gradients.items():
                if key == "gate.weight" or key.startswith("shared_experts."):
                    expected_grad = ep.comm.sum(home_gradients[key].float()).to(actual.dtype)
                    words["replicated_weights"] += equal(actual, expected_grad, key)
                else:
                    words["owned_weights"] += equal(actual, ref_gradients[key], key)
            print(json.dumps({"stage": "official-bf16-trainer-ep-check", "rank": rank, "world": world,
                              "tokens": tokens, "equal_words": words}), flush=True)
            del gradients, ref_gradients, home_gradients
            for i in range(args.rounds):
                dist.barrier()
                start = time.monotonic()
                result = differentiate(distributed, local, x, dy, ep, tp)
                elapsed = time.monotonic() - start
                del result
                worst = torch.tensor(elapsed, dtype=torch.float64, device="cuda")
                dist.all_reduce(worst, op=dist.ReduceOp.MAX)
                if dist.get_rank() == 0:
                    print(json.dumps({"round": i, "tokens": tokens, "max_rank_forward_backward_s": worst.item()}),
                          flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
