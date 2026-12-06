"""Torchrun checks of the two FP32 transports and replay of changing expert assignments."""
import argparse
import json
import os

import torch
import torch.distributed as dist
from torch.nn import functional as F

from isoexec.models.glm5_3_flash import parallel, seams
from isoexec.models.glm5_3_flash.bf16_replicated import forward_routed
from isoexec.ops.moe.ep_fixed_order import DistComm
from isoexec.ops.moe.glm_checkpoint_sm100 import replicated


def weights(hidden, count, rank_experts, device):
    eye = torch.eye(hidden, dtype=torch.bfloat16, device=device)
    projections = []
    for e in rank_experts:
        matrices = (eye * (e + 1), eye, eye * (2 if e % 2 else -1))
        projections.append(seams.MlpWeights(*(seams.ProjWeight(p) for p in matrices)))
    return seams.MoeWeights(eye.new_zeros(count, hidden), eye.new_zeros(count, dtype=torch.float32),
                            projections, 2, ids=rank_experts)


def reference(x, ids, scores, count):
    # Diagonal BF16 matrices make all GEMM results independently computable with scalar operations.
    def root(e):
        gate = (x * (e + 1)).float().clamp_max(10)
        h = (F.silu(gate) * x.float().clamp(-10, 10)).bfloat16()
        return (h * torch.where(e % 2 == 1, 2, -1)).float()

    acc = torch.zeros_like(x, dtype=torch.float32)
    for slot in range(ids.shape[1]):
        e = ids[:, slot:slot + 1]
        acc = acc + root(e) * scores[:, slot:slot + 1]
    return (acc + root(ids.new_full((len(x), 1), count))).bfloat16()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        count, hidden = 7, 256
        ep = parallel.EpGroup.of(count, DistComm())
        local = weights(hidden, count, ep.local, device)
        for tokens in ([1] if args.smoke else [1, 7, 32, 128, 256]):
            gen = torch.Generator(device=device).manual_seed(301 + tokens)
            x = torch.randn(tokens, hidden, device=device, generator=gen).bfloat16()
            x.masked_fill_(x == 0, 1)
            scores = torch.rand(tokens, 2, device=device, generator=gen)
            ids = torch.arange(2, device=device, dtype=torch.int32).expand(tokens, 2).contiguous()
            for peers in ((False, True) if ep.size > 1 else (False,)):
                def run():
                    return forward_routed(x, local, ep, 128, ids, scores, use_peers=peers)

                actual = run()
                torch.cuda.synchronize()
                assert torch.equal(actual.view(torch.int16), reference(x, ids, scores, count).view(torch.int16))
                if not args.smoke:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        out = run()
                    for shift in (1, count - 2, 0):
                        first = (torch.arange(tokens, device=device, dtype=ids.dtype) + shift) % (count - 1)
                        ids.copy_(torch.stack((first, first + 1), dim=1))
                        x.neg_()
                        graph.replay()
                        torch.cuda.synchronize()
                        assert torch.equal(out.view(torch.int16), reference(x, ids, scores, count).view(torch.int16))
                    del graph
                region = replicated._peer_region(ep, hidden, 2, device) if peers else None
                if ep.rank == 0:
                    print(json.dumps(dict(tokens=tokens, ranks=ep.size, hidden=hidden,
                                          transport=("local" if ep.size == 1 else
                                                     "symmetric" if region is not None else "nccl"),
                                          exact_bf16_words=tokens * hidden,
                                          changed_route_replays=0 if args.smoke else 3)), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
