"""Check direct BF16 slot GEMMs and their CUDA-graph replays against independent dense expert roots."""
import argparse
import json

import torch

from isoexec.models.glm5_3_flash import bf16
from isoexec.models.glm5_3_flash.tests.bf16_post_down_mega_gpu import oracle
from isoexec.ops.moe.deepseek_v41_sm100 import mega
from isoexec.ops.moe.moe_sm100.sparse_slots import SlotProjections


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda", 0)
    hidden, inter = (512, 256) if args.smoke else (4096, 2048)
    experts, top_k = (3, 2) if args.smoke else (9, 8)
    gen = torch.Generator(device=device).manual_seed(8475)

    def rand(*shape):
        return torch.randn(*shape, device=device, generator=gen, dtype=torch.bfloat16).mul_(.04)

    gu = rand(experts + 1, 2 * inter, hidden)
    down = rand(experts + 1, hidden, inter)
    if args.smoke:
        # Keep exact BF16 words around zero and the gate/up clamp boundary. Paired
        # identity projections isolate activation/fold rounding using the same dense oracle.
        gu.zero_()
        down.zero_()
        diag = torch.arange(inter, device=device)
        gu[:, diag, diag] = 1.
        gu[:, inter + diag, diag] = 1.
        down[:, diag, diag] = 1.
        words = [0, -32768, 1, -32767, 0x0080, -32640, 0x411f, 0x4120, 0x4121, -16095, -16096, -16097]
        x = torch.tensor(words, device=device, dtype=torch.int16).view(torch.bfloat16).repeat((hidden+11)//12)[:hidden].view(1, hidden)
        ids = torch.tensor([[0, 2]], device=device, dtype=torch.int32)
        scores = torch.tensor([[2.**-149, -2.**-126]], device=device, dtype=torch.float32)
        sched = mega.ExpertSchedule.post_down(hidden, inter, 37)
        ref = bf16.Bf16CheckpointProjections(None, 1, 37)
        ref.grouped = False
        got = SlotProjections.bind(gu, down, top_k, sched, limit=10.0).with_router(x, lambda _: (ids, scores))
        expected = oracle(x, ids, scores, gu, down, ref)
        torch.cuda.synchronize()
        assert torch.equal(got.view(torch.int16), expected.view(torch.int16))
        print(json.dumps(dict(clamp_and_signed_words=got.numel())), flush=True)
        gu.copy_(rand(*gu.shape))
        down.copy_(rand(*down.shape))
    for declaration in ((37,) if args.smoke else (37, 211)):
        sched = mega.ExpertSchedule.post_down(hidden, inter, declaration)
        bound = SlotProjections.bind(gu, down, top_k, sched, limit=10.0)
        reference = bf16.Bf16CheckpointProjections(None, 1, declaration)
        reference.grouped = False
        for n in ((1,) if args.smoke else (1, 3, 7, 8, 15)):
            x = rand(n, hidden)
            def new_ids():
                return torch.randn(n, experts, generator=gen, device=device).topk(top_k).indices.sort().values.int()
            ids = new_ids()
            scores = torch.randn(n, top_k, generator=gen, device=device)
            def evaluate():
                # Testing both stream branches requires the real router shape but accepts
                # dynamic oracle-controlled ids/scores to cover unused and signed routes.
                return bound.with_router(x, lambda _: (ids, scores))
            actual = evaluate()
            torch.cuda.synchronize()
            def check(y):
                expected = oracle(x, ids, scores, gu, down, reference)
                mismatch = (y.view(torch.int16) != expected.view(torch.int16)).sum().item()
                if mismatch or not torch.isfinite(y).all().item():
                    raise AssertionError(f"mismatching words={mismatch} for M={n}, schedule={sched}, declaration={declaration}")
            check(actual)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                replay = evaluate()
            for i in range(2):
                x.copy_(rand(n, hidden))
                scores.normal_(generator=gen)
                ids.copy_(new_ids())
                gu[0, :4].copy_(rand(4, hidden))
                down[-1, :4].copy_(rand(4, inter))
                graph.replay()
                torch.cuda.synchronize()
                check(replay)
            del graph
            print(json.dumps(dict(tokens=n, hidden=hidden, inter=inter, declaration=declaration,
                                  schedule=sched, exact_words=3 * n * hidden, weight_route_replays=2)), flush=True)


if __name__ == "__main__":
    main()
