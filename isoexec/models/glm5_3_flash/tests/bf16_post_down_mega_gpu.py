"""Compare post-down MegaMoE with independently evaluated BF16 expert projections on one SM100."""
import argparse
import json

import torch

from isoexec.models.glm5_3_flash import bf16, seams
from isoexec.ops.moe.deepseek_v41_sm100 import mega


def oracle(x, ids, weights, gu, down, model, *, return_roots=False):
    values = []
    for expert, (gate_up, proj) in enumerate(zip(gu, down)):
        gate, up = gate_up.chunk(2)
        expert_weights = seams.MlpWeights(*(seams.ProjWeight(t) for t in (gate, up, proj)))
        values.append(model.mlp(x, expert_weights).float())
    rows = torch.arange(len(x), device=x.device)
    roots = torch.stack(values)
    out = torch.zeros_like(x, dtype=torch.float32)
    for slot in range(ids.shape[1]):
        out = out + roots[ids[:, slot].long(), rows] * weights[:, slot:slot+1]
    result = (out + roots[-1]).bfloat16()
    return (result, roots) if return_roots else result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda", 0)
    hidden, inter = (512, 256) if args.smoke else (4096, 2048)
    count, top_k = 8, 2
    gen = torch.Generator(device=device).manual_seed(81)
    ws = mega.Workspace.prepare(None, device, count, top_k, hidden, inter, rows_per_rank=128)
    schedule = mega.ExpertSchedule.post_down(hidden, inter, 128)

    if args.smoke:
        x = torch.ones(1, hidden, device=device, dtype=torch.bfloat16)
        gu = x.new_zeros(count + 1, 2 * inter, hidden)
        down = x.new_zeros(count + 1, hidden, inter)
        ids = torch.tensor([[0, count - 1]], device=device, dtype=torch.int32)
        scores = torch.tensor([[.375, .625]], device=device)
        for gate_segments in (1, 2):
            out = mega.experts(ws, x, ids, scores, gu, down, limit=10.,
                               schedule=mega.ExpertSchedule(gate_segments, True))
            torch.cuda.synchronize(device)
            assert torch.equal(out.view(torch.int16), torch.zeros_like(out, dtype=torch.int16))
            print(json.dumps(dict(gate_segments=gate_segments, exact_zero_words=out.numel())), flush=True)
        return

    def rand(*shape):
        return torch.randn(*shape, generator=gen, device=device, dtype=torch.bfloat16).mul_(0.04)

    gu, down = rand(count + 1, 2 * inter, hidden), rand(count + 1, hidden, inter)
    binding = bf16.Bf16CheckpointProjections(None, 1, 128)
    binding.grouped = False
    for n in (1, 8, 32, 128):
        x = rand(n, hidden)
        ids = torch.rand(n, count, generator=gen, device=device).topk(top_k).indices.sort().values.int()
        scores = torch.rand(n, top_k, generator=gen, device=device)

        def evaluate():
            return mega.experts(ws, x, ids, scores, gu, down, limit=10., schedule=schedule)

        def check(out):
            ref = oracle(x, ids, scores, gu, down, binding)
            mismatch = (out.view(torch.int16) != ref.view(torch.int16)).sum().item()
            if mismatch:
                raise AssertionError(f"{mismatch}/{out.numel()} mismatching BF16 words for M={n}, {schedule}")

        out = evaluate()
        torch.cuda.synchronize(device)
        check(out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = evaluate()
        for _ in range(2):
            x.copy_(rand(n, hidden))
            ids.copy_(torch.rand(n, count, generator=gen, device=device).topk(top_k).indices.sort().values)
            scores.uniform_(generator=gen)
            graph.replay()
            torch.cuda.synchronize(device)
            check(captured)
        print(json.dumps(dict(tokens=n, hidden=hidden, intermediate=inter, gate_segments=schedule.gate_segments,
                              bitwise_words=out.numel(), changed_route_replays=2)), flush=True)


if __name__ == "__main__":
    main()
