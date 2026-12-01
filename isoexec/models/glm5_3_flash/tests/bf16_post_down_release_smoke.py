"""Prime the release geometry on a few live routes, synchronizing each persistent kernel call."""
import argparse
import json

import torch

from isoexec.ops.moe.deepseek_v41_sm100 import mega


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capacity", type=int, required=True)
    args = parser.parse_args()
    device = torch.device("cuda", 0)
    hidden, intermediate, experts, k = 4096, 2048, 288, 8
    x = torch.ones((1, hidden), device=device, dtype=torch.bfloat16)
    gu = x.new_zeros((experts + 1, 2 * intermediate, hidden))
    down = x.new_zeros((experts + 1, hidden, intermediate))
    ids = torch.arange(k, dtype=torch.int32, device=device).view(1, k)
    scores = torch.full((1, k), 1 / k, device=device)
    ws = mega.Workspace.prepare(None, device, experts, k, hidden, intermediate, rows_per_rank=args.capacity)
    schedule = mega.ExpertSchedule.post_down(hidden, intermediate, 128)
    for width in ws.geometries():
        out = mega.experts(ws, x, ids, scores, gu, down, limit=10., width=width, schedule=schedule)
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.int16), torch.zeros_like(out, dtype=torch.int16))
        print(json.dumps(dict(capacity=ws.cap, width=width, live_tokens=1, block_m=ws.block_m(width),
                              exact_zero_words=out.numel())), flush=True)


if __name__ == "__main__":
    main()
