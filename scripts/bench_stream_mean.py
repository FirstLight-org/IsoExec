"""Time the real four-stream collapse and its VJP with same-device paired controls."""
import argparse
import json
import statistics

import torch

from bench_glm_flash_sparse import capture, device_occupancy
from isoexec.models.glm5_3_flash.layers import hyperhead
from isoexec.ops.fused_sm100.ops import stream_mean_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, required=True)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--replays", type=int, default=32)
    args = parser.parse_args()
    from megatron.core.transformer.hyper_connection import HyperConnectionModule
    from vllm.model_executor.layers.mhc import hc_contract

    occupied = device_occupancy()
    for rows in args.rows:
        generator = torch.Generator(device="cuda").manual_seed(23017 + rows)
        x = torch.randn((rows, 4, args.hidden), generator=generator, device="cuda",
                        dtype=torch.bfloat16).requires_grad_()
        dy = torch.randn_like(x[:, 0]).contiguous()

        def native_trainer():
            y = HyperConnectionModule.output_contract(x.view(rows, 1, -1), 4)
            return y.view(rows, args.hidden)

        # Both backward controls start with a live tape and materialize every input gradient.
        y_iso, y_native = hyperhead(x), native_trainer()
        calls = {
            "serving": (lambda: hyperhead(x.detach()), lambda: hc_contract(x.detach(), 4)),
            "backward": (lambda: torch.autograd.grad(y_iso, x, dy, retain_graph=True)[0],
                         lambda: torch.autograd.grad(y_native, x, dy, retain_graph=True)[0]),
        }
        for phase, pair in calls.items():
            with torch.no_grad():
                oracle = (stream_mean_reference(x) if phase == "serving" else
                          (dy.float() / 4).bfloat16()[:, None, :].expand_as(x))
            outputs = [fn() for fn in pair]
            assert torch.equal(outputs[0].contiguous().view(torch.int16), oracle.contiguous().view(torch.int16))
            native_relative_l2 = ((outputs[1].float()-oracle.float()).norm()/oracle.float().norm()).item()
            assert native_relative_l2 < 0.01
            # The trainer executes autograd eagerly on the retained forward tape.
            if phase == "serving":
                captures = [capture(fn) for fn in pair]
                measured = [graph.replay for graph, _ in captures]
            else:
                measured = pair
            samples = [[], []]
            clean = []
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            for turn in range(args.rounds):
                busy = occupied()
                for arm in (turn % 2, 1 - turn % 2):
                    start.record()
                    for _ in range(args.replays):
                        measured[arm]()
                    end.record()
                    end.synchronize()
                    samples[arm].append(start.elapsed_time(end) * 1000 / args.replays)
                clean.append(not (busy or occupied()))
            med = [statistics.median(t for t, good in zip(times, clean) if good) if any(clean) else None
                   for times in samples]
            print(json.dumps(dict(phase=phase, graph=(phase == "serving"), rows=rows, hidden=args.hidden, rounds=args.rounds,
                                  replays=args.replays, iso_us=med[0], native_us=med[1],
                                  iso_over_native=med[0]/med[1] if any(clean) else None,
                                  clean=clean, iso_rounds=samples[0], native_rounds=samples[1],
                                  checked_policy_words=oracle.numel(), native_relative_l2=native_relative_l2,
                                  uuid=str(torch.cuda.get_device_properties(0).uuid))), flush=True)


if __name__ == "__main__":
    main()
