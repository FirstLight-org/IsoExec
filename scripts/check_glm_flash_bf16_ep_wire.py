"""Trace wire dtypes in GLM's real EP trainer exchange using a host Gloo forward/backward."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import distributed as dist
from torch import multiprocessing as mp

from isoexec.models.glm5_3_flash import parallel, seams
from isoexec.models.glm5_3_flash.bf16 import Bf16CheckpointProjections
from isoexec.models.glm5_3_flash.tests.test_bf16_parallel_cpu import (
    _cpu_route_backward, _cpu_route_forward, _expert_data,
)
from isoexec.ops.moe.ep_fixed_order import DistComm


class TraceComm(DistComm):
    def __init__(self):
        super().__init__(dist.group.WORLD)
        self.records = []
        self.phase = "forward"

    def record(self, method, tensor):
        self.records.append(dict(phase=self.phase, collective=method,
                                 dtype=str(tensor.dtype), shape=list(tensor.shape)))

    def counts_device(self, send):
        self.record("all_to_all_counts", send)
        return super().counts_device(send)

    def a2a(self, x, send_splits, recv_splits):
        self.record("all_to_all_payload", x)
        return super().a2a(x, send_splits, recv_splits)

    def sum(self, x):
        self.record("ordered_sum", x)
        return super().sum(x)


def trace_native_dispatch(rank, world, dispatcher):
    # Equal splits let the pinned Megatron dispatcher allocate with empty_like on
    # CPU. The all-to-all operator and its autograd function are unmodified.
    setup = SimpleNamespace(
        shared_experts=None, tokens_per_expert=None, ep_group=dist.group.WORLD,
        input_splits=None, output_splits=None, use_nccl_stream=False,
        _maybe_dtoh_and_synchronize=lambda stage, tensor: tensor,
    )
    records = []
    phase = "forward"
    collective = dist.all_to_all_single

    def record(output, input, *args, **kwargs):
        records.append(dict(phase=phase, collective="all_to_all_payload",
                            dtype=str(input.dtype), shape=list(input.shape)))
        return collective(output, input, *args, **kwargs)

    gen = torch.Generator().manual_seed(765 + rank)
    tokens = torch.randn(world, 16, generator=gen).bfloat16().requires_grad_()
    scores = torch.rand(world, generator=gen).requires_grad_()
    with patch.object(dist, "all_to_all_single", record):
        expert_x, expert_scores = dispatcher.token_dispatch(setup, tokens, scores)
        # This identity expert preserves the production FC2 output dtype. The
        # scalar score is applied on the owner, as in Megatron TEGroupedMLP.
        weighted = (expert_x * expert_scores[:, None]).to(tokens.dtype)
        merged = dispatcher.token_combine(setup, weighted)
        phase = "backward"
        merged.backward(torch.ones_like(merged))
    assert torch.equal(merged, (tokens * scores[:, None]).to(tokens.dtype))
    assert torch.equal(tokens.grad, scores[:, None].to(tokens.dtype).expand_as(tokens))
    assert torch.equal(scores.grad, tokens.float().sum(1))
    for phase in ("forward", "backward"):
        signature = sorted((r["dtype"], len(r["shape"])) for r in records if r["phase"] == phase)
        assert signature == [("torch.bfloat16", 2), ("torch.bfloat16", 2), ("torch.float32", 1)]
    return records


def run(rank, world, filename, output, native_dispatcher):
    dist.init_process_group("gloo", init_method=Path(filename).as_uri(), rank=rank, world_size=world)
    try:
        torch.set_num_threads(1)
        comm = TraceComm()
        ep = parallel.EpGroup.of(world, comm)
        binding = Bf16CheckpointProjections(None, 8, 128)
        full = _expert_data(torch.Generator().manual_seed(341), world)
        local = seams.MoeWeights(full.router, full.bias, [full.experts[i] for i in ep.local], 2, ids=ep.local)
        gen = torch.Generator().manual_seed(941 + rank)
        rows = 0 if rank % 4 == 0 else 1 + rank % 3
        x = torch.randn(rows, 16, generator=gen).bfloat16().requires_grad_()
        with (patch.object(seams, "route_forward", _cpu_route_forward),
              patch.object(seams, "route_backward", _cpu_route_backward),
              patch.object(seams.Bf16MasterProjections, "linear", lambda self, x, w, tp=None:
                           torch.nn.functional.linear(x, w.master))):
            y = binding.moe(x, local, ep=ep)
            comm.phase = "backward"
            y.backward(torch.randn(y.shape, generator=gen).bfloat16())
        payloads = [(r["phase"], r["collective"], r["dtype"]) for r in comm.records]
        expected = [
            ("forward", "all_to_all_counts", "torch.int64"),
            ("forward", "all_to_all_payload", "torch.bfloat16"),
            ("forward", "all_to_all_payload", "torch.int64"),
            # the owner's BF16 roots home; the BF16 slot gradients out and the BF16 rows' gradients back: every
            # payload a BF16 tensor autograd holds, widened only after receipt
            ("forward", "all_to_all_payload", "torch.bfloat16"),
            ("backward", "all_to_all_payload", "torch.bfloat16"),
            ("backward", "all_to_all_payload", "torch.bfloat16"),
            # per-microbatch EP sums (no Megatron main_grad here): the router's FP32 accumulator, then the three
            # shared projections' BF16 partials (FP32 additions at the owners, one rounding)
            ("backward", "ordered_sum", "torch.float32"),
            *(("backward", "ordered_sum", "torch.bfloat16") for _ in range(3)),
        ]
        assert payloads == expected, payloads
        assert x.grad.dtype == torch.bfloat16
        assert all(p.grad is not None and p.grad.dtype == torch.bfloat16 for p in local.trainable().values())
        raw = dict(rank=rank, home_rows=rows, input_grad_dtype=str(x.grad.dtype),
                   parameter_grad_dtypes=sorted({str(p.grad.dtype) for p in local.trainable().values()}),
                   records=comm.records)
        if native_dispatcher is not None:
            raw["native_dispatch"] = trace_native_dispatch(rank, world, native_dispatcher)
        result = [None] * world if rank == 0 else None
        dist.gather_object(raw, result, dst=0)
        if rank == 0:
            Path(output).write_text(json.dumps(dict(backend="gloo", world=world, hidden=16, top_k=2,
                projected_with="CPU BF16 linear and reference router, production EP ownership and transport",
                ranks=result), separators=(",", ":"))+"\n")
    finally:
        dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--world-size", type=int, default=4)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--include-megatron", action="store_true",
                    help="also trace Megatron's real all-to-all dispatcher with an identity expert")
    args = ap.parse_args()
    native_dispatcher = None
    if args.include_megatron:
        from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
        native_dispatcher = MoEAlltoAllTokenDispatcher
    if args.world_size < 2:
        raise ValueError("at least two EP members are required")
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        mp.start_processes(run, args=(args.world_size, str(Path(tmp)/"rendezvous"), args.output, native_dispatcher),
                           nprocs=args.world_size, start_method="fork")


if __name__ == "__main__":
    main()
