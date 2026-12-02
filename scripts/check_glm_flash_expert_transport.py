"""Exercise GLM's variable-count expert movement with the 32-rank SkyRL trainer geometry."""
import argparse
from datetime import timedelta
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from isoexec.models.glm5_3_flash.parallel import EpGroup
from isoexec.ops.moe import ep_fixed_order as transport


def activations(rank, token, width):
    lane = torch.arange(width, dtype=torch.int64)
    return ((rank[:, None] * 37 + token[:, None] * 11 + lane) % 251 - 125).to(torch.bfloat16)


def roots(values, expert):
    result = values.float() + (expert.float() + 1).unsqueeze(-1) / 512
    # Include sign-of-zero and small FP32 values which would not survive a BF16 wire.
    result[..., 0] = -0.0
    result[..., 1] = (1 + expert.to(torch.int32)).contiguous().view(torch.float32)
    return result


def worker(rank, world, rendezvous, output):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world,
                            timeout=timedelta(seconds=120))
    try:
        ep = EpGroup.of(288, transport.DistComm())
        owners, local = ep.emap.tables(rank, "cpu")
        ids_by_owner = torch.tensor(ep.local)
        cases = {}
        for name in ("all_peers", "uneven", "one_owner", "empty"):
            n = {"all_peers": world, "uneven": rank % 7, "one_owner": 11 if rank == world - 1 else 0,
                 "empty": 0}[name]
            t = torch.arange(n)
            j = torch.arange(8)
            if name == "one_owner":
                ids = j.repeat(n, 1)
            else:
                owners_expected = (t[:, None] + rank + j) % world
                ids = owners_expected * (288 // world) + (t[:, None] + j * 2) % (288 // world)
            ids = ids.sort(dim=1).values
            source = torch.full_like(t, rank)
            x = activations(source, t, 65)
            plan = transport._plan_routes(ids.int(), owners, ep.comm)
            source_row = torch.stack((source, t), dim=1).repeat_interleave(8, 0)
            rows, lids, origin = transport.dispatch_all(plan, ep.comm, x, local[ids.flatten()], source_row)
            wanted_rows = activations(origin[:, 0], origin[:, 1], 65)
            activation_errors = torch.count_nonzero(rows.view(torch.int16) != wanted_rows.view(torch.int16))
            global_received = ids_by_owner[lids]
            owner_errors = torch.count_nonzero(global_received // (288 // world) != rank)
            returned = transport.collect(plan, ep.comm, roots(rows, global_received)).reshape(n, 8, 65)
            expected = roots(x[:, None, :].expand(-1, 8, -1), ids)
            return_errors = torch.count_nonzero(returned.view(torch.int32) != expected.view(torch.int32))
            if not torch.equal(expected[..., 1].contiguous().view(torch.int32), (1 + ids).int()):
                raise RuntimeError("FP32 subnormal control bits changed in the reference")
            counts = torch.tensor([n, ids.numel(), expected.numel(), len(owners[ids.flatten()].unique()),
                                   activation_errors.item(), owner_errors.item(), return_errors.item()])
            dist.reduce(counts, dst=0)
            if rank == 0:
                cases[name] = dict(zip(("input_tokens", "route_slots", "fp32_return_words", "source_owner_pairs",
                                        "activation_word_mismatches", "wrong_owner_slots", "root_word_mismatches"),
                                       counts.tolist(), strict=True))
        if rank == 0:
            if cases["all_peers"]["source_owner_pairs"] != world * world:
                raise RuntimeError("the spread case did not exercise every source and owner")
            revision = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                               cwd=Path(transport.__file__).parent, text=True).strip()
            receipt = dict(backend="gloo", hosts=1, ranks=world, experts=288, top_k=8,
                           activation_dtype="bfloat16", return_dtype="float32", numerical_revision=revision,
                           torch_version=str(torch.__version__), cases=cases)
            Path(output).write_text(json.dumps(receipt, indent=2)+"\n")
            if any(row[name] for row in cases.values() for name in
                   ("activation_word_mismatches", "wrong_owner_slots", "root_word_mismatches")):
                raise RuntimeError("expert-transport data, ownership or returned slot identity differed")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", type=int, choices=(2,4,8,16,32), default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        mp.start_processes(worker, args=(args.ranks, (Path(tmp)/"group").as_uri(), args.output),
                           nprocs=args.ranks, join=True, start_method="fork")
