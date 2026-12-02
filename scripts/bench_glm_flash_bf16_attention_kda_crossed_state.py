"""Replay prefill with canonical disjoint destinations and with in-pool slot permutations."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from bench_glm_flash_bf16_attention_kda_source import frozen_kda_extension
from isoexec.ops.kda.glm_sm100 import ops
from isoexec.ops.kda.tests._fixtures import cu_of, require_sm100


def differences(a, b):
    return int(torch.count_nonzero(a.view(torch.uint8) != b.view(torch.uint8)).item())


def operands(lengths, heads):
    rows = sum(lengths)
    shape = (rows, heads, 128)
    return [torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3)] + [
        -torch.rand(shape, device="cuda"), torch.rand((rows, heads), device="cuda", dtype=torch.bfloat16)
    ]


def smoke(frozen, local, identity):
    src = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    dst = src.flip(0)
    reference_slots = src + 2
    base = ops.KdaState(5, 1)
    for slot in (1, 2):
        base.load_state(slot, torch.randn(1, 128, 128, device="cuda"))
        torch.cuda.synchronize()
    matched = []
    for mode, lengths in (("zero", [0, 0]), ("explicit", [1, 2]), ("raw", [1, 2])):
        x = operands(lengths, 1)
        opts = {}
        if mode == "raw":
            x[3] = torch.randn_like(x[0])
            opts["raw_gate"] = (torch.randn(128, device="cuda"), torch.randn(1, device="cuda"), -5.)
        cu = cu_of(lengths)
        pools = [ops.KdaState(5, 1), ops.KdaState(5, 1)]
        outputs = []
        for i, (provider, target) in enumerate(((frozen, reference_slots), (local, dst))):
            pools[i].data.copy_(base.data)
            pools[i].data[target.long()] = base.data[dst.long()]
            with patch.object(ops, "extension", return_value=provider):
                outputs.append(ops.prefill(*x, cu, pools[i], src, target, **opts))
                torch.cuda.synchronize()
        assert differences(*outputs) == differences(pools[0].data[reference_slots.long()], pools[1].data[dst.long()]) == 0
        matched.append(mode)
    print(json.dumps(dict(control=identity, batch=2, heads=1, synchronized=True, matched=matched)), flush=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control-tree", type=Path, required=True)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--batch", type=int, default=33)
    p.add_argument("--smoke", action="store_true", help="two requests, one head, synchronize after each call")
    p.add_argument("--mutate-metadata", action="store_true",
                   help="replay one graph with changed sources, destinations, forks and validity masks")
    p.add_argument("--determine-baseline", action="store_true",
                   help="measure the earlier provider as a diagnostic; the candidate gate requires exact equality")
    a = p.parse_args()
    require_sm100()
    assert a.batch > 2 and a.heads > 0
    n, h = a.batch, a.heads
    torch.manual_seed(4191 + h)
    frozen, identity = frozen_kda_extension(a.control_tree)
    if a.smoke:
        return smoke(frozen, ops.extension(), identity)
    provider = frozen if a.determine_baseline else ops.extension()
    with torch.device("cuda"):
        src = torch.arange(1, n + 1, dtype=torch.int32)
        dst = src.roll(n // 2)
        refdst = src + n
        seq = src.clone()
        valid = torch.ones(n, dtype=torch.bool)
    base = ops.KdaState(n + 2, h)
    base.data[0].fill_(0x4b)
    base.data[n + 1].fill_(0xf1)
    for slot in range(1, n + 1):
        base.load_state(slot, torch.randn((h, 128, 128), device="cuda"))
    prefix = [1 + (i * 13) % 62 for i in range(n)]
    with patch.object(ops, "extension", return_value=frozen):
        ops.prefill(*operands(prefix, h), cu_of(prefix), base, src)
    results = []
    for case, lengths in (
        ("zero-token relocation", [0] * n),
        ("open rows", [1 + i % 3 for i in range(n)]),
        ("mixed zero, open and close", [[0, 65, 1, 37, 83][i % 5] for i in range(n)]),
    ):
        x, cu = operands(lengths, h), cu_of(lengths)
        pool = ops.KdaState(n + 2, h)
        pool.data.copy_(base.data)
        reference = ops.KdaState(2 * n + 2, h)
        live_src, live_dst = src.clone(), dst.clone()
        valid.fill_(True)
        with patch.object(ops, "extension", return_value=provider):
            ops.prefill(*x, cu, pool, live_src, live_dst, has_initial=valid)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = ops.prefill(*x, cu, pool, live_src, live_dst, has_initial=valid)
        checks = []
        for replay in range(3):
            if a.mutate_metadata and replay == 1:
                live_src[1::2] = seq[0:2*(n//2):2]
                live_dst.copy_(seq.roll(1))
                valid.copy_(seq.remainder(3) != 1)
            elif a.mutate_metadata and replay == 2:
                live_src.copy_(seq.roll(2))
                live_src[::7] = -1
                live_dst.copy_(seq.flip(0))
                valid.copy_(seq.remainder(4) != 0)
            reference.data[:n + 1].copy_(base.data[:n + 1])
            # Replicate the destination contents, including inactive cache bytes.
            reference.data[refdst.long()] = base.data[live_dst.long()]
            with patch.object(ops, "extension", return_value=frozen):
                expected = ops.prefill(*x, cu, reference, live_src, refdst, has_initial=valid)
            expected_state = ops.record_state(reference, refdst)
            expected_bytes = reference.data[refdst.long()]
            pool.data.copy_(base.data)
            graph.replay()
            checks.append(dict(output=differences(out, expected),
                               fp32_state=differences(ops.record_state(pool, live_dst), expected_state),
                               record=differences(pool.data[live_dst.long()], expected_bytes),
                               guards=differences(pool.data[[0, n + 1]], base.data[[0, n + 1]])))
        results.append(dict(case=case, unequal_bytes=checks, record_bytes=int(expected_bytes.numel())))
    exact = all(not any(w.values()) for c in results for w in c["unequal_bytes"])
    print(json.dumps(dict(frozen=identity, batch=n, heads=h, measure_earlier_provider=a.determine_baseline,
                          different_seeded_fp32_states=n, changing_graph_metadata=a.mutate_metadata, exact=exact, cases=results)), flush=True)
    if not a.determine_baseline:
        assert exact, "crossed cache destinations differ from independent per-request destinations"


if __name__ == "__main__":
    main()
