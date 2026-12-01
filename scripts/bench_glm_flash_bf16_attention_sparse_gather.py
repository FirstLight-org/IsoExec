"""Compare three retained sparse-attention VJPs on exactly the same seeded inputs and cotangent."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
from unittest.mock import patch

import torch

from bench_glm_flash_bf16_attention import compare_bits, cupti_breakdown, rel_error, trainer_sparse
from bench_glm_flash_sparse import device_occupancy
from isoexec.ops.attention.sparse_sm100 import bwd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-tree", type=Path, required=True)
    parser.add_argument("--heads", type=int, required=True)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--rounds", type=int, default=9)
    args = parser.parse_args()
    source = args.control_tree / "isoexec/ops/attention/sparse_sm100/bwd.py"
    spec = importlib.util.spec_from_file_location("isoexec.ops.attention.sparse_sm100._gather_control", source)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    assert "ext.gather_keys" not in source.read_text()
    torch.manual_seed(args.seed)
    args.op, args.batch = "absorbed", 1
    pair = trainer_sparse(args)
    providers = {"control": baseline.sparse_attn_bwd, "candidate": bwd.sparse_attn_bwd, "native": None}
    fwd = {name: (pair.native() if name == "native" else pair.isoexec()) for name in providers}
    dy = torch.randn_like(fwd["control"])

    def vjp(name):
        return torch.autograd.grad(fwd[name], pair.variables, dy, retain_graph=True)

    tensors = {}
    for name, impl in providers.items():
        with patch.object(bwd, "sparse_attn_bwd", impl):
            tensors[name] = (fwd[name], *vjp(name))
    labels = ["output", "dQ", "dlatent", "dweights"]
    word_counts = {label: compare_bits(x, y, label)
                   for label, x, y in zip(labels, tensors["control"], tensors["candidate"], strict=True)}
    errors = {label: rel_error(x, y)
              for label, x, y in zip(labels, tensors["candidate"], tensors["native"], strict=True)}
    assert max(errors.values()) < 0.035, errors
    del tensors
    busy = device_occupancy()
    samples = {name: [] for name in providers}
    clean = []
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    names = list(providers)
    for i in range(args.rounds):
        occupied = busy()
        order = names[i % len(names):] + names[:i % len(names)]
        for name in order:
            with patch.object(bwd, "sparse_attn_bwd", providers[name]):
                start.record()
                vjp(name)
                end.record()
                end.synchronize()
                samples[name].append(start.elapsed_time(end) * 1000)
        clean.append(not (occupied or busy()))
    medians = {name: (statistics.median(t for t, ok in zip(values, clean) if ok) if any(clean) else None)
               for name, values in samples.items()}
    profiles = {}
    for name, impl in providers.items():
        with patch.object(bwd, "sparse_attn_bwd", impl):
            before = busy()
            profiles[name] = cupti_breakdown(lambda: vjp(name), None)
            profiles[name]["clean"] = not (before or busy())
    binary = Path(bwd.extension("bwd").__file__)
    print(json.dumps(dict(extension_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                          heads=args.heads, tokens=args.tokens, seed=args.seed, rounds=args.rounds,
                          native_binding=pair.native_binding, word_counts=word_counts, native_relative_l2=errors,
                          control_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), median_us=medians,
                          per_round_us=samples, clean_rounds=clean, cupti=profiles)), flush=True)


if __name__ == "__main__":
    main()
