"""Pair frozen IsoExec, candidate and vLLM on actual GSM8K layer-0 prefill through local O."""
import argparse
import importlib.util
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

from bench_glm_flash_bf16_attention import compare_bits, cupti_breakdown, rel_error
from bench_glm_flash_bf16_attention_kda_real_input import digest, hidden_inputs, tensor_hash
from bench_glm_flash_bf16_attention_kda_serving import layer
from bench_glm_flash_bf16_attention_kda_stock import metadata, native_layer
from bench_glm_flash_sparse import device_occupancy
from isoexec.ops.kda.glm_sm100 import engine, ops


def frozen_engine(tree):
    path = Path("isoexec/ops/kda/glm_sm100/engine.py")
    subprocess.run(["git", "-C", str(tree), "diff", "--quiet", "HEAD", "--", str(path)], check=True)
    revision = subprocess.check_output(["git", "-C", str(tree), "rev-parse", "HEAD"], text=True).strip()
    name = "isoexec.ops.kda.glm_sm100._frozen_engine"
    spec = importlib.util.spec_from_file_location(name, tree / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module, dict(revision=revision, source_sha256=digest((tree / path).read_bytes()))


def prompt_window(records, budget):
    tokens, lengths, rows = [], [], []
    for record in records:
        take = min(len(record["ids"]), budget - len(tokens))
        if take:
            rows.append(record["row"])
            lengths.append(take)
            tokens.extend(record["ids"][:take])
        if len(tokens) == budget:
            return tokens, lengths, rows
    raise ValueError("more GSM8K prompts are needed for this token budget")


@torch.inference_mode()
def main():
    from vllm.forward_context import override_forward_context

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--control-tree", type=Path, required=True)
    p.add_argument("--control-cuda", action="store_true", help="load and compare both actual KDA kernel libraries")
    p.add_argument("--whole-chunks", action="store_true", help="use complete 64-token prompt chunks for a no-pruning control")
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--heads", type=int, choices=(8, 16, 32, 64), required=True)
    p.add_argument("--rows", type=int, required=True)
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--profile-rounds", type=int, default=5)
    a = p.parse_args()
    if min(a.rows, a.rounds, a.profile_rounds) < 1:
        p.error("rows and rounds must be positive")
    frozen, identity = frozen_engine(a.control_tree)
    libraries = {}
    if a.control_cuda:
        from bench_glm_flash_bf16_attention_kda_source import frozen_kda_extension
        libraries["frozen"], identity["cuda"] = frozen_kda_extension(a.control_tree)
        libraries["candidate"] = ops.extension()
    records = json.loads(a.prompts.read_bytes())["prompts"]
    if a.whole_chunks:
        if a.rows % 64:
            p.error("--whole-chunks requires a token budget divisible by 64")
        records = [dict(record, ids=record["ids"][:64 * (len(record["ids"]) // 64)])
                   for record in records if len(record["ids"]) >= 64]
    first = prompt_window(records, a.rows)
    second = prompt_window(records[len(first[2]):], a.rows)
    windows = first, second
    model = layer(a.checkpoint, a.heads)
    shard = model._shard(False)
    assert shard.w_in_aligned.data_ptr() == shard.w_in.data_ptr()
    hidden = hidden_inputs(a.checkpoint, model, [w[0] for w in windows], 128)
    max_batch = max(len(w[1]) for w in windows)
    native, binding = native_layer(model, max_batch, a.rows)
    pools = {n: model.allocate(max_batch + 1) for n in ("frozen", "candidate")}

    def prepare(i):
        lengths = windows[i][1]
        slots = torch.arange(1, len(lengths) + 1, device="cuda", dtype=torch.int32)
        meta = metadata(lengths, slots, True)
        batch = engine.EngineBatch(meta.non_spec_query_start_loc, slots, meta.has_initial_state, False, 0)
        ctx = SimpleNamespace(attn_metadata={native.prefix: meta})
        x = hidden[i]

        def stock():
            with override_forward_context(ctx):
                return native.forward(x, None)

        def iso_module(name, provider):
            def run():
                if name in libraries:
                    with patch.object(ops, "extension", return_value=libraries[name]):
                        return provider.forward(shard, x, batch, pools[name])
                return provider.forward(shard, x, batch, pools[name])
            return run

        return dict(frozen=iso_module("frozen", frozen), candidate=iso_module("candidate", engine), native=stock), slots

    checks = []
    for i in range(2):
        calls, slots = prepare(i)
        y, z, other = (fn() for fn in calls.values())
        compare_bits(y, z, "local subtree")
        compare_bits(pools["frozen"].rec.data, pools["candidate"].rec.data, "complete KDA record")
        compare_bits(pools["frozen"].conv, pools["candidate"].conv, "all convolution windows")
        b = len(slots)
        state = ops.record_state(pools["candidate"].rec, slots)
        conv = native.kv_cache[0] if native._conv_state_dim_first else native.kv_cache[0].transpose(1, 2)
        errors = dict(output=rel_error(z, other), state=rel_error(state, native.kv_cache[1][1:b+1].transpose(-1, -2)),
                      convolution=rel_error(pools["candidate"].conv[1:b+1], conv[1:b+1]))
        assert max(errors.values()) < .05, errors
        checks.append(dict(relative_l2=errors, output=tensor_hash(z), record=tensor_hash(pools["candidate"].rec.data),
                           convolution=tensor_hash(pools["candidate"].conv)))

    calls, _ = prepare(0)
    old_projection = frozen.linear(hidden[0], shard.w_in).clone()
    address = shard.w_in_aligned.data_ptr()
    for restore in (False, True):
        model.w.q_proj[:32].neg_()
        model.refresh()
        assert model._shard(False).w_in_aligned.data_ptr() == address
        current = engine._packed_input_projection(shard, hidden[0])[:, :old_projection.shape[1]]
        compare_bits(frozen.linear(hidden[0], shard.w_in), current, "refreshed fixed-order chain")
        assert torch.equal(old_projection, current) == restore
        compare_bits(calls["frozen"](), calls["candidate"](), "refreshed layer")
        compare_bits(pools["frozen"].rec.data, pools["candidate"].rec.data, "refreshed record")
        compare_bits(pools["frozen"].conv, pools["candidate"].conv, "refreshed convolution")
    for fn in calls.values():
        fn()
    active = device_occupancy()
    events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
    names = tuple(calls)
    samples, clean = {n: [] for n in names}, []
    for i in range(a.rounds):
        busy = active()
        for n in names[i % len(names):] + names[:i % len(names)]:
            events[0].record()
            calls[n]()
            events[1].record()
            events[1].synchronize()
            samples[n].append(1000 * events[0].elapsed_time(events[1]))
        clean.append(not (busy or active()))
    cupti, cupti_median = {}, {}
    if a.profile:
        cupti = {n: [] for n in names}
        for i in range(a.profile_rounds):
            busy = active()
            row = {n: cupti_breakdown(calls[n], None) for n in names[i % len(names):] + names[:i % len(names)]}
            ok = not (busy or active())
            for n, result in row.items():
                cupti[n].append(dict(clean=ok, **result))
        for n, results in cupti.items():
            clean_us = [r["sum_cuda_us"] for r in results if r["clean"]]
            cupti_median[n] = median(clean_us) if clean_us else None
    print(json.dumps(dict(
        scope="official packed prompt layer-0 prefill through local O, eager dispatch and separate CUPTI totals",
        checkpoint=str(a.checkpoint), slice_sha256=digest((a.checkpoint / "official-slice-receipt.json").read_bytes()),
        control=identity, heads=a.heads, whole_chunks=a.whole_chunks, tokens_per_window=a.rows, prompt_rows=[w[2] for w in windows],
        lengths=[w[1] for w in windows], held_input_sha256=[tensor_hash(x) for x in hidden],
        manifest_sha256=digest(a.prompts.read_bytes()), native_gemm=binding, stock_prefill=native.kda_prefill_backend,
        policy_target_batch=128, weight_refresh_and_restore=True, bitwise_record_window_and_local_output=True,
        independent_windows=checks, rounds_us=samples, clean=clean, cupti=cupti, median_clean_cupti_us=cupti_median,
        median_clean_us={n: median(t for t, ok in zip(v, clean) if ok) if any(clean) else None
                         for n, v in samples.items()})), flush=True)


if __name__ == "__main__":
    main()
