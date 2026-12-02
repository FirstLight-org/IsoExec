"""Replay the official rank-local KDA on every saved token of a full GSM8K rollout wave."""
import argparse
import inspect
import subprocess
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import torch

from bench_glm_flash_bf16_attention import compare_bits, cupti_breakdown, rel_error
from bench_glm_flash_bf16_attention_kda_real_input import digest, hidden_inputs, tensor_hash
from bench_glm_flash_bf16_attention_kda_serving import layer
from bench_glm_flash_bf16_attention_kda_source import frozen_decode_dispatch, frozen_kda_extension
from bench_glm_flash_bf16_attention_kda_stock import metadata, native_layer
from bench_glm_flash_sparse import device_occupancy
from isoexec.ops.kda.glm_sm100 import engine, ops


@torch.inference_mode()
def main():
    import vllm
    from vllm.forward_context import override_forward_context
    from vllm.models.glm5next.common import kda as stock_kda
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--control-tree", required=True, type=Path)
    p.add_argument("--prompts", required=True, type=Path)
    p.add_argument("--trajectory", required=True, type=Path)
    p.add_argument("--heads", type=int, required=True, choices=(8, 16))
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--profile", action="store_true", help="collect separate CUDA activities for a complete saved wave")
    a = p.parse_args()
    prompts = {o["row"]: o["ids"] for o in json.loads(a.prompts.read_bytes())["prompts"]}
    wave = [json.loads(row) for row in a.trajectory.read_text().splitlines()][:a.batch]
    if len(wave) != a.batch or min(a.steps, a.batch, a.rounds) < 1:
        p.error("the wave must contain the requested positive batch size")
    if any(len(o["ids"]) < a.steps or o["row"] not in prompts for o in wave):
        p.error("a saved prompt or generated token is missing")
    ids = [o["row"] for o in wave]
    lengths = [len(prompts[i]) for i in ids]
    model = layer(a.checkpoint, a.heads)
    shard = model._shard(False)
    token_sets = [[v for i in ids for v in prompts[i]]] + [[o["ids"][j] for o in wave] for j in range(a.steps)]
    features = hidden_inputs(a.checkpoint, model, token_sets, 128)
    native, binding = native_layer(model, a.batch, sum(lengths))
    frozen, identity = frozen_kda_extension(a.control_tree)
    frozen_dispatch, identity["decode_source_sha256"] = frozen_decode_dispatch(a.control_tree)
    pools = {key: model.allocate(a.batch + 1) for key in ("frozen", "candidate")}
    slots = torch.arange(1, a.batch + 1, device="cuda", dtype=torch.int32)
    names = ("frozen", "candidate", "native")

    def calls(input_lengths, prefill):
        m = metadata(input_lengths, slots, prefill)
        batch = engine.EngineBatch(m.non_spec_query_start_loc, slots, m.has_initial_state, not prefill, 0)
        context = SimpleNamespace(attn_metadata={native.prefix: m})

        def control(x):
            with patch.object(ops, "extension", return_value=frozen), patch.object(engine, "_decode_fused", frozen_dispatch):
                return engine.forward(shard, x, batch, pools["frozen"])

        def stock(x):
            with override_forward_context(context):
                return native.forward(x, None)

        return {"frozen": control, "candidate": lambda x: engine.forward(shard, x, batch, pools["candidate"]),
                "native": stock}

    first = calls(lengths, True)
    prompt_output = {key: first[key](features[0]) for key in names}
    compare_bits(prompt_output["frozen"], prompt_output["candidate"], "prompt local O")
    arrays = {key: (pool.rec.data, pool.conv) for key, pool in pools.items()}
    arrays["native"] = native.kv_cache
    for x, y in zip(arrays["frozen"], arrays["candidate"]):
        compare_bits(x, y, "prompt cache")
    snapshots = {key: [x.clone() for x in storage] for key, storage in arrays.items()}

    def reset(key):
        for x, image in zip(arrays[key], snapshots[key]):
            x.copy_(image)

    step = calls([1] * a.batch, False)
    graphs, outputs = {}, {}
    for key in names:
        step[key](features[1])
        torch.cuda.synchronize()
        reset(key)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs[key] = [step[key](x) for x in features[1:]]
        graphs[key] = graph
        reset(key)
        graph.replay()
        torch.cuda.synchronize()
    checked = [compare_bits(x, y, "decoded local O") for x, y in zip(outputs["frozen"], outputs["candidate"])]
    cache_bytes = [compare_bits(x, y, "final physical cache") for x, y in zip(arrays["frozen"], arrays["candidate"])]
    recovered = ops.record_state(pools["candidate"].rec, slots)
    stock_conv = native.kv_cache[0] if native._conv_state_dim_first else native.kv_cache[0].transpose(-1, -2)
    errors = dict(prompt=rel_error(prompt_output["candidate"], prompt_output["native"]),
                  tokens=[rel_error(x, y) for x, y in zip(outputs["candidate"], outputs["native"])],
                  final_state=rel_error(recovered, native.kv_cache[1][1:].transpose(-1, -2)),
                  convolution=rel_error(pools["candidate"].conv[1:], stock_conv[1:]))
    assert max([errors["prompt"], errors["final_state"], errors["convolution"], *errors["tokens"]]) < 0.05, errors
    active = device_occupancy()
    samples = {key: [] for key in names}
    clean = []
    for i in range(a.rounds):
        busy = active()
        for key in names[i % 3:] + names[:i % 3]:
            reset(key)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graphs[key].replay()
            end.record()
            end.synchronize()
            samples[key].append(1000 * start.elapsed_time(end) / a.steps)
        clean.append(not (busy or active()))
    medians = {key: median(x for x, ok in zip(v, clean) if ok) if any(clean) else None for key, v in samples.items()}
    profiles = {}
    if a.profile:
        for key in names:
            busy = active()
            profiles[key] = cupti_breakdown(graphs[key].replay, lambda: reset(key), intervals=True)
            profiles[key]["clean"] = not (busy or active())
    active_lib = Path(ops.extension().__file__)
    root = Path(engine.__file__).resolve().parents[4]
    recurrence = inspect.unwrap(stock_kda.fused_recurrent_kda)
    runtime = dict(
        version=vllm.__version__, torch=torch.__version__,
        native_forward=native._forward.__func__.__qualname__,
        native_source_sha256=digest(Path(inspect.getsourcefile(native._forward)).read_bytes()),
        native_decode=recurrence.__module__ + "." + recurrence.__qualname__,
        native_decode_source_sha256=digest(Path(inspect.getsourcefile(recurrence)).read_bytes()),
        candidate_revision=subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip(),
        candidate_so_sha256=digest(active_lib.read_bytes()), candidate_build=active_lib.parent.name,
        frozen_so_sha256=digest(Path(frozen.__file__).read_bytes()),
    )
    print(json.dumps(dict(runtime=runtime, cupti=profiles, scope="official rank-local layer 0 through local O, CUDA graph containing actual saved steps",
                          checkpoint=str(a.checkpoint), checkpoint_sha256=digest((a.checkpoint/"official-slice-receipt.json").read_bytes()),
                          heads=a.heads, batch=a.batch, steps=a.steps, target_batch=128,
                          prompts_sha256=digest(a.prompts.read_bytes()), trajectory_sha256=digest(a.trajectory.read_bytes()),
                          trajectory=str(a.trajectory), rows=ids, repeats=[o["repeat"] for o in wave], prompt_lengths=lengths,
                          input_hashes=[tensor_hash(x) for x in features],
                          closing_lanes=[sum((n + j) % 64 == 63 for n in lengths) for j in range(a.steps)],
                          frozen=identity, stock_linear=binding, stock_prefill=native.kda_prefill_backend,
                          checked_output_elements=checked, checked_cache_elements=cache_bytes, cross_provider=errors,
                          us_per_step=samples, median_us_per_step=medians, clean=clean)), flush=True)


if __name__ == "__main__":
    main()
