"""Compare the rank-local KDA input GEMM on layer-0 activations reconstructed from token IDs."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import torch

from bench_glm_flash_bf16_attention import compare_bits, rel_error
from bench_glm_flash_bf16_attention_kda_serving import layer
from bench_glm_flash_sparse import capture, device_occupancy
from isoexec.models.glm5_3_flash.layers import Checkpoint, MhcWeights, embed, mhc_split_norm
from isoexec.ops.kda.glm_sm100 import engine
from isoexec.ops.mm.deepgemm_sm100 import segtree
from isoexec.ops.mm.mm_sm100 import segments


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tensor_hash(t):
    return digest(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())


def input_tokens(paths, prompts, rows, phase):
    manifest = json.loads(prompts.read_bytes())
    if phase == "prefill":
        ids = [t for p in manifest["prompts"] for t in p["ids"]]
        if len(ids) < 2 * rows:
            raise ValueError("two disjoint prefill windows require more GSM8K prompt tokens")
        return ids[:rows], ids[rows:2 * rows]
    trajectory = [json.loads(line) for path in paths for line in path.read_text().splitlines()]
    if rows > len(trajectory) or any(len(p["ids"]) < 10 for p in trajectory[:rows]):
        raise ValueError("decode needs one trajectory per row, each with ten generated tokens")
    return tuple([p["ids"][position] for p in trajectory[:rows]] for position in (0, 9))


def hidden_inputs(checkpoint, held, token_sets, target_batch):
    """Reconstruct the exact layer-0 input under the deployment's embedding, four-stream mHC and norm."""
    ck = Checkpoint(checkpoint, "cuda")
    prefix = "model.language_model.layers.0"
    embedding = ck.get("model.language_model.embed_tokens.weight")
    norm = ck.get(prefix + ".input_layernorm.weight")
    mhc = MhcWeights.from_checkpoint(ck, prefix + ".hc_attn")
    inputs = []
    for ids in token_sets:
        device_ids = torch.tensor(ids, device="cuda", dtype=torch.int64)
        streams = embed(embedding, device_ids, held.g.hc_mult)
        inputs.append(mhc_split_norm(streams, mhc, held.g, norm, segments.Region(24, target_batch))[2])
    return inputs


@torch.inference_mode()
def main():
    from vllm.model_executor.layers.utils import dispatch_unquantized_gemm

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--heads", type=int, required=True, choices=(8, 16, 32, 64))
    p.add_argument("--rows", type=int, required=True)
    p.add_argument("--phase", choices=("decode", "prefill"), required=True)
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--trajectories", type=Path, nargs="+", default=[], help="native response IDs for decode")
    p.add_argument("--target-batch", type=int, default=128, help="deployment target for the input mHC policy")
    p.add_argument("--cold", action="store_true", help="sweep four physical L2 capacities before each single replay")
    p.add_argument("--rounds", type=int, default=9)
    a = p.parse_args()
    if min(a.rows, a.target_batch, a.rounds) <= 0:
        p.error("expected positive rows, target batch and rounds")
    held = layer(a.checkpoint, a.heads)
    shard = held._shard(False)
    token_sets = input_tokens(a.trajectories, a.prompts, a.rows, a.phase)
    inputs = hidden_inputs(a.checkpoint, held, token_sets, a.target_batch)
    assert all(x.shape == (a.rows, held.g.hidden) and x.dtype == torch.bfloat16 for x in inputs)
    assert not torch.equal(inputs[0], inputs[1])
    x = inputs[0].clone()
    w = shard.w_in
    assert w is not None
    qkv_width = 3 * a.heads * 128
    useful = qkv_width + a.heads + 256
    pad = -w.size(0) % 16
    wp = torch.cat((w, w.new_zeros(pad, w.size(1)))) if pad else w
    assert segtree.serves(*wp.shape, 1)
    # Native vLLM Glm5NextLinearAttention.in_proj_qkvbfg_a packs the beta rows before f_a/g_a.
    sw = held.w
    native_w = torch.cat((sw.q_proj, sw.k_proj, sw.v_proj, sw.b_proj, sw.f_a_proj, sw.g_a_proj))
    native = dispatch_unquantized_gemm("auto")
    providers = dict(
        general=lambda: engine.linear(x, w),
        leaf=lambda: segtree.leaf_linear(x, wp, 1),
        deepgemm=lambda: segtree.linear(x, wp, 1, noswap=False),
        native=lambda: native(None, x, native_w, None),
    )
    graphs = {name: capture(fn) for name, fn in providers.items()}
    hashes, errors = [], []
    for src in inputs:
        x.copy_(src)
        for graph, _ in graphs.values():
            graph.replay()
        control = graphs["general"][1][:, :useful]
        for candidate in ("leaf", "deepgemm"):
            compare_bits(control, graphs[candidate][1][:, :useful], candidate)
        raw = graphs["native"][1]
        qkv, b, fa, ga = raw.split((qkv_width, a.heads, 128, 128), dim=1)
        error = rel_error(control, torch.cat((qkv, fa, ga, b), dim=1))
        assert error < 0.01, error
        errors.append(error)
        hashes.append(tensor_hash(control))
    active = device_occupancy()
    eviction = None
    if a.cold:
        l2 = torch.cuda.get_device_properties(torch.cuda.current_device()).L2_cache_size
        assert l2 > 0
        eviction = torch.zeros(l2, dtype=torch.int32, device=x.device)
    replays = 1 if a.cold else (16 if a.rows <= 256 else 4)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    names = tuple(providers)
    clean = []
    samples = {n: [] for n in names}
    for i in range(a.rounds):
        occupied = active()
        x.copy_(inputs[i % len(inputs)])
        order = list(names[i % len(names):] + names[:i % len(names)])
        for name in order:
            graph = graphs[name][0]
            if eviction is None:
                graph.replay()
            else:
                eviction.add_(1)
            start.record()
            for _ in range(replays):
                graph.replay()
            end.record()
            end.synchronize()
            samples[name].append(1000 * start.elapsed_time(end) / replays)
        clean.append(not (occupied or active()))
    print(json.dumps(dict(
        checkpoint=str(a.checkpoint), slice_sha256=digest((a.checkpoint / "official-slice-receipt.json").read_bytes()),
        scope="official layer-0 merged BF16 input GEMM after checkpoint embedding, mHC and normalization",
        rank=0, heads=a.heads, rows=a.rows, phase=a.phase, policy_target_batch=a.target_batch,
        weight_shape=list(w.shape), candidate_padded_shape=list(wp.shape), stock_weight_shape=list(native_w.shape),
        native_binding=native.__name__, trajectory_files={p.name: digest(p.read_bytes()) for p in a.trajectories},
        prompt_manifest_sha256=digest(a.prompts.read_bytes()), input_sha256=[tensor_hash(y) for y in inputs],
        input_tokens_sha256=[digest(json.dumps(ids).encode()) for ids in token_sets],
        official_weight_sha256=tensor_hash(w), output_sha256=hashes, native_relative_l2=errors,
        bitwise_output=True, checked_bf16_elements_per_candidate=2 * a.rows * useful,
        cold_sweep_bytes=(0 if eviction is None else eviction.numel() * eviction.element_size()),
        graph_replays_per_interval=replays, clean=clean, rounds_us=samples,
        median_clean_us={n: median(t for t, valid in zip(v, clean) if valid) if any(clean) else None
                         for n, v in samples.items()})), flush=True)


if __name__ == "__main__":
    main()
