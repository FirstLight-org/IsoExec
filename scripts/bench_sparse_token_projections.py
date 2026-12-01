"""Paired BF16 sparse-layer projections on official weights. The indexer and Q/KV-A are TP replicated."""
import argparse
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from bench_glm_flash_sparse import capture, device_occupancy
from isoexec.models.glm5_3_flash.attention import SparseAttentionWeights, _rms
from isoexec.models.glm5_3_flash.bf16 import Bf16CheckpointProjections
from isoexec.models.glm5_3_flash.config import geometry


def measured(name, rows, inputs, pair, oracle, rounds, repeats):
    original = [q.clone() for q in inputs]
    graphs = [capture(fn) for fn in pair]
    max_error = [0., 0.]
    for sign in (1., -1.):
        for dst, src in zip(inputs, original):
            dst.copy_(src * sign)
        for g, _ in graphs:
            g.replay()
        torch.cuda.synchronize()
        reference = oracle()
        for arm, (fn, (_, recorded)) in enumerate(zip(pair, graphs)):
            actual = fn()
            for live, replayed, expected in zip(actual, recorded, reference, strict=True):
                if not torch.equal(live.contiguous().view(torch.uint8), replayed.contiguous().view(torch.uint8)):
                    raise AssertionError((name, arm, "captured result"))
                err = (live.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-20)
                max_error[arm] = max(max_error[arm], float(err))
                if not torch.isfinite(err) or err >= .015:
                    raise AssertionError((name, arm, float(err)))
    busy = device_occupancy()
    samples = [[], []]
    clean = []
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for n in range(rounds):
        occupied = busy()
        for arm in (n % 2, 1 - n % 2):
            start.record()
            for _ in range(repeats):
                graphs[arm][0].replay()
            end.record()
            end.synchronize()
            samples[arm].append(start.elapsed_time(end) * 1000 / repeats)
        clean.append(not (occupied or busy()))
    med = [statistics.median(v for v, ok in zip(seq, clean) if ok) for seq in samples] if any(clean) else [None, None]
    print(json.dumps(dict(site=name, rows=rows, iso_us=med[0], native_us=med[1],
                          ratio=med[0]/med[1] if any(clean) else None, rounds=samples, clean=clean,
                          fp32_reference_relative_l2=max_error,
                          uuid=str(torch.cuda.get_device_properties(0).uuid))), flush=True)


@torch.inference_mode()
def main():
    from vllm.model_executor.layers.utils import dispatch_unquantized_gemm
    from vllm.models.common.ops import fused_q_kv_rmsnorm
    from vllm.models.glm5next.common.attention import _fused_indexer_k_norm

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--rows", type=int, nargs="+", required=True)
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--replays", type=int, default=16)
    ap.add_argument("--sites", nargs="+", default=["qkv_a", "qkv_norm", "pool_gate", "index_query", "index_key_scores_norm"])
    args = ap.parse_args()
    g = geometry(json.loads((args.checkpoint / "config.json").read_text()))
    assert not g.checkpoint_fp8
    w = SparseAttentionWeights.from_checkpoint(args.checkpoint, g.sparse_layers[0])
    iso = Bf16CheckpointProjections(None, 8, 128)
    native = dispatch_unquantized_gemm("auto")
    fused = torch.cat([w.q_a_proj.master, w.kv_a_proj_with_mqa.master])
    kw = torch.cat([w.wk.master, w.weights_proj.master])
    fp32score = w.weights_proj.master.T.contiguous().float()
    native_norm_weight = w.k_norm_weight.float()
    native_norm_bias = w.k_norm_bias.float()
    def stock(x, wt):
        return native(None, x, wt, None)
    def reference(x, weight):
        return F.linear(x.float(), weight.master.float()).bfloat16()
    def norm_ref(x, gamma):
        x32=x.float()
        return ((x32 * torch.rsqrt(x32.square().mean(-1, keepdim=True) + g.rms_norm_eps)).bfloat16() * gamma)
    # The DeepSeek minimum-latency QKV-A override has a different input/output width.
    assert tuple(fused.shape) != (2112, 7168)
    torch.set_float32_matmul_precision("highest")
    for m in args.rows:
        rng=torch.Generator(device="cuda").manual_seed(4093+m)
        x=torch.randn((m,g.hidden),device="cuda",dtype=torch.bfloat16,generator=rng)
        projection=stock(x, fused)
        q, kv=projection.split([w.q_a_norm.numel(),w.kv_a_norm.numel()],dim=-1)
        qr=_rms(q, w.q_a_norm, g.rms_norm_eps)
        def iso_index():
            key=iso.linear(x,w.wk)
            return F.layer_norm(key, (g.index_head_dim,), w.k_norm_weight,w.k_norm_bias,1e-6), iso.linear(x,w.weights_proj)
        def stock_index():
            key=stock(x,kw)[:, :g.index_head_dim]
            return (_fused_indexer_k_norm(key, native_norm_weight,native_norm_bias,g.index_head_dim,1e-6),
                    torch.mm(x.float(),fp32score))
        cases={
            "qkv_a": ((x,), (lambda: (iso.linear(x,w.q_a_proj),iso.linear(x,w.kv_a_proj_with_mqa)),
                               lambda: stock(x,fused).split([w.q_a_norm.numel(),w.kv_a_norm.numel()],dim=-1)),
                      lambda: (reference(x,w.q_a_proj),reference(x,w.kv_a_proj_with_mqa))),
            "qkv_norm": ((q,kv), (lambda: (_rms(q,w.q_a_norm,g.rms_norm_eps),_rms(kv,w.kv_a_norm,g.rms_norm_eps)),
                                   lambda: fused_q_kv_rmsnorm(q,kv,w.q_a_norm,w.kv_a_norm,g.rms_norm_eps)),
                         lambda: (norm_ref(q,w.q_a_norm),norm_ref(kv,w.kv_a_norm))),
            "pool_gate": ((x,), (lambda: (iso.linear(x,w.gate),),lambda: (F.linear(x,w.gate.master),)),
                          lambda: (reference(x,w.gate),)),
            "index_query": ((qr,), (lambda: (iso.linear(qr,w.wq_b),),lambda: (stock(qr,w.wq_b.master),)),
                            lambda: (reference(qr,w.wq_b),)),
            "index_key_scores_norm": ((x,), (iso_index,stock_index),
                         lambda: (F.layer_norm(reference(x,w.wk).float(),(g.index_head_dim,),
                                               w.k_norm_weight.float(), w.k_norm_bias.float(),1e-6),
                                  F.linear(x.float(),w.weights_proj.master.float()))),
        }
        for name in args.sites:
            tensors, pair, oracle=cases[name]
            measured(name,m,tensors,pair,oracle,args.rounds,args.replays)


if __name__ == "__main__":
    main()
