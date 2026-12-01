"""Paired BF16 sparse-layer projections on official weights. The indexer and Q/KV-A are TP replicated."""
import argparse
from dataclasses import replace
import json
import statistics
from types import SimpleNamespace
from pathlib import Path

import torch
import torch.nn.functional as F

from bench_glm_flash_sparse import capture, device_occupancy
from isoexec.models.glm5_3_flash.attention import SparseAttentionWeights, _rms
from isoexec.models.glm5_3_flash.bf16 import Bf16CheckpointProjections
from isoexec.models.glm5_3_flash.config import geometry


def measured(name, rows, inputs, pair, oracle, rounds, repeats, stock_graph, policy=None, head_shard=None):
    original = [q.clone() for q in inputs]
    graphs = [capture(pair[0]), stock_graph]
    max_error = [0., 0.]
    for sign in (1., -1.):
        for dst, src in zip(inputs, original):
            dst.copy_(src * sign)
        for g, _ in graphs:
            g.replay()
        torch.cuda.synchronize()
        reference = oracle()
        if policy is not None:
            for result, word_reference in zip(graphs[0][1], policy(), strict=True):
                assert torch.equal(result.contiguous().view(torch.int16),
                                   word_reference.contiguous().view(torch.int16)), (name, rows)
        for arm, (_, recorded) in enumerate(graphs):
            actual = pair[0]() if arm == 0 else recorded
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
                          fp32_reference_relative_l2=max_error, policy_words_checked=policy is not None,
                          head_shard=head_shard,
                          uuid=str(torch.cuda.get_device_properties(0).uuid))), flush=True)


@torch.inference_mode()
def main():
    from vllm import envs
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from isoexec.models.deepseek_v4_1_flash import providers
    from vllm.models.common.ops import fused_q_kv_rmsnorm
    from vllm.models.glm5next.common.attention import _fused_indexer_k_norm

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--rows", type=int, required=True)
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--replays", type=int, default=16)
    ap.add_argument("--sites", nargs="+", default=["qkv_a", "qkv_norm", "pool_gate", "index_query", "index_key_scores_norm"])
    ap.add_argument("--head-shard", type=int, choices=(1, 2, 4, 8))
    args = ap.parse_args()
    g = geometry(json.loads((args.checkpoint / "config.json").read_text()))
    assert not g.checkpoint_fp8
    w = SparseAttentionWeights.from_checkpoint(args.checkpoint, g.sparse_layers[0])
    iso = Bf16CheckpointProjections(None, 8, 128)
    native = UnquantizedLinearMethod()
    print(json.dumps(dict(native_linear=native._gemm_impl.__name__, native_batch_invariant=envs.VLLM_BATCH_INVARIANT)),flush=True)
    fused = torch.cat([w.q_a_proj.master, w.kv_a_proj_with_mqa.master])
    kw = torch.cat([w.wk.master, w.weights_proj.master])
    fp32score = w.weights_proj.master.T.contiguous().float()
    native_norm_weight = w.k_norm_weight.float()
    native_norm_bias = w.k_norm_bias.float()
    def stock(x, wt):
        return native.apply(SimpleNamespace(weight=wt), x)
    def reference(x, weight):
        return F.linear(x.float(), weight.master.float()).bfloat16()
    def norm_ref(x, gamma):
        x32=x.float()
        return ((x32 * torch.rsqrt(x32.square().mean(-1, keepdim=True) + g.rms_norm_eps)).bfloat16() * gamma)
    # The DeepSeek minimum-latency QKV-A override has a different input/output width.
    assert tuple(fused.shape) != (2112, 7168)
    torch.set_float32_matmul_precision("highest")
    m = args.rows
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
    policies = {}
    if args.head_shard is not None:
        from isoexec.ops.attention.glm_kpool_sm100 import absorbed
        from isoexec.ops.mm.mm_sm100 import ops as mm, segments
        from isoexec.schema import Axis, Placement
        from vllm.model_executor.layers.attention.mla_attention import MLAAttention, split_kv_b_proj

        degree = args.head_shard
        local_heads = g.heads // degree
        head_width, latent_width = g.qk_nope_head_dim, w.kv_a_norm.numel()
        assert head_width == g.v_head_dim == 256 and latent_width == 512
        unit = Axis(1, 0)
        # These three operators own disjoint output heads. No collective is part of the timed shard.
        # A sentinel lets the generic placement construct its unused row-parallel callable.
        head_axis = Axis(degree, 0, object())
        placed = Placement(head_axis, head_axis, unit, unit, unit, unit, "engine", 8, "fp32")
        shard = Bf16CheckpointProjections(placed, 8, 128)
        q_weight = replace(w.q_b_proj, master=w.q_b_proj.master[:local_heads*head_width])
        kv_weight = w.kv_b_proj[:local_heads*(head_width+g.v_head_dim)]
        key, value = split_kv_b_proj(SimpleNamespace(weight=kv_weight, quant_method=native),
                                     kv_weight.dtype, latent_width, local_heads, head_width, g.v_head_dim)
        mla = SimpleNamespace(is_aiter_triton_fp4_bmm_enabled=False, is_aiter_triton_fp8_bmm_enabled=False,
                              is_amx_bmm_enabled=False, kv_lora_rank=latent_width, num_heads=local_heads,
                              v_head_dim=g.v_head_dim, W_UV=value.transpose(0,1), W_UK_T=key.permute(1,2,0))
        qheads = torch.randn((m,local_heads,head_width),device=x.device,dtype=x.dtype,generator=rng)
        context = torch.randn((m,local_heads,latent_width),device=x.device,dtype=x.dtype,generator=rng)

        def stock_absorb():
            out=qheads.new_empty((m,local_heads,latent_width))
            torch.bmm(qheads.transpose(0,1),mla.W_UK_T,out=out.transpose(0,1))
            return (out,)

        def stock_value_up():
            out=context.new_empty((m,local_heads,g.v_head_dim))
            MLAAttention._v_up_proj(mla,context,out)
            return (out,)

        def by_head(src, offset, n, transposed, schedule=None):
            return (absorbed.head_gemm(src,kv_weight,head_width+g.v_head_dim,offset,n,transposed,schedule=schedule),)

        cases.update({
            "q_b": ((qr,), (lambda: (shard.linear_heads(qr,q_weight,None),),
                            lambda: (stock(qr,q_weight.master),)),lambda: (reference(qr,q_weight),)),
            "absorb": ((qheads,), (lambda: by_head(qheads,0,latent_width,False),stock_absorb),
                       lambda: (torch.einsum("thd,hdl->thl",qheads.float(),mla.W_UK_T.float()),)),
            "value_up": ((context,), (lambda: by_head(context,head_width,g.v_head_dim,True),stock_value_up),
                         lambda: (torch.einsum("thl,hlv->thv",context.float(),mla.W_UV.float()),)),
        })
        region = shard.region(g.heads*head_width)
        qplan = segments.plan_for(m,qr.shape[1],q_weight.shape[0],qr.dtype,out_features=region)
        assert qplan.split == shard._split(qr.shape[1],region) == 1
        policies.update({
            "q_b": lambda: (mm.run_plan(qr,q_weight.master.T,qplan,root_dtype=torch.float32).bfloat16(),),
            "absorb": lambda: by_head(qheads,0,latent_width,False,"mma"),
            "value_up": lambda: by_head(context,head_width,g.v_head_dim,True,"mma"),
        })
    # Registering IsoExec's ATen operators changes the Python process. Capture every stock
    # graph on the original vLLM dispatch table before any scheduled GEMM can install it.
    assert providers._GEMM_LIB is None
    stock_graphs = {name: capture(cases[name][1][1]) for name in args.sites}
    assert providers._GEMM_LIB is None
    for name in args.sites:
        tensors, pair, oracle=cases[name]
        measured(name,m,tensors,pair,oracle,args.rounds,args.replays,stock_graphs[name],policies.get(name),args.head_shard)


if __name__ == "__main__":
    main()
