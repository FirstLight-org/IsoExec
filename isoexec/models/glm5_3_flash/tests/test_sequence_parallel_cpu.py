"""The trainer's sequence parallelism of the hosted GLM-5.3-Flash layers against the replicated TP program, on gloo.

``layers.GlmBlock(sp=True)`` holds this rank's contiguous chunk of the packed rows in its residual streams. Two
blocks run in sequence -- a KDA layer with the TP-sharded dense MLP, then a pooled sparse-attention layer with the
EP MoE -- at TP = EP = world, through the production parallel pieces (``parallel.py``: the byte gathers, the
rank-ordered reduce-scatter, KDA's scattered leaf tree; ``bf16.Bf16CheckpointProjections``' row-parallel sites in
their scattered form, pik's tree reduce-scatter; the MoE's EP exchange entered with the chunk as home rows). The CUDA
kernels are row-wise CPU stand-ins of the same shape: the mHC split / merge and the norms (row-wise, so a chunk's
rows are the full program's rows), the KDA recurrence and the pooled attention (token mixing within each packed
sequence, on the gathered rows), the router, the GEMMs (pik's CPU ``ti_gemm``; ``F.linear``) and the tree combine
(pik's ``combine_order``, the CPU ``_tree_reduce`` of ``test_tp_bytes_cpu``).

Claims, per world (2 and 4), for packed batches whose sequences cross chunk boundaries:

* forward (with and without autograd): every rank's output chunk is those rows of the replicated output, bit for bit;
* backward: the input-gradient chunk is those rows of the replicated input gradient, and every parameter gradient
  except the row-wise tensors' (``GlmLayer.SEQUENCE_PARTIAL``: mHC, input / post-attention norms) is bitwise equal;
* the row-wise tensors' gradients are per-chunk partials: their sum over the TP group (``ordered_sum``, a fixed rank
  order -- Megatron's finalize sums the ``sequence_parallel`` Parameters over TP) is the same bits on every rank,
  repeats bit for bit, and equals the replicated gradient up to the order of the row sum.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from isoexec.ops.collectives.tests._gloo_harness import assert_claim, run_world

HIDDEN = 32
HEADS = 8                 # sparse attention heads (64 in the model)
KDA_HEADS = 8             # KDA heads: eight fixed o_proj leaves
KDA_HEAD_DIM = 4
KDA_RANK = 6              # f_a / g_a low rank
QK, V, Q_LORA, LATENT = 8, 4, 16, 8
INDEX_HEADS, INDEX_DIM = 2, 4
INTER = 16                # dense MLP features (sharded over TP)
EXPERTS, TOP_K, EXPERT_INTER = 8, 2, 8
LENGTHS = ([5, 3, 8], [1, 10, 2, 3], [16])
SEED = 53


def _rowwise(a, w):
    """``a @ w.T`` in FP32 as one reduction per output element (each row its own: no GEMM blocking over rows)."""
    return (a.float()[:, None, :] * w.float()[None, :, :]).sum(-1)


def _rms(x, weight, eps=1e-6):
    xf = x.float()
    unit = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(torch.bfloat16)
    return weight * unit


def _split_norm(streams, w, g, norm_weight, region=None, defer_comb=False):
    s = streams.float()
    mix = _rowwise(s.reshape(s.shape[0], -1), w.fn) * w.scale[0] + w.base
    pre, post = torch.sigmoid(mix[:, :4]), torch.sigmoid(mix[:, 4:8]) * w.scale[1]
    comb = torch.softmax(mix[:, 8:24].view(-1, 4, 4) * w.scale[2], -1)
    x = (pre[:, :, None] * s).sum(1).to(torch.bfloat16)
    return post, comb, _rms(x, norm_weight)


def _merge(streams, output, post, comb, valid=None):
    mixed = (comb.transpose(1, 2)[:, :, :, None] * streams.float()[:, None, :, :]).sum(2)
    return (post[:, :, None] * output.float()[:, None, :] + mixed).to(torch.bfloat16)


def _kda_forward(shard, x, batch=None, pool=None, *, cu_seqlens=None):
    """KDA's shape: this rank's heads mix tokens within each packed sequence from its position 0; f_a, g_a and the
    output norm are whole; the FP32 subtree root of this rank's o_proj columns."""
    hk = shard.w_o.shape[1]
    q, k, v = _rowwise(x, shard.w_qkv).split(hk, 1)
    conv = shard.conv_w[:, 0].float()
    q, k, v = q * conv[:hk], k * conv[hk:2 * hk], v * conv[2 * hk:]
    f = _rowwise(_rowwise(x, shard.w_fa), shard.w_fb) + shard.dt_bias
    g = _rowwise(_rowwise(x, shard.w_ga), shard.w_gb)
    beta = torch.sigmoid(_rowwise(x, shard.w_b)).repeat_interleave(hk // shard.H, 1)
    kv = k * v * torch.sigmoid(f) * beta
    bounds = cu_seqlens.tolist()
    state = torch.cat([kv[a:b].cumsum(0) for a, b in zip(bounds, bounds[1:])])
    o = (q * state * torch.sigmoid(g)).view(-1, shard.H, hk // shard.H)
    o = (o * shard.norm_w.float() * shard.A_log.float().exp()[:, None]).reshape(-1, hk).to(torch.bfloat16)
    return _rowwise(o, shard.w_o)


def _fuse(shard, w_in=None):
    shard.w_fg = torch.stack([shard.w_fb, shard.w_gb], 0)
    return shard


def _dual_rms(a, b, wa, wb, eps):
    return _rms(a, wa, eps), _rms(b, wb, eps)


def _attend(self, b, t, mask, q, latent, q_idx, k_idx, gate, w_idx):
    """The pooled attention's shape: each valid query reads its own sequence's latent at or before its position,
    through this rank's heads of kv_b_proj."""
    kv_b = self._weight()
    lat = latent.view(b, t, -1).float() * mask[:, :, None]
    prefix = lat.cumsum(1).view(b * t, -1)
    heads = [q[:, h, :V].float() * _rowwise(prefix, kv_b[h * 512:h * 512 + V]) for h in range(self.heads)]
    return torch.stack(heads, 1).to(torch.bfloat16)


def _route_forward(x, router, bias, top_k, *, return_logits=False):
    logits = x.float() @ router.float().T
    ids = logits.topk(top_k).indices.sort().values
    scores = logits.gather(1, ids).softmax(1)
    return (ids.int(), scores, logits) if return_logits else (ids.int(), scores)


def _route_backward(dp, x, router, bias, logits, top_k):
    with torch.enable_grad():
        a = x.detach().float().requires_grad_()
        w = router.detach().float().requires_grad_()
        _, scores = _route_forward(a, w, bias, top_k)
        dx, dr = torch.autograd.grad(scores, (a, w), dp)
    return dx.to(x.dtype), dr


def _route(x, w):
    return _route_forward(x, w.router, w.bias, w.top_k)


def _install(stack):
    """The pik CPU shims and the CUDA kernels' CPU stand-ins (``stack``: an ExitStack of patches)."""
    from unittest.mock import patch

    from isoexec.models.glm5_3_flash import attention, layers, seams
    from isoexec.ops.collectives.pik import allreduce as PA
    from isoexec.ops.collectives.tests.test_tp_bytes_cpu import _install_cpu_shims
    from isoexec.ops.kda.glm_sm100 import engine as E
    from isoexec.ops.norms.norms_sm100 import ops as norms
    from isoexec.runtimes.megatron.tests.test_native_tp_attention_cpu import _install_cpu_gemm

    _install_cpu_shims()
    _install_cpu_gemm()

    def combine_stacked(stacked):
        root = torch.empty(stacked.shape[1:], dtype=torch.float32)
        PA._tree_reduce(stacked.reshape(stacked.shape[0], -1), root.view(-1))
        return root.to(torch.bfloat16)

    for target, name, value in (
            (layers, "mhc_split_norm", _split_norm), (layers, "mhc_merge", _merge),
            (E, "forward", _kda_forward), (E, "fuse_decode_operands", _fuse),
            (E, "tree_combine_stacked", combine_stacked),
            (E, "tree_combine", lambda roots: combine_stacked(torch.stack(roots))),
            (norms, "dual_rms_norm_round_scale", _dual_rms),
            (attention.GlmSparseAttention, "_attend", _attend),
            (seams, "route", _route), (seams, "route_forward", _route_forward),
            (seams, "route_backward", _route_backward),
            (seams.Bf16MasterProjections, "linear", lambda self, x, w, tp=None: F.linear(x, w.master))):
        stack.enter_context(patch.object(target, name, value))


def _geometry():
    from isoexec.models.glm5_3_flash.config import LAYER_KDA

    return SimpleNamespace(
        layers=[LAYER_KDA, "sparse"], mlp_layers=["dense", "moe"], hidden=HIDDEN, hc_mult=4, rms_norm_eps=1e-6,
        hc_eps=1e-6, hc_sinkhorn_iters=2, checkpoint_fp8=False, linear_num_heads=KDA_HEADS,
        linear_head_dim=KDA_HEAD_DIM, linear_gate_lower_bound=-5.0, heads=HEADS, qk_nope_head_dim=QK, v_head_dim=V,
        index_n_heads=INDEX_HEADS, index_head_dim=INDEX_DIM, n_routed_experts=EXPERTS)


def _weights(world, rank, ep_local):
    """Both blocks' weights, this rank's shards of the TP-sharded tensors; a fresh set of leaves per call."""
    from isoexec.models.glm5_3_flash import seams
    from isoexec.models.glm5_3_flash.attention import SparseAttentionWeights
    from isoexec.models.glm5_3_flash.layers import BlockWeights, KdaWeights, MhcWeights

    gen = torch.Generator().manual_seed(SEED)

    def t(*shape, dtype=torch.bfloat16, scale=0.3):
        return (torch.randn(*shape, generator=gen) * scale).to(dtype).requires_grad_()

    def rows(full, axis=0):
        return full.detach().chunk(world, axis)[rank].contiguous().requires_grad_()

    def proj(full, name, axis=None, shards=1):
        master = full if axis is None else rows(full, axis)
        return seams.ProjWeight(master, name=name, shards=shards)

    def mhc():
        scale = (t(3, dtype=torch.float32) + 1).detach().requires_grad_()
        return MhcWeights(t(24, 4 * HIDDEN, scale=0.05), t(24, dtype=torch.float32), scale)

    def norm(width=HIDDEN):
        return (1 + t(width, scale=0.1)).detach().requires_grad_()

    hk = KDA_HEADS * KDA_HEAD_DIM

    def heads(*shape, dtype=torch.bfloat16):
        return rows(t(*shape, dtype=dtype))

    kda = KdaWeights(q_proj=heads(hk, HIDDEN), k_proj=heads(hk, HIDDEN), v_proj=heads(hk, HIDDEN),
                     f_a_proj=t(KDA_RANK, HIDDEN), f_b_proj=heads(hk, KDA_RANK), g_a_proj=t(KDA_RANK, HIDDEN),
                     g_b_proj=heads(hk, KDA_RANK), b_proj=heads(KDA_HEADS, HIDDEN), o_proj=rows(t(HIDDEN, hk), 1),
                     q_conv=heads(hk, 4, dtype=torch.float32), k_conv=heads(hk, 4, dtype=torch.float32),
                     v_conv=heads(hk, 4, dtype=torch.float32), A_log=heads(KDA_HEADS, dtype=torch.float32),
                     dt_bias=heads(hk, dtype=torch.float32), o_norm=norm(KDA_HEAD_DIM))
    dense = seams.MlpWeights(proj(t(INTER, HIDDEN), "model.layers.0.mlp.gate_proj", 0),
                             proj(t(INTER, HIDDEN), "model.layers.0.mlp.up_proj", 0),
                             proj(t(HIDDEN, INTER), "model.layers.0.mlp.down_proj", 1, world))
    attn = SparseAttentionWeights(
        q_a_proj=proj(t(Q_LORA, HIDDEN), "model.layers.1.self_attn.q_a_proj"),
        q_b_proj=proj(t(HEADS * QK, Q_LORA), "model.layers.1.self_attn.q_b_proj", 0),
        kv_a_proj_with_mqa=proj(t(LATENT, HIDDEN), "model.layers.1.self_attn.kv_a_proj_with_mqa"),
        o_proj=proj(t(HIDDEN, HEADS * V), "model.layers.1.self_attn.o_proj", 1, world),
        kv_b_proj=rows(t(HEADS * 512, LATENT, scale=0.1)), q_a_norm=norm(Q_LORA), kv_a_norm=norm(LATENT),
        wq_b=proj(t(INDEX_HEADS * INDEX_DIM, Q_LORA).detach(), "wq_b"), wk=proj(t(INDEX_DIM, HIDDEN).detach(), "wk"),
        weights_proj=proj(t(INDEX_HEADS, HIDDEN).detach(), "weights_proj"),
        k_norm_weight=t(INDEX_DIM).detach(), k_norm_bias=t(INDEX_DIM).detach(), ape=t(4, INDEX_DIM).detach(),
        gate=proj(t(4, HIDDEN).detach(), "gate"))
    experts = [seams.MlpWeights(*(seams.ProjWeight(t(EXPERT_INTER if n != "down" else HIDDEN,
                                                     HIDDEN if n != "down" else EXPERT_INTER),
                                                   name=f"model.layers.1.mlp.experts.{i}.{n}_proj")
                                  for n in ("gate", "up", "down"))) for i in range(EXPERTS + 1)]
    router = t(EXPERTS, HIDDEN)
    moe = seams.MoeWeights(router, torch.zeros(EXPERTS), [experts[i] for i in ep_local], TOP_K, ids=ep_local)
    return [BlockWeights(mhc(), mhc(), norm(), norm(), kda, dense),
            BlockWeights(mhc(), mhc(), norm(), norm(), attn, moe)]


def _named(weights):
    """Every trainable tensor of the blocks by name, and the names whose gradient is a per-chunk partial under SP."""
    named, partial = {}, set()
    for i, w in enumerate(weights):
        for part, mhc in (("hc_attn", w.hc_attn), ("hc_ffn", w.hc_ffn)):
            for k, v in mhc.trainable().items():
                named[f"{i}.{part}_{k}"] = v
                partial.add(f"{i}.{part}_{k}")
        for k, v in (("input_layernorm", w.input_norm), ("post_attention_layernorm", w.post_norm)):
            named[f"{i}.{k}"] = v
            partial.add(f"{i}.{k}")
        for k, v in w.attn.trainable().items():
            named[f"{i}.attn.{k}"] = v
        for k, v in w.ffn.trainable().items():
            named[f"{i}.ffn.{k}"] = v
    return named, partial


def _bits(t):
    return t.contiguous().view(-1).view(torch.int32 if t.dtype == torch.float32 else torch.int16)


def _body(rank: int, world: int, out: dict, init_method: str) -> None:
    from contextlib import ExitStack
    from datetime import timedelta

    import torch.distributed as dist

    from isoexec.models.glm5_3_flash import parallel
    from isoexec.models.glm5_3_flash.bf16 import Bf16CheckpointProjections
    from isoexec.models.glm5_3_flash.layers import GlmBlock
    from isoexec.models.glm5_3_flash.model import Packed
    from isoexec.ops.collectives.ordered_sum import ordered_sum
    from isoexec.ops.moe.ep_fixed_order import DistComm
    from isoexec.schema import Axis, Placement

    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world,
                            timeout=timedelta(seconds=120))
    torch.set_num_threads(1)
    res = {"forward": True, "no_grad_forward": True, "input_grad": True, "grads": True, "partial_sum_ranks": True,
           "partial_sum_repeat": True, "partial_close": True, "partial_differs": False, "cases": 0, "nonzero": set()}
    with ExitStack() as stack:
        _install(stack)
        group = dist.group.WORLD
        tp = parallel.DistTp(group)
        ep = parallel.EpGroup.of(EXPERTS, DistComm())
        axis, one = Axis(world, rank, group), Axis(1, 0)
        geom = _geometry()

        def blocks(sp):
            placement = Placement(axis, axis, one, one, one, one, "trainer", 8, "fp32", sp=sp)
            p = Bf16CheckpointProjections(placement, 8, 128)
            weights = _weights(world, rank, ep.local)
            return weights, [GlmBlock(geom, i, w, p, tp=tp, ep=ep, sp=sp) for i, w in enumerate(weights)]

        def run(sp, streams, dy, seq, grad=True):
            weights, model = blocks(sp)
            x = streams.detach().clone().requires_grad_(grad)
            with torch.set_grad_enabled(grad):
                y = x
                for block in model:
                    y = block.forward_train(y, seq)
            if not grad:
                return y, None, None
            y.backward(dy)
            named, partial = _named(weights)
            grads = {k: (torch.zeros_like(v) if v.grad is None else v.grad.clone()) for k, v in named.items()}
            return y.detach(), x.grad, (grads, partial)

        for case, lengths in enumerate(LENGTHS):
            tokens = sum(lengths)
            assert tokens % world == 0
            lens = torch.tensor(lengths)
            seq = Packed(torch.arange(int(lens.max()))[None, :] < lens[:, None])
            gen = torch.Generator().manual_seed(SEED + case)
            streams = (torch.randn(tokens, 4, HIDDEN, generator=gen) * 0.5).to(torch.bfloat16)
            dy = (torch.randn(tokens, 4, HIDDEN, generator=gen) * 0.5).to(torch.bfloat16)
            a, b = parallel.sp_span(tokens, tp)

            y_tp, dx_tp, (g_tp, partial) = run(False, streams, dy, seq)
            y_sp, dx_sp, (g_sp, _) = run(True, streams[a:b], dy[a:b], seq)
            res["forward"] &= torch.equal(_bits(y_sp), _bits(y_tp[a:b]))
            res["input_grad"] &= torch.equal(_bits(dx_sp), _bits(dx_tp[a:b]))
            res["names"] = {n for n in g_tp if n not in partial}
            for name in g_tp:
                if name in partial:
                    total = ordered_sum(g_sp[name].float(), group)
                    again = ordered_sum(g_sp[name].float(), group)
                    parts = [torch.empty_like(total) for _ in range(world)]
                    dist.all_gather(parts, total)
                    res["partial_sum_ranks"] &= all(torch.equal(_bits(p), _bits(parts[0])) for p in parts)
                    res["partial_sum_repeat"] &= torch.equal(_bits(total), _bits(again))
                    ref = g_tp[name].float()
                    res["partial_close"] &= bool(torch.allclose(total, ref, rtol=2e-2, atol=2e-2 * ref.abs().max()))
                    res["partial_differs"] |= not torch.equal(g_sp[name], g_tp[name])
                else:
                    if bool(g_tp[name].abs().max() > 0):
                        res["nonzero"].add(name)
                    same = torch.equal(_bits(g_sp[name]), _bits(g_tp[name]))
                    if not same:
                        print(f"rank {rank} world {world} case {case}: {name} differs "
                              f"({int((_bits(g_sp[name]) != _bits(g_tp[name])).sum())} words)", flush=True)
                    res["grads"] &= same
            y_tp0, _, _ = run(False, streams, dy, seq, grad=False)
            y_sp0, _, _ = run(True, streams[a:b], dy[a:b], seq, grad=False)
            res["no_grad_forward"] &= torch.equal(_bits(y_sp0), _bits(y_tp0[a:b])) and torch.equal(
                _bits(y_tp0), _bits(y_tp))
            res["cases"] += 1
    dist.destroy_process_group()
    out[rank] = res


@pytest.mark.parametrize("world", [2, 4])
def test_glm_blocks_sequence_parallel_match_replicated_tp(world, tmp_path):
    results = run_world(_body, world=world, rendezvous=tmp_path / "rendezvous", timeout_s=600)
    for claim in ("forward", "no_grad_forward", "input_grad", "grads", "partial_sum_ranks", "partial_sum_repeat",
                  "partial_close", "partial_differs"):
        assert_claim(results, claim, world)
    assert all(r["cases"] == len(LENGTHS) for r in results.values())
    # every compared tensor received a gradient (the routed experts: those some token selected on some case)
    for r in results.values():
        missing = {n for n in r["names"] if ".experts." not in n} - r["nonzero"]
        assert not missing, missing
        assert any(".experts." in n for n in r["nonzero"])


def test_sp_transport_pieces_are_rows_of_the_replicated_ones(tmp_path):
    """``sum_scatter``, ``sp_gather`` and ``leaf_tree_scattered`` are this rank's rows of ``sum`` / ``copy`` /
    ``leaf_tree`` (forward and backward), ``copy_many`` gives each tensor its own ``copy``'s gradient and
    ``sp_gather_copy`` the gradients of ``sp_gather`` and ``copy``, and
    ``ordered_sum_scatter`` refuses rows TP does not divide."""
    results = run_world(_pieces, world=4, rendezvous=tmp_path / "rendezvous", timeout_s=240)
    for claim in ("sum_scatter", "gather", "gather_backward", "leaf_tree", "leaf_tree_backward", "copy_many",
                  "sp_gather_copy", "refuses"):
        assert_claim(results, claim, 4)


def _pieces(rank: int, world: int, out: dict, init_method: str) -> None:
    from contextlib import ExitStack

    import torch.distributed as dist

    from isoexec.models.glm5_3_flash import parallel
    from isoexec.ops.collectives.ordered_sum import ordered_sum_scatter

    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world)
    torch.set_num_threads(1)
    res = {}
    with ExitStack() as stack:
        _install(stack)
        tp = parallel.DistTp(dist.group.WORLD)
        gen = torch.Generator().manual_seed(7 + rank)
        a, b = parallel.sp_span(12, tp)
        ok = True
        for dtype in (torch.bfloat16, torch.float32):
            x = torch.randn(12, 6, generator=gen).to(dtype)
            ok &= torch.equal(_bits(tp.sum_scatter(x)), _bits(tp.sum(x)[a:b]))
        res["sum_scatter"] = ok
        full = torch.randn(12, 6, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
        chunk = full[a:b].clone().requires_grad_()
        gathered = parallel.sp_gather(chunk, tp)
        res["gather"] = torch.equal(_bits(gathered), _bits(full))
        upstream = torch.randn(12, 6, generator=gen).to(torch.bfloat16)
        gathered.backward(upstream)
        replicated = full.clone().requires_grad_()
        parallel.copy(replicated, tp).backward(upstream)
        res["gather_backward"] = torch.equal(_bits(chunk.grad), _bits(replicated.grad[a:b]))
        root = torch.randn(12, 6, generator=gen).requires_grad_()
        root_ref = root.detach().clone().requires_grad_()
        scattered, merged = parallel.leaf_tree_scattered(root, tp), parallel.leaf_tree(root_ref, tp)
        res["leaf_tree"] = torch.equal(_bits(scattered), _bits(merged[a:b]))
        grad = torch.randn(12, 6, generator=torch.Generator().manual_seed(11)).to(torch.bfloat16)
        scattered.backward(grad[a:b])
        merged.backward(grad)
        res["leaf_tree_backward"] = torch.equal(_bits(root.grad), _bits(root_ref.grad))
        # copy_many: one exchange, each tensor's gradient the bits of its own copy (KDA's f_a, g_a, output norm)
        shapes = ((5, 7), (5, 7), (3,))
        grads = [torch.randn(*s, generator=gen).to(torch.bfloat16) for s in shapes]
        many = [torch.randn(*s, generator=torch.Generator().manual_seed(5)).to(torch.bfloat16).requires_grad_()
                for s in shapes]
        one = [t.detach().clone().requires_grad_() for t in many]
        torch.autograd.backward(parallel.copy_many(many, tp), grads)
        torch.autograd.backward([parallel.copy(t, tp) for t in one], grads)
        res["copy_many"] = all(torch.equal(_bits(a.grad), _bits(b.grad)) for a, b in zip(many, one))
        # sp_gather_copy: one exchange for this rank's rows of dx and the whole weight sums, the bits of sp_gather
        # and copy each
        chunk2 = full[a:b].clone().requires_grad_()
        chunk1 = full[a:b].clone().requires_grad_()
        both, apart = ([t.detach().clone().requires_grad_() for t in many] for _ in range(2))
        rows2, ws2 = parallel.sp_gather_copy(chunk2, both, tp)
        torch.autograd.backward([rows2, *ws2], [upstream, *grads])
        rows1 = parallel.sp_gather(chunk1, tp)
        torch.autograd.backward([rows1, *[parallel.copy(t, tp) for t in apart]], [upstream, *grads])
        res["sp_gather_copy"] = (torch.equal(_bits(rows2), _bits(full))
                                 and torch.equal(_bits(chunk2.grad), _bits(chunk1.grad))
                                 and all(torch.equal(_bits(x.grad), _bits(y.grad)) for x, y in zip(both, apart)))
        try:
            ordered_sum_scatter(torch.zeros(6, 2), dist.group.WORLD)
            res["refuses"] = False
        except ValueError:
            res["refuses"] = True
    dist.destroy_process_group()
    out[rank] = res


def test_glm_components_state_their_sequence_parallel_form():
    """The native SP pass carries the GLM package's kinds (embedding: scattered once; layer and final norm: chunk to
    chunk), and the tensors named as per-chunk partials exist on the layer."""
    import json
    from pathlib import Path

    from isoexec.compiler.realization.sp import sequence_parallel_role
    from isoexec.models.glm5_3_flash import config as gcfg
    from isoexec.models.glm5_3_flash.runtime import GlmEmbed, GlmFinal, GlmLayer

    raw = json.loads((Path(__file__).parent / "fixtures/config.json").read_text())
    del raw["quantization_config"]
    geom = gcfg.geometry(raw)
    dep = gcfg.Deployment(projection="bf16_master", target_batch=128)
    layer = GlmLayer(geom, dep, 0)
    assert sequence_parallel_role(GlmEmbed(geom, dep)) == "source"
    assert sequence_parallel_role(layer) == "chunked"
    final = GlmFinal(geom, dep)
    assert sequence_parallel_role(final) == "chunked"
    assert final.sequence_partial_parameters() == ("weight",)
    names = layer.sequence_partial_parameters()
    held = dict(layer.named_parameters())
    assert len(names) == 8 and all(name in held for name in names)
