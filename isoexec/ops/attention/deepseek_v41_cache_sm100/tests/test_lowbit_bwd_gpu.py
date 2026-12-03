"""Trainer backward of the low-bit attention recipe (``ops.attention_lowbit`` / ``ops._LowbitOutFn``; L3 of
``docs/v41-lowbit-plan.md``): straight-through at every quantizer on the BF16 recipe's backward kernels.

* the leaf + FP8 wo_a node against a float64 autograd reference of the STE semantics (values at the forward's points:
  the FMA-form roped query, the decoded FP8 leaf output; derivatives of the exact rotations, softmax with the sink and
  the head-major wo_a on the decoded weight), bitwise repeatable, forward bits unchanged under autograd;
* TP shards: the sharded gradients (dq heads, sink heads, wo_a groups) are TP 1's slices, dkv's partials sum to TP 1's;
* the NVFP4 compressed-KV row (kind 10): backward = the transpose of its rotation (kind 5's kernel), vs float64;
* the whole low-bit layer program (``attention_full(lowbit=True)``, every layer role): forward bits unchanged, backward
  bitwise repeatable, every parameter reached, gradients close to the BF16 recipe's."""
import pytest
import torch

from isoexec.ops.attention.deepseek_v41_cache_sm100 import ops, spec, tp
from isoexec.ops.attention.deepseek_v41_cache_sm100.tests import _harness as h

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
DEV = "cuda"
rel = h.rel


def _bits(t):
    return t.contiguous().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def _sorted_choice(g, n, lo, hi, R):
    out = torch.full((R, n), -1, dtype=torch.int32)
    lens = torch.randint(0, n + 1, (R,), generator=g)
    lens[0] = n
    for r in range(R):
        k = int(lens[r])
        out[r, :k] = (torch.randperm(hi - lo, generator=g)[:k] + lo).sort().values.to(torch.int32)
    return out


def _case(seed, R=160, H=64, NW=300, NX=600, KW=128, KX=256, qscale=1.0):
    """A layer's wo_a / sink, un-roped queries, the BF16 KV buffer [window ; compressed] and fixed-slot lists (window
    slots, then compressed; ascending valid entries, -1 pads, holes and an empty row)."""
    cfg = h.native_cfg(heads=H, index_topk=192, candidate_blocks=32)
    m = h.make_layer(cfg, 0, seed)
    g = torch.Generator(device=DEV).manual_seed(seed)
    q = (torch.randn(R, H, 512, generator=g, device=DEV) * qscale).bfloat16()
    kv = torch.randn(NW + NX, 512, generator=g, device=DEV).bfloat16()
    gc = torch.Generator().manual_seed(seed)
    lists = torch.cat((_sorted_choice(gc, KW, 0, NW, R), _sorted_choice(gc, KX, NW, NW + NX, R)), 1)
    lists[1, 5] = -1
    lists[2, KW:KW + 40] = -1
    lists[3] = -1
    table = ops.rope_table(cfg, 0, 4096, DEV, native=True)
    pos = torch.randint(0, 4096, (R,), generator=g, device=DEV, dtype=torch.int32)
    return cfg, m, q, kv, lists.to(DEV).contiguous(), table, pos


def _run(m, cfg, q, kv, lists, table, pos, g, tp_=1, sink=None, wo_a=None):
    sink = m.attn_sink if sink is None else sink
    q, kv = q.detach().clone().requires_grad_(True), kv.detach().clone().requires_grad_(True)
    for p in (sink, m.wo_a.weight):
        p.requires_grad_(True)
        p.grad = None
    y = ops._LowbitOutFn.apply(q, kv, sink, h.dequant(m.wo_a), lists, (m, cfg, table, pos, h.dequant, tp_, q.shape[0]))
    y.backward(g)
    return y.detach(), q.grad, kv.grad, sink.grad, m.wo_a.weight.grad


def _rot(x, c, s, sign):
    """Exact rotation of the 32 RoPE pairs (dims 448..511) by +theta (sign 1) or -theta (sign -1); float64."""
    a, b = x[..., 448::2], x[..., 449::2]
    re, im = a * c - sign * b * s, sign * a * s + b * c
    return torch.cat((x[..., :448], torch.stack((re, im), -1).flatten(-2)), -1)


def _reference(m, cfg, q, kv, lists, table, pos, g):
    """float64 gradients of the STE program (see the module docstring)."""
    from isoexec.ops.attention.dsa_sm100.dualrail import dualrail_attn_lowbit
    R, H, D = q.shape
    G, Ro, hg = cfg.o_groups, cfg.o_lora_rank, H // cfg.o_groups
    with torch.no_grad():
        out, _ = dualrail_attn_lowbit(q, kv, lists, D ** -0.5, rope=(table[0], table[1], pos), sink=m.attn_sink)
        a_fwd = ops.lowbit_out_bf16(*out).permute(1, 0, 2).reshape(R, H, D).double()
        qr_fwd = ops.q_rope_fma(q, table, pos).double()
        wdeq = ops.woa_weight_deq(m, h.dequant, cfg, G).double()
    q64, kv64 = q.double().requires_grad_(True), kv.double().requires_grad_(True)
    s64, w64 = m.attn_sink.detach().double().requires_grad_(True), wdeq.requires_grad_(True)
    c = table[0].index_select(0, pos.long()).double()[:, None, :]
    s = table[1].index_select(0, pos.long()).double()[:, None, :]
    qr = _rot(q64, c, s, 1)
    qr = qr + (qr_fwd - qr).detach()
    valid = (lists >= 0)[:, None, :]
    kg = kv64[lists.clamp_min(0).long()]                                              # [R, K, 512]
    sc = torch.einsum("rhd,rkd->rhk", qr, kg) * D ** -0.5
    sc = sc.masked_fill(~valid, float("-inf"))
    p = torch.softmax(torch.cat((sc, s64[None, :, None].expand(R, H, 1)), -1), -1)[..., :-1]
    o = _rot(torch.einsum("rhk,rkd->rhd", p, kg), c, s, -1)
    a = o + (a_fwd - o).detach()
    z = torch.einsum("rgk,gok->rgo", a.reshape(R, G, hg * D), w64.view(G, Ro, hg * D)).reshape(R, G * Ro)
    (z * g.double()).sum().backward()
    return q64.grad, kv64.grad, s64.grad, w64.grad, rel(a_fwd, o.detach())


@pytest.mark.parametrize("seed,qscale", [(0, 1.0), (1, 3.0)])
def test_leaf_and_woa_backward_vs_float64_ste(seed, qscale):
    cfg, m, q, kv, lists, table, pos = _case(seed, qscale=qscale)
    R = q.shape[0]
    g = torch.randn(R, cfg.o_groups * cfg.o_lora_rank, device=DEV).bfloat16()
    with torch.no_grad():
        from isoexec.ops.attention.dsa_sm100.dualrail import dualrail_attn_lowbit
        out, _ = dualrail_attn_lowbit(q, kv, lists, cfg.head_dim ** -0.5, rope=(table[0], table[1], pos),
                                      sink=m.attn_sink)
        want = ops.mxfp8_to_bf16(*ops.woa_fp8(m, out, cfg, R, h.dequant))
    y, dq, dkv, dsink, dwa = _run(m, cfg, q, kv, lists, table, pos, g)
    assert torch.equal(_bits(y), _bits(want))                                        # forward bits unchanged
    rq, rkv, rs, rw, e_fwd = _reference(m, cfg, q, kv, lists, table, pos, g)
    errs = dict(dq=rel(dq, rq), dkv=rel(dkv, rkv), dsink=rel(dsink, rs), dwo_a=rel(dwa, rw))
    assert e_fwd < 0.05                                                              # the decode's layout (FP8 error)
    assert all(e < 2e-2 for e in errs.values()), errs
    again = _run(m, cfg, q, kv, lists, table, pos, g)
    for a, b in zip(again[1:], (dq, dkv, dsink, dwa)):
        assert torch.equal(_bits(a), _bits(b))
    print(f"\nlow-bit leaf + wo_a backward vs float64 STE (seed {seed}, qscale {qscale}): "
          + ", ".join(f"{k} {v:.2e}" for k, v in errs.items()) + f"; leaf FP8 output rel {e_fwd:.2e}; repeat bitwise")


@pytest.mark.parametrize("world", [2, 4, 8])
def test_tp_shard_gradients(world):
    cfg, m, q, kv, lists, table, pos = _case(5)
    R, H = q.shape[:2]
    G, Ro, D = cfg.o_groups, cfg.o_lora_rank, cfg.head_dim
    g = torch.randn(R, G * Ro, device=DEV).bfloat16()
    y, dq, dkv, dsink, dwa = _run(m, cfg, q, kv, lists, table, pos, g)
    dkv_sum = torch.zeros_like(dkv, dtype=torch.float64)
    bitwise_dq = True
    for r in range(world):
        s = tp.shard_layer(m, cfg, r, world)
        h0, h1, g0, g1 = r * H // world, (r + 1) * H // world, r * G // world, (r + 1) * G // world
        cols = slice(g0 * Ro, g1 * Ro)
        ys, dqs, dkvs, dss, dws = _run(s, cfg, q[:, h0:h1].contiguous(), kv, lists, table, pos,
                                       g[:, cols].contiguous(), tp_=world)
        assert torch.equal(_bits(ys), _bits(y[:, cols])), r
        assert torch.equal(_bits(dss), _bits(dsink[h0:h1])), r
        assert torch.equal(_bits(dws), _bits(dwa[g0 * Ro:g1 * Ro])), r
        bitwise_dq &= torch.equal(_bits(dqs), _bits(dq[:, h0:h1]))
        assert rel(dqs, dq[:, h0:h1]) < 1e-2, r
        dkv_sum += dkvs.double()
    e = rel(dkv_sum, dkv)
    assert e < 1e-2
    print(f"\nTP {world}: y / dsink / dwo_a shards == TP 1 slices bitwise; dq shards bitwise {bitwise_dq}; "
          f"sum of dkv partials vs TP 1 rel {e:.2e}")


def test_nvfp4_compressed_row_backward():
    """Row kind 10's backward: the NVFP4 quantizer straight through, every pair rotated (NoPE by the identity): the
    transpose of the RoPE tail rotation, == kind 5's backward kernel, vs float64."""
    cfg = h.native_cfg()
    table = ops.rope_table(cfg, 2, 2048, DEV, native=True)
    x = torch.randn(333, 512, device=DEV).bfloat16()
    g = torch.randn(333, 512, device=DEV).bfloat16()
    pos = ops.Pos(mul=2, add=1)
    xg = x.clone().requires_grad_(True)
    y = ops._row(xg, None, spec.ROW_COMPRESSED_KV_NVFP4, 512, table=table, pos=pos)
    with torch.no_grad():
        assert torch.equal(_bits(y), _bits(ops._row(x, None, spec.ROW_COMPRESSED_KV_NVFP4, 512, table=table, pos=pos)))
    y.backward(g)
    k5 = ops.row_bwd(spec.ROW_COMPRESSED_KV, x, g, 512, table=table, pos=pos)
    assert torch.equal(_bits(xg.grad), _bits(k5))
    p = torch.arange(333, device=DEV) * 2 + 1
    c, s = table[0][p].double(), table[1][p].double()
    want = _rot(g.double(), c, s, -1)                                                 # R^T g
    e = rel(xg.grad, want)
    assert e < 4e-3, e
    print(f"\nrow kind 10 backward vs float64 transpose rotation: rel {e:.2e}")


def _fp8_blocks_(holder):
    """Round a synthetic BF16 projection to FP8 32 x 32 blocks (the release's form: Fp8Linear's masters) in place."""
    codes, sf = ops._e4m3_blocks_32x32(holder.weight.detach())
    N, K = codes.shape
    v = codes.float().view(N // 32, 32, K // 32, 32) * torch.exp2(sf.float() - 127)[:, None, :, None]
    with torch.no_grad():
        holder.weight.copy_(v.view(N, K).bfloat16())


def _providers(name):
    if name == "bf16":
        return dict(linear_fn=h.native_linear, dequant_fn=h.dequant)
    from isoexec.ops.mm.deepseek_fp8_sm100.linear import Fp8Linear
    lin = Fp8Linear()
    return dict(linear_fn=lin, dequant_fn=lin.dequant_fn)


def _layers_run(lowbit, layers, xs, cfg, kw):
    state, outs = {}, []
    for i, (m, x) in enumerate(zip(layers, xs)):
        outs.append(ops.attention_full(m, x, cfg, i, state, lowbit=lowbit, **kw))
    return outs


def _layer_grads(lowbit, layers, xs, cfg, gs, kw):
    xs = [x.detach().clone().requires_grad_(True) for x in xs]
    for m in layers:
        for p in m.parameters():
            p.requires_grad_(True)
            p.grad = None
    outs = _layers_run(lowbit, layers, xs, cfg, kw)
    torch.autograd.backward(outs, gs)
    grads = {f"x{i}": x.grad for i, x in enumerate(xs)}
    for i, m in enumerate(layers):
        for n, p in m.named_parameters():
            grads[f"{i}.{n}"] = p.grad
    return [o.detach() for o in outs], grads


@pytest.mark.parametrize("provider", ["bf16", "fp8"])
def test_layer_program_backward(provider):
    """Every layer role of the harness geometry under the low-bit recipe (projections by the BF16 linear or the FP8
    ``Fp8Linear`` on FP8-block masters): forward bits unchanged under autograd; backward bitwise repeatable; every
    parameter a forward consumes gets a gradient; the STE gradients are near the BF16 recipe's (information: the
    recipes differ by the low-bit forward's quantization)."""
    cfg = h.native_cfg(heads=64, index_topk=192, candidate_blocks=32)
    layers = [h.make_layer(cfg, i, i) for i in range(cfg.num_hidden_layers)]
    kw = _providers(provider)
    if provider == "fp8":
        for m in layers:
            for holder in (m.wq_a, m.wkv, m.wq_b, m.wo_b) + ((m.indexer.wq_b,) if hasattr(m, "indexer") else ()):
                _fp8_blocks_(holder)
    g = torch.Generator(device=DEV).manual_seed(3)
    B, T = 2, 300
    xs = [torch.randn((B, T, cfg.hidden_size), generator=g, device=DEV).bfloat16() for _ in layers]
    gs = [torch.randn((B, T, cfg.hidden_size), generator=g, device=DEV).bfloat16() for _ in layers]
    for m in layers:
        m.requires_grad_(False)
    with torch.no_grad():
        want = _layers_run(True, layers, xs, cfg, kw)
    outs, g1 = _layer_grads(True, layers, xs, cfg, gs, kw)
    for a, b in zip(outs, want):
        assert torch.equal(_bits(a), _bits(b))
    _, g2 = _layer_grads(True, layers, xs, cfg, gs, kw)
    missing = [k for k, v in g1.items() if v is None]
    # the indexer is trained by its own objective (its scores feed a top-k only), as in the BF16 recipe
    assert all(".indexer." in k for k in missing), missing
    for k, v in g1.items():
        if v is not None:
            assert torch.isfinite(v).all(), k
            assert torch.equal(_bits(v), _bits(g2[k])), k
    _, gb = _layer_grads(False, layers, xs, cfg, gs, _providers("bf16"))
    worst = max(((rel(g1[k], gb[k]), k) for k in g1 if g1[k] is not None and gb.get(k) is not None))
    xs_err = max(rel(g1[f"x{i}"], gb[f"x{i}"]) for i in range(len(layers)))
    assert xs_err < 0.3, xs_err          # information: NVFP4 / FP8 forward points vs the BF16 recipe's
    print(f"\nlow-bit layer program backward ({provider} projections): {len(g1) - len(missing)} gradients bitwise "
          f"repeatable; vs the BF16 recipe: dx worst rel {xs_err:.2e}, parameter worst rel {worst[0]:.2e} ({worst[1]})")
