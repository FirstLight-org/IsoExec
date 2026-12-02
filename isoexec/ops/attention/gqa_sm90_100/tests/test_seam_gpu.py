"""``gqa_sm90_100`` on one Hopper device: trainer rows == paged prefill == chunked prefill == prefix-cache
continuation == decode rows, bitwise, around every tile / segment boundary; the seam's wiring (resolution, the
engine binding's call, the arch family's backward); and the geometries it refuses.

GPU-only (skips without an sm90 device). ``-s`` prints the counts.
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="gqa_sm90_100 runs on sm90 (Hopper) devices only",
)

OP_CLASS = "sm90_100"
D = 128


def _side():
    from isoexec.ops.attention.hetero_attn import binding

    return binding.side("sm90")


def _eq(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


@pytest.fixture
def op_class(monkeypatch):
    from isoexec.ops import _dispatch, _op_class, _resolve

    monkeypatch.setenv("ISOEXEC_OP_CLASS", OP_CLASS)
    monkeypatch.delenv("ISOEXEC_OP_CLASS_INCOMPLETE", raising=False)
    _dispatch._assert_proven.cache_clear()
    _resolve._registry.cache_clear()
    _op_class._reset_for_tests()
    yield monkeypatch
    _dispatch._assert_proven.cache_clear()
    _resolve._registry.cache_clear()
    _op_class._reset_for_tests()


def test_invariance_matrix():
    from isoexec.ops.attention.hetero_attn import battery

    out = battery.invariance(_side(), progress=print)
    print(f"\n[gqa_sm90_100] INVARIANCE: {out}")
    assert out["checks"] > 380
    assert {c.rsplit(":", 1)[1] for c in out["head_shard_tp_cases"]} == {"tp2", "tp4", "tp8"}


def test_scenarios():
    from isoexec.ops.attention.hetero_attn import battery, corpus

    out = battery.scenarios(_side())
    print(f"\n[gqa_sm90_100] SCENARIOS: {out}")
    assert out["records"] == len(corpus.SCENARIOS) and out["twin_bundle_present"]
    assert out["twin_bundle_hashes_compared"] >= 8 * len(corpus.SCENARIOS)


def test_the_seam_resolves_to_the_class_cores(op_class):
    """What the trainer binds (``attention.core.gqa``) and what the vLLM binding calls
    (``backend_module('gqa', 'integration').paged_core``) are this package's cores, and they agree bitwise."""
    from isoexec.ops import _dispatch, _resolve
    from isoexec.ops.attention import gqa as facade
    from isoexec.ops.attention import hetero_recipe as recipe
    from isoexec.ops.attention.hetero_attn import battery, corpus

    bound = _resolve.resolve("attention.core.gqa", site="test.attn")
    assert (bound.impl, bound.version, bound.provider) == (recipe.TRAINER_IMPL, recipe.VERSION, "ops.attention.gqa_sm90_100")
    integ = _dispatch.backend_module("gqa", "integration")
    assert integ.__name__ == "isoexec.ops.attention.gqa_sm90_100.integration"
    assert facade.PAGED_IMPL == recipe.PAGED_IMPL and facade.TRAINER_IMPL == recipe.TRAINER_IMPL

    lens = [1, 130, 700, 8193, 33]
    q, k, v, cu = corpus.packed(lens, 8, 2, seed=4242)
    scale = D ** -0.5
    out = bound.fn(q, k, v, cu, max(lens), scale)                     # the trainer's bound op
    kc, vc, table = corpus.paged(k, v, lens, 16, seed=1)
    eng = torch.empty_like(q)
    integ.paged_core(q, kc, vc, cu_seqlens_q=cu, seqused_k=torch.tensor(lens, dtype=torch.int32, device="cuda"),
                     block_table=table, max_seqlen_q=max(lens), max_seqlen_k=max(lens), scale=scale, out=eng)
    assert _eq(out, eng)                                              # engine path == trainer path
    assert _eq(out, battery._reference_rows(_side(), q, k, v, lens, scale)[0])
    receipt = integ.install()
    assert receipt["recipe_digest"] == recipe.digest() and receipt["backward"]["cross_device_twin"] is False
    assert receipt["backward"]["owner"] == "attention.gqa_sm90" and receipt["twin"] == "attention.gqa_sm100_90"
    assert integ.reserve_paged_workspace(device="cuda", max_tokens=8192, max_seqs=64, num_heads=8, head_dim_v=128) == 0


def _f64_reference(q, k, v, lens, scale, hq, hk):
    outs, at = [], 0
    rep = hq // hk
    for L in lens:
        qd = q[at:at + L].double().permute(1, 0, 2)
        kd = k[at:at + L].double().repeat_interleave(rep, dim=1).permute(1, 0, 2)
        vd = v[at:at + L].double().repeat_interleave(rep, dim=1).permute(1, 0, 2)
        s = torch.matmul(qd, kd.transpose(-1, -2)) * scale
        s = s.masked_fill(torch.triu(torch.ones(L, L, dtype=torch.bool, device=q.device), 1), float("-inf"))
        outs.append(torch.matmul(torch.softmax(s, dim=-1), vd).permute(1, 0, 2))
        at += L
    return torch.cat(outs)


def test_forward_is_accurate_and_backward_is_the_arch_familys(op_class):
    """Forward vs exact math; backward (FA3's, on the saved out and lse -- not a cross-device twin) vs float64
    autograd, and deterministic run to run."""
    from isoexec.ops.attention.gqa_sm90_100 import integration
    from isoexec.ops.attention.hetero_attn import corpus

    integration.install()
    lens = [5, 129, 300, 1, 64]
    hq, hk = 8, 2
    q, k, v, cu = corpus.packed(lens, hq, hk, seed=99)
    scale = D ** -0.5
    grads = []
    for _ in range(2):
        qg, kg, vg = (t.clone().requires_grad_(True) for t in (q, k, v))
        out = integration.trainer_core(qg, kg, vg, cu, max(lens), scale)
        assert _eq(out.detach(), integration.trainer_core(q, k, v, cu, max(lens), scale))
        g = torch.Generator().manual_seed(5)
        dout = torch.randn(out.shape, generator=g).to(torch.bfloat16).cuda()
        out.backward(dout)
        grads.append((qg.grad, kg.grad, vg.grad))
    assert all(_eq(a, b) for a, b in zip(*grads)), "the backward is not deterministic run to run"
    qd, kd, vd = (t.double().requires_grad_(True) for t in (q, k, v))
    ref = _f64_reference(qd, kd, vd, lens, scale, hq, hk)
    err = (out.detach().double() - ref.detach()).abs().max().item()
    assert err < 3e-2 * ref.detach().abs().max().item() + 1e-2, err
    (ref * dout.double()).sum().backward()
    for name, got, want in zip("qkv", grads[0], (qd.grad, kd.grad, vd.grad)):
        rel = (got.double() - want).norm().item() / want.norm().item()
        assert rel < 2e-2, (name, rel)


@pytest.mark.parametrize("head_dim,hq,hk,why", [(64, 8, 2, "head dim 64"), (128, 10, 2, "Hq / Hkv = 5"),
                                                (192, 8, 2, "head dim 192")])
def test_refuses_geometries_without_a_kernel_on_both_devices(op_class, head_dim, hq, hk, why):
    """(Recipe v2 serves the 27B model's 24 x 4 heads of 256 and Hq / Hkv = 6, which this test used to list as
    refused; ``test_v2_gpu.py`` now proves them. What is still outside the recipe refuses.)"""
    from isoexec.ops.attention.gqa_sm90_100 import integration
    from isoexec.ops.attention.hetero_attn.seam import HeteroGqaRefusal

    T = 40
    q = torch.randn((T, hq, head_dim)).to(torch.bfloat16).cuda()
    k = torch.randn((T, hk, head_dim)).to(torch.bfloat16).cuda()
    cu = torch.tensor([0, T], dtype=torch.int32, device="cuda")
    with pytest.raises(HeteroGqaRefusal, match=why):
        integration.trainer_core(q, k, k, cu, T, head_dim ** -0.5)
    kc = k.view(1, T, hk, head_dim)
    with pytest.raises(HeteroGqaRefusal, match=why):
        integration.paged_core(q, kc, kc, cu_seqlens_q=cu, seqused_k=torch.tensor([T], dtype=torch.int32, device="cuda"),
                               block_table=torch.zeros((1, 1), dtype=torch.int32, device="cuda"), max_seqlen_q=T,
                               max_seqlen_k=T, scale=head_dim ** -0.5, out=torch.empty_like(q))


def test_incomplete_switch_runs_the_arch_family_for_those_geometries(op_class, capsys):
    """Development only: with ISOEXEC_OP_CLASS_INCOMPLETE=1 a geometry outside the recipe is gqa_sm90's (its
    bits, logged once, recorded); a geometry inside the recipe stays the class's."""
    from isoexec.ops import _op_class
    from isoexec.ops.attention.gqa_sm90 import integration as native
    from isoexec.ops.attention.gqa_sm90_100 import integration
    from isoexec.ops.attention.hetero_attn import battery, corpus

    op_class.setenv("ISOEXEC_OP_CLASS_INCOMPLETE", "1")
    T, hq, hk, hd = 300, 8, 2, 64          # (was the 27B geometry, which recipe v2 serves)
    g = torch.Generator().manual_seed(1)
    q = torch.randn((T, hq, hd), generator=g).to(torch.bfloat16).cuda()
    k = torch.randn((T, hk, hd), generator=g).to(torch.bfloat16).cuda()
    v = torch.randn((T, hk, hd), generator=g).to(torch.bfloat16).cuda()
    cu = torch.tensor([0, 100, T], dtype=torch.int32, device="cuda")
    scale = hd ** -0.5
    for _ in range(2):
        got = integration.trainer_core(q, k, v, cu, 200, scale)
    assert _eq(got, native.trainer_core(q, k, v, cu, 200, scale))
    out = capsys.readouterr().out
    assert out.count("INCOMPLETE FAMILY") == 1 and "attention.core.gqa[D=64,Hq=8,Hkv=2]" in out
    assert "attention.core.gqa[D=64,Hq=8,Hkv=2]" in _op_class.fell_back()
    assert _op_class.record()["incomplete"] == "arch-family:sm90"
    lens = [7, 200]
    q, k, v, cu = corpus.packed(lens, 8, 2, seed=3)
    assert _eq(integration.trainer_core(q, k, v, cu, 200, D ** -0.5),
               battery._reference_rows(_side(), q, k, v, lens, D ** -0.5)[0])


def test_the_trainer_core_is_captured_in_a_cuda_graph(op_class):
    """Was ``test_host_planning_cannot_be_captured``: the binding planned dense rectangles from the lengths on the
    host and refused a capture. The kernels now read the lengths on the device (``hetero_attn/v2``), so the same
    call is recorded and replayed; the rectangle path that still refuses is covered in ``test_varlen_gpu.py``."""
    from isoexec.ops.attention.gqa_sm90_100 import integration
    from isoexec.ops.attention.hetero_attn import corpus

    q, k, v, cu = corpus.packed([64], 8, 2, seed=8)
    want = integration.trainer_core(q, k, v, cu, 64, D ** -0.5)        # warm (builds, allocations)
    graph, box = torch.cuda.CUDAGraph(), {}
    with torch.cuda.graph(graph):
        box["out"] = integration.trainer_core(q, k, v, cu, 64, D ** -0.5)
    box["out"].fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert _eq(box["out"], want)


def test_softmax_scale_must_be_positive(op_class):
    from isoexec.ops.attention.gqa_sm90_100 import integration
    from isoexec.ops.attention.hetero_attn import corpus

    q, k, v, cu = corpus.packed([8], 8, 2, seed=8)
    for bad in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="finite and positive"):
            integration.trainer_core(q, k, v, cu, 8, bad)
