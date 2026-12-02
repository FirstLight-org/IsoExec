"""Bitwise invariances of ``mm_sm90_100`` on one Hopper device, and its IsoExec wiring: the process-wide ``mm``
provider (engine and trainer entry points), the row-parallel pik path, the 27B shapes.

GPU-only (skips without an sm90 device). ``-s`` prints the counts.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="mm_sm90_100 runs on sm90 (Hopper) devices only",
)

OP_CLASS = "sm90_100"


def _side():
    from isoexec.ops.mm.hetero_gemm import binding

    return binding.side("sm90")


def _rand(shape, seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=g) * scale).to(torch.bfloat16).cuda()


def _eq(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.contiguous().view(torch.int16 if a.dtype == torch.bfloat16 else torch.int32),
                                                                     b.contiguous().view(torch.int16 if b.dtype == torch.bfloat16 else torch.int32))


@pytest.fixture
def op_class(monkeypatch):
    """The class requested for this test, and the provider removed again afterwards."""
    from isoexec.ops import _dispatch, _op_class, _resolve
    from isoexec.ops.mm import trainer
    from isoexec.ops.mm.hetero_gemm import provider

    monkeypatch.setenv("ISOEXEC_OP_CLASS", OP_CLASS)
    monkeypatch.delenv("ISOEXEC_OP_CLASS_INCOMPLETE", raising=False)
    monkeypatch.delenv("ISOEXEC_PIK_LEAF_DTYPE", raising=False)
    _dispatch._assert_proven.cache_clear()
    _resolve._registry.cache_clear()
    _op_class._reset_for_tests()
    recorded = list(trainer._RECORDED)
    yield monkeypatch
    provider.uninstall_for_tests()
    trainer._RECORDED[:] = recorded
    _dispatch._assert_proven.cache_clear()
    _resolve._registry.cache_clear()
    _op_class._reset_for_tests()


def test_invariance_matrix():
    from isoexec.ops.mm.hetero_gemm import battery

    out = battery.invariance(_side())
    print(f"\n[mm_sm90_100] INVARIANCE: {out}")
    assert out["checks"] > 500


def test_27b_shapes_and_tp_degrees():
    from isoexec.ops.mm.hetero_gemm import battery

    out = battery.scenarios(_side())
    print(f"\n[mm_sm90_100] 27B SCENARIOS: {out}")
    assert out["records"] == 26


def test_provider_serves_engine_and_trainer_entry_points(op_class):
    """One provider on ``matmul_persistent``: the engine's call, the trainer's bound ``mm`` and the resolved op
    give the kernel's bits; the backward is the arch family's and is close to an fp32 reference."""
    from isoexec.ops import _resolve
    from isoexec.ops.mm import hetero_recipe as recipe
    from isoexec.ops.mm import mm_batch_invariant as V
    from isoexec.ops.mm.hetero_gemm import provider
    from isoexec.ops.mm.segtree import install_mm_segtree
    from isoexec.ops.mm.trainer import mm_impl_id, mm_trainer

    side = _side()
    assert install_mm_segtree() is True and provider.installed()         # what both runtimes call
    assert mm_impl_id() == recipe.IMPL_ID
    bound = _resolve.resolve("mm", site="test.mm")
    assert (bound.impl, bound.version, bound.provider) == (recipe.IMPL_ID, recipe.VERSION, "ops.mm.mm_sm90_100")
    assert bound.inputs["recipe_digest"] == recipe.digest()
    for M, N, K in ((1, 1024, 5120), (64, 14336, 5120), (300, 1030, 5120), (5, 16, 40)):
        x, w = _rand((M, K), M + N), _rand((N, K), N + K, K ** -0.5)
        want = side.reference(x, w, torch.bfloat16, segments=1)
        assert _eq(V.matmul_persistent(x, w.t()), want)                    # engine entry (and aten::mm scope)
        assert _eq(mm_trainer(x, w), want)                                  # trainer, no grad
        assert _eq(bound.fn(x, w), want)                                    # the resolved op
        xg, wg = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
        y = mm_trainer(xg, wg)
        assert _eq(y.detach(), want)                                        # trainer, autograd forward
        dy = _rand((M, N), 3)
        y.backward(dy)
        ref_dx = dy.float() @ w.float()
        ref_dw = dy.float().t() @ x.float()
        assert torch.allclose(xg.grad.float(), ref_dx, rtol=2e-2, atol=2e-2 * ref_dx.abs().max().item())
        assert torch.allclose(wg.grad.float(), ref_dw, rtol=2e-2, atol=2e-2 * ref_dw.abs().max().item())
    assert provider.stats()["served"] >= 16 and provider.stats()["declined"] == 0


def test_provider_refuses_what_the_recipe_does_not_express(op_class, capsys):
    from isoexec.ops.mm import mm_batch_invariant as V
    from isoexec.ops.mm.hetero_gemm import provider

    provider.install(OP_CLASS)
    x, w = _rand((4, 64), 1), _rand((32, 64), 2)
    cases = {
        "bias": lambda: V.matmul_persistent(x, w.t(), bias=_rand((32,), 3)),
        "fp32": lambda: V.matmul_persistent(x.float(), w.float().t()),
        "K % 8": lambda: V.matmul_persistent(_rand((4, 60), 4), _rand((32, 60), 5).t()),
    }
    for name, call in cases.items():
        with pytest.raises(provider.HeteroGemmRefusal, match="does not express"):
            call()
    assert provider.stats() == {"served": 0, "declined": 0}
    # development switch: falls through, logged once per reason, counted
    op_class.setenv("ISOEXEC_OP_CLASS_INCOMPLETE", "1")
    for call in list(cases.values()) * 2:
        call()
    out = capsys.readouterr().out
    assert out.count("INCOMPLETE FAMILY: mm with") == 3
    assert provider.stats()["declined"] == 6


def test_an_arch_family_provider_cannot_sit_under_the_class(op_class):
    from isoexec.ops.mm import mm_batch_invariant as V
    from isoexec.ops.mm.hetero_gemm import provider

    below = V.matmul_persistent

    def fake(a, b, bias=None):
        return below(a, b, bias=bias)

    fake._isoexec_sm90_segtree = True
    op_class.setattr(V, "matmul_persistent", fake)
    with pytest.raises(RuntimeError, match="arch-family mm provider is already installed"):
        provider.install(OP_CLASS)


def test_row_parallel_runs_the_recipe_tree_through_pik(op_class):
    """pik under the class: every rank's partial is the class kernel's FP32 subtree root (schedule ``hetero``),
    TP 1 rounds once in the kernel, and pik's own reduce kernel over the rank nodes gives the one-device bits."""
    from isoexec.ops.collectives import pik_tp_invariant as tp_inv
    from isoexec.ops.collectives.pik_bootstrap import ensure_pik
    from isoexec.ops.mm.hetero_gemm import corpus

    ensure_pik()
    from isoexec.ops.collectives.pik import gemm as pik_gemm
    from isoexec.ops.collectives.pik import owner
    from isoexec.ops.collectives.pik.linear import row_parallel_linear
    from isoexec.ops.collectives.pik.plan import ReductionPlan

    side = _side()
    plan = ReductionPlan(num_leaves=tp_inv._num_leaves(), leaf_dtype=tp_inv._leaf_dtype())
    assert plan.num_leaves == 8 and plan.leaf_dtype == torch.float32
    checks = 0
    for N, K in ((5120, 6144), (640, 17408)):
        for M in (1, 16, 64, 300):
            x, w = _rand((M, K), M + K), _rand((N, K), N + K, K ** -0.5)
            want = side.reference(x, w, torch.bfloat16, segments=8)
            assert pik_gemm._pick_schedule(x, w, torch.empty((M, N), dtype=torch.bfloat16, device="cuda"), K // 8, 8,
                                           torch.float32) == pik_gemm.HETERO_SCHED
            assert _eq(row_parallel_linear(x, w, plan=plan, tp_size=1), want)
            for tp in (2, 4, 8):
                shard = K // tp
                nodes = [pik_gemm.ti_gemm(x[:, r * shard:(r + 1) * shard].contiguous(),
                                          w[:, r * shard:(r + 1) * shard].contiguous(), plan=plan, tp_size=tp, tp_rank=r,
                                          k_full=K) for r in range(tp)]
                mine = corpus.rank_nodes(side, x, w, tp)
                assert all(n.dtype == torch.float32 and _eq(n, m) for n, m in zip(nodes, mine))
                assert _eq(corpus.combine(nodes).to(torch.bfloat16), want)
                root = owner.reduce_local([n.reshape(1, -1).contiguous() for n in nodes], torch.bfloat16)
                assert _eq(root.view(M, N), want), (N, K, M, tp)
                checks += 1
    with pytest.raises(ValueError, match="not the heterogeneous GEMM recipe's row-parallel tree"):
        pik_gemm.ti_gemm(_rand((4, 6144), 1), _rand((8, 6144), 2), plan=ReductionPlan(num_leaves=8, leaf_dtype=torch.bfloat16))
    print(f"\n[mm_sm90_100] PIK ROW-PARALLEL: {checks} (shape, M, tp) cases through pik ti_gemm + owner.reduce_local")


def test_s1_bits_equal_the_arch_family_segtree_gemm():
    """Not a requirement of the class, a fact worth knowing: at S = 1 the class kernel and ``mm_sm90`` (also one
    ascending FP32 K16 wgmma chain, one rounding) are the same numerical program on Hopper."""
    from isoexec.ops.mm.mm_sm90 import ops as native

    side, same, total = _side(), 0, 0
    for M, N, K in ((1, 1024, 5120), (64, 14336, 5120), (300, 16480, 5120), (1024, 17408, 5120), (33, 1030, 5128)):
        x, w = _rand((M, K), M + N), _rand((N, K), N + K, K ** -0.5)
        if not native.supported_shape(x, w.t()):
            continue
        total += 1
        same += int(_eq(side.mm(x, w.t()), native.mm_sm90(x, w.t())))
    print(f"\n[mm_sm90_100] S=1 vs mm_sm90: {same}/{total} shapes bit-equal")
    assert total >= 4 and same == total
