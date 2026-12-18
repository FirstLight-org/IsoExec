"""Context-parallel forward/backward tests using two and four CPU Gloo ranks."""

from __future__ import annotations

import pytest
import torch

from isoexec.ops.collectives.tests._gloo_harness import assert_claim, run_world

WORLD = 2
CU = [0, 8, 20, 24]  # padded lengths 8, 12, 4: multiples of 2*cp
HQ, HK, D = 4, 2, 3


def _placement(cp: int, rank: int, group):
    from isoexec.schema import Axis, Placement

    one = Axis(1, 0, None)
    return Placement(tp=one, ep=one, dp=one, pp=one, etp=one, cp=Axis(cp, rank, group), side="trainer", leaves=8)


def _eager_core(q, k, v, cu_seqlens, max_q, scale):
    """Causal GQA attention per packed sequence, in the input dtype: the CP=1 reference AND the inner core."""
    out = torch.empty((q.shape[0], q.shape[1], v.shape[2]), dtype=q.dtype)
    rep = q.shape[1] // k.shape[1]
    cu = [int(x) for x in cu_seqlens.tolist()]
    for a, b in zip(cu, cu[1:]):
        n = b - a
        mask = torch.ones((n, n), dtype=torch.bool).tril()
        kk, vv = k[a:b].repeat_interleave(rep, dim=1), v[a:b].repeat_interleave(rep, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q[a:b], kk) * scale
        probs = scores.masked_fill(~mask, float("-inf")).softmax(dim=-1)
        out[a:b] = torch.einsum("hqk,khd->qhd", probs, vv)
    return out


def _install_gloo_shims():
    import torch.distributed as dist

    def reduce_scatter_tensor(out, inp, op=None, group=None):
        world, rank = dist.get_world_size(group), dist.get_rank(group)
        total = inp.clone()
        dist.all_reduce(total, op=dist.ReduceOp.SUM, group=group)
        out.copy_(total.view(world, -1, *inp.shape[1:])[rank])

    dist.reduce_scatter_tensor = reduce_scatter_tensor


def _body(rank: int, world: int, out: dict, init_method: str) -> None:
    import torch.distributed as dist

    from isoexec.ops.collectives.cp_gather import build_layout, layout_for, make_cp_attention_core, make_cp_gather
    from isoexec.ops.collectives.cp_layout import local_to_global

    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world)
    _install_gloo_shims()
    group = dist.group.WORLD
    pl = _placement(world, rank, group)
    res: dict = {}
    total = CU[-1]
    cu = torch.tensor(CU, dtype=torch.int32)
    mine = local_to_global(CU, world, rank)
    layout = layout_for(cu, world, rank)
    res["layout_is_cached_per_boundary_tensor"] = layout_for(cu, world, rank) is layout
    res["layout_matches_a_fresh_build"] = bool(torch.equal(layout.mine, build_layout(CU, world, rank, "cpu").mine))

    # (1) gather == the global packed stream
    stream = torch.arange(total * 2, dtype=torch.float32).reshape(total, 2)
    gather = make_cp_gather(pl)
    local = stream[mine].clone().requires_grad_(True)
    res["gather_restores_the_global_stream"] = bool(torch.equal(gather(local, layout).detach(), stream))
    with torch.no_grad():
        res["gather_moves_data_without_autograd"] = bool(torch.equal(gather(stream[mine], layout), stream))

    # (2) adjoint: SUM over ranks of each rank's gradient, this rank's rows (integer-valued: exact)
    coeff = torch.arange(1, total * 2 + 1, dtype=torch.float32).reshape(total, 2)
    (gather(local, layout) * (coeff * float(rank + 1))).sum().backward()
    res["gather_adjoint_is_the_group_sum_of_own_rows"] = bool(torch.equal(local.grad, (coeff * 3.0)[mine]))

    # (3) + (4) the wrapped attention core against the CP=1 call
    gen = torch.Generator().manual_seed(7)
    full = [torch.randn((total, h, D), dtype=torch.float64, generator=gen) for h in (HQ, HK, HK)]
    weight = torch.randn((total, HQ, D), dtype=torch.float64, generator=gen)
    scale = D**-0.5
    ref_in = [t.clone().requires_grad_(True) for t in full]
    ref_out = _eager_core(*ref_in, cu, 12, scale)
    (ref_out * weight).sum().backward()

    core = make_cp_attention_core(_eager_core, pl)

    def step():
        leaves = [t[mine].clone().requires_grad_(True) for t in full]
        o = core(*leaves, cu, 12, scale)
        (o * weight[mine]).sum().backward()
        return o.detach(), [t.grad.clone() for t in leaves]

    o1, g1 = step()
    o2, g2 = step()
    res["kept_rows_are_the_cp1_rows_bitwise"] = bool(torch.equal(o1, ref_out.detach()[mine]))
    res["core_reports_its_layout"] = core.cp_layout == "gather_full_keep_owned"
    res["gradients_match_cp1"] = all(
        torch.allclose(g, r.grad[mine], rtol=0, atol=1e-12) for g, r in zip(g1, ref_in)
    )
    res["gradients_are_repeatable"] = all(torch.equal(a, b) for a, b in zip(g1, g2)) and bool(torch.equal(o1, o2))
    with torch.no_grad():
        res["forward_without_autograd"] = bool(torch.equal(core(*[t[mine] for t in full], cu, 12, scale), o1))

    out[rank] = res
    dist.barrier(group=group)
    dist.destroy_process_group()


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    return run_world(_body, world=WORLD, rendezvous=tmp_path_factory.mktemp("cp-gather") / "store")


CLAIMS = (
    "layout_is_cached_per_boundary_tensor",
    "layout_matches_a_fresh_build",
    "gather_restores_the_global_stream",
    "gather_moves_data_without_autograd",
    "gather_adjoint_is_the_group_sum_of_own_rows",
    "kept_rows_are_the_cp1_rows_bitwise",
    "core_reports_its_layout",
    "gradients_match_cp1",
    "gradients_are_repeatable",
    "forward_without_autograd",
)


@pytest.mark.parametrize("claim", CLAIMS)
def test_context_parallel_wire(results, claim):
    assert_claim(results, claim, WORLD)


WORLD4 = 4
CU4 = [0, 16, 40, 48]  # padded lengths 16, 24, 8: multiples of 2*cp


def _body_cp4(rank: int, world: int, out: dict, init_method: str) -> None:
    """The cp>2 adjoint: an all-to-all, then the owner's sum in ascending source rank. No collective is shimmed."""
    import time

    import torch.distributed as dist

    from isoexec.ops.collectives.cp_gather import layout_for, make_cp_attention_core, make_cp_gather
    from isoexec.ops.collectives.cp_layout import local_to_global

    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world)
    pl = _placement(world, rank, dist.group.WORLD)
    res: dict = {}
    total = CU4[-1]
    cu = torch.tensor(CU4, dtype=torch.int32)
    mine = local_to_global(CU4, world, rank)
    layout = layout_for(cu, world, rank)
    gather = make_cp_gather(pl)

    def fold(parts, order):
        acc = parts[order[0]].clone()
        for s in order[1:]:
            acc = acc + parts[s]
        return acc

    # (1) the exact group sum of this rank's rows (integer-valued: any order gives it)
    coeff = torch.arange(1, total * 2 + 1, dtype=torch.float32).reshape(total, 2)
    local = coeff[mine].clone().requires_grad_(True)
    (gather(local, layout) * (coeff * float(rank + 1))).sum().backward()
    res["adjoint_is_the_group_sum_of_own_rows"] = bool(torch.equal(local.grad, (coeff * 10.0)[mine]))

    # (2) the order: contributions of different size, so a sum in another order rounds differently
    for dtype in (torch.float32, torch.bfloat16):
        name = str(dtype).removeprefix("torch.")
        parts = [(torch.randn((total, 5), generator=torch.Generator().manual_seed(r)) * scale).to(dtype)
                 for r, scale in enumerate((1.0, 30.0, 0.25, 7.0))]
        stream = torch.randn((total, 5), generator=torch.Generator().manual_seed(9)).to(dtype)

        def step(delay: float, stream=stream, parts=parts):
            leaf = stream[mine].clone().requires_grad_(True)
            y = gather(leaf, layout)
            time.sleep(delay)
            y.backward(parts[rank])
            return y.detach(), leaf.grad

        y, grad = step(0.0)
        ascending, descending = (fold(parts, order)[mine] for order in (range(world), range(world)[::-1]))
        res[f"forward_is_the_global_stream_{name}"] = bool(torch.equal(y, stream))
        res[f"adjoint_sums_in_ascending_rank_order_{name}"] = bool(torch.equal(grad, ascending))
        res[f"the_order_is_visible_in_the_bits_{name}"] = not torch.equal(ascending, descending)
        # arrival order must not show: the ranks enter the backward in both orders
        late = [step(0.05 * rank)[1], step(0.05 * (world - 1 - rank))[1]]
        res[f"adjoint_bits_are_repeatable_{name}"] = all(torch.equal(grad, g) for g in late)

    # (3) the wrapped attention core against the CP=1 call
    gen = torch.Generator().manual_seed(7)
    full = [torch.randn((total, h, D), dtype=torch.float64, generator=gen) for h in (HQ, HK, HK)]
    weight = torch.randn((total, HQ, D), dtype=torch.float64, generator=gen)
    ref_in = [t.clone().requires_grad_(True) for t in full]
    ref_out = _eager_core(*ref_in, cu, 24, D**-0.5)
    (ref_out * weight).sum().backward()
    leaves = [t[mine].clone().requires_grad_(True) for t in full]
    o = make_cp_attention_core(_eager_core, pl)(*leaves, cu, 24, D**-0.5)
    (o * weight[mine]).sum().backward()
    res["kept_rows_are_the_cp1_rows_bitwise"] = bool(torch.equal(o.detach(), ref_out.detach()[mine]))
    res["gradients_match_cp1"] = all(
        torch.allclose(t.grad, r.grad[mine], rtol=0, atol=1e-12) for t, r in zip(leaves, ref_in))

    out[rank] = res
    dist.barrier()
    dist.destroy_process_group()


@pytest.fixture(scope="module")
def results_cp4(tmp_path_factory):
    return run_world(_body_cp4, world=WORLD4, rendezvous=tmp_path_factory.mktemp("cp-gather-cp4") / "store")


@pytest.mark.parametrize("claim", (
    "adjoint_is_the_group_sum_of_own_rows",
    *(f"{claim}_{dtype}" for dtype in ("float32", "bfloat16") for claim in (
        "forward_is_the_global_stream", "adjoint_sums_in_ascending_rank_order", "the_order_is_visible_in_the_bits",
        "adjoint_bits_are_repeatable")),
    "kept_rows_are_the_cp1_rows_bitwise",
    "gradients_match_cp1",
))
def test_context_parallel_wire_at_cp4(results_cp4, claim):
    assert_claim(results_cp4, claim, WORLD4)


def test_cp1_and_a_missing_group_refuse_before_any_collective():
    from isoexec.ops.collectives.cp_gather import CpGatherError, make_cp_attention_core, make_cp_gather
    from isoexec.schema import Axis, Placement

    one = Axis(1, 0, None)

    def placement(cp):
        p = object.__new__(Placement)  # bypass Placement's own admission: this is the wire's refusal
        for name, value in dict(tp=one, ep=one, dp=one, pp=one, etp=one, cp=cp, side="trainer", leaves=8,
                                leaf_dtype="bf16", host_groups=None, sp=False).items():
            object.__setattr__(p, name, value)
        return p

    assert callable(make_cp_gather(placement(Axis(4, 0, object()))))  # cp>2: fixed-order adjoint
    with pytest.raises(CpGatherError, match="needs cp >= 2"):
        make_cp_gather(placement(one))
    with pytest.raises(CpGatherError, match="no process group"):
        make_cp_attention_core(lambda *a: None, placement(Axis(2, 0, None)))
