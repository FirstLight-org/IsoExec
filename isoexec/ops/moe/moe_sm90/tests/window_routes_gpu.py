"""GPU regression for the windowed route plan (csrc/window_routes.cuh), the SUB=2 compact-root FC2 and
the in-place single-leaf node: each against the path it replaced, bitwise."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                                reason="SM90 only")


def _old_plan(ids, probs, E):
    from isoexec.ops.moe.moe_sm90 import ops
    from isoexec.ops.moe.moe_sm90.moe_fused_permute import compact_route_positions_topk_reference as ref

    s, re, counts, p = ref(ids, probs, E)
    return s, re, counts, p, ops.make_plan_from_counts(counts, int(ids.numel()))


@pytest.mark.parametrize("T,K,E", [(1, 8, 256), (7, 8, 256), (64, 8, 256), (513, 8, 256), (4096, 8, 256),
                                   (10240, 8, 256), (40960, 1, 32), (300, 4, 512)])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
def test_window_plan_equals_compact_plan(T, K, E, ids_dtype):
    from isoexec.ops.moe.moe_sm90 import ops

    torch.manual_seed(T + K)
    ids = torch.rand(T, E, device="cuda").topk(K, dim=1).indices.to(ids_dtype)
    probs = torch.rand(T, K, device="cuda")
    probs[0, 0] = -0.0
    s0, re0, c0, p0, plan0 = _old_plan(ids.int(), probs, E)
    s1, p1, plan1, re1, c1 = ops.window_route_plan(ids, probs, E, route_expert=True)
    assert torch.equal(s0, s1) and torch.equal(re0, re1) and torch.equal(c0, c1)
    assert torch.equal(p0.view(torch.int32), p1.view(torch.int32))
    assert int(plan0.total.item()) == int(plan1.total.item())
    n = int(plan0.total.item())
    assert torch.equal(plan0.tiles[:n], plan1.tiles[:n]) and torch.equal(plan0.offsets, plan1.offsets)
    # Mutation: moving one route to an expert the token did not pick is seen by the comparison.
    if T > 1:
        free = next(e for e in range(E) if not (ids[0] == e).any())
        ids2 = ids.clone()
        ids2[0, 0] = free
        assert not torch.equal(ops.window_route_plan(ids2, probs, E)[0], s1)


@pytest.mark.parametrize("T", [64, 512, 2048, 10240])
def test_compact_root_fc2_sub2_equals_fp32_root(T):
    from isoexec.ops.moe.moe_sm90 import ops

    torch.manual_seed(T)
    E = 256
    ids = torch.rand(T, E, device="cuda").topk(8, dim=1).indices.int()
    s, _, plan = ops.window_route_plan(ids, torch.rand(T, 8, device="cuda"), E)
    h = (torch.randn(T * 8, 64, device="cuda") * 2).bfloat16()
    down = (torch.randn(E, 2048, 64, device="cuda") * 0.05).bfloat16()
    root = ops.fc2_compact_root(h, down, plan)
    ref = ops.fc2(h, down, plan, leaves=1)
    assert torch.equal(root.view(torch.int16), ref.bfloat16().view(torch.int16))


@pytest.mark.parametrize("M", [1, 77, 512, 10240])
def test_single_fp32_leaf_node_in_place(M):
    from isoexec.ops.mm.mm_sm90 import ops as sm90

    torch.manual_seed(M)
    x = torch.randn(M, 64, device="cuda").bfloat16()
    w = torch.randn(2048, 64, device="cuda").bfloat16()
    got = torch.empty(M, 2048, device="cuda")
    sm90.leaf_node(x, w, 64, got, leaf_dtype=torch.float32, config="split:co_128x128_f32")
    ws = torch.empty(M * 2048, device="cuda")
    sm90._launch(sm90.config_ids()["co_128x128_f32"], x, w, ws, M, 2048, 64, 1, M * 2048, 0, False)
    ref = torch.empty(M, 2048, device="cuda")
    sm90.extension().combine(ws, ref, 1, M * 2048, M * 2048)
    assert torch.equal(got.view(torch.int32), ref.view(torch.int32))
