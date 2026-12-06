"""Grouped BF16 expert GEMMs on SM100. Run the small smoke process before the bitwise oracle."""
from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from isoexec.models.glm5_3_flash import graphs, grouped_bf16, seams
from isoexec.models.glm5_3_flash.bf16 import Bf16CheckpointProjections
from isoexec.ops.moe.moe_sm100 import ops
from isoexec.ops.moe.moe_sm100.grouped_linear import ExpertLinear

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
                                reason="requires a Blackwell SM100 device")


def call(fn, *args, **kwargs):
    result = fn(*args, **kwargs)
    torch.cuda.synchronize()
    return result


@torch.inference_mode()
def test_smoke():
    x = torch.ones((1, 256), device="cuda", dtype=torch.bfloat16)
    weight = torch.ones((128, 256), device="cuda", dtype=torch.bfloat16)
    rows = call(ops.route, torch.zeros((1, 1), device="cuda", dtype=torch.int32), 1)
    projection = call(ExpertLinear.bind, (weight, weight), paired=True, target_batch=128)
    for leaves in (1, 2, 4):
        # Exercise each compiled epilogue with one short, exactly representable input.
        out = x.new_empty((1, 256))
        call(ops.extension().segmented_linear, x, projection.maps, rows.grouped.tiles, rows.grouped.total,
             out, leaves, 128)
        assert (out == 256).all().item()


@torch.inference_mode()
def test_sparse_token_tiles_smoke(monkeypatch):
    x = torch.ones((3, 256), device="cuda", dtype=torch.bfloat16)
    rows = call(ops.route, torch.tensor([[1], [0], [1]], device="cuda", dtype=torch.int32), 2)
    # The grouped row order is ids 0,1,1. Distinct halves/expert values expose a wrong descriptor index.
    weights = [torch.full((256, 256), scalar, device="cuda", dtype=torch.bfloat16) for scalar in (1./128, -1./64, -1./128, 1./64)]
    want = torch.tensor([[2., -4.], [-2., 4.], [-2., 4.]], device="cuda",
                        dtype=torch.bfloat16).repeat_interleave(256, dim=-1)
    for tile in (16, 32, 64):
        monkeypatch.setenv("ISOEXEC_GROUPED_BF16_TOKEN_TILE", str(tile))
        projection = call(ExpertLinear.bind, weights, paired=True, target_batch=128)
        for leaves in (1, 2, 4):
            projection.leaves = leaves
            out = call(projection, x, rows.grouped)
            assert torch.equal(out.view(torch.int16), want.view(torch.int16))
            activated = call(projection.forward, x, rows.grouped, clamped_swiglu=True)
            reference = call(seams.Bf16MasterProjections._swiglu, *want.chunk(2, dim=1))
            assert torch.equal(activated.view(torch.int16), reference.view(torch.int16))


@torch.inference_mode()
def test_row_kernels_smoke():
    from isoexec.ops.moe.shared.clamped_rows import fold_expert_roots, fold_returned_roots, swiglu, swiglu_parts

    x = torch.linspace(-18, 19, 256, device="cuda").bfloat16()[None, :]
    got = call(swiglu, x)
    want = call(seams.Bf16MasterProjections._swiglu, *x.chunk(2, dim=1))
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    g, u = x.chunk(2, 1)
    got = call(swiglu_parts, g.clone(), u.clone())
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    roots = x.view(4, 64)
    rows = torch.tensor([[2, 1, 3]], device=x.device, dtype=torch.int32)
    weights = torch.tensor([[0.7131, 1.132]], device=x.device, dtype=torch.float32)
    got = call(fold_expert_roots, roots, rows, weights, 64)
    want = ((0. + roots[2].float() * weights[0, 0]) + roots[1].float() * weights[0, 1] + roots[3].float()).bfloat16()
    assert torch.equal(got[0].view(torch.int16), want.view(torch.int16))
    returned = roots[[2, 1]].float().unsqueeze(0)
    got = call(fold_returned_roots, returned, weights, roots[3:])
    assert torch.equal(got[0].view(torch.int16), want.view(torch.int16))


@pytest.fixture(scope="module")
def experts():
    torch.manual_seed(415)
    released = os.environ.get("ISOEXEC_GLM53_BF16_CHECKPOINT")
    if released:
        from isoexec.models.glm5_3_flash.layers import Checkpoint
        source = Checkpoint(released, device="cuda")
        prefix = "model.language_model.layers.3.mlp"
        return [source.mlp(f"{prefix}.experts.{i}") for i in range(4)] + [source.mlp(f"{prefix}.shared_experts")]
    def tensor(n, k):
        return (torch.randn((n, k), device="cuda") / (k ** 0.5)).bfloat16()
    hidden, width = 4096, 2048
    return [seams.MlpWeights(*(seams.ProjWeight(tensor(n, k), name=f"mlp.experts.{i}.{name}_proj")
               for name, n, k in (("gate", width, hidden), ("up", width, hidden), ("down", hidden, width))))
            for i in range(5)]



@pytest.fixture(scope="module")
def full_bank(experts):
    device = torch.device("cuda")
    if released := os.environ.get("ISOEXEC_GLM53_BF16_CHECKPOINT"):
        from isoexec.models.glm5_3_flash.layers import Checkpoint

        source = Checkpoint(released, device=device)
        prefix = "model.language_model.layers.3.mlp"
        routed = [*experts[:-1], *(source.mlp(f"{prefix}.experts.{i}") for i in range(4, 288))]
        return seams.MoeWeights(source.get(f"{prefix}.gate.weight"), source.get(f"{prefix}.gate.e_score_correction_bias"),
                                [*routed, experts[-1]], 8)
    router = torch.randn((288, 4096), device=device).bfloat16()
    return seams.MoeWeights(router, torch.zeros(288, device=device),
                            [experts[i % 4] for i in range(288)] + [experts[-1]], 8)


@pytest.mark.parametrize("rows", [1, 8, 32, 127, 256])
@pytest.mark.parametrize("target_batch", [None, 128])
@torch.inference_mode()
def test_owner_and_local_moe(rows, target_batch, full_bank):
    torch.manual_seed(332 + rows)
    device = torch.device("cuda")
    hidden = full_bank.router.shape[1]
    x = (torch.randn((rows, hidden), device=device) * 0.5).bfloat16()
    # Skip a routed expert and leave the common expert for the shared contribution.
    lids = (torch.arange(rows, device=device, dtype=torch.int32) % 3).roll(1)
    w = full_bank
    ref = Bf16CheckpointProjections(None, 8, target_batch)
    ref.grouped = False
    actual = call(grouped_bf16.owner_roots, x, lids, w, target_batch)
    want = call(ref._owned_roots, x, lids, w)
    assert torch.equal(actual.view(torch.int32), want.view(torch.int32))
    got = call(grouped_bf16.local_moe, x, w, target_batch)
    expected = call(ref._moe, x, w)
    assert torch.equal(got.view(torch.int16), expected.view(torch.int16))


@torch.inference_mode()
def test_pointer_refresh(experts):
    w = seams.MoeWeights(torch.zeros((4, 4096), device="cuda", dtype=torch.bfloat16),
                         torch.zeros(4, device="cuda"), experts, 2)
    x = torch.full((1, 4096), 0.5, device="cuda", dtype=torch.bfloat16)
    lids = torch.zeros(1, device="cuda", dtype=torch.int32)
    ref = Bf16CheckpointProjections(None, 8, 128)
    original = w.experts[0].down.master
    try:
        call(grouped_bf16.owner_roots, x, lids, w, 128)
        w.experts[0].down.master = torch.zeros_like(original)
        ref.refresh([w])
        result = call(grouped_bf16.owner_roots, x, lids, w, 128)
        assert torch.count_nonzero(result).item() == 0
    finally:
        w.experts[0].down.master = original

@pytest.mark.parametrize("target_batch", [None, 128])
def test_owner_backward(experts, target_batch):
    # Only active experts should receive parameter gradients. Exercise a vacant expert between the two
    # active ones and unsorted incoming route ids. Gradients go to the named BF16 holders themselves.
    from isoexec.models.deepseek_v4_1_flash.providers import install_projection_gemm

    install_projection_gemm()
    torch.manual_seed(913)
    device = torch.device("cuda")
    trainable = [seams.MlpWeights(*(seams.ProjWeight(p.master.detach().requires_grad_(), name=p.name)
                                  for p in (e.gate, e.up, e.down))) for e in experts]
    ws = [p.master for e in trainable for p in (e.gate, e.up, e.down)]
    w = seams.MoeWeights(torch.zeros((4, 4096), device=device, dtype=torch.bfloat16),
                         torch.zeros(4, device=device), trainable, 2)
    x = torch.randn((8, 4096), device=device, dtype=torch.bfloat16).requires_grad_()
    lids = torch.tensor([0, 2, 0, 0, 2, 2, 2, 0], device=device, dtype=torch.int32)
    dy = torch.randn_like(x, dtype=torch.float32) * 0.3
    ref = Bf16CheckpointProjections(None, 8, target_batch)
    ref.grouped = False
    y = call(ref._owned_roots, x, lids, w)
    expected = call(torch.autograd.grad, y, (x, *ws), dy, allow_unused=True)
    out = call(grouped_bf16.owner_roots, x, lids, w, target_batch)
    got = call(torch.autograd.grad, out, (x, *ws), dy, allow_unused=True)
    for actual, want in zip(got, expected):
        if want is None:
            assert actual is None
        else:
            assert torch.equal(actual.view(torch.int16), want.view(torch.int16))


@torch.inference_mode()
def test_replay_updates_routing_and_expert_storage(full_bank):
    torch.manual_seed(469)
    x = torch.randn((8, 4096), device="cuda", dtype=torch.bfloat16)
    iso = Bf16CheckpointProjections(None, 8, 128)
    iso.grouped = True
    ref = Bf16CheckpointProjections(None, 8, 128)
    ref.grouped = False
    w = full_bank
    call(iso.moe, x, w)
    with graphs.capture() as chain:
        y = iso.moe(x, w)
    assert chain.breaks == 0 and chain.segments == 1
    original = w.experts[-1].down.master
    try:
        x.copy_(torch.randn_like(x))
        call(chain.replay)
        before = y.clone()
        assert torch.equal(y.view(torch.int16), call(ref.moe, x, w).view(torch.int16))
        w.experts[-1].down.master = torch.zeros_like(original)
        call(iso.refresh, [w])
        call(chain.replay)
        assert not torch.equal(before, y)
        assert torch.equal(y.view(torch.int16), call(ref.moe, x, w).view(torch.int16))
    finally:
        w.experts[-1].down.master = original
        call(iso.refresh, [w])


@torch.inference_mode()
def test_default_serving_dispatch(full_bank, monkeypatch):
    """Use official settings, replay sparse and dense graphs after routing and weight changes."""
    from isoexec.models.glm5_3_flash import config

    monkeypatch.delenv("ISOEXEC_GLM53_GROUPED_BF16", raising=False)
    monkeypatch.delenv("ISOEXEC_GROUPED_BF16_TOKEN_TILE", raising=False)
    deployment = config.Deployment.load(Path(config.__file__).parent / "deploy/node4x8_gsm8k_bf16.json")
    iso = seams.projections(deployment, geom=SimpleNamespace(checkpoint_fp8=False))
    ref = Bf16CheckpointProjections(None, 8, 128)
    ref.grouped = False
    w = replace(full_bank, cache={})
    graphs_by_tokens = {}
    for tokens, tile in ((128, 32), (256, 32), (512, 64), (1024, 128), (4096, 128)):
        x = torch.randn((tokens, 4096), device="cuda", dtype=torch.bfloat16)
        assert iso._grouped_for(x, w)
        assert not iso._grouped_for(x[:, :2048], w)
        call(iso.moe, x, w)
        gu, down = grouped_bf16._weights(w, 128, routes=tokens * (w.top_k + 1))
        assert (gu.token_tile, down.token_tile, gu.leaves, down.leaves) == (tile, tile, 2, 1)
        with graphs.capture() as graph:
            y = iso.moe(x, w)
        assert graph.breaks == 0 and graph.segments == 1
        graphs_by_tokens[tokens] = (x, y, graph)
    assert len(w.cache["grouped_bf16"]) == 3
    original = w.experts[-1].down.master
    try:
        for update in (False, True):
            if update:
                w.experts[-1].down.master = torch.zeros_like(original)
                call(iso.refresh, [w])
            for tokens in (1024, 128, 4096, 256, 512):
                x, y, graph = graphs_by_tokens[tokens]
                x.copy_(torch.randn_like(x))
                call(graph.replay)
                assert torch.equal(y.view(torch.int16), call(ref.moe, x, w).view(torch.int16))
    finally:
        w.experts[-1].down.master = original
        call(iso.refresh, [w])


@torch.inference_mode()
def test_shared_rows_extreme_finite():
    from isoexec.ops.moe.shared.clamped_rows import fold_expert_roots, fold_returned_roots, swiglu_parts

    # Adjacent BF16 bit patterns around signed zero, the normal boundary, clamp points and saturation.
    # Int32 -> int16 deliberately preserves all 16 raw bits, including the sign of zero.
    words = (0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x807f, 0x0080, 0x8080,
             0x411f, 0x4120, 0x4121, 0xc11f, 0xc120, 0xc121, 0xc2b0, 0xc2c8)
    edge = torch.tensor(words, device="cuda", dtype=torch.int32).short().view(torch.bfloat16)
    gate = edge.repeat_interleave(edge.numel())[None]
    up = edge.repeat(edge.numel())[None]
    for dtype in (torch.bfloat16, torch.float32):
        g, u = gate.to(dtype), up.to(dtype)
        got = call(swiglu_parts, g, u)
        want = call(seams.Bf16MasterProjections._swiglu, g, u).bfloat16()
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))

        roots = torch.stack([edge.roll(i) for i in range(9)]).to(dtype)
        weights = torch.tensor([[1., -1., 0.25, 0., -0., 2.**-130, -2.**-129, 0.5]],
                               dtype=torch.float32, device="cuda")
        slots = torch.arange(9, device="cuda", dtype=torch.int32)[None]
        folded = call(fold_expert_roots, roots, slots, weights, edge.numel())
        expected = torch.zeros_like(roots[:1], dtype=torch.float32)
        for slot in range(8):
            expected = expected + roots[slot].float() * weights[:, slot:slot+1]
        expected = (expected + roots[8].float()).bfloat16()
        assert torch.equal(folded.view(torch.int16), expected.view(torch.int16))
        home = call(fold_returned_roots, roots[:8].float()[None], weights, roots[8:].bfloat16())
        assert torch.equal(home.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("leaves", [1, 2])
def test_grouped_wgrad_padded_and_unused(experts, leaves):
    """The K-grouped weight-gradient program is the same ordinary BF16 gradient at every active named tensor."""
    from isoexec.models.deepseek_v4_1_flash.providers import install_projection_gemm
    from isoexec.ops.moe.moe_sm100.grouped_wgrad import weight_grads

    install_projection_gemm()
    torch.manual_seed(718)
    rows = torch.randn((273, 4096), dtype=torch.bfloat16, device="cuda")
    dy = torch.randn((273, 4096), dtype=torch.bfloat16, device="cuda")
    # Cross the 128-row tile boundary, skip one active field and all weights of another active expert.
    bounds, needs = [0, 5, 5, 134, 136, 273], [True, True, True, True, True, False, False, False, True, True]
    actual = call(weight_grads, rows, dy, bounds, 2, 2048, needs, [None] * 10)
    for i, got in enumerate(actual):
        expert, field = divmod(i, 2)
        lo, hi = bounds[expert:expert+2]
        if not needs[i] or lo == hi:
            assert got is None
            continue
        d = dy[lo:hi, field * 2048:(field+1) * 2048].contiguous()
        if leaves == 1:
            want = torch.mm(d.t(), rows[lo:hi])
        else:
            want = torch.ops.aten.mm.out(d.t(), rows[lo:hi], out=torch.empty_like(got))
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@pytest.mark.parametrize("tma", [False, True])
@torch.no_grad()
def test_grouped_grad_smoke(tma):
    from isoexec.ops.moe.moe_sm100.grouped_dgrad import input_grad
    from isoexec.ops.moe.moe_sm100.grouped_wgrad import weight_grads

    x = torch.ones((3, 256), device="cuda", dtype=torch.bfloat16)
    dy = torch.ones((3, 256), device="cuda", dtype=torch.bfloat16)
    bounds = [0, 1, 1, 3]
    ws = [torch.full((128, 256), v, device="cuda", dtype=torch.bfloat16) for v in (1., 2., 4., 8., -2., 3.)]
    offsets = torch.tensor(bounds, device="cuda", dtype=torch.int32)
    plan = call(ops.make_plan, offsets, x.size(0))
    dx = call(input_grad, dy, ws, bounds, 2, 128, offsets=offsets, use_tma=tma)
    expected = torch.tensor((384., 128., 128.), device="cuda", dtype=torch.bfloat16)
    assert torch.equal(dx, expected[:, None].expand_as(dx))
    grads = call(weight_grads, x, dy, bounds, 2, 128, (True,) * 6, (None,) * 6, offsets=offsets, route_tiles=plan.tiles)
    assert grads[2] is grads[3] is None
    for i, n in ((0, 1), (1, 1), (4, 2), (5, 2)):
        assert (grads[i] == n).all().item()


@pytest.mark.parametrize("profile,target_batch", [
    ("small", 128), ("production", 128), ("dominant", 128), ("dominant_large", 128), ("dominant_large", 211),
    ("production", 37), ("production", 211), ("dominant", 79), ("dominant", 271),
], ids=["small", "production", "dominant", "large-g2", "large-g1", "production-g2", "production-g1", "dominant-g2", "dominant-g1"])
def test_owner_weight_update(experts, profile, target_batch, monkeypatch):
    """Compare three optimizer iterations on reused owner descriptors, including a storage replacement."""
    from isoexec.models.deepseek_v4_1_flash.providers import install_projection_gemm

    from isoexec.schema import Axis, Placement
    if profile != "small":
        for key in ("ISOEXEC_GLM53_GROUPED_BF16", "ISOEXEC_GROUPED_BF16_TOKEN_TILE",
                    "ISOEXEC_GROUPED_BF16_DGRAD", "ISOEXEC_GROUPED_BF16_WGRAD"):
            monkeypatch.delenv(key, raising=False)
    one = Axis(1, 0)
    binding = Bf16CheckpointProjections(Placement(one, one, one, one, one, one, "trainer", 8, "fp32"), 8, target_batch)
    install_projection_gemm()
    torch.manual_seed(980)
    trainable = [seams.MlpWeights(*(seams.ProjWeight(p.master.detach().clone().requires_grad_(), name=p.name)
                                  for p in (e.gate, e.up, e.down))) for e in experts]
    w = seams.MoeWeights(torch.zeros((4, 4096), device="cuda", dtype=torch.bfloat16),
                         torch.zeros(4, device="cuda"), trainable, 2)
    ref = Bf16CheckpointProjections(None, 8, target_batch)
    ref.grouped = False
    repeats = {"small": 1, "production": 24, "dominant": 192, "dominant_large": 384}[profile]
    if target_batch != 128:
        repeats += 3
    from isoexec.ops.moe.moe_sm100 import grouped_dgrad
    tma_calls = []
    tma_kernel = grouped_dgrad._tma

    def record_tma(*args):
        tma_calls.append(True)
        return tma_kernel(*args)

    monkeypatch.setattr(grouped_dgrad, "_tma", record_tma)
    selected = []
    project = grouped_bf16.scheduled_training_roots

    def record(*args):
        result = project(*args)
        selected.append(result is not None)
        return result

    monkeypatch.setattr(grouped_bf16, "scheduled_training_roots", record)
    x = torch.randn((6 * repeats, 4096), device="cuda", dtype=torch.bfloat16).requires_grad_()
    dy = torch.randn_like(x, dtype=torch.float32) * .5
    routes = ((0, 2, 0, 0, 2, 2), (1, 3, 1, 3, 0, 3), (0, 2, 0, 0, 2, 2))
    if profile.startswith("dominant"):
        routes = ((0, 2, 0, 0, 0, 0), (3, 3, 3, 1, 3, 3), (0, 2, 0, 0, 0, 0))
    from isoexec.models.glm5_3_flash.bf16_training import owner_view
    prior_maps = ()
    for step, route in enumerate(routes):
        # Each train_moe receives new aliases from _Home, including overlapping pipeline microbatches.
        aliases = [seams.MlpWeights(*(replace(p, master=p.master.view_as(p.master))
                                    for p in (e.gate, e.up, e.down))) for e in trainable]
        current = owner_view(w, aliases)
        ids = torch.tensor(route, device="cuda", dtype=torch.int32).repeat(repeats)
        weights = [p.master for e in trainable for p in (e.gate, e.up, e.down)]
        want = call(ref._owned_roots, x, ids, w)
        expected = call(torch.autograd.grad, want, (x, *weights), dy, allow_unused=True)
        if profile != "small":
            assert binding._grouped_for(x, w)
            got = call(binding._owned_roots, x, ids, current)
        else:
            got = call(grouped_bf16.owner_roots, x, ids, current, 128)
        maps = tuple(current.cache["training_projection_maps"].values())
        assert len(maps) == 2
        if step == 1:
            assert all(old is new for old, new in zip(prior_maps, maps, strict=True))
        if step == 2:
            assert not any(old is new for old, new in zip(prior_maps, maps, strict=True))
        prior_maps = maps
        grads = call(torch.autograd.grad, got, (x, *weights), dy, allow_unused=True)
        assert torch.equal(got.view(torch.int32), want.view(torch.int32))
        for actual, reference in zip(grads, expected):
            if reference is None:
                assert actual is None
            else:
                assert torch.equal(actual.view(torch.int16), reference.view(torch.int16))
        if step == 0:
            original_output = got.detach()
        if step == 2:
            assert not torch.equal(got, original_output)
            assert selected == ([] if profile == "small" else [True] * 3)
            assert len(tma_calls) == (3 if profile == "dominant_large" else 0)
            if profile == "dominant_large":
                assert all(d.base.grad_fn is None and not d.base.requires_grad for d in maps[0].input_gradient)
            break
        with torch.no_grad():
            for p, grad in zip(weights, grads[1:]):
                if grad is not None:
                    p.add_(grad, alpha=-.001)
            if step == 1:
                old = trainable[0].down.master
                trainable[0].down.master = old.detach().mul(.5).requires_grad_()
                assert trainable[0].down.master.data_ptr() != old.data_ptr()
                binding.refresh([w])


@pytest.mark.parametrize("fields", [1, 2])
def test_owner_grad_signed_edges(experts, fields):
    from isoexec.models.deepseek_v4_1_flash.providers import install_projection_gemm

    install_projection_gemm()
    ref = Bf16CheckpointProjections(None, 8, 128)
    ref.grouped = False
    names = ("gate", "up") if fields == 2 else ("down",)
    params = [seams.ProjWeight(getattr(e, n).master.detach().requires_grad_(), name=getattr(e, n).name)
              for e in experts[:2] for n in names]
    weights = [p.master for p in params]
    width, k = weights[0].shape
    # Exact BF16 payloads cover both zero signs, the first two denormals, the normal boundary,
    # and ordinary values. A separate pattern along each axis prevents wholesale cancellation.
    patterns = torch.tensor([0, -32768, 1, -32767, 2, 127, -32641, 128, -32640,
                             16128, -16640, 16256, -16512], device='cuda', dtype=torch.int16).view(torch.bfloat16)
    def payload(n, step):
        index = torch.arange(5 * n, device='cuda').view(5, n)
        return patterns[(index * step + index[:, :1] // n) % len(patterns)]
    x = payload(k, 3).requires_grad_()
    dy = payload(width * fields, 5)
    ids = torch.tensor([[0], [0], [0], [1], [1]], device='cuda', dtype=torch.int32)
    plan = ops.route(ids, 2).grouped
    projection = ExpertLinear.bind(weights, paired=fields==2, target_batch=128)
    reference_y = torch.cat([torch.cat([ref.linear(part, params[e*fields+f]) for f in range(fields)], dim=1)
                             for e, part in enumerate(x.split([3, 2]))])
    expected = call(torch.autograd.grad, reference_y, (x, *weights), dy, allow_unused=True)
    actual_y = call(projection, x, plan)
    actual = call(torch.autograd.grad, actual_y, (x, *weights), dy, allow_unused=True)
    assert torch.equal(actual_y.view(torch.int16), reference_y.view(torch.int16))
    for got, want in zip(actual, expected, strict=True):
        assert want.count_nonzero().item() > 0
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@torch.inference_mode()
def test_dense_cluster_first_smoke():
    x = torch.ones((1, 256), device="cuda", dtype=torch.bfloat16)
    w = torch.ones((512, 256), device="cuda", dtype=torch.bfloat16)
    plan = call(ops.route, torch.zeros((1, 1), device="cuda", dtype=torch.int32), 1)
    op = call(ExpertLinear.bind, [w], paired=False, target_batch=None, token_tile=128)
    assert op.token_tile == 128
    out = call(op, x, plan.grouped)
    assert (out == 256.).all().item()


@pytest.mark.parametrize("skewed", [False, True], ids=["balanced", "skewed"])
def test_default_training_owner_dispatch(experts, monkeypatch, skewed):
    from pathlib import Path
    from types import SimpleNamespace
    from isoexec.schema import Axis, Placement
    from isoexec.models.deepseek_v4_1_flash.providers import install_projection_gemm
    from isoexec.models.glm5_3_flash import config
    from isoexec.ops.moe.moe_sm100 import grouped_dgrad, grouped_wgrad

    install_projection_gemm()
    for key in ("ISOEXEC_GLM53_GROUPED_BF16", "ISOEXEC_GROUPED_BF16_TOKEN_TILE",
                "ISOEXEC_GROUPED_BF16_DGRAD", "ISOEXEC_GROUPED_BF16_WGRAD"):
        monkeypatch.delenv(key, raising=False)
    deployment = config.Deployment.load(Path(config.__file__).parent / "deploy/node4x8_gsm8k_bf16.json")
    one = Axis(1, 0)
    d_max = config.kernel_lane_declaration(deployment)["d_max"]
    rank = Placement(one, one, one, one, one, one, "trainer", d_max, "fp32")
    run = seams.projections(deployment, geom=SimpleNamespace(checkpoint_fp8=False), placement=rank)
    ref = Bf16CheckpointProjections(rank, d_max, deployment.target_batch)
    ref.grouped = False
    trainable = [seams.MlpWeights(*(seams.ProjWeight(p.master.detach().requires_grad_(), name=p.name)
                                   for p in (e.gate, e.up, e.down))) for e in experts]
    weights = [p.master for e in trainable for p in (e.gate, e.up, e.down)]
    w = seams.MoeWeights(torch.zeros((4, 4096), device="cuda", dtype=torch.bfloat16),
                         torch.zeros(4, device="cuda"), trainable, 2)
    calls = {"dx": [], "dw": []}
    dx, dw = grouped_dgrad.input_grad, grouped_wgrad.weight_grads

    def track_dx(dy, weights, bounds, fields, width, **route):
        calls["dx"].append(width)
        return dx(dy, weights, bounds, fields, width, **route)

    def track_dw(rows, dy, bounds, fields, width, needs, sinks, **route):
        calls["dw"].append(width)
        return dw(rows, dy, bounds, fields, width, needs, sinks, **route)

    monkeypatch.setattr(grouped_dgrad, "input_grad", track_dx)
    monkeypatch.setattr(grouped_wgrad, "weight_grads", track_dw)
    torch.manual_seed(1043)
    # Cross the padded wgrad's 128-row K boundary inside one expert. The other active
    # expert sees one row and the remaining named parameters must keep their unused gradients.
    cases = ((217, [4096, 2048]), (639, [2048])) if skewed else ((8, []), (128, [4096, 2048]), (512, [4096, 2048]))
    for rows, expected_dx in cases:
        calls["dx"].clear()
        calls["dw"].clear()
        ids = (torch.arange(rows, device="cuda", dtype=torch.int32) % 4).roll(3)
        if skewed:
            ids.zero_()
            ids[rows // 2] = 3
        x = torch.randn((rows, 4096), device="cuda", dtype=torch.bfloat16).requires_grad_()
        dy = torch.randn_like(x, dtype=torch.float32)
        expected_y = call(ref._owned_roots, x, ids, w)
        expected = call(torch.autograd.grad, expected_y, (x, *weights), dy, allow_unused=True)
        y = call(run._owned_roots, x, ids, w)
        grads = call(torch.autograd.grad, y, (x, *weights), dy, allow_unused=True)
        assert torch.equal(y.view(torch.int32), expected_y.view(torch.int32))
        assert calls["dx"] == expected_dx
        assert calls["dw"] == ([4096, 2048] if rows >= 128 else [])
        for got, want in zip(grads, expected, strict=True):
            if want is None:
                assert got is None
            else:
                assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@torch.inference_mode()
def test_dense_serving_generic_fallback(full_bank, monkeypatch):
    monkeypatch.delenv("ISOEXEC_GLM53_GROUPED_BF16", raising=False)
    monkeypatch.delenv("ISOEXEC_GROUPED_BF16_TOKEN_TILE", raising=False)
    w = replace(full_bank, cache={})
    run = Bf16CheckpointProjections(None, 8, 128)
    ref = Bf16CheckpointProjections(None, 8, 128)
    ref.grouped = False
    # Integer division avoids hard-coding the model's expert count or number of shared slots.
    tokens = 128 * len(w.experts) // (w.top_k + 1) + 1
    source = torch.Generator(device="cuda").manual_seed(135632)
    x = torch.randn((tokens, w.router.size(1)), dtype=torch.bfloat16, device="cuda", generator=source)
    assert run._grouped_for(x, w)
    call(run.moe, x, w)
    gate_up, down = grouped_bf16._weights(w, 128, routes=tokens * (w.top_k + 1))
    assert (gate_up.token_tile, down.token_tile) == (0, 0)
    assert (gate_up.leaves, down.leaves) == (2, 1)
    with graphs.capture() as graph:
        out = run.moe(x, w)
    assert (graph.breaks, graph.segments) == (0, 1)
    x.copy_(torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=source))
    call(graph.replay)
    expected = call(ref.moe, x, w)
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


def test_wgrad_pack_tails_and_strides():
    from isoexec.ops.moe.moe_sm100.grouped_grad_pack import pack
    from isoexec.ops.moe.moe_sm100.grouped_wgrad import _reference_pack

    rows = torch.randn((272, 513), device="cuda", dtype=torch.bfloat16)
    grads = torch.randn((1026, 272), device="cuda", dtype=torch.bfloat16).t()[:, ::2]
    bounds = (0, 7, 7, 136, 140, 272)
    for active in ((0, 2, 3, 4), (0, 3, 4), (2, 4)):
        offsets = torch.tensor(bounds, device="cuda", dtype=torch.int32)
        route = call(ops.make_plan, offsets, len(rows))
        got = call(pack, rows, grads, bounds, active, offsets=offsets, route_tiles=route.tiles)
        want = call(_reference_pack, rows, grads, bounds, active)
        for actual, expected in zip(got, want):
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_training_maps_preserve_overlapping_aliases_and_storage():
    weight = torch.full((256, 256), .125, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    store = {}
    def bind(w):
        return ExpertLinear.bind((w,), paired=False, target_batch=128, map_store=store)
    x = torch.ones((2, 256), dtype=weight.dtype, device=weight.device, requires_grad=True)
    plan = call(ops.route, torch.zeros((2, 1), device=x.device, dtype=torch.int32), 1).grouped
    first_alias, second_alias = weight.view_as(weight), weight.view_as(weight)
    old = bind(first_alias)
    y0 = call(old, x, plan)
    second = bind(second_alias)
    y1 = call(second, x, plan)
    assert old.weights[0] is first_alias and second.weights[0] is second_alias
    assert old.maps is second.maps
    different = torch.full_like(weight, .25, requires_grad=True)
    current = bind(different)
    assert current.maps is not old.maps
    y2 = call(current, x, plan)
    for y, parameter, scale in ((y2, different, 64.), (y0, first_alias, 32.), (y1, second_alias, 32.)):
        dx, dw = call(torch.autograd.grad, y, (x, parameter), torch.ones_like(y))
        assert torch.equal(dx, torch.full_like(dx, scale))
        assert torch.equal(dw, torch.full_like(dw, 2.))
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        other = bind(different)
    torch.cuda.synchronize()
    assert other.maps is not current.maps


@pytest.mark.parametrize("experts", (17, 33))
@pytest.mark.parametrize("use_tma", [False, True], ids=["wave_selected", "tma_cohorts"])
def test_large_owner_dgrad_uses_stable_device_pointers_with_partial_tiles(experts, use_tma):
    from isoexec.ops.moe.moe_sm100.grouped_dgrad import input_grad

    counts = [0] * experts
    for e, size in ((0,1), (3,127), (7,129), (experts-1,259)):
        counts[e] = size
    ids = torch.arange(experts,device="cuda",dtype=torch.int32).repeat_interleave(
        torch.tensor(counts,device="cuda")).reshape(-1,1)
    plan = call(ops.route,ids,experts).grouped
    bounds = tuple(plan.offsets.tolist())
    weights = [torch.full((128,256),(i % 11) - 5,dtype=torch.bfloat16,device="cuda") for i in range(2*experts)]
    grad = torch.randint(-2,3,(sum(counts),256),device="cuda").bfloat16()
    record = SimpleNamespace(weight_pointers=None, input_gradient=None)
    for _ in range(2):
        if _:
            weights[-1].add_(1)
            grad[:1].neg_()
        got = call(input_grad,grad,weights,bounds,2,128,offsets=plan.offsets,map_record=record,
                   route_tiles=plan.tiles,use_tma=use_tma)
        if use_tma:
            assert len(record.input_gradient) == 2 * experts
        expect = []
        for e,(a,b) in enumerate(zip(bounds,bounds[1:])):
            if a<b:
                gate = torch.mm(grad[a:b,:128],weights[2*e])
                up = torch.mm(grad[a:b,128:],weights[2*e+1])
                expect.append(gate + up)
        assert torch.equal(got.view(torch.int16),torch.cat(expect).view(torch.int16))
        if _ == 0:
            table = (record.weight_pointers, record.input_gradient)
        assert record.weight_pointers is table[0] and record.input_gradient is table[1]
