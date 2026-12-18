"""Generated K tree, independent norms and the GLM public differentiable boundary."""
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from isoexec.core.arch import live_device_arch
from isoexec.models.glm5_3_flash import layers
from isoexec.ops.mm.mm_sm100 import segments
from isoexec.ops.norms.norms_sm100 import schedule as norms
from isoexec.ops.residual.mhc_sm100 import ops, policy_split, reference
from isoexec.ops.residual.mhc_sm100.tests._data import HC_EPS, ITERS, RMS_EPS, make

gpu = pytest.mark.skipif(live_device_arch() != "sm100", reason="SM100 GPU")
geom = SimpleNamespace(rms_norm_eps=RMS_EPS, hc_eps=HC_EPS, hc_sinkhorn_iters=ITERS)
kw = dict(rms_eps=RMS_EPS, eps=HC_EPS, iters=ITERS, stats=True)


@pytest.mark.parametrize("hidden,batch,groups,visits", [
    (4096, None, 1, 64), (4096, 128, 4, 64), (4096, 8192, 1, 64), (5120, 128, 4, 80)])
def test_declaration(hidden, batch, groups, visits):
    region = segments.Region(24, batch)
    d = policy_split.declaration(hidden, region)
    assert d["out_features"] == 24 and d["target_batch"] == batch
    assert (d["projection"]["groups"], d["projection"]["segment_terms"]) == (groups, 4 * hidden // groups)
    r = d["sumsq"]
    assert (r["groups"], r["segment_terms"], r["lanes"], r["visits"]) == (1, 4 * hidden, 32, visits)
    assert norms.reducer(4 * hidden).members(4 * hidden, 0)[8:16] == tuple(range(256, 264))


def data(rows, hidden=4096, seed=0):
    x, fn, base, scale = make(rows, H=hidden, seed=seed)
    if os.environ.get("ISOEXEC_MHC_TEST_CHECKPOINT") and hidden == 4096:
        ck = layers.Checkpoint(os.environ["ISOEXEC_MHC_TEST_CHECKPOINT"])
        w = layers.MhcWeights.from_checkpoint(ck, "model.language_model.layers.0.hc_attn")
        ck.close()
    else:
        w = layers.MhcWeights(fn, base, scale)
    return x, w


def bitwise(a, b):
    size = {2: torch.int16, 4: torch.int32}[a.element_size()]
    assert torch.equal(a.contiguous().view(size), b.contiguous().view(size))


def oracle(x, w, region):
    from isoexec.ops.mm.mm_sm100 import ops as mm

    rows, _, hidden = x.shape
    # The regular GEMM uses a different publisher/launcher from segtree.partials.
    # Only padding on the row and output axes is physical.
    m = max(16, rows)
    a = F.pad(x.flatten(1), (0, 0, 0, m - rows))
    weight = F.pad(w.fn, (0, 0, 0, 40))
    plan = segments.root_plan_for(m, 4 * hidden, 64, torch.bfloat16, region)
    root = mm.run_plan(a, weight.T, plan, root_dtype=torch.float32)[:rows, :24].contiguous()
    sums = norms.evaluate(x.flatten(1))
    rs = torch.ones_like(sums) / torch.sqrt(sums / (4 * hidden) + RMS_EPS)
    # Isolate the dual-row Sinkhorn kernel of split_tail. Feed the already
    # normalized logit and choose its norm statistic so the extra scale is 1.
    ws = torch.zeros((32, rows, 32), device=x.device)
    ws[0, :, :24] = root * rs[:, None]
    ws[0, :, 24] = 4 * 5120
    pre, post, comb = ops.split_tail(ws, w.scale, w.base, rms_eps=0., eps=HC_EPS, iters=ITERS)
    col = ops.extension().collapse_forward(x, pre)
    return pre, post, comb, col, root, rs


def forward(x, w, region):
    *public, (proj, rs) = policy_split.split_forward(x, w.fn, w.scale, w.base, region=region, **kw)
    return *public, proj, rs


@gpu
@pytest.mark.parametrize("batch", [None, 128, 8192])
def test_exact_program_and_batch_invariance(batch):
    region = segments.Region(24, batch)
    x, w = data(128)
    got = forward(x, w, region)
    indices = torch.tensor([127, 1, 4, 39, 7, 50, 0], device=x.device)
    for rows in [indices, indices[:1]]:
        y = x[rows]
        subset = forward(y, w, region)
        for full, t, ref in zip(got, subset, oracle(y, w, region)):
            bitwise(full[rows], t)
            bitwise(t, ref)


@gpu
def test_true_gradients_and_current_weight():
    region = segments.Region(24, 128)
    x, w = data(7, seed=3)
    args = [p.requires_grad_() for p in (x, w.fn, w.base, w.scale)]
    outputs = layers.mhc_split(x, w, geom, region)
    grad = [torch.randn_like(o) for o in outputs]
    got = torch.autograd.grad(outputs, args, grad)
    rargs = [p.detach().double().requires_grad_() for p in args]
    _, post, comb, col, *_ = reference.split_reference(rargs[0], rargs[1], rargs[3], rargs[2],
                                                       rms_eps=RMS_EPS, hc_eps=HC_EPS, iters=ITERS)
    ref = torch.autograd.grad([post, comb, col], rargs, [v.double() for v in grad])
    for name, r, v, limit in zip(("streams", "fn", "base", "scale"), ref, got, (0.005, 0.008, 0.0003, 0.0003)):
        err = (v.double() - r).abs().max() / r.abs().max().clamp_min(1e-30)
        assert torch.isfinite(v).all() and err.item() < limit, (name, err.item())
    with torch.no_grad():
        for a, b in zip(outputs, layers.mhc_split(x, w, geom, region)):
            bitwise(a, b)
        old = forward(x, w, region)[4]
        w.fn.neg_()
        new = forward(x, w, region)[4]
        bitwise(-old, new)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU")
def test_zero_rows():
    x, w = data(0)
    args = [p.requires_grad_() for p in (x, w.fn, w.base, w.scale)]
    post, comb, col = layers.mhc_split(x, w, geom, segments.Region(24, 128))
    g = torch.autograd.grad([post, comb, col], args, [torch.zeros_like(o) for o in (post, comb, col)])
    assert all(v.shape == p.shape and not torch.count_nonzero(v).item() for v, p in zip(g, args))


@gpu
@pytest.mark.parametrize("batch,hidden", [(128,4096), (None,4096), (128,5120)])
def test_fused_norm_matches_separate_roundings(batch, hidden):
    from isoexec.models.glm5_3_flash.attention import _rms

    region = segments.Region(24, batch)
    with torch.no_grad():
        x, w = data(129, hidden=hidden)
        norm = torch.linspace(-2., 2., hidden, device=x.device).bfloat16()
        for z in (x[:1], x[:7], x):
            p, c, col = layers.mhc_split(z, w, geom, region)
            expected = p, c, _rms(col, norm, RMS_EPS)
            for y, ref in zip(layers.mhc_split_norm(z, w, geom, norm, region), expected):
                bitwise(y, ref)


@gpu
def test_side_stream_graph_and_concurrent_pub():
    x, w = data(8)
    reg = segments.Region(24, 128)
    with torch.inference_mode():
        ref = forward(x, w, reg)
        buffers = []
        for _ in range(2):
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                buf = x.clone()
                forward(buf, w, reg)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=s):
                    out = forward(buf, w, reg)
            buffers.append((s, graph, buf, out))
        for s, graph, buf, out in buffers:
            with torch.cuda.stream(s):
                buf.copy_(x.flip(0))
                graph.replay()
        torch.cuda.synchronize()
        for _, _, _, out in buffers:
            for y, z in zip(out, ref):
                bitwise(y, z.flip(0))


@gpu
def test_projection_observes_preceding_graph_writer_under_early_weight_prefetch(monkeypatch):
    from isoexec.ops.mm.deepgemm_sm100 import ops as deepgemm

    monkeypatch.setattr(deepgemm, "EARLY", 3)
    x, weights = data(37)
    region = segments.Region(24, 128)
    with torch.inference_mode():
        source = weights.fn.clone()
        live = torch.empty_like(source)
        binding = layers.MhcWeights(live, weights.base, weights.scale)

        def publish_and_compute():
            torch.neg(source, out=live)
            return forward(x, binding, region)

        publish_and_compute()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = publish_and_compute()
        for scaling in (-1., 2., .25):
            source.copy_(weights.fn * scaling)
            expected = oracle(x, layers.MhcWeights(-source, weights.base, weights.scale), region)
            live.zero_()
            graph.replay()
            torch.cuda.synchronize()
            for actual, target in zip(result, expected, strict=True):
                bitwise(actual, target)


def _four_launch(x, w, region, norm, stats, monkeypatch):
    monkeypatch.setenv(policy_split.FUSED_ENV, "0")
    try:
        return policy_split.split_forward(x, w.fn, w.scale, w.base, region=region, rms_eps=RMS_EPS, eps=HC_EPS,
                                          iters=ITERS, stats=stats, norm_weight=norm)
    finally:
        monkeypatch.setenv(policy_split.FUSED_ENV, "1")


def _flat(out):
    return [*out[:4], *(out[4] if len(out) > 4 else ())]


@gpu
@pytest.mark.parametrize("batch", [128, None])
@pytest.mark.parametrize("rows", [1, 7, 16, 17, 64, 129, 300])
def test_two_launch_split_equals_four_launch_program(batch, rows, monkeypatch):
    """The fused projection + tail launches publish the four-launch path's words (roots, rstd, pre, post, comb,
    collapsed or normalized rows), for every row block the projection can take."""
    region = segments.Region(24, batch)
    G = policy_split.program(4096, region)[0].G
    x, w = data(rows, seed=rows)
    x[::5, 2] = 0
    norm = torch.linspace(-2., 2., 4096, device=x.device).bfloat16()
    with torch.inference_mode():
        old_roots = policy_split.projection_partials(x, w.fn, G)[:, :, :24]
        for rb in (0, 8, 16, 32, 64):
            bitwise(ops.extension().policy_proj(x, w.fn, G, rb, False)[:, :, :24], old_roots)
        for nw, stats in ((norm, False), (None, False), (None, True)):
            want = _flat(_four_launch(x, w, region, nw, stats, monkeypatch))
            got = _flat(policy_split.split_forward(x, w.fn, w.scale, w.base, region=region, rms_eps=RMS_EPS,
                                                   eps=HC_EPS, iters=ITERS, stats=stats, norm_weight=nw))
            for a, b in zip(want, got, strict=True):
                bitwise(a, b)


@gpu
def test_two_launch_split_graph_replay_follows_inputs():
    region = segments.Region(24, 128)
    x, w = data(9, seed=5)
    norm = torch.linspace(-1., 3., 4096, device=x.device).bfloat16()
    with torch.inference_mode():
        buf = x.clone()
        layers.mhc_split_norm(buf, w, geom, norm, region)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = layers.mhc_split_norm(buf, w, geom, norm, region)
        for scale in (1., -2., 0.5):
            buf.copy_(x * scale)
            graph.replay()
            torch.cuda.synchronize()
            for a, b in zip(out, layers.mhc_split_norm(buf, w, geom, norm, region)):
                bitwise(a, b)


def smoke():
    region = segments.Region(24, 128)
    x, w = data(1)
    # One launch at a time on the first physical invocation.
    partials = policy_split.projection_partials(x, w.fn, 4)
    torch.cuda.synchronize()
    print("projection synchronized", flush=True)
    _, _, lanes, visits = policy_split.program(4096, region)
    sums = ops.extension().policy_sumsq(x, lanes, visits)
    torch.cuda.synchronize()
    print("independent norm synchronized", flush=True)
    result = ops.extension().policy_tail_from_sums(x, partials, w.scale, w.base, lanes, visits,
                                                 RMS_EPS, HC_EPS, ITERS, sums, None, 0, 0, True)
    torch.cuda.synchronize()
    assert all(torch.isfinite(v).all().item() for v in result)
    print("policy tail synchronized", flush=True)
    norm = torch.ones(4096, device=x.device, dtype=torch.bfloat16)
    got = ops.extension().policy_tail_from_sums(x, partials, w.scale, w.base, lanes, visits,
                                              RMS_EPS, HC_EPS, ITERS, sums, norm, *norms.lanes(4096), False)
    torch.cuda.synchronize()
    assert torch.isfinite(got[3]).all().item()
    print("fused block norm synchronized", flush=True)
    x.requires_grad_()
    out = layers.mhc_split(x, w, geom, region)
    torch.cuda.synchronize()
    torch.autograd.grad(out, x, [torch.ones_like(o) for o in out])
    torch.cuda.synchronize()
    print("public forward and backward synchronized", flush=True)


if __name__ == "__main__":
    smoke()
