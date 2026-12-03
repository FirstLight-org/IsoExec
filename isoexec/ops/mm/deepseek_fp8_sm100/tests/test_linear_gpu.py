"""GPU gates of the V4.1 low-bit dense projection provider (``linear.Fp8Linear``): the projection reads weight values
only (any exact re-encoding of a block gives the release bytes' bits), so the decoded BF16 master serves the release's
projection; every site's rule and schedule; ``wq_a | wkv`` packed column blocks; ``wo_b`` at every TP degree."""
import pytest
import torch

from isoexec.core.arch import live_device_arch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or live_device_arch() != "sm100",
                                reason="needs a leased SM100 GPU")

from isoexec.ops.mm.deepseek_fp8_sm100 import ops, reference as R  # noqa: E402
from isoexec.ops.mm.deepseek_fp8_sm100.linear import Fp8Linear  # noqa: E402
from isoexec.ops.quant.deepseek_v41_native import reference as Q  # noqa: E402

DEV = "cuda"


def _bits(t):
    return t.contiguous().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def _release(n, k, seed=0):
    """Release-like bytes: about half the blocks keep a scale above the least one (codes all below 224)."""
    g = torch.Generator().manual_seed(seed)
    codes = (torch.randn(n, k, generator=g) * 60).clamp(-448, 448)
    small = (torch.rand(-(-n // 32), k // 32, generator=g) < 0.5).repeat_interleave(32, 0)[:n].repeat_interleave(32, 1)
    codes = torch.where(small, codes / 4, codes).to(torch.float8_e4m3fn)
    scales = torch.randint(112, 130, (-(-n // 32), k // 32), generator=g).to(torch.uint8)
    return codes, scales


def _master(codes, scales):
    return Q.decode_fp8_32x32(codes.view(torch.uint8), scales).to(torch.bfloat16)


def _holder(master):
    lin = torch.nn.Linear(master.shape[1], master.shape[0], bias=False, device=DEV, dtype=torch.bfloat16)
    with torch.no_grad():
        lin.weight.copy_(master.to(DEV))
    lin.weight.requires_grad_(False)
    return lin


@pytest.mark.parametrize("n,k,shift", [(1792, 5120, 1), (512, 5120, -1), (4096, 1280, 2), (5120, 8192, -1)])
def test_projection_reads_weight_values_only(n, k, shift):
    """Re-encoding blocks exactly (codes x 2^d, scale - d) never moves a bit; the master's fresh encoding is one."""
    codes, scales = _release(n, k, seed=n + k)
    vals = Q.e4m3_values(codes.view(torch.uint8))
    blk = torch.nn.functional.pad(vals.abs(), (0, 0, 0, -n % 32)).view(-1, 32, k // 32, 32).amax((1, 3))
    moved = torch.where(blk * 2.0 ** shift <= 448, shift, 0) if shift > 0 else torch.full_like(blk, shift).long()
    if shift < 0:                                                    # up: only blocks whose codes halve exactly
        half = Q.e4m3_values(Q.rn_e4m3(vals * 2.0 ** shift))
        ok = torch.nn.functional.pad((half * 2.0 ** -shift == vals).float(), (0, 0, 0, -n % 32), value=1.0)
        moved = torch.where(ok.view(-1, 32, k // 32, 32).amin((1, 3)) > 0, moved, torch.zeros_like(moved))
    d = moved.long().repeat_interleave(32, 0)[:n].repeat_interleave(32, 1)
    c2 = Q.rn_e4m3(vals * 2.0 ** d).view(torch.float8_e4m3fn)
    s2 = (scales.long() - moved.long()).to(torch.uint8)
    assert torch.equal(Q.decode_fp8_32x32(c2.view(torch.uint8), s2), vals * Q.pow2(scales.long() - 127)
                       .repeat_interleave(32, 0)[:n].repeat_interleave(32, 1))
    assert int((moved != 0).sum()) > 0
    w1 = ops.Fp8Weight.from_release(codes.to(DEV), scales.to(DEV))
    w2 = ops.Fp8Weight.from_release(c2.to(DEV), s2.to(DEV))
    w3 = ops.Fp8Weight.from_master(_master(codes, scales).to(DEV))
    x = (torch.randn(300, k, device=DEV) * torch.logspace(-3, 3, 300, device=DEV)[:, None]).bfloat16()
    for g in ((1, 8) if k == 8192 else (1,)):
        y1 = ops.project(x, w1, g, out_dtype=torch.float32)
        assert torch.equal(_bits(ops.project(x, w2, g, out_dtype=torch.float32)), _bits(y1)), g
        assert torch.equal(_bits(ops.project(x, w3, g, out_dtype=torch.float32)), _bits(y1)), g


def test_from_master_refuses_a_non_fp8_master():
    with pytest.raises(ValueError):
        ops.Fp8Weight.from_master(torch.randn(64, 256, device=DEV).bfloat16())


def test_sites_rules_and_packing():
    """q_fi + one chain for the unsharded sites; wq_a | wkv packed = the separate projections column for column."""
    lin = Fp8Linear()
    wq_a, wkv = (_holder(_master(*_release(n, 5120, seed=n))) for n in (1280, 512))
    x = torch.randn(1, 37, 5120, device=DEV).bfloat16()
    for h in (wq_a, wkv):
        want = ops.project(x, ops.Fp8Weight.from_master(h.weight), 1, rule="fi")
        assert torch.equal(_bits(lin(h, x)), _bits(want))
    assert lin.packs((wq_a, wkv))
    qa, kv = lin.packed((wq_a, wkv), x)
    assert torch.equal(_bits(qa), _bits(lin(wq_a, x))) and torch.equal(_bits(kv), _bits(lin(wkv, x)))

    class _Derived:                                                  # a derived BF16 operand (weights_proj rows)
        weight = torch.zeros(64, 5120, device=DEV, dtype=torch.bfloat16)
    assert not lin.packs((wq_a, wkv, _Derived()))
    assert lin.dequant_fn(wq_a) is wq_a.weight


def test_weight_encoding_is_cached_per_parameter_version():
    lin = Fp8Linear()
    h = _holder(_master(*_release(256, 1280, seed=3)))
    x = torch.randn(4, 1280, device=DEV).bfloat16()
    y0 = lin(h, x)
    store = h.__dict__["_v41_weight_cache"]._store
    codes = store["mxfp8"][1][0]
    lin(h, x)
    assert store["mxfp8"][1][0] is codes                             # no re-derivation
    with torch.no_grad():
        h.weight.mul_(2)                                             # still FP8 blocks (scale + 1)
    y1 = lin(h, x)
    assert store["mxfp8"][1][0].data_ptr() == codes.data_ptr()       # re-derived in place (graph-stable)
    assert torch.equal(_bits(y1), _bits(ops.project(x, ops.Fp8Weight.from_master(h.weight), 1)))
    assert not torch.equal(_bits(y0), _bits(y1))


@pytest.mark.parametrize("m", [1, 64, 513])
def test_wo_b_leaves_at_every_tp_degree(m):
    """The composition's seam: ``linear_fn(wo_b, y, leaves=8 / tp, fp32_root=tp > 1)`` on the rank's K shard; the FP32
    roots' cross-rank tree is the TP 1 projection bit for bit, and equals the q_dg eight-segment CPU-gated program."""
    lin = Fp8Linear()
    master = _master(*_release(5120, 8192, seed=11))
    y = torch.randn(m, 8192, device=DEV).bfloat16()
    whole = lin(_holder(master), y, leaves=8, fp32_root=False)
    w = ops.Fp8Weight.from_master(master.to(DEV))
    assert torch.equal(_bits(whole), _bits(ops.project(y, w, 8, rule="dg")))
    for tp in (2, 4, 8):
        ks = 8192 // tp
        roots = [lin(_holder(master[:, r * ks:(r + 1) * ks].contiguous()), y[:, r * ks:(r + 1) * ks].contiguous(),
                     leaves=8 // tp, fp32_root=True) for r in range(tp)]
        assert all(t.dtype == torch.float32 for t in roots)
        assert torch.equal(_bits(R.tree(roots).bfloat16()), _bits(whole)), tp
    with pytest.raises(ValueError):
        lin(_holder(master), y, leaves=3, fp32_root=False)           # not a TP share of the eight segments


def _rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def _grads(lin, holder, x, g, **kw):
    x = x.detach().clone().requires_grad_(True)
    holder.weight.grad = None
    holder.weight.requires_grad_(True)
    y = lin(holder, x, **kw)
    y.backward(g)
    holder.weight.requires_grad_(False)
    return y.detach(), x.grad, holder.weight.grad


@pytest.mark.parametrize("site", ["fi", "wo_b"])
def test_backward_is_the_straight_through_estimator(site):
    """dX = dY W_deq and dW = dY^T X (the pre-quantization BF16 input) against float64; bitwise repeatable; the forward
    under autograd is the no-grad forward bit for bit."""
    lin = Fp8Linear()
    n, k, kw = (1280, 5120, {}) if site == "fi" else (5120, 8192, dict(leaves=8, fp32_root=False))
    master = _master(*_release(n, k, seed=n + 1))
    h = _holder(master)
    x = torch.randn(300, k, device=DEV).bfloat16()
    g = torch.randn(300, n, device=DEV).bfloat16()
    with torch.no_grad():
        want = lin(h, x, **kw)
    y, dx, dw = _grads(lin, h, x, g, **kw)
    assert torch.equal(_bits(y), _bits(want))
    w64, x64, g64 = master.double().to(DEV), x.double(), g.double()
    e_dx, e_dw = _rel(dx, g64 @ w64), _rel(dw, g64.t() @ x64)
    assert dx.dtype == torch.bfloat16 and dw.dtype == torch.bfloat16
    assert e_dx < 4e-3 and e_dw < 4e-3, (e_dx, e_dw)
    y2, dx2, dw2 = _grads(lin, h, x, g, **kw)
    assert torch.equal(_bits(dx2), _bits(dx)) and torch.equal(_bits(dw2), _bits(dw))
    print(f"\nFp8Linear {site} backward vs float64 STE: dX rel {e_dx:.2e}, dW rel {e_dw:.2e}; repeat bitwise")


def test_wo_b_shard_gradients_are_the_tp1_slices():
    """wo_b at TP 2 / 4 / 8 (each rank's K shard, FP32 root): the shard's dX and dW are TP 1's column slices bit for
    bit (each output is one chain over the unsharded axis)."""
    lin = Fp8Linear()
    master = _master(*_release(5120, 8192, seed=12))
    x = torch.randn(257, 8192, device=DEV).bfloat16()
    g = torch.randn(257, 5120, device=DEV).bfloat16()
    _, dx, dw = _grads(lin, _holder(master), x, g, leaves=8, fp32_root=False)
    for tp in (2, 4, 8):
        ks = 8192 // tp
        for r in range(tp):
            c = slice(r * ks, (r + 1) * ks)
            _, dxr, dwr = _grads(lin, _holder(master[:, c].contiguous()), x[:, c].contiguous(), g.float(),
                                 leaves=8 // tp, fp32_root=True)
            assert torch.equal(_bits(dxr), _bits(dx[:, c])) and torch.equal(_bits(dwr), _bits(dw[:, c])), (tp, r)


def test_packed_members_under_autograd():
    """``packed`` under autograd runs one node per member: the same forward bits, each master's own gradient."""
    lin = Fp8Linear()
    wq_a, wkv = (_holder(_master(*_release(n, 1024, seed=n))) for n in (512, 256))
    x = torch.randn(70, 1024, device=DEV).bfloat16()
    with torch.no_grad():
        want = lin.packed((wq_a, wkv), x)
    xg = x.clone().requires_grad_(True)
    for m in (wq_a, wkv):
        m.weight.requires_grad_(True)
    qa, kv = lin.packed((wq_a, wkv), xg)
    assert torch.equal(_bits(qa), _bits(want[0])) and torch.equal(_bits(kv), _bits(want[1]))
    (qa.float().sum() + 2 * kv.float().sum()).backward()
    assert wq_a.weight.grad is not None and wkv.weight.grad is not None and xg.grad is not None


def _to_fp8_blocks(holder):
    """Round a synthetic BF16 projection to FP8 32 x 32 blocks (the release's form) in place."""
    w = holder.weight.detach().double().cpu()
    codes, scales = Q.requant_fp8_32x32(w)
    with torch.no_grad():
        holder.weight.copy_(Q.decode_fp8_32x32(codes, scales).to(torch.bfloat16))


def test_attention_composition_is_tp_invariant_with_the_fp8_provider():
    """The V4.1 attention composition (test harness geometry, every layer role) with ``Fp8Linear``: TP 2 / 4 / 8
    (shards in lockstep, the composition's cross-rank tree over the FP32 ``wo_b`` roots) == TP 1, every layer."""
    from isoexec.ops.attention.deepseek_v41_cache_sm100 import ops as A, tp
    from isoexec.ops.attention.deepseek_v41_cache_sm100.tests import _harness as h
    cfg = h.native_cfg(index_topk=448, candidate_blocks=64)
    layers = [h.make_layer(cfg, i, i) for i in range(cfg.num_hidden_layers)]
    for m in layers:
        for holder in (m.wq_a, m.wkv, m.wq_b, m.wo_b) + ((m.indexer.wq_b,) if hasattr(m, "indexer") else ()):
            _to_fp8_blocks(holder)
    g = torch.Generator(device=DEV).manual_seed(7)
    xs = [torch.randn((1, 300, cfg.hidden_size), generator=g, device=DEV).bfloat16() for _ in layers]
    lin = Fp8Linear()
    with torch.no_grad():
        state, full = {}, []
        for i, (m, x) in enumerate(zip(layers, xs)):
            full.append(A.attention_full(m, x, cfg, i, state, linear_fn=lin, dequant_fn=lin.dequant_fn))
        bf16 = A.attention_full(layers[0], xs[0], cfg, 0, {}, linear_fn=h.native_linear, dequant_fn=h.dequant)
        assert not torch.equal(_bits(bf16), _bits(full[0]))           # the FP8 program ran
        for world in (2, 4, 8):
            shards = [[tp.shard_layer(m, cfg, r, world) for r in range(world)] for m in layers]
            states = [{} for _ in range(world)]
            for i, x in enumerate(xs):
                out = tp.attention_full_tp(shards[i], x, cfg, i, states, linear_fn=lin, dequant_fn=lin.dequant_fn)
                assert torch.equal(_bits(out), _bits(full[i])), (world, i)
