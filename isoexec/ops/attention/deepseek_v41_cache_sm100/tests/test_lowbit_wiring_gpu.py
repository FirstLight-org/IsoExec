"""The low-bit recipe's model wiring at the attention seams (GPU): wo_b reads wo_a's MXFP8 output as produced
(``Fp8Linear.codes``; no decode) with the same bits as the decode-then-quantize path, and TP 1 / 2 / 4 give one result;
the ratio-1 compressor latent reads the FP32 GEMM root (contract row N4)."""
import pytest
import torch
from torch import nn

from isoexec.ops.attention.deepseek_v41_cache_sm100 import ops, spec, tp
from isoexec.ops.attention.deepseek_v41_cache_sm100 import woa_fp8_reference as WR
from isoexec.ops.attention.deepseek_v41_cache_sm100.tests import _harness as h

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


class Fp8(nn.Module):
    """A release-encoded projection holder: E4M3 ``weight`` and UE8M0 32 x 32 ``scale``."""

    def __init__(self, codes, scale):
        super().__init__()
        self.weight = nn.Parameter(codes, requires_grad=False)
        self.scale = nn.Parameter(scale.view(torch.float8_e8m0fnu), requires_grad=False)


def _release(master):
    codes, sf = ops._e4m3_blocks_32x32(master)
    return codes, sf


def _eq(a, b):
    return torch.equal(a.view(torch.int16) if a.dtype == torch.bfloat16 else a.view(torch.int32),
                       b.view(torch.int16) if b.dtype == torch.bfloat16 else b.view(torch.int32))


@pytest.mark.parametrize("rows", [1, 37, 300])
def test_wo_b_reads_wo_a_mxfp8_output_as_produced(rows):
    from isoexec.ops.mm.deepseek_fp8_sm100.linear import Fp8Linear
    cfg = h.native_cfg(hidden=5120, heads=64, index_topk=448, candidate_blocks=64)
    G, R, hid = cfg.o_groups, cfg.o_lora_rank, cfg.hidden_size
    g = torch.Generator(device="cuda").manual_seed(rows)
    wa_codes, wa_sf = _release(torch.randn((G * R, 8 * 512), generator=g, device="cuda") / 64)
    wb_codes, wb_sf = _release(torch.randn((hid, G * R), generator=g, device="cuda") / 90)
    data = (torch.randn((rows, G, 4096), generator=g, device="cuda") * 40).clamp(-448, 448).to(torch.float8_e4m3fn)
    sfb = torch.randint(112, 132, (rows, G, 128), generator=g, device="cuda", dtype=torch.uint8)
    lin = Fp8Linear()
    ref = None
    for world in (1, 2, 4):
        roots = []
        for r in range(world):
            gl = G // world
            m = nn.Module()
            m.wo_a = Fp8(wa_codes[r * gl * R:(r + 1) * gl * R], wa_sf[r * gl * R // 32:(r + 1) * gl * R // 32])
            k0, k1 = r * G * R // world, (r + 1) * G * R // world
            m.wo_b = Fp8(wb_codes[:, k0:k1].contiguous(), wb_sf[:, k0 // 32:k1 // 32].contiguous())
            pair = (data[:, r * gl:(r + 1) * gl].contiguous(), WR.pack_act_sf(sfb[:, r * gl:(r + 1) * gl]))
            with torch.no_grad():
                direct = ops.output_projection_lowbit(m, pair, cfg, rows, lin, lin.dequant_fn, tp=world)
                z, zs = ops.woa_fp8(m, pair, cfg, rows, lin.dequant_fn, world)
                decoded = ops._wo_b(m, ops.mxfp8_to_bf16(z, zs), lin, world)
                z2, _ = ops.woa_fp8(m, pair, cfg, rows, lin.dequant_fn, world, gemm_scales=True)
            assert direct.dtype == (torch.bfloat16 if world == 1 else torch.float32)
            assert torch.equal(z.view(torch.uint8), z2.view(torch.uint8))           # same codes, either SF layout
            assert _eq(direct, decoded), (world, r)
            roots.append(direct)
        out = roots[0] if world == 1 else tp.tree_combine(roots)
        if ref is None:
            ref = out
        else:
            assert _eq(out, ref), world


def _compressor(seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    comp = h.Box()
    comp.wkv = h.Lin(5120, 512, g)
    comp.norm = h.Norm(512, g)
    return comp


@pytest.mark.parametrize("rows", [1, 5, 129, 2048])
def test_ratio1_latent_reads_the_fp32_gemm_root(rows):
    """N4: the low-bit latent is the RMSNorm of the FP32 GEMM root (native's ``_store_latent`` at ratio 1), not of the
    BF16-rounded GEMM; the norm is the BF16 recipe's expression (bitwise on a BF16-valued root), and rows are
    independent (a row alone == the row in any batch)."""
    comp = _compressor(rows)
    g = torch.Generator(device="cuda").manual_seed(7 + rows)
    x = torch.randn((rows, 5120), generator=g, device="cuda").to(torch.bfloat16)
    eps = 1e-6
    with torch.no_grad():
        low = ops.ratio1_latent(comp, x, eps, lowbit=True)
        bf = ops.ratio1_latent(comp, x, eps, lowbit=False)
        proj = ops.mm(x, comp.wkv.weight, root_fp32=True)
        # the norm program on a BF16-valued root == ROW_LATENT_NORM of that root
        rb = proj.to(torch.bfloat16)
        assert _eq(ops.latent_norm_fp32(rb.float().contiguous(), comp.norm.weight, eps),
                   ops._row(rb, comp.norm.weight, spec.ROW_LATENT_NORM, 512, eps=eps))
        assert _eq(bf, ops._row(rb, comp.norm.weight, spec.ROW_LATENT_NORM, 512, eps=eps))
        assert _eq(low, ops.latent_norm_fp32(proj, comp.norm.weight, eps))
        # against an FP64 model of native's formula: within one BF16 rounding
        p = proj.double()
        want = p * torch.rsqrt(p.pow(2).mean(-1, keepdim=True) + eps) * comp.norm.weight.double()
        err = ((low.double() - want).abs() / want.abs().clamp_min(1e-30)).max().item()
        assert err < 2 ** -7, err
        if rows >= 129:
            assert not _eq(low, bf)          # the FP32 root is what the norm reads
        alone = ops.ratio1_latent(comp, x[rows // 2:rows // 2 + 1].contiguous(), eps, lowbit=True)
        assert _eq(alone, low[rows // 2:rows // 2 + 1])


@pytest.mark.parametrize("T", [2, 64, 1030])
def test_ratio2_latent_norms_the_fp32_pooled_value(T):
    """The low-bit recipe's ratio-2 latent (``compressor_full(lowbit=True)``, the pool + norm kernel the paged forms
    share) is the RMSNorm of the FP32 softmax-pooled value (native's ``_store_latent``); the BF16 recipe's rounds the
    pooled value to BF16 first, and is unchanged."""
    comp = _compressor(T)
    g = torch.Generator(device="cuda").manual_seed(3 + T)
    comp.wgate = h.Lin(5120, 512, g)
    x = torch.randn((T, 5120), generator=g, device="cuda").to(torch.bfloat16)
    eps = 1e-6
    with torch.no_grad():
        low, proj = ops.compressor_full(comp, x, 1, T, 2, eps, lowbit=True)
        bf, proj2 = ops.compressor_full(comp, x, 1, T, 2, eps)
    assert torch.equal(proj, proj2)
    kv, sc = proj[:, :512].double().view(T // 2, 2, 512), proj[:, 512:].double().view(T // 2, 2, 512)
    pooled = (kv * torch.softmax(sc, dim=1)).sum(1)
    w = comp.norm.weight.double()

    def norm(p):
        return p * torch.rsqrt(p.pow(2).mean(-1, keepdim=True) + eps) * w
    err = ((low.double() - norm(pooled)).abs() / norm(pooled).abs().clamp_min(1e-30)).max().item()
    assert err < 2 ** -7, err
    want_bf = norm(pooled.to(torch.bfloat16).double())
    err_bf = ((bf.double() - want_bf).abs() / want_bf.abs().clamp_min(1e-30)).max().item()
    assert err_bf < 2 ** -6, err_bf          # the FP32 pooled value's BF16 rounding may sit one ulp from the model's
    if T >= 64:
        assert not _eq(low, bf)


@pytest.mark.parametrize("ratio,T", [(1, 37), (1, 1030), (2, 64), (2, 1030)])
def test_lowbit_compressor_under_autograd_is_the_forward_bits(ratio, T):
    """The trainer's grad-mode compressor (``compressor_full(lowbit=True)`` with grad-tracked operands) returns the
    no-grad latent bit for bit (ratio 1: the FP32 GEMM root and the FP32-input norm; ratio 2: the FP32 pooled norm),
    and its backward reaches the rows and every compressor weight; at ratio 1 the gradient is the FP64 formula's
    within BF16 tolerance."""
    comp = _compressor(T + ratio)
    g = torch.Generator(device="cuda").manual_seed(11 + T)
    if ratio > 1:
        comp.wgate = h.Lin(5120, 512, g)
    x = torch.randn((T, 5120), generator=g, device="cuda").to(torch.bfloat16)
    eps = 1e-6
    with torch.no_grad():
        want, _ = ops.compressor_full(comp, x, 1, T, ratio, eps, lowbit=True)
    xg = x.clone().requires_grad_(True)
    got, _ = ops.compressor_full(comp, xg, 1, T, ratio, eps, lowbit=True)
    assert got.requires_grad and _eq(got.detach(), want)
    dy = torch.randn(got.shape, generator=g, device="cuda").to(torch.bfloat16)
    got.backward(dy)
    weights = [comp.wkv.weight, comp.norm.weight] + ([comp.wgate.weight] if ratio > 1 else [])
    for t in [xg] + weights:
        assert t.grad is not None and bool(torch.isfinite(t.grad).all()) and bool(t.grad.abs().sum() > 0)
    if ratio == 1:
        xd, wd, nd = (t.detach().double().requires_grad_(True) for t in (x, comp.wkv.weight, comp.norm.weight))
        p = xd @ wd.t()
        (p * torch.rsqrt(p.pow(2).mean(-1, keepdim=True) + eps) * nd).backward(dy.double())
        for mine, ref in ((xg.grad, xd.grad), (comp.wkv.weight.grad, wd.grad), (comp.norm.weight.grad, nd.grad)):
            err = ((mine.double() - ref).norm() / ref.norm()).item()
            assert err < 2 ** -6, err
