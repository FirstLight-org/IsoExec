"""The V4.1 attention's FP8 ``wo_a`` (contract row 23) on the vendored DeepGEMM: ``fp8_einsum("bhr,hdr->bhd",
recipe=(1, 1, 32), use_128x4_sfd_layout=True)`` writes the E4M3 codes and the 128x4 UE8M0 words of ``wo_b``'s MXFP8
input.

(a) every code and SF byte == the CPU bit model (``woa_fp8_reference``: tcgen05 K32 chain, BF16, ``q_dg``);
(b) every code and every SF word of a real row == vLLM 0.33's bundled DeepGEMM 2.8.1 ``fp8_einsum`` with the same
    arguments (TP1: 8 groups, TP4: 2 groups of a padded 8-group activation), and the weight SF packing == 2.8.1's
    load-time transform;
(c) a row's bits do not depend on the batch (alone, batched, shuffled), on repetition or on CUDA graph replay.

Weights: ``ISOEXEC_V41_CHECKPOINT`` (a DeepSeek-V4.1-Flash checkpoint directory) selects layer 0's released ``wo_a``;
otherwise random E4M3 codes with 32x32 UE8M0 block scales.
"""
import json
import os
from pathlib import Path

import pytest
import torch

from isoexec.core.arch import live_device_arch
from isoexec.ops.attention.deepseek_v41_cache_sm100 import woa_fp8_reference as R

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or live_device_arch() != "sm100",
                                reason="sm100 kernels")

G_ALL, N, K = 8, 1024, 4096


def _dg():
    from isoexec.ops._vendor.deep_gemm import load
    dg = load()
    dg.use_deterministic_algorithms(True)
    return dg


def _native():
    return pytest.importorskip("vllm.third_party.deep_gemm")


_WEIGHTS = {}


def _weights():
    """(E4M3 codes [8, 1024, 4096], per-row UE8M0 bytes [8, 1024, 128]) on the GPU, and whether they are released."""
    if "w" not in _WEIGHTS:
        ckpt = os.environ.get("ISOEXEC_V41_CHECKPOINT")
        if ckpt and (Path(ckpt) / "model.safetensors.index.json").exists():
            from safetensors import safe_open
            index = json.loads((Path(ckpt) / "model.safetensors.index.json").read_text())["weight_map"]
            name = "layers.0.attn.wo_a"
            with safe_open(str(Path(ckpt) / index[name + ".weight"]), "pt") as f:
                w = f.get_tensor(name + ".weight")
                s = f.get_tensor(name + ".scale")
            w, released = w.view(G_ALL, N, K), True
        else:
            g = torch.Generator().manual_seed(1)
            w = (torch.randn((G_ALL, N, K), generator=g) * 96).clamp(-448, 448).to(torch.float8_e4m3fn)
            s = torch.randint(108, 121, (G_ALL * N // 32, K // 32), generator=g, dtype=torch.uint8)
            released = False
        _WEIGHTS["w"] = (w.cuda(), R.weight_row_sf(s, G_ALL).cuda(), released)
    return _WEIGHTS["w"]


def _activation(T, seed):
    """E4M3 [T, 8, 4096] + UE8M0 bytes [T, 8, 128] with realistic per-32 scales: per-(row, group) magnitudes
    log-uniform over 1e-3 .. 10, a zero row, a row with one block far above the rest, a tiny row (1e-4 floor)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    mag = torch.exp(torch.empty((T, G_ALL, 1), device="cuda").uniform_(-6.9, 2.3, generator=g))
    x = torch.randn((T, G_ALL, K), generator=g, device="cuda") * mag
    if T > 3:
        x[1] = 0
        x[2, :, 64:96] *= 1e4
        x[3] *= 1e-7
    return R.quantize_per32(x)


def _run(fn, a, a_sf_bytes, w, w_sf_words, groups, *, sentinel=-1, a_full_groups=G_ALL):
    """One ``fp8_einsum`` on ``a[:, :groups]`` of an activation laid out with ``a_full_groups`` groups."""
    T = a.shape[0]
    a_sf = R.pack_act_sf(a_sf_bytes)                                        # [T, 8, 32] int32, T stride 1
    z = torch.empty((T, groups, N), dtype=torch.float8_e4m3fn, device="cuda")
    zs = torch.full(((T + 127) // 128, groups * N // 128, 128), sentinel, dtype=torch.int32, device="cuda")
    fn("bhr,hdr->bhd", (a[:, :groups], a_sf[:, :groups]), (w[:groups], w_sf_words[:groups]), (z, zs),
       recipe=(1, 1, 32), use_128x4_sfd_layout=True)
    return z, zs


def _bytes(z):
    return z.view(torch.uint8)


@pytest.mark.parametrize("T", [1, 3, 8, 64])
@pytest.mark.parametrize("groups", [8, 2])
def test_a_equals_cpu_bit_model(T, groups):
    if groups == 2 and T not in (3, 64):
        pytest.skip("TP4 on two row counts")
    w, w_sf, _ = _weights()
    a, a_sf = _activation(T, 100 + T)
    z, zs = _run(_dg().fp8_einsum, a, a_sf, w, R.pack_mn_major(w_sf), groups)
    rz, rs = R.woa_fp8_reference(a[:, :groups].cpu(), a_sf[:, :groups].cpu(), w[:groups].cpu(), w_sf[:groups].cpu())
    assert torch.equal(_bytes(z).cpu(), _bytes(rz)), int((_bytes(z).cpu() != _bytes(rz)).sum())
    assert torch.equal(R.unpack_128x4(zs.cpu(), T), rs)
    # rows past T in the last 128-row tile are left unwritten
    full = R.unpack_128x4(zs.cpu(), zs.shape[0] * 128)
    assert bool((full[T:] == 0xFF).all())


def test_b_weight_sf_packing_equals_native_transform():
    """The per-row packed words (``pack_mn_major(weight_row_sf(scale))``) == 2.8.1's load-time transform of the
    32x32 block scales (vLLM ``deepgemm_post_process_weight_scale_block``: FP32, recipe (1, 32, 32))."""
    ndg = _native()
    g = torch.Generator().manual_seed(3)
    s = torch.randint(100, 130, (G_ALL * N // 32, K // 32), generator=g, dtype=torch.uint8)
    fp32 = torch.exp2(s.float() - 127).view(G_ALL, N // 32, K // 32).cuda()
    native = ndg.transform_sf_into_required_layout(sf=fp32, mn=N, k=K, recipe=(1, 32, 32), num_groups=G_ALL,
                                                   is_sfa=False)
    ours = R.pack_mn_major(R.weight_row_sf(s, G_ALL).cuda())
    assert native.dtype == ours.dtype == torch.int32
    assert native.shape == ours.shape and native.stride() == ours.stride()
    assert torch.equal(native, ours)


@pytest.mark.parametrize("T", [1, 8, 64, 128, 512, 2048, 8192])
@pytest.mark.parametrize("groups", [8, 2])
def test_b_equals_native_deepgemm_281(T, groups):
    ndg = _native()
    w, w_sf, _ = _weights()
    w_words = R.pack_mn_major(w_sf)
    a, a_sf = _activation(T, 200 + T)
    z, zs = _run(_dg().fp8_einsum, a, a_sf, w, w_words, groups)
    nz, nzs = _run(ndg.fp8_einsum, a, a_sf, w, w_words, groups)
    torch.cuda.synchronize()
    assert torch.equal(_bytes(z), _bytes(nz)), int((_bytes(z) != _bytes(nz)).sum())
    # every SF word of a real row (a word holds four SF bytes of one row)
    assert torch.equal(R.unpack_128x4(zs, T), R.unpack_128x4(nzs, T))


def test_c_row_invariance():
    """A row's codes and SF bytes are the same alone (T = 1), in batches of every size and position, repeated, and
    under CUDA graph replay."""
    dg = _dg()
    w, w_sf, _ = _weights()
    w_words = R.pack_mn_major(w_sf)
    big, big_sf = _activation(8192, 7)
    z, zs = _run(dg.fp8_einsum, big, big_sf, w, w_words, G_ALL)
    zb, sb = _bytes(z), R.unpack_128x4(zs, 8192)
    z2, zs2 = _run(dg.fp8_einsum, big, big_sf, w, w_words, G_ALL)
    assert torch.equal(_bytes(z2), zb) and torch.equal(R.unpack_128x4(zs2, 8192), sb)
    rows = torch.tensor([0, 1, 2, 3, 127, 128, 129, 4095, 8191], device="cuda")
    for r in rows.tolist():                                                 # alone
        z1, s1 = _run(dg.fp8_einsum, big[r:r + 1], big_sf[r:r + 1], w, w_words, G_ALL)
        assert torch.equal(_bytes(z1)[0], zb[r]) and torch.equal(R.unpack_128x4(s1, 1)[0], sb[r]), r
    for T in (3, 64, 200, 1000):                                            # shuffled batches of other sizes
        gen = torch.Generator().manual_seed(T)
        perm = torch.cat([rows.cpu()[torch.randperm(rows.numel(), generator=gen)],
                          torch.randperm(8192, generator=gen)])[:T].cuda()
        zt, st = _run(dg.fp8_einsum, big[perm].contiguous(), big_sf[perm].contiguous(), w, w_words, G_ALL)
        assert torch.equal(_bytes(zt), zb[perm]) and torch.equal(R.unpack_128x4(st, T), sb[perm]), T
    # CUDA graph replay (warmed up above: the kernel is JIT-compiled for this shape)
    T = 64
    a, a_sf = big[:T].contiguous(), big_sf[:T].contiguous()
    a_words = R.pack_act_sf(a_sf)
    zg = torch.empty((T, G_ALL, N), dtype=torch.float8_e4m3fn, device="cuda")
    sg = torch.zeros((1, G_ALL * N // 128, 128), dtype=torch.int32, device="cuda")
    call = lambda: dg.fp8_einsum("bhr,hdr->bhd", (a, a_words), (w, w_words), (zg, sg), recipe=(1, 1, 32),
                                 use_128x4_sfd_layout=True)
    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    zg.zero_()
    sg.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(_bytes(zg), zb[:T]) and torch.equal(R.unpack_128x4(sg, T), sb[:T])
