"""The low-bit dual-rail leaf (``sm100_dsa_sparse_dualrail_lowbit_v1``, csrc/dualrail/lowbit.cuh).

* kernel == ``lowbit_reference.leaf_lowbit_emul`` bit for bit (FP8 codes and UE8M0 bytes), with the device's
  ``ex2.approx`` / ``div.approx`` as the emulation's two approximate primitives and the fitted kind::f16 model;
* vLLM 0.33's mega attention (``fused_norm_rope_attn_rope_cast_decode``, decode, V41 window + V41_FP4 compressed caches)
  == the same emulation under its per-WARP lazy policy, every head; and == this kernel on every head whose running-max
  sequence is the same under both policies (the only schedule difference);
* every execution plan (one-CTA, split at every tpc / nc, persistent) and the bf16-kv form (trainer rows) == the
  one-CTA leaf; a row's bits do not depend on the batch it is launched in (size, other rows, position, plan).
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from isoexec.core.arch import live_device_arch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or live_device_arch() != "sm100",
                                reason="the dual-rail leaf runs on a Blackwell device only")

from isoexec.ops.attention.dsa_sm100 import lowbit_reference as L  # noqa: E402
from isoexec.ops.attention.dsa_sm100._extension import extension  # noqa: E402
from isoexec.ops.attention.dsa_sm100.dualrail import alloc_lowbit_out, dualrail_attn_lowbit  # noqa: E402
from isoexec.ops.attention.dsa_sm100.reference import CpuPrims as _Base  # noqa: E402

SM_SCALE = 512 ** -0.5
DEV = "cuda"


def _ptx_prims():
    import triton
    import triton.language as tl

    @triton.jit
    def k(x_ptr, y_ptr, n, OP: tl.constexpr, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        x = tl.load(x_ptr + offs, mask=m, other=1.0)
        if OP == 0:
            y = tl.inline_asm_elementwise("ex2.approx.f32 $0, $1;", "=r,r", [x], dtype=tl.float32, is_pure=True, pack=1)
        else:
            y = tl.inline_asm_elementwise("div.approx.f32 $0, 0f3F800000, $1;", "=r,r", [x], dtype=tl.float32,
                                          is_pure=True, pack=1)
        tl.store(y_ptr + offs, y, mask=m)

    def run(op, x):
        x = np.asarray(x, np.float32)
        t = torch.from_numpy(np.ascontiguousarray(x).ravel()).to(DEV)
        y = torch.empty_like(t)
        if t.numel():
            k[(triton.cdiv(t.numel(), 1024),)](t, y, t.numel(), OP=op, BLOCK=1024)
        return y.cpu().numpy().reshape(x.shape)

    class DevPrims(_Base):
        ex2 = staticmethod(lambda x: run(0, x))
        rcp = staticmethod(lambda x: run(1, x))
    return DevPrims


def _e4m3(rng, shape, elo, ehi):
    s = rng.integers(0, 2, shape)
    e = rng.integers(elo, ehi + 1, shape)
    m = rng.integers(0, 8, shape)
    return ((s << 7) | (e << 3) | m).astype(np.uint8)


def _case(seed, R, H=64, qscale=2.0, nwin=256, nx=1024, P=96, edges=True):
    rng = np.random.default_rng(seed)
    win = np.concatenate([_e4m3(rng, (nwin, 512), 1, 14), rng.integers(118, 128, (nwin, 16)).astype(np.uint8)], 1)
    nib = rng.integers(0, 16, (nx, 512)).astype(np.uint8)
    xkv = np.concatenate([(nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8), _e4m3(rng, (nx, 32), 1, 13) & 0x7F], 1)
    q = torch.from_numpy((rng.standard_normal((R, H, 512)) * qscale).astype(np.float32)).bfloat16()
    lens = rng.integers(1, 129, R).astype(np.int32)
    xl = rng.integers(0, 513, R).astype(np.int32)
    lens[0], xl[0] = 128, 512
    idx = np.full((R, 128), -1, np.int32)
    xidx = np.full((R, 512), -1, np.int32)
    for r in range(R):
        idx[r, :lens[r]] = rng.choice(nwin, lens[r], replace=False)
        xidx[r, :xl[r]] = rng.choice(nx, xl[r], replace=False)
    if edges and R >= 5:
        idx[1, 3] = -1                   # holes inside the valid prefixes (the engine's in-place -1 pads)
        xidx[1, 10:20] = -1
        idx[2, :77] = -1                 # leading pads
        lens[2] = 128
        xl[3] = 0                        # window only
        idx[4] = -1                      # empty row
        xidx[4] = -1
        xl[4] = 0
    xidx[np.arange(512)[None, :] >= xl[:, None]] = -1
    sink = rng.uniform(-3, 3, H).astype(np.float32)
    ang = rng.uniform(0, 2 * np.pi, (P, 32))
    return dict(win=win, xkv=xkv, q=q, idx=idx, lens=lens, xidx=xidx, xl=xl, sink=sink,
                cos=np.cos(ang).astype(np.float32), sin=np.sin(ang).astype(np.float32),
                pos=rng.integers(0, P, R).astype(np.int32))


def _t(a):
    return torch.from_numpy(np.ascontiguousarray(a)).to(DEV)


def _unpack(data, scale):
    R, G = data.shape[:2]
    codes = data.view(torch.uint8).view(R, G, 16, 8, 32).permute(0, 1, 3, 2, 4).reshape(R, G * 8, 512).cpu().numpy()
    sfb = scale.contiguous().view(torch.uint8).view(R, G, 16, 8).permute(0, 1, 3, 2).reshape(R, G * 8, 16).cpu().numpy()
    return codes, sfb


def _ours(c, rows=None, plan=None, extra_len=True, kv_bf16=False, monkeypatch=None):
    rows = np.arange(c["q"].shape[0]) if rows is None else np.asarray(rows)
    q = c["q"][rows].to(DEV)
    rope = (_t(c["cos"]), _t(c["sin"]), _t(c["pos"][rows]))
    if monkeypatch is not None:
        if plan is None:
            monkeypatch.delenv("ISOEXEC_DUALRAIL_PLAN", raising=False)
        else:
            monkeypatch.setenv("ISOEXEC_DUALRAIL_PLAN", plan)
    if kv_bf16:
        kv = torch.from_numpy(np.concatenate([L.decode_fp8_records(c["win"]), L.decode_nvfp4_records(c["xkv"])], 0))
        nwin = c["win"].shape[0]
        lst = np.concatenate([c["idx"][rows], np.where(c["xidx"][rows] >= 0, c["xidx"][rows] + nwin, -1)], 1)
        out, _ = dualrail_attn_lowbit(q, kv.bfloat16().to(DEV), _t(lst.astype(np.int32)), SM_SCALE, rope=rope,
                                      sink=_t(c["sink"]))
    else:
        out, _ = dualrail_attn_lowbit(q, _t(c["win"]), _t(c["idx"][rows]), SM_SCALE, rope=rope, sink=_t(c["sink"]),
                                      extra_kv=_t(c["xkv"]), extra_lists=_t(c["xidx"][rows]),
                                      extra_topk_length=_t(c["xl"][rows]) if extra_len else None)
    torch.cuda.synchronize()
    return _unpack(*out)


def _emul(c, r, prims, policy="row"):
    kv_w, kv_x = L.decode_fp8_records(c["win"]), L.decode_nvfp4_records(c["xkv"])
    nx = -(-int(c["xl"][r]) // 64) * 64
    idx, xidx = c["idx"][r], c["xidx"][r][:nx]
    rows = np.concatenate([kv_w[np.maximum(idx, 0)], kv_x[np.maximum(xidx, 0)]], 0)
    valid = np.concatenate([idx >= 0, xidx >= 0])
    tr = {}
    codes, sfb, _ = L.leaf_lowbit_emul(c["q"][r].float().numpy(), rows, valid, c["sink"], L.scale_log2_of(SM_SCALE),
                                       c["cos"][c["pos"][r]], c["sin"][c["pos"][r]], prims=prims, policy=policy, trace=tr)
    return codes, sfb, tr["decisions"]


@pytest.mark.parametrize("seed,qscale,H", [(0, 1.0, 64), (1, 3.0, 64), (2, 2.0, 16)])
def test_kernel_equals_emulation(seed, qscale, H, monkeypatch):
    prims = _ptx_prims()
    c = _case(seed, 8, H=H, qscale=qscale)
    codes, sfb = _ours(c, monkeypatch=monkeypatch)
    for r in range(8):
        ec, es, _ = _emul(c, r, prims)
        assert (ec == codes[r]).all() and (es == sfb[r]).all(), f"row {r}: {(ec != codes[r]).sum()} codes"


@pytest.mark.parametrize("seed,qscale", [(0, 1.0), (1, 3.0)])
def test_native_mega_attention(seed, qscale, monkeypatch):
    pytest.importorskip("vllm._flashmla_C")
    prims = _ptx_prims()
    c = _case(seed, 16, qscale=qscale, edges=False)
    # native masks window slots by its length; this case's window lists are prefixes, so its -1 pads == that rule
    nat_c, nat_s = _native(c)
    codes, sfb = _ours(c, monkeypatch=monkeypatch)
    coinciding = 0
    for r in range(16):
        wc, ws, dw = _emul(c, r, prims, "warp")
        assert (wc == nat_c[r]).all() and (ws == nat_s[r]).all(), f"row {r}: emulation(warp) != native"
        _, _, dr = _emul(c, r, prims, "row")
        same = (dr == dw).all(axis=0)
        coinciding += int(same.sum())
        assert (nat_c[r][same] == codes[r][same]).all() and (nat_s[r][same] == sfb[r][same]).all()
    assert coinciding > 0


def _native(c):
    import vllm._flashmla_C  # noqa: F401
    R, H = c["q"].shape[:2]
    qp = c["q"].to(DEV).view(R, H, 32, 16).permute(0, 2, 1, 3).contiguous().view(R, H, 512)
    data, scale = alloc_lowbit_out(R, H, DEV)
    cs = np.concatenate([c["cos"], c["sin"]], 1)
    torch.ops._flashmla_C.fused_norm_rope_attn_rope_cast_decode(
        qp, _t(c["win"]).view(-1, 64, 1, 528), _t(np.maximum(c["idx"], 0)), SM_SCALE, 512, _t(c["sink"]), _t(c["lens"]),
        _t(c["xkv"]).view(-1, 64, 1, 288), _t(np.maximum(c["xidx"], 0)), _t(c["xl"]), False, 0.0, _t(c["pos"]), False,
        64, _t(cs), H // 8, 32, True, True, True, data, scale)
    torch.cuda.synchronize()
    return _unpack(data, scale)


@pytest.mark.parametrize("R", [1, 7, 40, 130])
def test_plans_and_bf16_kv(R, monkeypatch):
    c = _case(10 + R, R)
    ref_c, ref_s = _ours(c, plan="one", monkeypatch=monkeypatch)
    forms = [dict(plan="persist"), dict(plan="persist", extra_len=False), dict(plan="one", extra_len=False),
             dict(plan="one", kv_bf16=True), dict(plan="persist", kv_bf16=True), dict(plan=None)]
    forms += [dict(plan=f"{tpc},{nc}") for tpc in (1, 3, 10) for nc in (2, 4, 8)]
    for f in forms:
        oc, os_ = _ours(c, monkeypatch=monkeypatch, **f)
        assert (oc == ref_c).all() and (os_ == ref_s).all(), f"{f}: {(oc != ref_c).sum()} codes"


@pytest.mark.parametrize("H", [64, 32, 8])
def test_row_invariance(H, monkeypatch):
    """A row's bits do not depend on its batch: alone (decode plans), in subsets, permuted, in a 200-row batch."""
    c = _case(7, 200, H=H)
    full_c, full_s = _ours(c, monkeypatch=monkeypatch)
    rng = np.random.default_rng(0)
    for rows in ([0], [4], [199], list(range(3, 19)), list(rng.permutation(200)[:70]), list(rng.permutation(200))):
        oc, os_ = _ours(c, rows=rows, monkeypatch=monkeypatch)
        assert (oc == full_c[rows]).all() and (os_ == full_s[rows]).all()
