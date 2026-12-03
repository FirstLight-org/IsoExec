"""The NVFP4 288 B compressed-KV record (numerics.cuh Q_NVFP4_B16_E4M3) byte for byte: vLLM 0.33's Triton writer
(``rope_quant_insert`` into a 288 B pool) == the CPU statement (reference.compressed_kv_nvfp4_emul) == the paged
writers selecting the format by the pool's record width (``paged_quant_write`` kind 1, ``comp_post``) == row kind 10
(ROW_COMPRESSED_KV_NVFP4: the record, and its BF16 Q/DQ values the trainer stores). The 528 B FP8 path is
unchanged (tests/test_cache_records_gpu.py, tests/test_paged_glue_gpu.py)."""
import pytest
import torch

from isoexec.ops.attention.deepseek_v41_cache_sm100 import ops, paged, reference as ref, spec
from isoexec.ops.attention.deepseek_v41_cache_sm100._extension import extension

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

REC = spec.KV_RECORD_BYTES_NVFP4
TABLE = 8192


def _cfg():
    from ._config import published_config
    return published_config()


def _table():
    return ops.rope_table(_cfg(), 2, TABLE, "cuda")


_TIES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0)


def latents(T, seed):
    """BF16 [T, 512] latents + table rows [T] covering every rounding edge of the record, row category r % 8:
    0 random tiles at magnitudes 2^[-34, 13] (scales clamped at 2^-9, E4M3 subnormal, normal, clamped at 448 with
    saturated codes); 1 all +0; 2 all zeros of random sign; 3 exact e2m1 ties / grid values after the division
    (table row 0: cos 1, sin 0, so the RoPE tiles too); 4 amax = 6 x an E4M3 midpoint (RN-even scales, subnormal and
    normal) or below 6 * 2^-9; 5 large values (448 * 6, beyond, 1e30); 6 random tiles with ~30% +-0 entries in NoPE and
    RoPE dims; 7 random tiles with BF16 subnormal and whole +-0 tiles. T = 1 takes category 6."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((T, 32, 16), generator=g, dtype=torch.float64)
    x = x * torch.exp2(torch.empty((T, 32, 1), dtype=torch.float64).uniform_(-34, 13, generator=g))
    pos = torch.randint(0, TABLE, (T,), generator=g)
    sign = lambda *s: torch.where(torch.rand(s, generator=g) < 0.5, -1.0, 1.0).double()
    for r in range(T):
        cat = 6 if T == 1 else r % 8
        if cat == 1:
            x[r] = 0.0
        elif cat == 2:
            x[r] = torch.zeros(32, 16, dtype=torch.float64) * sign(32, 16)
        elif cat == 3:
            pos[r] = 0
            for t in range(32):
                k = int(torch.randint(-6, 9, (1,), generator=g))
                m = 1 + int(torch.randint(0, 8, (1,), generator=g)) / 8
                S = min(m * 2.0 ** k, 448.0)                         # a normal E4M3 value: rn(6 S fl(1/6)) = S
                vals = torch.tensor(_TIES, dtype=torch.float64)[torch.randint(0, len(_TIES), (16,), generator=g)]
                vals[int(torch.randint(0, 16, (1,), generator=g))] = 6.0
                x[r, t] = vals * S * sign(16)
        elif cat == 4:
            for t in range(32):
                if t % 5 == 4:
                    amax = float(torch.rand(1, generator=g)) * 6 * 2.0 ** -9  # clamped to 2^-9
                else:
                    e = int(torch.randint(-9, 9, (1,), generator=g))
                    mant = int(torch.randint(0, 8, (1,), generator=g))
                    v = (2 * mant + 1) * 2.0 ** (-10) if e < -6 else (1 + (2 * mant + 1) / 16) * 2.0 ** e
                    amax = 6 * min(v, 448.0)
                vals = (torch.rand(16, generator=g, dtype=torch.float64) * 2 - 1) * amax
                vals[int(torch.randint(0, 16, (1,), generator=g))] = amax
                x[r, t] = vals * sign(16)
        elif cat == 5:
            x[r] = torch.randn(32, 16, generator=g, dtype=torch.float64) * 2000
            idx = torch.randint(0, 512, (24,), generator=g)
            x[r].view(-1)[idx] = torch.tensor([2688.0, 2700.0, 1e30, 3000.0, 1e5, 2688.0] * 4, dtype=torch.float64) * sign(24)
        elif cat == 6:
            z = torch.rand(32, 16, generator=g) < 0.3
            x[r][z] = (torch.zeros(32, 16, dtype=torch.float64) * sign(32, 16))[z]
        elif cat == 7:
            x[r, ::3] = torch.randn(11, 16, generator=g, dtype=torch.float64) * 2.0 ** -130
            x[r, 1::7] = torch.zeros(5, 16, dtype=torch.float64) * sign(5, 16)
    return x.reshape(T, 512).to(torch.bfloat16).cuda(), pos.to(torch.int32).cuda()


def vllm_pool(latent, cos, sin, positions, slots, pool):
    """vLLM 0.33's writer (``rope_quant_insert``, the record width selecting ``_rope_quant_insert_nvfp4_kernel``) at
    compress ratio 1 (table row = position) into a copy of ``pool``, viewed as vLLM's [pages, 64, 288] (its block size
    is ``kv_cache.shape[1]``)."""
    M = pytest.importorskip("vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache")
    out = pool.clone()
    cs = torch.cat((cos, sin), 1).contiguous()
    M.rope_quant_insert(latent.contiguous(), positions.long(), cs, out.view(-1, 64, REC), slots.long(), 1)
    return out


def _dest(T, pages, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randperm(pages * 64, generator=g, device="cuda")[:T].long().contiguous()


def decode(records):
    """uint8 [n, 288] -> BF16 [n, 512]: e2m1 * e4m3 scale (exact)."""
    rec = records.long().cpu()
    nib = torch.stack((rec[:, :256] & 15, rec[:, :256] >> 4), -1).reshape(-1, 512)
    mag = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)[nib & 7]
    val = torch.where(nib >= 8, -mag, mag)
    scale = records[:, 256:].cpu().view(torch.float8_e4m3fn).double()
    return (val.view(-1, 32, 16) * scale[..., None]).view(-1, 512).to(torch.bfloat16)


@pytest.mark.parametrize("T", [1, 7, 64, 1000])
def test_reference_equals_vllm_writer(T):
    cos, sin = _table()
    x, pos = latents(T, 100 + T)
    pages = (T + 63) // 64 + 2
    dest = _dest(T, pages, T)
    pool = vllm_pool(x, cos, sin, pos, dest, torch.full((pages, 64, REC), 0xA5, dtype=torch.uint8, device="cuda"))
    records, qdq = ref.compressed_kv_nvfp4_emul(x, cos, sin, pos)
    assert torch.equal(pool.view(-1, REC)[dest].cpu(), records)
    assert torch.equal(decode(records).view(torch.int16), qdq.view(torch.int16))


def test_vllm_writer_at_ratio_2_reads_the_group_start_row():
    """vLLM writes a ratio-2 token at the group's last position p with table row p // 2 * 2 (= the gpos IsoExec
    passes), and skips the other tokens."""
    cos, sin = _table()
    T = 64
    x, pos = latents(T, 7)
    gpos = (pos // 2 * 2).contiguous()
    pages = 3
    dest = _dest(T, pages, 9)
    M = pytest.importorskip("vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache")
    pool = torch.full((pages, 64, REC), 0x5A, dtype=torch.uint8, device="cuda")
    p = (gpos + 1).long()
    p[1::2] -= 1                                                     # even positions: (p + 1) % 2 != 0, not written
    M.rope_quant_insert(x, p, torch.cat((cos, sin), 1).contiguous(), pool, dest, 2)
    records, _ = ref.compressed_kv_nvfp4_emul(x, cos, sin, gpos)
    got = pool.view(-1, REC)[dest].cpu()
    assert torch.equal(got[0::2], records[0::2])
    assert bool((got[1::2] == 0x5A).all())


@pytest.mark.parametrize("T", [1, 7, 64, 1000])
def test_paged_quant_write_288_equals_vllm_and_reference(T):
    cos, sin = _table()
    x, pos = latents(T, 200 + T)
    pages = (T + 63) // 64 + 2
    dest = _dest(T, pages, 50 + T)
    pool0 = torch.full((pages, 64, REC), 0xA5, dtype=torch.uint8, device="cuda")
    pool = pool0.clone()
    extension().paged_quant_write(1, x, None, 0.0, cos, sin, pos, dest, pool)
    assert torch.equal(pool, vllm_pool(x, cos, sin, pos, dest, pool0))          # every byte, untouched rows too
    records, _ = ref.compressed_kv_nvfp4_emul(x, cos, sin, pos)
    assert torch.equal(pool.view(-1, REC)[dest].cpu(), records)
    # a 2-D [rows, 288] pool and dest = -1 rows (skipped): the same record bytes
    flat = torch.full((pages * 64, REC), 0x33, dtype=torch.uint8, device="cuda")
    skip = dest.clone()
    skip[::3] = -1
    extension().paged_quant_write(1, x, None, 0.0, cos, sin, pos, skip, flat)
    keep = skip >= 0
    assert torch.equal(flat[dest[keep]].cpu(), records[keep.cpu()])
    assert bool((flat[dest[~keep]] == 0x33).all())


@pytest.mark.parametrize("T", [1, 7, 64, 1000])
def test_row_kind_10_equals_reference(T):
    cos, sin = _table()
    x, pos = latents(T, 300 + T)
    out = torch.full((T, 512), float("nan"), dtype=torch.bfloat16, device="cuda")
    codes = torch.full((T, REC), 0xFF, dtype=torch.uint8, device="cuda")
    ops.row_op(spec.ROW_COMPRESSED_KV_NVFP4, x, 512, table=(cos, sin), pos=ops.Pos(pos=pos), out=out, codes=codes)
    records, qdq = ref.compressed_kv_nvfp4_emul(x, cos, sin, pos)
    assert torch.equal(out.cpu().view(torch.int16), qdq.view(torch.int16))
    assert torch.equal(codes.cpu(), records)
    # out only (the trainer / non-paged cache): the same values
    out2 = torch.empty_like(out)
    ops.row_op(spec.ROW_COMPRESSED_KV_NVFP4, x, 512, table=(cos, sin), pos=ops.Pos(pos=pos), out=out2)
    assert torch.equal(out2.view(torch.int16), out.view(torch.int16))


@pytest.mark.parametrize("ratio", [2, 4])
@pytest.mark.parametrize("graph_style", [False, True])
@pytest.mark.parametrize("per", [64, 1])
def test_comp_post_288_equals_separate_launches_vllm_and_reference(ratio, graph_style, per):
    """comp_post into a 288 B pool == pool_varlen(wide) + state_update + paged_rows + paged_quant_write kind 1 into
    the same pool (every byte, state, rows), and its records == vLLM's writer and the reference at gpos = cidx * ratio."""
    from .test_paged_glue_gpu import _comp_case
    d = _comp_case(ratio, graph_style, 61 + ratio + 2 * graph_style + per)
    if per == 1:
        d["cbt"] = d["cbt"] * 64
    G = d["gs"].numel()
    g = torch.Generator(device="cuda").manual_seed(5)
    w = torch.rand(512, generator=g, device="cuda") + 0.5
    cos, sin = _table()
    eps = 1e-6
    st_ref = d["state"].clone()
    lat_ref = torch.zeros((G, 512), dtype=torch.bfloat16, device="cuda")
    val_ref = torch.empty(G, dtype=torch.int32, device="cuda")
    cid_ref = torch.empty(G, dtype=torch.int32, device="cuda")
    extension().pool_varlen(d["proj"], d["cu"], d["p0"], st_ref, d["slot"], d["gs"], d["gk"], ratio, w, eps,
                            lat_ref, val_ref, cid_ref, True)
    extension().state_update(d["proj"], d["cu"], d["p0"], st_ref, d["slot"], ratio)
    dest_ref = paged._rows(d["cbt"], d["gs"], cid_ref, val_ref, per)
    gpos_ref = (cid_ref * ratio).to(torch.int32).contiguous()
    pool0 = torch.full((d["cbt"].numel() * 64 + 64, REC), 5, dtype=torch.uint8, device="cuda")
    pool_ref = pool0.clone()
    extension().paged_quant_write(1, lat_ref, None, 0.0, cos, sin, gpos_ref, dest_ref, pool_ref)
    st = d["state"].clone()
    lat = torch.full((G, 512), 3.0, dtype=torch.bfloat16, device="cuda")
    val = torch.empty(G, dtype=torch.int32, device="cuda")
    cid = torch.empty(G, dtype=torch.int32, device="cuda")
    gpos = torch.empty(G, dtype=torch.int32, device="cuda")
    dest = torch.empty(G, dtype=torch.int64, device="cuda")
    pool = pool0.clone()
    extension().comp_post(d["proj"], d["cu"], d["p0"], st, d["slot"], d["gs"], d["gk"], ratio, w, eps, lat, val, cid,
                          gpos, d["cbt"], per, dest, None, None, cos, sin, pool, False)
    assert torch.equal(lat.view(torch.int16), lat_ref.view(torch.int16)) and torch.equal(st, st_ref)
    assert torch.equal(val, val_ref) and torch.equal(cid, cid_ref) and torch.equal(gpos, gpos_ref)
    assert torch.equal(dest, dest_ref)
    assert torch.equal(pool, pool_ref)
    ok = val_ref.bool()
    assert int(ok.sum()) > 0 and int((~ok).sum()) > 0
    assert torch.equal(pool, vllm_pool(lat[ok], cos, sin, gpos[ok], dest[ok], pool0))
    records, _ = ref.compressed_kv_nvfp4_emul(lat[ok], cos, sin, gpos[ok])
    assert torch.equal(pool[dest[ok]].cpu(), records)


def test_record_width_selects_the_format():
    """The same call into a 528 B pool still writes the FP8 record (kind 1), any other width is refused, and the
    window record (kind 0) keeps its 528 B check."""
    cos, sin = _table()
    x, pos = latents(8, 3)
    dest = torch.arange(8, device="cuda", dtype=torch.int64)
    fp8 = torch.zeros((1, 64, spec.KV_RECORD_BYTES), dtype=torch.uint8, device="cuda")
    extension().paged_quant_write(1, x, None, 0.0, cos, sin, pos, dest, fp8)
    from .test_cache_records_gpu import decode_records
    qdq = ops.compressed_kv_qdq(x, (cos, sin), ops.Pos(pos=pos))
    assert torch.equal(decode_records(fp8, dest).view(torch.int16), qdq.view(torch.int16))
    with pytest.raises(RuntimeError):
        extension().paged_quant_write(1, x, None, 0.0, cos, sin, pos, dest,
                                      torch.zeros((1, 64, 300), dtype=torch.uint8, device="cuda"))
    with pytest.raises(RuntimeError):
        extension().paged_quant_write(0, x, torch.ones(512, device="cuda"), 1e-6, cos, sin, pos, dest,
                                      torch.zeros((1, 64, REC), dtype=torch.uint8, device="cuda"))
