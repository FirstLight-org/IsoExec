"""The TF32 fn (DeepSeek-V4.1's native mHC precision, ``pieces=2``): the kernel reads the FP32 fn rounded to TF32 to
nearest even (``tf32_fn``, as native's kind::tf32 MMA does), so it equals the three-piece projection of ``tf32_fn(fn)``
bit for bit; one-hot rows read single weights back; and it keeps the projection's relations: rows independent of the
batch (subset / permutation), the CTA-group count, and repeat."""
import pytest
import torch

from isoexec.core.arch import live_device_arch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or live_device_arch() != "sm100",
                                reason="needs a leased SM100 GPU")

from isoexec.ops.residual.mhc_sm100.ops import split_proj, split_tail, tf32_fn  # noqa: E402

H = 5120


def _bits(t):
    return t.contiguous().view(torch.int32)


def _inputs(T, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(T, 4, H, generator=g, device="cuda") * 2).bfloat16()
    fn = torch.randn(24, 4 * H, generator=g, device="cuda") * 0.01
    return x, fn


def _crafted_fn(seed):
    """fp32 fn whose low 13 bits sweep every rounding case: below / at / above the half, ties on even and odd."""
    _, fn = _inputs(1, seed)
    u = fn.view(torch.int32).clone()
    low = torch.tensor([0x0000, 0x0FFF, 0x1000, 0x1001, 0x1FFF, 0x0001], device="cuda", dtype=torch.int32)
    u = (u & ~0x1FFF) | low[torch.arange(u.numel(), device="cuda").view(u.shape) % 6]
    u[:, 1::12] ^= 0x2000                                   # ties with an odd TF32 last bit
    return u.view(torch.float32)


def test_tf32_fn_rounds_to_nearest_even():
    f = torch.tensor([1 + 2.0 ** -11, 1 + 3 * 2.0 ** -11, -(1 + 2.0 ** -11), 1 + 2.0 ** -11 + 2.0 ** -23,
                      1 + 2.0 ** -11 - 2.0 ** -23], dtype=torch.float32)
    assert tf32_fn(f).tolist() == [1.0, 1 + 2.0 ** -9, -1.0, 1 + 2.0 ** -10, 1.0]
    _, fn = _inputs(1, 0)
    t = tf32_fn(fn)
    assert torch.equal(_bits(t) & 0x1FFF, torch.zeros_like(_bits(t)))
    assert (t - fn).abs().max() <= fn.abs().max() * 2.0 ** -11


def test_one_hot_rows_read_the_kernels_tf32_weight():
    """A one-hot row's slice partial is the single product 1 * fn[j, k]: the kernel's TF32 read of each weight."""
    fn = _crafted_fn(1)
    ks = torch.arange(0, 4 * H, 97, device="cuda")
    x = torch.zeros(ks.numel(), 4 * H, device="cuda")
    x[torch.arange(ks.numel()), ks] = 1.0
    ws = split_proj(x.view(-1, 4, H).bfloat16(), fn, pieces=2)          # [32, T, 32]: 24 projections, sumsq, pad
    slice_of = (ks % H) // (H // 32)
    got = ws[slice_of, torch.arange(ks.numel()), :24]
    assert torch.equal(_bits(got), _bits(tf32_fn(fn)[:, ks].t().contiguous()))


@pytest.mark.parametrize("T", [1, 7, 64, 300, 2048])
def test_two_pieces_equal_three_pieces_of_the_tf32_weight(T):
    x, _ = _inputs(T, T)
    fn = _crafted_fn(T)
    t = tf32_fn(fn)
    want = split_proj(x, t, pieces=3)
    assert torch.equal(_bits(split_proj(x, t, pieces=2)), _bits(want))
    assert torch.equal(_bits(split_proj(x, fn, pieces=2)), _bits(want))   # the kernel rounds the raw fp32 fn


@pytest.mark.parametrize("T", [1, 33, 1024])
def test_split_forward_two_pieces_is_the_tf32_weights_split(T):
    from isoexec.ops.residual.mhc_sm100.ops import split_forward
    x, _ = _inputs(T, T + 1)
    fn = _crafted_fn(T)
    scale = torch.tensor([0.5, 0.7, 0.9], device="cuda")
    base = torch.randn(24, device="cuda") * 0.1
    pre = torch.rand(T, 4, device="cuda")
    kw = dict(rms_eps=1e-20, eps=1e-6, iters=20, collapse="shifted", shifted_pre=pre, stats=True)
    got = split_forward(x, fn, scale, base, pieces=2, **kw)
    want = split_forward(x, tf32_fn(fn), scale, base, **kw)
    flat = lambda o: [o[0], o[1], o[2], o[3], *o[4]]                    # noqa: E731
    assert all(torch.equal(a.view(torch.int16 if a.dtype == torch.bfloat16 else torch.int32),
                           b.view(torch.int16 if b.dtype == torch.bfloat16 else torch.int32))
               for a, b in zip(flat(got), flat(want)))
    exact = split_forward(x, fn, scale, base, **kw)
    assert not torch.equal(_bits(exact[0]), _bits(got[0]))             # the TF32 read is a different (native) value


def test_batch_groups_and_repeat_invariance():
    x, fn = _inputs(513, 3)
    t = tf32_fn(fn)
    full = split_proj(x, t, pieces=2)
    perm = torch.randperm(513, device="cuda")
    assert torch.equal(_bits(split_proj(x[perm], t, pieces=2)), _bits(full[:, perm]))
    assert torch.equal(_bits(split_proj(x[100:117], t, pieces=2)), _bits(full[:, 100:117]))
    for groups in (1, 3, 16):
        assert torch.equal(_bits(split_proj(x, t, pieces=2, groups=groups)), _bits(full))
    assert torch.equal(_bits(split_proj(x, t, pieces=2)), _bits(full))
    scale = torch.tensor([0.5, 0.7, 0.9], device="cuda")
    base = torch.randn(24, device="cuda") * 0.1
    a = split_tail(full, scale, base, rms_eps=1e-20, eps=1e-6, iters=20)
    b = split_tail(full[:, perm].contiguous(), scale, base, rms_eps=1e-20, eps=1e-6, iters=20)
    assert all(torch.equal(_bits(u[perm]), _bits(v)) for u, v in zip(a, b))
