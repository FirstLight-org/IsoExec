"""The low-bit projection's decoded weight (CPU): ``ops.decode_release`` is the FP32 ``ldexp`` decode bit for bit for
every E4M3 code byte under every UE8M0 scale byte, and ``Fp8Linear`` decodes on each call without keeping a copy."""
import torch

from isoexec.ops.mm.deepseek_fp8_sm100 import ops
from isoexec.ops.mm.deepseek_fp8_sm100.linear import Fp8Linear


def _every_code_under_every_scale(n=512, k=512):
    r, c = torch.arange(n)[:, None], torch.arange(k)[None, :]
    codes = (((r % 32) * 32 + c % 32) % 256).to(torch.uint8).view(torch.float8_e4m3fn)     # each 32 x 32 block: all 256
    scale = torch.arange(-(-n // 32) * (k // 32), dtype=torch.int64).remainder(256).to(torch.uint8)
    return codes, scale.view(-(-n // 32), k // 32)                                         # 256 blocks: every byte


def _ldexp(codes, scale):
    e = (scale.int() - 127).repeat_interleave(32, 0)[:codes.shape[0]].repeat_interleave(32, 1)
    return torch.ldexp(codes.float(), e.float()).bfloat16()


def test_decode_release_is_the_ldexp_decode_for_every_code_and_scale_byte():
    codes, scale = _every_code_under_every_scale()
    for n in (512, 500):                                     # whole blocks, and a last block of 20 rows
        got = ops.decode_release(codes[:n], scale.view(torch.float8_e8m0fnu))
        want = _ldexp(codes[:n], scale)
        assert got.dtype == torch.bfloat16 and got.shape == (n, 512)
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    assert torch.equal(ops.Fp8Weight.from_release(codes, scale).dequantized().view(torch.int16),
                       _ldexp(codes, scale).view(torch.int16))


def test_projection_values_are_decoded_per_call_and_never_kept():
    codes, scale = _every_code_under_every_scale(64, 256)
    holder = torch.nn.Module()
    holder.weight = torch.nn.Parameter(codes, requires_grad=False)
    holder.scale = torch.nn.Parameter(scale, requires_grad=False)
    holder.master = torch.nn.Parameter(_ldexp(codes, scale))
    lin = Fp8Linear()
    first, second = lin._values(holder), lin._values(holder)
    assert first.data_ptr() != second.data_ptr()             # a fresh decode each call, no cached copy behind it
    assert torch.equal(first.view(torch.int16), _ldexp(codes, scale).view(torch.int16))
    values = lin.dequant_fn(holder)                          # under autograd: the master receives the gradient
    values.float().sum().backward()
    assert torch.equal(holder.master.grad, torch.ones_like(holder.master))
    assert "_v41_weight_cache" not in holder.__dict__
