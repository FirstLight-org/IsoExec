"""The fused derive kernel (``csrc/derive.cu``) == the torch program, byte for byte, on the device."""
from __future__ import annotations

import pytest
import torch

from isoexec.core.arch import live_device_arch
from isoexec.ops.quant.deepseek_v41_native import derive as D
from isoexec.ops.quant.deepseek_v41_native import requant

pytestmark = pytest.mark.skipif(live_device_arch() != "sm100", reason="needs an SM100 GPU")


def same(a, b) -> bool:
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _every_value_at_every_scale(kind):
    """All 65,536 BF16 bit patterns at each finite UE8M0 scale byte (one 2048-row group per byte)."""
    dev = torch.device("cuda")
    bits = torch.arange(1 << 16, dtype=torch.int32, device=dev).to(torch.int16).view(torch.bfloat16).view(2048, 32)
    master = bits.repeat(255, 1).contiguous()
    group = torch.arange(255, dtype=torch.int32, device=dev).to(torch.uint8)
    scale = (group.repeat_interleave(64) if kind == "fp8" else group.repeat_interleave(2048))[:, None].contiguous()
    return master, scale.view(torch.float8_e8m0fnu)


@pytest.mark.parametrize("kind,native", [("fp8", False), ("fp4", False), ("fp4", True)])
def test_every_bf16_value_at_every_scale(kind, native):
    master, scale = _every_value_at_every_scale(kind)
    got = D.derive_codes([master], [scale], kind, native=native)[0]
    want = D.reference_codes(master, scale, kind, native=native)
    assert same(got, want)
    got = D.derive_values([master], [scale], kind, native=native)[0]
    want = D.reference_values(master, scale, kind, native=native)
    assert same(got, want)


@pytest.mark.parametrize("kind", D.KINDS)
def test_native_rule_at_the_exported_scale_is_the_requantizer_on_the_device(kind):
    g = torch.Generator(device="cuda").manual_seed(4)
    fn = requant.requant_fp8_32x32 if kind == "fp8" else requant.requant_fp4_1x32
    export = requant.export_scale_fp8_32x32 if kind == "fp8" else requant.export_scale_fp4_1x32
    for n, k in ((2304, 5120), (5120, 2304), (96, 512)):
        master = (torch.randn(n, k, generator=g, device="cuda") * 0.02).bfloat16()
        master[0, :64] = -0.0
        codes, scale = fn(master)
        assert same(export(master), scale)
        assert same(D.derive_codes([master], [scale], kind, native=True)[0], codes)


def test_released_tensors_derive_on_the_device():
    from isoexec.ops.quant.deepseek_v41_native.tests import test_derive_cpu as cpu
    files = cpu._weight_map()
    for name in cpu._sampled(files):
        codes, scale = cpu._released(files, name)
        kind = cpu._kind(name)
        codes, scale = codes.cuda(), scale.cuda()
        master = cpu.decode(codes.cpu(), scale.cpu(), kind).cuda()
        assert same(D.derive_codes([master], [scale], kind, native=False)[0], codes), name
        assert same(D.derive_values([master], [scale], kind, native=False)[0], master), name
