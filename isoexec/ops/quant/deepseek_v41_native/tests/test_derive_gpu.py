"""The fused derive kernel (``derive.py``, ``csrc/derive.cu``) == the torch program, byte for byte, on the device.

* every BF16 value at every UE8M0 scale byte: E4M3 codes, E2M1 codes under both sign rules, and their BF16 decodes;
* native's rule at the exported scale == the requantizer (``requant_*``) on the device;
* released tensors (``ISOEXEC_V41_CKPT``): the kernel's derivation from their decode == the stored bytes;
* cost: one MoE layer's local experts at the 3x8 trainer's EP 24 (16 experts of ``[2304, 5120]`` / ``[5120, 2304]``),
  codes (the forward's pack) and ``W_deq`` (the backward), printed.
"""
from __future__ import annotations

import pytest
import torch

from isoexec.ops.quant.deepseek_v41_native import derive as D
from isoexec.ops.quant.deepseek_v41_native import requant

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def same(a, b) -> bool:
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _every_value_at_every_scale(kind):
    """``[255 * 2048, 32]`` BF16: each 2048-row group holds all 65,536 BF16 bit patterns, at scale byte = its group
    (0..254, every finite UE8M0 scale; FP8: 64 blocks of 32 rows per group; FP4: per row)."""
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


def test_cost_of_one_layers_local_experts():
    torch.cuda.set_device(0)
    I, H, n = 2304, 5120, 16
    g = torch.Generator(device="cuda").manual_seed(1)
    ops, outs, vals = [], [], []
    for e in range(n):
        for shape in ((I, H), (I, H), (H, I)):
            master = (torch.randn(*shape, generator=g, device="cuda") * 0.02).bfloat16()
            ops.append(D.Derived.of("fp4", master, requant.export_scale_fp4_1x32(master), True))
            outs.append(torch.empty(D.code_shape("fp4", *shape), dtype=torch.int8, device="cuda"))
            vals.append(torch.empty(shape, dtype=torch.bfloat16, device="cuda"))

    def timed(fn, reps=20):
        fn()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(reps):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / reps

    codes_ms = timed(lambda: D.derive_many(ops, outs, values=False))
    values_ms = timed(lambda: D.derive_many(ops, vals, values=True))
    elems = n * 3 * I * H
    print(f"\n[derive cost] {n} experts x 3 FP4 projections ({elems / 1e6:.0f} M values): codes {codes_ms:.3f} ms "
          f"({elems * 2.5 / codes_ms / 1e9:.0f} GB/s), W_deq {values_ms:.3f} ms ({elems * 4 / values_ms / 1e9:.0f} GB/s)")
    assert codes_ms < 5 and values_ms < 5
