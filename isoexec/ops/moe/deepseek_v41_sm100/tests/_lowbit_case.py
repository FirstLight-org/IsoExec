"""Inputs and device primitives of the low-bit MegaMoE gates (``test_lowbit_mega_gpu.py``,
``_lowbit_mega_ep_child.py``).

Checkpoint-layout operands: routed E2M1 (random nibbles: every code is a value) with UE8M0 1x32 bytes, shared E4M3 with
UE8M0 32x32 bytes; x BF16; top-k ids distinct per row, in random slot order; FP32 weights."""
from __future__ import annotations

import torch

from isoexec.ops.moe.deepseek_v41_sm100 import lowbit_reference as ref

LIMIT = 10.0


class DevicePrims:
    """``lowbit_reference.CpuPrims``'s interface evaluated on the device by the kernel's own instructions
    (``csrc/lowbit_prims.cu``)."""
    exact = True

    @staticmethod
    def _ext():
        from isoexec.ops.build_cache import build_sm100_extension
        import isoexec.ops.moe.deepseek_v41_sm100.mega_lowbit as ml
        return build_sm100_extension("deepseek_v41_lowbit_prims", ml.__file__, ("lowbit_prims.cu",))

    @classmethod
    def _run(cls, name, x):
        x = x.to(torch.float32)
        return getattr(cls._ext(), name)(x.contiguous().cuda()).cpu().view(x.shape)

    @classmethod
    def ex2(cls, x):
        return cls._run("ex2", x)

    @classmethod
    def rcp(cls, x):
        return cls._run("rcp", x)

    @classmethod
    def expf(cls, x):
        return cls._run("expf", x)


def ckpt(E, H, I, seed, device="cuda", lo=114, hi=125):
    """Checkpoint-layout operands on ``device`` (dict of ``lowbit_reference.moe``)."""
    g = torch.Generator(device=device).manual_seed(seed)
    b = lambda shape, a=0, z=256: torch.randint(a, z, shape, generator=g, device=device, dtype=torch.uint8)  # noqa
    e4m3 = lambda shape: (torch.randn(shape, generator=g, device=device) * 2).to(torch.float8_e4m3fn)  # noqa
    return dict(w13=b((E, 2 * I, H // 2)), s13=b((E, 2 * I, H // 32), lo, hi),
                w2=b((E, H, I // 2)), s2=b((E, H, I // 32), lo, hi),
                sw13=e4m3((2 * I, H)), ss13=b((2 * I // 32, H // 32), lo, hi),
                sw2=e4m3((H, I)), ss2=b((H // 32, I // 32), lo, hi))


def local(ck, rank, world):
    """This rank's routed experts (contiguous map) and the shared expert."""
    E = ck["w13"].shape[0]
    n = E // world
    sl = slice(rank * n, (rank + 1) * n)
    return dict(ck, w13=ck["w13"][sl], s13=ck["s13"][sl], w2=ck["w2"][sl], s2=ck["s2"][sl])


def pack(ck):
    from isoexec.ops.moe.deepseek_v41_sm100 import mega_lowbit
    return mega_lowbit.pack(ck["w13"], ck["s13"], ck["w2"], ck["s2"], ck["sw13"], ck["ss13"], ck["sw2"], ck["ss2"])


def rows(T, H, seed, device="cuda", scale=1.0):
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn(T, H, generator=g, device=device) * scale).to(torch.bfloat16)


def routing(T, E, k, seed, device="cuda", sort=False):
    """Distinct ids per row in random slot order (``sort``: ascending), FP32 weights in [0.075, 1.575)."""
    g = torch.Generator(device=device).manual_seed(seed)
    ids = torch.rand(T, E, generator=g, device=device).topk(k, dim=1).indices
    if sort:
        ids = ids.sort(dim=1).values
    w = (torch.rand(T, k, generator=g, device=device) + 0.05) * 1.5
    return ids.to(torch.int32).contiguous(), w.to(torch.float32).contiguous()


def reference(x, ids, w, ck, prims=DevicePrims, program="native", with_shared=True):
    cpu = {k: v.cpu() for k, v in ck.items()}
    return ref.moe(x.cpu(), ids.cpu().to(torch.int64), w.cpu(), cpu, LIMIT, prims, program, with_shared)


def bits(t):
    return t.contiguous().view(torch.int16)
