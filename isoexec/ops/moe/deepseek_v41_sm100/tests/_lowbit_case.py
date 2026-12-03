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


def codes(ck):
    """The checkpoint-layout operands per expert in stacking order, shared last, as the low-bit MoE trainer takes them
    (``lowbit_training``'s ``codes``: ``((w1, s1), (w3, s3), (w2, s2))``, views of ``ck``)."""
    I = ck["w13"].shape[1] // 2
    out = [((ck["w13"][e, :I], ck["s13"][e, :I]), (ck["w13"][e, I:], ck["s13"][e, I:]), (ck["w2"][e], ck["s2"][e]))
           for e in range(ck["w13"].shape[0])]
    out.append(((ck["sw13"][:I], ck["ss13"][:I // 32]), (ck["sw13"][I:], ck["ss13"][I // 32:]),
                (ck["sw2"], ck["ss2"])))
    return out


def decoded_masters(ck):
    """The exact BF16 decodes of the checkpoint-layout operands (the trainer's masters ``W_deq``): ``gate_up [E + 1, 2I,
    H]``, ``down [E + 1, H, I]``, shared last, on ``ck``'s device (an E2M1 / E4M3 value times a power of two: exact in
    FP32 and in BF16; one expert at a time)."""
    dev = ck["w13"].device
    lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0.0, -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32,
                       device=dev)

    def exact(v):
        out = v.to(torch.bfloat16)
        if not torch.equal(out.float(), v):
            raise AssertionError("the checkpoint's values are not exact in BF16")
        return out

    def fp4(w, s):
        b = w.view(torch.uint8).long()
        v = torch.stack((lut[b & 15], lut[b >> 4]), -1).flatten(-2)          # the low nibble is the even K index
        return exact(v * torch.exp2(s.float() - 127).repeat_interleave(32, -1))

    def fp8(w, s):
        sc = torch.exp2(s.float() - 127).repeat_interleave(32, 0).repeat_interleave(32, 1)
        return exact(w.float() * sc[:w.shape[0], :w.shape[1]])

    E, I2, H = ck["w13"].shape[0], ck["w13"].shape[1], ck["w13"].shape[2] * 2
    gu = torch.empty((E + 1, I2, H), dtype=torch.bfloat16, device=dev)
    dn = torch.empty((E + 1, H, I2 // 2), dtype=torch.bfloat16, device=dev)
    for e in range(E):
        gu[e] = fp4(ck["w13"][e], ck["s13"][e])
        dn[e] = fp4(ck["w2"][e], ck["s2"][e])
    gu[E] = fp8(ck["sw13"], ck["ss13"])
    dn[E] = fp8(ck["sw2"], ck["ss2"])
    return gu, dn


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
