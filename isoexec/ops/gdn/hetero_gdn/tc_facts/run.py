"""Device facts under the heterogeneous GDN class's tensor-core chains. One command, on the device under test:

    python -m isoexec.ops.gdn.hetero_gdn.tc_facts.run            # PASS / FAIL per fact; exit status 1 on any FAIL
    python -m isoexec.ops.gdn.hetero_gdn.tc_facts.run --report   # also: fresh start vs seeded(+0), underflow signs

A chain is D[64 x N] = seed + sum over K16 steps of A_s[64 x 16] B_s[16 x N] (bf16 operands, fp32 accumulate).
Two engines evaluate it on host-supplied operands (``kernels/facts.cu``):

* ``mma.sync``: m16n8k16 from explicit fragments; runs on sm_90a and sm_100a. The class's literal reference and
  both decode paths are this instruction.
* ``tcgen05``: the chain protocol of ``kernels/tc.cuh`` as the Blackwell kernels run it (four warps store the seed
  fragment into tensor memory, one thread issues every step with the accumulate predicate set, four warps load the
  result fragment), in the three operand layouts and at three column offsets; sm_100a only.

On an H100 only the mma.sync facts run (the tcgen05 ones are listed as SKIP). The operand corpus comes from a CPU
generator, so both hosts evaluate the same bits. Nothing here is recipe arithmetic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import torch

from isoexec.ops import _hetero_build as hb

HERE = Path(__file__).resolve().parent
KERNELS = HERE / "kernels"
#: the chain primitives: the kernel tree's copy once the tcgen05 realisation is in it, else the one beside facts.cu
TC_HEADER = next(p for p in (HERE.parent / "kernels" / "core_sm90" / "tc.cuh", KERNELS / "tc.cuh") if p.is_file())
FORMS = {"K/K": 0, "K/MN": 1, "MN/K": 2}   # (A, B) operand majors; see kernels/facts.cu
SENTINEL = 0x7FC0DEAD
NEG_ZERO = -0x80000000                      # the int32 view of -0.0
#: tensor-memory lane of accumulator row r for M = 64 (assumption A1 of tc.cuh; the pinned CUTLASS states the same)
LANE_OF_ROW = tuple(32 * (r >> 4) + (r & 15) for r in range(64))


def source_digest() -> str:
    h = hashlib.sha256()
    for p in (KERNELS / "facts.cu", TC_HEADER):
        h.update(p.name.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()[:16]


def device_arch() -> str:
    major = torch.cuda.get_device_capability()[0]
    if major not in (9, 10):
        raise RuntimeError(f"the heterogeneous class has no side for compute capability {major}.x")
    return "sm100" if major == 10 else "sm90"


@lru_cache(None)
def extension(arch: str):
    """Compile and load the fact extension for ``arch`` (no GPU needed to compile or load)."""
    from torch.utils.cpp_extension import load

    version = tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2])
    standard = "c++20" if version >= (2, 11) else "c++17"
    includes = [str(TC_HEADER.parent)]
    if arch == "sm100":
        inc = hb.cutlass_include(arch)
        includes += [str(inc), str(inc.parent / "tools" / "util" / "include")]
    root = os.environ.get(hb.BUILD_DIR_ENV) or os.environ.get("TORCH_EXTENSIONS_DIR") or str(
        Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "torch_extensions")
    out = Path(root).expanduser() / "isoexec" / "hetero" / f"gdn_tc_facts-{arch}-torch-{torch.__version__}-{source_digest()}"
    out.mkdir(parents=True, exist_ok=True)
    with patch.dict(os.environ, {"TORCH_CUDA_ARCH_LIST": hb.ARCHS[arch][1]}):
        return load(name=f"isoexec_hetero_gdn_tc_facts_{arch}", sources=[str(KERNELS / "facts.cu")],
                    build_directory=str(out), extra_include_paths=[p for p in includes if Path(p).is_dir()],
                    extra_cflags=["-O3", f"-std={standard}"], extra_ldflags=["-lcuda"],
                    extra_cuda_cflags=hb.cuda_flags(arch, standard, (f"-DGDN_TC_FACTS_TCGEN05={int(arch == 'sm100')}",)),
                    verbose=os.environ.get(hb.VERBOSE_ENV) == "1")


# ------------------------------------------------------------------------------------------------- operands
KINDS = ("normal", "wide", "tiny", "cancel", "sparse")
SEEDS = ("+0", "-0", "normal", "wide")


def _spread(x, g, lo=-40, hi=40):
    return x * torch.pow(2.0, torch.randint(lo, hi + 1, x.shape, generator=g).float())


def operands(kind: str, cases: int, steps: int, n: int, seed: int):
    """bf16 ``A [cases][steps][64][16]`` and ``B [cases][steps][16][n]`` (CPU; the same bits on every host)."""
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(cases, steps, 64, 16, generator=g)
    B = torch.randn(cases, steps, 16, n, generator=g)
    if kind == "wide":            # products across 2^-80 .. 2^80
        A, B = _spread(A, g), _spread(B, g)
    elif kind == "tiny":          # products near 2^-140: fp32 subnormal sums
        A, B = A * 2.0 ** -70, B * 2.0 ** -70
    elif kind == "cancel":        # the second eight products of a step cancel the first eight exactly
        A[..., 8:] = A[..., :8]
        B[:, :, 8:, :] = -B[:, :, :8, :]
    elif kind == "sparse":        # half the operands are zeros of either sign
        for X in (A, B):
            zero = torch.rand(X.shape, generator=g) < 0.5
            sign = torch.where(torch.rand(X.shape, generator=g) < 0.5, -1.0, 1.0)
            X.copy_(torch.where(zero, 0.0 * sign, X))
    elif kind == "ints":          # every partial sum is exact, whatever the order
        A = torch.randint(-4, 5, A.shape, generator=g).float()
        B = torch.randint(-4, 5, B.shape, generator=g).float()
    elif kind != "normal":
        raise ValueError(kind)
    return A.to(torch.bfloat16).contiguous(), B.to(torch.bfloat16).contiguous()


def seeds(kind: str, cases: int, n: int, seed: int):
    g = torch.Generator().manual_seed(seed + 7919)
    if kind == "+0":
        return torch.zeros(cases, 64, n, dtype=torch.float32, device="cpu")
    if kind == "-0":
        return -torch.zeros(cases, 64, n, dtype=torch.float32, device="cpu")
    if kind == "ints":
        return torch.randint(-64, 65, (cases, 64, n), generator=g).float()
    x = torch.randn(cases, 64, n, generator=g)
    return _spread(x, g, -60, 60) if kind == "wide" else x


def bits(x):
    return x.contiguous().view(torch.int32)


# -------------------------------------------------------------------------------------------------- engines
class Mma:
    name, tc = "mma.sync", False

    def __init__(self, ext):
        self.ext = ext

    def chain(self, A, B, seed):
        dev = torch.device("cuda")
        return bits(self.ext.mma_chain(A.to(dev), B.to(dev), seed.to(dev), B.shape[-1], A.shape[1])).cpu()


class Tc:
    tc = True

    def __init__(self, ext, form: str, col0: int):
        self.ext, self.form, self.col0, self.name = ext, FORMS[form], col0, f"tcgen05 {form} @col {col0}"
        self.fragment = {"chains": 0, "elements": 0, "failure": None}

    def both(self, A, B, seed, fresh=False):
        """(result through the fragment loads, raw lane image), CPU int32."""
        dev = torch.device("cuda")
        out, raw = self.ext.tc_chain(A.to(dev), B.to(dev), seed.to(dev), B.shape[-1], A.shape[1], self.form, fresh, self.col0)
        return out.cpu(), raw.cpu()

    def raw(self, A, B, seed, fresh=False):
        return self.both(A, B, seed, fresh)[1]

    def chain(self, A, B, seed, fresh=False):
        """What the kernels see (fragment loads); every call also checks it against the lane image under A1."""
        out, raw = self.both(A, B, seed, fresh)
        by_lane = raw[:, list(LANE_OF_ROW), :].contiguous()
        self.fragment["chains"] += out.shape[0]
        self.fragment["elements"] += out.numel()
        if self.fragment["failure"] is None and not torch.equal(out, by_lane):
            self.fragment["failure"] = first_difference(out, by_lane, A, B, seed)
        return out


def _hex16(t):
    return " ".join(f"{v & 0xFFFF:04x}" for v in t.contiguous().view(torch.int16).tolist())


def first_difference(got, want, A, B, seed) -> str:
    """The failing operands of the first differing element, as bit patterns."""
    bad = (got != want).nonzero()
    c, r, col = bad[0].tolist()
    lines = [f"{len(bad)} of {got.numel()} elements differ; first at case {c} row {r} col {col}: "
             f"got {got[c, r, col].item() & 0xFFFFFFFF:08x} want {want[c, r, col].item() & 0xFFFFFFFF:08x} "
             f"seed {bits(seed)[c, r, col].item() & 0xFFFFFFFF:08x}"]
    for s in range(A.shape[1]):
        lines.append(f"    step {s}: A[row, 0..15] = {_hex16(A[c, s, r])} | B[0..15, col] = {_hex16(B[c, s, :, col])}")
    return "\n".join(lines)


class Facts:
    def __init__(self, out=sys.stdout):
        self.rows, self.out = [], out

    def _say(self, status, fact, engine, text):
        print(f"{status:6s} {fact:34s} [{engine}] {text}", file=self.out, flush=True)

    def check(self, fact, engine, got, want, A, B, seed, tally):
        key = (fact, engine)
        t = tally.setdefault(key, {"elements": 0, "chains": 0, "failure": None})
        t["elements"] += got.numel()
        t["chains"] += got.shape[0]
        if t["failure"] is None and not torch.equal(got, want):
            t["failure"] = first_difference(got, want, A, B, seed)

    def close(self, tally):
        for (fact, engine), t in tally.items():
            ok = t["failure"] is None
            self._say("PASS" if ok else "FAIL", fact, engine, f"chains={t['chains']} elements={t['elements']}"
                      + ("" if ok else "\n    " + t["failure"]))
            self.rows.append({"fact": fact, "engine": engine, "ok": ok, "chains": t["chains"], "elements": t["elements"]})

    def note(self, status, fact, engine, text, **row):
        self._say(status, fact, engine, text)
        self.rows.append({"fact": fact, "engine": engine, "ok": None, "status": status, **row})


def _widths(engine):
    return (16, 32, 64, 128) if engine.tc else (16, 128)


# ---------------------------------------------------------------------------------------------------- facts
def fact_tmem_roundtrip(f, engine, cases):
    """tcgen05.st then tcgen05.ld returns the stored bits (any pattern), in the lanes the chain owns and beside them."""
    tally = {}
    for n in _widths(engine):
        g = torch.Generator().manual_seed(11 + n)
        seed = torch.randint(-2 ** 31, 2 ** 31 - 1, (cases, 64, n), generator=g, dtype=torch.int64).to(torch.int32)
        seed[0, :, 0::4], seed[0, :, 1::4] = 0, NEG_ZERO
        seed = seed.view(torch.float32)
        A = torch.zeros(cases, 0, 64, 16, dtype=torch.bfloat16, device="cpu")
        B = torch.zeros(cases, 0, 16, n, dtype=torch.bfloat16, device="cpu")
        out, raw = engine.both(A, B, seed)
        f.check("tmem.roundtrip", engine.name, raw[:, list(LANE_OF_ROW), :].contiguous(), bits(seed), A, B, seed, tally)
        f.check("tmem.roundtrip.fragment", engine.name, out, bits(seed), A, B, seed, tally)
        other = [lane for lane in range(128) if lane not in LANE_OF_ROW]
        beside = raw[:, other, :].contiguous()
        f.check("tmem.roundtrip.unowned_lanes", engine.name, beside, torch.full_like(beside, SENTINEL), A, B,
                torch.zeros(cases, 64, n, dtype=torch.float32, device="cpu"), tally)
    f.close(tally)


def fact_layout(f, engine, cases):
    """Row r, column c and k position of every operand layout, on sums that are exact in any order."""
    tally = {}
    for n in _widths(engine):
        A = torch.zeros(16, 1, 64, 16, dtype=torch.float32, device="cpu")
        B = torch.zeros(16, 1, 16, n, dtype=torch.float32, device="cpu")
        for k in range(16):
            A[k, 0, :, k] = torch.arange(1, 65).float()
            B[k, 0, k, :] = torch.arange(1, n + 1).float()
        A, B = A.to(torch.bfloat16), B.to(torch.bfloat16)
        seed = torch.zeros(16, 64, n, dtype=torch.float32, device="cpu")
        want = bits(torch.arange(1, 65).float()[:, None] * torch.arange(1, n + 1).float()[None, :]).expand(16, 64, n)
        got = engine.chain(A, B, seed)
        f.check("layout.rows_cols", engine.name, got, want.contiguous(), A, B, seed, tally)
        if engine.tc and not torch.equal(got, want):
            raw = engine.raw(A, B, seed)[0, :, 0].view(torch.float32)
            where = {r: [lane for lane in range(128) if raw[lane].item() == r + 1] for r in (0, 1, 15, 16, 17, 32, 48, 63)}
            f.note("INFO", "layout.rows_cols.lane_map", engine.name, f"n={n} lanes holding rows (column 0): {where}")
        for steps in (1, 2, 3, 4):
            A, B = operands("ints", cases, steps, n, 100 + steps)
            seed = seeds("ints", cases, n, 100 + steps)
            exact = seed.double() + torch.einsum("csmk,cskn->cmn", A.double(), B.double())
            f.check("layout.exact_sums", engine.name, engine.chain(A, B, seed), bits(exact.float()), A, B, seed, tally)
    f.close(tally)


def fact_step_equals_mma(f, engine, mma, cases):
    """One accumulating tcgen05 step is one mma.sync m16n8k16 step on the same accumulator (A3), chains of 1-4."""
    tally = {}
    for n in _widths(engine):
        for i, kind in enumerate(KINDS):
            for j, sk in enumerate(SEEDS):
                for steps in (1, 2, 3, 4):
                    A, B = operands(kind, cases, steps, n, 1000 + 97 * i + 13 * j + steps)
                    seed = seeds(sk, cases, n, 2000 + 97 * i + 13 * j + steps)
                    f.check("step.equals_mma_sync", engine.name, engine.chain(A, B, seed), mma.chain(A, B, seed), A, B, seed, tally)
    f.close(tally)


def fact_swap(f, engine, cases):
    """Exchanging the operand roles gives the transpose bit for bit, from +0 and from a computed seed."""
    tally = {}
    for i, kind in enumerate(("normal", "wide", "sparse")):
        for sk in ("+0", "normal"):
            for steps in (1, 4):
                A, B = operands(kind, cases, steps, 64, 3000 + 31 * i + steps)
                seed = seeds(sk, cases, 64, 3100 + 31 * i + steps)
                plain = engine.chain(A, B, seed)
                At, Bt, st = B.transpose(2, 3).contiguous(), A.transpose(2, 3).contiguous(), seed.transpose(1, 2).contiguous()
                swapped = engine.chain(At, Bt, st).transpose(1, 2).contiguous()
                f.check("swap.is_the_transpose", engine.name, swapped, plain, A, B, seed, tally)
    f.close(tally)


def _extremes(shape, g):
    pick = torch.randint(0, 4, shape, generator=g)
    table = torch.tensor([3.3895e38, -3.3895e38, 1.1755e-38, -1.1755e-38])
    return table[pick]


def fact_zero_pair(f, engine, cases):
    """A product whose one factor is +0 contributes nothing, whatever finite value the other factor has."""
    tally = {}
    for n in _widths(engine):
        for sk in ("+0", "normal"):
            for side in ("A", "B"):
                g = torch.Generator().manual_seed(4000 + n + (side == "B"))
                A, B = operands("normal", cases, 4, n, 4000 + n)
                A, B = A.float(), B.float()
                gone = torch.rand(cases, 4, 16, generator=g) < 0.5          # k slots whose `side` factor is +0
                if side == "A":
                    A = torch.where(gone[:, :, None, :], 0.0, A)
                    B2 = torch.where(gone[:, :, :, None], _extremes(B.shape, g), B)
                    pair = (A, B), (A, B2)
                else:
                    B = torch.where(gone[:, :, :, None], 0.0, B)
                    A2 = torch.where(gone[:, :, None, :], _extremes(A.shape, g), A)
                    pair = (A, B), (A2, B)
                seed = seeds(sk, cases, n, 4100 + n)
                (a1, b1), (a2, b2) = [(x.to(torch.bfloat16).contiguous(), y.to(torch.bfloat16).contiguous()) for x, y in pair]
                f.check("zero_pair.partner_is_irrelevant", engine.name, engine.chain(a2, b2, seed), engine.chain(a1, b1, seed),
                        a2, b2, seed, tally)
    f.close(tally)


def fact_zero_step(f, engine, cases):
    """A step whose A slice (or B slice) is +0 leaves an accumulator that is not -0 unchanged: executing the step
    and skipping it give the same bits (trailing steps from any seed but -0; leading steps from +0)."""
    tally = {}
    for n in _widths(engine):
        for i, kind in enumerate(("normal", "wide")):
            for sk in ("+0", "normal", "wide"):
                for side in ("A", "B"):
                    for z in (1, 2, 3):
                        A, B = operands(kind, cases, 4, n, 5000 + 17 * i + z)
                        seed = seeds(sk, cases, n, 5100 + 17 * i + z)
                        (A if side == "A" else B)[:, 4 - z:] = 0.0
                        f.check("zero_step.trailing_can_be_skipped", engine.name, engine.chain(A, B, seed),
                                engine.chain(A[:, :4 - z].contiguous(), B[:, :4 - z].contiguous(), seed), A, B, seed, tally)
                        if sk == "+0":
                            A, B = operands(kind, cases, 4, n, 5200 + 17 * i + z)
                            (A if side == "A" else B)[:, :z] = 0.0
                            f.check("zero_step.leading_can_be_skipped", engine.name, engine.chain(A, B, seed),
                                    engine.chain(A[:, z:].contiguous(), B[:, z:].contiguous(), seed), A, B, seed, tally)
    f.close(tally)


def _zero_products(pattern: str, cases, steps, n, seed):
    if pattern == "all -0":      # (-1) * (+0)
        A = -torch.ones(cases, steps, 64, 16, dtype=torch.float32, device="cpu")
        B = torch.zeros(cases, steps, 16, n, dtype=torch.float32, device="cpu")
    elif pattern == "all +0":
        A = torch.zeros(cases, steps, 64, 16, dtype=torch.float32, device="cpu")
        B = torch.zeros(cases, steps, 16, n, dtype=torch.float32, device="cpu")
    elif pattern == "+0 coefficients":   # the decode step past the row: +0 coefficients, finite values of either sign
        _, B = operands("normal", cases, steps, n, seed)
        return torch.zeros(cases, steps, 64, 16, dtype=torch.bfloat16, device="cpu"), B
    else:
        return operands(pattern, cases, steps, n, seed)
    return A.to(torch.bfloat16), B.to(torch.bfloat16)


def fact_no_neg_zero(f, engine, cases):
    """An executed step never returns -0: not from a +0 or a -0 accumulator, not when every product is -0, not
    when the products cancel exactly."""
    tally = {}
    for n in _widths(engine):
        for pattern in ("all -0", "all +0", "+0 coefficients", "cancel", "sparse"):
            for sk in ("+0", "-0"):
                for steps in (1, 4):
                    A, B = _zero_products(pattern, cases, steps, n, 6000 + steps)
                    seed = seeds(sk, cases, n, 0)
                    got = engine.chain(A, B, seed)
                    f.check("no_neg_zero.after_an_executed_step", engine.name, got, torch.where(got == NEG_ZERO, 0, got), A, B, seed, tally)
    f.close(tally)


def fact_placement(f, engine, cases):
    """Which CTA evaluates a chain, and in which launch, does not enter its bits."""
    tally = {}
    for n in _widths(engine):
        A, B = operands("wide", 1, 4, n, 7000 + n)
        seed = seeds("normal", 1, n, 7000 + n)
        A, B, seed = A.expand(cases, -1, -1, -1).contiguous(), B.expand(cases, -1, -1, -1).contiguous(), seed.expand(cases, -1, -1).contiguous()
        got = engine.chain(A, B, seed)
        f.check("placement.cta", engine.name, got, got[:1].expand_as(got).contiguous(), A, B, seed, tally)
        f.check("placement.launch", engine.name, engine.chain(A, B, seed), got, A, B, seed, tally)
    f.close(tally)


# --------------------------------------------------------------------------------------------------- report
def report_underflow(f, engine, cases):
    """Measured, not relied on: does a step whose products are all negative and underflow fp32 return -0?"""
    for n in (16, 128):
        A = torch.full((cases, 1, 64, 16), -(2.0 ** -80), dtype=torch.float32, device="cpu").to(torch.bfloat16)
        B = torch.full((cases, 1, 16, n), 2.0 ** -80, dtype=torch.float32, device="cpu").to(torch.bfloat16)
        for sk in ("+0", "-0"):
            got = engine.chain(A, B, seeds(sk, cases, n, 0))
            values = sorted({v & 0xFFFFFFFF for v in got.unique().tolist()})
            f.note("REPORT", "underflow.negative_products", engine.name,
                   f"n={n} seed={sk} elements={got.numel()} neg_zero={(got == NEG_ZERO).sum().item()} "
                   f"values={[f'{v:08x}' for v in values[:4]]}", elements=got.numel(), neg_zero=(got == NEG_ZERO).sum().item())


def report_fresh(f, engine, mma, cases):
    """Measured, not relied on by the class: the accumulate-off first step against the stored +0 seed. The all-(-0)
    row is the cross-check the heterogeneous GEMM and attention recipes leave open."""
    for n in (16, 128):
        for pattern in ("all -0", "all +0", "+0 coefficients", "cancel", "sparse", "normal", "wide", "tiny"):
            for steps in (1, 4):
                A, B = _zero_products(pattern, cases, steps, n, 8000 + steps)
                zero = seeds("+0", cases, n, 0)
                fresh, seeded, ref = engine.chain(A, B, zero, fresh=True), engine.chain(A, B, zero), mma.chain(A, B, zero)
                d = fresh != seeded
                text = (f"n={n} steps={steps} products={pattern!r} elements={fresh.numel()} fresh!=seeded(+0): {d.sum().item()} "
                        f"fresh!=mma.sync(+0): {(fresh != ref).sum().item()} fresh -0: {(fresh == NEG_ZERO).sum().item()} "
                        f"fresh still sentinel: {(fresh == SENTINEL).sum().item()}")
                if d.any():
                    c, r, col = d.nonzero()[0].tolist()
                    text += (f" e.g. case {c} row {r} col {col}: fresh {fresh[c, r, col].item() & 0xFFFFFFFF:08x} "
                             f"seeded {seeded[c, r, col].item() & 0xFFFFFFFF:08x}")
                f.note("REPORT", "fresh_vs_seeded_plus_zero", engine.name, text, products=pattern, n=n, steps=steps,
                       elements=fresh.numel(), differ=d.sum().item())


TC_ONLY = ("tmem.roundtrip", "tmem.fragment_is_the_mma_layout", "step.equals_mma_sync", "fresh_vs_seeded_plus_zero (--report)")


def fact_packed_rn(f, ext):
    """core_sm100's packed narrowing: cvt.rn.bf16x2.f32 is two scalar RN narrowings (rn, __float2bfloat16_rn)
    on every fp32 bit pattern, in both halves (2^33 comparisons). Not a chain fact; any sm_80+ device."""
    bad = ext.packed_rn(torch.cuda.current_device())
    ok = bad == 0
    f._say("PASS" if ok else "FAIL", "cvt.bf16x2_is_two_rn", "cvt", f"words=2^32 halves=2^33 differing={bad}")
    f.rows.append({"fact": "cvt.bf16x2_is_two_rn", "engine": "cvt", "ok": ok, "elements": 2 ** 33, "differing": bad})


def run(report: bool = False, cases: int = 16, out=sys.stdout) -> dict:
    arch = device_arch()
    ext = extension(arch)
    f = Facts(out)
    mma = Mma(ext)
    engines = [mma] + ([Tc(ext, form, col0) for form, col0 in zip(FORMS, (0, 128, 384))] if ext.has_tcgen05() else [])
    print(f"device {torch.cuda.get_device_name()} ({arch}); sources {source_digest()}; engines {[e.name for e in engines]}",
          file=out, flush=True)
    for engine in engines:
        if engine.tc:
            fact_tmem_roundtrip(f, engine, cases)
        fact_layout(f, engine, cases)
        if engine.tc:
            fact_step_equals_mma(f, engine, mma, cases)
        fact_swap(f, engine, cases)
        fact_zero_pair(f, engine, cases)
        fact_zero_step(f, engine, cases)
        fact_no_neg_zero(f, engine, cases)
        fact_placement(f, engine, cases)
        if engine.tc:   # every chain above was read both ways
            t = engine.fragment
            f.close({("tmem.fragment_is_the_mma_layout", engine.name): t})
        if report:
            report_underflow(f, engine, cases)
            if engine.tc:
                report_fresh(f, engine, mma, cases)
    fact_packed_rn(f, ext)
    if not ext.has_tcgen05():
        for name in TC_ONLY:
            f.note("SKIP", name, "tcgen05", f"needs an sm_100a device; this is {arch}")
    failed = [r for r in f.rows if r["ok"] is False]
    summary = {"device": torch.cuda.get_device_name(), "arch": arch, "sources": source_digest(), "cases": cases,
               "passed": sum(r["ok"] is True for r in f.rows), "failed": len(failed),
               "tcgen05": bool(ext.has_tcgen05()), "rows": f.rows}
    print("TC_FACTS " + json.dumps({k: v for k, v in summary.items() if k != "rows"}), file=out, flush=True)
    print("RESULT " + ("FAIL: " + ", ".join(f"{r['fact']} [{r['engine']}]" for r in failed) if failed else "PASS"),
          file=out, flush=True)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--report", action="store_true", help="also print the measurements nothing relies on")
    ap.add_argument("--cases", type=int, default=16, help="chains per configuration")
    ap.add_argument("--json", type=Path, help="write every row to this file")
    args = ap.parse_args(argv)
    summary = run(args.report, args.cases)
    if args.json:
        args.json.write_text(json.dumps(summary, indent=1))
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
