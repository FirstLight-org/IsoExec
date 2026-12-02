"""Portable inputs, hashes and the twin-bundle file format of the heterogeneous class's single-source operators.

Both sides run the same batteries (``ops/*/hetero_*/battery.py``). Inputs come from NumPy's PCG64 stream seeded by
a tag (CPU, then moved to the device), so the Blackwell host regenerates the Hopper host's operands; every bundle
record carries the SHA-256 of its inputs, so a generator difference shows as an input mismatch, not as a kernel
mismatch. A bundle (``oracle/h100_*_isoexec.json``) is written on Hopper through the class's entry points and
compared on Blackwell: the cross-device check of the twin claim.

Hashes are over a tensor's dtype, shape and bytes with every NaN replaced by the dtype's canonical quiet NaN:
which element is NaN is compared, the payload bits of a NaN are not (nothing in the recipes defines them).
"""

from __future__ import annotations

import hashlib
import json
import zlib
from pathlib import Path

import numpy as np
import torch


def seed_of(tag: str) -> int:
    return zlib.crc32(tag.encode())


def normal(tag: str, shape, scale: float = 1.0) -> torch.Tensor:
    """fp32 CPU tensor: PCG64(crc32(tag)) standard normals times ``scale``."""
    g = np.random.Generator(np.random.PCG64(seed_of(tag)))
    return torch.from_numpy(g.standard_normal(tuple(shape), dtype=np.float32) * np.float32(scale))


def bf16(tag: str, shape, scale: float = 1.0, *, specials: bool = True) -> torch.Tensor:
    """bf16 CPU tensor (RNE from the fp32 stream). ``specials`` plants signed zeros and bf16 subnormals."""
    x = normal(tag, shape, scale).to(torch.bfloat16)
    flat = x.view(-1)
    if specials and flat.numel() > 64:
        flat[::997] = -0.0
        flat[13::991] = 0.0
        sub = torch.tensor([1, 2, 5, 7], dtype=torch.int16).view(torch.bfloat16)
        flat[29:33] = sub
        flat[41:45] = -sub
    return x


def all_bf16() -> torch.Tensor:
    """Every bf16 encoding, ``[65536]`` (index = the unsigned bit pattern): the whole domain of a bf16 operand."""
    return torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)


def ints(tag: str, shape, low: int, high: int) -> torch.Tensor:
    g = np.random.Generator(np.random.PCG64(seed_of(tag)))
    return torch.from_numpy(g.integers(low, high, size=tuple(shape), dtype=np.int64))


def bits(t: torch.Tensor) -> torch.Tensor:
    """Integer view (``torch.equal`` on floats calls +0 == -0)."""
    t = t.detach().contiguous()
    return t.view({2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()]) if t.is_floating_point() else t


def same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and bool(torch.equal(bits(a), bits(b)))


def same_values(a: torch.Tensor, b: torch.Tensor) -> bool:
    """``same`` up to NaN payloads: the same elements are NaN and every other element has the same bits.

    For comparisons with a reference evaluated by OTHER code (the CPU, ATen): which bits an invalid operation
    leaves in a NaN is the evaluator's choice and no recipe defines it."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if not a.is_floating_point():
        return bool(torch.equal(a, b))
    na, nb = torch.isnan(a), torch.isnan(b)
    return bool(torch.equal(na, nb)) and bool(torch.equal(bits(a)[~na], bits(b)[~nb]))


def ieee_sqrt(t: torch.Tensor) -> torch.Tensor:
    """Correctly rounded square root of a CPU fp32 / fp64 tensor (NumPy's: the hardware instruction).

    A CPU reference must not call ``torch.sqrt`` / ``torch.rsqrt`` on fp32: ATen's vectorized CPU kernels are not
    correctly rounded (torch 2.14, AVX2: about 16% of fp32 square roots are one ulp off; ``tests/
    test_hetero_corpus_cpu.py`` measures it). Add, subtract, multiply and divide are IEEE there."""
    return torch.from_numpy(np.sqrt(t.detach().cpu().contiguous().numpy()))


def rsqrt_rn(t: torch.Tensor) -> torch.Tensor:
    """Correctly rounded fp32 ``1 / sqrt(x)`` of a CPU fp32 tensor (CUDA's ``__frsqrt_rn``).

    Evaluated in float64 (two rounded operations, error below two fp64 ulps) and rounded to fp32; any value that
    lands within eight fp64 ulps of an fp32 rounding boundary is decided exactly in rational arithmetic."""
    from fractions import Fraction

    x = t.detach().cpu().contiguous().numpy().astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = 1.0 / np.sqrt(x)
        r = y.astype(np.float32)
        ok = np.isfinite(y) & (y > 0) & np.isfinite(r)
        flat_r, flat_y, flat_x, flat_ok = r.reshape(-1), y.reshape(-1), x.reshape(-1), ok.reshape(-1)
        r64 = flat_r.astype(np.float64)
        bounds = [(r64 + np.nextafter(flat_r, np.float32(s) * np.float32(np.inf)).astype(np.float64)) / 2 for s in (-1, 1)]
        near = flat_ok & (np.minimum(np.abs(flat_y - bounds[0]), np.abs(flat_y - bounds[1])) <= 8 * np.spacing(flat_y))
    for i in np.nonzero(near)[0]:
        xf, lo, hi = Fraction(float(flat_x[i])), Fraction(float(bounds[0][i])), Fraction(float(bounds[1][i]))
        # 1/sqrt(x) < b  <=>  b * b * x > 1  (b > 0); an fp32 midpoint cannot be 1/sqrt of an fp32 value's tie
        if lo * lo * xf > 1:
            flat_r[i] = np.nextafter(flat_r[i], np.float32(-np.inf))
        elif not hi * hi * xf > 1:
            flat_r[i] = np.nextafter(flat_r[i], np.float32(np.inf))
    return torch.from_numpy(r).to(torch.float32)


def sha(*tensors: torch.Tensor) -> str:
    """SHA-256 over (dtype, shape, bytes) of each tensor, NaNs canonicalized."""
    h = hashlib.sha256()
    for t in tensors:
        t = t.detach().cpu().contiguous()
        if t.is_floating_point():
            t = torch.where(torch.isnan(t), torch.full_like(t, float("nan")), t)
        h.update(f"{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


def sha_raw(*tensors: torch.Tensor) -> str:
    """SHA-256 over (dtype, shape, bytes) exactly as stored (NaN payloads included): for bit copies."""
    h = hashlib.sha256()
    for t in tensors:
        t = t.detach().cpu().contiguous()
        h.update(f"{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


class Failures(AssertionError):
    pass


class Tally:
    """Counts bitwise checks; ``done`` raises with the first failures."""

    def __init__(self, what: str):
        self.what, self.checks, self.failed = what, 0, []

    def eq(self, got: torch.Tensor, want: torch.Tensor, label: str) -> bool:
        self.checks += 1
        ok = same(got, want)
        if not ok:
            if got.shape == want.shape and got.dtype == want.dtype:
                n = int((bits(got) != bits(want)).sum())
                label = f"{label}: {n}/{got.numel()} elements differ"
            else:
                label = f"{label}: {got.dtype}{tuple(got.shape)} vs {want.dtype}{tuple(want.shape)}"
            self.failed.append(label)
        return ok

    def eqv(self, got: torch.Tensor, want: torch.Tensor, label: str) -> bool:
        """``eq`` up to NaN payloads (:func:`same_values`): for a reference evaluated by other code."""
        self.checks += 1
        ok = same_values(got, want)
        if not ok:
            if got.shape == want.shape and got.dtype == want.dtype:
                both = ~(torch.isnan(got) & torch.isnan(want)) if got.is_floating_point() else torch.ones_like(got, dtype=torch.bool)
                n = int(((bits(got) != bits(want)) & both).sum())
                label = f"{label}: {n}/{got.numel()} elements differ"
            else:
                label = f"{label}: {got.dtype}{tuple(got.shape)} vs {want.dtype}{tuple(want.shape)}"
            self.failed.append(label)
        return ok

    def true(self, cond: bool, label: str) -> bool:
        self.checks += 1
        if not cond:
            self.failed.append(label)
        return bool(cond)

    def done(self, **extra) -> dict:
        if self.failed:
            raise Failures(f"{self.what}: {len(self.failed)} of {self.checks} checks failed; first: {self.failed[:6]}")
        return {"what": self.what, "checks": self.checks, "failed": 0, **extra}


def read_bundle(path: Path) -> dict | None:
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else None


def write_bundle(path: Path, *, suite: str, recipe: dict, records: dict, written_by: str) -> None:
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    from isoexec.ops import _hetero_source as hs

    doc = {"suite": suite, "written_by": written_by, "recipe": recipe,
           "env": {"gpu": gpu, "sm": f"{cap[0]}{cap[1]}", "torch": torch.__version__, "toolkit": hs.toolkit_release()},
           "records": records}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")


def compare_bundle(tally: Tally, bundle: dict | None, records: dict, recipe: dict) -> int:
    """Compare freshly computed ``records`` ({case: {"in": sha, "out": sha}}) with a committed bundle.

    Returns the number of output hashes compared (0 when there is no bundle). A recipe digest or an input hash
    that differs is reported as such: the comparison of outputs would not mean anything."""
    if bundle is None:
        return 0
    tally.true(bundle["recipe"] == recipe, f"twin bundle was written under recipe {bundle['recipe']}, this side binds {recipe}")
    want = bundle["records"]
    tally.true(set(want) == set(records), f"twin bundle cases differ: {sorted(set(want) ^ set(records))[:6]}")
    n = 0
    for case in sorted(set(want) & set(records)):
        if tally.true(want[case]["in"] == records[case]["in"], f"{case}: INPUT hash differs (corpus generator, not the kernel)"):
            tally.true(want[case]["out"] == records[case]["out"], f"{case}: output hash differs from the twin bundle")
            n += 1
    return n


__all__ = ["Failures", "Tally", "all_bf16", "bf16", "bits", "compare_bundle", "ieee_sqrt", "ints", "normal", "read_bundle", "rsqrt_rn", "same", "same_values",
           "seed_of", "sha", "sha_raw", "write_bundle"]
