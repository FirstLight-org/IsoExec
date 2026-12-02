"""Portable test inputs and output hashing for the heterogeneous kernels.

Inputs are generated with NumPy's PCG64 and converted to BF16 by explicit bit
arithmetic (round-to-nearest-even), so the bytes are identical on every host and
every torch version. Every result record carries the SHA256 of its input bytes;
a cross-device comparison is only meaningful when those agree.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from dataclasses import dataclass, field

import numpy as np

# ----------------------------------------------------------------------------- BF16 bits


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """FP32 -> BF16 bits, round to nearest even; NaN -> canonical 0x7fc0."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    rounded = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    nan = np.isnan(x)
    rounded[nan] = 0x7FC0
    return rounded


def bf16_bits_to_f32(b: np.ndarray) -> np.ndarray:
    return (b.astype(np.uint32) << 16).view(np.float32)


def bf16_bits(shape, seed: int, kind: str = "normal", scale: float = 1.0) -> np.ndarray:
    """Deterministic BF16 tensor as uint16 bits.

    kind:
      normal      N(0, scale^2)
      uniform     U(-scale, scale)
      wide        N(0,1) * 2^U{-12,12}   (wide exponent spread, cancellation)
      outlier     normal plus 0.1% entries at +-64*scale (stresses max / rescale)
      zeros_neg   normal with 5% exact +0 and 5% -0 (signed-zero paths)
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    n = int(np.prod(shape))
    if kind == "normal":
        x = rng.standard_normal(n, dtype=np.float32) * np.float32(scale)
    elif kind == "uniform":
        x = (rng.random(n, dtype=np.float32) * 2 - 1) * np.float32(scale)
    elif kind == "wide":
        e = rng.integers(-12, 13, n).astype(np.float32)
        x = rng.standard_normal(n, dtype=np.float32) * np.exp2(e).astype(np.float32)
    elif kind == "outlier":
        x = rng.standard_normal(n, dtype=np.float32) * np.float32(scale)
        idx = rng.choice(n, max(1, n // 1000), replace=False)
        x[idx] = np.float32(64 * scale) * np.sign(rng.standard_normal(idx.size)).astype(np.float32)
    elif kind == "zeros_neg":
        x = rng.standard_normal(n, dtype=np.float32) * np.float32(scale)
        sel = rng.random(n)
        x[sel < 0.05] = 0.0
        x[(sel >= 0.05) & (sel < 0.10)] = -0.0
    else:
        raise ValueError(kind)
    return f32_to_bf16_bits(x.astype(np.float32)).reshape(shape)


def to_torch_bf16(bits: np.ndarray, device="cuda"):
    import torch

    t = torch.from_numpy(bits.astype(np.int16, copy=False).copy()).view(torch.bfloat16)
    return t.to(device)


# ----------------------------------------------------------------------------- hashing


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def tensor_sha256(t) -> str:
    """SHA256 of a tensor's raw bytes (contiguous, on CPU)."""
    import torch

    t = t.detach().contiguous().cpu()
    if t.dtype == torch.bfloat16:
        t = t.view(torch.int16)
    return sha256_bytes(t.numpy().tobytes())


def array_sha256(a: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(a).tobytes())


# ----------------------------------------------------------------------------- run metadata


def environment() -> dict:
    env = {"host": platform.node(), "python": platform.python_version()}
    try:
        import torch

        env["torch"] = torch.__version__
        env["torch_cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            env["gpu"] = p.name
            env["sm"] = f"{p.major}{p.minor}"
            env["sm_count"] = p.multi_processor_count
    except Exception as e:  # pragma: no cover
        env["torch_error"] = repr(e)
    for cmd, key in ((["nvcc", "--version"], "nvcc"),
                     (["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], "driver"),
                     (["git", "rev-parse", "HEAD"], "git_head")):
        try:
            env[key] = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip().splitlines()[-1]
        except Exception:
            env[key] = None
    env["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    return env


@dataclass
class ResultFile:
    """`results/<arch>/<run-id>/<suite>.json`: {"env":..., "records": {case_id: {...}}}."""

    suite: str
    records: dict = field(default_factory=dict)

    def add(self, case_id: str, **fields):
        self.records[case_id] = fields

    def write(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"suite": self.suite, "env": environment(), "records": self.records}, f,
                      indent=1, sort_keys=True)
