"""Launch plans of the Hopper side: WHICH kernel variant and launch geometry serve a GEMM of the class.

Ownership only -- every plan evaluates the recipe's program (``ops/mm/hetero_recipe``: S ascending FP32 K16
chains, the adjacent tree, one rounding at the root), so a plan can change time and never a bit. That claim is
not taken on trust: ``mm_sm90_100/tests/test_plans_gpu.py`` runs EVERY plan of the table and of the default
rule against the literal reference kernel, and the B200 oracle runs through ``pick``.

A plan is a string:

    ``p<id>[:<swizzle>[:<raster>]]``
                             an IsoExec-owned one-launch plan (``csrc/plan_cfg_<id>.cu``: the vendored template with
                             three parked tree levels; S in 2, 4, 8)
    ``v<cfg>[:<splits>[:<swizzle>[:<raster>]]]``
                             upstream's binding with a forced tile configuration (and K splits / scheduler knobs)
    ``m<cfg>[:<swizzle>[:<raster>]]``
                             a configuration of the plain SM90 family's kernel, VENDORED at one commit
                             (``csrc/mm_sm90``, ``SOURCES.json`` there): S = 1 only -- one ascending FP32 K16 chain
                             and one rounding, the recipe's program at S = 1 -- bf16 root or FP32 node
    ``f<id>[:<swizzle>[:<raster>]]``
                             an IsoExec-owned FP32-node build of a vendored-family tile
                             (``csrc/plan_family_f32.cu``: the family template unchanged, ElementD = float; S = 1)
    ``dec``                  the shared mma.sync decode kernel (grid.z = S)
    ``auto``                 upstream's heuristic

``tuned_sm90.json`` holds the measured winners on the deployment's shapes (H100, ``tools/tune_hetero_gemm.py``);
shapes it does not list take ``default`` below, a rule read off the same sweeps. Like ``mm_sm90/tuned.json`` the
table is not part of the recipe digest: it cannot move bits.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

TABLE = Path(__file__).resolve().parent / "tuned_sm90.json"
SCHEMA = "isoexec_hetero_gemm_plans_v1"
OWNED = (20, 21, 22, 23)
#: Owned plans park whole 64-wide K tiles: K / S % 64 == 0, S in (2, 4, 8).
OWNED_SEGMENTS = (2, 4, 8)
#: Family plans (``m<cfg>``): one segment, whole 64-wide K tiles (no K tail inside the vendored mainloop).
FAMILY_K_TILE = 64
#: Scheduler knobs (swizzle, raster) worth timing on the persistent tiles at tall M: tile ORDER only.
KNOBS = ((2, 0), (4, 0), (1, 1), (1, 2))
#: The vendored binding's message when a configuration cannot take a shape (``mm_sm90_bind.cu``).
FAMILY_REFUSAL = "refused the launch"


@lru_cache(None)
def table() -> dict:
    if not TABLE.is_file():
        return {}
    data = json.loads(TABLE.read_text())
    if data.get("schema") != SCHEMA:
        raise RuntimeError(f"{TABLE}: schema {data.get('schema')!r}, expected {SCHEMA}")
    return {k: tuple((int(m), str(p)) for m, p, *_ in rows) for k, rows in data["plans"].items()}


def key(N: int, K: int, S: int, f32: bool) -> str:
    return f"{N},{K},{S},{'f32' if f32 else 'bf16'}"


def owned_ok(K: int, S: int) -> bool:
    return S in OWNED_SEGMENTS and K % (16 * S) == 0 and (K // S) % 64 == 0


def family_ok(N: int, K: int, S: int, f32: bool) -> bool:
    return S == 1 and K > 0 and K % FAMILY_K_TILE == 0 and N > 0 and N % (4 if f32 else 8) == 0


def default(M: int, N: int, K: int, S: int, f32: bool) -> str | None:
    """Untuned shapes. Upstream's heuristic holds two tree levels per launch at most; where it would split K
    into an FP32 workspace (S = 8, and S = 4 on its one-level tiles) the one-launch owned plan of the same tile
    class is used instead. Everything else stays upstream's pick."""
    if S < 4 or not owned_ok(K, S):
        return None
    if M <= 64:
        return "p23"
    if M <= 512:
        return "p22"
    return "p20" if N >= 512 else "p21"


@lru_cache(maxsize=4096)
def pick(M: int, N: int, K: int, S: int, f32: bool) -> str | None:
    """The plan for ``a[M, K] @ w[N, K]^T`` at S segments, or None for upstream's own path."""
    if N % (4 if f32 else 8):
        return None  # upstream's padded-N path (binding.Side.gemm)
    rows = table().get(key(N, K, S, f32))
    if not rows:
        return default(M, N, K, S, f32)
    plan = rows[0][1]
    for m, p in rows:  # rows are sorted by M: the last measured point at or below this M
        if m > M:
            break
        plan = p
    return None if plan == "auto" else plan


@lru_cache(maxsize=None)
def parse(plan: str):
    if plan == "dec":
        return ("dec",)
    if plan.startswith("p"):
        parts = [int(x) for x in plan[1:].split(":")]
        return ("owned", *(parts + [1, 0])[:3]) if len(parts) < 3 else ("owned", *parts)
    if plan.startswith("v"):
        parts = [int(x) for x in plan[1:].split(":")]
        cfg, splits, swizzle, raster = (parts + [0, 0, 0])[:4] if len(parts) < 4 else parts
        return ("vendored", cfg, splits, swizzle, raster)
    if plan.startswith("m"):
        parts = [int(x) for x in plan[1:].split(":")]
        if not 1 <= len(parts) <= 3:
            raise ValueError(f"unknown hetero GEMM plan {plan!r}")
        return ("family", *(parts + [1, 0][len(parts) - 1:]))
    if plan.startswith("f"):
        parts = [int(x) for x in plan[1:].split(":")]
        if not 1 <= len(parts) <= 3:
            raise ValueError(f"unknown hetero GEMM plan {plan!r}")
        return ("family_f32", *(parts + [1, 0][len(parts) - 1:]))
    raise ValueError(f"unknown hetero GEMM plan {plan!r}")


def run(side, plan: str, a, w, out, S: int) -> bool:
    """Run ``plan`` into ``out``; False if the plan cannot take this call (the caller runs upstream's path)."""
    kind, *args = parse(plan)
    if kind == "owned":
        if not owned_ok(a.shape[1], S):
            return False
        side.plan_ext().run(a, w, out, args[0], S, args[1], args[2])
        return True
    if kind == "dec":
        side.decode_ext().gemm(a, w, out, 0, 0, 0, S)
        return True
    if kind == "family":
        M, K = a.shape
        N = w.shape[0]
        if not family_ok(N, K, S, out.dtype.is_floating_point and out.element_size() == 4):
            return False
        try:
            family_launch(side.family_ext(), args[0], a, w, out, M, N, K, args[1], args[2])
        except RuntimeError as exc:
            if FAMILY_REFUSAL not in str(exc):
                raise
            return False  # this tile does not take the shape (CUTLASS can_implement): a capacity answer
        return True
    if kind == "family_f32":
        M, K = a.shape
        N = w.shape[0]
        if out.dtype != torch_float32() or not family_ok(N, K, S, True):
            return False
        try:
            side.family_f32_ext().run(args[0], a, w, out, M, N, K, args[1], args[2])
        except RuntimeError as exc:
            if FAMILY_REFUSAL not in str(exc):
                raise
            return False
        return True
    cfg, splits, swizzle, raster = args
    ext = side.arch_ext()
    if splits and ext.config_cannot(cfg, a.shape[1], S, splits):
        return False
    ext.gemm(a, w, out, w.shape[0], cfg, swizzle, raster, S, splits)
    return True


def family_launch(fam, cid: int, a, w, out, M: int, N: int, K: int, swizzle: int = 1, raster: int = 0) -> None:
    """One launch of the vendored family kernel as ``mm_sm90`` issues its S = 1 chain: batch count 1, the whole K
    one segment (``seg_k_tiles`` 0), no leaf rounding, the device's SM count, output row pitch N."""
    fam.run(cid, a, w, out, M, N, K, 1, N, K, K, M * N, 0, False, 0, swizzle, raster)


def family_candidates(M: int, N: int, K: int, S: int, f32: bool, fam) -> list[str]:
    """Family configurations that take this shape: the output type's, single-chain tiles for a bf16 root (the
    family's plain mm set) and every fold depth for an FP32 node (the family has swapped FP32 tiles only with a
    fold; at one segment the fold is the chain). Swapped tiles (tokens on the wgmma N side) at decode M only."""
    if fam is None or not family_ok(N, K, S, f32):
        return []
    out = []
    for cid in range(fam.num_configs()):
        info = fam.config_info(cid)
        if bool(info["out_fp32"]) != f32 or (not f32 and info["levels"]):
            continue
        if info["swap"] and M > 256:
            continue
        out.append(f"m{cid}")
    return out


def family_knobs(plan: str, fam) -> list[str]:
    """Scheduler-knob variants of a family plan (persistent schedules only; the one-tile-per-CTA schedule has
    no tile order to choose). The owned FP32 tiles (``f<id>``) are all pingpong."""
    kind, cid, *_ = parse(plan)
    if kind == "family_f32":
        return [f"f{cid}:{sw}:{ra}" for sw, ra in KNOBS]
    if kind != "family" or fam.config_info(cid)["schedule"] == "ws":
        return []
    return [f"m{cid}:{sw}:{ra}" for sw, ra in KNOBS]


def family_f32_candidates(M: int, N: int, K: int, S: int, f32: bool, f32ext) -> list[str]:
    """The owned FP32-node tiles (128-row pingpong: mid and tall M)."""
    if f32ext is None or not f32 or M < 512 or not family_ok(N, K, S, True):
        return []
    return [f"f{i}" for i in range(f32ext.num_tiles())]


def torch_float32():
    import torch

    return torch.float32


def candidates(M: int, N: int, K: int, S: int, f32: bool, ext=None, fam=None, f32ext=None) -> list[str]:
    """Every plan worth timing on this shape (the tuner's and the plan battery's list). ``fam``: the vendored
    family extension (``Side.family_ext()``), whose configurations are listed last; ``f32ext``: the owned
    FP32-node tiles over the same template (``Side.family_f32_ext()``)."""
    out = ["auto"]
    if owned_ok(K, S):
        out += [f"p{i}" for i in OWNED]
    if M <= 256:
        out.append("dec")
    if ext is not None:
        for cfg in range(ext.num_configs()):
            splits = 1
            while splits <= S:
                if not ext.config_cannot(cfg, K, S, splits):
                    out.append(f"v{cfg}:{splits}")
                    if M > 512:   # tall M fills the machine: only the fewest splits (least workspace)
                        break
                splits *= 2
    if M >= 2048:  # persistent-scheduler knobs (L2 reuse order) on the tall tiles
        knobs = KNOBS
        if owned_ok(K, S):
            out += [f"p{i}:{sw}:{ra}" for i in (20, 21) for sw, ra in knobs]
        if ext is not None:
            for cfg in ((0, 1, 3, 13) if S == 1 else (6,)):
                base = next((c for c in out if c.startswith(f"v{cfg}:")), None)
                if base is not None:
                    out += [f"{base}:{sw}:{ra}" for sw, ra in knobs]
    return out + family_candidates(M, N, K, S, f32, fam) + family_f32_candidates(M, N, K, S, f32, f32ext)


__all__ = ["FAMILY_K_TILE", "KNOBS", "OWNED", "TABLE", "candidates", "default", "family_candidates", "family_f32_candidates",
           "family_knobs", "family_launch", "family_ok", "key", "owned_ok", "parse", "pick", "run", "table"]
