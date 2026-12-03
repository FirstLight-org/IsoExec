"""Launch plans of the Blackwell side: WHICH launch serves a GEMM of the class on sm_100a (``mm_sm100_90``).

Ownership only, as on the Hopper side (``plans.py``): every plan evaluates the recipe's program (``ops/mm/hetero_recipe``:
S ascending FP32 K16 chains, the adjacent tree, one rounding at the root), so a plan can change time and never a bit.
That claim is not taken on trust: ``mm_sm100_90/tests/test_plans_gpu.py`` runs every compiled configuration and every
plan of the table against the literal reference, and the B200 oracle runs through ``pick``.

A plan is a string:

    ``t<bn>:<cl>:<ka>:<ar>:<splits>[:<group>]``
                 the IsoExec-owned tcgen05 launch (``csrc/sm100/plan_sm100.cuh``, the vendored kernel's program): tile
                 width ``bn``, CTA pairing ``cl`` (1, 2), K atoms per stage ``ka``, A rows per stage ``ar`` (128; 64 /
                 32 for a short M), work items per output tile ``splits`` (S / splits adjacent segments each), raster
                 group (0: the launcher's default)
    ``dec``      the mma.sync decode kernel with programmatic dependent launch (``csrc/sm100/decode_sm100.cu``, the
                 vendored decode source plus PDL; grid.z = S)
    ``s<mt>:<bn>:<j>[:<box>]``
                 the segment-fused mma.sync decode kernel (``csrc/sm100/segdec_sm100.cu``): ``mt`` m16 row blocks,
                 ``bn`` columns and ``j`` n8 chains per warp; S in {2, 4}: one CTA runs every segment chain of its
                 tile and evaluates the tree in shared memory (no workspace); S = 1: the decode program, this tile;
                 ``box`` 1: each stage's atoms of an operand in one 3-D TMA box (K % (64 S) == 0)
    ``l<bn>:<cl>:<ka>:<ar>:<split>:<budget>[:<group>]``
                 the light tcgen05 launch (``csrc/sm100/lite_sm100.cuh``): 6 warps, <= 128 registers, one output tile
                 per CTA (``cl`` 2: per cta_group::2 pair, each SM loading half of the weight tile and ``ar`` rows of
                 A) under a shared-memory ``budget`` (KB; 110: two CTAs per SM, 200: one beside the row combine), so
                 its neighbours' CTAs are resident beside it and programmatic dependent launch overlaps; ``split``
                 CTAs (pairs) per output tile in one cluster, S / split adjacent segments each, the remaining tree
                 levels from the subtree roots the peers write into the folding CTA's shared memory
    ``auto``     ``Side.gemm``'s vendored path: the decode kernel for M <= DECODE_MAX_M, else the vendored tcgen05
                 kernel and its own heuristic (``kernels/gemm/sm100/gemm_sm100.cu``)

``tuned_sm100.json`` (the schema and keys of ``tuned_sm90.json``) holds the measured winners on the deployment's shapes
(B200, ``python -m isoexec.ops.mm.hetero_gemm.tune_sm100``); a shape it does not list takes ``auto``. Like the Hopper
table it is not part of the recipe digest: it cannot move bits. The table interpolates over M (the last measured row at
or below M), so a short-M plan can meet an M its stages cannot hold; it then runs as the same tile with full-height
stages (``ar`` 128) -- ownership again.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from isoexec.ops.mm.hetero_gemm import plans as _hopper

TABLE = Path(__file__).resolve().parent / "tuned_sm100.json"
SCHEMA = _hopper.SCHEMA
key = _hopper.key
#: Full-height A stages (the vendored kernel's 128-row tile per CTA).
FULL_ROWS = 128


@lru_cache(None)
def table() -> dict:
    if not TABLE.is_file():
        return {}
    data = json.loads(TABLE.read_text())
    if data.get("schema") != SCHEMA:
        raise RuntimeError(f"{TABLE}: schema {data.get('schema')!r}, expected {SCHEMA}")
    return {k: tuple((int(m), str(p)) for m, p, *_ in rows) for k, rows in data["plans"].items()}


@lru_cache(maxsize=4096)
def pick(M: int, N: int, K: int, S: int, f32: bool) -> str | None:
    """The plan for ``a[M, K] @ w[N, K]^T`` at S segments, or None for the vendored path (``auto``)."""
    rows = table().get(key(N, K, S, f32))
    if not rows:
        return None
    plan = rows[0][1]
    for m, p in rows:  # rows are sorted by M: the last measured point at or below this M
        if m > M:
            break
        plan = p
    return None if plan == "auto" else plan


@lru_cache(maxsize=None)
def parse(plan: str):
    """``("owned", bn, cl, ka, ar, splits, group)``, ``("seg", mt, bn, j, box)``,
    ``("lite", bn, cl, ka, ar, split, budget, group)``, ``("dec",)`` or ``("auto",)``."""
    if plan in ("dec", "auto"):
        return (plan,)
    if plan.startswith("s"):
        parts = [int(x) for x in plan[1:].split(":")]
        if len(parts) not in (3, 4):
            raise ValueError(f"unknown hetero GEMM sm100 plan {plan!r}")
        mt, bn, j, box = (parts + [0])[:4]
        return ("seg", mt, bn, j, box)
    if plan.startswith("l"):
        parts = [int(x) for x in plan[1:].split(":")]
        if len(parts) not in (6, 7):
            raise ValueError(f"unknown hetero GEMM sm100 plan {plan!r}")
        bn, cl, ka, ar, split, budget, group = (parts + [0])[:7]
        return ("lite", bn, cl, ka, ar, split, budget, group)
    if plan.startswith("t"):
        parts = [int(x) for x in plan[1:].split(":")]
        if len(parts) not in (5, 6):
            raise ValueError(f"unknown hetero GEMM sm100 plan {plan!r}")
        bn, cl, ka, ar, splits, group = (parts + [0])[:6]
        return ("owned", bn, cl, ka, ar, splits, group)
    raise ValueError(f"unknown hetero GEMM sm100 plan {plan!r}")


def name(bn: int, cl: int, ka: int, ar: int, splits: int, group: int = 0) -> str:
    return f"t{bn}:{cl}:{ka}:{ar}:{splits}" + (f":{group}" if group else "")


def holds(M: int, cl: int, ar: int) -> bool:
    """Whether A stages of ``ar`` rows hold M rows (short-A stages: cta_group::1 only)."""
    return ar >= FULL_ROWS or (cl == 1 and M <= ar)


def fitted(args, M: int):
    """``args`` of an owned plan with short-A stages widened to full height where M does not fit them."""
    bn, cl, ka, ar, splits, group = args
    if not holds(M, cl, ar):
        ar = FULL_ROWS
    return bn, cl, ka, ar, splits, group


def launcher(side, plan: str, M: int, S: int):
    """``fn(a, w, out)`` for ``plan`` at this M and S (prevalidated: no checks on the call), or None for the vendored
    path. ``Side._fast`` and ``run`` share it."""
    kind, *args = parse(plan)
    if kind == "auto":
        return None
    if kind == "dec":
        dec = side.decode_sm100_ext().gemm
        return lambda a, w, out: dec(a, w, out, 0, 0, 0, S)
    if kind == "seg":
        mt, bn, j, box = args
        while 16 * mt < M and mt < 8:   # the table interpolates over M: more row blocks, the same tile
            mt *= 2
        if not seg_ok(M, mt, S):
            return None
        seg = side.segdec_sm100_ext().gemm
        return lambda a, w, out: seg(a, w, out, mt, bn, j, S, 1, box)
    if kind == "lite":
        bn, cl, ka, ar, split, budget, group = args
        if cl == 1 and ar < FULL_ROWS and M > ar:
            ar = FULL_ROWS   # the table interpolates over M: full-height stages, the same tile
        ext = side.lite_sm100_ext()
        if ext.cannot(bn, cl, ka, ar, split, budget, S, M):
            return None
        lrun = ext.run
        return lambda a, w, out: lrun(a, w, out, bn, cl, ka, ar, split, budget, group, S, True)
    bn, cl, ka, ar, splits, group = fitted(args, M)
    ext = side.sm100_plan_ext()
    if ext.cannot(bn, cl, ka, S, splits, ar):
        return None  # not a launch of this build (a stale table row): the vendored path
    run = ext.run
    return lambda a, w, out: run(a, w, out, bn, cl, ka, group, S, splits, 0, True, ar)


def run(side, plan: str, a, w, out, S: int) -> bool:
    """Run ``plan`` into ``out``; False if the plan cannot take this call (the caller runs the vendored path)."""
    fn = launcher(side, plan, a.shape[0], S)
    if fn is None:
        return False
    fn(a, w, out)
    return True


#: (bn, j) tiles of the segment-fused decode kernel (``HETERO_DECODE_TILES``).
SEG_TILES = ((8, 1), (16, 1), (16, 2), (32, 1), (32, 2), (64, 2), (64, 4), (128, 4))


def seg_ok(M: int, mt: int, S: int) -> bool:
    """Whether the segment-fused decode launch ``s<mt>:..`` takes M rows at S segments (instantiated: S = 1 with
    mt 1/2/4/8, S 2/4 with mt 1/2)."""
    return 16 * mt >= M and ((S == 1 and mt in (1, 2, 4, 8)) or (S in (2, 4) and mt in (1, 2)))


def candidates(M: int, N: int, K: int, S: int, f32: bool, configs, lite_configs=()) -> list[str]:
    """Every plan worth timing on this shape (the tuner's list). ``configs``: the compiled ``(bn, cl, ka, ar)``
    of ``Side.sm100_plan_ext().configs()``; ``lite_configs``: ``Side.lite_sm100_ext().configs()`` rows
    ``(bn, cl, ka, ar, split, budget, ...)``. Pair tiles only above one 128-row tile (light pairs: above ``ar``
    rows); short-A stages only where M fits; K splits only where the output tiles leave the machine idle
    (M <= 256)."""
    out = ["auto"]
    have = {tuple(c[:6]) for c in lite_configs}
    for bn, cl, ka, ar, split, budget, *_ in lite_configs:
        spc = S // split if S % split == 0 else 0
        cols = spc * bn + (16 if bn % 32 else 0)
        # four segments of a wide one-CTA tile take the accumulator ring (two segment slots and a node: 3 x bn)
        ring = split == 1 and spc == 4 and budget > 110 and 3 * bn + (16 if bn % 32 else 0) <= 512
        if spc < 1 or spc > 4 or (cl == 1 and ar < FULL_ROWS and M > ar) or (
                cols > (256 if budget <= 110 else 512) and not ring):
            continue
        if cl == 1 and ar < FULL_ROWS and (bn, cl, ka, FULL_ROWS, split, budget) not in have:
            continue   # the table's pick serves up to the next measured M, widened to full-height stages above ar
        if cl == 2 and M <= ar:
            continue   # the pair's second CTA would hold no row
        out.append(f"l{bn}:{cl}:{ka}:{ar}:{split}:{budget}")
    if M <= 256:
        out.append("dec")
    mt = 1 if M <= 16 else 2 if M <= 32 else 4 if M <= 64 else 8
    if (M <= 32 or (S == 1 and M <= 128)) and seg_ok(M, mt, S):   # (S = 1, M <= 128: long narrow chains)
        out += [f"s{mt}:{bn}:{j}" for bn, j in SEG_TILES]
        if K % (64 * S) == 0:
            out += [f"s{mt}:{bn}:{j}:1" for bn, j in SEG_TILES]
    for bn, cl, ka, ar in configs:
        if (cl == 2 and M <= 128) or not holds(M, cl, ar) or (ka > 1 and M > 512):
            continue  # (narrow-K stages: barrier round trips matter only while the tile is short)
        splits = 1
        while splits <= S:
            if (splits == 1 or M <= 256) and spc_fits(bn, S // splits):
                out.append(name(bn, cl, ka, ar, splits))
            splits *= 2
    return out


def spc_fits(bn: int, spc: int) -> bool:
    """``spc`` segment accumulators of ``bn`` columns (+16 for a 16-column remainder slice) fit 512 TMEM columns."""
    return spc * bn + (16 if bn % 32 else 0) <= 512


__all__ = ["FULL_ROWS", "SCHEMA", "SEG_TILES", "TABLE", "candidates", "fitted", "holds", "key", "launcher", "name",
           "parse", "pick", "run", "seg_ok", "spc_fits", "table"]
