"""Torch-facing surface of the sm90 segment-tree GEMM.

Conventions: ``mm_sm90(a, b)`` takes ``a[M, K]`` and ``b = W.t()`` (``W[N, K]`` row-major), the
``matmul_persistent`` convention. The pik entry points take ``x[M, K_local]`` and ``w[N, K_local]``
(pik's layout) and write a caller-owned buffer in place.

Capture safety: no entry point synchronises the host, and the only allocations are the output of
``mm_sm90`` (from PyTorch's caching allocator, which graph capture supports) and the split plan's
workspace, which is allocated eagerly and refused during capture (``_workspace``).
"""

from __future__ import annotations

from functools import lru_cache

import torch

from . import segments as seg
from ._extension import extension
from .spec import RECIPE_VERSION

__all__ = [
    "RECIPE_VERSION",
    "UnsupportedShape",
    "config_ids",
    "leaf_node",
    "leaf_root",
    "leaves",
    "mm",
    "mm_sm90",
    "require_sm90",
    "run_plan",
    "supported_shape",
]


class UnsupportedShape(ValueError):
    """The sm90 kernel declines this shape; the caller must fall through to another provider."""


@lru_cache(None)
def config_ids() -> dict[str, int]:
    """Configuration name -> index in the compiled table, checked against ``segments._CONFIGS`` both ways."""
    ext = extension()
    ids = {}
    for i in range(ext.num_configs()):
        info = ext.config_info(i)
        name = info["name"]
        ids[name] = i
        spec = seg._CONFIGS.get(name)
        if spec is None:
            raise RuntimeError(f"compiled configuration {name!r} is not planned by segments._CONFIGS; drift")
        got = seg.ConfigSpec(info["block_m"], info["block_n"], info["cluster_m"], info["cluster_n"],
                             info["schedule"], info["out_fp32"], info["levels"], info["swap"], info["stash"])
        if got != spec or info["block_k"] != seg.SEGMENT_ALIGN:
            raise RuntimeError(f"configuration {name!r} is compiled as {got} (block_k {info['block_k']}) "
                               f"but segments.py plans {spec}")
    missing = sorted(set(seg._CONFIGS) - set(ids))
    if missing:
        raise RuntimeError(f"segments._CONFIGS plans {missing}, which the compiled module lacks; drift")
    return ids


@lru_cache(None)
def config_names() -> dict[int, str]:
    return {i: n for n, i in config_ids().items()}


def require_sm90() -> None:
    from isoexec.core.arch import live_device_arch

    arch = live_device_arch()
    if arch != "sm90":
        raise RuntimeError(f"mm_sm90 requires an sm90 device, not {arch}")


def supported_shape(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether :func:`mm_sm90` will serve ``a @ b`` (``b = W.t()``), without raising."""
    if a.dtype is not torch.bfloat16 or b.dtype is not torch.bfloat16:
        return False
    if a.dim() != 2 or b.dim() != 2 or not (a.is_cuda and b.is_cuda):
        return False
    M, K = a.shape
    if b.shape[0] != K or M < 1:
        return False
    N = b.shape[1]
    # b must view a [N, K] weight with unit stride on K and a 16-byte row pitch
    if b.stride(0) != 1 or b.stride(1) % 8 or b.stride(1) < K:
        return False
    if a.stride(1) != 1 or a.stride(0) % 8 or a.stride(0) < K:
        return False
    if a.data_ptr() % 16 or b.data_ptr() % 16:
        return False
    return seg.supported(K, N)


#: Persistent-scheduler CTA cap (0 = every SM). Schedule only: a tile's K chain, segments and epilogue do not
#: depend on which CTA runs it or how many run, so the bits are the same at every cap. pik's pipelined
#: row-parallel site lowers it while a producer GEMM chunk overlaps a reduce, leaving SMs to the reduce.
_SM_LIMIT = 0


def set_sm_limit(n: int) -> int:
    """Set the persistent CTA cap (0 = the device's SM count); returns the previous cap."""
    global _SM_LIMIT
    prev, _SM_LIMIT = _SM_LIMIT, max(0, int(n))
    return prev


def device_sm_count() -> int:
    return int(torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count)


_STASH: dict = {}
_STASH_RETIRED: list = []


def stash_for(name: str, device: torch.device) -> torch.Tensor | None:
    """The per-CTA global slot of a configuration whose upper tree levels leave the register file: ``stash``
    levels of one block_m x block_n fp32 tile per CTA, for every CTA of a full-device persistent launch. Its size
    reads the machine and the tile only -- never M -- so it is allocated on the first eager call and a CUDA graph
    replays against the same buffer. Scratch only: the bits stored there are reloaded by the thread that stored
    them, unchanged."""
    spec = seg._CONFIGS[name]
    if not spec.stash:
        return None
    sm = torch.cuda.get_device_properties(device).multi_processor_count
    need = spec.stash * spec.block_m * spec.block_n * sm
    # One buffer per device, like the split workspace above: launches that share it must be stream-ordered
    # (every pik producer GEMM runs on the caller's stream; see pik/pipeline.py).
    key = device.index if device.index is not None else torch.cuda.current_device()
    buf = _STASH.get(key)
    if buf is None or buf.numel() < need:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("mm_sm90 tree stash growth during CUDA capture: warm this configuration eagerly first")
        if buf is not None:
            _STASH_RETIRED.append(buf)  # a captured graph may still hold its pointer
        buf = torch.empty(need, dtype=torch.float32, device=device)
        _STASH[key] = buf
    return buf


def _launch(cid: int, x: torch.Tensor, w: torch.Tensor, d: torch.Tensor, M: int, N: int, kseg: int, L: int,
            d_batch: int, seg_k_tiles: int, round_leaf: bool, swizzle: int = 1, raster: int = 0) -> None:
    stash = stash_for(config_names()[cid], x.device)
    extension().run(cid, x, w, d, M, N, kseg, L, N, kseg, kseg, d_batch, seg_k_tiles, round_leaf, _SM_LIMIT,
                    swizzle, raster, stash)


_WORKSPACE: dict = {}
_WORKSPACE_RETIRED: list = []


def _workspace(numel: int, device: torch.device) -> torch.Tensor:
    """A growable fp32 scratch buffer per device; growth during CUDA capture is refused."""
    key = device.index
    buf = _WORKSPACE.get(key)
    if buf is None or buf.numel() < numel:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("mm_sm90 split workspace growth during CUDA capture: warm this shape eagerly first")
        if buf is not None:
            _WORKSPACE_RETIRED.append(buf)  # a captured graph may still hold its pointer
        buf = torch.empty(max(numel, 2 * (buf.numel() if buf is not None else 0)), dtype=torch.float32,
                          device=device)
        _WORKSPACE[key] = buf
    return buf[:numel]


def run_plan(x: torch.Tensor, w: torch.Tensor, plan: seg.Plan, *, out: torch.Tensor | None = None,
             round_leaf: bool = False) -> torch.Tensor:
    """Run one explicit plan of ``x[M, K] @ w[N, K]^T`` into ``out`` (bf16 or fp32 per the plan).

    ``round_leaf`` rounds every segment root to bf16 before the tree (pik's bf16-leaf contract).
    The output dtype is the config's (bf16 root for bf16 configs, fp32 root for fp32 ones); a SPLIT plan
    writes fp32 segment roots to the workspace and the combine kernel rounds to ``out``'s dtype.
    """
    M, K = x.shape
    N = w.shape[0]
    ids = config_ids()
    spec = plan.spec
    if plan.mode == seg.ONCHIP:
        odt = torch.float32 if spec.out_fp32 else torch.bfloat16
        if out is None:
            out = torch.empty((M, N), dtype=odt, device=x.device)
        if out.dtype is not odt or tuple(out.shape) != (M, N) or not out.is_contiguous():
            raise ValueError(f"{plan.config} writes a contiguous [M, N] {odt}")
        if plan.split > 1 and (1 << spec.levels) < plan.split:
            raise ValueError(f"{plan.config} folds at most {1 << spec.levels} segments, not {plan.split}")
        tiles = plan.segment_k // seg.SEGMENT_ALIGN if plan.split > 1 else 0
        _launch(ids[plan.config], x, w, out, M, N, K, 1, M * N, tiles, round_leaf and plan.split > 1)
        return out
    # SPLIT: one batch per segment, fp32 roots, then the tree
    if not spec.out_fp32 or spec.levels:
        raise ValueError("a SPLIT plan runs an fp32, single-chain configuration")
    S = plan.split
    ws = _workspace(S * M * N, x.device)
    _launch(ids[plan.config], x, w, ws, M, N, plan.segment_k, S, M * N, 0, False)
    if round_leaf:
        ws = ws.view(S, M, N).to(torch.bfloat16)  # RN, the same rounding the onchip fold applies
    if out is None:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    extension().combine(ws, out, S, M * N, M * N)
    return out


# Host fast path: (shape, strides, device) -> config id; the same plan the slow path picks.
_FAST: dict = {}


def mm_sm90(a: torch.Tensor, b: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
    """``a[M,K] @ b[K,N]`` with ``b = W.t()``; bf16 in, fp32 accumulate, bf16 out."""
    key = (a.shape, b.shape, a.stride(), b.stride(), a.dtype, b.dtype, a.device)
    cid = _FAST.get(key)
    if cid is None:
        if not supported_shape(a, b):
            raise UnsupportedShape(f"mm_sm90 declines a={tuple(a.shape)}/{a.dtype}/{a.stride()} "
                                   f"b={tuple(b.shape)}/{b.dtype}/{b.stride()}")
        M, K = a.shape
        seg.plan_for(M, K, b.shape[1], a.dtype)  # the policy: S = 1 (raises on anything else)
        name, swz, ras = seg.choose_s1(M, b.shape[1], K)
        cid = (config_ids()[name], swz, ras)
        _FAST[key] = cid
    M, K = a.shape
    N = b.shape[1]
    w = b.t()
    pitch = -(-N // seg.PITCH_ALIGN_N) * seg.PITCH_ALIGN_N
    if pitch != N:
        # the output's TMA row pitch must be 16 bytes: write [M, pitch], keep the first N columns
        if out is not None:
            raise UnsupportedShape(f"N={N} is served through a padded pitch; pass out=None")
        buf = torch.empty((M, pitch), dtype=torch.bfloat16, device=a.device)
        extension().run(cid[0], a, w, buf, M, N, K, 1, pitch, K, K, M * pitch, 0, False, _SM_LIMIT, cid[1], cid[2])
        return buf[:, :N].contiguous()
    if out is None:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=a.device)
    extension().run(cid[0], a, w, out, M, N, K, 1, N, K, K, M * N, 0, False, _SM_LIMIT, cid[1], cid[2])
    return out


def mm(a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """``matmul_persistent``-shaped entry point. Bias is not served here."""
    if bias is not None:
        raise UnsupportedShape("mm_sm90 has no fused bias epilogue")
    return mm_sm90(a, b)


# --------------------------------------------------------------------------------- pik leaf mode
def _check_leaf_operands(x: torch.Tensor, w: torch.Tensor, leaf_k: int) -> tuple[int, int, int, int]:
    if x.dtype is not torch.bfloat16 or w.dtype is not torch.bfloat16:
        raise UnsupportedShape("pik leaves on mm_sm90 are bf16 operands only")
    if x.dim() != 2 or w.dim() != 2 or x.shape[1] != w.shape[1]:
        raise UnsupportedShape("x [M, K_local] and w [N, K_local] expected")
    M, K = x.shape
    N = w.shape[0]
    if x.stride(1) != 1 or w.stride(1) != 1 or x.stride(0) % 8 or w.stride(0) % 8:
        raise UnsupportedShape("unit inner stride and 16-byte row pitch required")
    if not seg.execution_supported(K, N, leaf_k):
        raise UnsupportedShape(f"leaf_k={leaf_k} is not a multiple of {seg.EXECUTION_ALIGN} that cuts "
                               f"K_local={K} into 1/2/4/8 leaves, or N={N} is not a multiple of 8")
    return M, K, N, K // leaf_k


def leaf_supported(K_local: int, N: int, leaf_k: int) -> bool:
    return seg.execution_supported(K_local, N, leaf_k)


@lru_cache(None)
def available() -> bool:
    """A Hopper device and a loadable extension whose table matches segments.py. Never raises."""
    try:
        require_sm90()
        config_ids()
        return True
    except Exception:  # noqa: BLE001 -- unavailability is an answer here, not an error
        return False


def choose_leaf_config(M: int, N: int, m: int, K: int = 0) -> str:
    """bf16 single-chain configuration for the batched leaf launch (L = m). Speed only."""
    hit = seg.tuned_config("leaves", (K, N, K // m), M) if K else None
    if hit is not None:
        return hit
    if M <= 16:
        return "sw_64x8_s6" if M <= 8 else "sw_64x16_s6"
    if M <= 32:
        return "sw_64x32_s6"
    if M <= 64:
        return "ws_64x64" if -(-N // 64) * m >= seg.H100_SM_COUNT else "ws_64x32"
    if M <= 128:
        return "ws_64x128" if _tiles2(M, N, 64, 128) * m >= seg.H100_SM_COUNT else "ws_64x64"
    if M <= 512:
        return "co_128x128"
    return "co_128x256"


def _tiles2(M, N, bm, bn):
    return -(-M // bm) * -(-N // bn)


def leaves(x: torch.Tensor, w: torch.Tensor, leaf_k: int, out: torch.Tensor, *,
           config: str | None = None) -> torch.Tensor:
    """pik LEAF wire: ``out[j] = round_bf16(chain over leaf j's K slice)`` for the m local leaves.

    ``out`` is ``[m, M, N]`` bf16, contiguous (plane stride ``M*N``); written in place on the current
    stream, nothing allocated -- ``owner.stage(...)``'s symmetric view can be passed directly.
    """
    M, K, N, m = _check_leaf_operands(x, w, leaf_k)
    if out.dtype is not torch.bfloat16 or tuple(out.shape) != (m, M, N) or not out.is_contiguous():
        raise ValueError(f"leaves writes a contiguous [{m}, {M}, {N}] bf16 buffer")
    if M == 0:
        return out
    name = config or choose_leaf_config(M, N, m, K)
    if seg._CONFIGS[name].out_fp32 or seg._CONFIGS[name].levels:
        raise ValueError(f"{name} is not a bf16 single-chain configuration")
    _launch(config_ids()[name], x, w, out, M, N, leaf_k, m, M * N, 0, False)
    return out


#: A NODE plan is either an onchip-fold configuration (one launch, tree in registers) or
#: ``"split:<config>"``: a batched leaf launch of that single-chain configuration into a workspace, then the
#: combine kernel (two launches; the same bits -- the tree, the adds and the leaf rounding are the same).
SPLIT_PREFIX = "split:"
#: ``"pair:<config>"``: the m leaves as TWO batches of m/2 consecutive leaves, each batch folded on chip into its
#: fp32 subtree root (the left and right halves of the tree), then the combine kernel adds the two roots -- the
#: tree's top add. Twice the CTAs of the one-launch fold at half the chain; the same bits.
PAIR_PREFIX = "pair:"


def _node_plan_ok(name: str, m: int, leaf_dtype: torch.dtype, leaf_k: int = 0) -> bool:
    name = seg.parse_choice(name)[0]
    if name.startswith(PAIR_PREFIX):
        c = seg._CONFIGS.get(name[len(PAIR_PREFIX):])
        return (c is not None and bool(c.out_fp32) and leaf_dtype is torch.float32 and m in (4, 8)
                and (1 << c.levels) >= m // 2 and leaf_k % seg.SEGMENT_ALIGN == 0)
    if name.startswith(SPLIT_PREFIX):
        c = seg._CONFIGS.get(name[len(SPLIT_PREFIX):])
        return c is not None and c.levels == 0 and bool(c.out_fp32) == (leaf_dtype is torch.float32)
    c = seg._CONFIGS.get(name)
    # the fold walks consecutive leaves in one K extent: each leaf must be whole K blocks
    whole = m == 1 or leaf_k % seg.SEGMENT_ALIGN == 0
    return c is not None and bool(c.out_fp32) and (m == 1 or (1 << c.levels) >= m) and whole


#: Decode/small-M scope of the FP32-leaf node rule below (pik's row-parallel producer, one rank). Above it the
#: general plan choice applies.
DECODE_NODE_M_MAX = 1280


def _decode_f32_node_rule(M: int, m: int) -> str:
    """FP32-leaf node plan for M <= DECODE_NODE_M_MAX and m in (1, 2, 4), from the RL-shape sweeps (H100).

    Always ONE launch writing the node straight into the caller's buffer: the split (+ combine) plan costs a
    second launch and an M x N x m fp32 workspace round trip, which at decode M is most of the time -- at m == 1
    it was a launch plus a copy of a single leaf. Speed only: every configuration runs the same ascending k16
    chains per leaf and the same adjacent fp32 fold (the battery and the sm90 decode-node test gate the bits)."""
    if M <= 16:
        return "sw_64x16_s10_t1_f32" if m <= 2 else "sw_64x16_s6_t3_f32"
    if M <= 32:
        return "sw_64x16_s10_t1_f32" if m == 1 else "sw_64x32_s6_t3_f32"
    if M <= 64:
        return "ws_64x64_f32" if m == 1 else "ws_64x64_t3_f32"
    if M <= 256:
        return "ws_64x64_f32" if m == 1 else "ws_64x128_t3_f32"
    return "ws_64x128_t1_f32" if m == 1 else "ws_64x128_t3_f32"


#: From this many rows on, a rank's FP32 node is produced by one launch over large tiles (``_large_node_plan``):
#: the chunked-prefill and trainer-scoring sizes. Below it the decode-size rules apply unchanged.
LARGE_M = 2048
#: m == 4 (TP2 of the 8-leaf tree) from fewer rows: with the scheduler's swizzle fitted to the grid
#: (Gemm::fit_swizzle) the depth-2 fold beats the split plan from 1152 rows (27B down TP2, M 1152-1920:
#: 167-296 us vs 216-373; 27B o TP2 likewise, H100 2026-12-11). m == 1, 2 are unmeasured below LARGE_M.
LARGE_M_NODE4 = 1152


def large_node_from(m: int) -> int:
    """The row count from which ``_large_node_plan`` produces this many leaves' FP32 node."""
    return LARGE_M_NODE4 if m == 4 else LARGE_M


def _large_node_plan(M: int, N: int, m: int, leaf_k: int) -> str | None:
    """The FP32 node of fp32 leaves at M >= LARGE_M (H100 sweeps of the Qwen3.5-35B-A3B / Qwen3.8-27B row-parallel
    sites, 2026-12-08). Speed only.

    m == 1: the leaf is the node -- one single-chain launch straight into the wire buffer (no workspace, no copy).
    m == 2: the depth-1 onchip fold, both segments in registers. m == 4: the depth-2 fold on the same tile, its
    upper level in the per-CTA global stash. Each replaces a batched leaf launch whose m FP32 planes made a round
    trip through HBM before the combine kernel."""
    if leaf_k % seg.SEGMENT_ALIGN:
        return None
    if m == 1:
        # The node is the leaf: one fp32 chain per tile. Long leaves amortise the 2-CTA cluster's 128x256 tiles;
        # at 256-767 K a pingpong 128x128 tile stores one consumer's fp32 tile under the other's mainloop (TP8
        # out_proj, K 512: 0.80 -> 0.91-0.95 of cuBLAS bf16, H100 2026-12-10); a 64-wide leaf is store-bound,
        # where the cluster's 128x256 tile stores fastest (TP8 shared fc2: 0.67 -> 0.70).
        return "pp_128x128_f32@s2r0" if 256 <= leaf_k < 768 else "co_128x256_f32"
    if m == 2:
        return "co_128x128_t1_f32@s4r0" if leaf_k >= 2048 else "co_128x128_t1_f32"
    if m == 4:
        # both tree levels in registers (no stash round trip; the carry loop unrolls, see the mainloop): TP2
        # 27b o/down 0.76-0.89 -> 0.87-0.95 of cuBLAS bf16 (H100 2026-12-11)
        return "co_128x128_t2_f32@s8r0" if leaf_k >= 2048 else "co_128x128_t2_f32@s4r0"
    return None


def choose_node_config(M: int, N: int, m: int, K: int = 0, leaf_dtype: torch.dtype = torch.bfloat16) -> str:
    """The NODE plan. Speed only: tuned table first, then a rule from the Qwen3.8 sweeps.

    FP32 leaves (the row-parallel recipe's partial sums) at decode/small M (``DECODE_NODE_M_MAX``) and m <= 4
    local leaves: the FP32-node table measured at the RL shapes (``tuned.json`` kind ``node_f32``), else
    ``_decode_f32_node_rule``. A static table and rule, never a timing at bind or run time."""
    leaf_k = K // m if K else 0
    if leaf_dtype is torch.float32 and M >= large_node_from(m) and K:
        # measured past the tuned table's grid (which stops at M = 2048 and extrapolates its last row)
        big = _large_node_plan(M, N, m, leaf_k)
        if big is not None:
            return big
    if leaf_dtype is torch.float32 and m in (1, 2, 4) and M <= DECODE_NODE_M_MAX:
        hit = seg.tuned_config("node_f32", (K, N, leaf_k), M, beyond=False) if K else None
        if hit is not None and _node_plan_ok(hit, m, leaf_dtype, leaf_k):
            return hit
        if m == 1 or leaf_k % seg.SEGMENT_ALIGN == 0:
            return _decode_f32_node_rule(M, m)
    hit = seg.tuned_config("node", (K, N, leaf_k), M) if K else None
    if hit is not None and _node_plan_ok(hit, m, leaf_dtype, leaf_k):
        return hit
    if m > 1 and K and leaf_k % seg.SEGMENT_ALIGN:
        # partial K blocks: each leaf runs as its own batch
        return SPLIT_PREFIX + (("co_128x128_f32" if M > 64 else "ws_64x64_f32") if leaf_dtype is torch.float32
                               else choose_leaf_config(M, N, m, K))
    if leaf_dtype is torch.float32:
        if M > 128 or m > 2:
            return SPLIT_PREFIX + ("co_128x128_f32" if M > 64 else "ws_64x64_f32")
    elif M > 192 or (m > 2 and M > 32):
        return SPLIT_PREFIX + choose_leaf_config(M, N, m, K)
    if m <= 2:
        if M <= 32:
            return "sw_64x16_s10_t1_f32" if M <= 16 else "swpp_64x32_t1_f32"
        return "ws_64x128_t1_f32"
    return "sw_64x16_s6_t3_f32" if M <= 16 else "sw_64x32_s6_t3_f32"


_TYPED_WS: dict = {}


def _typed_workspace(numel: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Growable scratch per (device, dtype); growth during CUDA capture is refused (warm eagerly)."""
    key = (device.index, dtype)
    buf = _TYPED_WS.get(key)
    if buf is None or buf.numel() < numel:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("mm_sm90 node workspace growth during CUDA capture: warm this shape eagerly first")
        if buf is not None:
            _WORKSPACE_RETIRED.append(buf)
        buf = torch.empty(max(numel, 2 * (buf.numel() if buf is not None else 0)), dtype=dtype, device=device)
        _TYPED_WS[key] = buf
    return buf[:numel]


def leaf_node(x: torch.Tensor, w: torch.Tensor, leaf_k: int, out: torch.Tensor, *,
              leaf_dtype: torch.dtype = torch.bfloat16, config: str | None = None) -> torch.Tensor:
    """pik NODE wire: this rank's subtree root over its m leaves, in fp32 (leaves rounded to bf16 first
    when ``leaf_dtype`` is bf16). At m == 1 the node IS the leaf: bf16 for bf16 plans, fp32 otherwise.

    Either one launch (one CTA walks the m leaves of its tile and folds the tree in registers) or, where
    measured faster, the batched leaf launch plus the combine kernel (``choose_node_config``).
    """
    M, K, N, m = _check_leaf_operands(x, w, leaf_k)
    if leaf_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("leaf_dtype is bf16 or fp32")
    want = torch.bfloat16 if (m == 1 and leaf_dtype is torch.bfloat16) else torch.float32
    if out.dtype is not want or tuple(out.shape) != (M, N) or not out.is_contiguous():
        raise ValueError(f"leaf_node writes a contiguous [{M}, {N}] {want} buffer for m={m}")
    if M == 0:
        return out
    if want is torch.bfloat16:
        leaves(x, w, leaf_k, out.view(1, M, N))
        return out
    choice = config or choose_node_config(M, N, m, K, leaf_dtype)
    if not _node_plan_ok(choice, m, leaf_dtype, leaf_k):
        raise ValueError(f"{choice} cannot produce an fp32 node over {m} {leaf_dtype} leaves")
    name, swz, ras = seg.parse_choice(choice)
    if name.startswith(PAIR_PREFIX):
        ws = _typed_workspace(2 * M * N, torch.float32, x.device)
        _launch(config_ids()[name[len(PAIR_PREFIX):]], x, w, ws, M, N, K // 2, 2, M * N, leaf_k // seg.SEGMENT_ALIGN,
                False, swz, ras)
        extension().combine(ws, out, 2, M * N, M * N)
        return out
    if name.startswith(SPLIT_PREFIX):
        if m == 1 and leaf_dtype is torch.float32:
            # One FP32 leaf IS the node and combine<1> is a plain load/store: write it in place.
            _launch(config_ids()[name[len(SPLIT_PREFIX):]], x, w, out, M, N, leaf_k, 1, M * N, 0, False)
            return out
        ws = _typed_workspace(m * M * N, leaf_dtype, x.device)
        _launch(config_ids()[name[len(SPLIT_PREFIX):]], x, w, ws, M, N, leaf_k, m, M * N, 0, False, swz, ras)
        extension().combine(ws, out, m, M * N, M * N)
        return out
    _launch(config_ids()[name], x, w, out, M, N, K, 1, M * N, leaf_k // seg.SEGMENT_ALIGN if m > 1 else 0,
            leaf_dtype is torch.bfloat16 and m > 1, swz, ras)
    return out


def node_launch(M: int, N: int, m: int, K: int, leaf_dtype: torch.dtype = torch.float32):
    """The single-launch form of ``leaf_node``'s fp32 NODE plan at M rows: (config id, seg_k_tiles, round_leaf,
    swizzle, raster), or None when the plan is the split form (batched leaves + combine) or m == 1 bf16."""
    if leaf_dtype is not torch.float32 and m == 1:
        return None
    leaf_k = K // m
    choice = choose_node_config(M, N, m, K, leaf_dtype)
    if not _node_plan_ok(choice, m, leaf_dtype, leaf_k):
        return None
    name, swz, ras = seg.parse_choice(choice)
    if name.startswith((SPLIT_PREFIX, PAIR_PREFIX)):
        return None
    return (config_ids()[name], leaf_k // seg.SEGMENT_ALIGN if m > 1 else 0,
            leaf_dtype is torch.bfloat16 and m > 1, swz, ras)


def run_node(launch, x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    """``leaf_node`` of a resolved launch: ``(*node_launch(...), stash_for(...))`` of these operands' shape."""
    cid, seg_tiles, round_leaf, swizzle, raster, stash = launch
    M, K = x.shape
    N = w.shape[0]
    extension().run(cid, x, w, out, M, N, K, 1, N, K, K, M * N, seg_tiles, round_leaf, _SM_LIMIT, swizzle, raster,
                    stash)


def rp_overlap(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, launch, *, S: torch.Tensor, bounds: list, rows_c: int,
               W: int, rank: int, slots: int, R_own: int, R_peer: list, T_own: int, T_peer: list, flags: list,
               ctr: torch.Tensor, comm: int, rs: int, ag: int, fold_blocks: int = 0) -> torch.Tensor:
    """Row-parallel region at large M (csrc/mm_sm90_rp_overlap.cuh): per token chunk of ``rows_c`` rows the
    producer GEMM writes this rank's fp32 node (the launch ``leaf_node`` makes, ``launch`` from ``node_launch``),
    and the copy-engine reduce-scatter, owner fold (policy tree + one RNE) and all-gather of that chunk overlap
    the next chunk's GEMM. ``bounds``: chunk start rows ending with M, chunks of at most ``rows_c`` rows.
    ``out`` [M, N] bf16 receives the root on every rank."""
    cid, seg_tiles, round_leaf, swz, ras = launch
    stash = stash_for(config_names()[cid], x.device)
    extension().rp_overlap(cid, x, w, S, out, x.shape[1], seg_tiles, round_leaf, _SM_LIMIT, swz, ras, stash,
                           bounds, rows_c, rows_c // W, W, rank, slots, R_own, R_peer, T_own, T_peer, flags, ctr, comm, rs, ag,
                           fold_blocks)
    return out


# ------------------------------------------------------------------------------------- pik ROOT (TP1)
def _root_plan_ok(name: str, m: int, leaf_k: int) -> bool:
    name = seg.parse_choice(name)[0]
    if name.startswith(SPLIT_PREFIX):
        c = seg._CONFIGS.get(name[len(SPLIT_PREFIX):])
        return c is not None and c.levels == 0 and bool(c.out_fp32)
    c = seg._CONFIGS.get(name)
    return (c is not None and not c.out_fp32 and c.swap == 0 and (1 << c.levels) >= m and m > 1
            and leaf_k % seg.SEGMENT_ALIGN == 0)


def choose_root_config(M: int, N: int, m: int, K: int) -> str | None:
    """The bf16 ROOT plan of fp32 leaves (pik at TP1: the whole tree on one device), or None to leave the call to
    the FP32 node + rounding copy. Speed only, from the H100 sweeps (2026-12-08) of the Qwen3.5-35B-A3B,
    Qwen3.8-27B and legacy row-parallel sites at TP1 (m = 8).

    Either one launch -- the onchip fold, its root rounded where the epilogue stores it -- or
    ``split:<fp32 config>``: the batched leaf launch into a workspace and the combine kernel storing the rounded
    root, where the fold's one-CTA-per-tile K walk leaves the machine idle (few tiles)."""
    leaf_k = K // m
    if m != 8 or leaf_k % seg.SEGMENT_ALIGN:
        return None
    if M < 384:
        # a few 128-row tiles: eight independent leaf launches keep the machine busy; their planes are small
        return SPLIT_PREFIX + ("co_128x128_f32" if M > 64 else "ws_64x64_f32")
    if M < LARGE_M:
        return "co_128x128_t3s2@s4r0" if _tiles2(M, N, 128, 128) >= seg.H100_SM_COUNT * 2 else "co_128x128_t3s2"
    if leaf_k <= 64:
        # one K block per leaf: eight segment ends per tile; a 128x64 tile keeps all three levels in registers
        # (TP1 shared fc2, K 512: 0.32 -> 0.43-0.46 of cuBLAS bf16, H100 2026-12-11)
        return "co_128x64_t3"
    if leaf_k >= 2048:
        return "co_128x128_t3s2@s4r0"
    # two register levels, the top one stashed (TP1 out_proj, K 4096: 0.68-0.70 -> 0.76)
    return "co_128x128_t3s1@s2r0"


def leaf_root(x: torch.Tensor, w: torch.Tensor, leaf_k: int, out: torch.Tensor, *,
              config: str | None = None) -> torch.Tensor:
    """pik ROOT at TP1: ``out = round_bf16(tree over the m fp32 leaves)``, written straight into ``out`` (bf16) --
    the bits of the fp32 node rounded by a copy (one fp32 -> bf16 RNE of the same root), without the node."""
    M, K, N, m = _check_leaf_operands(x, w, leaf_k)
    if out.dtype is not torch.bfloat16 or tuple(out.shape) != (M, N) or not out.is_contiguous():
        raise ValueError(f"leaf_root writes a contiguous [{M}, {N}] bf16 buffer")
    if M == 0:
        return out
    choice = config or choose_root_config(M, N, m, K)
    if choice is None or not _root_plan_ok(choice, m, leaf_k):
        raise UnsupportedShape(f"no bf16 root plan for m={m} leaves of {leaf_k} ({choice})")
    name, swz, ras = seg.parse_choice(choice)
    if name.startswith(SPLIT_PREFIX):
        ws = _typed_workspace(m * M * N, torch.float32, x.device)
        _launch(config_ids()[name[len(SPLIT_PREFIX):]], x, w, ws, M, N, leaf_k, m, M * N, 0, False, swz, ras)
        extension().combine(ws, out, m, M * N, M * N)
        return out
    _launch(config_ids()[name], x, w, out, M, N, K, 1, M * N, leaf_k // seg.SEGMENT_ALIGN, False, swz, ras)
    return out
