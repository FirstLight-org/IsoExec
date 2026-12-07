"""The JIT kernels a DeepSeek-V4.1-Flash low-bit deployment needs, DERIVED from its declaration, and the sweep that
compiles them (the GLM-5.3 mechanism, ``models/glm5_3_flash/prebuilt_sweep.py``, on V4.1's kernels).

    python -m isoexec.models.deepseek_v4_1_flash.prebuilt_sweep --config CKPT/config.json --recipe sm100_lowbit_native \
        --engine 4:4 --max-num-batched-tokens 4096 --max-num-seqs 128 [--trainer 1:4 --trainer-max-tokens 1536] \
        --dir STORE                                       list (CPU) what the declaration needs and what STORE lacks
        ... --sweep                                       on a GPU: compile everything into STORE, record it
        ... --replay                                      on a GPU, with ISOEXEC_PREBUILT_ONLY=1: launch every grid
                                                          point again; a kernel the store lacks is a named refusal
        ... --side engine                                 only one side's signatures
        ... --kind v41_fp8_proj [--kind ...]              only these signature kinds
        ... --replay --every-m                            replay every row count, not one per class (checks them)

``--engine TP:EP`` / ``--trainer TP:EP`` are the sides' placements (the engine's ``tensor_parallel_size`` and its EP
degree; the trainer's Megatron TP and EP); a side without one is not derived. The recipe is the config's declaration
(``config.recipe_of``) unless ``--recipe`` declares it, as ``hf_overrides`` / the run script do for the engine.

The engine needs no sweep to serve without compiling: ``warm_engine`` launches its side's list at preparation (the
first ``V41Layer.prepare_engine_execution`` of the process: weights loaded, before vLLM's memory profile, warm-up and
graph capture), compiling what the JIT cache lacks there. A swept store only makes that warm a load.
``ISOEXEC_DG_JIT_SEAL=load`` proves it: a DeepGEMM compile after the worker's ``load_model`` fails, naming the kernel
(``ops/prebuilt_env.seal``); ``serve`` seals at the end of vLLM's warm-up and capture (also Triton). The trainer is the
same: ``warm_trainer`` launches the trainer side's list once its rows are placed (``DeepseekV41ForCausalLM.
warm_trainer_kernels``, called by the Megatron factory with the capture bound, before the checkpoint load and the
first step), and ``ISOEXEC_DG_JIT_SEAL=train`` refuses any DeepGEMM or Triton compile in that process after its
preparation (``DeepseekV41ForCausalLM.bind_trainer_state``, after the load).

What is derived (``signatures``): every DeepGEMM JIT signature the low-bit layers form at the ENGINE's and at the
TRAINER's placement, each with the largest row count M a launch of it can have:

    engine     a step's rows: ``max(max_num_batched_tokens, max_num_seqs)`` -- a prefill / mixed step is bounded by
               the token budget, a decode step by the seats (padded to a capture size <= the seats)
    trainer    the rows of one launch: the Megatron capture bound (``trainer_capture_max_tokens``); every TP rank
               holds all of them (the token-wise projections run on all rows)

Shapes at TP ``tp`` (``holders.py``, ``ops/attention/deepseek_v41_cache_sm100``, ``mm/deepseek_fp8_sm100``):

    v41_fp8_proj    the MXFP8 projections (``deepseek_fp8_sm100.ops.project``: the activation quantizer
                    ``mx_quantize<K, rule, rows-per-warp>`` and DeepGEMM's ``sm100_fp8_fp4_gemm_1d1d`` at gran-K 32),
                    one chain over K, BF16, rule ``fi``: ``wq_a`` [q_lora, H], ``wkv`` [D, H] (the decoder entry's,
                    and the window KV), the engine's packed ``wq_a | wkv`` [q_lora + D, H] (``pack_shared_input_rows``),
                    ``wq_b`` (column shard) [heads D / tp, q_lora], the indexer's ``wq_b`` [index heads 128, q_lora]
                    (replicated), the engine's packed ``wq_b | indexer wq_b`` (``pack_qr_rows``), Engram's ``wkv``
                    [H (hc + 1), engram width] (Engram rows only); on the TRAINER also ``wo_b`` at its segments and
                    root (below) by rule ``dg``: under autograd wo_b reads wo_a's exact BF16 decode (``ops.
                    attention_lowbit``), the same bits as the codes (``Fp8Linear.codes``) and its own quantizer
    v41_fp8_codes   ``wo_b`` on wo_a's MXFP8 output as produced (``project_codes``): [H, o_groups o_lora / tp] at the
                    declared ``8 / tp`` segments, FP32 root at tp > 1 (the composition's cross-rank tree adds the rest)
    v41_fp8_quant   the TRAINER's MoE straight-through backward recomputes FC1 on ``q_fi`` of its routed rows
                    (``moe/deepseek_v41_sm100/lowbit_training.fi_decode``): the activation quantizer alone,
                    ``mx_quantize<H, fi, rows-per-warp>``, on a route count that is not the projections' row bound
                    (every route of a call, shared rows included, and under EP the routes an owner receives), so
                    both of its warp layouts
    v41_woa_fp8     ``wo_a`` (``ops.woa_fp8``: DeepGEMM ``fp8_einsum("bhr,hdr->bhd", recipe (1, 1, 32))``, kernel
                    ``sm100_fp8_gemm_1d1d``) over the rank's ``o_groups / tp`` groups, in wo_b's operand layout
    v41_bf16_mm     ``ops.mm``'s decode-row path (``deepgemm_sm100.segtree``: the published-S tree's segments on
                    DeepGEMM) up to ``SEGTREE_MM_ROWS`` rows (``SEGTREE_MM_NARROW_ROWS`` for N <= 64); above it the
                    AOT ``mm_sm100`` plans: the compressor's ``wkv`` (ratio 1) / ``wkv | wgate`` (ratio 2), FP32
                    roots; the indexer's padded ``weights_proj`` [64, H]; the index keys' ``wk`` [128, D]
    v41_router      the router (``mega.route_select``: ``router_sm100.route``) at EVERY row count 1..M: its MegaGate
                    launch plan follows the row count and is not a function of ceil(M / 16), and between
                    ``MEGA_SKIP`` the router runs the two-launch path instead
    seg_partials    the router's two-launch path (``segtree.partials`` of [E, H] at 4 segments): rows inside
                    ``MEGA_SKIP``, and every capture size, where ``route`` falls back to it for a (stream, rows) the
                    MegaGate has not run on before capture

What is not here: the low-bit MegaMoE (``mega_lowbit``). Its kernel holds the EP degree, the per-rank capacity and the
tile geometry; ``V41Layer.prepare_expert_workspace`` compiles every tile geometry of the workspaces it places inside
the same preparation, before the seal: on one host the dispatch workspace (``mega_lowbit.warm``) and, for replicated
rows, the replicated-input one (``mega_lowbit.warm_replicated``), both collective; a group the admission refuses its
fixed-order path's single-rank workspaces (``providers.prepare_lowbit_fixed_order``). At EP 1 the first eager call
warms the single-rank workspace (``providers._lowbit_local_moe``). The low-bit layers launch no Triton kernel and
no other JIT kernel (the rest are the AOT extensions ``ops.prebuilt`` builds). At trainer TP > 1 the head's
input-gradient TP sum does (pik's tree all-reduce, generated per transport branch): ``warm_trainer_tp`` runs that sum
on the TP group at placement, collective, so no branch a microbatch reaches is first taken after the seal.

How a DeepGEMM kernel depends on M (the GLM sweep's argument, ``glm5_3_flash/prebuilt_sweep.py``): the JIT key is the
generated source, M is never compiled in (``compiled_dims`` "nk"), and the heuristic's layout (block M, multicast,
waves) is a function of ``q = ceil(M / 16)`` and the static signature only, so ONE launch per q, at M = 16 q, compiles
the kernel of every M in ``(16 (q - 1), 16 q]``: the grid ``GRID = 16`` over ``[1, M_max]`` is exhaustive for the
GEMMs (``v41_fp8_proj``, ``v41_fp8_codes``, ``v41_woa_fp8``, ``v41_bf16_mm``, ``seg_partials``). The activation
quantizer's only M dependence is ``rows >= 2048`` (four rows per warp), a multiple of 16, so the same grid covers it.

``--sweep`` writes ``STORE/v41_sweep.json``: per signature the largest M covered (and the device's SM count, which
enters every layout).
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

RECORD = "v41_sweep.json"
GRID = 16                                    #: the layout of a plain GEMM is a function of ceil(M / GRID)
M_DEPENDENT = ("v41_fp8_proj", "v41_fp8_codes", "v41_woa_fp8", "v41_bf16_mm", "seg_partials")
QUANT_WIDE_ROWS = 2048                       #: ``mx_quantize`` runs four rows a warp from this row count, one below
WARP_LAYOUTS = ("v41_fp8_quant",)            #: launched once per warp layout (its only M dependence)
EVERY_M = ("v41_router",)                    #: launched at every row count (no class theory)
SIDES = ("engine", "trainer")
#: the experts' router segments (``router_sm100.declared_segments``: 4 for every H % 256 == 0)
ROUTER_SEGMENTS = 4


def _key(row: dict) -> str:
    return json.dumps(row, sort_keys=True)


def bounds(*, max_num_batched_tokens: int, max_num_seqs: int, trainer_max_tokens: int | None = None) -> dict:
    """Largest row count of one launch on each side."""
    out = {"engine": int(max(max_num_batched_tokens, max_num_seqs))}
    if trainer_max_tokens is not None:
        out["trainer"] = int(trainer_max_tokens)
    return out


def signatures(cfg, recipe: str, *, side: str, tp: int, ep: int, rows: int) -> dict:
    """``{signature json: largest M}`` of every DeepGEMM kernel the low-bit layers launch on ``side`` at TP ``tp`` /
    EP ``ep``, ``rows`` rows per launch (the module docstring). Another recipe derives nothing here (empty)."""
    from isoexec.ops.attention.deepseek_v41_cache_sm100 import ops as aops
    from isoexec.ops.mm.deepseek_fp8_sm100.deployment import TP_LEAVES

    from .config import LOWBIT_RECIPE

    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")
    if recipe != LOWBIT_RECIPE or rows < 1:
        return {}
    if TP_LEAVES % tp:
        raise ValueError(f"TP {tp} does not divide the declared {TP_LEAVES} wo_b segments")
    aops.lowbit_supported(cfg, tp)
    engine = side == "engine"
    out: dict = {}

    def add(row, m):
        key = _key(row)
        out[key] = max(out.get(key, 0), int(m))

    H, D, q_lora = cfg.hidden_size, cfg.head_dim, cfg.q_lora_rank
    heads = cfg.num_attention_heads
    kinds = cfg.kinds
    index_q = cfg.index_n_heads * cfg.index_head_dim

    def proj(n, k):
        add({"kind": "v41_fp8_proj", "n": n, "k": k, "segments": 1, "rule": "fi", "out_dtype": "bfloat16"}, rows)

    # attention: the query side on every row; the window wkv on every row but the decoder's FULL layer (its entry
    # projects it, on every token); the engine packs what reads the same input
    proj(q_lora, H)                                                                   # wq_a
    proj(D, H)                                                                        # wkv (and the entry's)
    proj(heads * D // tp, q_lora)                                                     # wq_b (column shard)
    if any(i in cfg.index_source_layer_ids for i in range(len(kinds))):
        proj(index_q, q_lora)                                                         # indexer wq_b
        if engine:
            proj(heads * D // tp + index_q, q_lora)                                   # wq_b | indexer wq_b
    if engine:
        proj(q_lora + D, H)                                                           # wq_a | wkv
    if any(k.engram is not None for k in kinds):
        proj(H * (cfg.hc_mult + 1), cfg.engram_width())                               # Engram wkv
    wo_b = {"n": H, "k": cfg.o_groups * cfg.o_lora_rank // tp, "segments": TP_LEAVES // tp,
            "out_dtype": "float32" if tp > 1 else "bfloat16"}
    add({"kind": "v41_fp8_codes", **wo_b}, rows)                                     # wo_b (no grad)
    if not engine:
        add({"kind": "v41_fp8_proj", **wo_b, "rule": "dg"}, rows)                    # wo_b under autograd
        add({"kind": "v41_fp8_quant", "k": H, "rule": "fi"}, QUANT_WIDE_ROWS)        # MoE backward's FC1 recompute
    add({"kind": "v41_woa_fp8", "groups": cfg.o_groups // tp, "rank": cfg.o_lora_rank,
         "k": heads // cfg.o_groups * D}, rows)                                       # wo_a

    # BF16 projections on ops.mm's decode-row path (DeepGEMM segment GEMMs up to its row bounds; AOT above)
    def mm(n, k, root_fp32):
        limit = aops.SEGTREE_MM_NARROW_ROWS if n <= 64 else aops.SEGTREE_MM_ROWS
        add({"kind": "v41_bf16_mm", "n": n, "k": k, "root_fp32": root_fp32, "inference": engine}, min(rows, limit))

    ratios = {cfg.compress_ratios[i] for i in cfg.kv_source_layer_ids if i < len(kinds)}
    if any(k.is_entry for k in kinds):
        ratios.add(cfg.compress_ratios[cfg.boundary])                                 # the entry's compressor
    for ratio in sorted(r for r in ratios if r):
        mm(D if ratio == 1 else 2 * D, H, True)                                       # compressor wkv (| wgate)
    if any(i in cfg.index_source_layer_ids for i in range(len(kinds))):
        mm(64, H, False)                                                              # indexer weights_proj (64)
        mm(cfg.index_head_dim, D, False)                                              # index keys' wk

    # the router: MegaGate at every row count, the two-launch path's segment GEMMs on the grid
    add({"kind": "v41_router", "experts": cfg.n_routed_experts, "hidden": H, "top_k": cfg.num_experts_per_tok,
         "routed_scale": float(cfg.routed_scaling_factor), "inference": engine}, rows)
    add({"kind": "seg_partials", "n": cfg.n_routed_experts, "k": H, "segments": ROUTER_SEGMENTS, "noswap": True,
         "inference": engine}, rows)
    return out


def covered(m: int) -> int:
    """The largest M the grid launch for ``m`` covers: every M up to the next multiple of ``GRID``."""
    return -(-m // GRID) * GRID


def grid(row: dict, m: int, *, every: bool = False) -> list:
    """One representative row count for every row class up to covered(m) (``every``: every row count instead)."""
    if row["kind"] in EVERY_M:
        return list(range(1, m + 1))
    if row["kind"] in WARP_LAYOUTS:
        return [r for r in (GRID, QUANT_WIDE_ROWS) if r <= m]
    if row["kind"] not in M_DEPENDENT:
        return [1]
    if every:
        return list(range(1, covered(m) + 1))
    return list(range(GRID, covered(m) + 1, GRID))


@lru_cache(maxsize=1)
def build_identity() -> dict:
    """Identify the runtime and sources that select and compile the derived JIT kernels."""
    from importlib.metadata import version

    from isoexec.ops import prebuilt
    from isoexec.ops._vendor.deep_gemm._extension import source_digest
    from isoexec.ops.mm.deepgemm_sm100 import ops as dg_ops

    ops = Path(prebuilt.__file__).parent
    wrappers = ("mm/deepgemm_sm100/jit_warm.py", "mm/deepgemm_sm100/ops.py", "mm/deepgemm_sm100/segtree.py",
                "mm/deepseek_fp8_sm100/ops.py", "attention/deepseek_v41_cache_sm100/ops.py",
                "moe/router_sm100/ops.py", "moe/deepseek_v41_sm100/mega.py")
    return {"deepgemm": source_digest(), "toolchain": prebuilt.toolchain(), "triton": version("triton"),
            "deepgemm_launch": {"pdl": dg_ops.PDL, "early": dg_ops.EARLY},
            "wrappers": {name: hashlib.sha256((ops / name).read_bytes()).hexdigest() for name in wrappers}}


def read_record(root: Path) -> dict:
    path = Path(root) / RECORD
    if path.is_file():
        state = json.loads(path.read_text())
        if state.get("schema") == 1 and state.get("build") == build_identity() and state.get("grid") == GRID:
            return state
    return {"entries": {}}


def missing(root: Path, need: dict) -> list:
    """``[(signature, needed M, covered M or None)]`` the store's sweep record lacks, sorted."""
    entries = read_record(root).get("entries", {})
    return [(key, m, entries.get(key)) for key, m in sorted(need.items()) if entries.get(key, 0) < m]


# ------------------------------------------------------------------------------------------------ launches
class _WoA:
    """A stand-in attention holder for ``ops.woa_fp8``: ``wo_a`` holding zero E4M3 codes and UE8M0 32 x 32 scales."""

    def __init__(self, groups, rank, k, device):
        import torch
        self.wo_a = torch.nn.Module()
        with torch.inference_mode(False):         # the weight cache keys on version counters (normal tensors)
            self.wo_a.register_buffer("weight", torch.zeros((groups * rank, k), dtype=torch.float8_e4m3fn,
                                                            device=device))
            self.wo_a.register_buffer("scale", torch.zeros((groups * rank // 32, k // 32), dtype=torch.uint8,
                                                           device=device))


def _launch(row: dict, m: int, pool: dict, device, cfg) -> None:
    import torch

    def zeros(*shape, dtype=torch.bfloat16):
        key = (shape[1:], dtype)
        buf = pool.get(key)
        if buf is None or buf.shape[0] < shape[0]:
            buf = pool[key] = torch.zeros(shape, dtype=dtype, device=device)
        return buf[:shape[0]]

    kind = row["kind"]
    if kind in ("v41_fp8_proj", "v41_fp8_codes"):
        from isoexec.ops.mm.deepseek_fp8_sm100 import ops as fp8
        n, k = row["n"], row["k"]
        w = pool.get("w")
        if w is None:
            w = pool["w"] = fp8.Fp8Weight(torch.zeros((n, k), dtype=torch.float8_e4m3fn, device=device),
                                          torch.zeros((-(-n // 32), k // 32), dtype=torch.uint8, device=device),
                                          fp8.packed_scales(n, k, device))
        out_dtype = getattr(torch, row["out_dtype"])
        if kind == "v41_fp8_proj":
            fp8.project(zeros(m, k), w, row["segments"], rule=row["rule"], out_dtype=out_dtype)
        else:
            fp8.project_codes(zeros(m, k, dtype=torch.float8_e4m3fn), fp8.packed_scales(m, k, device), w,
                              row["segments"], out_dtype=out_dtype)
        return
    if kind == "v41_fp8_quant":
        from isoexec.ops.mm.deepseek_fp8_sm100 import ops as fp8
        fp8.quantize(zeros(m, row["k"]), row["rule"])
        return
    if kind == "v41_woa_fp8":
        from isoexec.ops.attention.deepseek_v41_cache_sm100 import ops as aops
        holder = pool.get("woa")
        if holder is None:
            holder = pool["woa"] = _WoA(row["groups"], row["rank"], row["k"], device)
        tp = cfg.o_groups // row["groups"]
        data = zeros(m, row["groups"], row["k"], dtype=torch.float8_e4m3fn)
        aligned = -(-m // 4) * 4
        scale = torch.zeros((row["groups"], row["k"] // 128, aligned), dtype=torch.int32,
                            device=device).permute(2, 0, 1)[:m]      # dualrail.alloc_lowbit_out's layout
        aops.woa_fp8(holder, (data, scale), cfg, m, None, tp, gemm_scales=True)
        return
    if kind == "v41_bf16_mm":
        from isoexec.ops.attention.deepseek_v41_cache_sm100 import ops as aops
        aops.mm(zeros(m, row["k"]), zeros(row["n"], row["k"]), root_fp32=row["root_fp32"])
        return
    if kind == "v41_router":
        from isoexec.ops.moe.deepseek_v41_sm100 import mega
        from isoexec.ops.quant.deepseek_v41_native.spec import ROUTER_RENORM
        e, h = row["experts"], row["hidden"]
        if "router_w" not in pool:
            pool["router_w"] = torch.zeros((e, h), dtype=torch.bfloat16, device=device)
            pool["router_b"] = torch.zeros(e, dtype=torch.float32, device=device)
        mega.route_select(zeros(m, h), pool["router_w"], pool["router_b"], top_k=row["top_k"],
                          routed_scale=row["routed_scale"], renorm=ROUTER_RENORM)
        return
    from isoexec.ops.mm.deepgemm_sm100 import jit_warm
    jit_warm._call(row, m, pool, device)


def _run(row: dict, launches: list, device, cfg) -> None:
    """Launch ``row`` at each row count of ``launches`` on zero operands, through the production entry point in the
    signature's own mode (inference mode where the row says so), one launch at a time; the operands are freed after
    the last one and the allocator's blocks handed back to the driver (inside a scratch scope: also when the runtime
    routes the load's allocations to a pool, e.g. vLLM's sleep mode)."""
    import torch

    from isoexec.core.scratch import scratch_scope

    mode = torch.inference_mode() if row.get("inference", True) else contextlib.nullcontext()
    pool: dict = {}
    with scratch_scope():
        with mode, torch.no_grad():
            for rows in launches:
                _launch(row, rows, pool, device, cfg)
                torch.cuda.synchronize(device)      # a kernel compiled here runs for the first time: one at a time
        torch.cuda.synchronize(device)
        pool.clear()
    torch.cuda.empty_cache()


_WARMED: set = set()


def warm_engine(cfg, recipe: str, *, tp: int, ep: int, rows: int, log=print) -> dict | None:
    """At engine preparation (weights loaded, before vLLM's memory profile, warm-up and graph capture): launch every
    row class of every kernel signature the ENGINE side derives (``rows`` per launch: the running engine's own step
    bound) once on zero operands, so whatever the JIT cache lacks compiles here and nothing compiles while serving.
    Rank-local: no collective, and every rank runs the same sorted list. The operands are temporary (freed, and the
    allocator's blocks returned, after each signature), and the launches are the production entry points writing only
    their own outputs, so no later step's numerics or memory budget changes. Once per process and list. Returns
    ``{"signatures", "launches", "seconds"}`` (None: nothing launched: no GPU, inside a capture, already warm, or a
    recipe this module derives nothing for)."""
    done = _warm("engine", cfg, recipe, tp, ep, rows)
    if done is not None:
        log(f"[v41-warm] engine tp {tp} / ep {ep}, rows <= {rows}: {done['signatures']} kernel signatures, "
            f"{done['launches']} launches in {done['seconds']} s", flush=True)
    return done


def warm_trainer(cfg, recipe: str, *, tp: int, ep: int, rows: int, log=print) -> dict | None:
    """``warm_engine`` for the TRAINER side (its placement, ``rows`` per launch: the capture bound), before the first
    step: the low-bit forward's (logprob pass's) kernels compile, or load from the JIT cache, here."""
    done = _warm("trainer", cfg, recipe, tp, ep, rows)
    if done is not None:
        log(f"[v41-warm] trainer tp {tp} / ep {ep}, rows <= {rows}: {done['signatures']} kernel signatures, "
            f"{done['launches']} launches in {done['seconds']} s", flush=True)
    return done


def tp_grad_sum_ladder(rows: int) -> list:
    """The row counts ``warm_trainer_tp`` sums at: every power of two up to ``rows``, and ``rows``. The sum's
    transport branch is monotone in the payload (one-shot P2P, then two-shot push, then NCCL above the trainer's P2P
    cap), and its kernels specialise on nothing else a multiple of the width can change, so a microbatch of any
    1..rows tokens takes a branch one of these took."""
    rows = int(rows)
    return sorted({1 << i for i in range(rows.bit_length()) if 1 << i <= rows} | ({rows} if rows > 0 else set()))


def warm_trainer_tp(group, *, width: int, rows: int, device=None, log=print, sp: bool = False) -> dict | None:
    """TRAINER side, TP > 1, at its placement and before the ``train`` seal: the head's input-gradient TP sum (the
    Megatron-bound ``tp_copy`` backward, ``tp_bytes.tree_grad_sum``) once per ``tp_grad_sum_ladder(rows)`` row count,
    on BF16 ``[rows, width]`` partials that differ by rank. Its Triton kernels (pik's P2P tree one-shot and two-shot at
    each vec layout the group admits, the NCCL transport's tree above the P2P cap) are generated at first use of each
    branch, which without this is the first backward. Under SP (``sp``) the head's input seam is the sequence gather
    instead (forward bytes, ``tp_bytes._gather_dim0``, the block's own equal-chunk gathers too; backward the fixed-tree
    reduce-scatter, ``tree_grad_reduce_scatter``): both run at the ladder's row counts that TP divides, each rank
    holding its chunk. Collective over ``group``: every TP rank runs the same ladder in the same order. Returns
    ``{"sums", "seconds"}`` (None: TP 1, no GPU, or inside a capture)."""
    import torch
    import torch.distributed as dist

    from isoexec.ops.collectives.tp_bytes import _gather_dim0, tree_grad_reduce_scatter, tree_grad_sum

    if group is None or dist.get_world_size(group) == 1:
        return None
    if device is None:
        if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
            return None
        device = torch.device("cuda", torch.cuda.current_device())
    ladder = tp_grad_sum_ladder(rows)
    rank = dist.get_rank(group)
    t0 = time.time()
    # Non-zero partials that differ by rank, so each vec layout's admission compares real sums.
    flat = (torch.arange(ladder[-1] * width, device=device, dtype=torch.float32).remainder(251).sub(125)
            .mul(2.0 ** -7 * (rank + 1)).to(torch.bfloat16))
    world, sums = dist.get_world_size(group), 0
    for r in ladder:
        if not sp:
            tree_grad_sum(flat[: r * width].view(r, width), group)
        elif r % world == 0:
            tree_grad_reduce_scatter(flat[: r * width].view(r, width), group)
            _gather_dim0(flat[: r // world * width].view(r // world, width), world, group)
        else:
            continue
        sums += 1
    del flat
    done = {"sums": sums, "seconds": round(time.time() - t0, 1)}
    log(f"[v41-warm] trainer tp {world}{' sp' if sp else ''} grad sum, rows <= {rows}: {done['sums']} sums "
        f"in {done['seconds']} s", flush=True)
    return done


def _warm(side, cfg, recipe, tp, ep, rows) -> dict | None:
    import torch

    if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
        return None
    need = signatures(cfg, recipe, side=side, tp=tp, ep=ep, rows=rows)
    device = torch.device("cuda", torch.cuda.current_device())
    key = (side, str(device), _key(need))
    if not need or key in _WARMED:
        return None
    from isoexec.core import load_timers

    t0, launches = time.time(), 0
    with load_timers.phase(f"dg_jit.warm.{side}"):
        for sig, m in sorted(need.items()):
            row = json.loads(sig)
            points = grid(row, m)
            _run(row, points, device, cfg)
            launches += len(points)
    _WARMED.add(key)
    return {"signatures": len(need), "launches": launches, "seconds": round(time.time() - t0, 1)}


def sweep(root: Path, need: dict, cfg, *, record: bool = True, every: bool = False, log=print) -> dict:
    """Launch every grid point of every signature of ``need`` on zero operands (the production entry points, in the
    signature's own mode). ``record``: write the sweep record after every signature; False (a replay under
    prebuilt-only mode): nothing is written. ``every``: every row count of each class (``grid(every=True)``)."""
    import torch

    device = torch.device("cuda", torch.cuda.current_device())
    root = Path(root)
    state = read_record(root) if record else {"entries": {}}
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    if record and state.get("num_sms", sms) != sms:
        raise ValueError(f"{root / RECORD} was swept on a device of {state['num_sms']} SMs; this one has {sms} "
                         f"(the SM count enters every layout)")
    metadata = {"schema": 1, "build": build_identity(), "grid": GRID, "num_sms": sms,
                "device": torch.cuda.get_device_name(device)}
    folder = root / "dg-jit" / "cache"
    done = {}
    for key, m in sorted(need.items()):
        row = json.loads(key)
        launches = grid(row, m, every=every)
        before, t0 = len(os.listdir(folder)) if folder.is_dir() else 0, time.time()
        _run(row, launches, device, cfg)
        added = (len(os.listdir(folder)) if folder.is_dir() else 0) - before
        done[key] = covered(m) if row["kind"] in M_DEPENDENT else m
        if record:
            with (root / (RECORD + ".lock")).open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                state = read_record(root)
                if state.get("num_sms", sms) != sms:
                    raise ValueError(f"concurrent sweep used a different SM count in {root}")
                state.update(metadata)
                state["entries"][key] = max(state["entries"].get(key, 0), done[key])
                tmp = root / (RECORD + ".tmp")
                tmp.write_text(json.dumps(state, sort_keys=True, indent=0))
                os.replace(tmp, root / RECORD)
        log(f"[v41-sweep] {key}: {len(launches)} launches (M <= {done[key]}), {added} DeepGEMM kernels added, "
            f"{time.time() - t0:.1f} s", flush=True)
    return done


def _placement(text: str, flag: str) -> tuple[int, int]:
    try:
        tp, ep = (int(v) for v in text.split(":"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{flag} takes TP:EP, got {text!r}") from None
    if tp < 1 or ep < 1:
        raise argparse.ArgumentTypeError(f"{flag}: degrees are >= 1, got {text!r}")
    return tp, ep


def main(argv=None) -> int:
    from .config import LOWBIT_RECIPE, RECIPES, recipe_of, text_geometry

    ap = argparse.ArgumentParser(prog="deepseek_v4_1_flash.prebuilt_sweep")
    ap.add_argument("--config", required=True, type=Path, help="the checkpoint's config.json (or its directory)")
    ap.add_argument("--recipe", choices=RECIPES, help="declare the recipe (default: the config's isoexec_recipe)")
    ap.add_argument("--engine", type=lambda s: _placement(s, "--engine"), metavar="TP:EP",
                    help="the engine's placement (tensor_parallel_size, EP degree)")
    ap.add_argument("--max-num-batched-tokens", type=int, help="the engine's scheduler token budget")
    ap.add_argument("--max-num-seqs", type=int, help="the engine's seats")
    ap.add_argument("--trainer", type=lambda s: _placement(s, "--trainer"), metavar="TP:EP",
                    help="the trainer's placement (Megatron TP, EP)")
    ap.add_argument("--trainer-max-tokens", type=int, help="the trainer's rows per launch (the capture bound)")
    ap.add_argument("--dir", required=True, type=Path, help="the prebuilt store")
    ap.add_argument("--sweep", action="store_true", help="GPU: compile every kernel of the list into the store")
    ap.add_argument("--replay", action="store_true", help="GPU, ISOEXEC_PREBUILT_ONLY=1: launch the grid again")
    ap.add_argument("--all", action="store_true", help="sweep signatures the record already covers too")
    ap.add_argument("--side", action="append", choices=SIDES, default=[],
                    help="only this side's signatures (default: every side declared)")
    ap.add_argument("--every-m", action="store_true",
                    help="with --replay: launch every row count of each class, not one per class (checks the classes)")
    ap.add_argument("--kind", action="append", default=[], help="only these signature kinds")
    args = ap.parse_args(argv)
    config = args.config / "config.json" if args.config.is_dir() else args.config
    raw = json.loads(config.read_text())
    if args.recipe:
        raw["isoexec_recipe"] = args.recipe
    recipe = recipe_of(raw)
    if recipe != LOWBIT_RECIPE:
        ap.error(f"the derivation covers the low-bit recipe ({LOWBIT_RECIPE}); this config executes {recipe}")
    cfg = text_geometry(raw)
    if args.every_m and not args.replay:
        ap.error("--every-m replays (ISOEXEC_PREBUILT_ONLY=1): it compiles nothing")
    places = {}
    if args.engine:
        if args.max_num_batched_tokens is None or args.max_num_seqs is None:
            ap.error("--engine needs --max-num-batched-tokens and --max-num-seqs")
        places["engine"] = (*args.engine, bounds(max_num_batched_tokens=args.max_num_batched_tokens,
                                                 max_num_seqs=args.max_num_seqs)["engine"])
    if args.trainer:
        if args.trainer_max_tokens is None:
            ap.error("--trainer needs --trainer-max-tokens")
        places["trainer"] = (*args.trainer, int(args.trainer_max_tokens))
    sides = tuple(args.side) or tuple(places)
    if not sides or any(s not in places for s in sides):
        ap.error("declare the placement of every side to derive (--engine TP:EP ..., --trainer TP:EP ...)")
    need: dict = {}
    for side in sides:
        tp, ep, rows = places[side]
        got = signatures(cfg, recipe, side=side, tp=tp, ep=ep, rows=rows)
        print(f"[v41-sweep] {side}: tp {tp} / ep {ep}, rows per launch {rows}: {len(got)} signatures", flush=True)
        for key, m in got.items():
            need[key] = max(need.get(key, 0), m)
    if args.kind:
        need = {key: m for key, m in need.items() if json.loads(key)["kind"] in args.kind}
    lacking = missing(args.dir, need)
    by_kind: dict = {}
    for key in need:
        kind = json.loads(key)["kind"]
        by_kind[kind] = by_kind.get(kind, 0) + 1
    print(f"[v41-sweep] union: {len(need)} signatures {by_kind}; grid launches "
          f"{sum(len(grid(json.loads(k), m)) for k, m in need.items())}; the record of {args.dir} lacks {len(lacking)}",
          flush=True)
    if not (args.sweep or args.replay):
        for key, m, have in lacking:
            print(f"[v41-sweep] MISSING {key} needs M <= {m}, covered {have}")
        return 1 if lacking else 0
    from isoexec.ops import prebuilt_env

    if Path(os.environ.get(prebuilt_env.ENV_DIR, "")).resolve() != args.dir.resolve():
        print(f"[v41-sweep] {prebuilt_env.ENV_DIR} must be {args.dir} before the process starts", file=sys.stderr)
        return 2
    if args.replay != prebuilt_env.prebuilt_only():
        print(f"[v41-sweep] --replay runs with {prebuilt_env.ENV_ONLY}=1, --sweep without", file=sys.stderr)
        return 2
    todo = need if (args.all or args.replay) else {key: m for key, m, _ in lacking}
    t0 = time.time()
    sweep(args.dir, todo, cfg, record=args.sweep, every=args.every_m)
    print(f"[v41-sweep] {'replayed' if args.replay else 'swept'} {len(todo)} signatures in {time.time() - t0:.0f} s"
          + ("; nothing compiled (compilation is forbidden in this process)" if args.replay else ""), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
