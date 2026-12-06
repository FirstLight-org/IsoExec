"""The prebuilt kernels a GLM-5.3-Flash deployment needs, DERIVED from its declaration, and the sweep that compiles them.

    python -m isoexec.models.glm5_3_flash.prebuilt_sweep --deployment D.json [--deployment D2.json ...] \
        --config CKPT/config.json --dir STORE            list (CPU) what the declarations need and what STORE lacks
        ... --sweep                                      on a GPU: compile everything into STORE, record it
        ... --replay                                     on a GPU, with ISOEXEC_PREBUILT_ONLY=1: launch every grid
                                                         point again; a kernel the store lacks is a named refusal
        ... --extra '{"kind": ...}:M'                    one more signature beside the derived list (not a hosted
                                                         layer's kernel: e.g. the tests' in-process oracle head)
        ... --kind seg_leaf [--kind ...]                 only these signature kinds (list, sweep or replay a subset)
        ... --side engine                                only one side's signatures (the engine's: what
                                                         ``warm_engine`` launches at engine preparation; the
                                                         trainer's: what ``warm_trainer`` launches at placement)
        ... --replay --every-m                           replay every row count, not one per class (checks them)

The engine needs no sweep to serve without compiling: ``warm_engine`` launches its side's list at preparation
(``GlmLayer.prepare_engine_execution``, before vLLM's memory profile and graph capture), compiling what the JIT cache
lacks there. A swept store only makes that warm a load. ``ISOEXEC_DG_JIT_SEAL=load`` proves it: a DeepGEMM compile
after the worker's ``load_model`` fails, naming the kernel (``ops/prebuilt_env.seal``). The trainer is the same:
``warm_trainer`` launches the trainer side's list when the first layer is placed (``GlmLayer._place``), before the
first training step, at TP > 1 with the TP group's sums and the attention output's TP merge (``warm_trainer_tp``),
at EP > 1 with the EP group's sum of replicated gradients (``warm_trainer_ep``), and ``ISOEXEC_DG_JIT_SEAL=train``
then refuses any DeepGEMM or Triton compile in that process.

What is derived (``signatures``): every DeepGEMM JIT signature (the rows of ``ops/mm/deepgemm_sm100/jit_warm``:
kernel kind, static shape, segment count, output dtype, inference / grad mode) and every shape-specialised Triton
kernel the hosted layers form at the ENGINE's and at the TRAINER's placement of a declaration, each with the largest
row count M a launch of it can have:

    trainer    ``trainer_max_tokens`` tokens per microbatch (8192): every TP rank of a group holds all of them
               (the token-wise projections run on all rows; the MoE on the rank's home rows)
    engine     a step's rows: ``max(max_num_batched_tokens, max_num_seqs)`` -- a prefill / mixed step is bounded by
               the token budget, a decode step by the seats (and is padded to a capture size <= the seats)

Shapes per placement (tp, ep), from ``layers.py`` / ``attention.py`` / ``seams.py``, for an FP8 checkpoint (a BF16
checkpoint under ``projection: bf16_master``: ``_bf16_rows`` below):

    sparse layer   q_a [q_lora, H], kv_a [kv_lora, H] (whole); q_b ROW shard [heads * 256 / tp, q_lora]; o_proj K
                   shard [H, heads * 256 / tp] at ``d_max / tp`` segments (FP32 root at tp > 1); the indexer's BF16
                   GEMMs (those ``deepgemm_sm100.bf16`` serves)
    dense MLP      gate / up ROW shards [I / tp, H] (FP32 roots); down K shard [H, I / tp] at ``d_max / tp``
                   segments; the Triton ``_swiglu`` of I / tp features
    MoE            the grouped expert program per HELD expert count + 1 (the shared expert): every count
                   ``ep.contiguous_map`` gives a rank at the side's EP (288 over 4: 73; over 8: 37; over 64: 6 and 5;
                   EP 1: 289), its combine, and on the trainer its backward
    KDA            BF16 O uses a shared DeepGEMM leaf tree at and above its per-rank crossover
                   (``o_onchip_min_rows``). One signature per local width, leaf count, root dtype and engine/trainer
                   launch mode. The engine's packed input projection is DeepGEMM's one-segment chain from
                   ``IN_ONCHIP_MIN_ROWS`` rows (one signature per local packed width); other projections are AOT.
    BF16 ckpt      (``bf16.Bf16CheckpointProjections``) a projection whose declared region cuts K runs the AOT
                   region plan; every other one ``deepgemm_sm100.bf16`` serves is a ``gemm`` (below the incumbent's
                   wide-N, few-row range); o_proj and dense down run pik's row-parallel tree, a ``seg_leaf`` with a
                   mutable weight where pik picks its DeepGEMM leaf tree (``row_parallel_leaves``); the mHC
                   coefficients' four-launch path (above ``policy_split``'s fused bound) is a ``seg_partials``
    MegaMoE        (``glm_bf16_mega_moe``, the engine of a BF16 checkpoint) the persistent expert kernel
                   ``bf16_mega.prepare`` places where the EP group is the TP group (or EP 1), per ``bf16_mega.plan``:
                   the EP degree, rows per rank (the step's rows over EP), replicated-input or dispatch protocol, the
                   post-down schedule and the clamp; one kernel per tile geometry of that workspace (below)
    router         (``glm_router``) the production ``seams.route_forward`` at EVERY row count 1..M of a step: its
                   MegaGate launch plan (gate warps, CTA pair, waves) and the two-launch path's GEMM layout both
                   follow the row count, and the plan is not a function of ceil(M / 16), so the grid is every M.
                   The trainer's no-grad pass (the logprob forward) routes its home rows the same way; under
                   autograd the router is the AOT router extension.
    BF16 trainer   (``_bf16_trainer_rows``) what only the trainer of a BF16 checkpoint launches: the experts' and the
                   shared expert's ``gemm`` (the owner's no-grad per-expert loop, up to every EP rank's home rows on
                   one expert); the routed owner's training program (``glm_bf16_owner_train``: the grouped projections'
                   Triton input-gradient and pack kernels, once per program ``owner_layout`` can choose) and its
                   k-grouped weight gradient (``glm_bf16_wgrad``: every active-group count and wgrad bucket); the
                   dense MLP's clamped SwiGLU and its adjoint (``triton_clamped_swiglu``); and the batch-invariant
                   Triton GEMM that ``DGLinearFn``'s weight gradient falls back to when K = rows is not a multiple
                   of 64 (``triton_bi_mm``: Triton specialises an integer argument only on == 1 and % 16, so three
                   launches cover every row count).

How a DeepGEMM kernel depends on M (``ops/_vendor/deep_gemm/csrc/jit_kernels``; this is what makes the sweep complete
and not a sample). The JIT key is the generated source: the layout the heuristic picks and the compiled dims.
``compiled_dims`` is "nk" (``apis/gemm.hpp``; ``impls/runtime_utils.hpp:get_compiled_dim`` gives 0 for m), so M itself is
never compiled in: only the layout is.

* plain GEMMs (``glm_fp8_proj``: ``fp8_ue8m0_gemm_nt``; ``gemm``: ``bf16_gemm_nt``): ``heuristics/sm100.hpp`` reads M at
  three places -- the non-swapped block M (``m <= 32`` -> 32, ``m <= 64`` -> 64, else 128: lines 84-86), the multicast
  divisibility ``ceil(m / block_m) % cluster_m`` (line 143) and the wave count ``ceil(m / block_m) * ...``
  (``get_layout_info``). Every candidate block M is a multiple of 16 (swapped: 16 .. 256 in steps of 16; non-swapped
  32 / 64 / 128), and ``ceil(m / 16 j) = ceil(ceil(m / 16) / j)``, so the chosen layout is a function of
  ``q = ceil(M / 16)`` and of the static signature only. Hence ONE launch per q, at M = 16 q, compiles the kernel of
  every M in ``(16 (q - 1), 16 q]``: the grid ``GRID = 16`` over ``[1, M_max]`` is exhaustive (``M_max / 16`` launches
  per signature instead of ``M_max``). The layout does NOT settle as M grows (the wave count and the cluster parity
  keep alternating), so nothing is proven above ``16 * ceil(M_max / 16)``. A BF16 shape with a per-M launch table
  (``deepgemm_sm100/bf16.SHAPE_TABLE``) would break the q classes; no GLM shape has one (refused here if it did).
  The BF16 kernel's key also carries the early-launch mode, which differs between inference mode and not: both
  modes are swept where both sides form the shape.
* grouped kernels (``glm_fp8_moe``, ``glm_fp8_moe_bwd``, ``glm_fp8_combine``, the native quantizers): one fixed layout
  per (alignment, G, N, K) (``sm100.hpp:35-49``); the row count is a grid size only. ``jit_warm`` launches every
  alignment (16, 32, 64, 128) and every weight-gradient bucket once: complete at ANY row count, so the 4,608
  routes of a 512-seat decode step need no kernel of their own.

* MegaMoE (``glm_bf16_mega_moe``): the kernel's template holds the EP degree, the per-rank capacity, the experts'
  shape, the schedule, the device's SM count and the tile config the heuristic picks from the per-rank rows; only
  BLOCK_M (and what follows from it) varies with the rows, so the workspace's tile geometries over ``[1, capacity]``
  (``mega.tile_geometries``: what ``warm`` / ``warm_replicated`` launch at placement) are every kernel at ANY row
  count. ``mega.compile_geometries`` compiles them with no group, buffer or launch (the source a launch generates,
  ``bf16_mega_moe_isoexec_compile``): one GPU sweeps and replays an EP 8 engine's kernels.

``--sweep`` writes ``STORE/glm53_sweep.json``: per signature the largest M covered (and the device's SM count, which
enters every layout). ``preflight`` derives the list of the declaration in force and refuses a store whose record
lacks a signature or covers fewer rows (``PREBUILT_SWEEP_MISSING``, naming the first one).
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
from functools import lru_cache
import json
import os
import sys
import time
from pathlib import Path

from . import config as gcfg

RECORD = "glm53_sweep.json"
GRID = 16                                    #: the layout of a plain GEMM is a function of ceil(M / GRID)
M_DEPENDENT = ("glm_fp8_proj", "gemm", "seg_leaf", "seg_linear", "seg_partials")
EVERY_M = ("glm_router",)                    #: launched at every row count (no class theory)
#: launched by ``_launch`` here, not ``jit_warm`` rows (never recorded in ``dg-shapes.jsonl``)
LOCAL_KINDS = ("glm_router", "glm_bf16_wgrad", "glm_bf16_owner_train", "glm_bf16_mega_moe")
SIDES = ("engine", "trainer")
B200_SMS = 148                               #: SM count the CPU derivation assumes (pik's leaf-tree choice reads it)
_DTYPE = {True: "float32", False: "bfloat16"}


def bounds(dep: gcfg.Deployment) -> dict:
    """Largest row count of one launch on each side, from the declaration."""
    return {"trainer": int(dep.trainer_max_tokens), "engine": int(max(dep.max_num_batched_tokens, dep.max_num_seqs)),
            "decode_rows": int(dep.max_num_seqs)}


def _key(row: dict) -> str:
    return json.dumps(row, sort_keys=True)


def bf16_checkpoint(geom: gcfg.GlmGeometry, dep: gcfg.Deployment) -> bool:
    """The hosted layers run ``bf16.Bf16CheckpointProjections`` (``seams.projections``: a BF16 checkpoint under
    ``bf16_master``), whose projections, row-parallel sites and mHC split choose their own providers."""
    return dep.projection == "bf16_master" and not geom.checkpoint_fp8


def row_parallel_leaves(n: int, k_full: int, tp: int, d_max: int, target_batch, rows: int, sms: int) -> int:
    """Leaves per rank of a BF16 row-parallel site (o_proj, the dense down_proj: ``tp_tree.make_row_parallel``) when
    pik's Blackwell producer runs DeepGEMM's on-chip leaf tree (``pik.gemm._pick_schedule`` -> ``sm100dg``:
    ``segtree.leaf_linear``) at some row count up to ``rows``; 0 when every launch is ``mm_sm100``'s segment tree."""
    import torch

    from isoexec.ops.collectives import tp_tree
    from isoexec.ops.collectives.pik_bootstrap import ensure_pik
    from isoexec.ops.mm.deepgemm_sm100 import segtree
    from isoexec.ops.mm.mm_sm100 import segments

    ensure_pik()
    from pik import ReductionPlan  # type: ignore

    plan = tp_tree.site_plan(ReductionPlan(num_leaves=d_max, leaf_dtype=torch.float32), k_full,
                             segments.Region(n, target_batch))
    leaves, leaf_k = plan.leaves_per_rank(tp), plan.leaf_k(k_full)
    if leaves not in (2, 4, 8) or not segtree.serves(n, leaf_k * leaves, leaves):
        return 0
    return leaves if any(segments.resident_leaf_wave(r, n, leaves, leaf_k, sms) for r in range(1, rows + 1)) else 0


def _bf16_rows(add, geom, dep, tp: int, rows: int, inference: bool, sms: int) -> None:
    """The DeepGEMM kernels of ``Bf16CheckpointProjections`` on one side (TP degree ``tp``, ``rows`` per launch):

    * a replicated or column-parallel projection whose declared region keeps K whole is ONE chain on the shared BF16
      provider (``deepgemm_sm100.bf16.linear``: ``gemm``); a region that cuts K runs ``mm_sm100`` (AOT, nothing here)
    * o_proj and the dense down_proj: pik's row tree, on DeepGEMM's on-chip leaf tree where ``row_parallel_leaves``
      says so (FP32 subtree root at TP > 1, the BF16 root at TP 1)
    * the mHC split's 24-wide projection (``mhc_sm100.policy_split``): DeepGEMM's segment partials above the fused
      split's rows (the grid also launches the classes below, which the fused split serves)
    The engine's experts run MegaMoE (``_bf16_mega_rows``)."""
    from isoexec.ops.mm.deepgemm_sm100 import bf16 as dg_bf16
    from isoexec.ops.mm.mm_sm100 import segments
    from isoexec.ops.residual.mhc_sm100 import policy_split

    from . import bf16 as glm_bf16

    target_batch = dep.target_batch
    d_max = gcfg.kernel_lane_declaration(dep)["d_max"]
    hidden, kinds, mlps = geom.hidden, set(geom.layers), set(geom.mlp_layers)

    def linear(n, k, column=False):
        if glm_bf16.region_cuts_k(n, k, n * tp if column else n, target_batch) or not dg_bf16.serves(n, k):
            return
        if n < dg_bf16.INCUMBENT_MIN_N or rows > dg_bf16.INCUMBENT_ROWS:
            add({"kind": "gemm", "n": n, "k": k, "inference": inference}, rows)

    def row_parallel(n, k_full):
        leaves = row_parallel_leaves(n, k_full, tp, d_max, target_batch, rows, sms)
        if leaves:
            add({"kind": "seg_leaf", "n": n, "k": k_full // tp, "leaves": leaves, "out_dtype": _DTYPE[tp > 1],
                 "mutable_weight": True, "inference": inference}, rows)

    if gcfg.LAYER_SPARSE in kinds:
        linear(geom.q_lora_rank, hidden)                                            # q_a
        linear(geom.kv_lora_rank, hidden)                                           # kv_a
        linear(geom.heads * geom.qk_nope_head_dim // tp, geom.q_lora_rank, column=True)   # q_b
        linear(geom.index_n_heads * geom.index_head_dim, geom.q_lora_rank)          # indexer wq_b
        linear(geom.index_head_dim, hidden)                                         # indexer wk, the pool gate
        linear(geom.index_n_heads, hidden)                                          # indexer weights_proj
        row_parallel(hidden, geom.heads * geom.v_head_dim)                          # o_proj
    if "dense" in mlps:
        linear(geom.intermediate_size // tp, hidden, column=True)                   # gate, up
        row_parallel(hidden, geom.intermediate_size)                                # down
    proj, _, lanes, visits = policy_split.program(hidden, segments.Region(24, target_batch))
    if not all(policy_split.fused_available(hidden, proj.G, lanes, visits, r) for r in (1, rows)):
        add({"kind": "seg_partials", "n": 24, "k": 4 * hidden, "segments": proj.G, "noswap": True,
             "single_n_tile": True, "stable_weight": False, "inference": inference}, rows)


def _bf16_mega_rows(add, geom, dep, place, rows: int) -> None:
    """The ENGINE's persistent MegaMoE (``bf16_mega.prepare`` at engine preparation) under ``place``: placed where
    the EP group is the TP group (EP 1: no group; at DP > 1 the EP group spans the DP ranks, which keep the rollout
    exchange), with ``bf16_mega.plan``'s workspace for ``rows``-row steps (keyed by its aligned per-rank capacity,
    which the kernels hold). One signature: every tile geometry of that workspace (``mega.compile_geometries``)."""
    from isoexec.ops.moe.deepseek_v41_sm100 import mega

    from . import bf16_mega

    if place.ep > 1 and (place.tp != place.ep or place.dp > 1):
        return
    planned = bf16_mega.plan(geom.n_routed_experts, geom.hidden, geom.moe_intermediate_size, place.ep, rows,
                             dep.target_batch)
    if planned is None:
        return
    add({"kind": "glm_bf16_mega_moe", "ranks": place.ep, "experts": geom.n_routed_experts,
         "top_k": geom.num_experts_per_tok, "hidden": geom.hidden, "inter": geom.moe_intermediate_size,
         "capacity": mega.capacity(planned.rows_per_rank), "replicated": planned.replicated,
         "gate_segments": planned.schedule.gate_segments, "weight_after_down": planned.schedule.weight_after_down,
         "limit": bf16_mega.LIMIT, "inference": True}, 1)


def _source(*relative: str) -> str:
    """Digest of the sources that define a Triton signature's kernels (a changed kernel is a new signature)."""
    root = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    for name in relative:
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


#: owner layouts the trainer warm forms: (active experts, rows per active expert); ``bank - 1`` = every routed expert
OWNER_COUNTS = ((1, 5), (2, 16), (-1, 16), (-1, 64), (-1, 256), (-1, 512), (-1, 1024))


def _bf16_trainer_rows(add, geom, dep, tp: int, ep: int, rows: int) -> None:
    """What only the TRAINER of a BF16 checkpoint launches beyond ``_bf16_rows`` (``bf16.Bf16CheckpointProjections``
    with ``auto_training``; ``bf16_training.train_moe``):

    * every ``DGLinearFn`` weight gradient ``dY^T X`` has K = rows; ``mm_sm100`` serves K % 64 == 0 and the
      batch-invariant Triton GEMM the rest (``providers.install_projection_gemm``)
    * the dense MLP under autograd: ``clamped_rows.swiglu_parts_training`` (I / tp features)
    * MoE, no-grad (the logprob pass): the router on the rank's home rows (``seams.route_forward``); the owner's
      per-expert loop and the shared expert through the shared BF16 provider, one expert receiving at most every
      EP rank's home rows
    * MoE under autograd: the owner's grouped program (``grouped_bf16.scheduled_training_roots``), whose backward
      runs Triton kernels per program ``owner_layout.projection_layout`` picks and DeepGEMM's k-grouped wgrad over
      the active experts (2 .. the routed experts a rank holds) at a bucket of a fixed ladder"""
    from isoexec.ops.mm.deepgemm_sm100 import bf16 as dg_bf16
    from isoexec.ops.moe.glm_checkpoint_sm100.ep import contiguous_map

    from . import bf16 as glm_bf16

    hidden, mlps = geom.hidden, set(geom.mlp_layers)
    home = -(-rows // tp)                                   # ``parallel.train_home``: a TP rank's share of the rows
    add({"kind": "triton_bi_mm", "inference": False, "source": _source("ops/mm/mm_batch_invariant.py")}, 1)
    if "dense" in mlps:
        add({"kind": "triton_clamped_swiglu", "inter": geom.intermediate_size // tp, "inference": False,
             "source": _source("ops/moe/shared/clamped_rows.py")}, 1)
    if "sparse" not in mlps:
        return
    from isoexec.models.glm5_3_flash import seams
    from isoexec.ops.moe.router_sm100 import ops as router_ops

    inter, experts = geom.moe_intermediate_size, geom.n_routed_experts
    expert_rows = max(rows, ep * home)                      # EP 1: the experts see all rows; EP > 1: home rows
    for n, k in ((inter, hidden), (hidden, inter)):         # gate / up, down
        if not glm_bf16.region_cuts_k(n, k, n, dep.target_batch) and dg_bf16.serves(n, k) and \
                n < dg_bf16.INCUMBENT_MIN_N:
            add({"kind": "gemm", "n": n, "k": k, "inference": False}, expert_rows)
    add({"kind": "glm_router", "experts": experts, "hidden": hidden, "top_k": geom.num_experts_per_tok,
         "routed_scale": seams.ROUTED_SCALE, "inference": False,
         "source": hashlib.sha256(Path(router_ops.__file__).read_bytes()).hexdigest()}, rows if ep == 1 else home)
    emap = contiguous_map(experts, ep)
    bank = max(len(emap.local_experts(r)) for r in range(ep))    # the held experts and the shared one
    add({"kind": "glm_bf16_wgrad", "groups": bank - 1, "inference": False, "shapes": [[2 * inter, hidden], [hidden, inter]]}, 1)
    add({"kind": "glm_bf16_owner_train", "experts": bank, "routed": experts, "hidden": hidden, "inter": inter,
         "top_k": geom.num_experts_per_tok, "target_batch": int(dep.target_batch), "inference": False,
         "d_max": int(gcfg.kernel_lane_declaration(dep)["d_max"]),
         "source": _source("ops/moe/moe_sm100/grouped_dgrad.py", "ops/moe/moe_sm100/grouped_grad_pack.py",
                           "ops/moe/moe_sm100/owner_layout.py")}, 1)


def signatures(geom: gcfg.GlmGeometry, dep: gcfg.Deployment, *, sides=SIDES, engine_rows: int | None = None,
               sms: int = B200_SMS) -> dict:
    """``{signature json: largest M}`` of everything the hosted layers launch under ``dep`` on ``sides`` (both by
    default). ``engine_rows``: the engine's rows per launch when the running engine's own bound replaces the
    declaration's (``warm_engine``); ``sms``: the device's SM count where a provider choice reads it."""
    from isoexec.ops.mm.deepgemm_sm100 import bf16
    from isoexec.ops.mm.glm_fp8_sm100 import deployment as lane_dep
    from isoexec.ops.moe.glm_checkpoint_sm100.ep import contiguous_map

    lane = gcfg.kernel_lane_deployment(dep)
    limits = bounds(dep)
    if engine_rows is not None:
        limits["engine"] = int(engine_rows)
    out: dict = {}

    def add(row, m):
        key = _key(row)
        out[key] = max(out.get(key, 0), m)

    kinds = set(geom.layers)
    mlps = set(geom.mlp_layers)
    hidden = geom.hidden
    bf16_layers = bf16_checkpoint(geom, dep)
    for side, inference in (("engine", True), ("trainer", False)):
        if side not in sides:
            continue
        place = dep.side(side)
        tp, ep, rows = place.tp, place.ep, limits[side]

        def proj(name, n, k_whole, shards=1, root=False):
            # the K shard of a divisible projection runs d_max / tp segments; FP32 when a root is asked for
            schedule = lane_dep.projection_schedule(lane, name, n, k_whole)
            k = k_whole // shards
            add({"kind": "glm_fp8_proj", "n": n, "k": k, "segments": schedule.local_segments(n, k, shards),
                 "dtype": _DTYPE[root], "inference": inference}, rows)

        if gcfg.LAYER_KDA in kinds:
            from isoexec.ops.kda.glm_sm100 import engine as kda
            from isoexec.ops.mm.deepgemm_sm100 import segtree
            if tp in kda.TP_DEGREES:
                leaves = kda.TP_LEAVES // tp
                width = geom.linear_num_heads * geom.linear_head_dim // tp
                if rows >= kda.o_onchip_min_rows(leaves) and segtree.serves(hidden, width, leaves):
                    add({"kind": "seg_leaf", "n": hidden, "k": width, "leaves": leaves,
                         "out_dtype": _DTYPE[tp > 1], "inference": inference}, rows)
                # the engine's packed input projection (Q/K/V, beta and the low-rank gate inputs; 16-aligned rows)
                packed = kda.packed_input_rows(geom.linear_num_heads // tp)
                if inference and rows >= kda.IN_ONCHIP_MIN_ROWS and segtree.serves(packed, hidden, 1):
                    add({"kind": "seg_linear", "n": packed, "k": hidden, "segments": 1, "out_dtype": "bfloat16",
                         "noswap": False, "inference": True}, rows)

        if bf16_layers:
            _bf16_rows(add, geom, dep, tp, rows, inference, sms)
            if side == "engine" and "sparse" in mlps:
                _bf16_mega_rows(add, geom, dep, place, rows)
            if side == "trainer":
                _bf16_trainer_rows(add, geom, dep, tp, ep, rows)
        if gcfg.LAYER_SPARSE in kinds and not bf16_layers:
            proj("self_attn.q_a_proj", geom.q_lora_rank, hidden)
            proj("self_attn.kv_a_proj_with_mqa", geom.kv_lora_rank, hidden)
            proj("self_attn.q_b_proj", geom.heads * geom.qk_nope_head_dim // tp, geom.q_lora_rank)
            proj("self_attn.o_proj", hidden, geom.heads * geom.v_head_dim, shards=tp, root=tp > 1)
            for n, k in ((geom.index_n_heads * geom.index_head_dim, geom.q_lora_rank), (geom.index_head_dim, hidden),
                         (geom.index_n_heads, hidden)):                    # wq_b; wk and the pool gate; weights_proj
                if bf16.serves(n, k) and n < bf16.INCUMBENT_MIN_N:
                    if (n, k) in bf16.SHAPE_TABLE:
                        raise ValueError(f"BF16 GEMM [{n}, {k}] has a per-M launch table: the q classes do not hold")
                    add({"kind": "gemm", "n": n, "k": k, "inference": inference}, rows)
        if "dense" in mlps and not bf16_layers:
            inter = geom.intermediate_size
            proj("mlp.gate_proj", inter // tp, hidden, root=True)           # gate and up: one signature
            proj("mlp.down_proj", hidden, inter, shards=tp, root=tp > 1)
            add({"kind": "triton_swiglu", "inter": inter // tp}, 1)
        if "sparse" in mlps and side == "engine":
            from isoexec.models.glm5_3_flash import seams
            from isoexec.ops.moe.router_sm100 import ops as router_ops
            add({"kind": "glm_router", "experts": geom.n_routed_experts, "hidden": hidden,
                 "top_k": geom.num_experts_per_tok, "routed_scale": seams.ROUTED_SCALE, "inference": True,
                 "source": hashlib.sha256(Path(router_ops.__file__).read_bytes()).hexdigest()}, rows)
        if "sparse" in mlps and not bf16_layers:                 # the FP8 expert program (BF16: MegaMoE)
            experts = geom.n_routed_experts
            emap = contiguous_map(experts, ep)
            group_sizes = {len(emap.local_experts(r)) for r in range(ep)}
            if side == "engine" and ep > 1:
                mode = os.environ.get("ISOEXEC_GLM53_EP_OVERLAP")
                if mode in ("dispatch_packed", "dispatch_packed_full", "replicated_decode", "replicated_direct", "replicated_nccl"):
                    from isoexec.ops.moe.glm_checkpoint_sm100 import ep_pack
                    add({"kind": "triton_glm_ep_pack", "peers": ep, "hidden": hidden, "top_k": geom.num_experts_per_tok,
                         "home_rows": (rows + tp - 1) // tp, "decode_rows": (limits["decode_rows"] + tp - 1) // tp,
                         "source": hashlib.sha256(Path(ep_pack.__file__).read_bytes()).hexdigest()}, 1)
                group_sizes.add(1)  # standalone home expert for the overlapped EP exchange
                inter = geom.moe_intermediate_size
                for n, k in ((2 * inter, hidden), (hidden, inter)):
                    add({"kind": "glm_fp8_proj", "n": n, "k": k, "segments": 1,
                         "dtype": "float32", "inference": True}, rows)
            if (side == "engine" and (tp == ep or ep == 1)
                    and os.getenv("ISOEXEC_GLM53_EP_OVERLAP") in ("replicated_decode", "replicated_direct", "replicated_nccl")):
                from isoexec.ops.moe.glm_checkpoint_sm100 import compact, replicated, ue8m0
                digest = hashlib.sha256()
                for module in (compact, replicated, ue8m0):
                    digest.update(Path(module.__file__).read_bytes())
                add({"kind": "triton_glm_replicated_decode", "peers": ep, "experts": experts, "hidden": hidden,
                     "inter": geom.moe_intermediate_size, "top_k": geom.num_experts_per_tok,
                     "tokens": min(replicated.MAX_TOKENS, rows),
                     "direct": os.getenv("ISOEXEC_GLM53_EP_OVERLAP") == "replicated_direct", "source": digest.hexdigest()}, 1)
            gate_segments, down_segments = lane_dep.expert_segments(lane, hidden, geom.moe_intermediate_size)
            for groups in sorted(group_sizes):
                moe = {"groups": groups, "hidden": hidden, "inter": geom.moe_intermediate_size}
                signature = {"kind": "glm_fp8_moe", **moe, "gate_segments": gate_segments, "down_segments": down_segments,
                             "zero_padding": False, "inference": inference}
                add(signature, 1)
                if side == "engine" and ep == 1 and os.getenv("ISOEXEC_GLM53_EP_OVERLAP") == "replicated_direct":
                    from isoexec.ops.moe.glm_checkpoint_sm100 import compact, replicated
                    launches = {compact.grouped_launches(t, groups, hidden, geom.moe_intermediate_size)
                                for t in range(1, min(replicated.MAX_TOKENS, rows) + 1)}
                    for gate, down in launches:
                        if (gate, down) != (compact.DEFAULT_LAUNCH, compact.DEFAULT_LAUNCH):
                            add({**signature, "gate_launch": gate, "down_launch": down}, 1)
                if side == "trainer":
                    add({"kind": "glm_fp8_moe_bwd", **moe, "inference": inference}, 1)
            add({"kind": "glm_fp8_combine", "width": hidden, "top_k": geom.num_experts_per_tok,
                 "slots": geom.num_experts_per_tok + 1, "inference": inference}, 1)
    return out


def derive(geom, deployments, *, sides=SIDES) -> dict:
    """The union over ``deployments`` (the larger M wins)."""
    out: dict = {}
    for dep in deployments:
        for key, m in signatures(geom, dep, sides=sides).items():
            out[key] = max(out.get(key, 0), m)
    return out


def covered(m: int) -> int:
    """The largest M the grid launch for ``m`` covers: every M up to the next multiple of ``GRID``."""
    return -(-m // GRID) * GRID


def grid(row: dict, m: int, *, every: bool = False) -> list:
    """Launch one representative for every row class this provider can actually serve up to covered(m).
    ``every``: every row count of those classes instead (``--replay --every-m``: checks the class theory)."""
    if row["kind"] in EVERY_M:
        return list(range(1, m + 1))
    if row["kind"] not in M_DEPENDENT:
        return [1]
    first = GRID
    if row["kind"] in ("seg_leaf", "seg_linear"):   # the KDA O / packed input crossovers (pik's row tree: later)
        from isoexec.ops.kda.glm_sm100.engine import IN_ONCHIP_MIN_ROWS, o_onchip_min_rows
        first = o_onchip_min_rows(row["leaves"]) if row["kind"] == "seg_leaf" else IN_ONCHIP_MIN_ROWS
        if m < first:
            return []
    if every:
        return list(range(first - (first - 1) % GRID if first > 1 else 1, covered(m) + 1))
    return list(range(first, covered(m) + 1, GRID))


@lru_cache(maxsize=1)
def build_identity() -> dict:
    """Identify the runtime and sources that select and compile this deployment's JIT kernels."""
    from importlib.metadata import version

    from isoexec.ops._vendor.deep_gemm._extension import source_digest
    from isoexec.ops import prebuilt

    from isoexec.ops.mm.deepgemm_sm100 import ops as dg_ops, segtree

    ops = Path(prebuilt.__file__).parent
    wrappers = ("mm/deepgemm_sm100/bf16.py", "mm/deepgemm_sm100/jit_warm.py",
                "mm/deepgemm_sm100/ops.py", "mm/deepgemm_sm100/segtree.py", "kda/glm_sm100/engine.py",
                "mm/glm_fp8_sm100/ue8m0.py", "moe/glm_checkpoint_sm100/ue8m0.py", "moe/deepseek_v41_sm100/mega.py")
    return {"deepgemm": source_digest(), "toolchain": prebuilt.toolchain(), "triton": version("triton"),
            "deepgemm_launch": {"pdl": dg_ops.PDL, "early": dg_ops.EARLY, "leaf_register_partials": segtree.LEAF_REGS},
            "wrappers": {name: hashlib.sha256((ops / name).read_bytes()).hexdigest() for name in wrappers}}


def read_record(root: Path) -> dict:
    path = Path(root) / RECORD
    if path.is_file():
        state = json.loads(path.read_text())
        if state.get("schema") == 2 and state.get("build") == build_identity() and state.get("grid") == GRID:
            return state
    return {"entries": {}}


def missing(root: Path, need: dict) -> list:
    """``[(signature, needed M, covered M or None)]`` the store's sweep record lacks, sorted."""
    entries = read_record(root).get("entries", {})
    return [(key, m, entries.get(key)) for key, m in sorted(need.items()) if entries.get(key, 0) < m]


def owner_programs(row: dict, geometry, sms: int) -> list:
    """``[(program, counts)]``: one owner distribution (rows per bank expert, the shared expert last and empty) for
    every distinct program ``grouped_bf16.scheduled_training_roots`` picks among ``OWNER_COUNTS``: ``(False,)`` the
    per-expert path, else ``(True, (dx, dx_tma) per projection)`` (``owner_layout.projection_layout``)."""
    from isoexec.ops.moe.moe_sm100.owner_layout import projection_layout

    bank = row["experts"]
    out, seen = [], set()
    for active, per in OWNER_COUNTS:
        active = bank - 1 if active < 0 else min(active, bank - 1)
        counts = tuple([per] * active + [0] * (bank - active))
        layouts = [projection_layout(counts, k, n * (2 if paired else 1), 2 if paired else 1, sms)
                   for n, k, paired, _ in geometry]
        key = (True, *((l.dx, l.dx_tma) for l in layouts)) if all(l.grouped for l in layouts) else (False,)
        if key not in seen:
            seen.add(key)
            out.append((key, counts))
    return out


def _owner_train(row: dict, device) -> None:
    """The routed owner of the BF16 trainer (``bf16_training.train_moe``'s ``_owned_roots`` on its owner view) under
    autograd, then its backward, on zero weights of the rank's bank, once per program ``owner_programs`` finds."""
    import torch

    from isoexec.schema import Axis, Placement

    from . import grouped_bf16
    from .bf16 import Bf16CheckpointProjections
    from .bf16_training import owner_view
    from .seams import MlpWeights, MoeWeights, ProjWeight

    bank, hidden, inter, routed = row["experts"], row["hidden"], row["inter"], row["routed"]
    one = Axis(1, 0)
    binding = Bf16CheckpointProjections(Placement(one, one, one, one, one, one, "trainer", row["d_max"], "fp32"),
                                        row["d_max"], row["target_batch"])

    def weight(n, k, name):
        return ProjWeight(torch.zeros((n, k), dtype=torch.bfloat16, device=device, requires_grad=True), name=name)

    tags = [f"warm.mlp.experts.{i}" for i in range(bank - 1)] + ["warm.mlp.shared_experts"]
    experts = [MlpWeights(weight(inter, hidden, f"{t}.gate_proj"), weight(inter, hidden, f"{t}.up_proj"),
                          weight(hidden, inter, f"{t}.down_proj")) for t in tags]
    w = MoeWeights(torch.zeros((routed, hidden), dtype=torch.bfloat16, device=device),
                   torch.zeros(routed, dtype=torch.float32, device=device), experts, row["top_k"],
                   ids=(*range(bank - 1), routed))
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    local = owner_view(w, w.experts)
    with torch.enable_grad():
        for _, counts in owner_programs(row, grouped_bf16._geometry(w, row["target_batch"]), sms):
            lids = torch.repeat_interleave(torch.arange(bank, device=device),
                                           torch.tensor(counts, device=device)).to(torch.int32)
            rows = torch.zeros((lids.numel(), hidden), dtype=torch.bfloat16, device=device, requires_grad=True)
            roots = binding._owned_roots(rows, lids, local)
            roots.backward(torch.zeros_like(roots))
            torch.cuda.synchronize(device)


def _launch(row: dict, m: int, pool: dict, device) -> None:
    import torch

    if row["kind"] == "triton_glm_ep_pack":
        from types import SimpleNamespace
        from isoexec.ops.moe.glm_checkpoint_sm100.ep import capacity_ladder
        from isoexec.ops.moe.glm_checkpoint_sm100.ep_pack import pack

        peers, k = row["peers"], row["top_k"]
        owners = torch.arange(peers, device=device)
        local = torch.zeros_like(owners)
        comm = SimpleNamespace(size=peers, counts_device=lambda counts: counts)
        for tokens in range(row["home_rows"] + 1):
            x = torch.zeros((tokens, row["hidden"]), dtype=torch.bfloat16, device=device)
            ids = (torch.arange(tokens * k, dtype=torch.int32, device=device) % peers).reshape(tokens, k)
            for routed in (ids, ids.long()):
                pack(x, routed, owners, local, comm)
                if tokens <= row["decode_rows"]:
                    for capacity in capacity_ladder(tokens, k, peers):
                        pack(x, routed, owners, local, comm, capacity)
        return
    if row["kind"] == "triton_glm_replicated_decode":
        from isoexec.ops.moe.glm_checkpoint_sm100 import compact, replicated
        from isoexec.ops.moe.glm_checkpoint_sm100.ep import contiguous_map

        emap = contiguous_map(row["experts"], row["peers"])
        k, width, inter = row["top_k"], row["hidden"], row["inter"]
        for rank in range(emap.size):
            owner, local = emap.tables(rank, device)
            groups = len(emap.local_experts(rank))
            for tokens in range(1, row["tokens"] + 1):
                ids = torch.zeros((tokens, k), dtype=torch.int32, device=device)
                _, source, dest, rows = compact.layout(ids, owner, local, rank, emap.size, groups, 16)
                gu = torch.zeros((source.numel(), 2 * inter), dtype=torch.float32, device=device)
                compact.swiglu(gu, dest)
                if emap.size > 1:
                    roots = torch.zeros((source.numel(), width), dtype=torch.float32, device=device)
                    wire = replicated.pack_roots(roots, dest)
                    ptrs = torch.full((emap.size,), wire.data_ptr(), dtype=torch.int64, device=device)
                    scores = torch.zeros((tokens, k), dtype=torch.float32, device=device)
                    replicated.peer_combine(ptrs, rows, scores, width)
                    if row["direct"]:
                        peer_groups = -(-emap.E // emap.size) + 1
                        _, _, _, direct_rows = compact.layout(ids, owner, local, rank, emap.size, groups, 16,
                                                             peer_groups=peer_groups)
                        span = compact.row_capacity(rows.numel(), peer_groups, 16)
                        backing = roots.new_zeros((span, width))
                        ptrs.fill_(backing.data_ptr())
                        replicated.peer_combine(ptrs, direct_rows, scores, width, span)
                    if tokens >= emap.size:
                        per_home = -(-tokens // emap.size)
                        first = min(rank * per_home, tokens)
                        count = max(0, min(tokens - first, per_home)) * (k + 1)
                        if count:
                            home = dest.new_empty(count)
                            replicated._return_indices[(-(-count // 256),)](
                                rows, home, first * (k + 1), count, dest.numel(), per_home * (k + 1), 256)

        return
    if row["kind"] == "glm_router":
        from isoexec.models.glm5_3_flash import seams

        key = ("glm_router", row["experts"], row["hidden"])
        if key not in pool:
            pool[key] = (torch.zeros((row["experts"], row["hidden"]), dtype=torch.bfloat16, device=device),
                         torch.zeros(row["experts"], dtype=torch.float32, device=device))
        x_key = ("glm_router_x", row["hidden"])
        if x_key not in pool or pool[x_key].shape[0] < m:
            pool[x_key] = torch.zeros((max(m, 1), row["hidden"]), dtype=torch.bfloat16, device=device)
        weight, bias = pool[key]
        seams.route_forward(pool[x_key][:m], weight, bias, row["top_k"])
        return
    if row["kind"] == "triton_swiglu":
        from isoexec.ops.moe.glm_checkpoint_sm100 import ue8m0 as moe

        moe.swiglu(torch.zeros((4, 2 * row["inter"]), dtype=torch.float32, device=device))
        return
    if row["kind"] == "triton_bi_mm":
        from isoexec.ops.mm import mm_batch_invariant as bi

        stock = getattr(bi, "_isoexec_stock_matmul_persistent", bi.matmul_persistent)
        for rows in (1, 17, 32):            # Triton specialises an integer only on == 1 and % 16: every class
            dy, x = (torch.zeros((rows, n), dtype=torch.bfloat16, device=device) for n in (128, 256))
            stock(dy.t(), x)                                                    # dW = dY^T X (K = rows)
            stock(dy, torch.zeros((128, 256), dtype=torch.bfloat16, device=device))   # dX = dY W (M = rows)
        return
    if row["kind"] == "triton_clamped_swiglu":
        from isoexec.ops.moe.shared.clamped_rows import swiglu_parts_training

        with torch.enable_grad():
            gate, up = (torch.zeros((4, row["inter"]), dtype=torch.bfloat16, device=device, requires_grad=True)
                        for _ in range(2))
            h = swiglu_parts_training(gate, up)
            h.backward(torch.zeros_like(h))
        return
    if row["kind"] == "glm_bf16_wgrad":
        # ``moe_sm100.grouped_wgrad``: [G, M, N] BF16 over the active experts' psum layout; the configuration is a
        # function of G and of the bucket only (``glm_bf16_wgrad_bucket``), so every (G, bucket) is launched
        from isoexec.ops._vendor.deep_gemm import load

        dg = load()
        for groups in range(2, row["groups"] + 1):
            layout = torch.full((groups,), 128, dtype=torch.int32, device=device)
            layout[0] = 5                                       # psum ends: five rows in group 0, the rest empty
            for rows_m, rows_n in row["shapes"]:
                out = torch.empty((groups, rows_m, rows_n), dtype=torch.bfloat16, device=device)
                a = torch.zeros((128, rows_m), dtype=torch.bfloat16, device=device)
                b = torch.zeros((128, rows_n), dtype=torch.bfloat16, device=device)
                for bucket in dg.glm_bf16_wgrad_buckets():
                    dg.glm_bf16_grouped_wgrad(a, b, out, layout, bucket)
                del out
        return
    if row["kind"] == "glm_bf16_owner_train":
        _owner_train(row, device)
        return
    if row["kind"] == "glm_bf16_mega_moe":
        from isoexec.ops.moe.deepseek_v41_sm100 import mega

        mega.compile_geometries(row["ranks"], row["experts"], row["top_k"], row["hidden"], row["inter"],
                                row["capacity"], replicated=row["replicated"], limit=row["limit"],
                                schedule=mega.ExpertSchedule(row["gate_segments"], row["weight_after_down"]))
        return
    from isoexec.ops.mm.deepgemm_sm100 import jit_warm

    jit_warm._call(row, m, pool, device)


def _run(row: dict, launches: list, device, *, note: bool = False) -> None:
    """Launch ``row`` at each row count of ``launches`` on zero operands, through the production entry point in the
    signature's own mode (inference or grad mode), one launch at a time; the operands are freed after the last one
    and the allocator's blocks handed back to the driver. ``note``: record the signature (``jit_warm.note``)."""
    import contextlib

    import torch

    from isoexec.ops.mm.deepgemm_sm100 import jit_warm

    mode = torch.inference_mode() if row.get("inference") else contextlib.nullcontext()
    pool: dict = {}
    with mode, torch.no_grad():
        if note and not row["kind"].startswith("triton_") and row["kind"] not in LOCAL_KINDS:
            jit_warm.note(row["kind"], **{k: v for k, v in row.items() if k not in ("kind", "inference")})
        for rows in launches:
            _launch(row, rows, pool, device)
            torch.cuda.synchronize(device)          # a kernel compiled here runs for the first time: one at a time
    torch.cuda.synchronize(device)
    pool.clear()
    torch.cuda.empty_cache()


#: ``ISOEXEC_GLM53_WARM=0``: the engine skips ``warm_engine`` at preparation and the trainer ``warm_trainer`` at
#: placement (each kernel then compiles, or loads from the JIT cache, at its first use: on the serving path for a row
#: class the warm-up and capture never form; in a training step for the trainer).
WARM_ENV = "ISOEXEC_GLM53_WARM"
_WARMED: set = set()


def warm_engine(geom: gcfg.GlmGeometry, dep: gcfg.Deployment, *, rows: int, log=print) -> dict | None:
    """At engine preparation (weights loaded, before vLLM's memory profile and graph capture): launch every row class
    of every kernel signature the ENGINE side of ``dep`` derives (``signatures(sides=("engine",))``, ``rows`` per
    launch: the running engine's own step bound) once on zero operands, so whatever the JIT cache lacks compiles here
    and nothing compiles while serving. Rank-local: no collective, and every rank runs the same sorted list. The
    operands are temporary (freed, and the allocator's blocks returned, after each signature), and the launches are
    the production entry points in inference mode, writing only their own outputs, so no later step's numerics or
    memory budget changes. Once per process and list. Returns ``{"signatures", "launches", "seconds"}`` (None:
    nothing launched: off, no GPU, or already warm)."""
    done = _warm("engine", geom, dep, rows, log)
    if done is not None:
        log(f"[glm53-warm] {dep.name}: engine tp {dep.engine.tp} / ep {dep.engine.ep}, rows <= {rows}: "
            f"{done['signatures']} kernel signatures, {done['launches']} launches in {done['seconds']} s", flush=True)
    return done


def warm_trainer(geom: gcfg.GlmGeometry, dep: gcfg.Deployment, *, log=print) -> dict | None:
    """At trainer placement (``GlmLayer._place``, before the first training step): ``warm_engine``'s launch of
    every row class, for the TRAINER side of ``dep`` (``signatures(sides=("trainer",))``, ``trainer_max_tokens`` rows
    per microbatch): the no-grad logprob pass's and the training pass's DeepGEMM and Triton kernels compile (or load
    from the JIT caches) here, not in step 1. Rank-local, zero operands freed after each signature; once per
    process and list. The weights it differentiates are its own temporaries, so no parameter gradient is touched."""
    done = _warm("trainer", geom, dep, None, log)
    if done is not None:
        log(f"[glm53-warm] {dep.name}: trainer tp {dep.trainer.tp} / ep {dep.trainer.ep}, rows <= "
            f"{dep.trainer_max_tokens}: {done['signatures']} kernel signatures, {done['launches']} launches in "
            f"{done['seconds']} s", flush=True)
    return done



def tp_grad_sum_ladder(rows: int) -> list:
    """The row counts ``warm_trainer_tp`` sums and merges at: every power of two up to ``rows``, and ``rows``. The
    sum's transport branch is monotone in the payload (one-shot P2P, then two-shot push, then NCCL above the trainer's
    P2P cap), as is the merge's Lamport mode, and their kernels specialise on nothing else a multiple of the width can
    change, so a microbatch of any 1..rows tokens takes a branch one of these took."""
    rows = int(rows)
    return sorted({1 << i for i in range(rows.bit_length()) if 1 << i <= rows} | ({rows} if rows > 0 else set()))


def sp_ladder(rows: int, size: int) -> list:
    """The row counts the sequence-parallel collectives warm at: the ``tp_grad_sum_ladder`` rungs rounded up to a
    multiple of the TP size (a sequence-parallel microbatch holds such a count, SkyRL padding every packed sequence to
    a multiple of TP). Their transports' branches are monotone in the payload as well."""
    size = int(size)
    return sorted({max(size, -(-r // size) * size) for r in tp_grad_sum_ladder(rows)})


def warm_trainer_tp(group, *, width: int, rows: int, device=None, log=print, sp: bool = False) -> dict | None:
    """TRAINER side, TP > 1, at the placement of the first layer and before the ``train`` seal, once per
    ``tp_grad_sum_ladder(rows)`` row count, through the entry points a training step calls:

    * the head's input-gradient TP sum (``LMHead``'s ``tp_copy`` backward, ``tp_bytes.tree_grad_sum``) on BF16
      ``[rows, width]`` partials that differ by rank. Its Triton kernels (pik's P2P tree one-shot and two-shot at each
      vec layout the group admits, the NCCL transport's tree above the P2P cap) are generated at first use of each
      branch, which without this is the first backward.
    * the attention output's TP merge (``parallel.leaf_tree``: ``DistTp.merge_bf16_root``, pik's Lamport all-reduce)
      on FP32 ``[rows, width]`` subtree roots that differ by rank, forward and backward. The first call of each Lamport
      mode is admitted by a bit compare against pik's legacy P2P tree on the FP32 roots, which generates that tree's
      FP32 kernels; without this that is the first forward. Only TP > 1 has the merge (at TP 1 the root completes on
      the rank).
    * the TP sum of FP32 partial input gradients (``DistTp.sum``: ``collectives.ordered_sum``, the backward of the
      column-parallel inputs) on the same roots. On a two-rank NCCL group it is pik's Lamport all-reduce with an FP32
      root, admitted the same way per mode.

    With ``sp`` (the trainer's sequence parallelism) it also runs, once per ``sp_ladder(rows, tp)`` row count, the
    collectives that form adds:

    * the head's input-gradient reduce-scatter (``LMHead``'s sequence-parallel ``tp_copy`` backward,
      ``tp_bytes.tree_grad_reduce_scatter``) on BF16 ``[rows, width]`` partials: pik's P2P reduce-scatter tree with
      BF16 leaves, or the NCCL transport's tree above the P2P cap;
    * the KDA output's scattered merge (``parallel.leaf_tree_scattered``: ``DistTp.merge_bf16_root_scattered``, pik's
      ``tree_reduce_scatter`` on FP32 roots, the same kernels as the row-parallel o_proj / down_proj reduce-scatter,
      ``tp_tree.make_row_parallel_rs``) forward and backward (the rows' gradient gathered);
    * the rank-ordered input-gradient reduce-scatter (``DistTp.sum_scatter``, the backward of ``parallel.sp_gather``).

    Collective over ``group``: every TP rank runs the same ladder in the same order; once per process. Returns
    ``{"sums", "merges", "input_sums", "seconds"}`` and, with ``sp``, ``"sp_rungs"`` (None: TP 1, a multiplexed
    stand-in transport, no process group, no GPU, inside a capture, the warm off (``ISOEXEC_GLM53_WARM=0``), or
    already warmed)."""
    import torch
    import torch.distributed as dist

    from isoexec.ops.collectives.tp_bytes import tree_grad_sum

    from . import parallel

    if os.environ.get(WARM_ENV, "1") == "0" or group is None or all(hasattr(group, name) for name in
                                                                    ("gather", "merge", "sum")):
        return None
    if device is None:
        if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
            return None
        device = torch.device("cuda", torch.cuda.current_device())
    if not dist.is_initialized() or dist.get_world_size(group) == 1:
        return None
    key = ("trainer_tp", str(device), dist.get_world_size(group), int(width), int(rows), bool(sp))
    if key in _WARMED:
        return None
    ladder = tp_grad_sum_ladder(rows)
    rank = dist.get_rank(group)
    t0 = time.time()
    # Non-zero partials that differ by rank, so each vec layout's admission compares real sums.
    flat = (torch.arange(ladder[-1] * width, device=device, dtype=torch.float32).remainder(251).sub(125)
            .mul(2.0 ** -7 * (rank + 1)).to(torch.bfloat16))
    for r in ladder:
        tree_grad_sum(flat[: r * width].view(r, width), group)
    del flat
    tp = parallel.DistTp(group)
    roots = (torch.arange(ladder[-1] * width, device=device, dtype=torch.float32).remainder(251).sub(125)
             .mul(2.0 ** -9 * (rank + 1)))
    for r in ladder:
        root = roots[: r * width].view(r, width).clone().requires_grad_(True)
        out = parallel.leaf_tree(root, tp)
        out.backward(torch.ones_like(out))
    for r in ladder:
        tp.sum(roots[: r * width].view(r, width))
    del roots
    scattered = sp_ladder(rows, tp.size) if sp else []
    if scattered:
        from isoexec.ops.collectives.tp_bytes import tree_grad_reduce_scatter

        top = scattered[-1] * width
        flat = (torch.arange(top, device=device, dtype=torch.float32).remainder(251).sub(125)
                .mul(2.0 ** -7 * (rank + 1)).to(torch.bfloat16))
        for r in scattered:
            tree_grad_reduce_scatter(flat[: r * width].view(r, width), group)
        del flat
        roots = (torch.arange(top, device=device, dtype=torch.float32).remainder(251).sub(125)
                 .mul(2.0 ** -9 * (rank + 1)))
        for r in scattered:
            root = roots[: r * width].view(r, width).clone().requires_grad_(True)
            out = parallel.leaf_tree_scattered(root, tp)
            out.backward(torch.ones_like(out))
        for r in scattered:
            tp.sum_scatter(roots[: r * width].view(r, width).bfloat16())
        del roots
    _WARMED.add(key)
    done = {"sums": len(ladder), "merges": len(ladder), "input_sums": len(ladder),
            "seconds": round(time.time() - t0, 1)}
    if sp:
        done["sp_rungs"] = len(scattered)
    log(f"[glm53-warm] trainer tp {dist.get_world_size(group)} grad sum, attention merge and input-gradient sum, rows "
        f"<= {rows}: {len(ladder)} rungs each" + (f"; sequence-parallel reduce-scatters and scattered merge: "
                                                  f"{len(scattered)} rungs" if sp else "")
        + f" in {done['seconds']} s", flush=True)
    return done


def warm_trainer_ep(group, *, width: int, rows: int, device=None, log=print) -> dict | None:
    """TRAINER side, EP > 1, at the placement of the first layer (dense or not) and before the ``train`` seal: the EP
    group's ordered sum of the replicated parameters' gradients (``ep_fixed_order.DistComm.sum``:
    ``collectives.ordered_sum``, the router's and the shared expert's weight gradients in the MoE backward) once per
    ``tp_grad_sum_ladder(rows)`` row count, on FP32 ``[rows, width]`` partials that differ by rank. On a two-rank NCCL
    group the sum is pik's Lamport all-reduce with an FP32 root, whose first call of each mode is admitted by a bit
    compare against pik's legacy P2P tree on FP32 operands (that tree's FP32 kernels); without this that is the first
    backward. Collective over ``group``: every EP rank runs the same ladder in the same order; once per process.
    Returns ``{"sums", "seconds"}`` (None: EP 1, a multiplexed stand-in transport, no process group, no GPU, inside a
    capture, the warm off (``ISOEXEC_GLM53_WARM=0``), or already warmed)."""
    import torch
    import torch.distributed as dist

    from isoexec.ops.moe.ep_fixed_order import DistComm

    from . import parallel

    if os.environ.get(WARM_ENV, "1") == "0" or group is None or all(hasattr(group, name)
                                                                    for name in parallel._EP_TRANSPORT):
        return None
    if device is None:
        if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
            return None
        device = torch.device("cuda", torch.cuda.current_device())
    if not dist.is_initialized() or dist.get_world_size(group) == 1:
        return None
    key = ("trainer_ep", str(device), dist.get_world_size(group), int(width), int(rows))
    if key in _WARMED:
        return None
    ladder = tp_grad_sum_ladder(rows)
    rank = dist.get_rank(group)
    t0 = time.time()
    comm = DistComm(group)
    partials = (torch.arange(ladder[-1] * width, device=device, dtype=torch.float32).remainder(251).sub(125)
                .mul(2.0 ** -9 * (rank + 1)))
    for r in ladder:
        comm.sum(partials[: r * width].view(r, width))
    del partials
    _WARMED.add(key)
    done = {"sums": len(ladder), "seconds": round(time.time() - t0, 1)}
    log(f"[glm53-warm] trainer ep {dist.get_world_size(group)} replicated-gradient sum, rows <= {rows}: "
        f"{done['sums']} sums in {done['seconds']} s", flush=True)
    return done


def _warm(side: str, geom, dep, rows, log) -> dict | None:
    import torch

    if os.environ.get(WARM_ENV, "1") == "0" or not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
        return None
    from isoexec.core import load_timers

    device = torch.device("cuda", torch.cuda.current_device())
    key = (side, str(device), repr(geom), repr(dep), rows)
    if key in _WARMED:
        return None
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    need = signatures(geom, dep, sides=(side,), engine_rows=rows, sms=sms)
    t0, launches = time.time(), 0
    with load_timers.phase("dg_jit.warm"):
        for sig, m in sorted(need.items()):
            row = json.loads(sig)
            points = grid(row, m)
            _run(row, points, device)
            launches += len(points)
    _WARMED.add(key)
    return {"signatures": len(need), "launches": launches, "seconds": round(time.time() - t0, 1)}


def sweep(root: Path, need: dict, *, record: bool = True, every: bool = False, log=print) -> dict:
    """Launch every grid point of every signature of ``need`` on zero operands (the production entry points, in
    the signature's own mode). ``record``: write the sweep record after every signature; False (a replay under
    prebuilt-only mode): nothing is written. ``every``: every row count of each class (``grid(every=True)``)."""
    import torch

    device = torch.device("cuda", torch.cuda.current_device())
    root = Path(root)
    state = read_record(root) if record else {"entries": {}}
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    if record and state.get("num_sms", sms) != sms:
        raise ValueError(f"{root / RECORD} was swept on a device of {state['num_sms']} SMs; this one has {sms} "
                         f"(the SM count enters every layout)")
    metadata = {"schema": 2, "build": build_identity(), "grid": GRID, "num_sms": sms,
                "device": torch.cuda.get_device_name(device)}
    folder = root / "dg-jit" / "cache"
    done = {}
    for key, m in sorted(need.items()):
        row = json.loads(key)
        launches = grid(row, m, every=every)
        before, t0 = len(os.listdir(folder)) if folder.is_dir() else 0, time.time()
        _run(row, launches, device, note=record)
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
        log(f"[glm53-sweep] {key}: {len(launches)} launches (M <= {done[key]}), {added} DeepGEMM kernels added, "
            f"{time.time() - t0:.1f} s", flush=True)
    return done


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="glm5_3_flash.prebuilt_sweep")
    ap.add_argument("--deployment", action="append", required=True, type=Path)
    ap.add_argument("--config", required=True, type=Path, help="the model's config.json (or its checkpoint directory)")
    ap.add_argument("--dir", required=True, type=Path, help="the prebuilt store")
    ap.add_argument("--sweep", action="store_true", help="GPU: compile every kernel of the list into the store")
    ap.add_argument("--replay", action="store_true", help="GPU, ISOEXEC_PREBUILT_ONLY=1: launch the grid again")
    ap.add_argument("--all", action="store_true", help="sweep signatures the record already covers too")
    ap.add_argument("--side", action="append", choices=SIDES, default=[],
                    help="only this side's signatures (default: the engine's and the trainer's)")
    ap.add_argument("--every-m", action="store_true",
                    help="with --replay: launch every row count of each class, not one per class (checks the classes)")
    ap.add_argument("--kind", action="append", default=[],
                    help="only these signature kinds (e.g. seg_leaf, seg_linear): list / sweep / replay a subset")
    ap.add_argument("--extra", action="append", default=[], metavar="JSON:M",
                    help="one more signature (a jit_warm row) and its largest M, beside the derived list: a kernel "
                         "that is not a hosted layer's, e.g. the in-process oracle's BF16 head GEMM of the tests")
    args = ap.parse_args(argv)
    config = args.config / "config.json" if args.config.is_dir() else args.config
    geom = gcfg.geometry(json.loads(config.read_text()))
    deployments = [gcfg.Deployment.load(p) for p in args.deployment]
    sides = tuple(args.side) or SIDES
    if args.every_m and not args.replay:
        ap.error("--every-m replays (ISOEXEC_PREBUILT_ONLY=1): it compiles nothing")
    for dep in deployments:
        gcfg.admit(geom, dep)
        e, t = dep.engine, dep.trainer
        print(f"[glm53-sweep] {dep.name}: engine tp {e.tp} / ep {e.ep}, trainer tp {t.tp} / ep {t.ep}; rows per "
              f"launch {bounds(dep)}; {len(signatures(geom, dep, sides=sides))} signatures ({', '.join(sides)})",
              flush=True)
    need = derive(geom, deployments, sides=sides)
    for item in args.extra:
        row, _, m = item.rpartition(":")
        need[_key(json.loads(row))] = max(need.get(_key(json.loads(row)), 0), int(m))
        print(f"[glm53-sweep] extra (not derived from a declaration): {_key(json.loads(row))} M <= {int(m)}", flush=True)
    if args.kind:
        need = {key: m for key, m in need.items() if json.loads(key)["kind"] in args.kind}
    lacking = missing(args.dir, need)
    by_kind: dict = {}
    for key in need:
        kind = json.loads(key)["kind"]
        by_kind[kind] = by_kind.get(kind, 0) + 1
    print(f"[glm53-sweep] union: {len(need)} signatures {by_kind}; grid launches "
          f"{sum(len(grid(json.loads(k), m)) for k, m in need.items())}; the record of {args.dir} lacks {len(lacking)}",
          flush=True)
    if not (args.sweep or args.replay):
        for key, m, have in lacking:
            print(f"[glm53-sweep] MISSING {key} needs M <= {m}, covered {have}")
        return 1 if lacking else 0
    from isoexec.ops import prebuilt_env

    if Path(os.environ.get(prebuilt_env.ENV_DIR, "")).resolve() != args.dir.resolve():
        print(f"[glm53-sweep] {prebuilt_env.ENV_DIR} must be {args.dir} before the process starts", file=sys.stderr)
        return 2
    if args.replay != prebuilt_env.prebuilt_only():
        print(f"[glm53-sweep] --replay runs with {prebuilt_env.ENV_ONLY}=1, --sweep without", file=sys.stderr)
        return 2
    todo = need if (args.all or args.replay) else {key: m for key, m, _ in lacking}
    t0 = time.time()
    sweep(args.dir, todo, record=args.sweep, every=args.every_m)
    print(f"[glm53-sweep] {'replayed' if args.replay else 'swept'} {len(todo)} signatures in {time.time() - t0:.0f} s"
          + ("; nothing compiled (compilation is forbidden in this process)" if args.replay else ""), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
