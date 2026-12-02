"""The prebuilt kernels a GLM-5.3-Flash deployment needs, DERIVED from its declaration, and the sweep that compiles them.

    python -m isoexec.models.glm5_3_flash.prebuilt_sweep --deployment D.json [--deployment D2.json ...] \
        --config CKPT/config.json --dir STORE            list (CPU) what the declarations need and what STORE lacks
        ... --sweep                                      on a GPU: compile everything into STORE, record it
        ... --replay                                     on a GPU, with ISOEXEC_PREBUILT_ONLY=1: launch every grid
                                                         point again; a kernel the store lacks is a named refusal
        ... --extra '{"kind": ...}:M'                    one more signature beside the derived list (not a hosted
                                                         layer's kernel: e.g. the tests' in-process oracle head)
        ... --kind seg_leaf [--kind ...]                 only these signature kinds (list, sweep or replay a subset)

What is derived (``signatures``): every DeepGEMM JIT signature (the rows of ``ops/mm/deepgemm_sm100/jit_warm``:
kernel kind, static shape, segment count, output dtype, inference / grad mode) and every shape-specialised Triton
kernel the hosted layers form at the ENGINE's and at the TRAINER's placement of a declaration, each with the largest
row count M a launch of it can have:

    trainer    ``trainer_max_tokens`` tokens per microbatch (8192): every TP rank of a group holds all of them
               (the token-wise projections run on all rows; the MoE on the rank's home rows)
    engine     a step's rows: ``max(max_num_batched_tokens, max_num_seqs)`` -- a prefill / mixed step is bounded by
               the token budget, a decode step by the seats (and is padded to a capture size <= the seats)

Shapes per placement (tp, ep), from ``layers.py`` / ``attention.py`` / ``seams.py``:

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
    router         (``glm_router``, the engine's) the production ``seams.route_forward`` at EVERY row count 1..M of
                   a step: its MegaGate launch plan (gate warps, CTA pair, waves) and the two-launch path's GEMM
                   layout both follow the row count, and the plan is not a function of ceil(M / 16), so the grid is
                   every M. The trainer's router is the AOT router extension (nothing to sweep).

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
M_DEPENDENT = ("glm_fp8_proj", "gemm", "seg_leaf", "seg_linear")
EVERY_M = ("glm_router",)                    #: launched at every row count (no class theory)
_DTYPE = {True: "float32", False: "bfloat16"}


def bounds(dep: gcfg.Deployment) -> dict:
    """Largest row count of one launch on each side, from the declaration."""
    return {"trainer": int(dep.trainer_max_tokens), "engine": int(max(dep.max_num_batched_tokens, dep.max_num_seqs)),
            "decode_rows": int(dep.max_num_seqs)}


def _key(row: dict) -> str:
    return json.dumps(row, sort_keys=True)


def signatures(geom: gcfg.GlmGeometry, dep: gcfg.Deployment) -> dict:
    """``{signature json: largest M}`` of everything the hosted layers launch under ``dep`` (both sides)."""
    from isoexec.ops.mm.deepgemm_sm100 import bf16
    from isoexec.ops.mm.glm_fp8_sm100 import deployment as lane_dep
    from isoexec.ops.moe.glm_checkpoint_sm100.ep import contiguous_map

    lane = gcfg.kernel_lane_deployment(dep)
    limits = bounds(dep)
    out: dict = {}

    def add(row, m):
        key = _key(row)
        out[key] = max(out.get(key, 0), m)

    kinds = set(geom.layers)
    mlps = set(geom.mlp_layers)
    hidden = geom.hidden
    for side, inference in (("engine", True), ("trainer", False)):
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

        if gcfg.LAYER_SPARSE in kinds:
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
        if "dense" in mlps:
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
        if "sparse" in mlps:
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


def derive(geom, deployments) -> dict:
    """The union over ``deployments`` (the larger M wins)."""
    out: dict = {}
    for dep in deployments:
        for key, m in signatures(geom, dep).items():
            out[key] = max(out.get(key, 0), m)
    return out


def covered(m: int) -> int:
    """The largest M the grid launch for ``m`` covers: every M up to the next multiple of ``GRID``."""
    return -(-m // GRID) * GRID


def grid(row: dict, m: int) -> list:
    """Launch one representative for every row class this provider can actually serve up to covered(m)."""
    if row["kind"] in EVERY_M:
        return list(range(1, m + 1))
    if row["kind"] not in M_DEPENDENT:
        return [1]
    first = GRID
    if row["kind"] in ("seg_leaf", "seg_linear"):   # the KDA O / packed input crossovers
        from isoexec.ops.kda.glm_sm100.engine import IN_ONCHIP_MIN_ROWS, o_onchip_min_rows
        first = o_onchip_min_rows(row["leaves"]) if row["kind"] == "seg_leaf" else IN_ONCHIP_MIN_ROWS
        if m < first:
            return []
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
                "mm/glm_fp8_sm100/ue8m0.py", "moe/glm_checkpoint_sm100/ue8m0.py")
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
    from isoexec.ops.mm.deepgemm_sm100 import jit_warm

    jit_warm._call(row, m, pool, device)


def sweep(root: Path, need: dict, *, record: bool = True, log=print) -> dict:
    """Launch every grid point of every signature of ``need`` on zero operands (the production entry points, in
    the signature's own mode). ``record``: write the sweep record after every signature; False (a replay under
    prebuilt-only mode): nothing is written."""
    import contextlib

    import torch

    from isoexec.ops.mm.deepgemm_sm100 import jit_warm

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
        inference = bool(row.get("inference"))
        launches = grid(row, m)
        before, t0 = len(os.listdir(folder)) if folder.is_dir() else 0, time.time()
        mode = torch.inference_mode() if inference else contextlib.nullcontext()
        pool: dict = {}
        with mode, torch.no_grad():
            if record and not row["kind"].startswith("triton_") and row["kind"] not in EVERY_M:
                jit_warm.note(row["kind"], **{k: v for k, v in row.items() if k not in ("kind", "inference")})
            for rows in launches:
                _launch(row, rows, pool, device)
                torch.cuda.synchronize(device)          # a kernel compiled here runs for the first time: one at a time
        torch.cuda.synchronize(device)
        pool.clear()
        torch.cuda.empty_cache()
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
    ap.add_argument("--kind", action="append", default=[],
                    help="only these signature kinds (e.g. seg_leaf, seg_linear): list / sweep / replay a subset")
    ap.add_argument("--extra", action="append", default=[], metavar="JSON:M",
                    help="one more signature (a jit_warm row) and its largest M, beside the derived list: a kernel "
                         "that is not a hosted layer's, e.g. the in-process oracle's BF16 head GEMM of the tests")
    args = ap.parse_args(argv)
    config = args.config / "config.json" if args.config.is_dir() else args.config
    geom = gcfg.geometry(json.loads(config.read_text()))
    deployments = [gcfg.Deployment.load(p) for p in args.deployment]
    for dep in deployments:
        gcfg.admit(geom, dep)
        e, t = dep.engine, dep.trainer
        print(f"[glm53-sweep] {dep.name}: engine tp {e.tp} / ep {e.ep}, trainer tp {t.tp} / ep {t.ep}; rows per "
              f"launch {bounds(dep)}; {len(signatures(geom, dep))} signatures", flush=True)
    need = derive(geom, deployments)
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
    sweep(args.dir, todo, record=args.sweep)
    print(f"[glm53-sweep] {'replayed' if args.replay else 'swept'} {len(todo)} signatures in {time.time() - t0:.0f} s"
          + ("; nothing compiled (compilation is forbidden in this process)" if args.replay else ""), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
