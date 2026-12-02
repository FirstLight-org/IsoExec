"""Preflight of a GLM-5.3-Flash deployment: every check that can fail an expensive run, cheapest first, each with a NAMED
refusal and a bounded wait. Nothing here loads weights onto a GPU or compiles a kernel.

    python -m isoexec.models.glm5_3_flash.preflight --deployment D.json --checkpoint CKPT --prebuilt DIR      (one process)
    torchrun ... -m isoexec.models.glm5_3_flash.preflight --deployment D.json --checkpoint CKPT --prebuilt DIR --ranks

The declaration is split (``config.Deployment``): the engine and the trainer have their own placements, and
``--side engine | trainer | both`` (default both) says which one(s) this process checks. Static checks (every
process): DEPLOYMENT (parse + admission of both placements), CHECKPOINT per side (config, index, shard files,
per-layer tensor inventory, this rank's expert shard at the side's EP), PREBUILT (every kernel loads from the prebuilt
store: no JIT on the cluster), IDENTITY (the digest of the SHARED part: one value for both sides of a declaration;
``--expect-identity`` compares it with another process's), MEMORY per side (this GPU's weights + caches against its
free memory). With ``--ranks`` (under torchrun / the launcher, one process per rank of ONE node's cards or of the
whole trainer world): LAYOUT per side (the ranks the side's placement needs; its TP groups inside one host;
equal host occupancy, distinct physical GPU UUIDs, observed TP and EP membership), NCCL (group creation within
``rendezvous_timeout_s``, addressed byte echoes on the whole world and each actual EP process group, TP gather,
K-shard merge and rank-ordered sum), and the identity digest agreed by all ranks. Rank zero logs the topology
and echo results as JSON, optionally also writing them to ``--rank-receipt FILE``.
Exit code 0 only if every check passed; the last line is ``PREFLIGHT OK <digest>`` or ``PREFLIGHT FAILED <codes>``.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from collections import Counter
from datetime import timedelta
from pathlib import Path

from . import config as gcfg

#: prebuilt labels the GLM-5.3-Flash path loads (ops/prebuilt.py::EXTENSIONS), engine and trainer: the BF16 owner's
#: grouped programs (moe_sm100), the engine's MegaMoE I/O (deepgemm_mega_ep_io) and sampler (logprobs_sm100_sampler),
#: and the GQA package every SM100 trainer process installs (``trainer_installs.install_attention``: gqa_sm100)
PREBUILT_LABELS = ("glm_kpool_selector", "glm_kpool_abs", "sparse_dualrail", "sparse_bwd", "kda_glm_sm100",
                   "kda_glm_rec_sm100", "kda_slot_reset_sm100", "conv_sm100", "norms_sm100", "mhc_sm100", "mm_sm100",
                   "mmgen_sm100", "router_sm100", "logprobs_sm100", "logprobs_sm100_v2", "logprobs_sm100_sampler",
                   "detreduce_sm100", "digest_sm100", "fused_sm100", "deep_gemm_C", "moe_sm100",
                   "deepgemm_mega_ep_io", "gqa_sm100")
LATENT_BYTES = {"bf16": 1024, "fp8": 528}
INDEX_BYTES = 2 * 128 * 2 + 128 * 2 // 4          # key + gate per token, pooled key per 4 tokens


class Report:
    def __init__(self, rank=0):
        self.failed, self.rank = [], rank
        self.inventories: dict = {}        # side -> ``inventory`` of this rank (``check_checkpoint``)

    def ok(self, code, detail):
        print(f"[preflight r{self.rank}] OK   {code}: {detail}", flush=True)

    def fail(self, code, detail):
        self.failed.append(code)
        print(f"[preflight r{self.rank}] FAIL {code}: {detail}", flush=True)


def _header(path: Path) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


#: Device bytes a side holds per FP8 PARAMETER of the checkpoint (one E4M3 code = 1 B in the file).
#: ``fp8_checkpoint``: the trainer holds the BF16 master (2 B), the registered operand (1 B: the codes; what the
#: weight stream carries) and the operand storage its kernels read (1 B: stable addresses for captured graphs, the
#: MoE's packed stack); an engine reads the registered bytes in their packed layout. ``bf16_master``: the
#: master and the registered operand on both sides. On top, per parameter: one block exponent in the engine, two in the FP8 trainer
#: and, under ``fp8_checkpoint``, the packed scale words of the storage (4 B per weight row and 512 columns).
FP8_BYTES = {("trainer", "fp8_checkpoint"): 4, ("engine", "fp8_checkpoint"): 1,
             ("trainer", "bf16_master"): 3, ("engine", "bf16_master"): 3}
FP8_SMALL = {"fp8_checkpoint": 2 / 16384 + 4 / 512, "bf16_master": 1 / 16384}
#: The trainer's backward, per FP8 parameter it TRAINS: the BF16 gradient (2 B); and for the routed and shared
#: experts of ONE MoE layer at a time the dequantized BF16 operands of ``expert_rows_backward`` (2 B,
#: ``seams._Release``). Optimizer state is not counted (the recipe offloads it).
TRAINER_GRADIENT_BYTES = 2
TRAINER_DEQUANTIZED_BYTES = 2


def fp8_bytes_per_parameter(side: str, projection: str = "fp8_checkpoint") -> float:
    """Bytes of weights a side holds per FP8 parameter (``FP8_BYTES`` + the exponents and scale words)."""
    if side == "engine" and projection == "fp8_checkpoint":
        return FP8_BYTES[side, projection] + 1 / 16384 + 4 / 512
    return FP8_BYTES[side, projection] + FP8_SMALL[projection]


def inventory(index: dict, headers: dict, geom, place, rank: int) -> dict:
    """What ``rank`` of a side placed as ``place`` (its TP / EP degrees) holds of a checkpoint, from the shard
    HEADERS (dtype and byte range of every indexed tensor; no payload is read): ``fp8_params`` (E4M3 codes of the
    tensors it holds: experts by ``expert_ownership``, a TP shard as 1 / tp), ``other_bytes`` (every other tensor as
    stored; the FP32 multipliers of the FP8 tensors are not held, their exponents are counted with ``FP8_SMALL``),
    ``expert_params`` per MoE row (routed experts held + the shared expert), ``held`` (checkpoint bytes, as
    ``check_checkpoint`` prints) and ``moe_layers``."""
    lo, hi = gcfg.expert_ownership(geom.n_routed_experts, place.ep)[rank % place.ep]
    # what a TP rank holds a shard of: the sparse layers' heads, a KDA layer's heads, the dense MLP's features
    sharded = (".self_attn.kv_b_proj.", ".self_attn.q_b_proj.", ".self_attn.o_proj.", ".self_attn.q_proj.",
               ".self_attn.k_proj.", ".self_attn.v_proj.", ".self_attn.f_b_proj.", ".self_attn.g_b_proj.",
               ".self_attn.b_proj.", "_conv1d.", ".self_attn.A_log", ".self_attn.dt_bias", ".mlp.gate_proj.",
               ".mlp.up_proj.")
    pre = "model.language_model.layers."
    rows = {geom.checkpoint_layer(i): i for i in range(len(geom.layers))}
    out = {"fp8_params": 0, "other_bytes": 0, "held": 0, "expert_params": {}, "moe_layers": 0, "experts": (lo, hi)}
    for key, f in index.items():
        entry = headers[f][key]
        a, b = entry["data_offsets"]
        size, fp8 = b - a, entry["dtype"] == "F8_E4M3"
        layer = None
        if key.startswith(pre):
            layer = rows.get(int(key[len(pre):].split(".", 1)[0]))
            if layer is None:
                continue                                   # the MTP row, a layer no row is taken from: not built
        elif key.startswith("model.visual.") or key.startswith("model.mtp.") or key.startswith("mtp."):
            continue
        if ".mlp.experts." in key:
            e = int(key.split(".mlp.experts.")[1].split(".")[0])
            if not lo <= e < hi:
                continue
        elif ".mlp.down_proj." in key or any(n in key for n in sharded):
            size //= place.tp
        out["held"] += size
        if key.endswith(".weight_scale_inv"):
            continue
        if fp8:
            out["fp8_params"] += size
            if ".mlp.experts." in key or ".mlp.shared_experts." in key:
                out["expert_params"][layer] = out["expert_params"].get(layer, 0) + size
        else:
            out["other_bytes"] += size
    out["moe_layers"] = len(out["expert_params"])
    if not geom.checkpoint_fp8:
        out["direct_bf16"] = True
        out["moe_layers"] = sum(kind == "sparse" for kind in geom.mlp_layers)
    return out


def weight_bytes(inv: dict, side: str, projection: str = "fp8_checkpoint") -> dict:
    """Device bytes of the weights of one rank (``inventory``): ``fp8`` (``fp8_bytes_per_parameter``), ``other``,
    and for the trainer ``training`` -- BF16 gradients of every tensor it holds (an upper bound: frozen tensors
    included) and the dequantized backward operands of its largest MoE layer."""
    out = {"fp8": int(inv["fp8_params"] * fp8_bytes_per_parameter(side, projection)), "other": inv["other_bytes"],
           "training": 0}
    if side == "trainer" and inv.get("direct_bf16"):
        # FP32 gradient buffers in the disk-Adam recipe; score corrections and FP32 source values
        # make twice the total held bytes a conservative upper bound.
        out["training"] = 2 * inv["other_bytes"]
    elif side == "trainer":
        largest = max(inv["expert_params"].values(), default=0)
        out["training"] = (TRAINER_GRADIENT_BYTES * inv["fp8_params"] + inv["other_bytes"]
                           + (TRAINER_DEQUANTIZED_BYTES * largest if projection == "fp8_checkpoint" else 0))
    out["total"] = out["fp8"] + out["other"] + out["training"]
    return out


def read_headers(root: Path) -> tuple:
    """``(index, headers)`` of a checkpoint directory (the safetensors index and every shard's header)."""
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    return index, {f: _header(root / f) for f in sorted(set(index.values()))}


def check_checkpoint(rep, root: Path, dep, rank: int, side: str = "trainer"):
    """``side``'s placement decides this rank's expert shard and head shard. Returns (geometry, bytes this rank
    holds) or (None, 0); the rank's ``inventory`` is kept in ``rep.inventories[side]``."""
    place = dep.side(side)
    try:
        geom = gcfg.geometry(json.loads((root / "config.json").read_text()))
        index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    except (OSError, KeyError, ValueError) as exc:
        rep.fail("CHECKPOINT_UNREADABLE", f"{root}: {exc}")
        return None, 0
    files = sorted(set(index.values()))
    missing = [f for f in files if not (root / f).is_file()]
    if missing:
        rep.fail("CHECKPOINT_SHARD_MISSING", f"{len(missing)} of {len(files)} shard files, first {missing[0]}")
        return geom, 0
    headers = {f: _header(root / f) for f in files}
    absent = [k for k, f in index.items() if k not in headers[f]]
    if absent:
        rep.fail("CHECKPOINT_INDEX_MISMATCH", f"{len(absent)} indexed tensors not in their shard, first {absent[0]}")
        return geom, 0
    pre = "model.language_model.layers."
    for i, kind in enumerate(geom.layers):
        need = ("self_attn.kv_b_proj.weight", "self_attn.indexer.wq_b.weight") if kind == gcfg.LAYER_SPARSE else (
            "self_attn.A_log", "self_attn.q_conv1d.weight")
        stored = geom.checkpoint_layer(i)
        lost = [n for n in (*need, "hc_attn_fn", "input_layernorm.weight") if f"{pre}{stored}.{n}" not in index]
        if lost:
            rep.fail("CHECKPOINT_LAYER_INCOMPLETE", f"row {i} (checkpoint layer {stored}, {kind}): {lost}")
            return geom, 0
    try:
        lo, hi = gcfg.expert_ownership(geom.n_routed_experts, place.ep)[rank % place.ep]
    except gcfg.GlmConfigError as exc:
        rep.fail(exc.code, f"{side}: {exc}")
        return geom, 0
    inv = inventory(index, headers, geom, place, rank)
    getattr(rep, "inventories", {})[side] = inv
    held = inv["held"]
    moe_layers = 0
    for i in range(len(geom.layers)):
        ks = [k for k in index if k.startswith(f"{pre}{geom.checkpoint_layer(i)}.mlp.experts.")]
        if ks:
            moe_layers += 1
            owned = {int(k.split(".mlp.experts.")[1].split(".")[0]) for k in ks}
            lost = sorted(set(range(lo, hi)) - owned)
            if lost:
                rep.fail("CHECKPOINT_EXPERT_SHARD", f"layer {i}: rank {rank} owns experts [{lo}, {hi}), missing {lost[:4]}")
                return geom, 0
    rep.ok("CHECKPOINT", f"{side}: {len(index)} tensors in {len(files)} shards; {len(geom.layers)} layers"
                         f"{f' (released layers {list(geom.sources)})' if geom.sources else ''} "
                         f"({len(geom.sparse_layers)} sparse, {moe_layers} MoE); rank {rank} (ep {place.ep}, tp "
                         f"{place.tp}) owns experts [{lo}, {hi}), {held / 2**30:.2f} GiB of checkpoint bytes "
                         f"({inv['fp8_params']} FP8 parameters)")
    return geom, held


def check_sweep(rep, root: Path, geom, dep):
    """The store against the list DERIVED from the declaration (``prebuilt_sweep.signatures``: every DeepGEMM / Triton
    signature the hosted layers form at the engine's and the trainer's placement, with the largest row count of a
    launch on each side): the store's sweep record must hold each one up to that row count."""
    from . import prebuilt_sweep

    need = prebuilt_sweep.signatures(geom, dep)
    lacking = prebuilt_sweep.missing(root, need)
    limits = prebuilt_sweep.bounds(dep)
    if lacking:
        key, m, have = lacking[0]
        rep.fail("PREBUILT_SWEEP_MISSING",
                 f"{len(lacking)} of {len(need)} kernel signatures of {dep.name!r} (rows per launch {limits}) are not "
                 f"in the sweep record {root / prebuilt_sweep.RECORD}; first: {key} needs M <= {m}, "
                 f"{'never swept' if have is None else f'swept to M <= {have}'} (python -m "
                 f"isoexec.models.glm5_3_flash.prebuilt_sweep --deployment D.json --config CKPT --dir STORE --sweep)")
        return
    rep.ok("PREBUILT_SWEEP", f"{len(need)} kernel signatures derived from {dep.name!r} (engine tp {dep.engine.tp} / ep "
                             f"{dep.engine.ep}, trainer tp {dep.trainer.tp} / ep {dep.trainer.ep}; rows per launch "
                             f"{limits}) are swept in the store")


def check_prebuilt(rep, root: Path | None, labels=PREBUILT_LABELS, jit_required=False, dep=None, geom=None):
    from isoexec.ops import prebuilt

    if root is None or not root.is_dir():
        rep.fail("PREBUILT_MISSING", f"no prebuilt store at {root} (build: python -m isoexec.ops.prebuilt build --dir DIR)")
        return
    known = {e[0] for e in prebuilt.EXTENSIONS}
    unknown = sorted(set(labels) - known)
    if unknown:
        rep.fail("PREBUILT_UNREGISTERED", f"{unknown} not in ops/prebuilt.py::EXTENSIONS")
        return
    problems = prebuilt.verify(root, load=True, labels=list(labels))
    if problems:
        rep.fail("PREBUILT_STALE", f"{len(problems)} problems, first: {problems[0]}")
        return
    rep.ok("PREBUILT", f"{len(labels)} extensions load from {root} (no compilation)")
    # The FP8 projection and MoE kernels are DeepGEMM JIT kernels and Triton kernels: they are compiled
    # at the first call of each signature, so the store must hold them (built by a --warm run of the deployment's
    # shapes on a GPU here). prebuilt.verify above already re-hashed every recorded artefact; an EMPTY record means
    # the cluster would compile.
    if jit_required:
        manifest = json.loads((root / "MANIFEST.json").read_text()) if (root / "MANIFEST.json").is_file() else {}
        dg, tri = manifest.get("dg_jit", []), manifest.get("triton", [])
        check_fp8_keys(rep, root, dep)
        if geom is not None and dep is not None:
            check_sweep(rep, root, geom, dep)
        if not dg:
            rep.fail("PREBUILT_NO_DEEPGEMM", f"{root}/dg-jit holds no DeepGEMM kernel: warm the store with the "
                                             f"deployment's projection / MoE shapes (prebuilt build --warm ...)")
        if not tri:
            rep.fail("PREBUILT_NO_TRITON", f"{root}/triton holds no Triton kernel (the FP8 activation quantizer)")
        if dg and tri:
            rep.ok("PREBUILT_JIT", f"{len(dg)} DeepGEMM kernels and {len(tri)} Triton kernels recorded and intact")


#: the FP8 kernel's list of DeepGEMM signatures of the FP8 projection / MoE kernels for one declaration (their
#: ``run/prebuilt_keys*.json``: {"deployment": declaration, "keys": [...]}), copied into the store under this name
FP8_KEYS = "glm_fp8_keys.json"


def check_fp8_keys(rep, root: Path, dep=None):
    """``fp8_checkpoint``: the store was filled for THIS declaration of the FP8 kernel package (``d_max`` decides the segment
    count of the row-parallel projections, hence the kernels), and every signature of their key list was recorded in
    the store's ``dg-shapes.jsonl`` (the record the DeepGEMM row sweep compiles from)."""
    path = root / FP8_KEYS
    if not path.is_file():
        rep.fail("PREBUILT_FP8_KEYS", f"{path} missing: copy the FP8 kernel's key list of the deployed declaration "
                                      f"into the store")
        return
    listed = json.loads(path.read_text())
    declared = gcfg.kernel_lane_declaration(dep)       # under the target batch of the declaration in force
    if listed.get("deployment") != declared:
        differ = sorted(k for k in set(declared) | set(listed.get("deployment", {}))
                        if declared.get(k) != listed.get("deployment", {}).get(k))
        rep.fail("PREBUILT_FP8_DECLARATION", f"{path} was listed for another declaration of the FP8 kernels; differing: "
                 + ", ".join(f"{k} = {listed.get('deployment', {}).get(k)!r} (store) vs {declared.get(k)!r}" for k in differ))
        return
    shapes = root / "dg-shapes.jsonl"
    rows = [json.loads(line) for line in shapes.read_text().splitlines() if line.strip()] if shapes.is_file() else []
    missing = [key for key in listed["keys"] if not any(all(row.get(a) == b for a, b in key.items()) for row in rows)]
    if missing:
        rep.fail("PREBUILT_FP8_SHAPES", f"{len(missing)} of {len(listed['keys'])} FP8 kernel signatures were never "
                                        f"recorded in {shapes}, first {missing[0]}")
        return
    rep.ok("PREBUILT_FP8_KEYS", f"{len(listed['keys'])} FP8 projection / MoE kernel signatures of the declaration "
                                f"(d_max {declared['d_max']}) recorded in the store")


def check_memory(rep, geom, dep, inv: dict, max_tokens_per_gpu: int, side: str = "engine", graphs: int = 0,
                 free_total: tuple | None = None):
    """This rank's weights (``weight_bytes`` of its ``inventory``: an engine reads the registered operand, 1 B per FP8
    parameter; the trainer 4 B, plus its gradients and one MoE layer's dequantized backward operands), the
    engine's sparse caches and its graph pools (``graphs``: the pooled exchange graphs and the step chains,
    ``exchange_graph_estimate``) against the card. ``free_total``: (free, total) bytes of the card (default: the
    visible device's)."""
    caches = len(geom.sparse_layers) * max_tokens_per_gpu * (LATENT_BYTES[dep.latent_cache] + INDEX_BYTES) \
        if side == "engine" else 0
    if not geom.checkpoint_fp8 and dep.prefix_caching and side == "engine":
        from .engine import BLOCK_SIZE, prefix_record_bytes

        # The scheduler gives these layers the same block IDs. Physical bytes vary with the layer.
        width = sum(prefix_record_bytes(geom, dep.latent_cache, dep.engine.tp, kda=kind == gcfg.LAYER_KDA)
                    for kind in geom.layers)
        pages = -(-max_tokens_per_gpu // BLOCK_SIZE)
        caches = pages * BLOCK_SIZE * width
    w = weight_bytes(inv, side, dep.projection)
    need = w["total"] + caches + graphs
    if free_total is None:
        import torch

        if not torch.cuda.is_available():
            rep.fail("MEMORY_NO_GPU", "no CUDA device visible")
            return
        free_total = torch.cuda.mem_get_info()
    free, total = free_total
    if not geom.checkpoint_fp8:
        line = (f"{side}: direct BF16 weights {w['other'] / 2**30:.2f} GiB, FP32 gradient upper bound "
                f"{w['training'] / 2**30:.2f} GiB, KV pages for {max_tokens_per_gpu if side == 'engine' else 0} "
                f"tokens {caches / 2**30:.2f} GiB; accounted {need / 2**30:.2f} GiB, free {free / 2**30:.2f} "
                "GiB (activation, optimizer, graph pools and fragmentation excluded)")
    else:
        per = fp8_bytes_per_parameter(side, dep.projection)
        line = (f"{side}: {inv['fp8_params']} FP8 parameters x {per:.3f} B = {w['fp8'] / 2**30:.1f} GiB "
                f"({'registered operand in grouped storage' if side == 'engine' and dep.projection == 'fp8_checkpoint' else 'master + registered operand + operand storage'})"
                f" + other tensors {w['other'] / 2**30:.1f} GiB"
                + (f" + gradients and one MoE layer's backward operands {w['training'] / 2**30:.1f} GiB" if side == "trainer" else "")
                + (f" + sparse caches {caches / 2**30:.2f} GiB ({max_tokens_per_gpu} cached tokens) + graph pools "
                   f"{graphs / 2**30:.2f} GiB" if side == "engine" else "")
                + f" = {need / 2**30:.1f} GiB; free {free / 2**30:.1f} of {total / 2**30:.1f} GiB (activations"
                + (", optimizer state" if side == "trainer" else "") + " not counted)")
    (rep.ok if need < 0.9 * free else rep.fail)("MEMORY" if need < 0.9 * free else "MEMORY_BUDGET", line)
    return need


#: PRIVATE pools (the shared pool uses ``EXCHANGE_POOL_MODEL``):
#: device memory of the captured exchange graphs of the engine's EP decode path per row of per-peer capacity
#: (measured, ``scripts/k_capture.py``, engine TP 8 / EP 8, the 51 capture sizes of 512 seats: the 256 graphs of one
#: MoE layer and rank -- 30,040 capacity rows over all ladders -- hold 40.8 GiB of private pools; the seven graphs
#: of size 512 alone, 1,488 rows, 1.84 GiB: small graphs carry a fixed part, so the layer total is the calibration).
EXCHANGE_GRAPH_BYTES_PER_ROW = int(40.8 * 2 ** 30 / 30040)
#: device memory of one card when no GPU is visible to the (static) preflight: a B200 reports 183,359 MiB
CARD_BYTES = 183359 * 2 ** 20


def capture_sizes(max_num_seqs: int) -> list:
    """vLLM's default capture sizes for ``max_num_seqs`` seats: 1, 2, 4, every 8 below 256, every 16 from 256."""
    sizes = [1, 2, 4] + list(range(8, 256, 8)) + list(range(256, max_num_seqs + 1, 16))
    return [s for s in sizes if s <= max_num_seqs]


#: THE MODEL of ONE rank's shared exchange pool, fitted to EXACT measurements of the pool
#: (``scripts/aa_pool.py``: the allocator's own segments of the pool's token, ``graphs._pool_stats``; README "The
#: pool model" has the table and the fit). Reserved bytes of the pool after its captures, LARGEST CAPTURE SIZE
#: FIRST (vLLM's order; the FP8 kernel's ladder is captured largest capacity first by ``graphs.Rungs``):
#:
#:     pool = fixed + per_row * X + per_program_row * P + per_layer * (L - 1) + per_rung * (R - 1) + per_size * (S - 1)
#:
#: of the LARGEST graph (capacity ``C`` rows per peer, entered with ``T`` home rows, on a rank holding ``G`` local
#: experts): ``X = ep * C`` the rows it exchanges and ``P = expert_program_rows(X + T, G)`` the rows of its expert
#: program (the exchanged rows, the home rows through the shared expert and one partial tile of padding per local
#: expert). ``L``: MoE layers, ``R``: rungs captured per MoE layer (over all capture sizes), ``S``: capture sizes.
#: Coefficients: non-negative least squares over 76 points of 42 runs (EP 2 / 4 / 8; 1, 3, 6 and 20 MoE layers and
#: the extended slice's own 3; the FP8 kernel's ladder, a ladder with a capacity every 4 rows and the full capacity
#: alone; 1 to 51 capture sizes up to 512 seats; ``scripts/aa_fit.py``). ``residual``: the largest
#: |measured - model| of the coefficients AS WRITTEN HERE over every measured point -- the pool after each capture
#: size of each run, 354 points (``scripts/aa_residual.py``; 32.5 MiB) -- the model's error bar, ADDED to the model
#: wherever it is used as a bound (``exchange_pool_bytes``). What the terms are worth: the two row terms carry the pool (dropping either
#: leaves a residual above 84 MiB); ``per_size`` is 0; ``per_layer`` and ``per_rung`` are the least-squares share
#: of ONE allocator step that is not linear in either: in the runs that differ only in the number of MoE layers the
#: pool is the SAME (EP 8 at 512 seats: 502.0 MiB at 1, 3, 6 and 20 layers) except at EP 2 with capture sizes
#: 8 .. 64, where the second capture of the largest graph adds 44 MiB once (3 layers = 6 layers; with the fine
#: ladder the second rung adds it, and 1 = 3 = 6 layers). So for many layers the model is an UPPER estimate.
#: An engine that captured its sizes smallest first is NOT described by it (measured: 912 MiB against 502 MiB
#: for the same graphs at EP 8); vLLM captures largest first.
EXCHANGE_POOL_MODEL = {"fixed": 38684016.4, "per_row": 59307.6, "per_program_row": 26399.5, "per_layer": 1212528.0,
                       "per_rung": 53274.4, "per_size": 0.0, "residual": 34045485}
#: Pools of the step chains (vLLM's ONE pool over its capture sizes; measured 0.85 - 1.6 GiB for the largest size
#: of 512 seats on models of 1 - 5 MoE layers, extrapolated in the README to about 9 GiB for 42): per MoE layer and
#: seat, plus a fixed part.
STEP_POOL_BYTES_PER_SEAT_AND_MOE_LAYER = int(9 * 2 ** 30 / (512 * 42))
STEP_POOL_FIXED = int(0.75 * 2 ** 30)


def expert_program_rows(routes: int, local_experts: int) -> int:
    """Rows of the FP8 kernel's expert program for ``routes`` routes on a rank holding ``local_experts`` experts
    (``moe.glm_checkpoint_sm100.ue8m0.expert_rows``: every route plus one partial tile of padding per expert that
    can be active, rounded up to the tile ``alignment_for(routes, local_experts)``)."""
    from isoexec.ops.moe.glm_checkpoint_sm100.ue8m0 import alignment_for

    if routes <= 0:
        return 0
    tile = alignment_for(routes, local_experts)
    return -(-(routes + min(local_experts, routes) * (tile - 1)) // tile) * tile


def exchange_pool_terms(ep: int, largest_capacity: int, home_rows: int, local_experts: int, moe_layers: int = 1,
                        rungs: int = 1, sizes: int = 1) -> dict:
    """The terms of ``EXCHANGE_POOL_MODEL`` for one rank's pool (bytes). ``largest_capacity`` / ``home_rows``: of
    the largest graph (rows per peer; rows the rank enters with); ``local_experts``: experts the rank holds (the
    shared one included); ``rungs``: captured per MoE layer over all sizes. Returns ``fixed``, ``rows``
    (``per_row`` x ``ep`` x capacity), ``program`` (``per_program_row`` x ``expert_program_rows``), ``layers``,
    ``rungs``, ``sizes``; ``model`` their sum, ``residual`` the fit's error bar, ``estimate`` = model + residual
    (the bound), and the two row counts (``exchanged_rows``, ``program_rows``)."""
    m = EXCHANGE_POOL_MODEL
    exchanged = ep * largest_capacity
    program = expert_program_rows(exchanged + home_rows, local_experts)
    terms = {"fixed": m["fixed"], "rows": m["per_row"] * exchanged, "program": m["per_program_row"] * program,
             "layers": m["per_layer"] * (moe_layers - 1), "rungs": m["per_rung"] * (rungs - 1),
             "sizes": m["per_size"] * (sizes - 1)}
    model = int(round(sum(terms.values())))
    return {k: int(round(v)) for k, v in terms.items()} | {
        "model": model, "residual": int(m["residual"]), "estimate": model + int(m["residual"]),
        "exchanged_rows": exchanged, "program_rows": program}


def exchange_pool_bytes(ep: int, largest_capacity: int, home_rows: int, local_experts: int, moe_layers: int = 1,
                        rungs: int = 1, sizes: int = 1) -> int:
    """The estimate of ONE rank's shared exchange pool: ``EXCHANGE_POOL_MODEL`` + its residual (an upper estimate;
    a measured pool above it is ``GLM_EXCHANGE_POOL_OVER_ESTIMATE``)."""
    return exchange_pool_terms(ep, largest_capacity, home_rows, local_experts, moe_layers, rungs, sizes)["estimate"]


POOL_OVER, POOL_UNMEASURED = "GLM_EXCHANGE_POOL_OVER_ESTIMATE", "GLM_EXCHANGE_POOL_UNMEASURED"


def pool_growth_report(pools: dict, *, ep: int, local_experts: int, moe_layers: int, size_of=None) -> dict:
    """MEASURED size of the shared exchange pools against ``EXCHANGE_POOL_MODEL`` (host arithmetic; the numbers
    come from a device run: ``graphs.SharedPool.records``).

    ``pools``: ``{rank name: records}`` (``SharedPool.records`` in capture order: ``rows``, ``capacity`` and the
    EXACT ``pool_bytes`` -- the pool's own reserved bytes after the capture, ``graphs._pool_stats``; they are a
    rank's own also when logical ranks are multiplexed in one process). ``ep``: the EP degree of the group;
    ``local_experts``: experts a rank holds (the shared one included); ``moe_layers``: MoE layers of the model. ``size_of``: ``{rows: capture size}`` for the printed lines.

    Per rank and capture size (entry row count), in capture order: the pool after that size's captures, what the
    size added, and the model for what has been captured so far (largest capacity, rungs per MoE layer, sizes).
    FAILS (``ok`` False, ``failures`` named) when
      * a measurement is missing (``GLM_EXCHANGE_POOL_UNMEASURED``: no pool, no capture, or a ``pool_bytes`` None),
      * the measured pool exceeds the estimate (model + residual) after any capture size
        (``GLM_EXCHANGE_POOL_OVER_ESTIMATE``).
    Returns ``{"ok", "failures", "lines", "ranks": {name: [{"rows", "size", "graphs", "largest_capacity", "rungs",
    "sizes", "grown", "pool", "model", "estimate", "over"}]}}``."""
    size_of = size_of or {}
    lines, failures, ranks = [], [], {}
    if not pools:
        failures.append(f"{POOL_UNMEASURED}: no exchange pool was recorded")
    for name, records in pools.items():
        rows_, order, largest, home, graphs_, before = [], [], 0, 0, 0, 0
        for r in records:
            if r["rows"] not in order:
                order.append(r["rows"])
        if not records:
            failures.append(f"{POOL_UNMEASURED}: pool {name!r} holds no graph")
        for n, rows in enumerate(order, 1):
            mine = [r for r in records if r["rows"] == rows]
            missing = [r["capacity"] for r in mine if r.get("pool_bytes") is None]
            if missing:
                failures.append(f"{POOL_UNMEASURED}: pool {name!r}, rows {rows}: no measurement for capacities {missing}")
            total = max((r["pool_bytes"] for r in mine if r.get("pool_bytes") is not None), default=before)
            if max(r["capacity"] for r in mine) > largest:
                largest, home = max(r["capacity"] for r in mine), rows       # the largest graph so far
            graphs_ += len(mine)
            rungs = -(-graphs_ // max(moe_layers, 1))
            terms = exchange_pool_terms(ep, largest, home, local_experts, moe_layers, rungs, n)
            over = total > terms["estimate"]
            entry = {"rows": rows, "size": size_of.get(rows), "graphs": len(mine), "largest_capacity": largest,
                     "rungs": rungs, "sizes": n, "grown": total - before, "pool": total, "model": terms["model"],
                     "estimate": terms["estimate"], "over": bool(over)}
            before = total
            rows_.append(entry)
            lines.append(f"[GLM53-POOL] rank {name!r} capture size {entry['size'] if entry['size'] is not None else '?'} "
                         f"(rows {rows}, {len(mine)} graphs, largest capacity so far {largest}): pool {total} B exact "
                         f"(+{entry['grown']} B); model {terms['model']} B (fixed {terms['fixed']} + rows "
                         f"{terms['rows']} [ep {ep} x {largest}] + program {terms['program']} "
                         f"[{terms['program_rows']} rows, {local_experts} experts] + layers {terms['layers']} "
                         f"[{moe_layers}] + rungs {terms['rungs']} [{rungs}] + sizes {terms['sizes']} [{n}]) + "
                         f"residual {terms['residual']} "
                         f"= estimate {terms['estimate']} B; measured - model {total - terms['model']:+d} B"
                         + (" -- EXCEEDS THE ESTIMATE" if over else ""))
            if over:
                failures.append(f"{POOL_OVER}: pool {name!r} after capture size {entry['size']} (rows {rows}): "
                                f"{total} B measured > {terms['estimate']} B estimated")
        ranks[name] = rows_
    ok = not failures
    lines.append(f"[GLM53-POOL] verdict: {'PASS' if ok else 'FAIL'} (exact per rank against the model + residual)"
                 + ("" if ok else ": " + "; ".join(failures)))
    return {"ok": ok, "failures": failures, "lines": lines, "ranks": ranks}


def exchange_graph_estimate(geom, dep) -> dict:
    """Graph-pool memory of ONE engine rank under ``dep`` (full decode graphs, EP > 1; every exchange
    graph of the rank -- MoE layer x capture size x capacity of ``ep.capacity_ladder(home_rows, top_k, ep)``
    -- is captured into ONE pool, ``graphs.SharedPool``).

    * ``pool``: the shared exchange pool by ``EXCHANGE_POOL_MODEL`` (fitted to exact measurements of
      the pool; ``pool_terms`` has every term, the model and its residual; ``pool`` = model + residual).
    * ``steps``: the step chains' pool (vLLM's one pool over the capture sizes).
    * ``unpooled``: what the same graphs took with a private pool each (the measured 40.8 GiB per MoE layer and
      rank at 512 seats).

    Not in ``pool``: the graphs' own device-side objects (driver memory, not the allocator's). The capture sizes
    are taken largest first (the model's capture order)."""
    from isoexec.ops.moe.glm_checkpoint_sm100.ep import capacity_ladder

    ep, tp, k = dep.engine.ep, dep.engine.tp, geom.num_experts_per_tok
    sizes = capture_sizes(dep.max_num_seqs)
    # Each DP replica supplies its own tokens. Only its TP ranks divide those rows.
    # Captures without forward-context DP metadata use the scheduler's full bound.
    token_bounds = ([max(size, dep.max_num_batched_tokens) for size in sizes]
                    if dep.engine.dp > 1 and ep > 1 else sizes)
    ladders = [capacity_ladder(-(-bound // tp), k, ep) for bound in token_bounds]
    per_layer = sum(sum(ladder) for ladder in ladders) * EXCHANGE_GRAPH_BYTES_PER_ROW
    layers = sum(kind == "sparse" for kind in geom.mlp_layers)
    largest = max(ladder[-1] for ladder in ladders)
    graphs_per_layer = sum(len(ladder) for ladder in ladders)
    # the largest graph: the full capacity of the largest capture size, on a rank holding the most experts (the
    # FP8 kernel's contiguous ownership map) and the shared one
    home = -(-max(token_bounds) // tp)
    local = max(hi - lo for lo, hi in gcfg.expert_ownership(geom.n_routed_experts, ep)) + 1
    terms = exchange_pool_terms(ep, largest, home, local, layers, graphs_per_layer, len(sizes)) if layers else {"estimate": 0}
    pool = terms["estimate"]
    steps = STEP_POOL_FIXED + STEP_POOL_BYTES_PER_SEAT_AND_MOE_LAYER * dep.max_num_seqs * layers
    return {"sizes": len(sizes), "graphs_per_layer": graphs_per_layer, "graphs": graphs_per_layer * layers,
            "per_layer": per_layer, "moe_layers": layers, "unpooled": per_layer * layers,
            "largest_capacity": largest, "pool": pool, "pool_terms": terms, "steps": steps, "total": pool + steps}


def check_engine_graphs(rep, geom, dep, weights: int = 0, card_bytes: int | None = None) -> int:
    """an engine with EP > 1 and full decode graphs captures every exchange graph of a rank into ONE
    pool; the check PASSES when that pool and the step chains' pool fit one card beside the rank's weights
    (``weights``: bytes, ``weight_bytes`` of the engine rank's inventory) and is ``ENGINE_EP_GRAPHS_MEMORY``
    otherwise (the estimate is printed either way, with what private pools would have taken). EP 1 under TP
    captures no exchange graph. The trainer captures no graph: its EP degree is not read here. Returns the
    graph-pool bytes of the rank."""
    e = dep.engine
    if not dep.cuda_graphs:
        rep.ok("ENGINE_EP_GRAPHS", f"engine ep {e.ep}, cuda_graphs false: no captured graph (trainer ep "
                                   f"{dep.trainer.ep} captures none)")
        return 0
    if not geom.checkpoint_fp8:
        rep.ok("ENGINE_EP_GRAPHS", f"engine ep {e.ep}: the BF16 engine selects its expert provider after checking "
                                   "device capability and group placement. Check the loaded worker provider and "
                                   "measure graph and workspace memory at engine initialization")
        return 0
    est = exchange_graph_estimate(geom, dep)
    if e.ep == 1:
        rep.ok("ENGINE_EP_GRAPHS", f"engine ep 1, cuda_graphs true: no captured EP exchange graph; step chains "
                                   f"{est['steps'] / 2**30:.2f} GiB (trainer ep {dep.trainer.ep} captures none)")
        return est["steps"]
    card = CARD_BYTES if card_bytes is None else card_bytes
    line = (f"engine ep {e.ep} with full decode graphs at {dep.max_num_seqs} seats: {est['graphs']} exchange graphs "
            f"per rank ({est['graphs_per_layer']} per MoE layer over {est['sizes']} capture sizes, {est['moe_layers']} "
            f"MoE layers) in ONE pool = {est['pool'] / 2**30:.3f} GiB (model {est['pool_terms']['model']} B: the "
            f"largest graph, capacity {est['largest_capacity']} rows x ep {e.ep} exchanged and "
            f"{est['pool_terms']['program_rows']} expert-program rows, + fixed, layer, rung and size terms; + residual "
            f"{est['pool_terms']['residual']} B; private pools would take {est['unpooled'] / 2**30:.1f} GiB) + step chains {est['steps'] / 2**30:.2f} GiB + weights "
            f"{weights / 2**30:.1f} GiB against a card of {card / 2**30:.1f} GiB")
    if est["total"] + weights < 0.9 * card:
        rep.ok("ENGINE_EP_GRAPHS", line + " (fits)")
    else:
        rep.fail("ENGINE_EP_GRAPHS_MEMORY", line + ": refused -- the pooled exchange graphs do not fit beside the "
                 "weights; fewer seats, cuda_graphs false, or (a slice whose experts fit every rank) engine ep 1 "
                 "under TP")
    return est["total"]


def side_layout(dep, side: str, world: int):
    """``(ranks the side's placement needs in one world, its TP groups, its EP groups)`` as lists of world ranks.
    Trainer: every rank of the deployment, TP groups of consecutive ranks, EP groups of ``ep`` consecutive ranks
    (Megatron's order: an EP group is whole TP groups, EP rank = position in the group). Engine: ONE engine's
    ranks (``tp * dp`` cards), with one TP group per replica and one EP group across replicas."""
    place = dep.side(side)
    need = place.tp * place.dp if side == "engine" else dep.ranks
    tp_groups = [list(range(g, g + place.tp)) for g in range(0, min(world, need) - min(world, need) % place.tp, place.tp)]
    ep_groups = [list(range(g, g + place.ep)) for g in range(0, min(world, need), place.ep)] if place.ep > 1 else []
    return need, tp_groups, ep_groups


def check_placement(dep, side, rows):
    """Admit observed world ranks and physical devices before starting NCCL traffic."""
    world = len(rows)
    need, tp_groups, ep_groups = side_layout(dep, side, world)
    host_count = dep.nodes if side == "trainer" else dep.engine_hosts
    occupancy = Counter(r["host"] for r in rows)
    if [r["rank"] for r in rows] != list(range(need)) or len(occupancy) != host_count:
        raise gcfg.GlmConfigError("LAYOUT_RANKS", f"{side} needs {need} ordered ranks on {host_count} hosts, "
                                  f"observed {[r['rank'] for r in rows]} on {dict(occupancy)}")
    expected = need // host_count
    if set(occupancy.values()) != {expected}:
        raise gcfg.GlmConfigError("LAYOUT_HOST_OCCUPANCY", f"{side} needs {expected} ranks per host, got {dict(occupancy)}")
    uuids = Counter(r["gpu_uuid"] for r in rows)
    if any(r["gpu_uuid"] in (None, "", "?", "None") or r["cuda_ordinal"] < 0 for r in rows):
        raise gcfg.GlmConfigError("LAYOUT_GPU_UUID", f"{side} has ranks without an observed CUDA device UUID")
    duplicate = {u: [r["rank"] for r in rows if r["gpu_uuid"] == u] for u, n in uuids.items() if n > 1}
    if duplicate:
        raise gcfg.GlmConfigError("LAYOUT_DUPLICATE_GPU", f"{side} assigns the same physical GPU to ranks {duplicate}")
    for members in tp_groups:
        hosts = {rows[i]["host"] for i in members}
        if len(hosts) > 1:
            raise gcfg.GlmConfigError("LAYOUT_TP_SPANS_HOSTS", f"{side} TP group {members} spans {sorted(hosts)}")
    return tp_groups, ep_groups or [[r] for r in range(world)]


def check_memberships(rows, tp_groups, ep_groups):
    for field, groups in (("tp_members", tp_groups), ("ep_members", ep_groups)):
        for members in groups:
            for rank in members:
                if rows[rank][field] != members:
                    raise gcfg.GlmConfigError("LAYOUT_GROUP_MEMBERS", f"rank {rank} observed {field} "
                                              f"{rows[rank][field]}, expected {members}")


def addressed_echo(group, members, rank, device):
    """4096 bytes per directed pair. Verify both the addressed receive and the return at the sender."""
    import torch
    import torch.distributed as dist

    peers = torch.tensor(members, dtype=torch.int64, device=device)
    positions = torch.arange(510, dtype=torch.int64, device=device)
    def messages(src, dst):
        payload = positions + src[:, None] * 104729 + dst[:, None] * 8191
        return torch.cat((src[:, None], dst[:, None], payload), dim=1).contiguous().view(torch.uint8)
    me = torch.full_like(peers, rank)
    sent, expected = messages(me, peers), messages(peers, me)
    if len(members) == 1:
        return {"received_bad": 0, "returned_bad": 0}
    received, returned = torch.empty_like(sent), torch.empty_like(sent)
    dist.all_to_all_single(received, sent, group=group)
    dist.all_to_all_single(returned, received, group=group)
    return {"received_bad": int((received != expected).any(dim=1).sum().item()),
            "returned_bad": int((returned != sent).any(dim=1).sum().item())}


def echo_receipt(members, rows, results):
    hosts = [rows[r]["host"] for r in members]
    return {"members": members, "hosts": sorted(set(hosts)), "bytes_per_peer": 4096,
            "directed_pairs": len(members) ** 2,
            "cross_host_directed_pairs": sum(a != b for a in hosts for b in hosts),
            "received_bad": sum(results[r]["received_bad"] for r in members),
            "returned_bad": sum(results[r]["returned_bad"] for r in members)}


def check_ranks(rep, dep, digest: str, sides=("engine", "trainer"), receipt_path=None):
    """Audit the process groups created by this torchrun preflight, separately for each requested side."""
    import torch
    import torch.distributed as dist

    from isoexec.ops.collectives import node_local
    from . import parallel

    timeout = timedelta(seconds=dep.rendezvous_timeout_s)
    try:
        if not dist.is_initialized():
            dist.init_process_group("nccl", timeout=timeout)
        world, rank = dist.get_world_size(), dist.get_rank()
        # Gloo metadata can diagnose duplicate physical GPUs before NCCL attempts to open a communicator.
        metadata = dist.new_group(backend="gloo", timeout=timeout)
        def gather(value):
            values = [None] * world
            dist.all_gather_object(values, value, group=metadata)
            return values
        uuid, ordinal = node_local.device_identity()
        rows = gather({"rank": rank, "host": node_local.host_identity(), "gpu_uuid": uuid,
                       "cuda_ordinal": ordinal, "program_digest": digest})
    except Exception as exc:  # noqa: BLE001
        rep.fail("NCCL_RENDEZVOUS", f"world and metadata groups within {dep.rendezvous_timeout_s} s: {exc}")
        return
    if len({r["program_digest"] for r in rows}) != 1:
        rep.fail("IDENTITY_RANKS", f"program identity differs across ranks: {[r['program_digest'] for r in rows]}")
        return
    if rank == 0:
        rep.ok("IDENTITY_RANKS", f"{world} ranks agree on {digest}")
    backend = str(dist.get_backend())
    device = "cuda" if backend == "nccl" else "cpu"
    world_members = list(range(world))
    groups = {tuple(world_members): dist.group.WORLD}
    receipts = {}
    world_echo = None
    for side in sides:
        receipt = {"source": "torchrun_preflight", "deployment": dep.name, "side": side, "world_size": world,
                   "program_digest": digest, "backend": backend, "ranks": rows}
        receipts[side] = receipt
        try:
            tp_groups, ep_groups = check_placement(dep, side, rows)
            for members in tp_groups + ep_groups:
                key = tuple(members)
                if len(members) > 1 and key not in groups:
                    groups[key] = dist.new_group(members, backend=backend, timeout=timeout)
            tp_members = next(g for g in tp_groups if rank in g)
            ep_members = next(g for g in ep_groups if rank in g)
            def observed(members):
                return [rank] if len(members) == 1 else dist.get_process_group_ranks(groups[tuple(members)])
            memberships = gather((observed(tp_members), observed(ep_members)))
            placed = [dict(row, tp_members=t, ep_members=e) for row, (t, e) in zip(rows, memberships)]
            receipt["ranks"] = placed
            check_memberships(placed, tp_groups, ep_groups)
            if rank == 0:
                rep.ok("LAYOUT", f"{side} uses {world} distinct GPU UUIDs on {len(set(r['host'] for r in rows))} hosts")
            if len(tp_members) > 1:
                group = groups[tuple(tp_members)]
                admission = node_local.symmetric_admission(group)
                if rank == tp_members[0]:
                    rep.ok("NODE_LOCAL_TP", f"{side} TP group {tp_members}: {admission}")
                tp = parallel.DistTp(group)
                root = torch.full((4, 8), float(tp.rank + 1), device=device)
                merged, summed, parts = tp.merge(root), tp.sum(root.bfloat16()), tp.gather(root)
                want = float(sum(range(1, tp.size + 1)))
                good = bool((merged == want).all()) and bool((summed.float() == want).all()) and \
                    [int(p[0, 0]) for p in parts] == list(range(1, tp.size + 1))
                checks = gather(good)
                if not all(checks):
                    raise gcfg.GlmConfigError("NCCL_TP_TRANSPORT_BAD", f"{side} TP failure at ranks "
                                              f"{[i for i, ok in enumerate(checks) if not ok]}")
                if rank == 0:
                    rep.ok("NCCL_TP_TRANSPORT", f"{side} gather, merge and sum passed on each of {len(tp_groups)} TP groups")
            # Preserve the whole-world probe, and reuse it only when EP really uses that same process group.
            if world_echo is None:
                results = gather(addressed_echo(dist.group.WORLD, world_members, rank, device))
                world_echo = echo_receipt(world_members, placed, results)
            receipt["world_echo"] = world_echo
            if world_echo["received_bad"] or world_echo["returned_bad"]:
                raise gcfg.GlmConfigError("NCCL_ECHO", str(world_echo))
            if rank == 0:
                rep.ok("NCCL_ECHO", f"{world ** 2} addressed and returned world messages")
            if ep_groups == [world_members]:
                echoes = [world_echo]
            elif len(ep_members) == 1:
                echoes = []
            else:
                results = gather(addressed_echo(groups[tuple(ep_members)], ep_members, rank, device))
                echoes = [echo_receipt(members, placed, results) for members in ep_groups]
            receipt["ep_echo_groups"] = echoes
            if len(ep_members) > 1:
                admission = node_local.symmetric_admission(groups[tuple(ep_members)])
                admissions = gather({"admitted": admission.symmetric, "reason": admission.reason})
                for echo in echoes:
                    echo["symmetric_memory"] = admissions[echo["members"][0]]
                if rank == 0:
                    rep.ok("NODE_LOCAL_EP", f"{side} EP symmetric-memory decisions: "
                           f"{[e['symmetric_memory']['reason'] for e in echoes]}")
            if any(e["received_bad"] or e["returned_bad"] for e in echoes):
                raise gcfg.GlmConfigError("NCCL_EP_ECHO", f"{side} failed an addressed EP echo: {echoes}")
            if rank == 0:
                rep.ok("NCCL_EP_ECHO", f"{side}: {len(echoes)} communicating EP groups, "
                       f"{sum(e['cross_host_directed_pairs'] for e in echoes)} cross-host directed pairs")
            receipt["passed"] = True
        except (gcfg.GlmConfigError, RuntimeError) as exc:
            code = exc.code if isinstance(exc, gcfg.GlmConfigError) else "NCCL_GROUP"
            rep.fail(code, str(exc))
            receipt.update(passed=False, error=code, detail=str(exc))
        if rank == 0:
            print("[GLM53-RANK-MAP] " + json.dumps(receipt, sort_keys=True), flush=True)
    if receipt_path is not None and rank == 0:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = receipt_path.with_name(f".{receipt_path.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(receipts, indent=2) + "\n")
        temporary.replace(receipt_path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="glm5_3_flash.preflight")
    ap.add_argument("--deployment", required=True, type=Path)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--prebuilt", type=Path, default=Path(os.environ["ISOEXEC_PREBUILT_DIR"]) if os.environ.get("ISOEXEC_PREBUILT_DIR") else None)
    ap.add_argument("--expect-identity", default=None, help="the other role's digest (trainer vs engine)")
    ap.add_argument("--max-cached-tokens", type=int, default=1 << 20, help="tokens of KV cache planned per GPU")
    ap.add_argument("--ranks", action="store_true", help="collective checks (one process per rank)")
    ap.add_argument("--rank-receipt", type=Path, help="write rank-zero JSON topology and echo results with --ranks")
    ap.add_argument("--side", choices=("engine", "trainer", "both"), default="both",
                    help="whose placement this process checks (the declaration has one per side)")
    ap.add_argument("--skip", default="", help="comma-separated: prebuilt, memory")
    ap.add_argument("--only", action="store_true", help="refuse unless this process forbids compilation "
                    "(ISOEXEC_PREBUILT_ONLY=1 with ISOEXEC_PREBUILT_DIR = --prebuilt)")
    args = ap.parse_args(argv)
    if args.rank_receipt is not None and not args.ranks:
        ap.error("--rank-receipt requires --ranks")
    if args.ranks:
        import torch
        if torch.cuda.is_available():
            # Set the process GPU before any single-rank memory or prebuilt probe.
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)) % torch.cuda.device_count())
    rank = int(os.environ.get("RANK", 0))
    rep = Report(rank)
    skip = set(filter(None, args.skip.split(",")))
    try:
        dep = gcfg.Deployment.load(args.deployment)
        sides = ("engine", "trainer") if args.side == "both" else (args.side,)
    except (OSError, TypeError, ValueError) as exc:
        rep.fail("DEPLOYMENT_UNREADABLE", f"{args.deployment}: {exc}")
        print("PREFLIGHT FAILED DEPLOYMENT_UNREADABLE")
        return 2
    held = {}
    for side in sides:
        geom, held[side] = check_checkpoint(rep, args.checkpoint, dep, rank, side)
        if geom is None:
            break
    digest = "-"
    graph_bytes = 0
    if geom is not None:
        try:
            gcfg.admit(geom, dep)
            e, t = dep.engine, dep.trainer
            rep.ok("DEPLOYMENT", f"{dep.name}: {dep.nodes} x {dep.gpus_per_node} GPUs; engine {e.count} x (tp {e.tp}, "
                                 f"ep {e.ep}, dp {e.dp}), {e.per_node} per node; trainer tp {t.tp}, ep {t.ep}, etp "
                                 f"{t.etp}, dp {t.dp}, sp {t.sequence_parallel}; shared part {dep.shared()}")
        except gcfg.GlmConfigError as exc:
            rep.fail(exc.code, str(exc))
        # one digest for both sides: it is a function of the shared part (and the model) only
        digest = gcfg.layer_identity(geom, dep, range(len(geom.layers)))
        if args.expect_identity and args.expect_identity != digest:
            rep.fail("IDENTITY_MISMATCH", f"this process {digest}, the other {args.expect_identity}")
        else:
            rep.ok("IDENTITY", f"{digest} (shared part; the engine's and the trainer's of this declaration)")
    if geom is not None and "engine" in sides:
        card = None
        if "memory" not in skip:
            import torch

            if torch.cuda.is_available():
                card = torch.cuda.mem_get_info()[1]
        engine_weights = weight_bytes(rep.inventories["engine"], "engine", dep.projection) if "engine" in rep.inventories else {"total": 0}
        graph_bytes = check_engine_graphs(rep, geom, dep, engine_weights["total"], card)
    if "prebuilt" not in skip:
        if args.only:
            from isoexec.ops import prebuilt_env

            same = args.prebuilt is not None and os.environ.get(prebuilt_env.ENV_DIR) and \
                Path(os.environ[prebuilt_env.ENV_DIR]).resolve() == args.prebuilt.resolve()
            if prebuilt_env.prebuilt_only() and same:
                rep.ok("PREBUILT_ONLY", f"compilation is forbidden in this process; the store is {args.prebuilt}")
            else:
                rep.fail("PREBUILT_NOT_ONLY", f"{prebuilt_env.ENV_ONLY}=1 and {prebuilt_env.ENV_DIR}={args.prebuilt} "
                                              f"must be set before the process starts")
        check_prebuilt(rep, args.prebuilt, jit_required=dep.projection == "fp8_checkpoint", dep=dep, geom=geom)
    if geom is not None and "memory" not in skip:
        for side in sides:
            if side in rep.inventories:
                check_memory(rep, geom, dep, rep.inventories[side], args.max_cached_tokens, side,
                             graphs=graph_bytes if side == "engine" else 0)
    if args.ranks and geom is not None:
        check_ranks(rep, dep, digest, sides, args.rank_receipt)
    if rep.failed:
        print(f"PREFLIGHT FAILED {' '.join(rep.failed)}", flush=True)
        return 1
    print(f"PREFLIGHT OK {digest}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
