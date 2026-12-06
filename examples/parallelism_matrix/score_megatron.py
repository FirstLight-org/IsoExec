#!/usr/bin/env python3
"""Score saved inference outputs with Megatron and save the trainer's full logprob rows.

Launched with torchrun (one process per GPU, every node). The model loads once; then each input
case directory (``tokens.json`` from an inference case) is scored in order and written to
``<out>/<input-name>/{tokens.json,rows/}``. No backward and no optimizer step run.

The packed input is ``prompt_ids + output_ids[:-1]`` (one sequence, ``qkv_format="thd"``). Row p
is the distribution at packed position ``prompt_len - 1 + p``, which predicts ``output_ids[p]``.
Under SP the pack is padded to a multiple of TP (with CP, to a multiple of 2 x CP x TP). Enabled keeps
the logical length in ``cu_seqlens_q`` and the padded length in ``cu_seqlens_q_padded``; Native passes
the padded length in both, as SkyRL's stock packing does, so the pad is the tail of the sequence.

Every DP rank (explicit or implied by EP with ETP=1) scores the same sequence, because expert
all-to-all needs every rank. DP rank 0 writes the rows; every other DP rank reports a SHA256 of
its rows so the receipt shows whether the replicas agree.

Enabled: IsoExec trainer kernels plus ``isoexec.runtimes.megatron.factory.build_model``; full rows
from ``compute_full_logprobs_for_check_shard`` per TP vocabulary shard, as SkyRL's full-distribution
check does (isoexec/integrations/skyrl/scoring.py). Native: Megatron-Bridge provider and stock
``torch.log_softmax`` on gathered FP32 logits; IsoExec must not be imported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import traceback
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cases
from receipt import GpuMemorySampler, Receipt, classify
from rowstore import RowWriter

MODEL_PACKAGE = "isoexec.models.qwen3_5_moe"
CHUNK = 64  # positions gathered to rank 0 at a time: 64 x 248,320 x 4 B = 64 MB


def init_distributed(p: cases.Parallel):
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state, tensor_parallel

    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", timeout=timedelta(minutes=30))  # covers checkpoint-load skew between ranks
    etp = 1 if p.ep > 1 else p.tp
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=p.tp, pipeline_model_parallel_size=p.pp, context_parallel_size=p.cp,
        expert_model_parallel_size=p.ep, expert_tensor_parallel_size=etp,
        distributed_timeout_minutes=30)
    tensor_parallel.model_parallel_cuda_manual_seed(0)
    return parallel_state


CP_CALLS = {"all_gather": 0, "p2p": 0, "a2a": 0, "gdn_all_gather": 0}


def install_cp_observer() -> None:
    """Count the trainer CP transports that actually execute (evidence only; values unchanged)."""
    from isoexec.ops.collectives import cp_attention

    if getattr(cp_attention, "_pm_observed", False):
        return

    def counted(name, operation):
        def wrapped(*args, **kwargs):
            CP_CALLS[name] += 1
            return operation(*args, **kwargs)
        return wrapped

    gather_factory = cp_attention.make_cp_gather
    cp_attention.make_cp_gather = lambda *a, **k: counted("all_gather", gather_factory(*a, **k))
    cp_attention.ring_gather = counted("p2p", cp_attention.ring_gather)
    cp_attention.scatter_heads = counted("a2a", cp_attention.scatter_heads)
    # GDN restores the global sequence through cp_gather, imported by name into the binding.
    from isoexec.runtimes.megatron import _binding

    gdn_factory = _binding.make_cp_gather
    _binding.make_cp_gather = lambda *a, **k: counted("gdn_all_gather", gdn_factory(*a, **k))
    cp_attention._pm_observed = True


def build_enabled(case: cases.Case, model_path: str, max_tokens: int):
    from megatron.core.process_groups_config import ProcessGroupCollection

    from isoexec.compiler.source import ModelSource
    from isoexec.runtimes.megatron.factory import build_model
    from isoexec.runtimes.trainer_installs import apply_trainer_env, install_trainer_kernels

    p = case.parallel
    source = ModelSource(MODEL_PACKAGE)
    raw_config = json.loads((Path(model_path) / "config.json").read_text())
    # Same trainer setup as the PR's CP qualification (ordered softmax, deterministic backward).
    apply_trainer_env(model_path)
    installs = install_trainer_kernels(model_path, source=source, raw_config=raw_config,
                                       deterministic_attention_backward=True, ordered_softmax=True)
    if case.nodes > 1:
        # pik's symmetric-memory P2P transport checks only the group size (pik/allreduce.py
        # p2p_available). In megatron-enabled-tp8-sp.b01 the TP group spanned two nodes and the run
        # deadlocked: six ranks blocked in the symmetric-memory rendezvous while two fell back to NCCL. As
        # infer_vllm.py does for two-node engines, move the same fixed tree's bytes over NCCL.
        # Selected after the installs, as the SkyRL trainer integration does.
        from isoexec.ops.collectives.pik_tp_invariant import select_engine_transport

        os.environ["ISOEXEC_PIK_P2P"] = "0"
        installs["pik_transport_intent"] = select_engine_transport("TRAINER")
    install_cp_observer()
    model = build_model(
        source, raw_config, checkpoint_path=model_path, training=False,
        max_tokens=max_tokens, pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        transformer_config_kwargs={
            "tensor_model_parallel_size": p.tp, "pipeline_model_parallel_size": p.pp,
            "context_parallel_size": p.cp, "expert_model_parallel_size": p.ep,
            "expert_tensor_parallel_size": 1 if p.ep > 1 else p.tp, "sequence_parallel": p.sp,
            "deterministic_mode": True, "recompute_granularity": None, "recompute_method": None,
            "recompute_num_layers": None,
        },
        # Always bind the ordered-softmax core, including CP=1, so trainer attention arithmetic is
        # the same at every CP size (isoexec/runtimes/megatron/_binding.py). Degree 1 adds no comm.
        cp_comm_type=cases.CP_COMM_TYPE,
    )
    model.eval()
    return model, {k: repr(v) for k, v in installs.items()}


def cpu_tensor_attributes(model) -> dict[str, int]:
    """Count tensors held as plain module attributes that are not on a GPU (recorded, not enforced).

    ``Module.cuda()`` moves registered parameters and buffers only. Transformer Engine keeps a
    zero-size bias placeholder for each bias-free GEMM as a plain attribute on the construction device.
    """
    import torch

    found: dict[str, int] = {}
    for module in model.modules():
        for name, value in vars(module).items():
            if isinstance(value, torch.Tensor) and not value.is_cuda:
                key = f"{type(module).__qualname__}.{'<empty>' if value.numel() == 0 else name}"
                found[key] = found.get(key, 0) + 1
    return found


def build_native(case: cases.Case, model_path: str):
    if any(m == "isoexec" or m.startswith("isoexec.") for m in sys.modules):
        raise RuntimeError("isoexec is imported in a Native process")
    import resource

    import torch
    from megatron.bridge import AutoBridge

    p = case.parallel
    provider = AutoBridge.from_hf_pretrained(model_path).to_megatron_provider(load_weights=True)
    provider.tensor_model_parallel_size = p.tp
    provider.pipeline_model_parallel_size = p.pp
    provider.context_parallel_size = p.cp
    provider.expert_model_parallel_size = p.ep
    provider.expert_tensor_parallel_size = 1 if p.ep > 1 else p.tp
    provider.sequence_parallel = p.sp
    provider.cuda_graph_impl = "none"
    provider.mtp_num_layers = 0  # Enabled ignores MTP; skip its extra head in Native scoring
    # Bridge defaults wgrad fusion to True whenever Transformer Engine imports, but the non-TE output
    # layer (ColumnParallelLinear) then requires APEX's fused_weight_gradient_mlp_cuda, which this
    # runtime lacks. The flag only changes backward weight-gradient accumulation, scoring is
    # forward-only, and SkyRL's DEFAULT_TRANSFORMER_CONFIG_KWARGS (skyrl/train/config/config.py) and
    # the Enabled factory (isoexec/runtimes/megatron/factory.py) both set False.
    provider.gradient_accumulation_fusion = False
    provider.finalize()
    # One GPU cannot hold the stock GPU-side build. Bridge's Qwen3VLGPTModel constructs the decoder
    # twice: GPTModel.__init__ builds a TransformerBlock, then Qwen3VLGPTModel.__init__ replaces it with
    # a Qwen3VLTransformerBlock while the first is still referenced. Consistent with that, the TP2+SP
    # and TP8+SP runs peaked at about 129 GiB summed over ranks for a 67 GiB bf16 checkpoint, and
    # megatron-native-base.a14 ran out of memory (94.2 GiB allocated of 95.1 GiB) while constructing
    # layers. On one GPU, build and load on the CPU with the stock use_cpu_initialization option (the
    # path Megatron-Bridge's own checkpoint conversion uses), then move the finished model to the GPU:
    # get_model skips its .cuda() move in that mode. None keeps the provider's setting for every
    # multi-GPU case.
    cpu_init = case.gpus == 1
    # Pin the precision as SkyRL's MegatronWorker.make_megatron_module does
    # (provide_distributed_model(..., bf16=cfg.bf16), default True) instead of inheriting it from the
    # checkpoint's config metadata.
    model = provider.provide_distributed_model(wrap_with_ddp=False, bf16=True,
                                               use_cpu_initialization=True if cpu_init else None)[0]
    if cpu_init:
        model.cuda(torch.cuda.current_device())
        off_gpu = [n for n, t in (*model.named_parameters(), *model.named_buffers()) if not t.is_cuda]
        if off_gpu:
            raise RuntimeError(f"CPU-initialized Native model kept {len(off_gpu)} tensors off the GPU: {off_gpu[:8]}")
    model.eval()
    return model, {"params_dtype": str(provider.params_dtype), "bf16": bool(provider.bf16),
                   "gradient_accumulation_fusion": bool(provider.gradient_accumulation_fusion),
                   "use_cpu_initialization": bool(provider.use_cpu_initialization),
                   "model_type": type(model).__qualname__,
                   "parameter_dtypes": sorted({str(param.dtype) for param in model.parameters()}),
                   "cpu_tensor_attributes": cpu_tensor_attributes(model),
                   # Memory after the build (diagnostics only). ru_maxrss is KiB on Linux and counts
                   # resident file-backed pages too (for example memory-mapped checkpoint shards).
                   "gpu_allocated_gib_after_build": torch.cuda.memory_allocated() / 2**30,
                   "gpu_peak_gib_after_build": torch.cuda.max_memory_allocated() / 2**30,
                   "host_peak_rss_gib_after_build": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}


def packed_inputs(prompt_ids: list[int], output_ids: list[int], tp: int, sp: bool, cp: int = 1,
                  *, pad_in_sequence: bool = False):
    import torch
    from megatron.core.packed_seq_params import PackedSeqParams

    if not prompt_ids or not output_ids:
        raise ValueError("scoring requires nonempty prompt_ids and output_ids")
    if any(type(t) is not int or not 0 <= t < cases.MODEL_VOCAB
           for t in prompt_ids + output_ids):
        raise ValueError("token IDs must be integers in the model vocabulary")
    ids = prompt_ids + output_ids[:-1]
    length = len(ids)
    multiple = tp if sp else 1
    if cp > 1:
        # Zigzag CP layout: every packed sequence length is a multiple of 2 x CP (x TP under SP),
        # the alignment the PR's CP qualification uses (isoexec/ops/collectives/cp_layout.py).
        multiple = math.lcm(multiple, 2 * cp * tp)
    padded = -(-length // multiple) * multiple
    tensor = torch.zeros((1, padded), dtype=torch.int64, device="cuda")
    tensor[0, :length] = torch.tensor(ids, dtype=torch.int64)
    # Native follows SkyRL's stock packing (megatron_utils.preprocess_packed_seqs passes the padded
    # offsets as cu_seqlens_q too): the alignment pad is the tail of the one sequence, stock attention
    # computes every packed row, and Bridge's Qwen3VLModel derives no MoE padding mask, so pad tokens
    # are routed. Attention and GDN are causal and routing is per token, so rows before `length` are
    # mathematically independent of the pad (expert GEMM shapes can still change). Enabled keeps the
    # logical length MegatronModel uses.
    cu = torch.tensor([0, padded if pad_in_sequence else length], dtype=torch.int32, device="cuda")
    cu_padded = torch.tensor([0, padded], dtype=torch.int32, device="cuda")
    params = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu,
                             cu_seqlens_q_padded=cu_padded, cu_seqlens_kv_padded=cu_padded,
                             max_seqlen_q=padded, max_seqlen_kv=padded, total_tokens=padded)
    return tensor, params, length, padded


def score_one(model, mode: str, ps, tokens: dict, case: cases.Case, writer: RowWriter | None) -> dict:
    """Forward once, then turn the predicting positions into full rows chunk by chunk."""
    import torch
    import torch.distributed as dist

    p = case.parallel
    ids, params, length, padded = packed_inputs(tokens["prompt_ids"], tokens["output_ids"], p.tp, p.sp, p.cp,
                                                pad_in_sequence=mode != "enabled")
    n = len(tokens["output_ids"])
    start = len(tokens["prompt_ids"]) - 1
    tp_group = ps.get_tensor_model_parallel_group()
    tp_rank, tp_size = ps.get_tensor_model_parallel_rank(), ps.get_tensor_model_parallel_world_size()
    digest = hashlib.sha256()
    def prepare_engagement():
        if mode == "enabled" and type(model).__name__ != "MegatronModel":
            raise RuntimeError(f"Enabled scoring model is {type(model)!r}")
        return [], {}

    records, floor = rank_local(prepare_engagement)
    cp_before = dict(CP_CALLS)
    ep_before = None
    if mode == "enabled":
        from isoexec.ops.moe.expert_parallel import ep_routing_census_state

        ep_before = ep_routing_census_state()
    with torch.no_grad():
        cp_size = ps.get_context_parallel_world_size()
        indices = torch.arange(padded, device=ids.device)
        if mode == "enabled":
            from isoexec.ops.collectives.cp_layout import local_to_global

            if cp_size > 1:
                indices = torch.tensor(local_to_global([0, padded], cp_size, ps.get_context_parallel_rank()),
                                       device=ids.device, dtype=torch.long)
            # MegatronModel takes this rank's tokens and their global packed positions.
            logits = model(ids[:, indices], indices, None, packed_seq_params=params)
        else:
            logits = model(ids, None, None, packed_seq_params=params)
        if logits.ndim != 3 or logits.shape[:2] != (1, padded // cp_size):
            raise RuntimeError(f"unexpected packed logits shape: {tuple(logits.shape)}")
        logits = logits[0].float()
        width = int(logits.shape[1])
        cp_group = lookup = None
        if cp_size > 1:
            cp_group = ps.get_context_parallel_group()
            if mode != "enabled":
                from megatron.bridge.training.utils.packed_seq_utils import (
                    get_packed_seq_cp_partition_indices,
                )

                indices = get_packed_seq_cp_partition_indices(
                    params, total_tokens=padded, cp_size=cp_size,
                    cp_rank=ps.get_context_parallel_rank(), device=logits.device,
                    cp_group=cp_group,
                )
            if indices.numel() != logits.shape[0]:
                raise RuntimeError("CP indices do not cover this rank's logits")
            lookup = torch.full((padded,), -1, device=logits.device, dtype=torch.long)
            lookup[indices] = torch.arange(indices.numel(), device=logits.device)

        for lo in range(0, n, CHUNK):
            hi = min(lo + CHUNK, n)
            if cp_size == 1:
                chunk = logits[start + lo:start + hi].contiguous()
            else:
                positions = torch.arange(start + lo, start + hi, device=logits.device)
                assert lookup is not None
                local_positions = lookup[positions]
                owned = local_positions >= 0
                candidate = logits.new_zeros((hi - lo, width))
                candidate[owned] = logits[local_positions[owned]]
                parts_cp = [torch.empty_like(candidate) for _ in range(cp_size)]
                masks_cp = [torch.empty_like(owned) for _ in range(cp_size)]
                dist.all_gather(parts_cp, candidate, group=cp_group)
                dist.all_gather(masks_cp, owned, group=cp_group)
                if not bool((torch.stack(masks_cp).sum(0) == 1).all()):
                    raise RuntimeError("CP response positions must have exactly one owner")
                chunk = torch.empty_like(candidate)
                for part, mask in zip(parts_cp, masks_cp):
                    chunk[mask] = part[mask]
                chunk = chunk.contiguous()
            if mode == "enabled":
                from isoexec.runtimes.trainer_installs import (
                    compute_full_logprobs_for_check,
                    compute_full_logprobs_for_check_shard,
                )

                if tp_size > 1:
                    local, _ = compute_full_logprobs_for_check_shard(
                        chunk, 1.0, vocab_start_index=tp_rank * width, vocab_end_index=(tp_rank + 1) * width,
                        group=tp_group)
                else:
                    local, _ = compute_full_logprobs_for_check(chunk, 1.0)
                parts = [torch.empty_like(local) for _ in range(tp_size)]
                dist.all_gather(parts, local.contiguous(), group=tp_group)
                rows = torch.cat(parts, dim=1)
            else:
                parts = [torch.empty_like(chunk) for _ in range(tp_size)]
                dist.all_gather(parts, chunk, group=tp_group)
                rows = torch.log_softmax(torch.cat(parts, dim=1)[:, :cases.MODEL_VOCAB], dim=-1)

            def save_chunk(rows=rows, lo=lo):
                # Every check runs inside rank_local so a refusal on one rank stops all ranks together.
                if rows.shape[1] < cases.MODEL_VOCAB:
                    raise RuntimeError(f"gathered rows have {rows.shape[1]} columns < vocab {cases.MODEL_VOCAB}")
                padding = rows[:, cases.MODEL_VOCAB:]
                if padding.numel() and bool(torch.isfinite(padding).any()):
                    raise RuntimeError("vocabulary padding columns carry finite logprobs")
                valid = rows[:, :cases.MODEL_VOCAB]
                if valid.shape != (min(CHUNK, n - lo), cases.MODEL_VOCAB) or not bool(torch.isfinite(valid).all()):
                    raise RuntimeError("incomplete or nonfinite full logprob rows")
                host = valid.contiguous().cpu().numpy().astype(np.float32, copy=False)
                digest.update(host.tobytes())
                if writer is not None:
                    writer.append(host)

            rank_local(save_chunk)
    torch.cuda.synchronize()
    def read_engagement():
        if mode == "enabled":
            calls = {k: CP_CALLS[k] - cp_before[k] for k in CP_CALLS}
            if cp_size > 1 and calls[cases.CP_COMM_TYPE] <= 0:
                raise RuntimeError(f"trainer CP transport {cases.CP_COMM_TYPE} did not execute: {calls}")
            from isoexec.ops.moe.expert_parallel import ep_routing_census_state

            assert ep_before is not None
            ep = case.parallel.ep
            now = ep_routing_census_state()
            ep_calls = now["calls"] - ep_before["calls"]
            sent = [a - b for a, b in zip(now["routes_sent"], ep_before["routes_sent"] or [0] * ep)]
            received = [a - b for a, b in zip(now["routes_received"], ep_before["routes_received"] or [0] * ep)]
            ep_rank = ps.get_expert_model_parallel_rank() if ep > 1 else 0
            # Dispatch must have moved routes to and from other EP ranks, not merely run.
            if ep > 1 and (ep_calls <= 0 or len(sent) != ep or len(received) != ep
                           or sum(sent) - sent[ep_rank] <= 0 or sum(received) - received[ep_rank] <= 0):
                raise RuntimeError(f"trainer expert parallelism moved no routes across ranks: "
                                   f"{ep_calls=} {sent=} {received=} {ep_rank=}")
            return {"model_type": f"{type(model).__module__}.{type(model).__qualname__}",
                    "cp_transport_calls": calls, "cp_comm_type": getattr(model, "cp_comm_type", None),
                    "ep_dispatch_calls": ep_calls, "ep_routes_sent": sent, "ep_routes_received": received,
                    "ep_rank": ep_rank}
        if any(m == "isoexec" or m.startswith("isoexec.") for m in sys.modules):
            raise RuntimeError("isoexec is imported in a Native process")
        return {}

    engagement = rank_local(read_engagement)
    return {"engagement": engagement, "packed_len": length, "padded_len": padded, "logit_width_per_rank": width,
            "rows_sha256": digest.hexdigest(), "rows": n}


def rank_local(action) -> Any:
    """Agree on CPU work before any rank enters the next CUDA collective."""
    import torch.distributed as dist

    result, cause, failure = None, None, None
    try:
        result = action()
    except BaseException as error:  # noqa: BLE001 -- reported to every rank, then re-raised below
        cause = error
        failure = {"rank": dist.get_rank(), "failure_class": classify(error),
                   "error": repr(error), "traceback": traceback.format_exc()}
    failures: list[dict | None] = [None] * dist.get_world_size()
    dist.all_gather_object(failures, failure)
    failed = [item for item in failures if item is not None]
    if failed:
        message = json.dumps(failed)
        if any(item["failure_class"] == "oom" for item in failed):
            raise MemoryError(message) from cause
        if any(item["failure_class"] == "timeout" for item in failed):
            raise TimeoutError(message) from cause
        raise RuntimeError(message) from cause
    return result


def require_matching_rows(ps, info: dict, expected_rows: int) -> list[dict]:
    import torch.distributed as dist

    local = {
        "rank": dist.get_rank(), "last_pp": ps.is_pipeline_last_stage(),
        "dp": ps.get_data_parallel_rank(), "cp": ps.get_context_parallel_rank(),
        "tp": ps.get_tensor_model_parallel_rank(), "info": info,
    }
    reports: list[dict | None] = [None] * dist.get_world_size()
    dist.all_gather_object(reports, local)
    peers = [r for r in reports if r is not None and r["last_pp"]]
    expected = {
        (d, c, t)
        for d in range(ps.get_data_parallel_world_size())
        for c in range(ps.get_context_parallel_world_size())
        for t in range(ps.get_tensor_model_parallel_world_size())
    }
    if (len(peers) != len(expected)
            or {(r["dp"], r["cp"], r["tp"]) for r in peers} != expected):
        raise RuntimeError("missing or duplicate scoring ranks")
    if any(r["info"].get("rows") != expected_rows for r in peers):
        raise RuntimeError("a scoring rank has incomplete response rows")
    signatures = {
        (r["info"]["packed_len"], r["info"]["padded_len"],
         r["info"]["rows"], r["info"]["rows_sha256"])
        for r in peers
    }
    if len(signatures) != 1:
        raise RuntimeError(f"scoring ranks disagree: {peers!r}")
    return peers


def run(args) -> int:
    import torch
    import torch.distributed as dist

    case = cases.by_id(args.case)
    if case.phase != "scoring" or case.runtime != "megatron":
        sys.exit(f"{case.case_id} is not a Megatron scoring case")
    if not case.active:
        sys.exit(f"{case.case_id}: {case.runtime} is not in cases.ACTIVE_RUNTIMES")
    if not case.runnable():
        sys.exit(f"{case.case_id} is blocked by unimplemented work: {', '.join(case.missing())}")
    if int(os.environ.get("WORLD_SIZE", "1")) != case.gpus:
        sys.exit(f"WORLD_SIZE={os.environ.get('WORLD_SIZE')} but {case.case_id} needs {case.gpus} GPUs")
    inputs = [Path(i) for i in args.inputs]
    loaded = [json.loads((i / "tokens.json").read_text()) for i in inputs]
    out = Path(args.out)
    rank = int(os.environ.get("RANK", "0"))
    out.mkdir(parents=True, exist_ok=True)
    receipt = Receipt(out / f"receipt-rank{rank}.json", case=case.case_id, mode=case.mode,
                      inputs=[str(i) for i in inputs],
                      case_definition={"parallel": case.parallel.__dict__, "gpus": case.gpus, "nodes": case.nodes})
    try:
        with GpuMemorySampler() as memory:
            with receipt.stage("init"):
                ps = init_distributed(case.parallel)
                groups = {"tp": ps.get_tensor_model_parallel_rank(), "pp": ps.get_pipeline_model_parallel_rank(),
                          "dp": ps.get_data_parallel_rank(), "cp": ps.get_context_parallel_rank(),
                          "ep": ps.get_expert_model_parallel_rank(),
                          "sizes": {"tp": ps.get_tensor_model_parallel_world_size(),
                                    "pp": ps.get_pipeline_model_parallel_world_size(),
                                    "dp": ps.get_data_parallel_world_size(),
                                    "cp": ps.get_context_parallel_world_size(),
                                    "ep": ps.get_expert_model_parallel_world_size()}}
                receipt.update(groups=groups)
            max_tokens = max(len(t["prompt_ids"]) + len(t["output_ids"]) for t in loaded)
            with receipt.stage("build"):
                if case.mode == "enabled":
                    model, installs = build_enabled(case, args.model_path, -(-max_tokens // 128) * 128)
                else:
                    model, installs = build_native(case, args.model_path)
                receipt.update(installs=installs, cuda_graph={"megatron": (
                    "none (MegatronModel refuses cuda_graph_impl != 'none')" if case.mode == "enabled"
                    else "none (build_native sets provider.cuda_graph_impl='none')")})
            last_pp = ps.is_pipeline_last_stage()
            writes = last_pp and groups["dp"] == 0 and groups["tp"] == 0 and groups["cp"] == 0
            results = []
            for source, tokens in zip(inputs, loaded):
                target = out / source.name
                def prepare_writer(target=target):
                    if not writes:
                        return None
                    if (target / "rows").exists():
                        raise FileExistsError(f"{target} already holds rows")
                    target.mkdir(parents=True, exist_ok=True)
                    return RowWriter(target / "rows", cases.MODEL_VOCAB)

                writer = rank_local(prepare_writer)
                with receipt.stage(f"score:{source.name}"):
                    info = score_one(model, case.mode, ps, tokens, case, writer) if last_pp else {}
                replicas = require_matching_rows(ps, info, len(tokens["output_ids"]))

                def publish(writer=writer, source=source, target=target, tokens=tokens):
                    if writer is not None:
                        writer.close(extra={"scored_from": str(source)})
                        (target / "tokens.json").write_text(json.dumps(
                            {k: tokens[k] for k in ("prompt_ids", "output_ids", "text", "stop_reason")}, indent=2,
                            ensure_ascii=False))

                rank_local(publish)
                results.append({"input": str(source), "replicas": replicas, **info})
                dist.barrier()
            receipt.update(results=results, peak_torch_allocated=torch.cuda.max_memory_allocated())
            if case.mode == "enabled" and case.nodes > 1:
                # Which transport the forced-NCCL two-node run actually used (counts per process).
                from isoexec.ops.collectives.pik_tp_invariant import pik_transport_status
                from isoexec.ops.collectives.tp_bytes import seq_gather_transport_counts

                transports = {"pik_transport": pik_transport_status(),
                              "seq_gather_transport": seq_gather_transport_counts()}
                receipt.update(**transports)

                def require_nccl(transports=transports):
                    # The selection is an intent: refuse a two-node run in which any collective used or
                    # tried symmetric-memory P2P. An unreadable status fails too.
                    if any(counts.get(key) != 0 for counts in transports.values()
                           for key in ("p2p_calls", "p2p_fallbacks")):
                        raise RuntimeError(f"two-node Enabled scoring used pik P2P: {transports}")

                rank_local(require_nccl)
        dist.barrier()
        dist.destroy_process_group()
        receipt.finish("ok", peak_gpu_memory_mib=memory.peak)
        return 0
    except BaseException as error:
        receipt.finish("failed", failure_class=classify(error), error=repr(error), traceback=traceback.format_exc())
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("inputs", nargs="+", help="inference case directories to score, in order")
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
