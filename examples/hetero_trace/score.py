#!/usr/bin/env python3
"""Trainer side: score a trace bundle with a teacher-forced Megatron forward and compare the selected-token
logprobs with the engine's, bit for bit.

Starts as a CPU launcher that reads the bundle (every sha256 verified), refuses a different model
(``bundle.require_same_model``), sets the engine's function flags for this run and refuses a non-twin
op-class record (``isoexec.ops._op_class.require_same_record``) and a side that is not the visible GPU's;
``--check-only`` stops there. It then becomes ``torchrun.py --standalone --nproc-per-node <tp>`` of this file
(one process per GPU, no RL framework, no Ray), as the parallelism-matrix harness's ``score_megatron.py``
runs. No backward and no optimizer step run; the model is built in eval mode.

- **Enabled** (``ISOEXEC_OP_CLASS`` set in the shell to this host's side): IsoExec's trainer process
  installs and ``isoexec.runtimes.megatron.factory.build_model`` (``MegatronModel``). Each rank checks the
  twin record again against its live device. The selected-token logprob is the model's own LM head
  ``log_probs`` (``logprobs.log_softmax``, the op SkyRL's and verl's trainers score rollouts with) at
  temperature 1.0; ``--producer full`` instead takes column ``token`` of the full-row check producer
  (``compute_full_logprobs_for_check[_shard]``), the rows ``score_megatron.py`` compared. Writes
  ``report.json``, ``timing.json`` and ``trainer_logprobs.npy`` (the bundle's ``logprobs.npy`` layout).
- **Native**: stock Megatron-Core ``GPTModel`` from Megatron-Bridge (``native_bridge.py``), IsoExec
  unimportable, the same packs forwarded, nothing compared. Writes ``timing.json`` only: the "trainer vs
  native" number.

Batching: sequences are packed in bundle order into one THD stream per forward, as SkyRL's
``preprocess_packed_seqs`` packs a micro-batch: sequence ``i`` contributes ``prompt + generated[:-1]``, is
padded with zero ids to a multiple of the alignment (TP under SP, else 1), and all four ``cu_seqlens`` are
the padded boundaries. A pack is closed when the next sequence would exceed ``--pack-tokens``. Generated
token ``j`` of a sequence is predicted by its row ``prompt_len - 1 + j``. Every pass forwards every pack;
``--passes 2`` (default) makes the last pass a warm one, and all passes must produce the same bits.

    score.py --mode enabled --model CKPT --bundle BUNDLE --out DIR [--tp 1] [--sp] [--pack-tokens 4096]
    score.py --mode native  --model CKPT --bundle BUNDLE --out DIR   (same layout arguments)
    score.py ... --check-only      CPU: verify the bundle, the model and the twin record; start nothing

Exit status: 0 pass, 1 mismatch (or ranks / passes disagreeing), 2 refused, by the launcher or by a rank
(``torchrun.py``). A crash also exits 1, with a traceback and no ``report.json``.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import statistics
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bundle  # noqa: E402
import compare as compare_mod  # noqa: E402
import isolation  # noqa: E402

CHUNK = 512  # rows per logprob call: 512 x 248,320 x 4 B = 0.5 GB of fp32 rows
LAYOUT = ("THD: sequences packed in bundle order into one [1, T] stream per forward (prompt + generated[:-1] each), "
          "every sequence padded with zero ids to a multiple of `align`, all four cu_seqlens the padded boundaries "
          "(SkyRL's preprocess_packed_seqs); a pack closes when the next sequence would exceed `pack_tokens`")


# ------------------------------------------------------------------------------ pure helpers (CPU) ----

def alignment(tp: int, sp: bool) -> int:
    """Multiple every packed sequence is padded to."""
    return tp if sp else 1


@dataclasses.dataclass(frozen=True)
class Pack:
    sequences: tuple[int, ...]   # bundle sequence indices, consecutive
    starts: tuple[int, ...]      # each one's first row of the padded stream
    lengths: tuple[int, ...]     # each one's scored tokens: prompt + generated - 1
    total: int                   # rows of the padded stream


def plan_packs(prompt_lens, generated_lens, *, budget: int, align: int, limit: int | None = None) -> list[Pack]:
    """Greedy packs of consecutive sequences; a sequence longer than ``budget`` is a pack of its own."""
    count = len(prompt_lens) if limit is None else min(limit, len(prompt_lens))
    packs, current, starts, lengths, total = [], [], [], [], 0
    for i in range(count):
        length = int(prompt_lens[i]) + int(generated_lens[i]) - 1
        padded = -(-length // align) * align
        if current and total + padded > budget:
            packs.append(Pack(tuple(current), tuple(starts), tuple(lengths), total))
            current, starts, lengths, total = [], [], [], 0
        current.append(i)
        starts.append(total)
        lengths.append(length)
        total += padded
    if current:
        packs.append(Pack(tuple(current), tuple(starts), tuple(lengths), total))
    return packs


def pack_arrays(pack: Pack, arrays: dict) -> dict:
    """The pack's stream and where its generated tokens sit: ``ids`` [total], ``cu`` [k + 1] padded
    boundaries, and per generated token its predicting ``rows``, its ``targets`` and ``where`` it lives in
    the bundle's flat arrays."""
    po, go = arrays["prompt_offsets.npy"], arrays["generated_offsets.npy"]
    ids = np.zeros(pack.total, dtype=np.int64)
    rows, where = [], []
    for i, start, length in zip(pack.sequences, pack.starts, pack.lengths):
        prompt = arrays["prompt_ids.npy"][po[i]:po[i + 1]]
        generated = arrays["generated_ids.npy"][go[i]:go[i + 1]]
        ids[start:start + length] = np.concatenate([prompt, generated[:-1]])
        rows.append(start + prompt.size - 1 + np.arange(generated.size, dtype=np.int64))
        where.append(np.arange(go[i], go[i + 1], dtype=np.int64))
    where = np.concatenate(where)
    return {"ids": ids, "cu": np.asarray([*pack.starts, pack.total], dtype=np.int32), "rows": np.concatenate(rows),
            "targets": arrays["generated_ids.npy"][where].astype(np.int64), "where": where}


def spread(values) -> dict:
    values = list(values)
    return {"min": min(values), "median": statistics.median(values), "max": max(values)}


def batching(packs: list[Pack], budget: int, align: int) -> dict:
    return {"layout": LAYOUT, "pack_tokens": budget, "align": align, "packs": len(packs),
            "sequences": sum(len(p.sequences) for p in packs), "sequences_per_pack": spread(len(p.sequences) for p in packs),
            "rows_per_pack": spread(p.total for p in packs), "forward_tokens": sum(sum(p.lengths) for p in packs),
            "forward_rows_with_padding": sum(p.total for p in packs)}


def timing_summary(packs: list[Pack], reports: list[dict]) -> dict:
    """Per pass, a pack's forward time is the slowest rank's (device-synchronised on both sides)."""
    tokens = sum(sum(p.lengths) for p in packs)
    passes = []
    for index in range(len(reports[0]["forward_s"])):
        forward = [max(r["forward_s"][index][k] for r in reports) for k in range(len(packs))]
        score = [max(r["score_s"][index][k] for r in reports) for k in range(len(packs))] if reports[0]["score_s"] else []
        passes.append({"forward_s_total": sum(forward), "forward_s_first_pack": forward[0],
                       "forward_tokens_per_s": tokens / sum(forward), "forward_s_per_pack": forward,
                       "logprob_s_total": sum(score) if score else None})
    return {"forward_tokens": tokens, "passes": passes, "warm": passes[-1] if len(passes) > 1 else None}


def require_twin(mine: dict | None, theirs: dict | None) -> None:
    """``require_same_record`` between this trainer and the bundle's engine, as a ``BundleRefusal``."""
    from isoexec.ops import _op_class

    try:
        _op_class.require_same_record(mine, theirs, who="the bundle's engine", here="this trainer")
    except _op_class.OpClassRefusal as error:
        raise bundle.BundleRefusal(str(error)) from error


def visible_arch() -> str | None:
    """The arch of the GPU this shell's ``CUDA_VISIBLE_DEVICES`` shows, read without creating a CUDA context;
    None when no GPU is visible."""
    from isoexec.core import arch

    found = arch.detect_arch()
    return found if arch.is_accelerator_arch(found) else None


def require_side_of(arch: str) -> None:
    """Refuse an ``ISOEXEC_OP_CLASS`` that names the other generation's side for a device of ``arch``."""
    from isoexec.core import op_class_env

    try:
        op_class_env.class_for_arch(arch)
    except op_class_env.OpClassError as error:
        raise bundle.BundleRefusal(f"op_class.device: {error}") from error


# ------------------------------------------------------------------------------------ distributed -----

def init_distributed(tp: int):
    import torch.distributed as dist
    from megatron.core import parallel_state, tensor_parallel

    dist.init_process_group("nccl", timeout=timedelta(minutes=30))  # covers checkpoint-load skew between ranks
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=tp, pipeline_model_parallel_size=1, context_parallel_size=1,
        expert_model_parallel_size=1, expert_tensor_parallel_size=tp, distributed_timeout_minutes=30)
    tensor_parallel.model_parallel_cuda_manual_seed(0)
    return parallel_state


def build_enabled(model_path: str, tp: int, sp: bool, max_tokens: int):
    from megatron.core.process_groups_config import ProcessGroupCollection

    from isoexec.integrations.verl.model import source_config  # reads config.json; no verl import
    from isoexec.runtimes.megatron.factory import build_model
    from isoexec.runtimes.trainer_installs import install_trainer_process

    source, raw = source_config(model_path)
    installs = install_trainer_process(model_path, source=source, raw_config=raw,
                                       deterministic_attention_backward=False)
    model = build_model(
        source, raw, checkpoint_path=model_path, training=False, max_tokens=max_tokens,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        transformer_config_kwargs={
            "tensor_model_parallel_size": tp, "pipeline_model_parallel_size": 1, "context_parallel_size": 1,
            "expert_model_parallel_size": 1, "expert_tensor_parallel_size": tp, "sequence_parallel": sp,
            "deterministic_mode": False, "recompute_granularity": None, "recompute_method": None,
            "recompute_num_layers": None,
        },
    )
    model.eval()
    return model, {k: repr(v)[:400] for k, v in installs.items()}


def build_native(model_path: str, tp: int, sp: bool):
    import native_bridge

    isolation.assert_native_clean("trainer rank (before build)")
    provider, info = native_bridge.provider(model_path, tp=tp, sp=sp, load_weights=True)
    chunks = provider.provide_distributed_model(wrap_with_ddp=False)
    if len(chunks) != 1:
        raise RuntimeError(f"expected one model chunk per rank (no virtual PP), got {len(chunks)}")
    model = chunks[0]
    model.eval()
    return model, info


def unwrap(model):
    while hasattr(model, "module"):
        model = model.module
    return model


# --------------------------------------------------------------------------------------- scoring -----

def packed_inputs(pack: Pack, data: dict, device):
    """``(input_ids [1, T], PackedSeqParams)`` of one pack."""
    import torch
    from megatron.core.packed_seq_params import PackedSeqParams

    ids = torch.from_numpy(data["ids"]).to(device).unsqueeze(0)
    cu = torch.from_numpy(data["cu"]).to(device)
    longest = int(np.diff(data["cu"]).max())
    kw = dict(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, cu_seqlens_q_padded=cu, cu_seqlens_kv_padded=cu,
              max_seqlen_q=longest, max_seqlen_kv=longest, total_tokens=pack.total)
    names = {f.name for f in dataclasses.fields(PackedSeqParams)}
    return ids, PackedSeqParams(**{k: v for k, v in kw.items() if k in names})


def head_log_probs(model):
    """``log_probs`` of the LM head registered in the IsoExec stage (what ``IsoExecModelWrapper`` scores with)."""
    from isoexec.nn import LMHead

    head = next((m for m in unwrap(model).graph_module.modules() if isinstance(m, LMHead)), None)
    if head is None:
        raise RuntimeError("the IsoExec stage that produces logits has no registered LMHead")
    return head.log_probs


def selected_logprobs(logits, rows, targets, *, producer: str, log_probs, ps):
    """fp32 ``[n]``: the logprob of ``targets[k]`` in logits row ``rows[k]`` (``logits``: this rank's
    ``[T, V_local]``), at temperature 1.0."""
    import torch
    import torch.distributed as dist

    tp, tp_rank = ps.get_tensor_model_parallel_world_size(), ps.get_tensor_model_parallel_rank()
    group = ps.get_tensor_model_parallel_group()
    parts = []
    for lo in range(0, int(rows.numel()), CHUNK):
        chunk = logits[rows[lo:lo + CHUNK]].float().contiguous()
        target = targets[lo:lo + CHUNK]
        if producer == "head":
            parts.append(log_probs(chunk, target, 1.0))
            continue
        from isoexec.runtimes.trainer_installs import (
            compute_full_logprobs_for_check,
            compute_full_logprobs_for_check_shard,
        )

        if tp == 1:
            full, _ = compute_full_logprobs_for_check(chunk, 1.0)
        else:
            width = int(chunk.shape[1])
            local, _ = compute_full_logprobs_for_check_shard(
                chunk, 1.0, vocab_start_index=tp_rank * width, vocab_end_index=(tp_rank + 1) * width, group=group)
            gathered = [torch.empty_like(local) for _ in range(tp)]
            dist.all_gather(gathered, local.contiguous(), group=group)
            full = torch.cat(gathered, dim=1)
        parts.append(full.gather(1, target.unsqueeze(1)).squeeze(1))
    out = torch.cat(parts)
    if out.dtype != torch.float32 or tuple(out.shape) != (int(rows.numel()),):
        raise RuntimeError(f"selected logprobs are {out.dtype}{tuple(out.shape)}, expected float32[{int(rows.numel())}]")
    return out


def run(args) -> int:
    import torch
    import torch.distributed as dist

    enabled = args.mode == "enabled"
    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    if world != args.tp:
        sys.exit(f"WORLD_SIZE={world} but --tp {args.tp} needs {args.tp} ranks")
    isolation.assert_native_clean("trainer rank (start)")
    manifest, arrays = bundle.read(args.bundle)
    out = Path(args.out)
    align = alignment(args.tp, args.sp)
    packs = plan_packs(np.diff(arrays["prompt_offsets.npy"]), np.diff(arrays["generated_offsets.npy"]),
                       budget=args.pack_tokens, align=align, limit=args.limit)
    scored = int(arrays["generated_offsets.npy"][packs[-1].sequences[-1] + 1])
    if not torch.cuda.is_available():
        raise RuntimeError("no GPU visible to the trainer rank (CUDA_VISIBLE_DEVICES)")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    device = torch.device("cuda", torch.cuda.current_device())
    local: dict = {}
    if enabled:
        import isoenv

        import isoexec
        from isoexec.ops import _dispatch, _op_class

        isolation.assert_tree(isoexec.__file__, f"trainer rank {rank}")
        require_side_of(_dispatch.current_arch())
        # The authoritative check: this rank's live device decides its side.
        local = {"side_record": _op_class.side_record(), "record": _op_class.record(),
                 "function_flags": isoenv.function_flags(os.environ)}
        require_twin(local["record"], manifest["engine"]["op_class_record"])
        bundle.require_same_flags(manifest["engine"]["function_flags"], local["function_flags"])
    ps = init_distributed(args.tp)
    longest = -(-max(p.total for p in packs) // 128) * 128
    start = time.perf_counter()
    if enabled:
        model, build_info = build_enabled(args.model, args.tp, args.sp, longest)
        log_probs = head_log_probs(model) if args.producer == "head" else None
    else:
        model, build_info = build_native(args.model, args.tp, args.sp)
    build_seconds = time.perf_counter() - start

    forward_s, score_s, digests, values = [], [], [], None
    for _ in range(args.passes):
        values = np.full(scored, np.nan, dtype="<f4") if enabled else None
        forward_s.append([])
        score_s.append([])
        for pack in packs:
            data = pack_arrays(pack, arrays)
            ids, params = packed_inputs(pack, data, device)
            dist.barrier()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                logits = model(ids, None, None, packed_seq_params=params)
            torch.cuda.synchronize()
            forward_s[-1].append(time.perf_counter() - t0)
            if logits.ndim != 3 or tuple(logits.shape[:2]) != (1, pack.total):
                raise RuntimeError(f"unexpected packed logits shape {tuple(logits.shape)} for {pack.total} rows")
            if enabled:
                t0 = time.perf_counter()
                with torch.no_grad():
                    got = selected_logprobs(logits[0], torch.from_numpy(data["rows"]).to(device),
                                            torch.from_numpy(data["targets"]).to(device), producer=args.producer,
                                            log_probs=log_probs, ps=ps)
                values[data["where"]] = got.cpu().numpy()
                score_s[-1].append(time.perf_counter() - t0)
            del logits
        if enabled:
            digests.append(hashlib.sha256(values.tobytes()).hexdigest())
    if enabled:
        local["side_record"]["fell_back"] = _op_class.fell_back()  # filled as the build and the forwards resolve ops

    inner = unwrap(model)
    report = {
        "rank": rank, "tp_rank": ps.get_tensor_model_parallel_rank(), "device": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "model_type": f"{type(inner).__module__}.{type(inner).__qualname__}", "training": bool(inner.training),
        "isoexec_module_count": len(isolation.isoexec_modules()), "build_s": build_seconds,
        "forward_s": forward_s, "score_s": score_s if enabled else [], "digests": digests,
        "peak_torch_allocated": torch.cuda.max_memory_allocated(),
    }
    reports: list = [None] * world
    dist.all_gather_object(reports, report)
    dist.barrier()
    dist.destroy_process_group()
    if rank != 0:
        return 0

    out.mkdir(parents=True, exist_ok=True)
    timing = {
        "kind": "trainer", "mode": args.mode, **isolation.host(), "model": Path(args.model).resolve().name,
        "devices": sorted({r["device"] for r in reports}), "tp": args.tp, "sp": args.sp, "passes": args.passes,
        "bundle_manifest_sha256": bundle.manifest_sha256(args.bundle),
        "batching": batching(packs, args.pack_tokens, align), **timing_summary(packs, reports),
        "build_s": max(r["build_s"] for r in reports), "model_type": reports[0]["model_type"],
        "peak_torch_allocated": max(r["peak_torch_allocated"] for r in reports), "build": build_info,
    }
    if any(r["training"] for r in reports):
        raise RuntimeError("a rank's model is in training mode")
    if not enabled:
        if any(r["isoexec_module_count"] for r in reports) or not reports[0]["model_type"].endswith(".GPTModel"):
            raise RuntimeError(f"Native ran {reports[0]['model_type']} with isoexec modules "
                               f"{[r['isoexec_module_count'] for r in reports]}")
        (out / "timing.json").write_text(json.dumps(timing, indent=1, default=str))
        print(json.dumps({"mode": "native", "forward_tokens": timing["forward_tokens"],
                          "passes": [{k: v for k, v in p.items() if k != "forward_s_per_pack"} for p in timing["passes"]]},
                         indent=1), flush=True)
        return 0

    np.save(out / "trainer_logprobs.npy", values, allow_pickle=False)
    comparison = compare_mod.compare(arrays["logprobs.npy"], values, arrays["generated_offsets.npy"],
                                     arrays["generated_ids.npy"])
    ranks_agree = all(r["digests"] == reports[0]["digests"] for r in reports)
    passes_same = len(set(reports[0]["digests"])) == 1
    engine = manifest["engine"]
    identity = isolation.git_identity()
    result = {
        "format": "isoexec-hetero-trace-report", "version": 1,
        "status": comparison["status"] if ranks_agree and passes_same else "error",
        "comparison": comparison, "ranks_agree": ranks_agree, "passes_bitwise_same": passes_same,
        "bundle": {"manifest_sha256": timing["bundle_manifest_sha256"], "host": manifest.get("host"),
                   "side": engine["side"], "devices": engine["devices"], "isoexec": engine["isoexec"],
                   "parallelism": engine["parallelism"], "sampling": manifest["sampling"], "counts": manifest["counts"]},
        "trainer": {
            **isolation.host(), "side": local["side_record"]["side"], "twin_side": local["side_record"]["twin_side"],
            "fell_back": local["side_record"]["fell_back"], "op_class_record": local["record"],
            "function_flags": local["function_flags"], "isoexec": identity,
            "isoexec_tree_same_as_engine": (identity["isoexec_tree"] == engine["isoexec"].get("isoexec_tree")
                                            if identity["isoexec_tree"] else None),
            "devices": timing["devices"], "tp": args.tp, "sp": args.sp, "producer": args.producer,
            "model_type": reports[0]["model_type"], "model": json.loads(os.environ.get("HT_MODEL_CHECK", "null")),
            "trainer_logprobs_sha256": bundle.sha256_file(out / "trainer_logprobs.npy"),
        },
        "batching": timing["batching"], "timing": {k: timing[k] for k in ("forward_tokens", "passes", "warm", "build_s")},
    }
    (out / "timing.json").write_text(json.dumps(timing, indent=1, default=str))
    (out / "report.json").write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps({"status": result["status"], **{k: comparison[k] for k in (
        "sequences_compared", "tokens_compared", "mismatches", "max_abs_diff", "first_mismatches")},
        "ranks_agree": ranks_agree, "passes_bitwise_same": passes_same,
        "forward_s_total": [p["forward_s_total"] for p in timing["passes"]]}, indent=1), flush=True)
    print(f"wrote {out / 'report.json'}", flush=True)
    return 0 if result["status"] in ("pass", "partial_pass") else 1


def launch(args, argv: list[str]) -> int:
    """CPU: verify the bundle against this host, then become the torchrun of this file."""
    manifest, _ = bundle.read(args.bundle)
    mine = bundle.model_identity(args.model)
    bundle.require_same_model(manifest["model"], mine)
    check = {k: mine[k] for k in ("name", "config_sha256", "weights_sha256")}
    check["tokenizer_same_as_engine"] = bundle.tokenizer_identity(args.model)["sha256"] == manifest["tokenizer"]["sha256"]
    iso_env, twin, device = None, "not compared (native)", "not compared (native)"
    if args.mode == "enabled":
        engine = manifest["engine"]
        pinned = engine["function_flags"]
        for name, value in pinned.items():
            if os.environ.get(name, value) != value:
                raise bundle.BundleRefusal(
                    f"function_flags.{name}: this shell sets {os.environ[name]!r}, the bundle's engine ran with "
                    f"{value!r}; the two sides must set it identically (unset it to take the engine's value)")
        setup = isolation.enabled_setup(args.model, pinned)
        bundle.require_same_flags(pinned, setup["function_flags"])
        # setup["record"] is the record of the side the shell names; a visible GPU must be of that side.
        sys.path.insert(0, str(isolation.ISOEXEC_ROOT))
        arch = visible_arch()
        if arch is not None:
            require_side_of(arch)
        device = arch or "not checked: no GPU is visible (CUDA_VISIBLE_DEVICES); each rank checks its own"
        # With an explicit side the record is known here; ISOEXEC_OP_CLASS=hetero resolves on the device, so
        # that case is decided by the rank's own check (run()).
        twin = "decided on the GPU (ISOEXEC_OP_CLASS=hetero takes the side from the device)"
        if setup["record"] is not None or not os.environ.get("ISOEXEC_OP_CLASS"):
            require_twin(setup["record"], engine["op_class_record"])
            twin = "ok"
        iso_env = setup["env"]
    print(json.dumps({"bundle": str(args.bundle), "sha256": "verified", "counts": manifest["counts"],
                      "model": check, "engine_side": manifest["engine"]["side"],
                      "twin_record": twin, "device": device}, indent=1), flush=True)
    if args.check_only:
        print("check-only: the bundle and the model admit this host (twin record and device: see above); nothing was started",
              flush=True)
        return 0
    try:
        isolation.require_gpus(args.tp)
    except SystemExit as error:  # its exit status is 1, a mismatch's
        raise bundle.BundleRefusal(str(error)) from None
    if Path(args.out, "timing.json").exists():
        raise bundle.BundleRefusal(f"{args.out} already holds a result; every run writes a fresh directory")
    env = isolation.launch_env(args.mode, iso_env)
    env.update(HT_MODEL_CHECK=json.dumps(check), CUDA_DEVICE_MAX_CONNECTIONS="1",  # Megatron's TP/SP communication ordering
               OMP_NUM_THREADS=env.get("OMP_NUM_THREADS", "8"))
    os.execve(sys.executable, [sys.executable, str(HERE / "torchrun.py"), "--standalone", "--nnodes", "1",
                               "--nproc-per-node", str(args.tp), str(Path(__file__).resolve()), *argv], env)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True, choices=isolation.MODES)
    parser.add_argument("--model", required=True, help="checkpoint directory (the engine's weights)")
    parser.add_argument("--bundle", type=Path, required=True, help="trace bundle directory (record.py)")
    parser.add_argument("--out", required=True, help="fresh directory: report.json, timing.json, trainer_logprobs.npy")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--sp", action="store_true", help="sequence parallelism (needs --tp >= 2)")
    parser.add_argument("--pack-tokens", type=int, default=4096, help="rows of one packed forward")
    parser.add_argument("--passes", type=int, default=2, help="forwards of the whole bundle; the last is the warm timing")
    parser.add_argument("--producer", default="head", choices=("head", "full"),
                        help="Enabled: the LM head's log_probs (default) or a column of the full-row check producer")
    parser.add_argument("--limit", type=int, default=None, help="score only the first N sequences (never a pass)")
    parser.add_argument("--check-only", action="store_true", help="CPU checks only; start no trainer")
    args = parser.parse_args(argv)
    if args.sp and args.tp < 2:
        parser.error("--sp needs --tp >= 2")
    if args.passes < 1 or args.pack_tokens < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--passes, --pack-tokens and --limit must be positive")
    try:
        if os.environ.get(isolation.STAGE_ENV) != "run":
            return launch(args, sys.argv[1:] if argv is None else argv)
        return run(args)
    except bundle.BundleRefusal as refusal:
        print(f"REFUSED: {refusal}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
