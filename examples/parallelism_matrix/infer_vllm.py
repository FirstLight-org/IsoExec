#!/usr/bin/env python3
"""Generate once from the frozen prompt with vLLM and save tokens, text and full logprob rows.

One process per vLLM DP rank. ``b200/run_case.sh`` starts the processes and, for DP>1, sets vLLM's
own ``VLLM_DP_RANK``, ``VLLM_DP_RANK_LOCAL``, ``VLLM_DP_SIZE``, ``VLLM_DP_MASTER_IP`` and
``VLLM_DP_MASTER_PORT`` (vLLM v0.33 examples/features/data_parallel/data_parallel_offline.py).
Every DP rank receives the same prompt; rank 0 publishes the case output and the other ranks save
theirs under ``dp-rank-K/`` so the launcher can check they agree.

Enabled: ``isoexec.runtimes.vllm.registration.register_native`` builds the engine kwargs and installs
the IsoExec stack in every vLLM process; IsoExec's engagement gate refuses a run that does not use
its kernels. Native: general plugins are disabled (``VLLM_PLUGINS``), IsoExec must not be importable
in any worker, and full rows come from vLLM's own ``logprobs=-1`` path, repacked here into float32
arrays without changing a bit.

Greedy decoding (temperature 0). Logprobs are vLLM ``raw_logprobs``: log_softmax of the raw logits.
Detokenization is off during generation (it would build one object per vocabulary entry); the text
is decoded from the token IDs afterwards with the pinned tokenizer.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cases
import fixture as fixture_mod
from receipt import GpuMemorySampler, Receipt, classify
from rowstore import RowWriter

MODEL_PACKAGE = "isoexec.models.qwen3_5_moe"
CUDAGRAPH_MODE = "FULL_DECODE_ONLY"  # standing project policy; prefill stays eager


def engine_kwargs(case: cases.Case, fixture: dict, model_path: str) -> dict:
    """Arguments shared by both modes. Enabled adds IsoExec's own on top."""
    p = case.parallel
    kwargs: dict = {
        "model": model_path, "tokenizer": model_path, "dtype": "bfloat16", "seed": 0,
        "max_model_len": cases.MAX_MODEL_LEN, "max_num_seqs": 1, "max_logprobs": -1,
        "logprobs_mode": "raw_logprobs", "enable_prefix_caching": False, "enable_chunked_prefill": True,
        "max_num_batched_tokens": 8192,
        "mamba_ssm_cache_dtype": "float32", "enforce_eager": False,
        "compilation_config": {"mode": 0, "cudagraph_mode": CUDAGRAPH_MODE, "cudagraph_capture_sizes": [1]},
        "limit_mm_per_prompt": {"image": 0, "video": 0}, "skip_tokenizer_init": False,
        "tensor_parallel_size": p.tp, "pipeline_parallel_size": p.pp, "gpu_memory_utilization": 0.85,
        "language_model_only": True,
    }
    if p.ep > 1:
        kwargs["enable_expert_parallel"] = True
    if case.nodes > 1 and p.dp == 1:
        kwargs["distributed_executor_backend"] = "ray"  # b200/run_case.sh refuses multi-node cases
    return kwargs


# ------------------------------------------------------------------ native full rows -----------

_NATIVE_ROWS: list[np.ndarray] = []


def install_native_full_rows(vocab: int) -> None:
    """Keep stock ``logprobs=-1`` rows as float32 arrays in token-ID order, bit for bit.

    vLLM's output processor receives, per position, the sampled token first and then every
    vocabulary entry in rank order. This is the same reordering IsoExec's own repacker performs,
    written here without importing IsoExec so the Native process stays IsoExec-free.
    """
    from vllm.logprobs import Logprob
    from vllm.v1.engine.logprobs import LogprobsProcessor

    def update(self, logprobs_lists):
        # The stock update would build one Logprob object per vocabulary entry per position
        # (248,320 each); keep only the sampled entry in vLLM's container, like IsoExec's repacker.
        token_ids_lst, logprobs_lst, ranks_lst = logprobs_lists[0], logprobs_lists[1], logprobs_lists[2]
        for _, logprobs_np, token_ids_np in zip(ranks_lst, logprobs_lst, token_ids_lst):
            ids = np.asarray(token_ids_np)
            values = np.asarray(logprobs_np)
            if values.dtype != np.float32 or ids.shape != (vocab + 1,) or values.shape != (vocab + 1,):
                raise RuntimeError(f"native row is not complete float32: ids {ids.shape}, values {values.dtype}{values.shape}")
            order = ids[1:]
            seen = np.zeros(vocab, dtype=bool)
            seen[order] = True
            if not seen.all():
                raise RuntimeError("native row does not name every vocabulary token exactly once")
            row = np.empty(vocab, dtype=np.float32)
            row[order] = values[1:]
            _NATIVE_ROWS.append(row)
            sampled = int(ids[0])
            self.cumulative_logprob += float(values[0])
            self.logprobs.append({sampled: Logprob(logprob=float(values[0]), rank=None, decoded_token=None)})

    LogprobsProcessor._update_sample_logprobs = update


# ------------------------------------------------------------------ worker probes -------------

def _probe_install(self, enabled=False):
    """Count graph replays and snapshot counters after engine warmup."""
    import torch

    graph = torch.cuda.CUDAGraph
    if not getattr(graph, "_pm_counted", False):
        original = graph.replay
        graph._pm_replays = 0

        def replay(self, *args, **kwargs):
            type(self)._pm_replays += 1
            return original(self, *args, **kwargs)

        graph.replay = replay
        graph._pm_counted = True
    self._pm_graph_floor = graph._pm_replays
    if enabled:
        from isoexec.runtimes.vllm.model import VllmModel
        from isoexec.runtimes.vllm.vllm_patches import _V2_GRAPH_STATE, _V2_STATE

        model = self.get_model()
        if not isinstance(model, VllmModel):
            raise RuntimeError(f"Enabled worker has {type(model)!r}")
        self._pm_logprobs = _logprob_stats()
        self._pm_sampler = dict(_V2_STATE)
        self._pm_v2_graphs = dict(_V2_GRAPH_STATE)
        self._pm_ep = _engine_ep_census()
    return True


def _logprob_stats() -> dict:
    """The arch-selected IsoExec logprob producer's counters (logprobs_sm100 on B200)."""
    import importlib

    from isoexec.ops._dispatch import current_arch

    return importlib.import_module(f"isoexec.ops.logprobs.logprobs_{current_arch()}.integration").stats()


def _engine_ep_census() -> dict:
    """FirstLight's engine EP census (``expert_parallel._ENGINE_EP_CENSUS``; eager routes are counted
    when ISOEXEC_FULL_DISTRIBUTION_EVIDENCE_DIR is set, captured dispatches as calls only)."""
    from isoexec.ops.moe import expert_parallel

    state = dict(expert_parallel._ENGINE_EP_CENSUS)
    state["routes_sent"] = list(state["routes_sent"]) if state["routes_sent"] is not None else None
    return state


def _probe_read(self, enabled=False, expected_rows=0, ep=1):
    import socket

    import torch

    torch.cuda.synchronize()
    model = self.get_model()
    report = {
        "host": socket.gethostname(), "pid": os.getpid(),
        "model_type": f"{type(model).__module__}.{type(model).__qualname__}",
        "cuda_graph_replays": getattr(torch.cuda.CUDAGraph, "_pm_replays", 0) - self._pm_graph_floor,
        "isoexec_modules": sorted(m for m in sys.modules if m == "isoexec" or m.startswith("isoexec.")),
        "rank_env": {k: os.environ.get(k) for k in ("RANK", "LOCAL_RANK", "VLLM_DP_RANK", "CUDA_VISIBLE_DEVICES",
                                                     "VLLM_ALLREDUCE_USE_SYMM_MEM")},
    }
    if enabled:
        from vllm.distributed import get_pp_group, get_tp_group

        from isoexec.runtimes.vllm.vllm_patches import _V2_GRAPH_STATE, _V2_STATE

        current = _logprob_stats()
        delta = {k: current[k] - self._pm_logprobs[k] for k in ("full_rows", "declined")}
        sampler = {k: _V2_STATE[k] - self._pm_sampler[k]
                   for k in ("rowinv_owned", "incumbent", "partial", "full_rows")}
        v2 = {k: _V2_GRAPH_STATE[k] - self._pm_v2_graphs[k] for k in ("captures", "replays")}
        ranks = {"tp": get_tp_group().rank_in_group, "pp": get_pp_group().rank_in_group}
        # Only the last PP stage and the TP rank that samples produce rows; every worker must still
        # replay decode graphs (FULL_DECODE_ONLY).
        if v2["replays"] <= 0:
            raise RuntimeError(f"Model Runner V2 decode graphs did not replay on this worker: {v2}")
        ep_now = _engine_ep_census()
        ep_calls = ep_now["calls"] - self._pm_ep["calls"]
        before = self._pm_ep["routes_sent"] or [0] * ep
        ep_sent = [a - b for a, b in zip(ep_now["routes_sent"] or [0] * ep, before)]
        ep_rank = 0
        if ep > 1:
            from vllm.distributed import get_ep_group

            ep_rank = get_ep_group().rank_in_group
        # Prefill runs eagerly, so dispatch must execute and send routes to other EP ranks on this
        # worker; decode replays the dispatch recorded at capture (cumulative count).
        if ep > 1 and (ep_calls <= 0 or len(ep_sent) != ep or sum(ep_sent) - ep_sent[ep_rank] <= 0
                       or ep_now["captured_calls"] <= 0):
            raise RuntimeError(f"Expert-parallel dispatch moved no routes across ranks on this worker: "
                               f"{ep_calls=} {ep_sent=} {ep_rank=} captured={ep_now['captured_calls']}")
        if delta["declined"] != 0 or sampler["incumbent"] != 0 or sampler["partial"] != 0:
            raise RuntimeError(f"Enabled logprob producer declined rows: {delta=}, {sampler=}")
        report["engagement"] = {"logprobs": delta, "sampler": sampler, "v2_graphs": v2,
                                "ep_dispatch_calls": ep_calls, "ep_routes_sent": ep_sent, "ep_rank": ep_rank,
                                "ep_captured_calls": ep_now["captured_calls"],
                                "ranks": ranks, "expected_rows": expected_rows}
    return report


def resolved_config(llm) -> dict:
    config = llm.llm_engine.vllm_config
    par = config.parallel_config
    comp = config.compilation_config
    names = ("tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size", "data_parallel_rank",
             "enable_expert_parallel", "prefill_context_parallel_size", "decode_context_parallel_size",
             "distributed_executor_backend", "world_size")
    return {"parallel": {n: getattr(par, n, None) for n in names},
            "use_v2_model_runner": getattr(config, "use_v2_model_runner", None),
            "compilation": {"mode": str(getattr(comp, "mode", None)), "cudagraph_mode": str(getattr(comp, "cudagraph_mode", None)),
                            "cudagraph_capture_sizes": getattr(comp, "cudagraph_capture_sizes", None)},
            "model": {"architectures": getattr(config.model_config.hf_config, "architectures", None),
                      "max_model_len": config.model_config.max_model_len,
                      "logprobs_mode": str(getattr(config.model_config, "logprobs_mode", None))}}


def row_values(entry, vocab: int) -> np.ndarray:
    """Extract the actual IsoExec FullVocabularyRow without changing its values."""
    from isoexec.integrations.full_distribution import FullVocabularyRow

    if not isinstance(entry, FullVocabularyRow):
        raise TypeError(f"enabled row is {type(entry)!r}, not IsoExec's FullVocabularyRow")
    values = entry._values
    if values.dtype != np.float32 or values.shape != (vocab,):
        raise RuntimeError(f"enabled row is {values.dtype}{values.shape}, expected float32[{vocab}]")
    return values


def run(args) -> int:
    case = cases.by_id(args.case)
    if case.phase != "inference" or case.runtime != "vllm":
        sys.exit(f"{case.case_id} is not a vLLM inference case")
    if not case.active:
        sys.exit(f"{case.case_id}: {case.runtime} is not in cases.ACTIVE_RUNTIMES")
    if not case.runnable():
        sys.exit(f"{case.case_id} is blocked by unimplemented work: {', '.join(case.missing())}")
    fixture = fixture_mod.load(args.fixture)
    dp_size = int(os.environ.get("VLLM_DP_SIZE", "1"))
    dp_rank = int(os.environ.get("VLLM_DP_RANK", "0"))
    if dp_size != case.parallel.dp or not 0 <= dp_rank < dp_size:
        sys.exit(f"DP environment does not match {case.case_id}: {dp_size=}, {dp_rank=}")
    if dp_size > 1:
        required = ("VLLM_DP_RANK", "VLLM_DP_RANK_LOCAL",
                    "VLLM_DP_SIZE", "VLLM_DP_MASTER_IP", "VLLM_DP_MASTER_PORT")
        if any(not os.environ.get(name) for name in required):
            sys.exit(f"missing offline DP environment for {case.case_id}")
        if int(os.environ["VLLM_DP_RANK_LOCAL"]) < 0:
            sys.exit("VLLM_DP_RANK_LOCAL must be nonnegative")
        if not 1 <= int(os.environ["VLLM_DP_MASTER_PORT"]) <= 65535:
            sys.exit("VLLM_DP_MASTER_PORT must be in 1..65535")
    out = Path(args.out) if dp_rank == 0 else Path(args.out) / f"dp-rank-{dp_rank}"
    if (out / "tokens.json").exists() or (out / "rows").exists():
        sys.exit(f"{out} already holds a result; every attempt writes a fresh directory")
    out.mkdir(parents=True, exist_ok=True)
    receipt = Receipt(out / "receipt.json", case=case.case_id, mode=case.mode, dp_rank=dp_rank,
                      case_definition={"parallel": case.parallel.__dict__, "gpus": case.gpus, "nodes": case.nodes},
                      fixture_sha256=fixture["prompt_ids_sha256"])
    vocab = cases.MODEL_VOCAB
    try:
        with GpuMemorySampler() as memory:
            kwargs = engine_kwargs(case, fixture, args.model_path)
            with receipt.stage("engine_init"):
                if case.mode == "native":
                    os.environ["VLLM_PLUGINS"] = "pm_no_plugins"  # load no general plugin, including IsoExec's
                    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"  # same runner as Enabled
                    os.environ.pop("VLLM_ISOEXEC_REGISTERED", None)
                    if case.nodes > 1:
                        # vllm-native-tp8-dcp4.b03 timed out at startup, before TP all-reduce backend
                        # selection. Its logs are consistent with a cross-node rendezvous hang in stock
                        # vLLM's torch symmetric-memory all-reduce, which vLLM builds for every TP group
                        # without a node check (cuda_communicator.py, SymmMemCommunicator). Use the stock
                        # opt-out vLLM's own warning names; Enabled gets it from vLLM's batch invariance.
                        os.environ["VLLM_ALLREDUCE_USE_SYMM_MEM"] = "0"
                    if any(m == "isoexec" or m.startswith("isoexec.") for m in sys.modules):
                        raise RuntimeError("isoexec is imported in a Native process")
                    install_native_full_rows(vocab)
                else:
                    # Same production setup as the PR's CP=1 qualification: trainer env, then the
                    # IsoExec vLLM env, which selects Model Runner V2.
                    from isoexec.compiler.source import ModelSource
                    from isoexec.runtimes.trainer_installs import apply_trainer_env
                    from isoexec.runtimes.vllm.registration import register_native
                    from isoexec.runtimes.vllm.vllm_patches import apply_vllm_isoexec_env

                    apply_trainer_env(args.model_path)
                    apply_vllm_isoexec_env()
                    if os.environ.get("VLLM_USE_V2_MODEL_RUNNER") != "1":
                        raise RuntimeError("IsoExec did not select Model Runner V2")
                    os.environ["VLLM_PLUGINS"] = "isoexec"
                    # IsoExec's evidence switch: the engine EP census then counts each eager dispatch's
                    # routes per destination (expert_parallel._EP_CENSUS_ENV; it selects no kernel).
                    os.environ["ISOEXEC_FULL_DISTRIBUTION_EVIDENCE_DIR"] = str(out)
                    raw_config = json.loads((Path(args.model_path) / "config.json").read_text())
                    # FirstLight: no engine PCP/DCP/SP settings; the default attention core per arch.
                    kwargs = register_native(ModelSource(MODEL_PACKAGE), raw_config, checkpoint=args.model_path,
                                             engine_kwargs=kwargs, cudagraph_mode=CUDAGRAPH_MODE,
                                             enable_chunked_prefill=True)
                receipt.update(engine_kwargs=kwargs,
                               pik_p2p=os.environ.get("ISOEXEC_PIK_P2P", "default"),
                               # The driver's launch value; each probe rank records its own, and Enabled
                               # workers get 0 from vLLM's batch invariance.
                               allreduce_symm_mem=os.environ.get("VLLM_ALLREDUCE_USE_SYMM_MEM", "default"))
                os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"  # collective_rpc with local callables
                from vllm import LLM, SamplingParams
                from vllm.inputs import TokensPrompt

                llm = LLM(**kwargs)
                resolved = resolved_config(llm)
                receipt.update(resolved=resolved)
                p = case.parallel
                want = {"tensor_parallel_size": p.tp, "pipeline_parallel_size": p.pp, "data_parallel_size": p.dp,
                        "prefill_context_parallel_size": 1, "decode_context_parallel_size": 1,
                        "enable_expert_parallel": p.ep > 1}
                got = {k: resolved["parallel"][k] for k in want}
                if got != want:
                    raise RuntimeError(f"resolved vLLM layout {got} differs from the requested {want}")
                if not resolved["use_v2_model_runner"]:
                    raise RuntimeError("the case requires vLLM Model Runner V2")
                if case.mode == "enabled" and not llm.llm_engine.vllm_config.use_v2_model_runner:
                    raise RuntimeError("Enabled requires Model Runner V2")
                llm.collective_rpc(_probe_install, args=(case.mode == "enabled",))
            params = SamplingParams(temperature=0.0, max_tokens=fixture["max_new_tokens"], logprobs=-1,
                                    ignore_eos=not cases.STOP_AT_EOS, detokenize=False, seed=0)
            with receipt.stage("generate"):
                result = llm.generate([TokensPrompt(prompt_token_ids=fixture["prompt_ids"])], params)[0]
            completion = result.outputs[0]
            output_ids = [int(t) for t in completion.token_ids]
            p = case.parallel
            probes = llm.collective_rpc(
                _probe_read, args=(case.mode == "enabled", len(output_ids), p.ep))
            if case.mode == "native":
                rows = _NATIVE_ROWS
                if any(p["isoexec_modules"] for p in probes):
                    raise RuntimeError("a Native worker imported isoexec")
            else:
                rows = [row_values(entry, vocab) for entry in (completion.logprobs or [])]
                # The sampling worker(s) must have produced every row through IsoExec's full-row path.
                produced = sum(p["engagement"]["logprobs"]["full_rows"] for p in probes)
                owned = sum(p["engagement"]["sampler"]["rowinv_owned"] for p in probes)
                if produced < len(output_ids) or owned <= 0:
                    raise RuntimeError(f"IsoExec full-row producer served {produced} rows "
                                       f"({owned} sampler calls) for {len(output_ids)} tokens")
            if len(rows) != len(output_ids) or not output_ids:
                raise RuntimeError(f"{len(rows)} rows for {len(output_ids)} output tokens")
            expected_workers = case.gpus // case.parallel.dp
            if (len(probes) != expected_workers
                    or len({(p["host"], p["pid"]) for p in probes}) != expected_workers):
                raise RuntimeError(f"expected {expected_workers} distinct workers, got {probes!r}")
            comp = llm.llm_engine.vllm_config.compilation_config
            if comp.cudagraph_mode.name != CUDAGRAPH_MODE or comp.cudagraph_capture_sizes != [1]:
                raise RuntimeError("resolved CUDA graph configuration changed")
            if any((p["cuda_graph_replays"] or 0) <= 0 for p in probes):
                raise RuntimeError("FULL_DECODE_ONLY did not replay on every worker")
            if not result.finished or result.prompt_token_ids != fixture["prompt_ids"]:
                raise RuntimeError("generation did not finish with the frozen prompt")
            if not 0 < len(output_ids) <= fixture["max_new_tokens"]:
                raise RuntimeError("output token count is outside the fixture limit")
            effective = params.clone()
            processor = llm.llm_engine.input_processor
            effective.update_from_generation_config(
                processor.generation_config_fields, processor.renderer.get_eos_token_id())
            eos_ids = effective.all_stop_token_ids
            if any(token in eos_ids for token in output_ids[:-1]):
                raise RuntimeError("generation continued after EOS")
            if completion.finish_reason == "stop":
                if output_ids[-1] not in eos_ids:
                    raise RuntimeError(f"non-EOS stop: {completion.stop_reason!r}")
            elif completion.finish_reason == "length":
                if len(output_ids) != fixture["max_new_tokens"]:
                    raise RuntimeError("generation reached an unexpected length limit")
            else:
                raise RuntimeError(f"generation failed: {completion.finish_reason!r}, {completion.stop_reason!r}")
            with receipt.stage("save"):
                writer = RowWriter(out / "rows", vocab)
                for row in rows:
                    if not np.isfinite(row).all():
                        raise RuntimeError("full logprob row contains nonfinite values")
                    writer.append(row)
                index = writer.close()
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(args.model_path)
                stop = "eos" if completion.finish_reason == "stop" else str(completion.finish_reason)
                tokens = {"prompt_ids": fixture["prompt_ids"], "output_ids": output_ids,
                          "text": tokenizer.decode(output_ids, skip_special_tokens=False),
                          "output_len": len(output_ids), "stop_reason": stop,
                          "finish_reason": completion.finish_reason, "stop_token": getattr(completion, "stop_reason", None)}
                (out / "tokens.json").write_text(json.dumps(tokens, indent=2, ensure_ascii=False))
            replays = [p["cuda_graph_replays"] for p in probes]
            receipt.update(workers=probes, cuda_graph={"mode": CUDAGRAPH_MODE, "replays_per_worker": replays,
                                                       "replayed_on_every_worker": all((r or 0) > 0 for r in replays)},
                           rows_index={"positions": index["positions"], "shards": len(index["shards"])},
                           output_len=len(output_ids), stop_reason=stop)
        receipt.finish("ok", peak_gpu_memory_mib=memory.peak)
        return 0
    except BaseException as error:
        receipt.finish("failed", failure_class=classify(error), error=repr(error), traceback=traceback.format_exc())
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--model-path", required=True, help="local snapshot of the pinned model revision")
    parser.add_argument("--out", required=True)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
