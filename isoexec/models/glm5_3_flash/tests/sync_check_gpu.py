"""Weight transfer and program identity, trainer -> engine, in one process on one GPU (not collected by pytest).

    python -m isoexec.models.glm5_3_flash.tests.sync_check_gpu [NONE|FULL_DECODE_ONLY]

With ``FULL_DECODE_ONLY`` the engine's decode steps replay the CUDA graphs captured at start-up, BEFORE any update:
the checks after the update then hold only if the captured graphs read the updated operands in place (the script
also requires that no graph was captured again and that decode steps were replayed before and after the update).

An in-process vLLM engine and a Megatron trainer of the slice (TP1 / EP1, routed experts frozen so Adam's moments fit).
1. Before any update the engine's greedy log-probs equal the trainer's scores of the same tokens, bit for bit.
2. One optimizer step; ``sync/weight_source.IsoExecWeightSource`` streams the trainer's tensors (the program identity
   first) into the engine's update entry points (the calls ``integrations/skyrl/weight_receiver`` makes:
   ``start_weight_update`` / ``load_weights`` / ``finish_weight_update``).
3. After the update the engine's log-probs equal the trainer's on the new weights, and differ from step 1's.
4. A stream whose identity differs (the FP8 kernel's declared ``d_max``) is refused by name at
   ``finish_weight_update``; the engine then still serves the bits of step 3 after a complete replacement update.
"""
import gc
import json
import os
import sys
from pathlib import Path

import torch

MODEL = os.environ["ISOEXEC_GLM53_SLICE"]
MODE = sys.argv[1] if len(sys.argv) > 1 else "NONE"


def bits(x):
    return int(torch.tensor(x, dtype=torch.float32).view(torch.int32))


def main():
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ.setdefault("ISOEXEC_GLM53_FREEZE_ROUTED_EXPERTS", "1")
    from isoexec.runtimes.environment import resolved_environment
    for k, v in resolved_environment(MODEL).items():
        os.environ.setdefault(k, v)
    from vllm import LLM, SamplingParams

    from isoexec.compiler.source import ModelSource
    from isoexec.models.glm5_3_flash.tests.trainer_check_gpu import oracle_over
    from isoexec.runtimes.vllm.factory import DenseVllmModel
    from isoexec.runtimes.vllm.registration import register_native
    from isoexec.sync import identity
    from isoexec.sync.weight_source import IsoExecWeightSource

    source = ModelSource("isoexec.models.glm5_3_flash")
    raw = json.loads(Path(MODEL, "config.json").read_text())
    kw = dict(max_model_len=2048, max_num_seqs=16, kv_cache_memory_bytes=2 * 2**30, max_num_batched_tokens=512,
              enable_prefix_caching=False, seed=0, gpu_memory_utilization=0.3,
              compilation_config={"mode": 0, "cudagraph_mode": MODE})
    kw = register_native(source, raw, checkpoint=MODEL, engine_kwargs=kw, cudagraph_mode=MODE,
                         enable_chunked_prefill=True)
    llm = LLM(**kw)
    gc.unfreeze()                     # vLLM freezes the heap after start-up; frozen objects are not listed
    found = [o for o in gc.get_objects() if isinstance(o, torch.nn.Module) and hasattr(o, "start_weight_update")
             and hasattr(o, "forward_program_identity")]
    print("[SYNC-CHECK] engine model objects:", [type(o).__name__ for o in found], flush=True)
    engine = found[0]

    # ---- the trainer, in the same process
    import torch.distributed as dist
    if not dist.is_initialized():
        import socket
        sock = socket.socket(); sock.bind(("127.0.0.1", 0)); port = sock.getsockname()[1]; sock.close()
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.setdefault("MASTER_PORT", str(port))
        dist.init_process_group("nccl", rank=0, world_size=1)
    import megatron.core.parallel_state as mpu
    from megatron.core.distributed import DistributedDataParallelConfig
    from megatron.core.optimizer import OptimizerConfig
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.process_groups_config import ProcessGroupCollection

    from isoexec.models.glm5_3_flash import config as gcfg
    from isoexec.runtimes.megatron.factory import build_model, wrap_ddp_and_optimizer
    from isoexec.runtimes.megatron.optimizer import finish_native_optimizer_step
    from isoexec.runtimes.trainer_installs import install_trainer_process

    mpu.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1,
                                  expert_model_parallel_size=1)
    install_trainer_process(MODEL, source=source, raw_config=raw, deterministic_attention_backward=True)
    model = build_model(source, raw, checkpoint_path=MODEL, training=True, max_tokens=4096,
                        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
                        transformer_config_kwargs={"tensor_model_parallel_size": 1, "pipeline_model_parallel_size": 1,
                                                   "context_parallel_size": 1, "expert_model_parallel_size": 1,
                                                   "expert_tensor_parallel_size": 1, "sequence_parallel": False,
                                                   "deterministic_mode": True, "recompute_granularity": None,
                                                   "recompute_method": None, "recompute_num_layers": None})
    ddp, optimizer = wrap_ddp_and_optimizer(
        model, ddp_config=DistributedDataParallelConfig(use_distributed_optimizer=True, grad_reduce_in_fp32=False),
        optimizer_config=OptimizerConfig(optimizer="adam", lr=1e-5, weight_decay=0.0, bf16=True, clip_grad=1.0,
                                         params_dtype=torch.bfloat16, use_distributed_optimizer=True))
    geom, deployment = gcfg.geometry(raw), gcfg.deployment_from_env()
    _, head = oracle_over(ddp, geom, deployment)

    g = torch.Generator().manual_seed(2)
    prompts = [torch.randint(10, 154000, (n,), generator=g).tolist() for n in (11, 150, 420)]
    params = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True, logprobs=1)

    def rollout():
        outs = llm.generate([{"prompt_token_ids": p} for p in prompts], params)
        return [(list(o.outputs[0].token_ids),
                 [bits(d[t].logprob) for t, d in zip(o.outputs[0].token_ids, o.outputs[0].logprobs)]) for o in outs]

    def trainer_scores(rows):
        """The trainer's log-prob bits of the engine's sampled tokens (one packed microbatch)."""
        seqs = [p + ids for p, (ids, _) in zip(prompts, rows)]
        lens = [len(s) for s in seqs]
        cu = torch.tensor([0] + lens, dtype=torch.int32).cumsum(0).to(torch.int32).cuda()
        packed = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, cu_seqlens_q_padded=cu,
                                 cu_seqlens_kv_padded=cu, max_seqlen_q=max(lens), max_seqlen_kv=max(lens))
        flat = torch.tensor([t for s in seqs for t in s]).cuda()[None]
        with torch.no_grad():
            logits = ddp(flat, None, None, packed_seq_params=packed)[0]
        out, start = [], 0
        for p, (ids, _), n in zip(prompts, rows, lens):
            sel = logits[start + len(p) - 1: start + n - 1]
            out.append(head.log_probs(sel, torch.tensor(ids).cuda()).reshape(-1).view(torch.int32).tolist())
            start += n
        return out, (flat, packed)

    def differing(rows, scores):
        return sum(int(a != b) for (_, lps), want in zip(rows, scores) for a, b in zip(lps, want)), \
            sum(len(lps) for _, lps in rows)

    from isoexec.runtimes.vllm.vllm_patches import _V2_GRAPH_STATE as census

    def graph_counts():
        return census["captures"], census["replays"]

    before = rollout()
    graphs_0 = graph_counts()
    scores, (flat, packed) = trainer_scores(before)
    d0, n0 = differing(before, scores)
    print(f"[SYNC-CHECK] before any update: engine vs trainer log-probs {d0} of {n0} differ", flush=True)

    optimizer.zero_grad()
    logits = ddp(flat, None, None, packed_seq_params=packed)[0]
    targets = torch.roll(flat[0], -1)
    loss = -head.log_probs(logits, targets).mean()
    loss.backward()
    model.config.finalize_model_grads_func([ddp])
    ok, grad_norm, _ = optimizer.step()
    finish_native_optimizer_step([ddp])

    stream = IsoExecWeightSource(ddp, torch.bfloat16)
    names = [m.name for m in stream.metadata]
    print(f"[SYNC-CHECK] optimizer step ok={ok} grad_norm={float(grad_norm):.6g}; stream: {len(names)} entries, "
          f"first {names[0]!r}", flush=True)

    def update(source_stream):
        engine.start_weight_update()
        engine.load_weights(source_stream.iter_full())
        engine.finish_weight_update()

    with torch.no_grad():
        update(stream)
    after = rollout()
    graphs_1 = graph_counts()
    scores, _ = trainer_scores(after)
    d1, n1 = differing(after, scores)
    print(f"[SYNC-CHECK] cudagraph_mode {MODE}: graphs captured / FULL replays before the update {graphs_0}, after "
          f"the update and the second rollout {graphs_1}", flush=True)
    graphs_ok = MODE == "NONE" or (graphs_0[0] > 0 and graphs_1[0] == graphs_0[0] and graphs_0[1] > 0
                                   and graphs_1[1] > graphs_0[1])
    # fp8_checkpoint: the trainer re-derived the operand of every FP8 tensor whose master the step
    # changed (requantize_master, finish_native_optimizer_step) and kept the checkpoint's codes elsewhere; the
    # stream carried the registered operands; the engine copied them in (finish_weight_update) and requantized
    # nothing. The bytes the two forwards read must be equal.
    d_codes = n_codes = 0
    side_ok = True
    if deployment.projection == "fp8_checkpoint":
        from isoexec.models.glm5_3_flash.runtime import GlmLayer

        def operands(root):
            out = {}
            for layer in sorted((m for m in root.modules() if isinstance(m, GlmLayer)), key=lambda m: m.index):
                body = layer.body()
                out.update(body.p.operand_tensors(body.projection_weights(), prefix=f"layers.{layer.index}."))
            return out
        ours, theirs = operands(ddp), operands(engine)
        assert ours.keys() == theirs.keys() and ours
        for name in ours:
            a, b = ours[name], theirs[name]
            view = torch.int32 if a.dtype == torch.int32 else torch.uint8
            assert a.data_ptr() != b.data_ptr()
            d_codes += int((a.contiguous().view(view) != b.contiguous().view(view)).sum())
            n_codes += a.numel()
        print(f"[SYNC-CHECK] after the update: trainer vs engine FP8 operands ({len(ours)} tensors): {d_codes} of "
              f"{n_codes} bytes/words differ", flush=True)
        def stats(root):
            out = {"requantized": 0, "kept": 0, "received": 0}
            for layer in (m for m in root.modules() if isinstance(m, GlmLayer)):
                for key in out:
                    out[key] += layer.body().p.last_refresh[key]
            return out
        t_stats, e_stats = stats(ddp), stats(engine)
        # the registered operands (what the stream carried): the trainer's == the engine's, and each side's forward
        # reads exactly its registered bytes
        from isoexec.models.glm5_3_flash.runtime import raw_bytes
        reg = lambda root: {n: p for n, p in root.named_parameters() if n.rsplit(".", 1)[1] in ("codes", "exponents")}
        tail = lambda n: n[n.index("layers."):]
        r_t, r_e = {tail(n): p for n, p in reg(ddp).items()}, {tail(n): p for n, p in reg(engine).items()}
        assert r_t.keys() == r_e.keys() and r_t
        d_reg = sum(int((raw_bytes(r_t[n]) != raw_bytes(r_e[n])).sum()) for n in r_t)
        n_reg = sum(p.numel() * 2 for p in r_t.values())
        print(f"[SYNC-CHECK] after the update: trainer refresh {t_stats} (requantize_master where the master changed, "
              f"the checkpoint's codes kept elsewhere); engine refresh {e_stats} (received, nothing requantized); "
              f"registered operands trainer vs engine ({len(r_t)} tensors): {d_reg} of {n_reg} bytes differ", flush=True)
        side_ok = (e_stats["requantized"] == 0 and e_stats["received"] > 0 and t_stats["requantized"] > 0
                   and d_reg == 0 and n_reg > 0)
        # the engine holds NO master of an FP8 tensor, the stream carries none, and the run-time hook
        # (``runtime.compare_operands``: every operand byte both sides' forwards read) finds no difference
        from isoexec.models.glm5_3_flash.runtime import compare_operands
        from isoexec.models.glm5_3_flash.seams import EngineRequantizeRefused

        layers_of = lambda root: sorted((m for m in root.modules() if isinstance(m, GlmLayer)), key=lambda m: m.index)
        hook = compare_operands(layers_of(ddp), layers_of(engine))
        streamed = set(names)
        masters_streamed = [n for n in names if n.endswith(".weight") and n[:-len("weight")] + "codes" in streamed]
        engine_names = {n for n, _ in engine.named_parameters()}
        engine_masters = [n for n in engine_names if n.endswith(".weight") and n[:-len("weight")] + "codes" in engine_names]
        refused = False
        try:
            layers_of(engine)[0].body().refresh(derive=True)
        except EngineRequantizeRefused:
            refused = True
        print(f"[SYNC-CHECK] engines hold no FP8 master: {len(engine_masters)} registered on the engine, "
              f"{len(masters_streamed)} in the stream; requantization on the engine refused by name: {refused}; "
              f"operand bytes engine vs trainer after the sync (compare_operands): {hook}", flush=True)
        side_ok = (side_ok and not engine_masters and not masters_streamed and refused and hook["differ"] == 0
                   and hook["bytes"] > 0 and hook["engine_masters"] == 0 and hook["only_trainer"] == 0
                   and hook["only_engine"] == 0)
    moved = sum(int(a != b) for (ia, la), (ib, lb) in zip(before, after) for a, b in zip(la, lb))
    print(f"[SYNC-CHECK] after the update: engine vs trainer log-probs {d1} of {n1} differ; {moved} of {n0} engine "
          f"log-probs changed against the first rollout", flush=True)

    # ---- a trainer whose forward program differs is refused by name
    payload = identity.stage_identity(stream._module)
    payload["identity"]["projection_schedule"]["declaration"]["d_max"] *= 2
    stream._identity = identity.encode(payload)
    refusal = None
    try:
        with torch.no_grad():
            update(stream)
    except ValueError as error:
        refusal = str(error)
    print(f"[SYNC-CHECK] mismatching identity: {'refused: ' + refusal[:260] if refusal else 'NOT refused'}", flush=True)
    stream._identity = identity.encode(identity.stage_identity(stream._module))
    with torch.no_grad():
        update(stream)
    again = rollout()
    same = again == after
    print(f"[SYNC-CHECK] after the refused update and a complete replacement: rollout equals the post-update one: {same}",
          flush=True)
    passed = (d0 == 0 and d1 == 0 and d_codes == 0 and n0 > 0 and moved > 0 and bool(ok) and refusal is not None
              and graphs_ok and side_ok
              and (n_codes > 0 or deployment.projection != "fp8_checkpoint")
              and "PROGRAM_IDENTITY_MISMATCH" in refusal and "d_max" in refusal and same
              and names[0] == identity.NAME)
    print("[SYNC-CHECK] " + ("PASS" if passed else "FAIL"), flush=True)
    sys.stdout.flush()
    os._exit(0 if passed else 1)


if __name__ == "__main__":
    from isoexec.models.glm5_3_flash import graphs as _graphs

    with _graphs.oom_watch("sync_check_gpu"):          # an out-of-memory is recorded: no capture afterwards in this process
        main()
