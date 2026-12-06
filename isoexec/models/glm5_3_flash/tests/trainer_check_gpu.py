"""The Megatron trainer binding of the GLM-5.3-Flash slice at TP1 / EP1 vs the oracle (not collected by pytest: it builds
the whole trainer on one GPU).

    python -m isoexec.models.glm5_3_flash.tests.trainer_check_gpu

1. ``runtimes/megatron/factory.build_model`` + ``wrap_ddp_and_optimizer`` (one rank).
2. Forward log-probs of a packed microbatch == ``GlmModel.forward_train(...).logprobs`` of the checkpoint-loaded
   oracle, bit for bit (logits too).
3. One optimizer step (loss = -mean log-prob), ``finish_native_optimizer_step``. FP32 Adam moments of all 9.5e9
   parameters do not fit one 180 GB card next to the weights and gradients, so this check runs with
   ``ISOEXEC_GLM53_FREEZE_ROUTED_EXPERTS=1`` unless the variable is already set (the forward is unchanged).
4. After the step: the trainer's forward == a fresh ``GlmModel`` over the trainer's updated tensors, bit for bit
   (derived operands were refreshed), and differs from the pre-step log-probs.
"""
import json
import os
import socket
import sys
from pathlib import Path

import torch

MODEL = os.environ["ISOEXEC_GLM53_SLICE"]


def _bits(t):
    return t.contiguous().reshape(-1).view(torch.int32)


def oracle_over(module, geom, deployment):
    """A fresh ``GlmModel`` over the registered tensors of a runtime module (no copy)."""
    from isoexec.models.glm5_3_flash.model import GlmModel, ModelWeights
    from isoexec.models.glm5_3_flash.runtime import GlmEmbed, GlmFinal, GlmLayer
    from isoexec.models.glm5_3_flash.seams import ProjWeight, projections
    from isoexec.nn import LMHead

    embed = next(m for m in module.modules() if isinstance(m, GlmEmbed))
    final = next(m for m in module.modules() if isinstance(m, GlmFinal))
    head = next(m for m in module.modules() if isinstance(m, LMHead))
    layers = sorted((m for m in module.modules() if isinstance(m, GlmLayer)), key=lambda m: m.index)
    weights = ModelWeights(embed.weight, [layer.weights() for layer in layers], final.weight, ProjWeight(head.weight))
    return GlmModel(geom, weights, projections(deployment), latent_cache=deployment.latent_cache), head


def main():
    import torch.distributed as dist

    os.environ.setdefault("ISOEXEC_GLM53_FREEZE_ROUTED_EXPERTS", "1")
    sock = socket.socket(); sock.bind(("127.0.0.1", 0)); port = sock.getsockname()[1]; sock.close()
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.setdefault("MASTER_PORT", str(port))
    from isoexec.runtimes.environment import resolved_environment
    for k, v in resolved_environment(MODEL).items():
        os.environ.setdefault(k, v)
    dist.init_process_group("nccl", rank=0, world_size=1)
    torch.cuda.set_device(0)
    import megatron.core.parallel_state as mpu
    from megatron.core.distributed import DistributedDataParallelConfig
    from megatron.core.optimizer import OptimizerConfig
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.process_groups_config import ProcessGroupCollection

    from isoexec.compiler.source import ModelSource
    from isoexec.models.glm5_3_flash import config as gcfg
    from isoexec.models.glm5_3_flash.model import GlmModel
    from isoexec.runtimes.megatron.factory import build_model, wrap_ddp_and_optimizer
    from isoexec.runtimes.megatron.optimizer import finish_native_optimizer_step
    from isoexec.runtimes.trainer_installs import install_trainer_process

    mpu.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1,
                                  expert_model_parallel_size=1)
    source = ModelSource("isoexec.models.glm5_3_flash")
    raw = json.loads(Path(MODEL, "config.json").read_text())
    install_trainer_process(MODEL, source=source, raw_config=raw, deterministic_attention_backward=True)
    model = build_model(source, raw, checkpoint_path=MODEL, training=True, max_tokens=4096,
                        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
                        transformer_config_kwargs={"tensor_model_parallel_size": 1, "pipeline_model_parallel_size": 1,
                                                   "context_parallel_size": 1, "expert_model_parallel_size": 1,
                                                   "expert_tensor_parallel_size": 1, "sequence_parallel": False,
                                                   "deterministic_mode": True, "recompute_granularity": None,
                                                   "recompute_method": None, "recompute_num_layers": None})
    trainable = [p for p in model.parameters() if p.requires_grad]
    print("[TRAINER-CHECK] trainer state:", model.trainer_state, "trainable tensors", len(trainable), "elements",
          sum(p.numel() for p in trainable), "routed experts frozen:", os.environ["ISOEXEC_GLM53_FREEZE_ROUTED_EXPERTS"],
          flush=True)
    ddp, optimizer = wrap_ddp_and_optimizer(
        model, ddp_config=DistributedDataParallelConfig(use_distributed_optimizer=True, grad_reduce_in_fp32=False),
        optimizer_config=OptimizerConfig(optimizer="adam", lr=1e-5, weight_decay=0.0, bf16=True, clip_grad=1.0,
                                         params_dtype=torch.bfloat16, use_distributed_optimizer=True))
    geom = gcfg.geometry(raw)
    deployment = gcfg.deployment_from_env()

    lengths = [int(v) for v in os.environ.get("LENGTHS", "150,37,260").split(",")]
    g = torch.Generator().manual_seed(4)
    t = max(lengths)
    ids = torch.randint(0, geom.vocab_size, (len(lengths), t), generator=g).cuda()
    targets = torch.randint(0, geom.vocab_size, (len(lengths), t), generator=g).cuda()
    mask = (torch.arange(t)[None, :] < torch.tensor(lengths)[:, None]).cuda()
    cu = torch.tensor([0] + lengths, dtype=torch.int32).cumsum(0).to(torch.int32).cuda()
    packed = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, cu_seqlens_q_padded=cu,
                             cu_seqlens_kv_padded=cu, max_seqlen_q=t, max_seqlen_kv=t)
    flat, flat_targets = ids[mask][None], targets[mask]

    def forward():
        return ddp(flat, None, None, packed_seq_params=packed)[0]

    oracle = GlmModel.load(MODEL, deployment=deployment)
    with torch.no_grad():
        want = oracle.forward_train(ids, mask).logits
        want_lp = oracle.logprobs(want, flat_targets)
        logits = forward()
        shared, head = oracle_over(ddp, geom, deployment)
        lp = head.log_probs(logits, flat_targets)
    d_logits = int((_bits(logits) != _bits(want.float())).sum())
    d_lp = int((_bits(lp) != _bits(want_lp)).sum())
    print(f"[TRAINER-CHECK] forward vs oracle: logits {d_logits} of {logits.numel()} differ; "
          f"log-probs {d_lp} of {lp.numel()} differ", flush=True)
    del oracle, want
    torch.cuda.empty_cache()

    ddp.zero_grad_buffer() if hasattr(ddp, "zero_grad_buffer") else None
    optimizer.zero_grad()
    logits = forward()
    lp_train = head.log_probs(logits, flat_targets)
    d_grad_mode = int((_bits(lp_train.detach()) != _bits(lp)).sum())
    loss = -lp_train.mean()
    loss.backward()
    model.config.finalize_model_grads_func([ddp])
    ok, grad_norm, _ = optimizer.step()
    finish_native_optimizer_step([ddp])
    print(f"[TRAINER-CHECK] grad-mode forward vs no-grad forward: {d_grad_mode} of {lp.numel()} log-probs differ; "
          f"optimizer step ok={ok} grad_norm={float(grad_norm):.6g} loss={float(loss):.6f}", flush=True)
    with torch.no_grad():
        after = head.log_probs(forward(), flat_targets)
        fresh, _ = oracle_over(ddp, geom, deployment)
        ref = fresh.forward_train(ids, mask).logits
        ref_lp = fresh.logprobs(ref, flat_targets)
    d_after = int((_bits(after) != _bits(ref_lp)).sum())
    moved = int((_bits(after) != _bits(lp)).sum())
    print(f"[TRAINER-CHECK] after the step: trainer vs a fresh model over the updated tensors: {d_after} of "
          f"{after.numel()} log-probs differ; {moved} of {after.numel()} changed by the update", flush=True)
    passed = d_logits == 0 and d_lp == 0 and d_grad_mode == 0 and d_after == 0 and moved > 0 and bool(ok)
    print("[TRAINER-CHECK] " + ("PASS" if passed else "FAIL"), flush=True)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    from isoexec.models.glm5_3_flash import graphs as _graphs

    with _graphs.oom_watch("trainer_check_gpu"):          # an out-of-memory is recorded: no capture afterwards in this process
        main()
