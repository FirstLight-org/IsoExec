"""Complete checkpoint dense FFN on real TP ranks for serving and for training.

Each arm runs in a fresh process. The serving boundary begins after mHC+RMS.
Training includes pre-MLP RMS because the native SkyRL TE FC1 fuses that norm.
Use torchrun --standalone --nproc-per-node=N for hardware results at the stated TP.
"""

import argparse
import inspect
import json
import os
import sys
from contextlib import contextmanager
from datetime import timedelta
from hashlib import sha256
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from bench_glm_flash_bf16_trainer_common import Case, native_config, native_imports, relative_errors, run_case
from safetensors import safe_open

from isoexec.models.glm5_3_flash import config, layers, parallel, seams
from isoexec.models.glm5_3_flash.bf16 import Bf16CheckpointProjections
from isoexec.schema import Axis, Placement


def checkpoint_metadata(ck, geom, layer):
    if geom.checkpoint_fp8 or geom.mlp_layers[layer] != "dense":
        raise ValueError("this benchmark requires a released BF16 dense layer")
    prefix = f"model.language_model.layers.{layer}"
    shapes = {
        "mlp.gate_proj": (geom.intermediate_size, geom.hidden),
        "mlp.up_proj": (geom.intermediate_size, geom.hidden),
        "mlp.down_proj": (geom.hidden, geom.intermediate_size),
        "post_attention_layernorm": (geom.hidden,),
    }
    for key, shape in shapes.items():
        name = f"{prefix}.{key}.weight"
        with safe_open(str(ck.root / ck.index[name]), framework="pt", device="cpu") as f:
            header = f.get_slice(name)
            if header.get_dtype() != "BF16" or tuple(header.get_shape()) != shape:
                raise ValueError(f"unexpected weight header {name}, {header.get_dtype()}, {header.get_shape()}")
    return prefix, shapes


def training_spec(geom, world, layer):
    from skyrl.backends.skyrl_train.patches.megatron.glm5_next.layer_specs import build_glm5_next_layer_spec

    cfg = native_config(native_imports(), geom, world)
    cfg.ffn_hidden_size = geom.intermediate_size
    cfg.gated_linear_unit = True
    cfg.add_bias_linear = False
    cfg.activation_func = F.silu
    cfg.activation_func_clamp_value = geom.swiglu_limit
    cfg.bias_activation_fusion = False
    cfg.use_te_activation_func = False
    cfg.num_layers = len(geom.layers)
    cfg.multi_latent_attention = True
    cfg.num_moe_experts = geom.n_routed_experts
    cfg.linear_attention_freq = [int(k == "linear_attention") for k in geom.layers]
    cfg.moe_layer_freq = [int(k == "sparse") for k in geom.mlp_layers]
    spec = build_glm5_next_layer_spec(cfg).layer_specs[layer].submodules.mlp
    return cfg, spec


@contextmanager
def distributed(args, geom):
    rank, world, local = (int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if args.role == "serving":
        from vllm.config import ModelConfig, ParallelConfig, SchedulerConfig, VllmConfig, set_current_vllm_config
        from vllm.distributed import (
            destroy_distributed_environment,
            destroy_model_parallel,
            get_tp_group,
            init_distributed_environment,
            initialize_model_parallel,
        )
        from vllm.v1.worker.workspace import init_workspace_manager

        model = ModelConfig(model=str(args.checkpoint), dtype="bfloat16", max_model_len=max(1024, max(args.rows)))
        pc = ParallelConfig(tensor_parallel_size=world, enable_expert_parallel=True)
        sc = SchedulerConfig.default_factory(
            max_model_len=model.max_model_len,
            max_num_batched_tokens=max(SchedulerConfig.DEFAULT_MAX_NUM_BATCHED_TOKENS, max(args.rows)),
        )
        cfg = VllmConfig(model_config=model, parallel_config=pc, scheduler_config=sc)
        if cfg.parallel_config.use_sequence_parallel_moe:
            raise ValueError("the single-engine serving control expects one DP replica per TP group")
        with set_current_vllm_config(cfg):
            init_distributed_environment(world, rank, "env://", local)
            initialize_model_parallel(world)
            init_workspace_manager(device)
            try:
                yield device, get_tp_group().device_group, cfg
            finally:
                destroy_model_parallel()
                destroy_distributed_environment()
    else:
        dist.init_process_group("nccl", timeout=timedelta(minutes=8))
        state = native_imports()["parallel"] if args.arm == "native" else None
        try:
            if state:
                state.initialize_model_parallel(tensor_model_parallel_size=world)
            yield device, state.get_tensor_model_parallel_group() if state else dist.group.WORLD, None
        finally:
            if state and state.model_parallel_is_initialized():
                state.destroy_model_parallel()
            dist.destroy_process_group()


def weights(ck, prefix):
    w = ck.mlp(prefix + ".mlp")
    return w.gate.master, w.up.master, w.down.master, ck.get(prefix + ".post_attention_layernorm.weight")


def build(args, geom, prefix, full, group, cfg, device):
    gate, up, down, norm = full
    world, rank = dist.get_world_size(group), dist.get_rank(group)
    width = gate.shape[0] // world
    shard = slice(rank * width, (rank + 1) * width)
    training = args.role == "trainer"
    if args.arm == "isoexec":
        from isoexec.models.glm5_3_flash.attention import _rms

        one, tp = Axis(1, 0), Axis(world, rank, group)
        placement = Placement(tp, one, one, one, tp, one, "trainer" if training else "engine", 8, "fp32")
        provider = Bf16CheckpointProjections(placement, 8, args.target_batch)
        local = tuple(
            x.detach().contiguous().requires_grad_(training) for x in (gate[shard], up[shard], down[:, shard], norm)
        )
        w = seams.MlpWeights(
            *(
                seams.ProjWeight(p, name=f"{prefix}.mlp.{key}_proj", shards=world if key == "down" else 1)
                for key, p in zip(("gate", "up", "down"), local)
            )
        )
        transport = parallel.DistTp(group) if world > 1 else None

        def forward(x):
            if training:
                x = _rms(x, local[3], geom.rms_norm_eps)
            return provider.mlp(x, w, transport)

        return forward, local, "Bf16CheckpointProjections.mlp + policy row_linear"
    if training:
        ncfg, spec = training_spec(geom, world, args.layer)
        from megatron.core.process_groups_config import ProcessGroupCollection

        groups = ProcessGroupCollection.use_mpu_process_groups()
        if groups.tp is not group:
            raise RuntimeError("native FFN's Megatron rank group does not match the measured TP group")
        mod = spec(config=ncfg, ffn_hidden_size=geom.intermediate_size, pg_collection=groups, is_mtp_layer=False)
        fc1, fc2 = mod.linear_fc1, mod.linear_fc2
        with torch.no_grad():
            fc1.weight.copy_(torch.cat((gate[shard], up[shard])))
            fc1.layer_norm_weight.copy_(norm)
            fc2.weight.copy_(down[:, shard])

        def forward(x):
            return mod(x.unsqueeze(1))[0].squeeze(1)

        return (
            forward,
            (fc1.weight, fc2.weight, fc1.layer_norm_weight),
            type(fc1).__name__ + " + " + type(fc2).__name__,
        )
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.glm5next.common.model import Glm5NextMLP
    from vllm.utils.torch_utils import set_default_torch_dtype

    with set_default_torch_dtype(torch.bfloat16), torch.device(device):
        mod = Glm5NextMLP(
            geom.hidden, geom.intermediate_size, "silu", prefix=prefix + ".mlp", swiglu_limit=geom.swiglu_limit
        ).eval()
    for idx, operand in enumerate((gate, up)):
        p = mod.gate_up_proj.weight
        p.weight_loader(p, operand, idx)
    p = mod.down_proj.weight
    p.weight_loader(p, down)
    process_weights_after_loading(mod, cfg.model_config, device)
    return mod, (), type(mod).__name__ + "/" + type(mod.gate_up_proj.quant_method).__name__


def reference(seed, n, geom, full, rank, world, native_sp, training, dev):
    # Separate fixed seeds from the row count, allowing the same inputs at different packing lengths.
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(n, geom.hidden, device=dev, generator=gen).bfloat16()
    x[::19] *= 8
    x[1::23].zero_()
    dy = torch.randn(
        (n, geom.hidden), device=dev, generator=torch.Generator(device=dev).manual_seed(seed + 1)
    ).bfloat16()
    row = slice(rank * n // world, (rank + 1) * n // world) if native_sp else slice(None)
    shard = slice(rank * (geom.intermediate_size // world), (rank + 1) * (geom.intermediate_size // world))
    # Construct this oracle before installing the IsoExec ATen CUDA override.
    with torch.enable_grad():
        xx, gate, up, down, norm = [v.detach().float().requires_grad_(training) for v in (x, *full)]
        h = xx
        if training:
            h = (
                ((h * torch.rsqrt(h.square().mean(-1, keepdim=True) + geom.rms_norm_eps)).bfloat16().float() * norm)
                .bfloat16()
                .float()
            )
        g = F.linear(h, gate).bfloat16().float()
        u = F.linear(h, up).bfloat16().float()
        act = (F.silu(g.clamp_max(geom.swiglu_limit)) * u.clamp(-geom.swiglu_limit, geom.swiglu_limit)).bfloat16()
        y = F.linear(act.float(), down).bfloat16()
        targets = [y[row].detach().clone()]
        if training:
            dx, dg, du, dd, dn = torch.autograd.grad(y, (xx, gate, up, down, norm), dy)
            targets.extend(
                v.detach().clone(memory_format=torch.contiguous_format)
                for v in (dx[row], dg[shard], du[shard], dd[:, shard], dn)
            )
    return x[row].contiguous().requires_grad_(training), dy[row].contiguous(), targets


def train(args, forward, params, group, x, dy, want, provider, occupied):
    def oracle(y, grads):
        dx, *w = grads
        if args.arm == "native":
            gu, down, norm = w
            gate, up = gu.chunk(2)
            if dist.get_world_size(group) > 1:
                # Native SP leaves the norm's sequence-local partial until finalization. Complete
                # that one small tensor for the oracle only. The timed boundary ends at backward.
                norm = norm.float().clone()
                dist.all_reduce(norm, group=group)
        else:
            gate, up, down, norm = w
        return {
            k: relative_errors(v, target)
            for k, v, target in zip(
                ("output", "dx", "dGate", "dUp", "dDown", "dNorm"), (y, dx, gate, up, down, norm), want, strict=True
            )
        }

    case = Case(lambda: forward(x), (x, *params), dy, oracle, provider)
    proof = {}
    if args.arm == "isoexec":
        def evaluate():
            y = case.forward()
            return (y.detach(), *torch.autograd.grad(y, case.inputs, dy))

        names = ("output", "dx", "dGate", "dUp", "dDown", "dNorm")
        current = evaluate()

        def check_all(producer, outputs):
            counts = {}
            for name, observed, expected in zip(names, current, outputs, strict=True):
                if not torch.equal(observed.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)):
                    raise AssertionError(f"{producer} differs on {name}")
                counts[name] = expected.numel()
            return counts

        proof["repeat_equal_elements_per_rank"] = check_all("repeat", evaluate())
        from unittest.mock import patch

        prior = sha256(inspect.getsource(seams.Bf16MasterProjections._swiglu).encode()).hexdigest()
        if prior != "9024a0c47c857a40ba588a6f7f540290ff2b92cf36cc208625301431c3f17aed":
            raise AssertionError("frozen BF16 activation source has changed")
        with patch("isoexec.ops.moe.shared.clamped_rows.swiglu_parts_training", seams.Bf16MasterProjections._swiglu):
            proof["prior_activation_equal_elements_per_rank"] = check_all("prior BF16 block", evaluate())
        proof["prior_activation_source_sha256"] = prior
        del current
    return {**proof, **run_case(case, args.rounds, group, occupied=occupied)}


def serve(args, forward, x, want, cfg, group, device):
    from bench_glm_flash_ep_layer import measure
    from vllm.distributed.parallel_state import graph_capture
    from vllm.forward_context import set_forward_context

    with torch.inference_mode(), set_forward_context(None, cfg, num_tokens=len(x)):
        y = forward(x)
        torch.cuda.synchronize()
        errors = relative_errors(y, want[0])
        error = torch.tensor(errors["relative_l2"], device=device)
        dist.all_reduce(error, op=dist.ReduceOp.MAX, group=group)
        finite = torch.isfinite(y).all().to(torch.int32)
        dist.all_reduce(finite, op=dist.ReduceOp.MIN, group=group)
        if not finite.item() or not torch.isfinite(error) or error.item() >= 0.04:
            raise AssertionError(errors)
        if not torch.equal(y.view(torch.int16), forward(x).view(torch.int16)):
            raise AssertionError("repeat forward differs")
        funcs = {"eager": lambda: forward(x)}
        if args.graph:
            if args.arm == "isoexec":
                from isoexec.models.glm5_3_flash import graphs

                with graphs.capture() as graph:
                    captured = forward(x)
            else:
                graph = torch.cuda.CUDAGraph()
                with graph_capture(device) as gc, torch.cuda.graph(graph, stream=gc.stream):
                    captured = forward(x)
            graph.replay()
            torch.cuda.synchronize()
            if not torch.equal(captured.view(torch.int16), y.view(torch.int16)):
                raise AssertionError("eager and graph output differ")
            funcs["graph"] = graph.replay
        times, raw, clean = measure(
            funcs, args.rounds, args.replays, {"isoexec": os.getenv("ISOEXEC_GLM53_EP_OVERLAP", "dispatch_dense")}
        )
    return {
        "max_rank_median_us": times,
        "max_rank_samples_us": raw,
        "clean": clean,
        "max_rank_oracle_relative_l2": error.item(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--arm", required=True, choices=("native", "isoexec"))
    p.add_argument("--skyrl-source", type=Path, help="pinned SkyRL checkout used for the trainer")
    p.add_argument("--role", required=True, choices=("trainer", "serving"))
    p.add_argument("--rows", type=int, nargs="+", default=[36, 124, 132, 388, 644, 1024, 1536])
    p.add_argument("--seeds", type=int, nargs="+", default=[827, 11887])
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--target-batch", type=int, default=128)
    p.add_argument("--expect-tp", type=int, default=1)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--replays", type=int, default=5)
    p.add_argument("--graph", action="store_true")
    p.add_argument("--check-host", action="store_true")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.skyrl_source:
        sys.path[:0] = [str(a.skyrl_source.resolve()), str((a.skyrl_source / "skyrl-gym").resolve())]
    raw = (a.checkpoint / "config.json").read_bytes()
    geom = config.geometry(json.loads(raw))
    ck = layers.Checkpoint(a.checkpoint)
    prefix, shapes = checkpoint_metadata(ck, geom, a.layer)
    if a.expect_tp not in (1, 2, 4, 8) or min(*a.rows, a.rounds, a.replays, a.target_batch) < 1:
        p.error("invalid geometry or repetition count")
    if a.role == "trainer" and any(n % a.expect_tp for n in a.rows):
        p.error("choose global rows divisible by TP for the matched native SP trainer")
    if a.check_host:
        if a.role == "trainer":
            from unittest.mock import patch

            from megatron.core import parallel_state

            # The static 45-layer spec uses the PP rank to select local layers. No groups or devices
            # exist for --check-host. The measured path always receives the true Megatron PP group.
            with patch.object(parallel_state, "get_pipeline_model_parallel_rank", return_value=0):
                cfg, spec = training_spec(geom, a.expect_tp, a.layer)
            inspect.signature(spec).bind(
                config=cfg, ffn_hidden_size=geom.intermediate_size, pg_collection=object(), is_mtp_layer=False
            )
            print(spec)
        else:
            from vllm.models.glm5next.common.model import Glm5NextMLP

            print(Glm5NextMLP.__module__)
        print(
            json.dumps(
                {
                    "prefix": prefix,
                    "weight_shapes": shapes,
                    "tp": a.expect_tp,
                    "target_batch": a.target_batch,
                    "global_rows": a.rows,
                    "seeds": a.seeds,
                }
            )
        )
        return
    if not a.output or a.expect_tp != int(os.environ.get("WORLD_SIZE", "0")):
        p.error("--output and a torchrun WORLD_SIZE matching --expect-tp are required")
    torch.backends.cuda.matmul.allow_tf32 = False
    with distributed(a, geom) as (device, group, cfg):
        from bench_glm_flash_bindings import BenchmarkBindings

        from isoexec.ops.collectives import node_local

        world, rank = dist.get_world_size(group), dist.get_rank(group)
        devices = [None] * world
        dist.all_gather_object(
            devices,
            {"host": node_local.host_identity(), "uuid": node_local.device_identity()[0], "rank": rank},
            group=group,
        )
        if not all(v["uuid"] for v in devices) or len({v["uuid"] for v in devices}) != world:
            raise RuntimeError(f"physical TP needs {world} unique devices: {devices}")
        full = weights(ck, prefix)
        ck.close()
        bindings = BenchmarkBindings()
        forward, params, provider = build(a, geom, prefix, full, group, cfg, device)
        record = {
            "checkpoint_index_sha256": sha256((ck.root / "model.safetensors.index.json").read_bytes()).hexdigest(),
            "arm": a.arm,
            "role": a.role,
            "layer": a.layer,
            "provider": provider,
            "devices": devices,
            "tp": world,
            "scope": "full dense FFN" if a.role == "serving" else "pre-MLP RMS + dense FFN, eager forward and adjoint",
            "config_sha256": sha256(raw).hexdigest(),
            "target_batch": a.target_batch,
            "inputs": "seeded synthetic BF16",
            "runs": [],
        }
        if a.role == "trainer" and a.arm == "native":
            from skyrl.backends.skyrl_train.patches.megatron.glm5_next import layer_specs

            source = Path(layer_specs.__file__).resolve()
            if a.skyrl_source and not source.is_relative_to(a.skyrl_source.resolve()):
                raise RuntimeError(f"loaded unexpected SkyRL layer factory from {source}")
            record["skyrl_layer_spec"] = {"path": str(source), "sha256": sha256(source.read_bytes()).hexdigest()}
        occupied = None
        if a.role == "trainer":
            from bench_glm_flash_sparse import device_occupancy

            occupied = device_occupancy()
        for seed in a.seeds:
            for n in a.rows:
                bindings.native()
                x, dy, ref = reference(
                    seed,
                    n,
                    geom,
                    full,
                    rank,
                    world,
                    a.role == "trainer" and a.arm == "native" and world > 1,
                    a.role == "trainer",
                    device,
                )
                if a.arm == "isoexec":
                    bindings.isoexec()
                if a.role == "serving":
                    result = serve(a, forward, x, ref, cfg, group, device)
                else:
                    result = train(a, forward, params, group, x, dy, ref, provider, occupied)
                if rank == 0:
                    record["runs"].append(
                        dict(rows=n, seed=seed, oracle_elements_on_rank0=[v.numel() for v in ref], **result)
                    )
                    a.output.parent.mkdir(parents=True, exist_ok=True)
                    a.output.write_text(json.dumps(record, indent=2) + "\n")
                    print(a.role, a.arm, "TP", world, n, seed, flush=True)


if __name__ == "__main__":
    main()
