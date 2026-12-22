"""Driver-side argument checks and the SGLang registration hook, with the model build replaced."""

import json
from types import SimpleNamespace

import pytest

from isoexec.integrations.slime import config


def _args(**overrides):
    values = dict(
        context_parallel_size=1, allgather_cp=False, sequence_parallel=False, expert_model_parallel_size=1,
        virtual_pipeline_model_parallel_size=None, use_rollout_logprobs=False, rollout_top_p=1.0, rollout_top_k=-1,
        rollout_temperature=1.0, fp16=False, load=None, hf_checkpoint="/models/x", use_kl_loss=False, kl_coef=0,
        ref_load=None, partial_rollout=False, use_routing_replay=False, use_rollout_routing_replay=False,
        update_weight_mode="full", update_weight_transport="nccl",
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_a_supported_mesh_is_not_refused():
    assert config._refuse(_args()) == []
    assert config._refuse(_args(context_parallel_size=2, load="/models/x")) == []


def _cp_moe_args(**overrides):
    values = dict(tensor_model_parallel_size=2, sequence_parallel=True, context_parallel_size=2,
                  expert_model_parallel_size=4, expert_tensor_parallel_size=1, pipeline_model_parallel_size=1,
                  data_parallel_size=1)
    return _args(**{**values, **overrides})


def test_prepare_args_keeps_the_trainer_and_engine_moe_meshes(tmp_path):
    (tmp_path / "config.json").write_text('{"architectures": ["Qwen3_5MoeForConditionalGeneration"]}')
    args = _cp_moe_args(
        hf_checkpoint=str(tmp_path), isoexec_model_package="isoexec.models.qwen3_5_moe",
        sglang_tp_size=4, sglang_ep_size=4, sglang_max_running_requests=48, sglang_context_length=4096,
        data_pad_size_multiplier=128, use_dynamic_batch_size=True, max_tokens_per_gpu=4096,
        isoexec_gate_dir=str(tmp_path / "receipts"), isoexec_overlap=True, isoexec_max_optimizer_steps=None,
        isoexec_verify_weights=False, isoexec_full_logprobs=False, isoexec_fault=None,
        rollout_env_vars={}, train_env_vars={},
    )
    config.prepare_args(args)
    assert args.sequence_parallel
    assert (args.tensor_model_parallel_size, args.context_parallel_size, args.expert_model_parallel_size) == (2, 2, 4)
    assert (args.sglang_tp_size, args.sglang_ep_size) == (4, 4)


@pytest.mark.parametrize("overrides", [
    {"expert_model_parallel_size": 1, "expert_tensor_parallel_size": 2},
    {"tensor_model_parallel_size": 1, "sequence_parallel": False, "expert_model_parallel_size": 2},
    {"data_parallel_size": 2, "expert_model_parallel_size": 8},
])
def test_cp2_with_sp_or_ep(overrides):
    assert config._refuse(_cp_moe_args(**overrides)) == []


@pytest.mark.parametrize("overrides, reason", [
    ({"allgather_cp": True}, "allgather_cp"),
    ({"tensor_model_parallel_size": 1, "expert_model_parallel_size": 2}, "sequence_parallel"),
    ({"sequence_parallel": False}, "sequence_parallel"),
    ({"expert_model_parallel_size": 8}, "expert_model_parallel_size=8 must divide"),
    ({"expert_tensor_parallel_size": 2}, "expert_tensor_parallel_size"),
    ({"pipeline_model_parallel_size": 2}, "pipeline_model_parallel_size"),
])
def test_cp_moe_mesh_refusals(overrides, reason):
    refusals = config._refuse(_cp_moe_args(**overrides))
    assert len(refusals) == 1 and refusals[0].startswith(reason)


def test_cp2_predictor_rows_match_slime_slices(monkeypatch):
    """A padded pack with responses crossing zigzag cuts and a sample seen by only one CP rank."""
    cp_utils = pytest.importorskip("slime.backends.megatron_utils.cp_utils")
    import torch
    from megatron.core import mpu
    from isoexec.integrations.slime.prescore import _owned_predictors

    totals, responses = [5, 8, 11], [1, 7, 8]
    monkeypatch.setattr(mpu, "get_context_parallel_world_size", lambda: 2)
    seen = []
    for rank in range(2):
        monkeypatch.setattr(mpu, "get_context_parallel_rank", lambda rank=rank: rank)
        expected_rows, expected_owners = [], []
        offset = 0
        for sample, (total, response) in enumerate(zip(totals, responses, strict=True)):
            # The final prompt token predicts response position zero. Exclude padding and the last token.
            indices = torch.arange(total) - (total - response - 1)
            local = cp_utils.slice_with_cp(indices, -1)
            expected_rows.extend(offset + i for i, j in enumerate(local.tolist()) if 0 <= j < response)
            positions = cp_utils.slice_log_prob_with_cp(list(range(response)), total, response)
            expected_owners.extend((sample, j) for j in positions)
            offset += len(local)
        rows, owners = _owned_predictors(totals, responses)
        assert rows == expected_rows
        assert owners == expected_owners
        seen.extend(owners)
    assert sorted(seen) == [(sample, j) for sample, length in enumerate(responses) for j in range(length)]


@pytest.mark.parametrize("overrides, reason", [
    ({"context_parallel_size": 4}, "context_parallel_size>2"),
    ({"use_rollout_logprobs": True}, "use_rollout_logprobs"),
    ({"rollout_top_p": 0.9}, "top-p/top-k"),
    ({"rollout_temperature": 0.7}, "rollout_temperature"),
    ({"load": "/models/other"}, "--load other than --hf-checkpoint"),
    ({"partial_rollout": True}, "partial_rollout"),
    ({"update_weight_transport": "disk"}, "weight sync"),
    ({"update_weight_mode": "delta"}, "weight sync"),
    ({"sglang_dp_size": 2}, "sglang_dp_size"),
])
def test_unsupported_settings_are_refused_by_name(overrides, reason):
    refusals = config._refuse(_args(**overrides))
    assert len(refusals) == 1 and refusals[0].startswith(reason)


@pytest.mark.parametrize("gdn, radix, expected", [(True, True, 1), (False, True, 0), (True, False, 0)])
def test_sglang_init_registers_mamba_state_only_for_cached_gdn_models(monkeypatch, gdn, radix, expected):
    import isoexec.nn
    from isoexec.compiler.source import ModelSource
    from isoexec.runtimes.sglang import registration

    calls = []
    layer = object.__new__(isoexec.nn.GDN) if gdn else object()
    monkeypatch.setattr(ModelSource, "build_meta", lambda self, raw: SimpleNamespace(modules=lambda: [layer]))
    monkeypatch.setattr(registration, "register_linear_attn_spec", lambda: calls.append(1))
    override = {"isoexec": {"model_source": {"package": "isoexec.models.qwen3_5"}, "raw_model_config": {}}}
    config.sglang_init({"json_model_override_args": json.dumps(override), "disable_radix_cache": not radix})
    assert len(calls) == expected


def test_sglang_init_leaves_other_models_alone():
    config.sglang_init({"json_model_override_args": "{}"})
    config.sglang_init({})


def _slime_parser():
    """slime's own argument registration (without Megatron's parser)."""
    import argparse

    pytest.importorskip("slime")
    from slime.utils.arguments import get_slime_extra_args_provider

    parser = argparse.ArgumentParser()
    get_slime_extra_args_provider()(parser)
    if not any(action.dest == "custom_sglang_init_path" for action in parser._actions):
        from slime.backends.sglang_utils.arguments import add_sglang_arguments

        add_sglang_arguments(parser)
    return parser


def test_pinned_slime_options_exist_under_the_names_prepare_args_sets():
    import inspect

    parser = _slime_parser()
    defaults = {action.dest: action.default for action in parser._actions}
    # The two opt-in hooks prepare_args turns on, and the settings it reads or overrides.
    assert defaults["update_weight_use_session"] is False
    assert defaults["custom_sglang_init_path"] is None
    assert defaults["update_weight_mode"] == "full" and defaults["update_weight_transport"] == "nccl"
    for name in ("rollout_env_vars", "train_env_vars", "force_recompute_log_probs", "flush_cache_interval"):
        assert name in defaults, name
    source = inspect.getsource(config.prepare_args)
    for name in ("update_weight_use_session", "custom_sglang_init_path", "rollout_env_vars", "train_env_vars",
                 "force_recompute_log_probs", "flush_cache_interval"):
        assert f"args.{name} = " in source, name
    assert config._refuse(_args(**{k: defaults[k] for k in ("update_weight_mode", "update_weight_transport")})) == []


def test_slime_resolves_the_init_path_and_accepts_a_weight_source(monkeypatch):
    import inspect

    pytest.importorskip("slime")
    from slime.backends.megatron_utils.update_weight import create_weight_updater
    from slime.backends.sglang_utils import runtime

    seen = []
    monkeypatch.setattr(config, "sglang_init", seen.append)
    server_args = {"model_path": "/models/x"}
    runtime.run_custom_init(config.SGLANG_INIT_PATH, server_args)
    assert seen == [server_args]
    parameters = inspect.signature(create_weight_updater).parameters
    assert parameters["weight_source"].kind is inspect.Parameter.KEYWORD_ONLY
    # slime refuses a weight source on any other mode or transport before it builds an updater.
    args = SimpleNamespace(update_weight_mode="full", update_weight_transport="disk", colocate=True)
    with pytest.raises(ValueError, match="weight_source requires"):
        create_weight_updater(args, [], lambda: {}, model_name="m", quantization_config=None, weight_source=object())


def test_the_actor_overrides_hooks_slime_declares():
    """slime's actor module needs Megatron to import; its hook signatures are read from the source."""
    import ast
    from pathlib import Path

    slime = pytest.importorskip("slime")
    root = Path(slime.__file__).parent

    def methods(path, cls):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        node = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == cls)
        return {f.name: [a.arg for a in f.args.args] for f in node.body if isinstance(f, ast.FunctionDef)}

    host = methods(root / "backends/megatron_utils/actor.py", "MegatronTrainRayActor")
    ours = methods(Path(config.__file__).with_name("actor.py"), "IsoExecMegatronTrainRayActor")
    for name in ("initialize_model_and_optimizer", "create_weight_updater", "before_optimizer_step",
                 "after_optimizer_step"):
        assert host[name] == ours[name], name
    train = ast.parse((root.parent / "train.py").read_text(encoding="utf-8"))
    main = next(n for n in train.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    assert [a.arg for a in main.args.args] == ["args", "restore_plan", "actor_cls"]


def test_sglang_init_registers_the_native_arch_before_real_server_args(monkeypatch, tmp_path):
    """The real hook on SGLang's registry, then SGLang's own ServerArgs from the pinned settings."""
    pytest.importorskip("sglang")
    import isoexec.nn
    from isoexec.compiler.source import ModelSource
    from isoexec.runtimes.sglang.registration import NATIVE_ARCH, server_settings
    from sglang.srt.configs import linear_attn_model_registry as registry
    from sglang.srt.server_args import ServerArgs

    monkeypatch.setattr(registry, "_LINEAR_ATTN_MODEL_REGISTRY", list(registry._LINEAR_ATTN_MODEL_REGISTRY),
                        raising=False)
    raw = {"architectures": ["Qwen3_5ForConditionalGeneration"]}
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    settings = server_settings({"package": "isoexec.models.qwen3_5"}, raw, max_running_requests=8,
                               capture_max_tokens=64, radix_cache=True, chunked_prefill_size=8192)
    server_args = {"model_path": str(tmp_path), **settings}
    monkeypatch.setattr(ModelSource, "build_meta",
                        lambda self, raw: SimpleNamespace(modules=lambda: [object.__new__(isoexec.nn.GDN)]))
    config.sglang_init(server_args)
    spec = registry.get_linear_attn_spec_by_arch(NATIVE_ARCH)
    assert spec is not None and spec.uses_mamba_radix_cache and spec.support_mamba_cache_extra_buffer
    resolved = ServerArgs(**server_args)
    assert resolved.mamba_radix_cache_strategy == "extra_buffer" and not resolved.disable_radix_cache


def test_native_example_enables_sglang_weight_update_session(tmp_path):
    """Unpatched SGLang 0.5.23 rejects tensor updates outside a session."""
    import os
    import shlex
    import subprocess
    from pathlib import Path

    script = Path(__file__).resolve().parents[4] / "examples/slime/run_native.sh"
    model_args = tmp_path / "model.sh"
    model_args.write_text("MODEL_ARGS=()\n")
    env = dict(os.environ, DRY_RUN="1", SLIME_ROOT=str(tmp_path), MODEL_ARGS_SCRIPT=str(model_args),
               MODEL_PATH=str(tmp_path / "model"), TRAIN_FILE=str(tmp_path / "train.parquet"), RUN_DIR=str(tmp_path))
    command = subprocess.check_output(["bash", str(script)], text=True, env=env)
    assert "--update-weight-use-session" in shlex.split(command)
