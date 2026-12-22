"""Compare the slime launchers' shell arguments without importing slime, Ray or CUDA."""

import os
from pathlib import Path
import shlex
import subprocess

import pytest

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/slime"


@pytest.fixture
def launch_env(tmp_path: Path) -> dict[str, str]:
    models = tmp_path / "scripts/models"
    models.mkdir(parents=True)
    (models / "qwen3.5-0.8B.sh").write_text("MODEL_ARGS=(--num-layers 24)\n")
    (models / "qwen3.5-35B-A3B.sh").write_text("MODEL_ARGS=(--num-experts 256 --moe-permute-fusion)\n")
    return dict(PATH=os.environ["PATH"], SLIME_ROOT=str(tmp_path), DRY_RUN="1",
                MODEL_PATH="/models/local model", TRAIN_FILE="/data/train.parquet", RUN_DIR=str(tmp_path / "run"))


def command(variant: str, env: dict[str, str], *extra: str) -> list[str]:
    launch = subprocess.run(["bash", EXAMPLE / f"run_{variant}.sh", *extra], env=env,
                            capture_output=True, text=True, check=True)
    assert not Path(env["RUN_DIR"]).exists()
    return shlex.split(launch.stdout)


def value(cmd: list[str], flag: str) -> str:
    assert cmd.count(flag) == 1
    return cmd[cmd.index(flag) + 1]


@pytest.mark.parametrize("variant", ["isoexec", "native"])
def test_defaults(launch_env: dict[str, str], variant: str):
    cmd = command(variant, launch_env)
    assert value(cmd, "--actor-num-gpus-per-node") == value(cmd, "--num-gpus-per-node") == "1"
    assert value(cmd, "--num-rollout") == value(cmd, "--num-steps-per-rollout") == "2"
    assert value(cmd, "--custom-rm-path") == "gsm8k_reward.gsm8k_reward"
    assert "--rm-type" not in cmd and "--reward-key" not in cmd
    assert "--sequence-parallel" not in cmd
    assert "--no-offload-train" in cmd and "--no-offload-rollout" in cmd
    assert "--isoexec-full-logprobs" not in cmd


def test_moe_launchers_share_the_same_workload(launch_env: dict[str, str]):
    env = dict(launch_env, MODEL_ARGS_SCRIPT=launch_env["SLIME_ROOT"] + "/scripts/models/qwen3.5-35B-A3B.sh",
               ISOEXEC_MODEL_PACKAGE="isoexec.models.qwen3_5_moe", NUM_GPUS="4", TRAINER_TP="2", TRAINER_CP="2",
               TRAINER_EP="4", TRAINER_ETP="1", ENGINE_GPUS="4", ENGINE_EP="4", NUM_ROLLOUT="1",
               NUM_STEPS_PER_ROLLOUT="1", QWEN_GDN_IMPLEMENTATION="megatron", QWEN_GDN_BACKEND="fla",
               MAX_RUNNING_REQUESTS="48", CONTEXT_LENGTH="4096", RM_TYPE="dapo")
    extra = ["--reward-key", "score", "--offload-rollout", "--optimizer-cpu-offload", "--save", "/path with spaces"]
    native = command("native", env, *extra)
    iso = command("isoexec", env, *extra)
    assert native[:2] == ["python", "train.py"]
    assert iso[:3] == ["python", "-m", "isoexec.integrations.slime.train"]
    assert native[-len(extra):] == iso[-len(extra):] == extra
    assert native[2:-len(extra)] == iso[3:iso.index("--isoexec-model-package")]
    assert value(iso, "--isoexec-model-package") == env["ISOEXEC_MODEL_PACKAGE"]
    assert "--no-offload-rollout" not in native and "--no-offload-train" in native
    assert "--custom-rm-path" not in native and value(native, "--rm-type") == "dapo"
    assert value(native, "--reward-key") == "score"
    assert "--moe-permute-fusion" in native and "--sequence-parallel" in native
    assert "--force-recompute-log-probs" in native and "--update-weight-use-session" in native
    assert Path(value(native, "--sglang-python-executable")).is_absolute()
    for flag, expected in {
        "--num-gpus-per-node": "4", "--actor-num-gpus-per-node": "4", "--num-steps-per-rollout": "1",
        "--num-rollout": "1", "--tensor-model-parallel-size": "2", "--context-parallel-size": "2",
        "--expert-model-parallel-size": "4", "--expert-tensor-parallel-size": "1",
        "--rollout-num-gpus-per-engine": "4", "--sglang-ep-size": "4", "--qwen-gdn-implementation": "megatron",
        "--qwen-gdn-backend": "fla", "--sglang-page-size": "16", "--sglang-sampling-backend": "pytorch",
        "--sglang-attention-backend": "triton", "--sglang-max-running-requests": "48",
        "--sglang-cuda-graph-max-bs-decode": "48", "--sglang-context-length": "4096",
        "--sglang-max-prefill-tokens": "8192", "--sglang-mamba-radix-cache-strategy": "extra_buffer",
    }.items():
        assert value(native, flag) == expected


def test_check_and_custom_reward(launch_env: dict[str, str]):
    env = dict(launch_env, CHECK="1", MAX_OPTIMIZER_STEPS="1", CUSTOM_RM_PATH="rewards.custom")
    cmd = command("isoexec", env, "--offload")
    assert "--no-offload-train" not in cmd and "--no-offload-rollout" not in cmd
    assert value(cmd, "--custom-rm-path") == "rewards.custom"
    assert "--isoexec-full-logprobs" in cmd and "--isoexec-verify-weights" in cmd
    assert value(cmd, "--isoexec-max-optimizer-steps") == "1"


@pytest.mark.parametrize("variant", ["isoexec", "native"])
@pytest.mark.parametrize("rollouts, updates_per_rollout", [(1, 1), (50, 1), (25, 2), (120, 1)])
@pytest.mark.parametrize("stateless", [False, True], ids=["adam", "stateless-adam"])
def test_launchers_preserve_requested_training_length_and_optimizer(
    launch_env: dict[str, str], variant: str, rollouts: int, updates_per_rollout: int, stateless: bool,
) -> None:
    env = dict(
        launch_env, NUM_ROLLOUT=str(rollouts), NUM_STEPS_PER_ROLLOUT=str(updates_per_rollout),
        NUM_GPUS="4", TRAINER_TP="2", TRAINER_CP="2", TRAINER_EP="4", TRAINER_ETP="1",
        ENGINE_GPUS="4", ENGINE_EP="4", ISOEXEC_MODEL_PACKAGE="isoexec.models.qwen3_5_moe",
        MODEL_ARGS_SCRIPT=launch_env["SLIME_ROOT"] + "/scripts/models/qwen3.5-35B-A3B.sh",
    )
    optimizer_args = ["--use-stateless-adam", "--no-save-optim"] if stateless else []
    cmd = command(variant, env, "--offload-rollout", *optimizer_args)
    assert int(value(cmd, "--num-rollout")) == rollouts
    assert int(value(cmd, "--num-steps-per-rollout")) == updates_per_rollout
    assert value(cmd, "--optimizer") == "adam"
    assert cmd.count("--use-stateless-adam") == int(stateless)
    assert cmd.count("--no-save-optim") == int(stateless)
    assert "--isoexec-max-optimizer-steps" not in cmd
    assert "--no-offload-rollout" not in cmd


@pytest.mark.parametrize("variant", ["isoexec", "native"])
def test_ambiguous_reward_fails_before_launch(launch_env: dict[str, str], variant: str):
    with pytest.raises(subprocess.CalledProcessError) as caught:
        command(variant, dict(launch_env, RM_TYPE="dapo", CUSTOM_RM_PATH="rewards.custom"))
    assert "RM_TYPE or CUSTOM_RM_PATH" in caught.value.stderr
