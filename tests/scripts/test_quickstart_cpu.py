"""Exercise the one-GPU examples' tracking options without starting Ray or contacting W&B."""

import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
VERL = EXAMPLES / "verl_mrv2"
TRACKING = ("WANDB_API_KEY", "WANDB_ENTITY", "WANDB_PROJECT")


@pytest.mark.parametrize("missing", TRACKING)
def test_wandb_requires_explicit_settings_before_launch(tmp_path, missing):
    env = dict(PATH=os.environ["PATH"], CASE="1", MODEL_PATH="model", FIXTURE_DIR="data", RUN_DIR=str(tmp_path),
               ATTEMPT_ID="test", VERL_ROOT="verl", DRY_RUN="1")
    env.update({key: "example" for key in TRACKING if key != missing})
    for command in ([sys.executable, EXAMPLES / "run_tiny.py"], ["bash", VERL / "run_case.sh"]):
        result = subprocess.run([*command, "--wandb"], env=env, capture_output=True, text=True)
        assert result.returncode != 0 and missing in result.stderr


@pytest.mark.parametrize("online", [False, True])
def test_skyrl_logging_is_opt_in(tmp_path, monkeypatch, online):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    run_tiny = importlib.import_module("run_tiny")
    env = dict(WANDB_API_KEY="test-credential", WANDB_ENTITY="example", WANDB_PROJECT="example-project")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(sys, "argv", ["run_tiny.py", "--root", str(tmp_path)] + (["--wandb"] if online else []))
    monkeypatch.setattr(run_tiny, "runtime", lambda root: (env, Path(sys.executable), root))
    monkeypatch.setattr(run_tiny, "download_model", lambda python, env: tmp_path)
    with patch.object(run_tiny.subprocess, "run") as launch:
        launch.return_value.returncode = 0
        assert run_tiny.main() == 0
    args = launch.call_args.args[0]
    assert ('trainer.logger="wandb"' if online else 'trainer.logger="console"') in args
    assert ('trainer.project_name="example-project"' in args) == online
    assert env["WANDB_API_KEY"] not in " ".join(args)


@pytest.mark.parametrize("terminal", [{"wandb": False}, {"wandb": True}, {}], ids=["local", "online", "legacy"])
def test_verl_receipt_requires_tracking_only_for_online_and_legacy_runs(tmp_path, terminal):
    records = tmp_path / "evidence/receipts"
    records.mkdir(parents=True)
    (records / "terminal.json").write_text(json.dumps({"exit_code": 0, **terminal}))
    out = tmp_path / "receipt.json"
    subprocess.run([sys.executable, VERL / "collect_receipt.py", "--case", "1", "--run-dir", tmp_path,
                    "--out", out], check=True, capture_output=True)
    receipt = json.loads(out.read_text())
    assert ("wandb_run_url" in receipt["items"]) == terminal.get("wandb", True)
    assert receipt["passed"] is False  # A launch without comparison evidence cannot pass.


@pytest.mark.parametrize("steps, expected, batch, mini", [
    (None, None, 4, None), ("null", None, 4, None), ("1", 1, 4, None), ("3", 3, 4, None),
    ("1", 1, 4, 2), ("1", 1, 3, 2), ("2", 2, 3, None),
])
def test_verl_case_three_dry_run_uses_four_workers_without_engine_context_parallelism(
    tmp_path, steps, expected, batch, mini,
):
    if importlib.util.find_spec("verl") is None:
        pytest.skip("needs the verl checkout examples/verl_mrv2/run_case.sh names")
    import verl

    env = dict(os.environ, CASE="3", MODEL_PATH="model", FIXTURE_DIR="data", RUN_DIR=str(tmp_path),
               ATTEMPT_ID="test", VERL_ROOT=str(Path(verl.__file__).resolve().parents[1]), DRY_RUN="1",
               TRAIN_BATCH_SIZE=str(batch))
    if mini is None:
        env.pop("PPO_MINI_BATCH_SIZE", None)
    else:
        env["PPO_MINI_BATCH_SIZE"] = str(mini)
    if steps is None:
        env.pop("TRAINING_STEPS", None)
    else:
        env["TRAINING_STEPS"] = steps
    result = subprocess.run(["bash", VERL / "run_case.sh"], env=env, capture_output=True, text=True, check=True)
    status = json.loads(result.stdout.splitlines()[-1])
    assert status["dry_check"] == "PASS" and status["full_rows"]
    assert status["total_training_steps"] == expected
    if expected is None:
        from isoexec.integrations.verl.tests.test_verl_enable_flag_cpu import _compose

        assert status["total_epochs"] == _compose("model_engine=megatron").trainer.total_epochs
    else:
        assert status["total_epochs"] == expected
    assert status["train_batch_size"] == batch
    assert status["ppo_mini_batch_size"] == (mini or batch)
    qualification = expected == 1 and (mini is None or mini == batch)
    assert status["trainer_mode"] == ("isoexec_sync" if qualification else "isoexec_sync_multistep")
    assert status["rollout_workers_per_replica"] == 4 and status["replicas"] == 1
    assert status["rollout_tp"] == status["rollout_pp"] == 2


def test_verl_case_two_dry_run_checks_expanded_mini_batch_against_actor_dp(tmp_path):
    verl = pytest.importorskip("verl")
    env = dict(os.environ, CASE="2", MODEL_PATH="model", FIXTURE_DIR="data", RUN_DIR=str(tmp_path),
               ATTEMPT_ID="test", VERL_ROOT=str(Path(verl.__file__).resolve().parents[1]), DRY_RUN="1",
               TRAINING_STEPS="1", TRAIN_BATCH_SIZE="4", PPO_MINI_BATCH_SIZE="3")
    result = subprocess.run(["bash", VERL / "run_case.sh"], env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "ppo_mini_batch_size * rollout.n (3 * 5) to be divisible by actor DP (2)" in result.stdout


def test_verl_case_three_receipt_checks_both_engine_layouts_and_current_sampler_log(tmp_path):
    for version in (0, 1):
        directory = tmp_path / "evidence" / "acks" / f"v{version}"
        directory.mkdir(parents=True)
        for rank in range(4):
            record = dict(pid=100 + rank, tp_rank=rank % 2, pp_rank=rank // 2, dp_rank=0,
                          pcp_rank=0, dcp_rank=0, version=version)
            (directory / f"rank{rank}.json").write_text(json.dumps(record))
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "main_ppo.log").write_text("\n".join(
        f"[ISOEXEC-SAMPLER-LOGPROBS-V2] pid={pid} hook: calls=4 full_rows=0 token_rows=9 "
        "rowinv_owned=4 incumbent=0 partial=0" for pid in (102, 103)))

    def collect():
        out = tmp_path / "receipt.json"
        subprocess.run([sys.executable, VERL / "collect_receipt.py", "--case", "3", "--run-dir", tmp_path,
                        "--out", out], check=True, capture_output=True)
        return json.loads(out.read_text())["items"]

    items = collect()
    assert items["v2_full_row_producer"]["status"] == "pass"
    assert items["w0_engine_tp2_pp2"]["status"] == items["w1_engine_tp2_pp2"]["status"] == "pass"
    path = tmp_path / "evidence/acks/v0/rank1.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "tp_rank": 0, "pcp_rank": 1, "dcp_rank": 1}))
    assert collect()["w0_engine_tp2_pp2"]["status"] == "fail"
