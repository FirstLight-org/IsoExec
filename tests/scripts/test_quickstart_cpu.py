"""Exercise the one-GPU examples' tracking options without starting Ray or contacting W&B."""

import importlib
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
