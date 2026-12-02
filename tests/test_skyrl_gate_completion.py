import hashlib
import json
import signal
import subprocess
import sys
import time

import pytest

from examples.skyrl.gate_completion import completed_load, yield_gate


def fixture(directory, group):
    def save(path, value):
        data = json.dumps(value).encode()
        (directory / path).write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    resolved = save("resolved.json", {"tp": 1})
    workers = save("worker-models.json", [{"rank": 0}])
    save("rollout.json", dict(arm="isoexec", load_token_limit=32, isoexec_commit="abc", skyrl_commit="def",
                              resolved_sha256=resolved, worker_identity_sha256=workers))
    save("server-shutdown.json", dict(inherited_pgid=group, remaining_children=[]))
    rows = []
    for r in (0, 1):
        name = f"r{r}.jsonl"
        save(name, dict(row=23, repeat=0, ids=[0], logprobs=[-0.5], finish="length"))
        rows.append(dict(requests=1, round=r, seconds=1, generated=1, lengths=[1], trajectories=name,
                         peak_scheduled_requests=1, row_indices=[23], samples_per_prompt=1,
                         finish=["length"], max_output_tokens=32))
    (directory / "rounds.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
    return lambda: completed_load(directory, "isoexec", 32, [1], "abc", "def")


@pytest.mark.parametrize("inner_rc", [0, 7])
def test_exited_job_and_empty_group_use_actual_gate_status(tmp_path, inner_rc):
    # Simulate the inner gate's final polling interval using real Linux processes.
    # The marker is written after the workload has exited and has been reaped.
    code = """import os,subprocess,sys,time
from pathlib import Path
c=subprocess.Popen([sys.executable,'-c','pass'], start_new_session=True)
c.wait()
Path('group').write_text(str(c.pid))
while not Path('release').exists(): time.sleep(.01)
sys.exit(int(sys.argv[1]))
"""
    gate = subprocess.Popen([sys.executable, "-c", code, str(inner_rc)], cwd=tmp_path)
    try:
        for _ in range(300):
            if (tmp_path / "group").exists():
                break
            time.sleep(.01)
        check = fixture(tmp_path, int((tmp_path / "group").read_text()))
        assert gate.poll() is None
        assert not yield_gate(gate, check)
        (tmp_path / "release").touch()
        assert gate.wait(timeout=3) == inner_rc
    finally:
        if gate.poll() is None:
            gate.kill()
        gate.wait()


@pytest.mark.parametrize("problem", ["live", "invalid", "wrong_trajectory", "children", "missing", "bad_checksum"])
def test_active_or_unproven_job_yields_immediately(tmp_path, problem):
    with subprocess.Popen(["sleep", "60"], start_new_session=True) as gate:
        try:
            if problem == "live":
                group = gate.pid
            else:
                with subprocess.Popen(["true"], start_new_session=True) as old:
                    old.wait()
                group = old.pid
            check = fixture(tmp_path, group)
            if problem == "invalid":
                (tmp_path / "r1.jsonl").write_text('{"ids":[],"logprobs":[],"finish":"length"}')
            elif problem == "wrong_trajectory":
                (tmp_path / "r0.jsonl").write_text(json.dumps(dict(row=24, repeat=0, ids=[0], logprobs=[-.5], finish="length")))
            elif problem == "children":
                (tmp_path / "server-shutdown.json").write_text(json.dumps(dict(inherited_pgid=group, remaining_children=[gate.pid])))
            elif problem == "missing":
                (tmp_path / "rollout.json").unlink()
            elif problem == "bad_checksum":
                (tmp_path / "worker-models.json").write_text("[]")
            assert yield_gate(gate, check)
            assert gate.wait(timeout=2) == -signal.SIGTERM
        finally:
            if gate.poll() is None:
                gate.kill()


def test_exited_group_leader_with_live_descendant_still_yields(tmp_path):
    with (subprocess.Popen(["sleep", "60"], process_group=0) as leader,
          subprocess.Popen(["sleep", "60"], process_group=leader.pid) as remaining,
          subprocess.Popen(["sleep", "60"]) as gate):
        try:
            leader.terminate()
            leader.wait(timeout=2)
            assert yield_gate(gate, fixture(tmp_path, leader.pid))
            assert gate.wait(timeout=2) == -signal.SIGTERM
        finally:
            remaining.terminate()
            if gate.poll() is None:
                gate.kill()
