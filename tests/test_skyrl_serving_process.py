"""Exercise process-tree isolation, graceful exit and external interruption without GPUs."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest


@pytest.mark.parametrize("stop", ["frontend_exit", "supervisor_sigterm", "gate_sigterm", "coordinator_exit"])
def test_server_subreaper_leaves_siblings_and_reaps_descendants(tmp_path, stop):
    if not sys.platform.startswith("linux"):
        pytest.skip("vLLM B200 serving is Linux-only")
    script = Path(__file__).resolve().parents[1] / "examples/skyrl/serving_process.py"
    ready, receipt = tmp_path / "ready", tmp_path / "receipt"
    worker = """import os,sys,signal,time
from pathlib import Path
signal.signal(signal.SIGTERM,signal.SIG_IGN)
Path(sys.argv[1]).write_text(str(os.getpid()))
time.sleep(60)
"""
    frontend = """import os,sys,time,subprocess
from pathlib import Path
p=subprocess.Popen([sys.executable,'-c',sys.argv[1],sys.argv[2]])
while not Path(sys.argv[2]).exists():time.sleep(.01)
if sys.argv[3]!='frontend_exit':time.sleep(60)
"""
    supervisor = [
        sys.executable,
        str(script),
        "--parent",
        str(os.getpid()),
        "--receipt",
        str(receipt),
        "--grace",
        ".15",
        "--",
        sys.executable,
        "-c",
        frontend,
        worker,
        str(ready),
        stop,
    ]
    if stop == "coordinator_exit":
        # Simulate an enclosing launcher that dies without executing finally.
        wrapper = """import os,subprocess,sys,time
from pathlib import Path
cmd=sys.argv[2:];cmd[cmd.index('--parent')+1]=str(os.getpid())
subprocess.Popen(cmd)
while not Path(sys.argv[1]).exists():time.sleep(.01)
os._exit(0)
"""
        command = [sys.executable, "-c", wrapper, str(ready), *supervisor]
    else:
        command = supervisor
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]) as sibling:
        try:
            with subprocess.Popen(command, start_new_session=stop == "gate_sigterm") as p:
                until = time.monotonic() + 10
                while not ready.exists() and time.monotonic() < until:
                    time.sleep(0.01)
                assert ready.exists()
                worker_pid = int(ready.read_text())
                if stop == "supervisor_sigterm":
                    p.terminate()
                if stop == "gate_sigterm":
                    assert os.getpgid(worker_pid) == os.getpgid(p.pid)
                    os.killpg(p.pid, signal.SIGTERM)
                p.wait(timeout=10)
                while not receipt.exists() and time.monotonic() < until:
                    time.sleep(0.01)
                data = json.loads(receipt.read_bytes())
                assert data["remaining_children"] == []
                assert data["reaped_exit_codes"][str(worker_pid)] == -signal.SIGKILL
                assert not Path(f"/proc/{worker_pid}").exists() and sibling.poll() is None
        finally:
            sibling.terminate()
