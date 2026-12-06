"""Run a SkyRL server in the caller's GPU gate and reap its vLLM descendants on Linux."""

import argparse
import ctypes
import json
import os
import signal
import subprocess
import time
from pathlib import Path


def supervise(command, parent_pid, receipt, grace):
    # This process launches only the server. The kernel reparents orphaned
    # EngineCore/worker processes here, including children of server threads.
    # Keep the inherited process group so a batch manager can still preempt all.
    stopping = False

    def request_stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    libc = ctypes.CDLL(None, use_errno=True)
    prctl = libc.prctl
    for option, value in ((36, 1), (1, signal.SIGTERM)):  # PR_SET_CHILD_SUBREAPER, PR_SET_PDEATHSIG
        if prctl(option, value, 0, 0, 0) == -1:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
    if os.getppid() != parent_pid or stopping:
        return 1

    server = subprocess.Popen(command)
    reaped = {}
    signaled = {}
    while not stopping and server.poll() is None:
        time.sleep(0.1)
    if server.returncode is not None:
        reaped[server.pid] = server.returncode
    first_seen = {}
    # This single-threaded supervisor is the only process that reaps these
    # direct children. An uncollected child retains its PID. A pidfd also
    # binds each signal to the specific kernel task across teardown races.
    children_file = Path("/proc/thread-self/children")
    while True:
        try:
            while True:
                pid, status = os.waitpid(-1, os.WNOHANG)
                if not pid:
                    break
                reaped[pid] = os.waitstatus_to_exitcode(status)
                if pid == server.pid:
                    server.returncode = reaped[pid]
        except ChildProcessError:
            break
        for pid in map(int, children_file.read_text().split()):
            now = time.monotonic()
            first_seen.setdefault(pid, now)
            sig = signal.SIGTERM if pid not in signaled or now - first_seen[pid] < grace else signal.SIGKILL
            if sig in signaled.get(pid, ()):
                continue
            try:
                if hasattr(libc, "pidfd_open") and hasattr(libc, "pidfd_send_signal"):
                    fd = libc.pidfd_open(pid, 0)
                    if fd < 0:
                        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
                    try:
                        if libc.pidfd_send_signal(fd, sig, None, 0) != 0:
                            raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
                    finally:
                        os.close(fd)
                else:
                    os.kill(pid, sig)
            except ProcessLookupError:
                continue
            signaled.setdefault(pid, []).append(sig)
        time.sleep(0.05)
    if receipt:
        receipt.write_text(
            json.dumps(
                {
                    "server_pid": server.pid,
                    "inherited_pgid": os.getpgrp(),
                    "reaped_exit_codes": reaped,
                    "signals": signaled,
                    "remaining_children": [],
                },
                indent=2,
            )
            + "\n"
        )
    return server.returncode if not stopping else 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=int, required=True)
    p.add_argument("--receipt", type=Path)
    p.add_argument("--grace", type=float, default=3)
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    if args.grace < 0 or not args.command or args.command[0] != "--" or len(args.command) == 1:
        p.error("supply a nonnegative grace period and a command after --")
    raise SystemExit(supervise(args.command[1:], args.parent, args.receipt, args.grace))


if __name__ == "__main__":
    main()
