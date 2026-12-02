"""The compile-only BF16 MegaMoE entry (``bf16_mega_moe_isoexec_compile``, ``mega.compile_geometries``: the prebuilt
sweep's MegaMoE) produces the very kernels the launches load, so a store it filled serves them under
``ISOEXEC_PREBUILT_ONLY=1``.

One GPU at EP 1 (a launch at EP > 1 needs its peers; the EP degree is one more integer of the same generated source,
``compile_sm100_bf16_mega_moe``). Phase 1, compiling allowed, fills a fresh store through the compile-only entry: one
tile geometry of each protocol (the dispatch protocol, the replicated input). Phase 2, a new process under
prebuilt-only, prepares each workspace and launches that geometry (``warm``'s all-padding call, ``warm_replicated``'s
unrouted rows): a launch whose key the compile-only source did not produce is a named refusal (``exit 86`` of the
refusing nvcc): the workspace's SM locality probe too, which ``compile_geometries`` runs for that reason. Phase 2
adds no kernel to the store. The EP 4 / EP 8 engines' kernels from one GPU: ``prebuilt_sweep --sweep`` then
``--replay`` (``glm_bf16_mega_moe``).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
                                reason="SM100 GPU")

CHILD = r"""
import json, sys
import torch
from isoexec.ops.moe.deepseek_v41_sm100 import mega

phase, rows = sys.argv[1], int(sys.argv[2])
E, K, H, I, ROWS_PER_RANK = 288, 8, 4096, 2048, 1024          # the GLM-5.3 experts; a TP4 engine's 4096-row step
schedule, limit = mega.ExpertSchedule(2, True), 10.0           # post-down, gate/up in two K segments
dg, out = mega._dg(), {}
if phase == "compile":
    mega._io()                                                 # the prep kernel's extension (the dispatch launch)
    dg.locality_domain.destroy_localizer()                     # ``compile_geometries``' SM locality probe
    for replicated in (False, True):
        out[str(replicated)] = int(dg.bf16_mega_moe_isoexec_compile(
            1, E, mega.capacity(ROWS_PER_RANK), rows, K, H, I, limit, True, 2, replicated))
else:
    gu = torch.zeros((E + 1, 2 * I, H), dtype=torch.bfloat16, device="cuda")
    down = torch.zeros((E + 1, H, I), dtype=torch.bfloat16, device="cuda")
    ops_w = mega.masters(gu, down)
    for replicated in (False, True):
        ws = mega.Workspace.prepare(None, "cuda", E, K, H, I, rows_per_rank=ROWS_PER_RANK, replicated=replicated)
        with torch.no_grad():
            if replicated:
                x = torch.zeros((rows, H), dtype=torch.bfloat16, device="cuda")
                ids = torch.full((rows, K + 1), -1, dtype=torch.int32, device="cuda")
                weights = torch.zeros((rows, K + 1), dtype=torch.float32, device="cuda")
                mega._call_replicated(ws, torch.empty_like(x), x, ids, weights, ops_w, limit, schedule)
            else:
                mega._call(ws, rows, ws.buffer.x[:0], None, None, ops_w, limit, schedule)
        torch.cuda.synchronize()
        out[str(replicated)] = ws.block_m(rows)
print("RESULT " + json.dumps(out), flush=True)
"""


def _kernels(store: Path, prefix: str = "") -> set:
    cache = store / "dg-jit" / "cache"
    return {p.name for p in cache.iterdir() if p.name.startswith(prefix)} if cache.is_dir() else set()


def _child(store: Path, phase: str, rows: int, *, only: bool):
    env = {k: v for k, v in os.environ.items()
           if k not in ("ISOEXEC_DG_JIT_CACHE_DIR", "ISOEXEC_DG_JIT_SEAL", "ISOEXEC_DG_JIT_NVCC_COMPILER",
                        "TRITON_CACHE_DIR", "TRITON_CACHE_MANAGER")}
    env["ISOEXEC_PREBUILT_DIR"] = str(store)
    env["ISOEXEC_PREBUILT_ONLY"] = "1" if only else "0"
    run = subprocess.run([sys.executable, "-c", CHILD, phase, str(rows)], env=env, capture_output=True, text=True,
                         timeout=3600)
    lines = [l for l in run.stdout.splitlines() if l.startswith("RESULT ")]
    assert run.returncode == 0 and lines, f"{phase} rc={run.returncode}\n{run.stdout[-4000:]}\n{run.stderr[-4000:]}"
    return json.loads(lines[-1][len("RESULT "):])


@pytest.mark.parametrize("rows", [1])
def test_a_compile_only_store_serves_the_launches_under_prebuilt_only(tmp_path, rows):
    store = tmp_path / "store"
    compiled = _child(store, "compile", rows, only=False)
    kernels = _kernels(store)
    assert len(_kernels(store, "sm100_bf16_mega_moe.")) == 2, kernels   # one per protocol (the flag is in the key)
    launched = _child(store, "launch", rows, only=True)
    assert launched == compiled                                # the same tile geometry
    assert _kernels(store) == kernels                          # nothing compiled or added by the launches

