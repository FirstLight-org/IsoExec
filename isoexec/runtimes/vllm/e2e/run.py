"""One side of the end-to-end comparison: the real vLLM engine on the fixed prompt manifest, greedy, every bit kept.

    python -m isoexec.runtimes.vllm.e2e.run --arm isoexec --model CKPT --tp 2 --out DIR            # the check
    python -m isoexec.runtimes.vllm.e2e.run --arm native  --model CKPT --tp 2 --out DIR --bench 1,16,64,128

``--arm isoexec`` builds the engine the way every IsoExec launcher does (``runtimes/environment.resolved_environment``
+ ``registration.register_native``); ``ISOEXEC_OP_CLASS`` / ``ISOEXEC_PIK_LEAVES`` come from the caller's
environment and are recorded. ``--arm native`` is stock vLLM: every IsoExec and batch-invariance variable is removed
from the environment and no vLLM plugin loads; its one IsoExec import is ``patch_vllm_full_vocabulary_logprobs`` in
this (front-end) process, which keeps a ``logprobs=-1`` row as its float32 array instead of 248k Python objects
(output formatting only; it refuses a row whose sampled bits differ from its own entry). Both arms run the same
pinned engine settings (``ENGINE``) and the same requests.

A check: the whole manifest, ``--concurrency`` requests in flight (closed loop: a finished request admits the next),
``MAX_TOKENS`` tokens each (EOS ignored). ``--checks`` lists the checks one engine runs in turn, each
``<draw>:<logprobs>``: ``greedy`` (temperature 0), ``t1`` (temperature 1) or a draw with temperature / top-k / top-p
(``t07``, ``t07k50``, ``t1p095``, ``t07k50p09``: ``DRAWS``), every sampled request i seeded ``SEED_BASE + i``, i its
manifest position; and ``rows`` (``logprobs=-1``: every full row, which vLLM's gathered path scores) or ``ids``
(``logprobs=0``: the chosen token's logprob, the step an engine's vocab-parallel head serves). Per request it keeps
the token ids, the float32 bits of each chosen token's logprob, the SHA-256 of each full float32 logprob row (rows)
and a SHA-256 over those; a run SHA-256 over the requests in manifest order. ``--bench`` then times closed-loop runs
at each concurrency (greedy, ``logprobs=0``) after one warm-up.

Writes ``DIR/manifest.json`` (what ran: commit + dirty-tree digest, the op-class record and side record of every
worker, the determinism switches, versions, the checkpoint's shard SHA-256s, the prompt manifest SHA-256, the engine
settings, the GPUs and any foreign process on them) and per check ``DIR/requests.jsonl`` (check 0) or
``DIR/requests.r<K>.jsonl``; ``compare.py`` compares two of them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

#: Engine settings both arms pin (per GPU KV bytes: ``KV_GIB / tp``, ``--kv-gib``). Chunked prefill is off because the
#: IsoExec engine runs without it (``register_native``); max_num_batched_tokens >= max_model_len then. The IsoExec
#: engine keeps its GDN state outside this budget (the CPR pool, sized by max_num_seqs) while stock vLLM pages it
#: inside, so at 24 GiB stock vLLM holds about 117 of 128 sequences: compare throughput at c=128 with a native
#: ``--kv-gib`` that holds all of them (40).
ENGINE = {"max_model_len": 4096, "max_num_seqs": 128, "max_num_batched_tokens": 8192, "enable_prefix_caching": False,
          "enable_chunked_prefill": False, "seed": 0, "dtype": "bfloat16", "gpu_memory_utilization": 0.5,
          "language_model_only": True}
KV_GIB = 24
MAX_TOKENS = 256
#: Request i of a ``t1`` check draws with seed ``SEED_BASE + i`` (i: manifest position, so a subset keeps its seeds).
SEED_BASE = 20261203
#: Each draw: (temperature, top_k, top_p); top_k 0 and top_p 1.0 are vLLM's "off". The last four are the class's draw
#: kernel (temperature other than 1, top-k, top-p, and the three together); greedy and t1 are version 1 of the recipe.
DRAWS = {"greedy": (0.0, 0, 1.0), "t1": (1.0, 0, 1.0), "t07": (0.7, 0, 1.0), "t07k50": (0.7, 50, 1.0),
         "t1p095": (1.0, 0, 0.95), "t07k50p09": (0.7, 50, 0.9)}
LOGPROBS = {"rows": -1, "ids": 0}
#: Requests per closed-loop bench run at concurrency c (each prompt of the manifest in turn).
BENCH_REQUESTS = {1: 16, 16: 64, 64: 128, 128: 256}
#: Removed from a native arm's environment (on top of every ``ISOEXEC*`` key): IsoExec's engine/trainer defaults.
NATIVE_SCRUB = ("VLLM_BATCH_INVARIANT", "VLLM_ISOEXEC_REGISTERED", "VLLM_USE_BREAKABLE_CUDAGRAPH", "CUBLAS_WORKSPACE_CONFIG",
                "CUBLASLT_WORKSPACE_SIZE", "VLLM_USE_V2_MODEL_RUNNER", "VLLM_USE_AOT_COMPILE")


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def _bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _run(cmd: list[str], cwd: str | None = None) -> str:
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # noqa: BLE001 -- reported, not fatal
        return f"unavailable: {e!r}"


# ------------------------------------------------------------------------------------------- what ran


def tree_state() -> dict:
    """The IsoExec checkout: HEAD, and a digest of every difference from it (tracked diff + untracked files)."""
    import isoexec

    root = str(Path(isoexec.__file__).resolve().parent.parent)
    head = _run(["git", "rev-parse", "HEAD"], root)
    h = hashlib.sha256(subprocess.run(["git", "diff", "HEAD", "--binary"], cwd=root, capture_output=True).stdout)
    untracked = _run(["git", "ls-files", "--others", "--exclude-standard"], root).splitlines()
    for name in sorted(untracked):
        h.update(name.encode() + b"\0" + _sha_file(Path(root, name)).encode())
    dirty = _run(["git", "status", "--porcelain"], root)
    return {"root": root, "commit": head, "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], root),
            "dirty": bool(dirty), "dirty_files": dirty.splitlines()[:50], "dirty_digest": h.hexdigest() if dirty else None}


def checkpoint_state(model: str) -> tuple[dict, threading.Thread]:
    """The checkpoint's identity; the shard SHA-256s fill in on a thread while the engine builds."""
    root = Path(model)
    state = {"path": str(root.resolve()), "snapshot": root.resolve().name,
             "files": {p.name: _sha_file(p) for p in sorted(root.iterdir()) if p.suffix in (".json", ".jinja")},
             "shards": {}}

    def work():
        from concurrent.futures import ThreadPoolExecutor

        shards = sorted(p for p in root.iterdir() if p.suffix == ".safetensors")
        with ThreadPoolExecutor(8) as pool:
            for p, sha in zip(shards, pool.map(_sha_file, shards)):
                state["shards"][p.name] = sha
        state["shards_digest"] = hashlib.sha256(json.dumps(state["shards"], sort_keys=True).encode()).hexdigest()

    t = threading.Thread(target=work, daemon=True)
    t.start()
    return state, t


def versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for name in ("torch", "vllm", "flashinfer", "triton", "transformers", "numpy", "safetensors"):
        try:
            out[name] = __import__(name).__version__
        except Exception:  # noqa: BLE001
            out[name] = None
    import torch

    out["torch_cuda"] = torch.version.cuda
    cuda_home = os.environ.get("CUDA_HOME", "")
    out["CUDA_HOME"] = cuda_home
    nvcc = _run([str(Path(cuda_home, "bin", "nvcc")), "--version"]) if cuda_home else "CUDA_HOME unset"
    out["nvcc"] = nvcc.splitlines()[-1] if nvcc else nvcc
    out["driver"] = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", "0"])
    return out


def _descendants(pid: int) -> set[int]:
    kids: dict[int, list[int]] = {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                ppid = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
            kids.setdefault(ppid, []).append(int(d.name))
    out, todo = {pid}, [pid]
    while todo:
        for k in kids.get(todo.pop(), ()):
            out.add(k)
            todo.append(k)
    return out


def gpu_state() -> list[dict]:
    """The visible GPUs (nvidia-smi, no CUDA context here): memory, utilization and every process on them, each
    marked foreign unless it descends from this driver. A foreign busy process invalidates a timing."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    q = _run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu,temperature.gpu,"
              "clocks.sm", "--format=csv,noheader,nounits"])
    gpus = {}
    for line in q.splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) == 8:
            gpus[f[0]] = {"index": int(f[0]), "uuid": f[1], "name": f[2], "mem_used_mib": int(f[3]),
                          "mem_total_mib": int(f[4]), "util": int(f[5]), "temp_c": int(f[6]), "sm_mhz": int(f[7]),
                          "procs": []}
    mine = _descendants(os.getpid())
    for line in _run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory,process_name",
                      "--format=csv,noheader,nounits"]).splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) < 4:
            continue
        for g in gpus.values():
            if g["uuid"] == f[0]:
                g["procs"].append({"pid": int(f[1]), "mib": int(f[2]), "name": f[3][-60:], "foreign": int(f[1]) not in mine})
    order = [x.strip() for x in visible.split(",")] if visible else sorted(gpus, key=int)
    return [gpus[i] for i in order if i in gpus]


def worker_record(_worker=None) -> dict:
    """``collective_rpc`` entry: what one engine worker runs (its device, op-class record, switches, sources)."""
    import torch

    from isoexec.core import flags
    from isoexec.ops import _op_class
    from isoexec.runtimes.vllm.launch_receipt import loaded_sources

    dev = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev)
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    names = sorted(set(flags.NUMERICS_SWITCHES) | {"ISOEXEC_OP_CLASS", "ISOEXEC_PIK_LEAVES", "ISOEXEC_GDN_KERNEL"})
    sources = loaded_sources(os.environ)
    return {"rank": rank, "pid": os.getpid(), "device": {"name": props.name, "uuid": str(props.uuid),
                                                           "capability": f"{props.major}.{props.minor}",
                                                           "visible": os.environ.get("CUDA_VISIBLE_DEVICES")},
            "op_class_record": _op_class.record(), "op_class_side": _op_class.side_record(),
            "switches": {k: os.environ.get(k) for k in names},
            "nccl": ".".join(map(str, torch.cuda.nccl.version())),
            "sources": {"commit": sources["commit"], "sources_digest": sources["sources_digest"],
                        "binaries_digest": sources["binaries_digest"], "binaries": sources["binaries"]}}


# ------------------------------------------------------------------------------------------- the engine


def build_engine(args):
    model = args.model
    raw = json.loads(Path(model, "config.json").read_text())
    kw = dict(ENGINE, tensor_parallel_size=args.tp, kv_cache_memory_bytes=int(args.kv_gib * 2**30) // args.tp,
              max_logprobs=-1 if args.rows else 20)
    graph = "FULL_AND_PIECEWISE" if args.graphs else "NONE"
    if args.arm == "isoexec":
        os.environ.setdefault("ISOEXEC_GDN_KERNEL", "cpr")
        from isoexec.runtimes.environment import resolved_environment

        for k, v in resolved_environment(model).items():
            os.environ.setdefault(k, v)
        os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"  # worker_record through collective_rpc
        from vllm import LLM

        from isoexec.compiler.source import ModelSource
        from isoexec.runtimes.vllm.registration import register_native

        kw["compilation_config"] = {"mode": 0, "cudagraph_mode": graph}
        kw = register_native(ModelSource("isoexec.models.qwen3_5"), raw, checkpoint=model, engine_kwargs=kw,
                             cudagraph_mode=graph)
    else:
        for k in [k for k in os.environ if k.startswith("ISOEXEC") or k in NATIVE_SCRUB]:
            del os.environ[k]
        os.environ["VLLM_PLUGINS"] = ""  # stock vLLM: no general plugin (IsoExec's, SkyRL's) loads
        os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
        from vllm import LLM

        from isoexec.runtimes.vllm.vllm_patches import patch_vllm_full_vocabulary_logprobs

        patch_vllm_full_vocabulary_logprobs()  # front-end output formatting only (see the module docstring)
        # Graphs: vLLM's default compilation (torch.compile + FULL_AND_PIECEWISE graphs); eager: enforce_eager.
        kw.update(model=model, enforce_eager=not args.graphs)
    if args.profile_dir:
        kw["profiler_config"] = {"profiler": "torch", "torch_profiler_dir": str(Path(args.profile_dir).resolve()),
                                 "torch_profiler_with_stack": False, "torch_profiler_use_gzip": True}
    llm = LLM(**kw)
    shown = {k: v for k, v in kw.items() if k not in ("additional_config",)}
    return llm, shown


def engine_view(llm) -> dict:
    from isoexec.runtimes.vllm.launch_receipt import _vllm_config_view

    cfg = llm.llm_engine.vllm_config
    view = _vllm_config_view(cfg)
    view["attention_backend"] = str(getattr(cfg.attention_config, "backend", None)) if hasattr(cfg, "attention_config") else None
    view["compilation_mode"] = str(cfg.compilation_config.mode)
    view["max_logprobs"] = cfg.model_config.max_logprobs
    return view


def sampling(logprobs: int, max_tokens: int = MAX_TOKENS, temperature: float = 0.0, top_k: int = 0,
             top_p: float = 1.0):
    """The request parameters; ``params(i)`` for request i (seeded ``SEED_BASE + i`` when sampled, none when greedy)."""
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    def params(i: int):
        return SamplingParams(temperature=temperature, top_k=top_k, top_p=top_p,
                              seed=SEED_BASE + i if temperature else None, max_tokens=max_tokens, ignore_eos=True,
                              logprobs=logprobs, detokenize=False, output_kind=RequestOutputKind.DELTA)

    return params


def drive(llm, prompts: list[list[int]], params, concurrency: int, tag: str, consume) -> float:
    """Closed loop: ``concurrency`` requests in flight, a finished one admits the next (manifest order).
    ``consume(i, completion_delta, finished)``. Returns the wall seconds from the first admission to the last token."""
    engine = llm.llm_engine
    queue, inflight = deque(range(len(prompts))), 0
    t0 = time.perf_counter()
    while queue or inflight:
        while queue and inflight < concurrency:
            i = queue.popleft()
            engine.add_request(f"{tag}-{i}", {"prompt_token_ids": prompts[i]}, params(i))
            inflight += 1
        for out in engine.step():
            i = int(out.request_id.rsplit("-", 1)[1])
            consume(i, out.outputs[0], out.finished)
            if out.finished:
                inflight -= 1
    return time.perf_counter() - t0


def row_values(row, vocab: int):
    """One position's complete float32 logprob row (token-id order) as little-endian bytes."""
    import numpy as np

    from isoexec.integrations.full_distribution import FullVocabularyRow

    if isinstance(row, FullVocabularyRow):
        values = row._values
    else:
        values = np.asarray([row[t].logprob for t in range(vocab)], dtype="<f4")
    if values.size != vocab:
        raise RuntimeError(f"a logprobs=-1 row has {values.size} entries; the vocabulary has {vocab}")
    return values.tobytes()


class Collector:
    """Per manifest position: token ids, chosen-token logprob bits, full-row SHA-256s (rows hashed on arrival)."""

    def __init__(self, n: int, vocab: int, rows: bool):
        self.ids = [[] for _ in range(n)]
        self.lp = [[] for _ in range(n)]
        self.row_sha = [[] for _ in range(n)] if rows else None
        self.vocab, self.rows = vocab, rows

    def __call__(self, i: int, c, finished: bool) -> None:
        new = list(c.token_ids)
        self.ids[i] += new
        lps = c.logprobs or []
        if len(lps) != len(new):
            raise RuntimeError(f"request {i}: {len(new)} new tokens and {len(lps)} logprob rows")
        for t, row in zip(new, lps):
            self.lp[i].append(_bits(row[t].logprob))
            if self.rows:
                self.row_sha[i].append(hashlib.sha256(row_values(row, self.vocab)).hexdigest())


def request_records(manifest: list[dict], col: Collector) -> tuple[list[dict], str]:
    from isoexec.runtimes.vllm.e2e.prompts import ids_sha256

    run = hashlib.sha256()
    out = []
    for i, r in enumerate(manifest):
        rec = {"i": i, "source": r["source"], "index": r["index"], "prompt_sha256": ids_sha256(r["ids"]),
               "ids": col.ids[i], "lp_bits": col.lp[i], "row_sha256": col.row_sha[i] if col.rows else None}
        rec["sha256"] = hashlib.sha256(json.dumps(rec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        run.update(rec["sha256"].encode())
        out.append(rec)
    return out, run.hexdigest()


# ------------------------------------------------------------------------------------------- main


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=("isoexec", "native"), required=True)
    ap.add_argument("--model", required=True, help="the checkpoint directory (Qwen3.6-27B snapshot)")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eager", dest="graphs", action="store_false", help="no CUDA graphs (and no torch.compile)")
    ap.add_argument("--concurrency", type=int, default=128, help="requests in flight during a check")
    ap.add_argument("--checks", default="greedy:rows",
                    help="comma-separated checks run in turn in this engine: <greedy|t1>:<rows|ids>")
    ap.add_argument("--requests", type=int, default=0, help="check only the first N manifest prompts (0: all)")
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    ap.add_argument("--kv-gib", type=float, default=KV_GIB, help="KV cache GiB over all TP ranks (each gets 1/tp)")
    ap.add_argument("--skip-check", action="store_true", help="bench only")
    ap.add_argument("--bench", default="", help="comma-separated concurrencies to time after the check")
    ap.add_argument("--profile-dir", default="", help="torch-profile the bench runs at --profile-concurrency")
    ap.add_argument("--profile-concurrency", default="", help="comma-separated bench concurrencies to profile")
    ap.add_argument("--profile-steps", type=int, default=0, help="worker iterations to profile (0: the whole run)")
    args = ap.parse_args(argv)
    checks = [] if args.skip_check else [tuple(c.split(":")) for c in args.checks.split(",") if c]
    for c in checks:
        if len(c) != 2 or c[0] not in DRAWS or c[1] not in LOGPROBS:
            ap.error(f"--checks entry {':'.join(c)!r}: expected <{'|'.join(DRAWS)}>:<{'|'.join(LOGPROBS)}>")
    args.rows = any(c[1] == "rows" for c in checks)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from isoexec.runtimes.vllm.e2e import prompts as P

    manifest = P.prompts()
    check = manifest[: args.requests] if args.requests else manifest
    raw = json.loads(Path(args.model, "config.json").read_text())
    vocab = int(raw.get("text_config", raw)["vocab_size"])
    meta: dict = {"format": 2, "arm": args.arm, "argv": sys.argv, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                  "host": {"hostname": os.uname().nodename}, "tree": tree_state(),
                  "prompts": {"sha256": P.manifest_sha256(manifest), "count": len(manifest),
                              "checked_sha256": P.manifest_sha256(check), "checked": len(check)},
                  "checks": []}
    ckpt, hashing = checkpoint_state(args.model)
    meta["gpus_before"] = gpu_state()
    t = time.time()
    llm, kwargs = build_engine(args)
    meta["build_s"] = time.time() - t
    meta["env_driver"] = {k: v for k, v in sorted(os.environ.items())
                          if k.startswith(("ISOEXEC", "VLLM_", "CUDA_", "CUBLAS", "NCCL_", "TORCH_", "TRITON_", "FLA_"))}
    meta["engine_kwargs"] = json.loads(json.dumps(kwargs, default=str))
    meta["engine"] = engine_view(llm)
    meta["versions"] = versions()
    meta["workers"] = llm.collective_rpc(worker_record)
    print(f"[e2e] engine up in {meta['build_s']:.0f}s; op class record "
          f"{'none' if meta['workers'][0]['op_class_record'] is None else 'present'}", flush=True)

    for k, (draw, lp) in enumerate(checks):
        col = Collector(len(check), vocab, lp == "rows")
        temperature, top_k, top_p = DRAWS[draw]
        wall = drive(llm, [r["ids"] for r in check],
                     sampling(LOGPROBS[lp], args.max_tokens, temperature, top_k, top_p),
                     args.concurrency, f"check{k}", col)
        recs, run_sha = request_records(check, col)
        ntok = sum(len(r["ids"]) for r in recs)
        meta["checks"].append({"label": f"{draw}:{lp}", "temperature": temperature, "top_k": top_k, "top_p": top_p,
                               "seed_base": SEED_BASE if temperature else None, "logprobs": LOGPROBS[lp],
                               "max_tokens": args.max_tokens, "ignore_eos": True, "concurrency": args.concurrency,
                               "requests": len(recs), "tokens": ntok, "wall_s": wall, "run_sha256": run_sha})
        with open(out / ("requests.jsonl" if k == 0 else f"requests.r{k}.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        print(f"[e2e] check {k} {draw}:{lp}: {len(recs)} requests, {ntok} tokens in {wall:.1f}s, "
              f"run_sha256={run_sha}", flush=True)

    if args.bench:
        meta["bench"] = []
        prompts = [r["ids"] for r in manifest]
        ids_only = sampling(0, args.max_tokens)
        drive(llm, prompts[:8], sampling(0, 16), 8, "warm", lambda *a: None)
        for c in [int(x) for x in args.bench.split(",") if x]:
            n = BENCH_REQUESTS.get(c, 2 * c)
            work = [prompts[i % len(prompts)] for i in range(n)]
            col = Collector(n, vocab, False)
            profiled = bool(args.profile_dir) and str(c) in args.profile_concurrency.split(",")
            if profiled:
                llm.start_profile(f"{args.arm}-c{c}", max_iterations=args.profile_steps or None)
            idle = gpu_state()
            wall = drive(llm, work, ids_only, c, f"bench{c}", col)
            if profiled:
                llm.stop_profile()
            ntok = sum(len(x) for x in col.ids)
            ids_sha = hashlib.sha256(json.dumps(col.ids).encode()).hexdigest()
            lp_sha = hashlib.sha256(json.dumps(col.lp).encode()).hexdigest()
            busy = [p for g in idle for p in g["procs"] if p["foreign"]]
            meta["bench"].append({"concurrency": c, "requests": n, "tokens": ntok, "wall_s": wall, "out_tok_s": ntok / wall,
                                  "profiled": profiled, "ids_sha256": ids_sha, "lp_sha256": lp_sha,
                                  "idle_util_before": [g["util"] for g in idle], "foreign_before": busy})
            print(f"[e2e] bench c={c}: {n} requests, {ntok} tokens, {wall:.2f}s, {ntok / wall:.1f} out tok/s"
                  f"{' (profiled)' if profiled else ''}; util before {[g['util'] for g in idle]}", flush=True)

    meta["gpus_after"] = gpu_state()
    hashing.join()
    meta["checkpoint"] = ckpt
    meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (out / "manifest.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    print(f"[e2e] wrote {out}/manifest.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
