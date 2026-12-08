#!/usr/bin/env python3
"""Provenance of one arm of the four-B200 three-arm comparison, written before the arm takes its GPUs.

    provenance.py record --run RUN --arm ARM --root ISOEXEC_ROOT --skyrl SKYRL_SRC --python PY --checkpoint CKPT
                         --data DATA_DIR [--expect-isoexec SHA] [--expect-skyrl SHA] [--final] [--cards 1,2,4,5]
        -> RUN/provenance.json (exit 1 with the problems listed when --final and anything is not pinned and clean)
    provenance.py manifest CKPT [--output FILE]      the checkpoint manifest alone (hashes cached)
    provenance.py compare RUN_A RUN_B ...            the provenance fields that must agree across arms

Recorded: the IsoExec and SkyRL commits with their dirty (tracked and untracked) files; every installed wheel's files
against its RECORD sha256 (0 modified, 0 missing expected) and the frozen package list; the checkpoint manifest (every
file under the checkpoint, symlinks followed, the bytes hashed; per-file hashes are cached by inode, size, mtime and
ctime, so a file that changed is always re-hashed); the GSM8K parquet hashes; the harness and launcher hashes; driver,
CUDA, nvcc, torch's CUDA/NCCL/cuDNN; the four cards' UUIDs, clocks, slowdown reasons, temperature and power limits.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("V41_3ARM_ROOT", HERE)) / "cache" / "provenance"
# Fields every arm of one comparison must share (compare); arm-specific fields are recorded but not compared.
# Installed files that differ from their wheel's RECORD on this host's venv and that no arm imports, with the reason;
# any other modified or missing file is a problem (a final arm refuses it).
ACCEPTED_MODIFIED = {
    "flashinfer_python-0.7.2.post1.dist-info": ({"build_backend.py"}, "the wheel's PEP 517 build hook, never imported"),
    # FlashInfer's and torch-c-dlpack-ext's wheels both install a top-level build_backend.py; whichever installs last
    # owns the file, so exactly one of the two RECORDs matches it (here FlashInfer's, sha256 VKaUKNp5…).
    "torch_c_dlpack_ext-0.1.5.dist-info": ({"build_backend.py"}, "the wheel's PEP 517 build hook, never imported; "
                                           "FlashInfer's wheel installs the same top-level file name"),
    "pynvvideocodec-2.0.4.dist-info": ({"PyNvVideoCodec/PyNvVideoCodec_121.cpython-312-x86_64-linux-gnu.so",
                                        "PyNvVideoCodec/PyNvVideoCodec_130.cpython-312-x86_64-linux-gnu.so"},
                                       "NVIDIA's video codec bindings, not imported by SkyRL, vLLM or IsoExec"),
}
SHARED = ("code.isoexec.commit", "code.isoexec.dirty", "code.skyrl.commit", "code.skyrl.dirty",
          "venv.record.summary", "venv.freeze_sha256", "venv.python", "checkpoint.manifest_sha256",
          "checkpoint.files", "data.sha256", "harness.sha256", "runtime.driver", "runtime.nvcc", "runtime.torch",
          "runtime.torch_cuda", "runtime.nccl", "runtime.cudnn", "gpus.uuids", "host.name", "host.kernel",
          "deployment.sha256")


def run(cmd, timeout=120, **kw) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=True, **kw).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return f"unavailable: {type(exc).__name__}"


def sha256_file(path: Path, chunk: int = 16 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


class HashCache:
    """sha256 of a file's bytes, keyed by (device, inode, size, mtime_ns, ctime_ns) of the file a path resolves to;
    ctime changes on every write or metadata change and cannot be set by a user, so a hit is the same bytes."""

    def __init__(self, name: str):
        self.path = CACHE / f"{name}.json"
        try:
            self.data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            self.data = {}
        self.hits = self.misses = 0

    @staticmethod
    def key(path: Path) -> str:
        st = os.stat(path)            # follows symlinks
        return f"{st.st_dev}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}:{st.st_ctime_ns}"

    def digest(self, path: Path) -> str:
        key = self.key(path)
        if key in self.data:
            self.hits += 1
            return self.data[key]
        self.misses += 1
        value = sha256_file(path)
        self.data[key] = value
        return value

    def save(self):
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data))
        tmp.replace(self.path)


# ---------------------------------------------------------------------------------------------------- code
def git_tree(path: Path) -> dict:
    top = run(["git", "-C", str(path), "rev-parse", "--show-toplevel"])
    if not top.startswith("/"):
        return dict(path=str(path), error=top)
    status = run(["git", "-C", top, "status", "--porcelain", "--untracked-files=all"])
    lines = [l for l in status.splitlines() if l.strip()] if not status.startswith("unavailable") else [status]
    return dict(path=top, commit=run(["git", "-C", top, "rev-parse", "HEAD"]),
                branch=run(["git", "-C", top, "rev-parse", "--abbrev-ref", "HEAD"]),
                dirty=sorted(l for l in lines if not l.startswith("??")),
                untracked=sorted(l[3:] for l in lines if l.startswith("??"))[:200],
                remotes={r: run(["git", "-C", top, "remote", "get-url", r])
                         for r in run(["git", "-C", top, "remote"]).split() if r})


# ---------------------------------------------------------------------------------------------------- venv
def verify_records(python: str) -> dict:
    """Every installed distribution's files against its RECORD sha256 (the files a RECORD lists with a hash)."""
    code = ("import json, site, sysconfig; print(json.dumps({'purelib': sysconfig.get_path('purelib'), "
            "'platlib': sysconfig.get_path('platlib'), 'prefix': __import__('sys').prefix}))")
    paths = json.loads(run([python, "-c", code], env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}))
    cache = HashCache("venv-record")
    dists, problems = {}, []
    for sp in sorted({paths["purelib"], paths["platlib"]}):
        jobs = []
        for info in sorted(Path(sp).glob("*.dist-info")):
            record = info / "RECORD"
            if not record.is_file():
                dists[info.name] = dict(error="no RECORD")
                continue
            rows = [r for r in csv.reader(record.read_text().splitlines()) if len(r) >= 2 and r[1].startswith("sha256=")]
            jobs.append((info.name, sp, rows))

        def check(job):
            name, root, rows = job
            bad, missing = [], []
            for row in rows:
                p = Path(os.path.normpath(os.path.join(root, row[0])))
                if not p.exists():
                    missing.append(row[0])
                    continue
                got = base64.urlsafe_b64encode(bytes.fromhex(cache.digest(p))).rstrip(b"=").decode()
                if got != row[1][7:]:
                    bad.append(row[0])
            files, reason = ACCEPTED_MODIFIED.get(name, (set(), ""))
            accepted = sorted(b for b in bad if b in files)
            bad = [b for b in bad if b not in files]
            return name, dict(files=len(rows), modified=len(bad), missing=len(missing), modified_examples=bad[:10],
                              missing_examples=missing[:10], accepted=accepted, accepted_reason=reason if accepted else "")

        with ThreadPoolExecutor(max_workers=16) as pool:
            for name, result in pool.map(check, jobs):
                dists[name] = result
                if result["modified"] or result["missing"]:
                    problems.append(f"{name}: {result['modified']} modified, {result['missing']} missing "
                                    f"(e.g. {(result['modified_examples'] + result['missing_examples'])[:3]})")
    cache.save()
    summary = dict(distributions=len(dists), files=sum(d.get("files", 0) for d in dists.values()),
                   modified=sum(d.get("modified", 0) for d in dists.values()),
                   missing=sum(d.get("missing", 0) for d in dists.values()),
                   accepted={k: d["accepted"] for k, d in dists.items() if d.get("accepted")})
    return dict(paths=paths, summary=summary, problems=problems, distributions=dists,
                cache=dict(hits=cache.hits, misses=cache.misses))


def freeze(python: str) -> list[str]:
    out = run([python, "-m", "pip", "freeze", "--all"], timeout=300, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    if not out.startswith("unavailable"):
        return sorted(out.splitlines())
    code = ("import importlib.metadata as m, json\nout=[]\nfor d in m.distributions():\n"
            "    du = d.read_text('direct_url.json')\n"
            "    out.append(f\"{d.metadata['Name']}=={d.version}\" + (f\" @ {json.loads(du).get('url')}\" if du else ''))\n"
            "print('\\n'.join(sorted(out)))")
    return sorted(run([python, "-c", code], timeout=300, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}).splitlines())


# ---------------------------------------------------------------------------------------------------- checkpoint
def manifest(ckpt: Path) -> dict:
    ckpt = Path(ckpt)
    files = []
    for top, dirs, names in os.walk(ckpt, followlinks=True):     # symlinked directories too (pathlib does not)
        dirs[:] = sorted(d for d in dirs if d != ".cache")
        files += [Path(top) / n for n in names if (Path(top) / n).is_file()]
    files.sort()
    cache = HashCache("checkpoint")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=16) as pool:
        digests = list(pool.map(cache.digest, files))
    cache.save()
    entries = {p.relative_to(ckpt).as_posix(): dict(size=p.stat().st_size, sha256=d,
                                                     target=os.path.realpath(p) if p.is_symlink() else None)
               for p, d in zip(files, digests)}
    canonical = json.dumps({k: [v["size"], v["sha256"]] for k, v in entries.items()}, sort_keys=True,
                           separators=(",", ":"))
    return dict(path=str(ckpt), files=len(entries), total_bytes=sum(v["size"] for v in entries.values()),
                manifest_sha256=hashlib.sha256(canonical.encode()).hexdigest(),
                config_sha256=entries.get("config.json", {}).get("sha256"),
                index_sha256=entries.get("model.safetensors.index.json", {}).get("sha256"),
                hashing=dict(seconds=round(time.time() - t0, 1), cache_hits=cache.hits, cache_misses=cache.misses),
                entries=entries)


# ---------------------------------------------------------------------------------------------------- host
def gpus(cards) -> list[dict]:
    fields = ("index,uuid,name,pci.bus_id,driver_version,vbios_version,memory.total,memory.used,temperature.gpu,"
              "power.limit,power.draw,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem,clocks.applications.graphics,"
              "clocks_event_reasons.active,persistence_mode,ecc.errors.uncorrected.volatile.total,compute_mode")
    out = []
    for line in run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"]).splitlines():
        values = [v.strip() for v in line.split(",")]
        row = dict(zip(fields.split(","), values))
        if not cards or int(row.get("index", -1)) in cards:
            out.append(row)
    return out


def runtime(python: str) -> dict:
    code = ("import json, torch\nout = dict(torch=torch.__version__, torch_cuda=torch.version.cuda, "
            "torch_git=torch.version.git_version)\n"
            "try: out['nccl'] = '.'.join(map(str, torch.cuda.nccl.version()))\nexcept Exception as e: out['nccl'] = repr(e)\n"
            "out['cudnn'] = torch.backends.cudnn.version()\nprint(json.dumps(out))")
    info = json.loads(run([python, "-c", code], env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}) or "{}")
    cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    info.update(cuda_home=cuda_home, cuda_home_real=os.path.realpath(cuda_home),
                nvcc=run([f"{cuda_home}/bin/nvcc", "--version"]).splitlines()[-1:],
                driver=sorted(set(run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
                                  .splitlines())),
                nvidia_smi_cuda=next((l.split("CUDA Version:")[1].strip(" |") for l in run(["nvidia-smi"]).splitlines()
                                      if "CUDA Version:" in l), None))
    return info


def tree_sha256(root: Path, pattern="*") -> dict:
    files = sorted(p for p in root.rglob(pattern) if p.is_file() and "__pycache__" not in p.parts)
    per = {p.relative_to(root).as_posix(): sha256_file(p) for p in files}
    return dict(files=per, sha256=hashlib.sha256(json.dumps(per, sort_keys=True).encode()).hexdigest())


# ---------------------------------------------------------------------------------------------------- record
def record(a) -> int:
    run_dir = Path(a.run)
    cards = [int(c) for c in a.cards.split(",") if c]
    iso, sky = git_tree(Path(a.root)), git_tree(Path(a.skyrl))
    problems = []
    for name, tree, want in (("IsoExec", iso, a.expect_isoexec), ("SkyRL", sky, a.expect_skyrl)):
        if "commit" not in tree:
            problems.append(f"{name} at {tree['path']} is not a git checkout")
            continue
        if want and not tree["commit"].startswith(want):
            problems.append(f"{name} {tree['path']} is at {tree['commit']}, not the pinned {want}")
        if a.final and (not want or len(want) != 40):
            problems.append(f"a final arm needs the full 40-hex pinned {name} commit")
        if a.final and tree["dirty"]:
            problems.append(f"{name} {tree['path']} has uncommitted changes: {tree['dirty'][:10]}")
    venv = verify_records(a.python)
    problems += [f"venv RECORD: {p}" for p in venv["problems"]]
    frozen = freeze(a.python)
    ck = manifest(Path(a.checkpoint))
    refused = []
    if a.expect_manifest and ck["manifest_sha256"] != a.expect_manifest:
        refused.append(f"checkpoint {a.checkpoint} has manifest {ck['manifest_sha256']}, not the expected "
                       f"{a.expect_manifest}")
    problems += refused
    data = {name: sha256_file(Path(a.data) / name) for name in ("train.parquet", "validation.parquet")}
    harness = tree_sha256(HERE)
    deployment = Path(a.root) / "isoexec/models/deepseek_v4_1_flash/deploy/node1x4_gsm8k_lowbit.json"
    out = dict(
        arm=a.arm, recorded_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), final=a.final,
        host=dict(name=socket.gethostname(), kernel=platform.release(),
                  boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip()),
        code=dict(isoexec=iso, skyrl=sky, expected=dict(isoexec=a.expect_isoexec, skyrl=a.expect_skyrl,
                                                         manifest=a.expect_manifest)),
        venv=dict(python=a.python, record=venv, freeze=frozen,
                  freeze_sha256=hashlib.sha256("\n".join(frozen).encode()).hexdigest()),
        checkpoint=ck, data=dict(dir=a.data, sha256=data),
        harness=dict(sha256=harness["sha256"], files=harness["files"],
                     launcher_sha256=harness["files"].get("run_v41_3arm.sh"),
                     entry_sha256=sha256_file(Path(a.root) / "examples/run_v41_gsm8k.py")),
        deployment=dict(path=str(deployment), sha256=sha256_file(deployment) if deployment.is_file() else None),
        runtime=runtime(a.python), gpus=dict(cards=cards, uuids=[g.get("uuid") for g in gpus(cards)],
                                             detail=gpus(cards)),
        problems=problems)
    out["checkpoint"]["entries_sha256"] = hashlib.sha256(json.dumps(ck["entries"], sort_keys=True).encode()).hexdigest()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "provenance.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    s = venv["summary"]
    print(f"provenance: IsoExec {iso.get('commit', '?')[:12]} ({len(iso.get('dirty', []))} dirty), SkyRL "
          f"{sky.get('commit', '?')[:12]} ({len(sky.get('dirty', []))} dirty); venv {s['distributions']} dists "
          f"{s['files']} files, {s['modified']} modified, {s['missing']} missing; checkpoint {ck['files']} files "
          f"{ck['total_bytes'] / 2**30:.1f} GiB manifest {ck['manifest_sha256'][:16]} "
          f"({ck['hashing']['cache_misses']} hashed, {ck['hashing']['cache_hits']} cached)", flush=True)
    if problems:
        print("PROVENANCE PROBLEMS\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1 if a.final or refused else 0
    return 0


def dig(d, path):
    for part in path.split("."):
        d = d.get(part) if isinstance(d, dict) else None
    return d


def compare(a) -> int:
    recs = {r: json.loads((Path(r) / "provenance.json").read_text()) for r in a.runs}
    base = a.runs[0]
    diffs = []
    for field in SHARED:
        values = {r: dig(rec, field) for r, rec in recs.items()}
        if any(json.dumps(v, sort_keys=True) != json.dumps(values[base], sort_keys=True) for v in values.values()):
            diffs.append(dict(field=field, values={Path(r).name: v for r, v in values.items()}))
    print(json.dumps(dict(runs=a.runs, shared_fields=SHARED, differences=diffs), indent=1, default=str))
    return 1 if diffs else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    for name in ("run", "arm", "root", "skyrl", "python", "checkpoint", "data"):
        r.add_argument(f"--{name}", required=True)
    r.add_argument("--expect-isoexec", default="")
    r.add_argument("--expect-skyrl", default="")
    r.add_argument("--expect-manifest", default="", help="refuse the arm (final or not) unless the checkpoint has it")
    r.add_argument("--cards", default="1,2,4,5")
    r.add_argument("--final", action="store_true")
    m = sub.add_parser("manifest")
    m.add_argument("checkpoint")
    m.add_argument("--output")
    c = sub.add_parser("compare")
    c.add_argument("runs", nargs="+")
    a = ap.parse_args()
    if a.cmd == "record":
        return record(a)
    if a.cmd == "manifest":
        ck = manifest(Path(a.checkpoint))
        text = json.dumps(ck, indent=1, sort_keys=True)
        if a.output:
            Path(a.output).write_text(text + "\n")
        print(f"{ck['files']} files, {ck['total_bytes'] / 2**30:.1f} GiB, manifest {ck['manifest_sha256']} "
              f"({ck['hashing']})")
        return 0
    return compare(a)


if __name__ == "__main__":
    sys.exit(main())
