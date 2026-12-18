"""Node provenance for v41_flash_run_record.py: installed wheels against their RECORD, and a sha256 cache."""
from __future__ import annotations

import base64
import csv
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CACHE: Path | None = None       # set by v41_flash_run_record.py (node-local storage)
# A digest is cached only for a file whose ctime is at least this old: two writes within one timestamp tick (10 ms at
# HZ=100, up to 2 s on some filesystems) leave the same key.
SETTLED_NS = 2_000_000_000
# Installed files allowed to differ from their RECORD (never imported by either arm).
ACCEPTED_MODIFIED = {
    "flashinfer_python-0.7.2.post1.dist-info": ({"build_backend.py"}, "the wheel's PEP 517 build hook, never imported"),
    "torch_c_dlpack_ext-0.1.5.dist-info": ({"build_backend.py"}, "the wheel's PEP 517 build hook, never imported; "
                                           "FlashInfer's wheel installs the same top-level file name"),
    "pynvvideocodec-2.0.4.dist-info": ({"PyNvVideoCodec/PyNvVideoCodec_121.cpython-312-x86_64-linux-gnu.so",
                                        "PyNvVideoCodec/PyNvVideoCodec_130.cpython-312-x86_64-linux-gnu.so"},
                                       "NVIDIA's video codec bindings, not imported by SkyRL, vLLM or IsoExec"),
}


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
    """sha256 cache keyed by (dev, inode, size, mtime, ctime). A user cannot set ctime, and a file changed less than
    SETTLED_NS ago is hashed but not cached, so a later write always changes the key: a hit is the same bytes."""

    def __init__(self, name: str):
        self.path = CACHE / f"{name}.json"
        try:
            self.data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            self.data = {}
        self.hits = self.misses = 0

    @staticmethod
    def key(st: os.stat_result) -> str:
        return f"{st.st_dev}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}:{st.st_ctime_ns}"

    def digest(self, path: Path) -> str:
        now, st = time.time_ns(), os.stat(path)        # both before the read
        key = self.key(st)
        if key in self.data:
            self.hits += 1
            return self.data[key]
        self.misses += 1
        value = sha256_file(path)
        if now - st.st_ctime_ns >= SETTLED_NS:
            self.data[key] = value
        return value

    def save(self):
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data))
        tmp.replace(self.path)


def verify_records(python: str) -> dict:
    """Every installed distribution's files against its RECORD sha256."""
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


def dig(d, path):
    """The value at a dotted ``path`` of nested dicts, or None."""
    for key in path.split("."):
        d = d.get(key) if isinstance(d, dict) else None
    return d

