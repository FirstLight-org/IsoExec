"""The trace bundle: one directory an engine host writes and a trainer host scores. CPU only (numpy).

    <dir>/manifest.json          written last; a directory without it is not a bundle
    <dir>/prompt_ids.npy         <i4 [sum of prompt lengths]      prompt token ids, sequences concatenated
    <dir>/prompt_offsets.npy     <i8 [N + 1]                      sequence i's prompt is [o[i], o[i + 1])
    <dir>/generated_ids.npy      <i4 [G]                          sampled token ids, sequences concatenated
    <dir>/generated_offsets.npy  <i8 [N + 1]                      sequence i's tokens are [o[i], o[i + 1])
    <dir>/logprobs.npy           <f4 [G]                          the engine's logprob of each SAMPLED token
    <dir>/finish_reason.npy      |u1 [N]                          index into ``FINISH_REASONS``
    <dir>/prompt_index.npy       <i4 [N]                          the prompt-file row the sequence sampled from

``logprobs.npy`` holds the fp32 values the engine produced, bit for bit (``exact_fp32`` refuses a value that
is not one); there are no full-vocabulary rows. Every array is little-endian with a fixed dtype, and the
manifest records each file's sha256, dtype and shape, so a bundle copied with scp or rsync verifies itself
(``read``). The manifest also states what the trainer host must match before it scores: the model
(``model_identity``), the engine's op-class record and its declared function flags.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

FORMAT = "isoexec-hetero-trace"
VERSION = 1
MANIFEST = "manifest.json"
#: Data files and their on-disk dtypes.
ARRAYS = {
    "prompt_ids.npy": "<i4", "prompt_offsets.npy": "<i8", "generated_ids.npy": "<i4",
    "generated_offsets.npy": "<i8", "logprobs.npy": "<f4", "finish_reason.npy": "|u1", "prompt_index.npy": "<i4",
}
FINISH_REASONS = ("stop", "length")
#: Files of a checkpoint directory that identify its tokenizer (those present are hashed).
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt",
                   "added_tokens.json", "special_tokens_map.json")


class BundleRefusal(RuntimeError):
    """The bundle is damaged, or it does not belong to what this host would score it with."""


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def _digest(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


# ------------------------------------------------------------------------------ identities ---------

def model_identity(path: str | Path, workers: int = 8) -> dict:
    """Name, config hash and weights digest of a local checkpoint directory.

    Every ``*.safetensors`` file is hashed in full (52 GB take about 6 s warm with 8 threads on the H100
    host); ``weights_sha256`` covers their names, sizes and hashes, so it is equal on two hosts exactly
    when they hold the same weight files.
    """
    root = Path(path)
    config = root / "config.json"
    names = sorted(p.name for p in root.glob("*.safetensors"))
    if not config.is_file() or not names:
        raise BundleRefusal(f"{root} is not a checkpoint directory (config.json and *.safetensors)")
    with ThreadPoolExecutor(workers) as pool:
        hashes = list(pool.map(lambda name: sha256_file(root / name), names))
    files = {name: {"size": (root / name).stat().st_size, "sha256": sha} for name, sha in zip(names, hashes)}
    raw = json.loads(config.read_text())
    text = raw.get("text_config") or raw
    return {
        "name": root.resolve().name, "model_type": raw.get("model_type"), "vocab": text.get("vocab_size"),
        "config_sha256": sha256_file(config),
        "weights_sha256": _digest([f"{name} {files[name]['size']} {files[name]['sha256']}" for name in names]),
        "weights_bytes": sum(f["size"] for f in files.values()), "weights_files": files,
    }


def tokenizer_identity(path: str | Path) -> dict:
    root = Path(path)
    files = {name: sha256_file(root / name) for name in TOKENIZER_FILES if (root / name).is_file()}
    if not files:
        raise BundleRefusal(f"{root} holds no tokenizer file ({', '.join(TOKENIZER_FILES)})")
    return {"files": files, "sha256": _digest([f"{name} {sha}" for name, sha in sorted(files.items())])}


def require_same_model(theirs: dict, mine: dict, *, who: str = "the bundle's engine", here: str = "this host") -> None:
    """Refuse unless both hosts hold the same config and the same weight files."""
    for key, what in (("config_sha256", "config.json"), ("weights_sha256", "weight files")):
        if theirs.get(key) != mine.get(key):
            detail = ""
            if key == "weights_sha256":
                a, b = theirs.get("weights_files", {}), mine.get("weights_files", {})
                differ = sorted(name for name in set(a) | set(b) if a.get(name) != b.get(name))
                detail = f" Differing files: {differ[:6]}{' ...' if len(differ) > 6 else ''}."
            raise BundleRefusal(
                f"model.{key}: {who} ran {theirs.get('name')!r} with {what} {theirs.get(key)}, {here} holds "
                f"{mine.get('name')!r} with {mine.get(key)}.{detail} The two hosts would score different models; "
                f"copy the checkpoint the engine used."
            )


def require_same_flags(theirs: dict, mine: dict, *, who: str = "the bundle's engine", here: str = "this host") -> None:
    """Refuse unless both processes run the same declared function flags (``isoenv.function_flags``)."""
    differ = {name: (theirs.get(name), mine.get(name))
              for name in sorted(set(theirs) | set(mine)) if theirs.get(name) != mine.get(name)}
    if differ:
        shown = ", ".join(f"{name}: {who} {a!r}, {here} {b!r}" for name, (a, b) in differ.items())
        raise BundleRefusal(
            f"function_flags: {shown}. These flags select arithmetic (isoexec/core/flags.py, FUNCTION); the two "
            f"sides must set them identically, and the op-class record does not carry them."
        )


# ------------------------------------------------------------------------------ fp32 values ---------

def exact_fp32(values) -> np.ndarray:
    """Python floats (what vLLM's ``Logprob.logprob`` holds) as the fp32 values they came from.

    The engine computes an fp32, vLLM widens it to a Python float (exact), and this narrows it back (exact
    for a widened fp32). A value that does not survive the round trip was changed on the way, and a
    nonfinite one is not a sampled token's logprob: both are refused, never stored.
    """
    wide = np.asarray(values, dtype=np.float64)
    with np.errstate(over="ignore"):
        narrow = wide.astype("<f4")
    if not np.isfinite(wide).all() or not np.array_equal(narrow.astype(np.float64), wide):
        bad = int(np.flatnonzero(~(np.isfinite(wide) & (narrow.astype(np.float64) == wide)))[0])
        raise BundleRefusal(f"logprob {bad} is {wide[bad]!r}: not a finite fp32 value, so it is not the "
                            f"engine's selected-token logprob unchanged")
    return narrow


# ------------------------------------------------------------------------------ write / read --------

def _flat(parts: list, dtype: str) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.zeros(len(parts) + 1, dtype="<i8")
    offsets[1:] = np.cumsum([len(p) for p in parts])
    flat = np.concatenate([np.asarray(p, dtype=dtype) for p in parts]) if parts else np.zeros(0, dtype=dtype)
    return flat.astype(dtype, copy=False), offsets


def write(directory: str | Path, *, prompts: list, generated: list, logprobs: list, finish: list[str],
          prompt_index: list[int], manifest: dict) -> dict:
    """Write the arrays, then the manifest (``manifest`` plus format, counts and file hashes). One entry
    per sequence in every list; ``logprobs[i]`` is an fp32 array (``exact_fp32``) as long as ``generated[i]``."""
    directory = Path(directory)
    if (directory / MANIFEST).exists():
        raise BundleRefusal(f"{directory} already holds a bundle; every recording writes a fresh directory")
    n = len(prompts)
    if not n or not (len(generated) == len(logprobs) == len(finish) == len(prompt_index) == n):
        raise ValueError("a bundle needs at least one sequence and one entry per sequence in every list")
    for i in range(n):
        if not len(prompts[i]) or not len(generated[i]) or len(logprobs[i]) != len(generated[i]):
            raise ValueError(f"sequence {i}: needs a prompt, at least one generated token and one logprob per token")
        if np.asarray(logprobs[i]).dtype != np.dtype("<f4"):
            raise ValueError(f"sequence {i}: logprobs must be fp32 (bundle.exact_fp32), got {np.asarray(logprobs[i]).dtype}")
    prompt_ids, prompt_offsets = _flat(prompts, "<i4")
    generated_ids, generated_offsets = _flat(generated, "<i4")
    values, _ = _flat(logprobs, "<f4")
    arrays = {
        "prompt_ids.npy": prompt_ids, "prompt_offsets.npy": prompt_offsets, "generated_ids.npy": generated_ids,
        "generated_offsets.npy": generated_offsets, "logprobs.npy": values,
        "finish_reason.npy": np.asarray([FINISH_REASONS.index(r) for r in finish], dtype="|u1"),
        "prompt_index.npy": np.asarray(prompt_index, dtype="<i4"),
    }
    directory.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, array in arrays.items():
        np.save(directory / name, array, allow_pickle=False)
        files[name] = {"sha256": sha256_file(directory / name), "dtype": ARRAYS[name], "shape": list(array.shape)}
    full = {
        "format": FORMAT, "version": VERSION, **manifest, "finish_reasons": list(FINISH_REASONS),
        "counts": {"sequences": n, "prompt_tokens": int(prompt_ids.size), "generated_tokens": int(generated_ids.size),
                   "max_prompt_tokens": int(np.diff(prompt_offsets).max()),
                   "max_generated_tokens": int(np.diff(generated_offsets).max()),
                   **manifest.get("counts", {})},
        "files": files,
    }
    tmp = directory / (MANIFEST + ".tmp")
    tmp.write_text(json.dumps(full, indent=1, default=str))
    tmp.replace(directory / MANIFEST)
    return full


def read(directory: str | Path) -> tuple[dict, dict[str, np.ndarray]]:
    """``(manifest, arrays)`` after verifying the format, every file's sha256, dtype and shape, and that the
    offsets describe the arrays. Anything else raises ``BundleRefusal`` naming the file."""
    directory = Path(directory)
    path = directory / MANIFEST
    if not path.is_file():
        raise BundleRefusal(f"{directory} has no {MANIFEST}: not a (complete) trace bundle")
    manifest = json.loads(path.read_text())
    if manifest.get("format") != FORMAT or manifest.get("version") != VERSION:
        raise BundleRefusal(f"{path}: format {manifest.get('format')!r} version {manifest.get('version')!r}, "
                            f"this reader takes {FORMAT!r} version {VERSION}")
    files = manifest.get("files", {})
    if set(files) != set(ARRAYS):
        raise BundleRefusal(f"{path}: lists files {sorted(files)}, expected {sorted(ARRAYS)}")
    arrays = {}
    for name, entry in files.items():
        file = directory / name
        if not file.is_file():
            raise BundleRefusal(f"{file} is missing")
        got = sha256_file(file)
        if got != entry["sha256"]:
            raise BundleRefusal(f"sha256 of {file} is {got}, the manifest records {entry['sha256']}: the file "
                                f"changed after the engine host wrote it (copy it again)")
        array = np.load(file, allow_pickle=False)
        if array.dtype.str != ARRAYS[name] or list(array.shape) != entry["shape"] or array.ndim != 1:
            raise BundleRefusal(f"{file}: {array.dtype.str}{list(array.shape)}, expected {ARRAYS[name]}{entry['shape']}")
        arrays[name] = array
    n = int(manifest["counts"]["sequences"])
    for ids, offsets in (("prompt_ids.npy", "prompt_offsets.npy"), ("generated_ids.npy", "generated_offsets.npy")):
        o = arrays[offsets]
        if o.size != n + 1 or o[0] != 0 or o[-1] != arrays[ids].size or (np.diff(o) < 1).any():
            raise BundleRefusal(f"{directory / offsets} does not cut {ids} into {n} nonempty sequences")
    if (arrays["logprobs.npy"].size != arrays["generated_ids.npy"].size or arrays["finish_reason.npy"].size != n
            or arrays["prompt_index.npy"].size != n or arrays["finish_reason.npy"].max() >= len(FINISH_REASONS)):
        raise BundleRefusal(f"{directory}: arrays do not describe {n} sequences")
    vocab = manifest.get("model", {}).get("vocab")
    for ids in ("prompt_ids.npy", "generated_ids.npy"):
        if arrays[ids].min() < 0 or (vocab is not None and arrays[ids].max() >= vocab):
            raise BundleRefusal(f"{directory / ids} holds token ids outside the model vocabulary {vocab}")
    return manifest, arrays


def manifest_sha256(directory: str | Path) -> str:
    return sha256_file(Path(directory) / MANIFEST)
