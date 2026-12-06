"""Write a reduced-depth GLM-5.3-Flash checkpoint: chosen decoder layers of the released FP8 or BF16 checkpoint, byte for byte.

    python examples/prepare_glm53_slice.py --source /path/GLM-5.3-Flash --layers 0,1,2,3,4,7 --out /path/slice
    python examples/prepare_glm53_slice.py --source ... --layers ... --plan        # sizes only (headers, no payload)

What is written (the FL subset convention, ``isoexec_subset`` with layout ``renamed``, as ``deepseek_v4_1_flash``):

* every tensor of ``model.language_model.layers.{s}`` for the chosen released layers ``s`` UNDER ITS RELEASED KEY, the
  embedding, the final norm and the LM head -- the payload bytes of the released shards, copied unchanged (FP8 codes
  and their FP32 block multipliers stay as released). Not written: the vision tower, the MTP row, other layers.
* ``config.json``: the released config with the per-layer lists of ``text_config`` cut to the chosen layers
  (``layer_types``, ``mlp_layer_types``, ``indexer_types``; ``linear_attn_config.kda_layers`` / ``full_attn_layers``
  as ROW indices), ``num_hidden_layers`` = rows, no MTP row, and at the root
  ``isoexec_subset = {"layer_sources": [...], "layout": "renamed", "source": <name>}``. The model package maps
  ``layers.{s}`` to its row (``isoexec/models/glm5_3_flash/weight.py``).
* the tokenizer and template files, copied.

Every written tensor is read back and its SHA-256 compared with the released payload's.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
from pathlib import Path

TEXT = "model.language_model."
SIDE_FILES = ("LICENSE", "README.md", "chat_template.jinja", "generation_config.json", "processor_config.json",
              "tokenizer.json", "tokenizer_config.json")
SHARD_BYTES = 5 * 2 ** 30
CHUNK = 64 * 2 ** 20


def header(path: Path) -> tuple[dict, int]:
    """``(tensor records, payload offset)`` of one safetensors file."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def subset_config(config: dict, layers: list[int], source: str) -> dict:
    out = json.loads(json.dumps(config))
    text = out["text_config"]
    released = len(text["layer_types"])
    if not layers or layers != sorted(set(layers)) or layers[0] < 0 or layers[-1] >= released:
        raise SystemExit(f"--layers must be ascending released layer ids below {released}, got {layers}")
    for name in ("layer_types", "mlp_layer_types", "indexer_types"):
        if name in text:
            text[name] = [text[name][s] for s in layers]
    text["num_hidden_layers"] = len(layers)
    text["num_nextn_predict_layers"] = 0
    lin = text.get("linear_attn_config")
    if lin is not None:
        lin["kda_layers"] = [row for row, kind in enumerate(text["layer_types"]) if kind == "linear_attention"]
        lin["full_attn_layers"] = [row for row, kind in enumerate(text["layer_types"]) if kind != "linear_attention"]
    out["isoexec_subset"] = {"layer_sources": layers, "layout": "renamed", "source": source}
    return out


def plan(src: Path, layers: list[int]) -> list[dict]:
    """The tensors to copy, in the released index's order: ``{key, file, dtype, shape, begin, end}``."""
    index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    keep = tuple(f"{TEXT}layers.{s}." for s in layers)
    wanted = [k for k in index if k == "lm_head.weight" or k.startswith((f"{TEXT}embed_tokens.", f"{TEXT}norm.") + keep)]
    headers = {f: header(src / f) for f in sorted({index[k] for k in wanted})}
    records = []
    for key in wanted:
        tensors, base = headers[index[key]]
        t = tensors[key]
        a, b = t["data_offsets"]
        records.append({"key": key, "file": index[key], "dtype": t["dtype"], "shape": t["shape"],
                        "begin": base + a, "end": base + b})
    for s in layers:
        if not any(r["key"].startswith(f"{TEXT}layers.{s}.") for r in records):
            raise SystemExit(f"the released checkpoint has no tensor of layer {s}")
    return records


def shards(records: list[dict]) -> list[list[dict]]:
    out, size = [[]], 0
    for r in records:
        n = r["end"] - r["begin"]
        if out[-1] and size + n > SHARD_BYTES:
            out.append([])
            size = 0
        out[-1].append(r)
        size += n
    return out


def write_shard(src: Path, path: Path, records: list[dict]) -> dict:
    """One safetensors file holding ``records``' payload bytes in order. Returns ``{key: sha256 of the payload}``."""
    meta, at = {"__metadata__": {"format": "pt"}}, 0
    for r in records:
        n = r["end"] - r["begin"]
        meta[r["key"]] = {"dtype": r["dtype"], "shape": r["shape"], "data_offsets": [at, at + n]}
        at += n
    head = json.dumps(meta, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)
    digests, handles = {}, {}
    with open(path, "wb") as out:
        out.write(struct.pack("<Q", len(head)))
        out.write(head)
        for r in records:
            f = handles.get(r["file"])
            if f is None:
                f = handles[r["file"]] = open(src / r["file"], "rb")
            f.seek(r["begin"])
            left, h = r["end"] - r["begin"], hashlib.sha256()
            while left:
                block = f.read(min(CHUNK, left))
                if not block:
                    raise SystemExit(f"{r['file']}: short read of {r['key']}")
                h.update(block)
                out.write(block)
                left -= len(block)
            digests[r["key"]] = h.hexdigest()
    for f in handles.values():
        f.close()
    return digests


def verify(path: Path, digests: dict) -> int:
    """Read every tensor of the written file back; its SHA-256 must be the released payload's. Returns the bytes."""
    tensors, base = header(path)
    total = 0
    with open(path, "rb") as f:
        for key, want in digests.items():
            a, b = tensors[key]["data_offsets"]
            f.seek(base + a)
            left, h = b - a, hashlib.sha256()
            while left:
                block = f.read(min(CHUNK, left))
                h.update(block)
                left -= len(block)
            if h.hexdigest() != want:
                raise SystemExit(f"{path.name}: {key} differs from the released payload")
            total += b - a
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, type=Path, help="the released GLM-5.3-Flash checkpoint")
    ap.add_argument("--layers", required=True, help="released decoder layer ids, ascending, comma separated")
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="new directory for the reduced-depth checkpoint")
    action.add_argument("--plan", action="store_true", help="print the sizes; read headers only")
    args = ap.parse_args()
    layers = [int(v) for v in args.layers.split(",")]
    config = subset_config(json.loads((args.source / "config.json").read_text()), layers, args.source.name)
    records = plan(args.source, layers)
    total = sum(r["end"] - r["begin"] for r in records)
    text = config["text_config"]
    per_layer = {s: sum(r["end"] - r["begin"] for r in records if r["key"].startswith(f"{TEXT}layers.{s}."))
                 for s in layers}
    print(f"released layers {layers} -> rows 0..{len(layers) - 1}: attention {text['layer_types']}, mlp "
          f"{text['mlp_layer_types']}; {len(records):,} tensors, {total:,} payload bytes ({total / 2**30:.2f} GiB); "
          f"per layer {per_layer}", flush=True)
    if args.plan:
        return
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    groups = shards(records)
    weight_map, copied = {}, 0
    for i, group in enumerate(groups, 1):
        name = f"model-{i:05d}-of-{len(groups):05d}.safetensors"
        digests = write_shard(args.source, out / name, group)
        copied += verify(out / name, digests)
        weight_map.update({r["key"]: name for r in group})
        print(f"  {name}: {len(group):,} tensors, read back and equal to the released payload", flush=True)
    if copied != total:
        raise SystemExit(f"copied {copied} of {total} bytes")
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total},
                                                                  "weight_map": weight_map}, indent=1))
    (out / "config.json").write_text(json.dumps(config, indent=2))
    for name in SIDE_FILES:
        if (args.source / name).is_file():
            shutil.copy2(args.source / name, out / name)
    print(f"wrote {out}: {len(groups)} shards, {total:,} payload bytes, every tensor verified by SHA-256", flush=True)


if __name__ == "__main__":
    main()
