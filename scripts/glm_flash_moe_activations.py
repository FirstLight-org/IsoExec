"""Collect released GLM MoE inputs on real tokenized prompts for a paired expert-layer benchmark."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def digest(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def corpus_rows(path, checkpoint, layer):
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata()
        if (int(meta["layer"]) != layer or meta["index_sha256"] != digest(checkpoint / "model.safetensors.index.json")
                or meta["config_sha256"] != digest(checkpoint / "config.json")):
            raise ValueError("MoE activations belong to a different checkpoint or layer")
        hidden = f.get_tensor("hidden")
        offsets = f.get_tensor("offsets")
    if hidden.ndim != 2 or hidden.dtype != torch.bfloat16 or offsets[-1].item() != len(hidden):
        raise ValueError("invalid layout of captured BF16 MoE rows")
    return hidden, dict(**meta, corpus_sha256=digest(path), rows=len(hidden))


@torch.inference_mode()
def collect(checkpoint, inputs, output, layer, seqs_per_call):
    from isoexec.models.glm5_3_flash.model import GlmModel

    prompts = json.loads(inputs.read_text())["prompts"]
    if not prompts or any(not r.get("ids") for r in prompts) or seqs_per_call < 1:
        raise ValueError("expected nonempty tokenized prompts and positive batch size")
    model = GlmModel.load(checkpoint)
    block = model.blocks[layer]
    if block.dense:
        raise ValueError(f"layer {layer} has a dense FFN")
    forward = block.ffn
    rows = []

    def tap(x, *args, **kwargs):
        rows.append(x.detach().cpu())
        return forward(x, *args, **kwargs)

    # The normal packed causal forward executes every operation through this layer.
    # The CPU copy is outside every measured benchmark process.
    with patch.object(block, "ffn", tap):
        for start in range(0, len(prompts), seqs_per_call):
            batch = [torch.tensor(r["ids"], device="cuda") for r in prompts[start:start+seqs_per_call]]
            ids = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True)
            lengths = torch.tensor([len(seq) for seq in batch], device=ids.device)
            mask = torch.arange(ids.shape[1], device=ids.device)[None, :] < lengths[:, None]
            _, seq = model.streams_train(ids, mask, upto=layer+1)
            if rows[-1].shape[0] != seq.rows.numel():
                raise ValueError("captured expert rows differ from the packed request lengths")
    hidden = torch.cat(rows)
    lengths = torch.tensor([len(r["ids"]) for r in prompts], dtype=torch.int64)
    offsets = torch.nn.functional.pad(lengths.cumsum(0), (1, 0))
    if len(hidden) != offsets[-1].item() or not torch.isfinite(hidden).all():
        raise ValueError("captured BF16 corpus is incomplete or contains a nonfinite value")
    metadata = dict(layer=str(layer), inputs_sha256=digest(inputs), config_sha256=digest(checkpoint / "config.json"),
                    index_sha256=digest(checkpoint / "model.safetensors.index.json"),
                    source="causal prompt rows before the routed FFN", requests=str(len(prompts)))
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".safetensors") as staging:
        save_file(dict(hidden=hidden, offsets=offsets), staging.name, metadata=metadata)
        with open(staging.name,"rb") as f:
            os.fsync(f.fileno())
        # link publishes the finished corpus and refuses to replace an existing benchmark input.
        os.link(staging.name, output)
    print(json.dumps(dict(**metadata, rows=len(hidden), width=hidden.shape[1], sha256=digest(output))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--layer", type=int, default=3)
    p.add_argument("--sequences-per-pass", type=int, default=4)
    a = p.parse_args()
    collect(a.checkpoint, a.inputs, a.output, a.layer, a.sequences_per_pass)
