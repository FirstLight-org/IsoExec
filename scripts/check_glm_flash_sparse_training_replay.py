"""Compare released sparse-attention gradients from the same SkyRL sampled-token loss in two processes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch


def replay(args):
    import torch
    from isoexec.models.glm5_3_flash import config, model, seams
    from isoexec.schema import Axis, Placement
    from isoexec.ops.attention.sparse_sm100._extension import extension

    root = Path(model.__file__).resolve().parents[3]
    sys.path.insert(0, str(root / "scripts"))
    from check_glm_flash_serving_logprobs import trajectories

    run = json.loads((args.serving / "rollout.json").read_bytes())
    weights_dir = Path(run["checkpoint"])
    index_hash = hashlib.sha256((weights_dir / "model.safetensors.index.json").read_bytes()).hexdigest()
    assert run["arm"] == "isoexec" and index_hash == run["checkpoint_index_sha256"]
    geom = config.geometry(json.loads((weights_dir / "config.json").read_bytes()))
    assert not geom.checkpoint_fp8 and geom.sparse_layers == (3,) and len(geom.layers) == 4
    placement = config.Deployment.load(Path(config.__file__).parent / "deploy/rollout_1x1_bf16_qualification.json")
    one = Axis(1, 0)
    trainer = Placement(one, one, one, one, one, one, "trainer", 8, "fp32")
    weights = model.ModelWeights.from_checkpoint(weights_dir, geom)
    binding = seams.projections(placement, geom=geom, placement=trainer)
    assert binding.__class__.__name__ == "Bf16CheckpointProjections" and binding.auto_training
    network = model.GlmModel(geom, weights, binding, latent_cache=placement.latent_cache)
    attention = network.blocks[3].attn
    leaves = attention.w.trainable()
    assert len(leaves) == 7
    for v in leaves.values():
        v.requires_grad_(True)
    selected = {}
    for prompt, row in trajectories(args.serving, args.inputs):
        selected.setdefault(row["row"], (prompt, row))
        if len(selected) == 2:
            break
    assert len(selected) == 2
    samples = [(p, r["ids"], r["logprobs"]) for p, r in selected.values()]
    sequences = [torch.tensor(p + ids, device="cuda") for p, ids, _ in samples]
    padded = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
    lengths = [seq.numel() for seq in sequences]
    mask = torch.arange(padded.shape[1], device="cuda")[None, :] < torch.tensor(lengths, device="cuda")[:, None]
    rows, targets, wire = [], [], []
    offset = 0
    for prompt, generated, logps in samples:
        rows.extend(range(offset + len(prompt) - 1, offset + len(prompt) - 1 + len(generated)))
        targets.extend(generated)
        wire.extend(logps)
        offset += len(prompt) + len(generated)
    inputs = []
    forward = attention.forward_train
    def record(x, *a, **kw):
        x = x.detach().requires_grad_()
        inputs.append(x)
        return forward(x, *a, **kw)
    with patch.object(attention, "forward_train", record):
        logits = network.forward_train(padded, mask).logits
        scores = network.logprobs(logits[rows].contiguous(), torch.tensor(targets, device="cuda"))
        torch.cuda.synchronize()
        assert torch.equal(scores.detach().cpu().view(torch.int32), torch.tensor(wire, dtype=torch.float32).view(torch.int32))
        variables = [*inputs, *leaves.values()]
        assert len(inputs) == 1
        gradients = torch.autograd.grad(-scores.mean(), variables)
    torch.cuda.synchronize()
    out = {}
    for name, v in zip(["input", *leaves], gradients, strict=True):
        raw = v.detach().contiguous().cpu()
        assert torch.isfinite(raw.float()).all() and raw.count_nonzero()
        out[name] = dict(elements=raw.numel(), dtype=str(raw.dtype), sha256=hashlib.sha256(raw.view(torch.uint8).numpy().tobytes()).hexdigest())
    ext = Path(extension("bwd").__file__)
    receipt = dict(gradient_hashes=out, score_hash=hashlib.sha256(scores.detach().cpu().numpy().tobytes()).hexdigest(),
                   sequence_lengths=lengths, sampled=len(targets), prompts=list(selected), checkpoint=index_hash,
                   extension=hashlib.sha256(ext.read_bytes()).hexdigest(), program=config.program_identity(geom, placement)["digest"])
    print("RELEASED_VJP " + json.dumps(receipt), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--serving", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--require-different-builds", action="store_true", help="require distinct sparse backward extension binaries")
    p.add_argument("trees", type=Path, nargs="*")
    args = p.parse_args()
    if args.worker:
        return replay(args)
    assert len(args.trees) == 2
    receipts = []
    for root in args.trees:
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", "--serving", str(args.serving),
                                 "--inputs", str(args.inputs)], cwd=root, env=dict(os.environ, PYTHONPATH=str(root)),
                                stdout=subprocess.PIPE, text=True)
        print(result.stdout, flush=True)
        result.check_returncode()
        receipts.append(json.loads(next(l.split(" ", 1)[1] for l in result.stdout.splitlines() if l.startswith("RELEASED_VJP "))))
    extensions = [receipt.pop("extension") for receipt in receipts]
    if args.require_different_builds and extensions[0] == extensions[1]:
        raise ValueError("baseline and candidate loaded the same sparse backward CUDA binary")
    assert receipts[0] == receipts[1], "released model sampled-token gradients changed"
    print("Both checkouts reproduce the same sampled scores, hidden gradient and seven named gradients.", flush=True)


if __name__ == "__main__":
    main()
