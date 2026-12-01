"""Compare all official mHC tensors against each runtime's loaded registered Parameters on CPU."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from isoexec.compiler.realization.weights import load_weights
from isoexec.compiler.source import ModelSource
from isoexec.models.glm5_3_flash import config, layers, runtime
from isoexec.ops.mm.mm_sm100.segments import Region
from isoexec.schema import Axis, Placement


def audit(path, side):
    source = ModelSource("isoexec.models.glm5_3_flash")
    raw = json.loads((path / "config.json").read_text())
    hf = source.build_config(raw)
    g = config.geometry(raw)
    assert not g.checkpoint_fp8
    dep = config.Deployment(nodes=1, gpus_per_node=1, engine=config.EnginePlacement(tp=1, ep=1),
                            trainer=config.TrainerPlacement(tp=1, ep=1, dp=1), projection="bf16_master", target_batch=128)
    one = Axis(1, 0)
    place = Placement(one, one, one, one, one, one, side, 8, "fp32")
    ck = layers.Checkpoint(path, device="cpu")
    digest = hashlib.sha256()
    compared = 0
    sites = []
    try:
        for idx in range(len(g.layers)):
            layer = runtime.GlmLayer(g, dep, idx)
            layer.apply_placement(place, site=f"layers.{idx}")
            # Only the six mHC parameters need real backing storage for this scoped load.
            names = [f"hc_{part}_{key}" for part in ("attn", "ffn") for key in ("fn", "scale", "base")]
            for name in names:
                p = getattr(layer, name)
                setattr(layer, name, nn.Parameter(torch.empty_like(p, device="cpu"), requires_grad=p.requires_grad))
            model = nn.Module()
            model.layers = nn.ModuleDict({str(idx): layer})
            orig = {name: ck.get(f"{layer.checkpoint_prefix()}.{name}") for name in names}
            loaded = load_weights(model, ((f"{layer.checkpoint_prefix()}.{n}", v) for n, v in orig.items()),
                                  source=source, hf_config=hf, side=side)
            assert loaded == {f"layers.{idx}.{n}" for n in names}
            block = layer.body()
            assert block.mhc_region == Region(24, 128)
            for part in ("attn", "ffn"):
                w = getattr(block.w, "hc_" + part)
                for key in ("fn", "scale", "base"):
                    name = f"hc_{part}_{key}"
                    direct, p = orig[name], getattr(w, key)
                    assert p is getattr(layer, name)
                    assert p.shape == direct.shape and p.dtype == direct.dtype
                    assert torch.equal(p.detach().view(torch.uint8), direct.view(torch.uint8))
                    digest.update(f"{idx}.{name}".encode())
                    digest.update(p.detach().view(torch.uint8).numpy().tobytes())
                    compared += p.numel() * p.element_size()
                sites.append(f"layers.{idx}.hc_{part}")
    finally:
        ck.close()
    return dict(side=side, layers=len(g.layers), sites=len(sites), tensors=len(sites)*3, bytes=compared,
                sha256=digest.hexdigest(), fn="bf16", base="fp32", scale="fp32", region=[24, 128])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    args = ap.parse_args()
    sides = [audit(args.checkpoint, side) for side in ("engine", "trainer")]
    assert sides[0]["sha256"] == sides[1]["sha256"]
    print(json.dumps(sides, indent=2))
