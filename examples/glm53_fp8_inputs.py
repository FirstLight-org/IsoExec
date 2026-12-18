"""Write the GEOMETRIES and EPILOGUES inputs of the GLM FP8 checks from a released checkpoint (no GPU, no tensor read).

    python examples/glm53_fp8_inputs.py CHECKPOINT --geometries geometries.json --epilogues epilogues.json

GEOMETRIES (examples/check_glm53_fp8_ue8m0.py, examples/prebuild_glm53_fp8.py): {weight name: {"shape": {"N", "K"}}},
one entry per distinct shape of the checkpoint's FP8 projections -- the weights that carry a ``weight_scale_inv``
tensor under ``model.language_model.layers.`` -- named by the first such weight in sorted order. Shapes come from the
safetensors headers. The run refuses a checkpoint in which two weights of one shape differ in the deployment's
divisibility class (isoexec/ops/mm/glm_fp8_sm100/deployment.py), since the checks hold one schedule per shape.

EPILOGUES (examples/check_glm53_fp8_moe_ue8m0.py): {"glm_fp8_expert_combine": {"shape": {"E", "H", "TOPK"}}} from
config.json (routed experts, hidden size, experts per token).
"""
import argparse
import json
from pathlib import Path
import struct

from isoexec.ops.mm.glm_fp8_sm100 import deployment as dep

PREFIX = "model.language_model.layers."
SCALE = ".weight_scale_inv"


def header(path):
    """The tensor table of one safetensors file: {name: {"dtype", "shape", "data_offsets"}}."""
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(length))


def geometries(checkpoint):
    mapping = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    tables = {shard: header(checkpoint / shard) for shard in sorted(set(mapping.values()))}
    names = sorted(key[len(PREFIX):-len(SCALE)] for key in mapping if key.startswith(PREFIX) and key.endswith(SCALE))
    out, divisible = {}, {}
    for name in names:
        key = f"{PREFIX}{name}.weight"
        n, k = tables[mapping[key]][key]["shape"]
        if divisible.setdefault((n, k), dep.is_divisible(dep.PRODUCTION, name)) != dep.is_divisible(dep.PRODUCTION, name):
            raise ValueError(f"{name}: another weight of shape [{n}, {k}] has the other divisibility class")
        if (n, k) not in {(g["shape"]["N"], g["shape"]["K"]) for g in out.values()}:
            out[name] = {"shape": {"N": n, "K": k}}
    return out


def epilogues(checkpoint):
    text = json.loads((checkpoint / "config.json").read_text())["text_config"]
    return {"glm_fp8_expert_combine": {"shape": {"E": text["n_routed_experts"], "H": text["hidden_size"],
                                                 "TOPK": text["num_experts_per_tok"]}}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--geometries", type=Path)
    parser.add_argument("--epilogues", type=Path)
    args = parser.parse_args()
    if args.geometries:
        args.geometries.write_text(json.dumps(geometries(args.checkpoint), indent=1) + "\n")
    if args.epilogues:
        args.epilogues.write_text(json.dumps(epilogues(args.checkpoint), indent=1) + "\n")


if __name__ == "__main__":
    main()
