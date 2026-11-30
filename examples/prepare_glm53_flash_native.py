"""Convert a released GLM-5.3-Flash block-FP8 checkpoint to its stock BF16 control."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def convert(src, dst):
    cfg_path = src / "config.json"
    index_path = src / "model.safetensors.index.json"
    config = json.loads(cfg_path.read_text())
    quant = config.pop("quantization_config")
    if ("Glm5NextForConditionalGeneration" not in config["architectures"]
            or quant["quant_method"] != "fp8" or quant["weight_block_size"] != [128, 128]):
        raise ValueError("expected GLM-5.3-Flash with 128 by 128 block-FP8 release weights")
    if dst.exists() or dst.is_relative_to(src):
        raise ValueError("choose a new output directory outside the release checkpoint")
    index = json.loads(index_path.read_text())["weight_map"]
    out_index = {}
    scales = set()
    total = 0
    # Keep the incomplete output private until every shard is complete.
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".glm53-convert-") as folder:
        out = Path(folder) / "model"
        out.mkdir()
        for path in src.iterdir():
            if path.is_file() and path.suffix not in {".safetensors", ".bin"} and path not in {cfg_path, index_path}:
                shutil.copyfile(path, out / path.name)
        (out / cfg_path.name).write_text(json.dumps(config, indent=2) + "\n")
        for shard in sorted(set(index.values())):
            if Path(shard).name != shard:
                raise ValueError(f"unexpected shard name {shard!r}")
            weights = {}
            with safe_open(src / shard, framework="pt", device="cpu") as reader:
                for key in reader.keys():
                    if key.endswith(".weight_scale_inv"):
                        continue
                    if index.get(key) != shard:
                        raise ValueError(f"shard index mismatch for {key}")
                    x = reader.get_tensor(key)
                    if x.dtype == torch.float8_e4m3fn:
                        scale_key = key + "_scale_inv"
                        if index.get(scale_key) != shard or x.ndim != 2:
                            raise ValueError(f"missing local block scales for {key}")
                        scale = reader.get_tensor(scale_key)
                        rows, cols = x.shape
                        if scale.shape != ((rows + 127) // 128, (cols + 127) // 128):
                            raise ValueError(f"invalid scale shape for {key}")
                        bf16 = torch.empty_like(x, dtype=torch.bfloat16)
                        for start in range(0, rows, 128):
                            factors = scale[start // 128].float().repeat_interleave(128)[:cols]
                            bf16[start:start + 128] = x[start:start + 128].float() * factors
                        x = bf16
                        scales.add(scale_key)
                    weights[key] = x
                    out_index[key] = shard
                    total += x.numel() * x.element_size()
                save_file(weights, str(out / shard), metadata={"format": "pt"})
            print(shard, flush=True)
        if not scales or set(index) != set(out_index) | scales:
            raise ValueError("some checkpoint tensors or block scales were not consumed")
        (out / index_path.name).write_text(json.dumps({"weight_map": out_index, "metadata": {"total_size": total}}))
        receipt = {"source_config_sha256": digest(cfg_path), "source_index_sha256": digest(index_path),
                   "converted_matrices": len(scales), "weight_bytes": total}
        (out / "native-conversion.json").write_text(json.dumps(receipt, indent=2) + "\n")
        if dst.exists():
            raise FileExistsError(dst)
        out.rename(dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.release.resolve(), args.output.resolve())
