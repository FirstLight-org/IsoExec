"""Static training capacity of the DeepSeek-V4.1-Flash low-bit GSM8K comparison, per trainer GPU and per node, for
both arms and each multi-node declaration (CPU only; docs/v41-flash-lowbit-training-capacity.md).

    estimate_v41_flash_lowbit_training_capacity.py [CONFIG] [--deployment DEP ...] [--output capacity.json]

CONFIG is the checkpoint's config.json (default: the release fixture, with the low-bit recipe declared).

IsoExec: the model built on meta tensors with the recipe's holders, placed as the trainer places it (TP1, this rank's
EP share of the routed experts, BF16 masters beside the frozen codes), its expert tensors marked as the Megatron
binding marks them. Counted per rank: the Megatron buffers of the trainable tensors (parameter + FP32 main gradient),
the frozen codes and scales, and the two persistent derived copies the low-bit trainer keeps on the device: the BF16
decode of every FP8 projection with a master (``Fp8Linear._values``, cached under autograd) and the MegaMoE operands
packed from the local routed experts' and the shared expert's codes (``V41Layer.lowbit_experts``).

Native: SkyRL's Megatron model is counted from the checkpoint's tensors (tests/fixtures/checkpoint_index.json, the
release's header census) by the rule that reproduces the parameter count Megatron logged for the three-layer slice
(release layers 0, 1, 20 at EP4: 12,176,311,522): every text tensor decoded to BF16 (FP4 counts two elements per
stored byte), FP32 tensors kept FP32, the routed experts this rank holds, without the frozen indexer, the router's
bias buffers and the Engram hash tables (host).

Host per node during rollout: the two Engram table copies (engine and trainer; IsoExec keeps each in one /dev/shm
segment per node, native in pinned memory: vLLM's offloaded tables and SkyRL's node-sharded trainer rows), Megatron's
pinned copy of every rank's parameter buffer (``offload_to_cpu(move_params=True, move_grads=False)``), the disk
optimizer's pinned staging, and the frozen tensors SkyRL writes to unlinked files (page cache, evictable).
Disk: SkyRL's FP32 Adam files (12 bytes per BF16 element: main, first and second moment; 8 per FP32 element), dense
tensors sharded over DP, expert tensors whole on each rank (expert DP 1).

Excluded: activations, workspaces, the allocator's slack, CUDA contexts, the asleep engine's residue, the loaders.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "isoexec/models/deepseek_v4_1_flash/tests/fixtures"
GIB = 1 << 30
HBM_GIB = 183359 / 1024                        #: one B200, as nvidia-smi reports it (183,359 MiB)
BYTES = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1}
STAGING = 2 * 64 << 20                         #: the disk optimizer's pinned staging per rank (two state files)


# ---------------------------------------------------------------------------------------------------- native


def census(index_path: Path) -> dict:
    """``{name: (dtype, shape)}`` of the release checkpoint, the routed experts expanded."""
    data = json.loads(index_path.read_text())
    out = {k: (d, tuple(s)) for k, (d, s) in data["tensors"].items()}
    for template, item in data["experts"].items():
        out.update({template.format(e=e): (item["dtype"], tuple(item["shape"])) for e in range(item["count"])})
    return out


def numel(shape) -> int:
    n = 1
    for s in shape:
        n *= s
    return n


def native_rank(tensors: dict, ep: int, layers=None) -> Counter:
    """Elements per bucket of one native trainer rank at TP1 / EP ``ep`` (``layers``: only these release layers)."""
    out = Counter()
    for name, (dtype, shape) in tensors.items():
        m = re.match(r"layers\.(\d+)\.", name)
        if not (m or name in ("embed.weight", "head.weight", "norm.weight")):
            continue                                          # vision tower, aligner, MTP, image markers
        if m and layers is not None and int(m.group(1)) not in layers:
            continue
        if name.endswith(".scale") or ".gate.bias" in name:
            continue                                          # decoded into its weight / a router buffer
        n = numel(shape) * (2 if dtype == "I8" else 1)        # FP4: two codes per stored byte
        if ".engram.embed." in name:
            out["engram_table_rows"] += shape[0]
        elif ".indexer." in name:
            out["frozen_bf16"] += n
        elif ".ffn.experts." in name:
            out["routed_all"] += n
        elif dtype == "F32":
            out["fp32"] += n
        else:
            out["dense_bf16"] += n
    out["routed"] = out.pop("routed_all") // ep
    return out


def native_storage(c: Counter, ep: int) -> dict:
    dense, routed, fp32 = c["dense_bf16"], c["routed"], c["fp32"]
    gpu = dict(params=(dense + routed) * 2 + fp32 * 4, main_grads=(dense + routed + fp32) * 4,
               frozen=c["frozen_bf16"] * 2, derived=0)
    adam = (dense * 12 + fp32 * 8) // ep + routed * 12
    return dict(elements=dict(c), gpu=gpu, pinned_params=gpu["params"], frozen_to_file=gpu["frozen"],
                adam_per_rank=adam)


# ---------------------------------------------------------------------------------------------------- IsoExec


def role_of(name: str) -> str:
    return ("routed" if ".ffn.experts." in name else "shared" if ".shared_experts." in name else
            "router" if ".ffn.gate." in name else "engram" if ".engram." in name else
            "indexer" if ".indexer." in name else "compressor" if ".compressor." in name else
            "mhc" if "hc_" in name else "attention" if ".attn." in name else "other")


def isoexec_rank(raw: dict, ep: int, rank: int = 0) -> list:
    """``(name, role, dtype, numel, trainable, expert)`` of every tensor one IsoExec trainer rank holds."""
    import torch

    from isoexec.compiler.realization.tp import shard_parameter_shapes
    from isoexec.compiler.source import ModelSource
    from isoexec.runtimes.megatron._binding import mark_declared_experts
    from isoexec.schema import Axis, Placement

    model = ModelSource("isoexec.models.deepseek_v4_1_flash").build_meta(raw)
    shard_parameter_shapes(model, tp_size=1, side="trainer", etp_size=1)
    group, one = object(), Axis(1, 0, None)
    placement = Placement(tp=Axis(1, 0, group), ep=Axis(ep, rank, group), dp=Axis(ep, rank, group), pp=one, etp=one,
                          cp=one, side="trainer", leaves=8)
    for i, block in enumerate(model.layers()):
        block.apply_placement(placement, site=f"layers.{i}")
    for name in ("decoder.entry", "embed", "norm"):
        model.get_submodule(name).apply_placement(placement, site=name)
    mark_declared_experts(model)
    out = []
    for name, p in model.named_parameters():
        if not p.is_meta:
            raise ValueError(f"{name} escaped meta placement")
        out.append((name, role_of(name), p.dtype, p.numel(), p.requires_grad, not getattr(p, "allreduce", True)))
    for name, b in model.named_buffers():
        if b.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu) and b.dim() == 2 and b.shape[0] > 10**8:
            out.append((name, "engram_table", b.dtype, b.numel(), False, False))
    return out


def isoexec_storage(tensors: list, ep: int) -> dict:
    import torch

    size = lambda dtype: torch.empty((), dtype=dtype).element_size()  # noqa: E731
    gpu, adam, el = Counter(), 0, Counter()
    for name, role, dtype, n, trainable, expert in tensors:
        el[f"{role}.{'trainable' if trainable else 'frozen'}"] += n
        if role == "engram_table":
            el["engram_table_rows"] += n // 256 if dtype == torch.float8_e4m3fn else 0
            continue
        if trainable:
            gpu["params"] += n * size(dtype)
            gpu["main_grads"] += n * 4
            state = 8 if dtype == torch.float32 else 12
            adam += n * state if expert else n * state // ep
            continue
        gpu["frozen"] += n * size(dtype)
        leaf = name.rsplit(".", 1)[-1]
        if role in ("attention", "engram") and dtype == torch.float8_e4m3fn and leaf == "weight":
            gpu["derived"] += n * 2                           # the cached BF16 decode under autograd
        if role in ("routed", "shared") and leaf in ("weight", "scale"):
            gpu["derived"] += n * size(dtype)                 # the packed MegaMoE operands (the same bytes)
    return dict(elements=dict(el), gpu=dict(gpu), pinned_params=gpu["params"], frozen_to_file=gpu["frozen"],
                adam_per_rank=adam)


# ---------------------------------------------------------------------------------------------------- report


def node_host(arm: dict, gpus: int, table_bytes: int) -> dict:
    tables = 2 * table_bytes
    pinned = gpus * (arm["pinned_params"] + STAGING)
    return dict(engram_tables=tables, pinned_params_and_staging=pinned, static_total=tables + pinned,
                frozen_page_cache=gpus * arm["frozen_to_file"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path, nargs="?", default=FIXTURES / "config.json")
    ap.add_argument("--census", type=Path, default=FIXTURES / "checkpoint_index.json")
    ap.add_argument("--deployment", type=Path, action="append",
                    help="a declaration (default: deploy/node4x8_gsm8k_lowbit.json and node3x8_gsm8k_lowbit.json)")
    ap.add_argument("--host-gib", type=float, default=2015.5, help="host RAM per node (MemTotal)")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    from isoexec.models.deepseek_v4_1_flash import config as C
    from isoexec.models.deepseek_v4_1_flash import deployment as D

    raw = json.loads(args.config.read_text())
    raw.setdefault("isoexec_recipe", C.LOWBIT_RECIPE)
    deps = args.deployment or [D.DEPLOY / "node4x8_gsm8k_lowbit.json", D.DEPLOY / "node3x8_gsm8k_lowbit.json"]
    tensors = census(args.census)
    tables = sum(numel(s) * BYTES[d] for k, (d, s) in tensors.items() if ".engram.embed." in k)
    result = dict(hbm_gib=HBM_GIB, host_gib=args.host_gib, engram_table_copy_bytes=tables, shapes={})
    for path in deps:
        dep = D.load(path)
        D.admit(dep, raw)
        ep, gpus = dep.trainer.ep, dep.gpus_per_node
        arms = {"native": native_storage(native_rank(tensors, ep), ep),
                "isoexec": isoexec_storage(isoexec_rank(raw, ep), ep)}
        for arm in arms.values():
            static = sum(arm["gpu"].values())
            arm["gpu_static_gib"] = static / GIB
            arm["gpu_left_gib"] = HBM_GIB - static / GIB
            arm["host"] = node_host(arm, gpus, tables)
            arm["host_static_gib"] = arm["host"]["static_total"] / GIB
            arm["host_left_gib"] = args.host_gib - arm["host_static_gib"]
            arm["adam_per_node_gib"] = gpus * arm["adam_per_rank"] / GIB
        result["shapes"][dep.name] = dict(trainer=vars(dep.trainer), engine=vars(dep.engine), **arms)
    text = json.dumps(result, indent=1, sort_keys=True)
    if args.output:
        args.output.write_text(text + "\n")
    for name, shape in result["shapes"].items():
        for arm in ("native", "isoexec"):
            a = shape[arm]
            g = {k: round(v / GIB, 2) for k, v in a["gpu"].items()}
            cache = a["host"]["frozen_page_cache"] / GIB
            print(f"{name} {arm:7s} GPU {a['gpu_static_gib']:7.2f} GiB {g} left {a['gpu_left_gib']:6.2f}; host "
                  f"{a['host_static_gib']:7.1f} GiB left {a['host_left_gib']:7.1f} (+{cache:.0f} page cache); "
                  f"Adam {a['adam_per_node_gib']:7.1f} GiB per node")


if __name__ == "__main__":
    main()
