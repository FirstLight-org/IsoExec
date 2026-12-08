"""Static training capacity of the DeepSeek-V4.1-Flash low-bit GSM8K comparison, per trainer GPU and per node, for
both arms and each multi-node declaration (CPU only; docs/v41-flash-lowbit-training-capacity.md).

    estimate_v41_flash_lowbit_training_capacity.py [CONFIG] [--deployment DEP ...] [--output capacity.json]

CONFIG is the checkpoint's config.json (default: the release fixture, with the low-bit recipe declared).

IsoExec: the model built on meta tensors with the recipe's holders, placed as the trainer places it (the declaration's
TP shapes from each holder's shard axes, this rank's EP share of the routed experts, BF16 masters beside the frozen
codes), its expert tensors marked as the Megatron binding marks them. Under TP the attention heads split ``wq_b`` and
``attn_sink``, the output groups split ``wo_a`` and ``wo_b``, and the FP32 head splits the vocabulary; every other
tensor (the embedding, the shared expert, the router, ``wq_a``, ``wkv``, the compressor, the indexer, Engram, mHC and
the norms) stays whole on each rank, and the shared expert's rows run at home (each TP rank's 1/TP of the tokens).
Counted per rank: the Megatron buffers of the trainable tensors (parameter + FP32 main gradient) and the frozen codes
and scales. The low-bit trainer keeps no persistent derived copy on the device (``derived`` is 0):
the call that uses them derives the BF16 decodes, the MegaMoE operands and wo_a's FP8 operand (cb77edcf, f54dc3b6),
so they are a transient per-layer set among the activations, which this estimate excludes.

Native: SkyRL's Megatron model is counted from the checkpoint's tensors (tests/fixtures/checkpoint_index.json, the
release's header census) by the rule that reproduces the parameter count Megatron logged for the three-layer slice
(release layers 0, 1, 20 at EP4: 12,176,311,522): every text tensor decoded to BF16 (FP4 counts two elements per
stored byte), FP32 tensors kept FP32, the routed experts this rank holds, without the frozen indexer, the router's
bias buffers and the Engram hash tables (host). Under TP, native shards what megatron-core and the V4.1 TP port
shard (``NATIVE_TP_SHARDED``): ``wq_b`` and ``attn_sink`` by heads, ``wo_a`` by head groups, ``wo_b`` row-parallel, the
shared expert's FC1 column-parallel and FC2 row-parallel, the embedding and the output layer by vocabulary; everything
else (``wq_a``, ``wkv``, the norms, the compressor, the indexer, Engram, mHC and the router) is replicated.

Host per node during rollout: the two Engram table copies (engine and trainer; IsoExec keeps each in one /dev/shm
segment per node, native in pinned memory: vLLM's offloaded tables and SkyRL's node-sharded trainer rows), Megatron's
pinned copy of every rank's parameter buffer (``offload_to_cpu(move_params=True, move_grads=False)``), the disk
optimizer's pinned staging, and the frozen tensors SkyRL writes to unlinked files (page cache, evictable).
Disk: SkyRL's FP32 Adam files (12 bytes per BF16 element: main, first and second moment; 8 per FP32 element), each
rank's dense tensors (its TP shard, or the whole replicated tensor) sharded over DP = ranks / TP, expert tensors whole
on each rank (expert DP 1).

Excluded from the static totals: activations, workspaces, the allocator's slack, CUDA contexts, the asleep engine's
residue, the loaders.

Init point and levers (``init_point``, ``lever_table``): the IsoExec trainer's torch allocator at the request of its
expert DDP grad buffer, simulated from the same census (parameters in module order, the MoE workspaces of the load,
Megatron's DDP buffers built from host-staged parameters; PyTorch's caching-allocator rules), as it is and under each
memory lever (``apply_levers``). At 3x8 TP4 it reproduces the operator's measurement (``MEASURED_3X8``) and gives
each combination's room for activations after init on that GPU.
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
#: Native's TP-sharded tensors (megatron-core: VocabParallelEmbedding, the column-parallel output layer, the shared
#: expert's column / row-parallel FC1 / FC2; the V4.1 TP port: wq_b and attn_sink by heads, wo_a by head groups, wo_b
#: row-parallel). The indexer's own wq_b is replicated (and frozen).
NATIVE_TP_SHARDED = re.compile(r"(embed|head)\.weight|layers\.\d+\.(attn\.(wq_b\.weight|wo_a\.weight|wo_b\.weight|"
                               r"attn_sink)|ffn\.shared_experts\.w[123]\.weight)")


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


def native_rank(tensors: dict, ep: int, layers=None, tp: int = 1) -> Counter:
    """Elements per bucket of one native trainer rank at TP ``tp`` / EP ``ep`` (``layers``: only these release
    layers). ``dense_bf16`` and ``fp32`` are this rank's local elements (a TP shard of ``NATIVE_TP_SHARDED``)."""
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
        if tp > 1 and NATIVE_TP_SHARDED.fullmatch(name):
            if shape[0] % tp and shape[-1] % tp:
                raise ValueError(f"{name} {shape} does not shard over TP {tp}")
            n //= tp
            out["tp_sharded"] += n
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


def native_storage(c: Counter, dp: int) -> dict:
    dense, routed, fp32 = c["dense_bf16"], c["routed"], c["fp32"]
    gpu = dict(params=(dense + routed) * 2 + fp32 * 4, main_grads=(dense + routed + fp32) * 4,
               frozen=c["frozen_bf16"] * 2, derived=0)
    adam = (dense * 12 + fp32 * 8) // dp + routed * 12
    return dict(elements=dict(c), gpu=gpu, pinned_params=gpu["params"], frozen_to_file=gpu["frozen"],
                adam_per_rank=adam)


# ---------------------------------------------------------------------------------------------------- IsoExec


def role_of(name: str) -> str:
    return ("routed" if ".ffn.experts." in name else "shared" if ".shared_experts." in name else
            "router" if ".ffn.gate." in name else "engram" if ".engram." in name else
            "indexer" if ".indexer." in name else "compressor" if ".compressor." in name else
            "mhc" if "hc_" in name else "attention" if ".attn." in name else "other")


def isoexec_rank(raw: dict, ep: int, rank: int = 0, tp: int = 1, dp: int | None = None) -> list:
    """``(name, role, dtype, numel, trainable, expert)`` of every tensor one IsoExec trainer rank holds at TP ``tp`` /
    EP ``ep`` / DP ``dp`` (default EP / TP: EP over every GPU, Megatron's grid), in the measured layout
    (``MEASURED_3X8``): the token embedding whole on every rank, as it was then; its vocabulary shard (the current
    trainer) is the ``vocab_embed`` lever."""
    from unittest import mock

    import torch

    from isoexec.compiler.realization.tp import shard_parameter_shapes
    from isoexec.compiler.source import ModelSource
    from isoexec.runtimes.megatron._binding import mark_declared_experts
    from isoexec.schema import Axis, Placement

    model = ModelSource("isoexec.models.deepseek_v4_1_flash").build_meta(raw)
    shard_parameter_shapes(model, tp_size=tp, side="trainer", etp_size=1)
    group, one = object(), Axis(1, 0, None)
    placement = Placement(tp=Axis(tp, rank % tp, group), ep=Axis(ep, rank % ep, group),
                          dp=Axis(dp or ep // tp, rank // tp, group), pp=one, etp=one, cp=one, side="trainer", leaves=8)
    # a meta placement: no TP reducer workspace is prepared (it would need a live group and a device)
    with mock.patch.object(torch.cuda, "is_available", lambda: False):
        for i, block in enumerate(model.layers()):
            block.apply_placement(placement, site=f"layers.{i}")
        for name in ("decoder.entry", "embed", "norm"):
            model.get_submodule(name).apply_placement(placement, site=name)
    mark_declared_experts(model)
    out = []
    for name, p in model.named_parameters():
        if not p.is_meta:
            raise ValueError(f"{name} escaped meta placement")
        n = model.cfg.vocab_size * model.cfg.hidden_size if name == "embed.weight" else p.numel()
        out.append((name, role_of(name), p.dtype, n, p.requires_grad, not getattr(p, "allreduce", True)))
    for name, b in model.named_buffers():
        if b.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu) and b.dim() == 2 and b.shape[0] > 10**8:
            out.append((name, "engram_table", b.dtype, b.numel(), False, False))
    return out


def isoexec_storage(tensors: list, dp: int) -> dict:
    import torch

    size = lambda dtype: torch.empty((), dtype=dtype).element_size()  # noqa: E731
    gpu, adam, el = Counter(), 0, Counter()
    for _, role, dtype, n, trainable, expert in tensors:
        el[f"{role}.{'trainable' if trainable else 'frozen'}"] += n
        if role == "engram_table":
            el["engram_table_rows"] += n // 256 if dtype == torch.float8_e4m3fn else 0
            continue
        if trainable:
            gpu["params"] += n * size(dtype)
            gpu["main_grads"] += n * 4
            state = 8 if dtype == torch.float32 else 12
            adam += n * state if expert else n * state // dp
            continue
        gpu["frozen"] += n * size(dtype)
    return dict(elements=dict(el), gpu=dict(gpu, derived=0), pinned_params=gpu["params"], frozen_to_file=gpu["frozen"],
                adam_per_rank=adam)


# ---------------------------------------------------------------------------------------------------- init point

#: The 3x8 operator's measurement at TP4/DP6/EP24 (IsoExec e3695f2e, SkyRL 6d23a242; PR #16), GiB per GPU, at the
#: allocation of the expert DDP grad buffer (the host-staged DDP patch on): the trainer process held 80.8 (75.35
#: allocated by torch, 3.25 reserved but free, the rest outside torch's allocator: context, NCCL, symmetric memory),
#: the level-2-asleep engine on the same GPU 7.35, and 89.3 to 89.5 were free for a buffer of 89.94.
MEASURED_3X8 = dict(trainer_process=80.8, trainer_allocated=75.35, trainer_reserved_free=3.25, engine_asleep=7.35,
                    free=89.4, expert_grad_buffer=89.94)


def megamoe_workspace_bytes(ranks: int, experts: int, rows: int, topk: int, hidden: int, inter: int, *,
                            num_shared: int, with_sf: bool = True, num_sms: int = 148) -> int:
    """Bytes of one MegaMoE buffer (DeepGEMM ``get_symm_buffer_size_for_mega_moe``, ``layout/mega_moe.cuh``
    ``MegaMoEBuffer``, ``scheduler/mega_moe.cuh`` ring bound), ported line for line; B200 has 148 SMs. At EP = 1 the
    buffer is a plain ``torch.empty`` (torch's allocator), at EP > 1 symmetric memory."""
    cdiv = lambda a, b: -(-a // b)  # noqa: E731
    align = lambda a, b: cdiv(a, b) * b  # noqa: E731
    cand, lcm_m, max_m, min_m = (8, 16, 32, 64, 96, 128, 192, 240), 1920, 240, 8
    rows = align(rows, lcm_m)
    per_rank = experts // ranks
    routed = rows * ranks * min(topk, per_rank)
    clusters, n_l1, n_l2 = num_sms // 2, inter * 2 // 256, hidden // 256

    def live_blocks(m_blocks):
        first = cdiv(cdiv(clusters, n_l2) * n_l1, clusters)
        interleave = cdiv(n_l1 + (m_blocks - 1) * max(n_l1 - n_l2, 0), clusters) + 1
        waves = min(max(first, interleave), cdiv(m_blocks * n_l1, clusters))
        after = cdiv(min(waves * clusters, m_blocks * n_l1), n_l1)
        growth = cdiv(m_blocks * (n_l2 - n_l1), n_l2) if n_l2 > n_l1 else 0
        return min(m_blocks, after + growth + cdiv(clusters, min(n_l1, n_l2)))

    ring = align(max(live_blocks(cdiv(routed, m) + per_rank) * m for m in cand), lcm_m)
    sf_ring = max((ring // m) * align(m, 128) for m in cand) if with_sf else 0
    pool = align(rows * ranks * min(topk, per_rank) + per_rank * (max_m - 1), lcm_m)
    # MegaMoESignals: 1,408 B of counters and per-rank grid indices, the per-expert counts, the 20 MiB ring signals
    signals = align(1408 + 2 * 2048 * 8 + 512 * 8 + 20 * (1 << 20) + 4 * (1 << 15), 128)
    nbytes = align(signals + experts * rows * 4 + pool * 12, 16)
    elem = 1 if with_sf else 2
    shared_sf = cdiv(rows, min_m) * 128 if with_sf else 0
    sh_inter = inter * num_shared
    nbytes += rows * hidden * elem + (rows * hidden // 32 if with_sf else 0) + rows * topk * 12      # input
    if num_shared:
        nbytes += shared_sf * hidden // 32 * with_sf + rows * sh_inter * elem + shared_sf * sh_inter // 32 * with_sf
    nbytes += ring * hidden * elem + sf_ring * hidden // 32 * with_sf + ring * 4                     # L1 ring
    nbytes += ring * inter * elem + sf_ring * inter // 32 * with_sf                                   # L2 ring
    nbytes += (topk + (1 if num_shared else 0)) * rows * hidden * 2                                   # combine
    return nbytes


def trainer_workspaces(cfg: dict, tp: int, ep: int, gpus_per_node: int, *, home_rows: int | None = None) -> dict:
    """Bytes of the persistent MoE workspaces the low-bit trainer prepares at the load
    (``V41Layer.prepare_trainer_execution``), by torch's allocator: EP = 1 the single-rank FP8 x FP4 MegaMoE buffer;
    an EP group across hosts the fixed-order exchange's two EP = 1 buffers (``ep_lowbit.workspaces``: routed experts
    at k = 1, and the shared expert's, each over the rank's local experts), ``mega.MAX_ROWS_PER_RANK`` rows. A
    one-host EP group (symmetric memory, outside torch's allocator) is not counted. ``home_rows``: size the shared
    expert's buffer for the trainer's largest home slice instead (its calls run on home rows only)."""
    H, I, E = cfg["hidden_size"], cfg["moe_intermediate_size"], cfg["n_routed_experts"]
    rows = 8192                                    # mega.MAX_ROWS_PER_RANK
    if ep == 1:
        return {"mega_lowbit": megamoe_workspace_bytes(1, E, rows, cfg["num_experts_per_tok"], H, I, num_shared=1)}
    if ep <= gpus_per_node:
        return {}
    local = E // ep
    return {"fixed_order_routed": megamoe_workspace_bytes(1, local, rows, 1, H, I, num_shared=0),
            "fixed_order_shared": megamoe_workspace_bytes(1, local, home_rows or rows, 1, H, I, num_shared=1)}


def engine_dispatch_workspace(cfg: dict, dep, *, capped: bool) -> int:
    """Bytes of an engine's low-bit MegaMoE dispatch workspace on this GPU (one-host EP > 1: symmetric memory, which
    level-2 sleep keeps): ``mega.MAX_ROWS_PER_RANK`` rows per rank, or (``capped``: R1,
    ``V41Layer.engine_rows_per_rank``) the widest call's, ``ceil(max(max_num_batched_tokens, max_num_seqs) / ep)``
    under replicated rows (TP = EP)."""
    e = dep.engine
    if e.ep <= 1 or e.ep > dep.gpus_per_node:
        return 0
    rows = 8192
    if capped:
        cap = max(dep.max_num_batched_tokens, dep.max_num_seqs)
        rows = -(-cap // e.ep) if e.tp == e.ep else cap
    return megamoe_workspace_bytes(e.ep, cfg["n_routed_experts"], rows, cfg["num_experts_per_tok"],
                                   cfg["hidden_size"], cfg["moe_intermediate_size"], num_shared=1)


class CachingAllocator:
    """PyTorch's CUDA caching allocator (native segments, the default configuration) reduced to its placement rules:
    sizes rounded to 512 B; requests up to 1 MiB from 2 MiB small-pool segments, up to 10 MiB from 20 MiB segments,
    larger ones from their own segment rounded to 2 MiB; best fit (smallest free block, then lowest address) within
    the pool; a block is split when the rest is at least 512 B (small pool) or more than 1 MiB (large pool); a freed
    block merges with free neighbours; ``empty_cache`` releases only segments that are wholly free."""

    def __init__(self):
        self.segments: list[list[list]] = []            # per segment: blocks [start, size, live]; None = released
        self.pools: list[bool] = []                     # per segment: small pool
        self.live: dict = {}                            # key -> (segment, start)

    @staticmethod
    def _round(n: int) -> int:
        return max(512, -(-n // 512) * 512)

    def alloc(self, key, nbytes: int) -> None:
        if nbytes == 0:
            return
        size = self._round(nbytes)
        small = size <= 1 << 20
        best = None
        for s, blocks in enumerate(self.segments):
            if blocks is None or self.pools[s] != small:
                continue
            for b in blocks:
                if not b[2] and b[1] >= size and (best is None or (b[1], s, b[0]) < (best[1][1], best[0], best[1][0])):
                    best = (s, b)
        if best is None:
            seg = 2 << 20 if small else 20 << 20 if size < 10 << 20 else -(-size // (2 << 20)) * (2 << 20)
            self.segments.append([[0, seg, False]])
            self.pools.append(small)
            best = (len(self.segments) - 1, self.segments[-1][0])
        s, b = best
        rest = b[1] - size
        if rest >= 512 if small else rest > 1 << 20:
            blocks = self.segments[s]
            blocks.insert(blocks.index(b) + 1, [b[0] + size, rest, False])
            b[1] = size
        b[2] = True
        self.live[key] = (s, b[0])

    def free(self, key) -> None:
        if key not in self.live:
            return
        s, start = self.live.pop(key)
        blocks = self.segments[s]
        i = next(i for i, b in enumerate(blocks) if b[0] == start)
        blocks[i][2] = False
        if i + 1 < len(blocks) and not blocks[i + 1][2]:
            blocks[i][1] += blocks.pop(i + 1)[1]
        if i > 0 and not blocks[i - 1][2]:
            blocks[i - 1][1] += blocks.pop(i)[1]

    def empty_cache(self) -> None:
        for s, blocks in enumerate(self.segments):
            if blocks is not None and len(blocks) == 1 and not blocks[0][2]:
                self.segments[s] = None

    def stats(self) -> dict:
        segs = [b for b in self.segments if b is not None]
        reserved = sum(sum(x[1] for x in blocks) for blocks in segs)
        allocated = sum(x[1] for blocks in segs for x in blocks if x[2])
        return dict(allocated=allocated, reserved=reserved, reserved_free=reserved - allocated)


def ddp_numel(tensors: list) -> int:
    """Elements of a Megatron DDP buffer over ``tensors`` (each parameter starts on a 64-element boundary)."""
    out = 0
    for _, _, _, n, _, _ in tensors:
        out = -(-out // 64) * 64 + n
    return out


def init_point(tensors: list, workspaces: dict) -> dict:
    """The trainer's torch allocator at the allocation of its expert grad buffer: every parameter allocated in
    module order (``storage.allocate_tensors``), the MoE workspaces after the load, then Megatron's DDP buffers built
    from host-staged parameters (SkyRL ``patch_ddp_host_staged_params``), dense then expert, one buffer at a time:
    its parameters staged out, ``empty_cache``, ``param_data`` and ``grad_data`` (FP32) allocated, the parameters
    copied into ``param_data``. Returns bytes: allocated and reserved-but-free when the expert ``grad_data`` is
    requested, and that request. Load temporaries are assumed released by the staging's ``empty_cache``."""
    import torch

    size = lambda dtype: torch.empty((), dtype=dtype).element_size()  # noqa: E731
    a = CachingAllocator()
    for name, role, dtype, n, _, _ in tensors:
        if role != "engram_table":                                # host-resident (a device mapping)
            a.alloc(name, n * size(dtype))
    for key, nbytes in workspaces.items():
        a.alloc(key, nbytes)
    buffers: dict = {}
    for t in tensors:
        if t[4]:
            buffers.setdefault((t[5], t[2]), []).append(t)       # (expert, dtype): Megatron's BufferKey
    point = None
    for (expert, dtype), members in sorted(buffers.items(), key=lambda kv: kv[0][0]):
        for t in members:
            a.free(t[0])
        a.empty_cache()
        numel = ddp_numel(members)
        a.alloc(("param_data", expert, str(dtype)), numel * size(dtype))
        if expert and point is None:
            point = dict(a.stats(), grad_request=numel * 4)
        a.alloc(("grad_data", expert, str(dtype)), numel * 4)
    return dict(point or a.stats(), workspaces=sum(workspaces.values()))


# ---------------------------------------------------------------------------------------------------- levers


def _master_codes(tensors: list) -> set:
    """Names of the FP8 / FP4 codes whose projection holds a BF16 master (the trained ones)."""
    masters = {name[: -len(".master")] for name, *_ in tensors if name.endswith(".master")}
    return {f"{p}.weight" for p in masters}


def apply_levers(tensors: list, levers: tuple, tp: int) -> list:
    """The trainer's tensors with ``levers`` applied (the same 6-tuples as ``isoexec_rank``):

    * ``vocab_embed``: the embedding split by vocabulary over TP, as the head is (masters and gradients 1/TP);
    * ``shared_tp``: the shared expert's master and codes held 1/TP per TP rank (gathered on use), its FP32
      gradient a 1/TP shard;
    * ``derived_codes``: no resident FP8 / FP4 codes for a projection with a master: the codes are derived on use
      from the master and the resident scale (scales stay; the frozen indexer keeps its codes);
    * ``derived_fp4``: the same for the routed experts' FP4 codes only (``training.DERIVED_STORAGES``, the first
      piece)."""
    import torch

    codes = _master_codes(tensors) if "derived_codes" in levers else set()
    if "derived_fp4" in levers:
        codes |= {n for n, _, dtype, *_ in tensors if dtype == torch.int8} & _master_codes(tensors)
    out = []
    for name, role, dtype, n, trainable, expert in tensors:
        if name in codes:
            continue
        if "vocab_embed" in levers and name == "embed.weight":
            n //= tp
        if "shared_tp" in levers and role == "shared" and name.endswith((".weight", ".master")):
            n //= tp
        out.append((name, role, dtype, n, trainable, expert))
    return out


#: The tensor levers, in the order the table applies them, and the workspace levers (``trim_shared_workspace``: the
#: shared expert's fixed-order buffer sized for the trainer's home slice; ``engine_cap``: the colocated engine's
#: dispatch workspace sized for its widest call, ``engine_dispatch_workspace``, memory the trainer's GPU gets back).
LEVERS = ("vocab_embed", "shared_tp", "derived_codes", "derived_fp4")
#: The first pin: the routed experts' derived codes, the vocabulary-parallel embedding and both workspace caps.
FIRST_PIN = ("vocab_embed", "derived_fp4", "trim_shared_workspace", "engine_cap")
COMBOS = ((), ("vocab_embed",), ("shared_tp",), ("derived_fp4",), ("derived_codes",), ("trim_shared_workspace",),
          ("engine_cap",), ("vocab_embed", "shared_tp"), ("vocab_embed", "derived_fp4", "trim_shared_workspace"),
          FIRST_PIN, ("vocab_embed", "derived_codes"), ("vocab_embed", "shared_tp", "derived_codes"),
          ("vocab_embed", "shared_tp", "derived_codes", "trim_shared_workspace"),
          ("vocab_embed", "derived_codes", "trim_shared_workspace", "engine_cap"))


def lever_table(raw: dict, dep, tensors: list, measured: dict | None = None) -> dict:
    """Static bytes and the init point (``init_point``) of the trainer as it is and under each combination of levers
    in ``COMBOS``. With ``measured`` (``MEASURED_3X8``, the declaration it was taken at): the allocator's budget on
    that GPU (the trainer's process plus the free memory, less what the process holds outside torch's allocator), the
    reserve the simulation does not explain (measured minus simulated, as is), and per combination the room left
    after the expert grad buffer for activations and per-step transients (budget - allocated - grad buffer -
    simulated reserve - the unexplained reserve)."""
    tp, ep, dp = dep.trainer.tp, dep.trainer.ep, dep.trainer.dp
    cfg = raw.get("text_config", raw)
    home = -(-dep.trainer_max_tokens // tp) if dep.trainer_max_tokens else None
    rows = []
    for combo in COMBOS:
        ws = trainer_workspaces(cfg, tp, ep, dep.gpus_per_node,
                                home_rows=home if "trim_shared_workspace" in combo else None)
        held = apply_levers(tensors, combo, tp)
        storage = isoexec_storage(held, dp)
        engine = engine_dispatch_workspace(cfg, dep, capped="engine_cap" in combo)
        rows.append(dict(levers=list(combo), gpu=storage["gpu"], static=sum(storage["gpu"].values()),
                         workspaces=ws, init=init_point(held, ws), engine_workspace=engine,
                         engine_freed=engine_dispatch_workspace(cfg, dep, capped=False) - engine))
    out = dict(rows=rows)
    if measured:
        G = GIB
        outside = measured["trainer_process"] - measured["trainer_allocated"] - measured["trainer_reserved_free"]
        budget = (measured["trainer_process"] + measured["free"] - outside) * G
        unexplained = measured["trainer_reserved_free"] * G - rows[0]["init"]["reserved_free"]
        for r in rows:
            i = r["init"]
            r["activation_room"] = (budget + r["engine_freed"] - i["allocated"] - i["grad_request"] - i["reserved_free"]
                                    - unexplained)
        out.update(budget=budget, outside_allocator=outside * G, unexplained_reserve=unexplained, measured=measured)
    return out


# ---------------------------------------------------------------------------------------------------- step 1

#: Usable device memory per GPU at 3x8 as the operator measured it (``MEASURED_3X8``: the trainer process, the
#: asleep engine and the free memory): 177.55 GiB. The room after init is this less the asleep engine (R1: less its
#: capped dispatch workspace), the trainer's 2.2 GiB outside torch at init and its allocator at init.
USABLE_3X8_GIB = MEASURED_3X8["trainer_process"] + MEASURED_3X8["engine_asleep"] + MEASURED_3X8["free"]
#: The trainer's fwd-bwd peak above its static at the reduced declaration (L6's projection: 1,040 rows with 1.5x
#: routing imbalance, one MLP chunk, SP4, no recompute) and the disk optimizer's chunk on the device (2.24 GiB).
DYNAMIC_3X8_GIB, DISK_CHUNK_GIB = 11.9, 2.24
#: One NCCL communicator's device memory with its algorithms connected (B200, NCCL 2.30.7, SkyRL's
#: ``NCCL_CUMEM_ENABLE=0``): 0.50 GiB, measured by the slice's warm-up (``integrations/skyrl/nccl.warm_communicators``,
#: TP4 / EP4, 2026-12-07: every 1-rank communicator 0.500-0.502; a 4-rank one connected later added nothing).
NCCL_COMM_GIB = 0.50
#: NVLS buffers of a communicator with more than two of its GPUs on a node, NVLS on: 0.64 GiB measured at 4 GPUs per
#: node (the slice's 4-rank world and intra_dist_opt took 1.11-1.14 GiB each with the floor; NCCL logged a 192 MiB
#: unicast and a 512 MiB multicast mapping per communicator); 1.0 at 8 per node is an estimate (twice the heads).
NCCL_NVLS_GIB = {4: 0.64, 8: 1.0}
#: The trainer process's device memory outside torch's allocator after the slice's second step, less its CUDA context
#: at start (TP4 / EP4, NCCL_CUMEM_ENABLE=0, GiB): the pin (8 communicators, NVLS on) 10.36; the FP8 piece with the
#: world communicator shared and NVLS off (5 communicators) 6.65. Beside NCCL it holds the TP reducers' symmetric
#: memory, cuBLAS / TE workspaces and loaded kernels, which the operator's init point (2.2 GiB outside torch,
#: context 0.63 included) may not have had yet.
SLICE_OUTSIDE_TORCH_GIB = {"pin": 10.36, "n1_n2": 6.65}
CUDA_CONTEXT_GIB = 0.63


def nvls_gib(per_node: int) -> float:
    return NCCL_NVLS_GIB[4] if per_node <= 4 else NCCL_NVLS_GIB[8]


def nccl_groups(dep) -> list[dict]:
    """The NCCL communicators the IsoExec trainer's step uses at ``dep`` (``integrations/skyrl/nccl.GROUP_USES``):
    ranks, GPUs of this rank's group on one node (NVLS needs more than two), and whether its ranks are the world's
    in the world's order (``nccl.share_world``: ep, tp_dp_cp and intra_dist_opt then take the world group)."""
    tp, dp, ep, gpus = dep.trainer.tp, dep.trainer.dp, dep.trainer.ep, dep.gpus_per_node
    world = tp * dp
    on_node = lambda ranks, stride=1: max(1, min(ranks, gpus // stride))  # noqa: E731
    rows = [("world", world, on_node(world)), ("tp", tp, on_node(tp)), ("ep", ep, on_node(ep)),
            ("tp_dp_cp", world, on_node(world)), ("dp_cp", dp, on_node(dp, tp)), ("dp", dp, on_node(dp, tp)),
            ("expt_dp", world // ep, 1), ("intra_dist_opt", world, on_node(world))]
    return [dict(name=n, ranks=r, per_node=g, nvls=g > 2, world=r == world) for n, r, g in rows]


def nccl_after_init(dep, *, nvls: bool, share_world: bool) -> dict:
    """NCCL device memory the trainer adds after the operator's init point: every communicator of ``nccl_groups``
    but the world's floor (SkyRL's init barrier created it, inside the measured 2.2 GiB outside torch), each
    ``NCCL_COMM_GIB`` plus ``nvls_gib`` where NVLS is on and eligible; under ``share_world`` the groups of the
    world's ranks are the world's communicator."""
    rows = []
    for g in nccl_groups(dep):
        merged = share_world and g["world"] and g["name"] in ("ep", "tp_dp_cp", "intra_dist_opt")
        gib = 0.0 if merged else NCCL_COMM_GIB + (nvls_gib(g["per_node"]) if nvls and g["nvls"] else 0.0)
        live = g["name"] == "world"          # its floor is in the init point; NVLS connects at the first large call
        rows.append(dict(g, merged=merged, gib=gib, after_init=gib - NCCL_COMM_GIB if live else gib))
    return dict(groups=rows, after_init_gib=sum(r["after_init"] for r in rows),
                communicators=sum(not r["merged"] for r in rows))


def step_one(levers: dict, dep) -> dict:
    """The 3x8 trainer's step-1 margin per lever row (GiB): room after init less the fwd-bwd dynamic and the NCCL
    memory added after init; ``with_chunk``: the disk chunk on the device at the same time."""
    out = {}
    arms = {"pin": (tuple(FIRST_PIN), dict(nvls=True, share_world=False)),
            "pin_n1_n2": (tuple(FIRST_PIN), dict(nvls=False, share_world=True)),
            "fp8": (("vocab_embed", "derived_codes", "trim_shared_workspace", "engine_cap"),
                    dict(nvls=True, share_world=False)),
            "fp8_n1_n2": (("vocab_embed", "derived_codes", "trim_shared_workspace", "engine_cap"),
                          dict(nvls=False, share_world=True))}
    for name, (combo, nccl) in arms.items():
        row = next(r for r in levers["rows"] if tuple(r["levers"]) == combo)
        n = nccl_after_init(dep, **nccl)
        room = row["activation_room"] / GIB
        margin = room - DYNAMIC_3X8_GIB - n["after_init_gib"]
        # calibrated on the slice: all of its outside-torch growth past the operator's init point
        outside = (SLICE_OUTSIDE_TORCH_GIB["n1_n2" if nccl["share_world"] else "pin"] + CUDA_CONTEXT_GIB
                   - (MEASURED_3X8["trainer_process"] - MEASURED_3X8["trainer_allocated"]
                      - MEASURED_3X8["trainer_reserved_free"]))
        calibrated = room - DYNAMIC_3X8_GIB - max(outside, n["after_init_gib"])
        out[name] = dict(levers=list(combo), **nccl, usable=USABLE_3X8_GIB, room_after_init=room,
                         nccl_after_init=n["after_init_gib"], outside_after_init_slice=outside,
                         communicators=n["communicators"], margin=margin, margin_with_chunk=margin - DISK_CHUNK_GIB,
                         margin_slice=calibrated, margin_slice_with_chunk=calibrated - DISK_CHUNK_GIB)
    return out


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
        tp, ep, dp, gpus = dep.trainer.tp, dep.trainer.ep, dep.trainer.dp, dep.gpus_per_node
        held = isoexec_rank(raw, ep, tp=tp, dp=dp)
        arms = {"native": native_storage(native_rank(tensors, ep, tp=tp), dp), "isoexec": isoexec_storage(held, dp)}
        for arm in arms.values():
            static = sum(arm["gpu"].values())
            arm["gpu_static_gib"] = static / GIB
            arm["gpu_left_gib"] = HBM_GIB - static / GIB
            arm["host"] = node_host(arm, gpus, tables)
            arm["host_static_gib"] = arm["host"]["static_total"] / GIB
            arm["host_left_gib"] = args.host_gib - arm["host_static_gib"]
            arm["adam_per_node_gib"] = gpus * arm["adam_per_rank"] / GIB
        measured = MEASURED_3X8 if (dep.nodes, tp, ep) == (3, 4, 24) else None
        levers = lever_table(raw, dep, held, measured)
        result["shapes"][dep.name] = dict(trainer=vars(dep.trainer), engine=vars(dep.engine), **arms, levers=levers)
        if measured:
            result["shapes"][dep.name]["nccl_groups"] = nccl_groups(dep)
            result["shapes"][dep.name]["step_one"] = step_one(levers, dep)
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
        for r in shape["levers"]["rows"]:
            room = f", room after init {r['activation_room'] / GIB:6.2f}" if "activation_room" in r else ""
            freed = f", engine frees {r['engine_freed'] / GIB:4.2f}" if r["engine_freed"] else ""
            print(f"  isoexec {'+'.join(r['levers']) or 'as is':69s} static {r['static'] / GIB:7.2f} GiB; init: "
                  f"allocated {r['init']['allocated'] / GIB:6.2f}, reserved free {r['init']['reserved_free'] / GIB:5.2f},"
                  f" grad buffer {r['init']['grad_request'] / GIB:6.2f}{freed}{room}")
        if "step_one" in shape:
            print(f"  step 1 at {USABLE_3X8_GIB:.2f} GiB usable per GPU (trainer process + asleep engine + free, "
                  "measured); NCCL communicators (IsoExec trainer): " + ", ".join(
                f"{g['name']}[{g['ranks']}, {g['per_node']}/node{', NVLS' if g['nvls'] else ''}]"
                for g in shape["nccl_groups"]))
            for name, st in shape["step_one"].items():
                print(f"  step 1 {name:10s} room after init {st['room_after_init']:6.2f} - dynamic {DYNAMIC_3X8_GIB:.2f}"
                      f" - NCCL after init {st['nccl_after_init']:5.2f} ({st['communicators']} communicators) = "
                      f"margin {st['margin']:6.2f} GiB ({st['margin_with_chunk']:6.2f} with the disk chunk); slice-"
                      f"calibrated outside torch {st['outside_after_init_slice']:5.2f}: {st['margin_slice']:6.2f} "
                      f"({st['margin_slice_with_chunk']:6.2f})")


if __name__ == "__main__":
    main()
