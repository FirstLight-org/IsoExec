"""Non-executable parameter holders of the V4.1 components.

Holders have no ``forward``: an opaque capture component may not contain executable children. They keep
the checkpoint's module layout (``attn.wq_a.weight``, ``ffn.experts.{e}.w1.weight``...), which is also the
attribute layout the SM100 V4.1 kernels read. The BF16-actor recipe holds every FP8/FP4 projection as its decoded
BF16 master (``storage = "bf16"``); the low-bit recipe (``lowbit=True``) holds the release's codes and UE8M0 scales as
stored (``storage = "fp8"``: E4M3 ``weight`` with 32 x 32 block ``scale``; ``"fp4"``: packed E2M1 ``weight`` with
1 x 32 ``scale``) and the checkpoint's BF16 tensors as they are. The Engram tables keep their FP8 rows and UE8M0
scales as checkpoint buffers.

Each holder declares its tensors' shard axes. Under TP, attention heads split ``wq_b`` rows and
``attn_sink``, output groups split ``wo_a`` rows and ``wo_b`` columns; the other attention tensors are
replicated and receive per-rank partial gradients (``sum_over_tp``). Everything else is replicated;
routed experts are held whole and narrowed by expert id under EP.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import nn

from isoexec.schema import ShardAxis, TensorPlanMetadata, col, replicated, row


def _p(shape, dtype, device):
    return nn.Parameter(torch.empty(shape, dtype=dtype, device=device), requires_grad=False)


class Holder(nn.Module):
    """Parameters with declared shard axes and no execution of their own."""

    AXES: Mapping[str, ShardAxis] = {}

    def tensor_axes(self) -> Mapping[str, ShardAxis]:
        return {name: self.AXES.get(name, replicated()) for name, p in self._parameters.items() if p is not None}

    def tensor_plan_metadata(self) -> Mapping[str, TensorPlanMetadata]:
        return {name: TensorPlanMetadata() for name in self.tensor_axes()}


#: Projection storages: the BF16 master, or the release's encoding as stored (low-bit recipe).
STORAGES = ("bf16", "fp8", "fp4")


class Proj(Holder):
    """One projection of ``out_features x in_features`` (``N x K``). ``storage``: ``"bf16"`` = ``weight [N, K]`` BF16
    (the decoded master of an FP8/FP4 checkpoint tensor, or BF16 as stored); ``"fp8"`` = the release's E4M3 ``weight
    [N, K]`` and UE8M0 ``scale [N / 32, K / 32]`` (32 x 32 blocks); ``"fp4"`` = the release's packed E2M1 ``weight
    [N, K / 2]`` (int8, low nibble = even k) and UE8M0 ``scale [N, K / 32]`` (1 x 32 blocks). Codes and scales shard
    on the same axis (whole 32-blocks per rank)."""

    def __init__(self, n: int, k: int, axis: ShardAxis | None = None, *, device="meta",
                 expert_id: int | None = None, num_experts: int | None = None, storage: str = "bf16") -> None:
        super().__init__()
        if storage not in STORAGES:
            raise ValueError(f"projection storage must be one of {STORAGES}, got {storage!r}")
        self.out_features, self.in_features, self.storage = n, k, storage
        if storage == "bf16":
            self.weight = _p((n, k), torch.bfloat16, device)
        elif storage == "fp8":
            self.weight = _p((n, k), torch.float8_e4m3fn, device)
            self.scale = _p((math.ceil(n / 32), math.ceil(k / 32)), torch.float8_e8m0fnu, device)
        else:
            if k % 32:
                raise ValueError("FP4 projections hold whole 32-element blocks along K")
            self.weight = _p((n, k // 2), torch.int8, device)
            self.scale = _p((n, k // 32), torch.float8_e8m0fnu, device)
        self._axis = axis
        self.expert_id, self.num_experts = expert_id, num_experts

    #: Parameters the trainer holds and the weight stream does not send (``master``, once added).
    trainer_only_roles: tuple = ()

    def add_master(self) -> None:
        """Trainer, low-bit recipe: a BF16 ``master [N, K]`` beside the release's codes, this rank's shard on the
        codes' axis (added at placement, before allocation). After the load it holds the exact decode of the codes
        (``training.derive_masters``); the straight-through backward writes its gradient (dgrad at the decoded
        codes), the optimizer moves it, and the requantization re-encodes it into ``weight`` / ``scale`` after each
        step (``quant/deepseek_v41_native.requant``). The engine holds none, so the stream skips it."""
        if self.storage == "bf16":
            raise ValueError("a BF16 projection is its own master")
        n, k = self.weight.shape[0], self.weight.shape[1] * (2 if self.storage == "fp4" else 1)
        self.master = _p((n, k), torch.bfloat16, self.weight.device)
        self.trainer_only_roles = ("master",)

    def decoded(self) -> torch.Tensor:
        """The exact BF16 values of the held codes (``core/checkpoint_quant.decode_checkpoint_weight``: every value
        is representable in BF16)."""
        from isoexec.core.checkpoint_quant import decode_checkpoint_weight
        storage = {"fp8": "deepseek_fp8", "fp4": "deepseek_fp4"}[self.storage]
        return decode_checkpoint_weight(self.weight, self.scale, storage).to(torch.bfloat16)

    # ------------------------------------------------------------------ trainer: codes derived on use
    #: Set by ``release_codes``: the codes are not resident; ``codes`` / ``values`` derive them.
    derives_codes = False

    @torch.no_grad()
    def release_codes(self) -> None:
        """Trainer, low-bit recipe, after ``training.derive_masters`` filled the master: free the loaded codes. From
        here on the codes are derived on use from the master and the resident scale (``codes``;
        ``quant/deepseek_v41_native/derive.py``), never held: the release's bytes under the release sign rule until
        the requantizer first writes this operand, native's export after. Refuses (``LOWBIT_CODES_NOT_DERIVED``) a
        tensor whose derivation differs from the bytes it loaded. ``weight`` stays a Parameter, empty (the stream
        ships ``codes``: ``_isoexec_derived``)."""
        from isoexec.ops.quant.deepseek_v41_native.derive import derive_codes
        if self._parameters.get("master") is None or self.derives_codes:
            raise RuntimeError("release_codes: a trainer projection with a master, once")
        loaded = self.weight.detach()
        got = derive_codes([self.master], [self.scale], self.storage, native=False)[0]
        differ = int((got.view(torch.uint8) != loaded.view(torch.uint8)).sum())
        if differ:
            raise ValueError(f"LOWBIT_CODES_NOT_DERIVED: {differ} code bytes of a {tuple(loaded.shape)} {self.storage} "
                             "projection are not derived from the decode of its codes at its scales")
        self.code_shape = tuple(loaded.shape)
        self.weight.data = torch.empty((0,), dtype=loaded.dtype, device=loaded.device)
        self.weight._isoexec_derived = _DerivedCodes(self)
        self.derives_codes = True

    def _native(self) -> bool:
        op = self.__dict__.get("requant_operand")
        return bool(op is not None and op.native)

    def derived(self):
        """The operand as a consumer reads it now (``derive.Derived``: master, scale, sign rule): a forward's read,
        whose backward re-derives ``W_deq`` from it."""
        from isoexec.ops.quant.deepseek_v41_native.derive import Derived
        return Derived.of(self.storage, self.master, self.scale, self._native())

    def codes(self) -> torch.Tensor:
        """The codes (``weight``'s layout and dtype): held, or derived now (a new tensor, kept by no one)."""
        if not self.derives_codes:
            return self.weight
        return self.derived().codes().view(self.weight.dtype)

    def values(self) -> torch.Tensor:
        """``W_deq``: the codes' exact BF16 decode (the master itself under the release rule)."""
        if not self.derives_codes:
            return self.decoded()
        return self.derived().values()

    def tensor_axes(self) -> Mapping[str, ShardAxis]:
        return {name: self._axis or replicated() for name, p in self._parameters.items() if p is not None}

    def tensor_plan_metadata(self) -> Mapping[str, TensorPlanMetadata]:
        if self.expert_id is None:
            return {name: TensorPlanMetadata() for name in self.tensor_axes()}
        return {name: TensorPlanMetadata(kind="expert", expert_id=self.expert_id, num_experts=self.num_experts)
                for name in self.tensor_axes()}


class _DerivedCodes:
    """A released ``weight``'s stand-in for the weight stream (``sync/weight_source``): the codes' local shape and
    dtype, and the codes derived now."""

    def __init__(self, proj: Proj) -> None:
        self._proj = proj

    @property
    def shape(self) -> tuple:
        return self._proj.code_shape

    @property
    def dtype(self) -> torch.dtype:
        return self._proj.weight.dtype

    def __call__(self) -> torch.Tensor:
        return self._proj.codes()


class Norm(Holder):
    def __init__(self, n: int, axis: ShardAxis | None = None, *, device="meta") -> None:
        super().__init__()
        self.weight = _p((n,), torch.bfloat16, device)
        self._axis = axis

    def tensor_axes(self) -> Mapping[str, ShardAxis]:
        return {"weight": self._axis or replicated()}


_PARTIAL = replicated(reduce="sum_over_tp")   # replicated attention tensors behind head-local derivatives


class Compressor(nn.Module):
    def __init__(self, cfg, ratio: int, device) -> None:
        super().__init__()
        self.wkv = Proj(cfg.head_dim, cfg.hidden_size, _PARTIAL, device=device)
        if ratio > 1:
            self.wgate = Proj(cfg.head_dim, cfg.hidden_size, _PARTIAL, device=device)
        self.norm = Norm(cfg.head_dim, _PARTIAL, device=device)


class Indexer(nn.Module):
    """The frozen selector: replicated on every TP rank (each rank scores every index head). ``queries``: the
    query side (``wq_b``, ``weights_proj``); ``keys``: the index-key side (``wk``, ``k_norm``) of a KV source."""

    def __init__(self, cfg, owns_keys: bool, device, *, queries: bool = True, lowbit: bool = False) -> None:
        super().__init__()
        if queries:
            self.wq_b = Proj(cfg.index_n_heads * cfg.index_head_dim, cfg.q_lora_rank, _PARTIAL, device=device,
                             storage="fp8" if lowbit else "bf16")
            self.weights_proj = Proj(cfg.index_n_heads, cfg.hidden_size, _PARTIAL, device=device)
        if owns_keys:
            self.wk = Proj(cfg.index_head_dim, cfg.head_dim, _PARTIAL, device=device)
            self.k_norm = Norm(cfg.index_head_dim, _PARTIAL, device=device)


class AttentionWeights(Holder):
    """The attribute layout ``deepseek_v41_cache_sm100`` reads (checkpoint names).

    ``projection=False``: the decoder's FULL layer, whose token-wise projection (window ``wkv`` / ``kv_norm``,
    the compressor, the index-key side of the indexer) is owned by ``decoder.entry`` (``EntryProjection``);
    this holder keeps the query side, the sink and the output projection."""

    AXES = {"attn_sink": col()}

    def __init__(self, cfg, index: int, device, *, projection: bool = True, lowbit: bool = False) -> None:
        super().__init__()
        H, D = cfg.num_attention_heads, cfg.head_dim
        fp8 = "fp8" if lowbit else "bf16"
        self.attn_sink = _p((H,), torch.float32, device)
        self.wq_a = Proj(cfg.q_lora_rank, cfg.hidden_size, _PARTIAL, device=device, storage=fp8)
        self.q_norm = Norm(cfg.q_lora_rank, _PARTIAL, device=device)
        self.wq_b = Proj(H * D, cfg.q_lora_rank, col(), device=device, storage=fp8)
        if projection:
            self.wkv = Proj(D, cfg.hidden_size, _PARTIAL, device=device, storage=fp8)
            self.kv_norm = Norm(D, _PARTIAL, device=device)
        self.wo_a = Proj(cfg.o_groups * cfg.o_lora_rank, H * D // cfg.o_groups, col(), device=device, storage=fp8)
        self.wo_b = Proj(cfg.hidden_size, cfg.o_groups * cfg.o_lora_rank, row(), device=device, storage=fp8)
        if projection and index in cfg.kv_source_layer_ids:
            self.compressor = Compressor(cfg, cfg.compress_ratios[index], device)
        if index in cfg.index_source_layer_ids:
            self.indexer = Indexer(cfg, projection and index in cfg.kv_source_layer_ids, device, lowbit=lowbit)


class EntryProjection(Holder):
    """``decoder.entry``'s part of the decoder FULL layer's attention (checkpoint ``layers.{b}.attn.*``): the
    window-KV projection, the ratio-1 compressor and the index-key side of the indexer, all token-wise in the
    CED handoff."""

    def __init__(self, cfg, index: int, device, *, lowbit: bool = False) -> None:
        super().__init__()
        D = cfg.head_dim
        self.wkv = Proj(D, cfg.hidden_size, _PARTIAL, device=device, storage="fp8" if lowbit else "bf16")
        self.kv_norm = Norm(D, _PARTIAL, device=device)
        self.compressor = Compressor(cfg, cfg.compress_ratios[index], device)
        self.indexer = Indexer(cfg, True, device, queries=False)


class Gate(Holder):
    """Router: BF16 scores weight, FP32 selection bias (the vision bias ``bias_vl`` is excluded with the vision
    tower: not built, its checkpoint key ignored)."""

    def __init__(self, cfg, device) -> None:
        super().__init__()
        E = cfg.n_routed_experts
        self.weight = _p((E, cfg.hidden_size), torch.bfloat16, device)
        self.bias = _p((E,), torch.float32, device)


class Expert(nn.Module):
    """``w1`` (gate) and ``w3`` (up) ``[I, H]``, ``w2`` (down) ``[H, I]``: decoded BF16 masters, or the release's
    encoding (``storage``: FP4 routed experts, FP8 shared expert)."""

    def __init__(self, hidden: int, inter: int, expert_id: int | None, num_experts: int, device,
                 storage: str = "bf16") -> None:
        super().__init__()
        kw = dict(device=device, expert_id=expert_id, num_experts=num_experts, storage=storage)
        self.w1, self.w3, self.w2 = Proj(inter, hidden, **kw), Proj(inter, hidden, **kw), Proj(hidden, inter, **kw)


class MoEWeights(nn.Module):
    """Router, routed experts under their global ids (``experts.{e}``) and the shared expert."""

    def __init__(self, cfg, device, *, lowbit: bool = False) -> None:
        super().__init__()
        E, H, I = cfg.n_routed_experts, cfg.hidden_size, cfg.moe_intermediate_size
        self.num_experts = E           # global routed experts (EP holds a contiguous range of them)
        self.gate = Gate(cfg, device)
        self.experts = nn.ModuleDict({str(e): Expert(H, I, e, E, device, "fp4" if lowbit else "bf16")
                                      for e in range(E)})
        self.shared_experts = Expert(H, I, None, E, device, "fp8" if lowbit else "bf16")

    def held_experts(self) -> tuple[int, ...]:
        return tuple(sorted(int(e) for e in self.experts))

    def mark_ep_summed(self, group) -> None:
        """EP > 1 on the trainer: the router's and the shared expert's gradients are summed over the EP group
        ``group`` in rank order (every rank the same bits) once per optimizer step, by the trainer's finalizer
        (``ep_step_sum``: registered here; ``ep_moe_train`` / ``ep_moe_train_lowbit`` hand autograd each rank's
        partial), so Megatron must not reduce them over the ranks of that group again: they are reduced as expert
        tensors (``allreduce=False``: over the expert data-parallel group, the replicas of the EP group). They stay
        whole replicas on every EP rank: ``ep_replicated`` tells the weight stream to send them as they are, not as
        EP-held experts."""
        from isoexec.ops.collectives import ep_marks, ep_step_sum

        ep_marks.mark_replicated(self, (*self.gate.named_parameters(prefix="gate"),
                                        *self.shared_experts.named_parameters(prefix="shared_experts")),
                                 {ep_step_sum.GROUP_ATTR: group})


class EngramTable(nn.Module):
    """The frozen FP8 Engram rows ``weight [rows, dim]`` and UE8M0 ``scale [rows, dim / 32]``: checkpoint
    buffers loaded byte for byte (not streamed by weight updates: they are checkpoint provenance). An engine
    keeps them in host memory, one copy per node shared by its ranks, and reads rows through a device mapping
    (``engine_state.map_host_tables``)."""

    HOST_RESIDENT_BUFFERS = ("weight", "scale")

    def __init__(self, rows: int, dim: int, device) -> None:
        super().__init__()
        self.rows, self.dim = rows, dim
        self.register_buffer("weight", torch.empty((rows, dim), dtype=torch.float8_e4m3fn, device=device))
        self.register_buffer("scale", torch.empty((rows, math.ceil(dim / 32)), dtype=torch.float8_e8m0fnu,
                                                  device=device))


class EngramWeights(Holder):
    def __init__(self, cfg, index: int, device, *, lowbit: bool = False) -> None:
        super().__init__()
        S, H = cfg.hc_mult, cfg.hidden_size
        rows = cfg.engram_num_embeddings[cfg.engram_layer_ids.index(index)]
        self.q_weight = _p((S, H), torch.bfloat16, device)
        self.k_weight = _p((S, H), torch.bfloat16, device)
        self.wkv = Proj(H * (S + 1), cfg.engram_width(), device=device, storage="fp8" if lowbit else "bf16")
        self.embed = EngramTable(rows, cfg.engram_head_dim, device)


__all__ = [
    "AttentionWeights",
    "EngramTable",
    "EngramWeights",
    "EntryProjection",
    "Expert",
    "Gate",
    "Holder",
    "MoEWeights",
    "Norm",
    "Proj",
    "STORAGES",
]
