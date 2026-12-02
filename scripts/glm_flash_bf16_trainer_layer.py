"""One released GLM-5.3-Flash BF16 decoder layer as ONE trainer rank of a TP/EP placement runs it, on one GPU.

The rank is TP rank 0 of ``tp`` and EP rank 0 of ``ep`` (the 4-node recipe: TP4 / EP32). It holds exactly the
rank-local operands the hosted trainer holds (``runtime.py``): its ``heads / tp`` KDA or sparse-attention heads, its
``I / tp`` dense features and K shard of the dense down projection, the nine routed experts EP rank 0 owns, the
router and the shared expert. Every kernel of the rank's forward and backward runs on its real shapes; only the
transports are stand-ins:

* TP (``LocalTp``): a collective returns this rank's own tensor for every peer (no bytes move). The reductions
  after it (the KDA o_proj tree, the ordered partial-gradient sums) run on those tensors. The row-parallel sites
  (sparse o_proj, dense down) compute this rank's FP32 subtree root with pik's producer and round it (no all-reduce).
* EP (``EpStandIn``): the 32 ranks' home rows are real MoE inputs of ``dp`` sequences (``dp`` data-parallel replicas
  x ``tp`` TP ranks); every peer's dispatch to EP rank 0 is computed from ITS rows with the layer's router, so the
  owner receives the rows and expert loads of the real placement. Returns are filled with rows of the right shape.
  The EP sum of the router and shared-expert gradients is a single local pass (no wire).

Communication is accounted separately (``wire_bytes``). Used by ``bench_glm_flash_bf16_trainer_layer.py`` (timing,
native control) and by the trainer JIT warm proof.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import torch

from isoexec.models.glm5_3_flash import config as gcfg
from isoexec.models.glm5_3_flash.layers import BlockWeights, Checkpoint, GlmBlock, KdaWeights
from isoexec.models.glm5_3_flash.seams import MlpWeights, MoeWeights, ProjWeight

DEPLOYMENT = Path(gcfg.__file__).parent / "deploy" / "node4x8_gsm8k_bf16.json"


# ----------------------------------------------------------------------------------------------- transports
class LocalTp:
    """TP rank 0 of ``size`` with no wire: every peer's tensor is this rank's own."""

    def __init__(self, size: int):
        self.rank, self.size = 0, size

    def gather(self, x):
        x = x.contiguous()
        return [x] * self.size

    def merge(self, root):
        from isoexec.ops.mm.glm_fp8_sm100.ops import merge_partials

        return merge_partials(torch.stack(self.gather(root)))

    def sum(self, x):
        from isoexec.ops.collectives.ordered_sum import sum_partials

        return sum_partials(self.gather(x))


class EpStandIn:
    """EP rank 0 of ``size``. ``peer_rows[r]`` / ``peer_lids[r]``: the BF16 rows and owner-local expert ids peer r
    sends to rank 0 (from its own routing). Payloads of the other exchanges are filled from the send buffer."""

    def __init__(self, size: int, peer_rows, peer_lids):
        self.rank, self.size = 0, size
        self.peer_counts = [int(r.shape[0]) for r in peer_rows]
        self.rows = torch.cat(peer_rows)
        self.lids = torch.cat(peer_lids)

    def counts(self, send):
        return list(self.peer_counts)

    def counts_device(self, send):
        return torch.tensor(self.peer_counts, dtype=send.dtype, device=send.device)

    def a2a(self, x, send_splits, recv_splits):
        recv = [int(v) for v in recv_splits]
        total = sum(recv)
        if recv == self.peer_counts:                        # an exchange towards the owners
            if not x.is_floating_point():
                return self.lids.to(x.dtype)
            return self.rows.to(x.dtype) if x.dtype != self.rows.dtype else self.rows.clone()
        if not x.shape[0]:
            return x.new_zeros((total,) + tuple(x.shape[1:]))
        idx = torch.arange(total, device=x.device) % x.shape[0]
        return x.index_select(0, idx)

    def sum(self, x):
        return x.clone()                                    # the owner's fold is one pass over its chunk of 32


def _local_row_parallel(x, w, bias=None, *, plan, tp_size, tp_rank, k_full, group, out_dtype):
    """``pik.linear.row_parallel_linear`` on this rank alone: its FP32 subtree root, rounded (the all-reduce that
    would complete the tree over the TP group moves no bytes here)."""
    from pik.gemm import ti_gemm  # type: ignore

    lead = x.shape[:-1]
    part = ti_gemm(x.reshape(-1, x.shape[-1]), w, plan=plan, tp_size=tp_size, tp_rank=tp_rank, k_full=k_full)
    return part.to(out_dtype).reshape(*lead, -1)


def install_local_row_parallel():
    from isoexec.ops.collectives.pik_bootstrap import ensure_pik

    ensure_pik()
    import pik.linear  # type: ignore

    pik.linear.row_parallel_linear = _local_row_parallel


# ----------------------------------------------------------------------------------------------- weights
def _rows(t, rank, parts):
    n = t.shape[0] // parts
    return t[rank * n:(rank + 1) * n].contiguous()


def _cols(t, rank, parts):
    n = t.shape[1] // parts
    return t[:, rank * n:(rank + 1) * n].contiguous()


def shard_block(bw: BlockWeights, geom, layer: int, tp: int, rank: int = 0) -> BlockWeights:
    """TP rank ``rank``'s operands of a loaded block (``runtime.py``'s shard axes)."""
    if tp == 1:
        return bw
    a = bw.attn
    if isinstance(a, KdaWeights):
        heads = geom.linear_num_heads
        attn = KdaWeights(
            q_proj=_rows(a.q_proj, rank, tp), k_proj=_rows(a.k_proj, rank, tp), v_proj=_rows(a.v_proj, rank, tp),
            f_a_proj=a.f_a_proj, f_b_proj=_rows(a.f_b_proj, rank, tp), g_a_proj=a.g_a_proj,
            g_b_proj=_rows(a.g_b_proj, rank, tp), b_proj=_rows(a.b_proj, rank, tp), o_proj=_cols(a.o_proj, rank, tp),
            q_conv=_rows(a.q_conv, rank, tp), k_conv=_rows(a.k_conv, rank, tp), v_conv=_rows(a.v_conv, rank, tp),
            A_log=_rows(a.A_log, rank, tp), dt_bias=_rows(a.dt_bias, rank, tp), o_norm=a.o_norm)
        assert attn.A_log.shape[0] == heads // tp
    else:
        attn = replace(a, q_b_proj=replace(a.q_b_proj, master=_rows(a.q_b_proj.master, rank, tp)),
                       kv_b_proj=_rows(a.kv_b_proj, rank, tp),
                       o_proj=replace(a.o_proj, master=_cols(a.o_proj.master, rank, tp), shards=tp))
    ffn = bw.ffn
    if isinstance(ffn, MlpWeights):
        ffn = MlpWeights(replace(ffn.gate, master=_rows(ffn.gate.master, rank, tp)),
                         replace(ffn.up, master=_rows(ffn.up.master, rank, tp)),
                         replace(ffn.down, master=_cols(ffn.down.master, rank, tp), shards=tp))
    return BlockWeights(bw.hc_attn, bw.hc_ffn, bw.input_norm, bw.post_norm, attn, ffn)


def load_block(checkpoint: Path, geom, layer: int, *, ep: int, ep_rank: int = 0) -> BlockWeights:
    """The block's tensors with only EP rank ``ep_rank``'s routed experts (+ the shared expert) loaded."""
    from isoexec.models.glm5_3_flash.attention import SparseAttentionWeights
    from isoexec.models.glm5_3_flash.layers import MhcWeights
    from isoexec.ops.moe.glm_checkpoint_sm100.ep import contiguous_map

    ck = Checkpoint(checkpoint)
    stored = geom.checkpoint_layer(layer)
    p = f"model.language_model.layers.{stored}"
    if geom.layers[layer] == gcfg.LAYER_KDA:
        attn = KdaWeights.from_checkpoint(ck, p + ".self_attn")
    else:
        attn = SparseAttentionWeights.from_checkpoint(ck.root, stored, ck.device)
    if geom.mlp_layers[layer] == "dense":
        ffn = ck.mlp(p + ".mlp")
    else:
        held = [e for e in contiguous_map(geom.n_routed_experts, ep).local_experts(ep_rank)
                if e < geom.n_routed_experts]
        experts = [ck.mlp(f"{p}.mlp.experts.{e}") for e in held] + [ck.mlp(p + ".mlp.shared_experts")]
        ffn = MoeWeights(ck.get(p + ".mlp.gate.weight").to(torch.bfloat16).contiguous(),
                         ck.get(p + ".mlp.gate.e_score_correction_bias").float(), experts, geom.num_experts_per_tok,
                         ids=(*held, geom.n_routed_experts))
    bw = BlockWeights(MhcWeights.from_checkpoint(ck, p + ".hc_attn"), MhcWeights.from_checkpoint(ck, p + ".hc_ffn"),
                      ck.get(p + ".input_layernorm.weight"), ck.get(p + ".post_attention_layernorm.weight"), attn, ffn)
    ck.close()
    return bw


def make_trainable(bw: BlockWeights):
    """Every trainable tensor of the block (the masters, ``BlockWeights.trainable``) as a leaf requiring grad, with
    Megatron DDP's FP32 ``main_grad`` and its accumulation hook (the recipe disables gradient-accumulation fusion
    in native; IsoExec's row-parallel wgrad fuses into ``main_grad`` when the attributes are present)."""
    params = []
    seen = set()
    for name, t in bw.trainable().items():
        if t is None or id(t) in seen or not t.is_floating_point():
            continue
        seen.add(id(t))
        t.requires_grad_(True)
        params.append(t)
    return params


def attach_main_grads(params):
    hooks = []
    for p in params:
        p.main_grad = torch.zeros_like(p, dtype=torch.float32)
        p.grad_added_to_main_grad = False

        def hook(param):
            if not param.grad_added_to_main_grad and param.grad is not None:
                param.main_grad.add_(param.grad)
            param.grad = None
            param.grad_added_to_main_grad = False

        hooks.append(p.register_post_accumulate_grad_hook(hook))
    return hooks


# ----------------------------------------------------------------------------------------------- inputs
def sequences(tokens_json: Path, count: int, length: int, offset: int = 0):
    """``count`` token sequences of ``length`` ids: consecutive GSM8K prompts (chat template included) packed
    end to end, a different starting prompt per sequence."""
    prompts = [p["ids"] for p in json.loads(tokens_json.read_text())["prompts"]]
    out = []
    for s in range(count):
        ids, i = [], (offset + 7 * s) % len(prompts)
        while len(ids) < length:
            ids.extend(prompts[i % len(prompts)])
            i += 1
        out.append(torch.tensor(ids[:length], dtype=torch.int64))
    return torch.stack(out)


@torch.no_grad()
def layer_inputs(slice_checkpoint: Path, ids: torch.Tensor, layers, moe_layer: int):
    """Real activations from the released first layers (one TP 1 model on this GPU, freed afterwards):
    ``{layer: streams [S, T, 4, hidden]}`` for each requested layer input, and the MoE inputs of ``moe_layer``
    ``[S, T, hidden]`` (the post-attention normalized rows the routed FFN reads)."""
    from unittest.mock import patch

    from isoexec.models.glm5_3_flash.model import GlmModel, Packed

    model = GlmModel.load(slice_checkpoint)
    out = {}
    taps = []
    block = model.blocks[moe_layer]
    forward = block.ffn

    def tap(x, *args, **kwargs):
        taps.append(x.detach().clone())
        return forward(x, *args, **kwargs)

    for s in range(ids.shape[0]):
        row = ids[s:s + 1].cuda()
        mask = torch.ones_like(row, dtype=torch.bool)
        seq = Packed(mask)
        from isoexec.models.glm5_3_flash.layers import embed

        streams = embed(model.w.embed, seq.gather(row), model.g.hc_mult)
        for i, b in enumerate(model.blocks):
            if i in layers:
                out.setdefault(i, []).append(streams.clone())
            if i == moe_layer:
                with patch.object(b, "ffn", tap):
                    streams = b.forward_train(streams, seq)
            else:
                streams = b.forward_train(streams, seq)
        if len(model.blocks) in layers:
            out.setdefault(len(model.blocks), []).append(streams.clone())
    del model
    torch.cuda.empty_cache()
    return {k: torch.stack(v) for k, v in out.items()}, torch.stack(taps)


def ep_world(moe_rows: torch.Tensor, w: MoeWeights, tp: int, ep: int, geom):
    """The 32 ranks' home rows (sequence d of ``moe_rows`` [S, T, H] is DP replica d; TP rank t of it is home of its
    canonical span) and what each sends to EP rank 0: ``(peer_rows, peer_lids, home_of_rank0)``."""
    from isoexec.models.glm5_3_flash import parallel, seams
    from isoexec.ops.moe.glm_checkpoint_sm100.ep import contiguous_map

    emap = contiguous_map(geom.n_routed_experts, ep)
    owners, local = emap.tables(0, moe_rows.device)
    S, T, _ = moe_rows.shape
    if S * tp != ep:
        raise ValueError(f"{S} sequences x TP {tp} must fill EP {ep}")
    rows, lids, homes = [], [], []
    for d in range(S):
        for t, (a, b) in enumerate(parallel.train_spans(T, tp)):
            home = moe_rows[d, a:b].contiguous()
            homes.append(home)
            with torch.no_grad():
                ids, _ = seams.route_forward(home, w.router, w.bias, w.top_k)
            flat = ids.reshape(-1).long()
            mine = (owners.index_select(0, flat) == 0).nonzero().squeeze(1)      # flat (token, slot) order
            rows.append(home.index_select(0, mine // w.top_k))
            lids.append(local.index_select(0, flat.index_select(0, mine)))
    return rows, lids, homes[0]


def build(geom, dep, bw: BlockWeights, layer: int, *, tp: int, ep: int, peer_rows=None, peer_lids=None):
    """The block of TP rank 0 / EP rank 0 over ``bw`` (already sharded), with stand-in transports."""
    from isoexec.models.glm5_3_flash import parallel
    from isoexec.models.glm5_3_flash.seams import projections
    from isoexec.schema import Axis, Placement

    one = Axis(1, 0)
    tpt = LocalTp(tp) if tp > 1 else None
    placement = Placement(Axis(tp, 0, tpt), Axis(ep, 0), one, one, one, one, "trainer",
                          gcfg.kernel_lane_declaration(dep)["d_max"], "fp32")
    install_local_row_parallel()
    proj = projections(dep, geom=geom, placement=placement)
    epg = None
    if geom.mlp_layers[layer] != "dense" and ep > 1:
        epg = parallel.EpGroup.of(geom.n_routed_experts, EpStandIn(ep, peer_rows, peer_lids))
    return GlmBlock(geom, layer, bw, proj, latent_cache=dep.latent_cache, tp=tpt, ep=epg)


def geometry(checkpoint: Path):
    return gcfg.geometry(json.loads((checkpoint / "config.json").read_text()))


__all__ = ["DEPLOYMENT", "EpStandIn", "LocalTp", "attach_main_grads", "build", "ep_world", "geometry", "layer_inputs",
           "load_block", "make_trainable", "sequences", "shard_block"]
