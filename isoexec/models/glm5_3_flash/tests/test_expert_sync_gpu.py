"""Weight sync across expert-parallel degrees with UNEVEN ownership: a trainer whose EP ranks hold
different numbers of experts (the FP8 kernel's ``ep.contiguous_map``: 288 experts over 64 ranks = 5, 4, 5, 4, ...;
over 5 ranks = 58, 58, 57, 58, 57) streams every expert tensor under its GLOBAL id, and engines at other degrees
(EP 8; EP 1 under TP 4) run, per global expert id, exactly the operand bytes the owning trainer rank holds.

Logical ranks are the hosted model taken through the runtimes' own steps (``test_parallel_gpu.rank_model``), as
threads of one process (``parallel.Multiplex``); ``torch.distributed``'s ``get_world_size`` / ``all_gather_into_tensor``
are served for the logical EP group by a barrier between the threads (bytes in rank order, what NCCL's all-gather
delivers). What runs unchanged: ``isoexec.sync.weight_source.IsoExecWeightSource`` (entries, names, the gather of the
EP-held roles) at EP 5, ``isoexec.sync.weights.gather_expert_stack`` at EP 64, the trainer's refresh after an update
(``requantize_master`` of the updated tensors, into the registered operands), the engine's receive
(``slice_weight`` + ``refresh_derived_weights``: no requantization).

    trainer EP 5  -> engines: every expert role through ``IsoExecWeightSource.iter_full`` on the card
    trainer EP 64 -> engines: ``gather_expert_stack`` per role, the 64 ranks' gather buffers on the HOST (one card
                    cannot hold 64 simultaneous stacks of 288 experts); the reader rank's stacks feed the engines
"""

from __future__ import annotations

import gc
import json
import os
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from isoexec.core.arch import live_device_arch

SLICE = Path(os.environ["ISOEXEC_GLM53_SLICE"]) if os.environ.get("ISOEXEC_GLM53_SLICE") else None
pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or live_device_arch() != "sm100" or SLICE is None or not SLICE.is_dir(),
                                reason="needs an SM100 GPU and the GLM-5.3-Flash slice checkpoint")

from isoexec.compiler.realization.tp import shard_parameter_shapes, slice_weight  # noqa: E402
from isoexec.compiler.realization.weights import load_weights  # noqa: E402
from isoexec.compiler.source import ModelSource  # noqa: E402
from isoexec.models.glm5_3_flash import config as gcfg  # noqa: E402
from isoexec.models.glm5_3_flash import parallel  # noqa: E402
from isoexec.models.glm5_3_flash.model import Glm5NextForConditionalGeneration  # noqa: E402
from isoexec.models.glm5_3_flash.runtime import MLP_PROJ  # noqa: E402
from isoexec.ops.mm.glm_fp8_sm100 import ue8m0  # noqa: E402
from isoexec.schema import Axis, Placement  # noqa: E402
from isoexec.storage import CheckpointStore  # noqa: E402

SOURCE = ModelSource("isoexec.models.glm5_3_flash")
ONE = Axis(1, 0, None)
ROLES = tuple(f"{proj}.{kind}" for proj in MLP_PROJ for kind in ("weight", "codes", "exponents"))


class One:
    """A group of one rank (TP 1, PP 1)."""

    def size(self) -> int:
        return 1

    def rank(self) -> int:
        return 0


@pytest.fixture()
def logical_dist(monkeypatch):
    """``torch.distributed.get_world_size`` / ``all_gather_into_tensor`` for a logical EP group (the multiplexed EP
    transport of the placement, ``Multiplex.ep``: ``.world``, ``.rank``, ``.size``): every rank's tensor passes
    through the world's slots between two barriers; each rank receives the concatenation in rank order."""
    import torch.distributed as dist

    def get_world_size(group=None):
        return group.size

    def all_gather_into_tensor(out, tensor, group=None):
        world = group.world
        world.mux.lock.release()
        try:
            world.slots[group.rank] = tensor
            world.barrier.wait()
            parts = list(world.slots)
            world.barrier.wait()
        finally:
            world.mux.lock.acquire()
        at = 0
        for part in parts:                                   # rank order
            out[at:at + part.shape[0]].copy_(part)
            at += part.shape[0]
        assert at == out.shape[0]

    monkeypatch.setattr(dist, "get_world_size", get_world_size)
    monkeypatch.setattr(dist, "all_gather_into_tensor", all_gather_into_tensor)


@pytest.fixture(scope="module")
def world():
    hf = SOURCE.build_config(json.loads((SLICE / "config.json").read_text()))
    base = Glm5NextForConditionalGeneration(hf, device="cuda", deployment=gcfg.Deployment())
    with closing(CheckpointStore(str(SLICE))) as store:
        load_weights(base, ((name, store.reader(name)[:]) for name in store.keys()), source=SOURCE, hf_config=hf)
    layer = base.geom.mlp_layers.index("sparse")
    w = SimpleNamespace(hf=hf, base=base, geom=base.geom, layer=layer, prefix=f"layers.{layer}.mlp.")
    w.loaded = {n: p.detach().clone() for n, p in base.named_parameters() if n.startswith(w.prefix)}
    yield w
    del w, base
    gc.collect()
    torch.cuda.empty_cache()


def _deployment(*, engine=(1, 1), trainer=(1, 1, 1)):
    gpus = max(engine[0], trainer[0] * trainer[2])
    return gcfg.Deployment(name=f"sync-e{engine}-t{trainer}", nodes=1, gpus_per_node=gpus,
                           engine=gcfg.EnginePlacement(tp=engine[0], ep=engine[1]),
                           trainer=gcfg.TrainerPlacement(tp=trainer[0], ep=trainer[1], dp=trainer[2]))


def rank_model(world, params, deployment, side, tp=ONE, ep=ONE, dp=1):
    """The hosted model of one logical rank over ``params`` (name -> whole tensor): the sharder, ``apply_placement``
    with the side's placement, the framework's slice of each tensor. A tensor the rank holds whole IS ``params``'
    storage, so the ranks of one side share it (an expert is held by one EP rank; replicas are one tensor)."""
    from isoexec.runtimes.megatron._binding import mark_declared_experts

    m = Glm5NextForConditionalGeneration(world.hf, device="meta", deployment=deployment)
    etp = tp if ep.size == 1 else ONE
    shard_parameter_shapes(m, tp_size=tp.size, side=side, etp_size=etp.size)
    placement = Placement(tp=tp, ep=ep, dp=Axis(dp, 0, object()) if dp > 1 else ONE, pp=ONE, etp=etp, cp=ONE,
                          side=side, leaves=8)
    for site, member in (("embed", m.embed), *((f"layers.{i}", layer) for i, layer in enumerate(m.layers)),
                         ("norm", m.norm)):
        member.apply_placement(placement, site=site)
    for name, p in list(m.named_parameters()):
        if name.startswith("head."):
            continue
        part = slice_weight(m, name, params[name], tp_size=tp.size, tp_rank=tp.rank, side=side, etp_size=etp.size)
        assert tuple(part.shape) == tuple(p.shape), (name, tuple(part.shape), tuple(p.shape))
        path, _, leaf = name.rpartition(".")
        m.get_submodule(path)._parameters[leaf] = torch.nn.Parameter(part.contiguous(), requires_grad=False)
    if ep.size > 1:
        for layer in m.layers:
            mark_declared_experts(layer)                     # Megatron's marking of EP-held tensors (allreduce False)
            if not layer.is_dense:
                layer.mlp.mark_ep_summed()
    return m


def _restore(world):
    """The base model's MoE layer back on the loaded checkpoint state (masters and registered operands)."""
    with torch.no_grad():
        for name, p in world.base.named_parameters():
            if name in world.loaded:
                p.copy_(world.loaded[name])


def _bytes(t):
    return t.detach().contiguous().view(torch.uint8)


def _pack_rows(model, layer):
    """``{global expert id: (gate|up codes, gate|up exponents, down codes, down exponents)}``: the operand bytes
    the MoE forward of this rank reads for every expert it holds (the shared expert: id 288)."""
    body = model.layers[layer].body()
    w = body.w.ffn
    packed = body.p.packed(w)
    return {e: (packed.gate_up.codes[i], packed.gate_up.exponents[i], packed.down.codes[i], packed.down.exponents[i])
            for i, e in enumerate(w.ids)}


def _trainer(world, mux, ep):
    """``ep`` trainer ranks over the base model's storage (TP 1, DP = EP), their EP group and held expert ids."""
    epw = mux.world(ep)
    epw.mux = mux
    dep = _deployment(trainer=(1, ep, ep))
    params = {n: p.data for n, p in world.base.named_parameters()}
    ranks = [rank_model(world, params, dep, "trainer", ep=Axis(ep, r, mux.ep(epw, r)), dp=ep) for r in range(ep)]
    held = [m.layers[world.layer].mlp.held_experts() for m in ranks]
    assert sorted(e for h in held for e in h) == list(range(288))
    assert [list(h) for h in held] == [list(parallel.owned_experts(288, ep, r)) for r in range(ep)]
    return ranks, held


def _step(world, ranks, held):
    """A simulated optimizer step: every rank scales the masters of the experts it holds whose global id is EVEN
    (three tensors each), rank 0 also the shared expert's down projection (replicated: one storage); then the
    trainer's hook on every rank. Returns ``(updated tensor names, refresh statistics summed over the ranks)``."""
    updated = []
    with torch.no_grad():
        for r, (m, ids) in enumerate(zip(ranks, held)):
            layer = m.layers[world.layer]
            layer.body()                                    # adopts the loaded operands and the masters' state
        for r, (m, ids) in enumerate(zip(ranks, held)):
            mlp = m.layers[world.layer].mlp
            for e in ids:
                if e % 2 == 0:
                    for proj in MLP_PROJ:
                        p = getattr(mlp.experts[str(e)], proj).weight
                        p.copy_((p.float() * (1.0 + 2.0 ** -5 * (1 + e % 3))).to(p.dtype))
                        updated.append(f"experts.{e}.{proj}")
            if r == 0:
                p = mlp.shared_experts.down_proj.weight
                p.copy_((p.float() * 1.0625).to(p.dtype))
                updated.append("shared_experts.down_proj")
        stats = {"requantized": 0, "kept": 0}
        for m in ranks:
            layer = m.layers[world.layer]
            layer.refresh_derived_weights()
            for key in stats:
                stats[key] += layer.body().p.last_refresh[key]
    return updated, stats


def _engines(world, mux, storage, tp, ep):
    """One engine's ranks at (tp, ep) over ``storage`` (its own tensors of the MoE layer)."""
    dep = _deployment(engine=(tp, ep), trainer=(1, 1, tp))
    tpw, epw = mux.world(tp), (mux.world(ep) if ep > 1 else None)
    return [rank_model(world, storage, dep, "engine", tp=Axis(tp, r, mux.tp(tpw, r)) if tp > 1 else ONE,
                       ep=Axis(ep, r, mux.ep(epw, r)) if ep > 1 else ONE) for r in range(tp)]


def _receive(world, engines, tp, ep, stream):
    """The engine's weight update for the MoE layer: every stream entry by its logical name -- the expert tensors
    by GLOBAL id; an EP rank writes the experts it holds and skips the others (``_remote_updates``) -- then
    ``refresh_derived_weights`` (an engine: the received operands are copied in, nothing is requantized)."""
    written = skipped = 0
    with torch.no_grad():
        for name, tensor in stream:
            for r, m in enumerate(engines):
                try:
                    p = m.get_parameter(name)
                except AttributeError:
                    # absent on this rank: an expert another EP rank holds, or the master of an FP8 tensor (an
                    # engine registers none; a stream that still carried one is skipped by name)
                    assert ".experts." in name or name.endswith("_proj.weight"), name
                    skipped += 1
                    continue
                part = slice_weight(m, name, tensor.cuda(), tp_size=tp, tp_rank=r, side="engine",
                                    etp_size=tp if ep == 1 else 1)
                assert part.shape == p.shape and part.dtype == p.dtype, name
                p.copy_(part)
                written += 1
        stats = {"requantized": 0, "received": 0}
        for m in engines:
            layer = m.layers[world.layer]
            layer.body()
            layer.refresh_derived_weights()
            for key in stats:
                stats[key] += layer.body().p.last_refresh[key]
    return written, skipped, stats


def _compare(world, ranks, engines, updated):
    """Per GLOBAL expert id: the operand bytes every engine rank holding the expert reads vs the trainer rank that
    owns it; and against the definition (``requantize_master`` of an updated master, the checkpoint's operand
    otherwise). Returns ``(expert tensors compared, bytes compared, bytes differing, ids differing)``."""
    owner = {}
    for m in ranks:
        for e, rows in _pack_rows(m, world.layer).items():
            owner.setdefault(e, rows)                         # the shared expert: every rank holds the same bytes
    compared = total = bad = 0
    wrong = set()
    for m in engines:
        for e, rows in _pack_rows(m, world.layer).items():
            for mine, theirs in zip(rows, owner[e]):
                assert mine.data_ptr() != theirs.data_ptr()
                d = int(torch.count_nonzero(_bytes(mine) != _bytes(theirs)))
                bad += d
                total += mine.numel()
                if d:
                    wrong.add(e)
            compared += 1
    # the definition, on the trainer's own bytes
    params = dict(world.base.named_parameters())
    inter = world.geom.moe_intermediate_size
    for e, (gu_codes, gu_exps, dn_codes, dn_exps) in owner.items():
        tag = "shared_experts" if e == 288 else f"experts.{e}"
        for proj, codes, exps in (("gate_proj", gu_codes[:inter], gu_exps[: inter // 128]),
                                  ("up_proj", gu_codes[inter:], gu_exps[inter // 128:]),
                                  ("down_proj", dn_codes, dn_exps)):
            name = f"{world.prefix}{tag}.{proj}"
            if f"{tag}.{proj}" in updated:
                want = ue8m0.requantize_master(params[name + ".weight"])
                want = (want.codes, want.exponents)
            else:
                want = (world.loaded[name + ".codes"], world.loaded[name + ".exponents"])
            assert torch.equal(_bytes(codes), _bytes(want[0])) and torch.equal(_bytes(exps), _bytes(want[1])), name
    return compared, total, bad, sorted(wrong)


def _storage(world):
    """An engine's own tensors: the MoE layer's cloned from the LOADED state (the released weights), the rest the
    base model's (never written here)."""
    return {n: (world.loaded[n].clone() if n in world.loaded else p.data) for n, p in world.base.named_parameters()}


def _free(*things):
    for thing in things:
        if isinstance(thing, list):
            thing.clear()
    gc.collect()
    torch.cuda.empty_cache()


ENGINES = [(1, 8), (4, 1)]          # (tp, ep): EP 8 (ep = tp = 8 is written (8, 8) below), EP 1 under TP 4


def test_weight_stream_from_uneven_ep_5_to_engines_at_other_degrees(world, logical_dist):
    """Trainer EP 5 (58, 58, 57, 58, 57 experts) through ``IsoExecWeightSource.iter_full`` on every rank: the
    streams of all ranks are equal; engines at EP 8 (TP 8) and at EP 1 under TP 4 hold, per global expert id, the
    owning trainer rank's operand bytes."""
    from isoexec.sync.weight_source import IsoExecWeightSource

    _restore(world)
    mux = parallel.Multiplex()
    ranks, held = _trainer(world, mux, 5)
    assert [len(h) for h in held] == [58, 58, 57, 58, 57]
    updated, t_stats = _step(world, ranks, held)

    from isoexec.ops.digest.ops import digest_terms

    def stream(m, r):
        s = object.__new__(IsoExecWeightSource)
        s._verify = False
        s._module, s._head_name, s._identity = m, None, None
        s._groups = SimpleNamespace(ep=m.layers[world.layer].placement.ep.group)
        s._tp_group = s._pp_group = One()
        # the MoE layer's entries: the reader keeps the tensors, the other ranks a digest of each
        out = []
        for name, tensor in s.iter_full():
            if name.startswith("body." + world.prefix):
                out.append((name.removeprefix("body."), tensor if r == 0 else digest_terms([tensor])[0]))
        return out

    streams = mux.run([lambda m=m, r=r: stream(m, r) for r, m in enumerate(ranks)])
    reader = streams[0]
    names = [name for name, _ in reader]
    experts = [n for n in names if ".experts." in n]
    # the stream carries the operands; no master of an FP8 tensor is part of it (engines hold none)
    stream_roles = [role for role in ROLES if not role.endswith(".weight")]
    for role in stream_roles:                                # every role: all 288 experts, ascending global id
        assert [n for n in experts if n.endswith("." + role)] == [f"{world.prefix}experts.{e}.{role}" for e in range(288)]
    assert len(experts) == 288 * len(stream_roles) and not any(n.endswith("_proj.weight") for n in names)
    mine = digest_terms([t for _, t in reader])
    unequal = sum(d != other[i][1] for other in streams[1:] for i, d in enumerate(mine))
    assert [[n for n, _ in s] for s in streams[1:]] == [names] * 4 and unequal == 0
    entries = reader
    lines = []
    for tp, ep in ((8, 8), (4, 1)):
        engines = _engines(world, mux, _storage(world), tp, ep)
        written, skipped, e_stats = _receive(world, engines, tp, ep, entries)
        compared, total, bad, wrong = _compare(world, ranks, engines, set(updated))
        lines.append(f"engine tp {tp} ep {ep}: {written} tensors written, {skipped} skipped (experts of other ranks), "
                     f"refresh {e_stats}; {compared} expert operands on {len(engines)} ranks vs the owning trainer "
                     f"rank, {total} bytes: {bad} differ (global ids {wrong[:8]})")
        assert bad == 0 and e_stats["requantized"] == 0 and e_stats["received"] > 0
        assert compared == (289 + 7 if ep > 1 else 289 * tp)
        _free(engines)
    print(f"[EP-SYNC] trainer ep 5 (held {[len(h) for h in held]}), {len(updated)} masters updated, trainer refresh "
          f"{t_stats}; stream {len(names)} entries ({len(experts)} expert tensors by global id), equal on all 5 "
          f"ranks ({unequal} entries differ); " + "; ".join(lines), flush=True)
    assert t_stats["requantized"] >= len(updated)
    _free(ranks, streams)
    _restore(world)


def test_gather_at_ep_64_feeds_engines_and_a_permuted_local_index_is_detected(world, logical_dist):
    """Trainer EP 64 (5, 4, 5, 4, ... experts per rank): ``gather_expert_stack`` of every expert role with the
    ranks' global ids, for the six OPERAND roles (codes and exponents of gate / up / down); every rank returns the
    same stack (the 64 simultaneous gather buffers live on the host: 2.7 GB per rank and codes role); the reader's
    stacks, named by global id, feed engines at EP 8 and at EP 1 under TP 4: per global expert id the operand
    bytes are the owning trainer rank's. Then the same gather with ONE rank's local tensors exchanged against the
    ids it states (a permuted local index): the per-id comparison names exactly the two experts."""
    from isoexec.ops.digest.ops import digest_terms
    from isoexec.sync.weight_source import _held_experts, _held_ids
    from isoexec.sync.weights import gather_expert_stack

    _restore(world)
    mux = parallel.Multiplex()
    ranks, held = _trainer(world, mux, 64)
    assert [len(h) for h in held] == [5, 4] * 32
    updated, t_stats = _step(world, ranks, held)

    def sample(stack):
        """An exact fingerprint of a strided sample of the stack's 16-bit words (cheap on the host)."""
        return int(stack.contiguous().view(torch.int16).reshape(stack.shape[0], -1)[:, ::257].to(torch.int64).sum())

    def gather(m, r, role, permute=False):
        moe = m.layers[world.layer].mlp
        tensors = [expert.get_parameter(role).detach().cpu() for expert in _held_experts(moe)]
        if permute and r == 7:
            tensors[0], tensors[1] = tensors[1], tensors[0]
        stack = gather_expert_stack(tensors, m.layers[world.layer].placement.ep.group, ids=_held_ids(moe),
                                    num_experts=moe.num_experts)
        if r == 0:
            return stack.cuda(), sample(stack)
        # ranks 1, 31 and 63: every byte (digest on the card); the others: the sampled fingerprint
        return (digest_terms([stack.cuda()])[0] if r in FULL else None), sample(stack)

    FULL = (1, 31, 63)
    operand_roles = [role for role in ROLES if not role.endswith(".weight")]
    params = dict(world.base.named_parameters())
    entries, unequal, stack_bytes = [], 0, 0
    for role in operand_roles:
        got = mux.run([lambda m=m, r=r: gather(m, r, role) for r, m in enumerate(ranks)])
        stack, fingerprint = got[0]
        (mine,) = digest_terms([stack])
        unequal += sum(got[r][0] != mine for r in FULL) + sum(g[1] != fingerprint for g in got[1:])
        stack_bytes += stack.numel() * stack.element_size()
        entries += [(f"{world.prefix}experts.{e}.{role}", stack[e]) for e in range(288)]
        del got
    # the replicated tensors of the layer (router; the shared expert's operands: whole on every trainer rank) are
    # taken from the trainer's storage as they are; no master of an FP8 tensor is streamed
    entries += [(n, p.data) for n, p in params.items()
                if n.startswith(world.prefix) and ".experts." not in n and not n.endswith("_proj.weight")]
    lines = []
    for tp, ep in ((8, 8), (4, 1)):
        engines = _engines(world, mux, _storage(world), tp, ep)
        written, skipped, e_stats = _receive(world, engines, tp, ep, entries)
        compared, total, bad, wrong = _compare(world, ranks, engines, set(updated))
        lines.append(f"engine tp {tp} ep {ep}: {written} tensors written, {skipped} skipped, refresh {e_stats}; "
                     f"{compared} expert operands vs the owning trainer rank, {total} bytes: {bad} differ "
                     f"(global ids {wrong[:8]})")
        assert bad == 0 and e_stats["requantized"] == 0 and e_stats["received"] > 0
        _free(engines)
    # ---- the negative control: rank 7's first two held experts exchanged against the ids it states
    first, second = held[7][0], held[7][1]
    role = "down_proj.codes"
    got = mux.run([lambda m=m, r=r: gather(m, r, role, permute=True) for r, m in enumerate(ranks)])
    bad_entries = [(f"{world.prefix}experts.{e}.{role}", got[0][0][e]) for e in range(288)]
    engines = _engines(world, mux, _storage(world), 8, 8)
    _receive(world, engines, 8, 8, [e for e in entries if not (".experts." in e[0] and e[0].endswith(role))] + bad_entries)
    _, _, bad_permuted, wrong_permuted = _compare_only(world, ranks, engines)
    print(f"[EP-SYNC] trainer ep 64 (held 5, 4, 5, 4, ...), {len(updated)} masters updated, trainer refresh {t_stats}; "
          f"gather_expert_stack by global id, the {len(operand_roles)} operand roles (codes, exponents), {stack_bytes} "
          f"bytes per rank, buffers on the host: {unequal} of {63 * len(operand_roles)} other ranks' stacks differ "
          f"from rank 0's (ranks {FULL}: every byte; the rest: a strided sample); " + "; ".join(lines) + f"; with rank 7's "
          f"local tensors of experts {first} and {second} exchanged: {bad_permuted} operand bytes differ, at global "
          f"ids {wrong_permuted}", flush=True)
    assert unequal == 0 and t_stats["requantized"] >= len(updated)
    assert wrong_permuted == [first, second] and bad_permuted > 0
    _free(engines, ranks)
    _restore(world)


def _compare_only(world, ranks, engines):
    """``_compare`` without the definition check (for a stream that is wrong on purpose)."""
    owner = {}
    for m in ranks:
        for e, rows in _pack_rows(m, world.layer).items():
            owner.setdefault(e, rows)
    compared = total = bad = 0
    wrong = set()
    for m in engines:
        for e, rows in _pack_rows(m, world.layer).items():
            for mine, theirs in zip(rows, owner[e]):
                d = int(torch.count_nonzero(_bytes(mine) != _bytes(theirs)))
                bad += d
                total += mine.numel()
                if d:
                    wrong.add(e)
            compared += 1
    return compared, total, bad, sorted(wrong)
