"""The low-bit recipe's EP transport choice (CPU), the BF16 recipe's shape: the FP8 x FP4 MegaMoE over symmetric memory
when the EP group agrees it and the group-agreed peer admission admits it (one host, distinct GPUs), the fixed-order
NCCL exchange of the same program otherwise (``moe/deepseek_v41_sm100/ep_lowbit``), recorded in the transport receipt
by the named reason; and the MoE seam's home-row protocol on the fixed-order path (replicated / partitioned rows,
static-capacity graph buckets, padding rows). The bits are GPU-gated (``_lowbit_fixed_order_child.py``)."""
from __future__ import annotations

import os
import tempfile
from types import SimpleNamespace as NS

import pytest
import torch

from isoexec.models.deepseek_v4_1_flash import providers
from isoexec.ops.moe.ep_fixed_order import ExpertMap

E = 16


def _row(group, rank, world=2, cuda=True):
    """A low-bit engine row stand-in for ``V41Layer._prepare_lowbit_workspace``."""
    cfg = NS(n_routed_experts=E, num_experts_per_tok=6, hidden_size=256, moe_intermediate_size=128, swiglu_limit=10.0)
    p = NS(l1=[NS(is_cuda=cuda, device="cuda" if cuda else "cpu")])
    return NS(index=3, cfg=cfg, lowbit=True, placement=NS(side="engine"), lowbit_experts=lambda: p,
              engine_token_capacity=4096, ep=NS(size=world, rank=rank, group=group, expert_map=ExpertMap.contiguous(E, world), mega=None,
                    partitioned=False, replicated_rows=world > 1, mega_replicated=None))


def _prepare(row):
    from isoexec.models.deepseek_v4_1_flash.block import V41Layer
    row._prepare_lowbit_workspace = lambda: V41Layer._prepare_lowbit_workspace(row)
    row.engine_rows_per_rank = lambda: V41Layer.engine_rows_per_rank(row)
    return V41Layer.prepare_expert_workspace(row)


# --------------------------------------------------------------------- real two-process world (gloo, CPU)
def _body(rank, world, out, init_method):
    import torch.distributed as dist

    from isoexec.models.deepseek_v4_1_flash import providers as pv
    from isoexec.ops.collectives import node_local as nl
    from isoexec.ops.moe.deepseek_v41_sm100 import mega_lowbit
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world)
    scenarios = {
        "multi_host": (lambda r: (f"node-{r}/b", f"GPU-{r}", 0, False), None),
        "shared_device": (lambda r: ("node-a/b", "GPU-7", 7, False), None),
        "colliding_ordinals": (lambda r: ("node-a/b", f"GPU-{r}", 0, False), None),      # Ray actors: admitted
        "distinct": (lambda r: ("node-a/b", f"GPU-{r}", r, False), None),
        "switch_on_rank_1": (lambda r: ("node-a/b", f"GPU-{r}", r, False), 1),
    }
    res = {}
    for name, (row_of, switch_rank) in scenarios.items():
        nl._ADMISSION.clear()
        os.environ.pop(nl._OVERLAP_ALLOW, None)
        nl.peer_row = lambda device=None, row_of=row_of: row_of(rank)
        if switch_rank == rank:
            os.environ[pv.EP_EXCHANGE_ENV] = "fixed_order"
        else:
            os.environ.pop(pv.EP_EXCHANGE_ENV, None)
        mega, fixed, replicated = [], [], []
        pv.prepare_expert_workspace = lambda *a, **k: mega.append(k.get("rows_per_rank")) or NS(world=world, rank=rank,
                                                                                                 warmed=True)
        pv.prepare_replicated_workspace = lambda *a, **k: replicated.append(a) or "replicated workspace"
        pv.prepare_lowbit_fixed_order = lambda block: fixed.append(block.index)
        mega_lowbit.warm = lambda *a, **k: None
        pv.TRANSPORT_RECEIPTS["ep_exchange"].clear()
        row = _row(dist.group.WORLD, rank, world)
        took_mega = _prepare(row)
        res[name] = (took_mega, row.ep.mega is not None, mega, len(fixed),
                     list(pv.TRANSPORT_RECEIPTS["ep_exchange"].values()), len(replicated))
    os.environ.pop(pv.EP_EXCHANGE_ENV, None)
    dist.destroy_process_group()
    out[rank] = res


def test_two_ranks_choose_the_transport_by_the_agreed_admission():
    from isoexec.ops.collectives.tests._gloo_harness import run_world
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
        res = run_world(_body, world=2, rendezvous=os.path.join(d, "rdv"))
    assert res[0] == res[1]                                      # every rank: the same transport and receipt
    for reason in ("multi_host", "shared_device"):
        assert res[0][reason] == (False, False, [], 1, [f"fixed_order:{reason}"], 0), reason
    # admitted, replicated rows: the dispatch workspace (sized for the widest home slice of the engine's 4,096-row
    # steps over EP 2) and the replicated-input one for decode-size steps; distinct GPUs behind colliding ordinals
    # (Ray actors) are admitted alike
    assert res[0]["distinct"] == (True, True, [2048], 0, ["mega_lowbit"], 1)
    assert res[0]["colliding_ordinals"] == (True, True, [2048], 0, ["mega_lowbit"], 1)
    # the switch on one rank keeps the whole group on the fixed-order exchange, before any admission or workspace
    assert res[0]["switch_on_rank_1"] == (False, False, [], 1,
                                          [f"fixed_order:{providers.EP_EXCHANGE_ENV}|host_masters"], 0)


def test_workspace_refusal_keeps_the_fixed_order_exchange(monkeypatch):
    from isoexec.models.deepseek_v4_1_flash import block as block_mod
    from isoexec.ops.collectives import node_local
    monkeypatch.delenv(providers.EP_EXCHANGE_ENV, raising=False)
    monkeypatch.setattr(block_mod, "_group_agrees", lambda group, flag: flag)
    monkeypatch.setattr(node_local, "symmetric_admission",
                        lambda group: node_local.PeerAdmission(True, "one_host_distinct_gpus", "stand-in"))

    def refuse(*a, **k):
        raise node_local.NodeLocalityError("stand-in: ranks on two hosts")
    fixed = []
    monkeypatch.setattr(providers, "prepare_expert_workspace", refuse)
    monkeypatch.setattr(providers, "prepare_lowbit_fixed_order", lambda block: fixed.append(block.index))
    group = object()
    row = _row(group, 0)
    assert _prepare(row) is False and row.ep.mega is None and fixed == [3]
    assert providers.TRANSPORT_RECEIPTS["ep_exchange"][repr(group)] == "fixed_order:NodeLocalityError"
    monkeypatch.undo()                                       # host-resident operands: nothing to compile
    assert providers.prepare_lowbit_fixed_order(_row(object(), 0, cuda=False)) is None


def _train_seam_body(rank, world, out, init_method):
    """The trainer's MoE seam on two ranks whose calls hold different row counts across ``REPLICATED_ROWS``."""
    import torch.distributed as dist

    from isoexec.models.deepseek_v4_1_flash import providers as pv
    from isoexec.ops.collectives import parallel_autograd
    from isoexec.ops.moe.deepseek_v41_sm100 import lowbit_training as LT
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world)
    group = dist.group.WORLD

    def transport(x, router_w, bias, gu, dn, packed, ws, **kw):
        if ws == "ws":                                  # the dispatch transport takes the width the seam agreed
            assert kw["width"] >= x.shape[0]
        return x

    LT.ep_moe_train_lowbit = transport
    parallel_autograd.scatter_home_rows = lambda rows, spans, g: rows[slice(*spans[rank])]
    parallel_autograd.gather_home_rows = lambda y, spans, g: y

    def block(partitioned, replicated):
        cfg = NS(num_experts_per_tok=6, routed_scaling_factor=1.5, swiglu_limit=10.0)
        return NS(cfg=cfg, ffn=NS(gate=NS(weight=None, bias=None)), lowbit_masters=lambda: (None, None),
                  lowbit_codes=lambda: (), lowbit_experts=lambda: "packed", expert_path=None,
                  ep=NS(size=world, rank=rank, group=group, home=None, partitioned=partitioned, expert_map="emap",
                        comm=lambda: "comm", mega="ws", mega_replicated="rws" if replicated else None))

    res = {}
    for name, partitioned, replicated, rows in (("partitioned", True, False, (100, 200)),
                                                ("replicated_small", False, True, (100, 100)),
                                                ("replicated_large", False, True, (200, 200)),
                                                ("replicated_split", False, True, (100, 200))):
        b = block(partitioned, replicated)
        try:
            pv._lowbit_train_moe(b, torch.zeros(rows[rank], 8))
            res[name] = b.expert_path
        except RuntimeError as exc:
            res[name] = str(exc).split(":")[0]
    dist.destroy_process_group()
    out[rank] = res


def test_trainer_seam_takes_one_transport_on_every_rank_whatever_the_row_counts():
    """100 rows on one rank and 200 on the other: partitioned ranks both dispatch; where every rank holds every row
    (the replicated-input workspace exists) the count is agreed, and counts that differ are refused on both ranks
    instead of one rank taking the replicated-input workspace and its peer the dispatch one."""
    from isoexec.ops.collectives.tests._gloo_harness import run_world
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
        res = run_world(_train_seam_body, world=2, rendezvous=os.path.join(d, "rdv"))
    assert res[0] == res[1] == {"partitioned": "mega_lowbit", "replicated_small": "mega_lowbit_replicated",
                                "replicated_large": "mega_lowbit", "replicated_split": "ISOEXEC_EP_TRANSPORT_SPLIT"}


# ------------------------------------------------------------------------------------------- the MoE seam
def _block(ep=2, rank=1, partitioned=False, mega=None, static=False, static_rows=None, side="engine",
           mega_replicated=None):
    cfg = NS(num_experts_per_tok=6, routed_scaling_factor=1.5, swiglu_limit=10.0, n_routed_experts=E,
             hidden_size=8, moe_intermediate_size=4)
    comm = NS(static_routes=static, rank=rank, size=ep)
    return NS(cfg=cfg, placement=NS(side=side), lowbit_experts=lambda: "packed", expert_path=None,
              ep=NS(size=ep, rank=rank, group=None, partitioned=partitioned, expert_map=ExpertMap.contiguous(E, ep),
                    mega=mega, mega_replicated=mega_replicated, static_home_rows=static_rows, comm=lambda: comm))


@pytest.fixture
def seam(monkeypatch):
    from isoexec.ops.collectives import parallel_autograd
    from isoexec.ops.moe.deepseek_v41_sm100 import mega_lowbit as ml
    calls = []

    class FO:
        routed = shared = NS(warmed=True)

        def experts(self, x, ids, weights, packed, *, limit):
            calls.append(("fixed_order", x.shape[0], None if ids is None else ids[:, :6].clone()))
            return x + 1

    def route(block, x):
        n = x.shape[0]
        ids = torch.arange(7, dtype=torch.int32).repeat(n, 1)
        return ids, torch.ones(n, 7)

    monkeypatch.setattr(providers, "lowbit_fixed_order", lambda block: FO())
    monkeypatch.setattr(providers, "_lowbit_route", route)
    monkeypatch.setattr(providers, "_lowbit_skip", lambda block, tokens: None)
    monkeypatch.setattr(parallel_autograd, "gather_home_rows",
                        lambda y, spans, group: calls.append(("gather", y.shape[0], tuple(spans))) or y)
    monkeypatch.setattr(ml, "experts", lambda ws, x, *a, **k: calls.append(("mega", x.shape[0], k.get("width"))) or x)
    monkeypatch.setattr(ml, "experts_replicated", lambda ws, x, *a, **k: calls.append(("replicated", x.shape[0], ws)) or x)
    return calls


def test_seam_takes_megamoe_with_a_workspace_else_the_fixed_order_exchange(seam):
    rows = torch.zeros(7, 8)
    with torch.no_grad():
        b = _block(mega=None)
        providers._lowbit_ep_moe(b, rows)                     # no workspace: fixed order on the home slice [3, 7)
        assert b.expert_path == "fixed_order_lowbit"
        b = _block(mega="ws")
        providers._lowbit_ep_moe(b, rows)
        assert b.expert_path == "mega_lowbit"
        trainer = _block(mega=None, partitioned=True, side="trainer")
        providers._lowbit_ep_moe(trainer, rows[:5])           # the trainer's forward: fixed order, its own rows
    assert seam[0][:2] == ("fixed_order", 4) and seam[1][0] == "gather" and seam[1][2] == ((0, 3), (3, 7))
    assert seam[2] == ("mega", 4, 4)
    assert seam[3][:2] == ("fixed_order", 5) and len(seam) == 4
    seam.clear()
    with torch.no_grad():
        # one host, replicated rows: decode-size steps take the replicated-input workspace, larger steps dispatch
        b = _block(mega="ws", mega_replicated="rws")
        providers._lowbit_ep_moe(b, rows)
        providers._lowbit_ep_moe(b, torch.zeros(129, 8))
    assert seam == [("replicated", 7, "rws"), ("mega", 65, 65)]
    with pytest.raises(NotImplementedError, match="forward only"):
        providers._lowbit_ep_moe(_block(), torch.zeros(3, 8, requires_grad=True))


def test_seam_static_bucket_routes_its_padded_rows_nowhere(seam):
    with torch.no_grad():
        y = providers._lowbit_ep_moe(_block(rank=0, static=True, static_rows=5), torch.zeros(7, 8))
        assert y.shape == (3, 8)                             # gather_home_rows stand-in returns the home rows
        # replicated rows: capacity min(5, ceil(7 / 2)) = 4, the home slice holds 3 real rows
        kind, n, ids = seam[0]
        assert (kind, n) == ("fixed_order", 4) and bool((ids[:3] >= 0).all()) and bool((ids[3] == -1).all())
        seam.clear()
        providers._lowbit_ep_moe(_block(static=True, static_rows=5, partitioned=True), torch.zeros(2, 8))
        kind, n, ids = seam[0]
        assert (kind, n) == ("fixed_order", 5) and bool((ids[2:] == -1).all()) and bool((ids[:2] >= 0).all())
        with pytest.raises(ValueError, match="capacity"):
            providers._lowbit_ep_moe(_block(static=True, static_rows=1, partitioned=True), torch.zeros(2, 8))
        seam.clear()
        assert providers._lowbit_ep_moe(_block(), torch.zeros(0, 8)).shape == (0, 8) and seam == []


def _per_forward_body(rank, world, out, init_method):
    """Three rows of one trainer forward on two ranks holding 100 and 200 rows: the dispatch width is agreed once per
    forward (the forward's context keeps it), a new forward agrees again, and a row of the forward with other rows is
    refused by name."""
    import torch.distributed as dist

    from isoexec.models.deepseek_v4_1_flash import providers as pv
    from isoexec.ops.moe.deepseek_v41_sm100 import lowbit_training as LT
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world)
    group, widths, reduces = dist.group.WORLD, [], [0]
    real = dist.all_reduce

    def counted(*a, **k):
        reduces[0] += 1
        return real(*a, **k)

    dist.all_reduce = counted
    LT.ep_moe_train_lowbit = lambda x, *a, width=None, **kw: widths.append(width) or x
    cfg = NS(num_experts_per_tok=6, routed_scaling_factor=1.5, swiglu_limit=10.0)
    b = NS(cfg=cfg, ffn=NS(gate=NS(weight=None, bias=None)), lowbit_masters=lambda: (None, None),
           lowbit_codes=lambda: (), lowbit_experts=lambda: "packed", expert_path=None,
           ep=NS(size=world, rank=rank, group=group, home=None, partitioned=True, expert_map="emap",
                 comm=lambda: "comm", mega="ws", mega_replicated=None))
    rows = torch.zeros((100, 200)[rank], 8)
    res = {}
    for forward in range(2):
        seq = NS()
        for _ in range(3):
            pv._lowbit_train_moe(b, rows, seq=seq)
        res[f"forward{forward}"] = (list(widths), reduces[0])
    for _ in range(2):
        pv._lowbit_train_moe(b, rows)                      # no context: every row agrees
    res["no_context"] = reduces[0]
    try:
        pv._lowbit_train_moe(b, rows[:50], seq=seq)
    except RuntimeError as exc:
        res["other_rows"] = str(exc).split(":")[0]
    dist.all_reduce = real
    dist.destroy_process_group()
    out[rank] = res


def test_trainer_seam_agrees_its_width_once_per_forward():
    from isoexec.ops.collectives.tests._gloo_harness import run_world
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
        res = run_world(_per_forward_body, world=2, rendezvous=os.path.join(d, "rdv"))
    assert res[0] == res[1] == {"forward0": ([200] * 3, 1), "forward1": ([200] * 6, 2), "no_context": 4,
                                "other_rows": "ISOEXEC_EP_FORWARD_ROWS"}
