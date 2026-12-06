"""Cluster preflight: the inter-node cost of the DeepSeek V4.1 Flash trainer's expert-parallel traffic, IsoExec
beside native Megatron, at the trainer's shapes with synthetic tensors (no checkpoint).

Run concurrently on every node of the allocation while the GPUs are idle (about a minute at 3x8):

    torchrun --nnodes=3 --nproc-per-node=8 --node-rank=$NODE_RANK --master-addr=$HEAD_IP --master-port=29653 \\
        scripts/v41_trainer_ep_preflight.py --deployment $DEPLOYMENT --output $RUN_ROOT/v41-ep-preflight.json

The trainer layout is the declaration's (``--deployment``, default ``deploy/node3x8_gsm8k_lowbit.json``: TP4 / DP6 /
EP24; ``node4x8_gsm8k_lowbit.json``: TP4 / DP8 / EP32); ``--tp`` / ``--ep`` time another layout on the same ranks.

Shapes come from the model config (``--config``; the default is the released ``config.json`` that the model tests
pin, byte for byte the checkpoint's). Every one of the 40 backbone rows carries an MoE with the learned
sqrt-softplus router; no row routes by hash (the Engram rows hash n-grams into embedding tables, not into experts)
and the DSpark rows are not built. 384 routed experts, top-6, one shared expert, hidden 5120, expert intermediate
2304. TP groups are consecutive ranks, DP groups stride by TP, and EP groups are consecutive blocks of ``--ep``
ranks with ETP 1 (Megatron's expert grid). Each TP rank homes its contiguous 1/TP of a microbatch of ``--tokens``
tokens (native: its sequence-parallel chunk) and routes it with the same synthetic routing on both arms
(``--skew-sigma``: one lognormal expert popularity shared by every rank, Gumbel top-k per token).

Per MoE layer and microbatch:

* IsoExec: the fixed-order exchange that ``moe/deepseek_v41_sm100/ep.py`` runs, through ``ep_fixed_order`` as it
  is. Forward is ``_plan_routes`` (the counts all-to-all), ``dispatch_all`` (the BF16 rows, then each route's int32
  owner-local id and FP32 route weight packed in one more all-to-all; the shared slot goes to the home rank itself)
  and ``ret`` (BF16 roots). Backward is ``dispatch_rows`` (BF16 dY), ``ret`` (BF16 dX rows, the precision native's
  dispatcher carries them in) and ``ret`` (FP32 route-weight gradients). With ``lowbit`` in
  ``--payloads`` the low-bit trainer's exchange (``lowbit_training.ep_moe_train_lowbit`` over
  ``ep_lowbit.FixedOrder``) is timed too: the forward's ``ep_lowbit.route_rows`` over the k routed slots (the shared
  expert runs at home; the counts all-to-all, the BF16 rows and their int32 owner-local ids) and
  ``ret`` (BF16 expert outputs); its straight-through backward keeps what each owner received in the forward, so it
  sends only BF16 ``dE = bf16(w g)`` along the kept routes (``send_ordered``) and returns BF16 dX rows (``ret``).
* native: Megatron-Core's ``MoEAlltoAllTokenDispatcher`` (SkyRL's ``moe_token_dispatcher_type=alltoall``) with
  identity experts that apply the route weight. Forward is preprocess (the counts all-gather), permute, the token
  and probability all-to-alls and the sort by local expert, then the unsort, the combine all-to-all and the
  unpermute; backward is autograd through the same. ``--native nccl`` (or a dispatcher that cannot be built)
  replaces it by plain NCCL collectives with exactly those splits and dtypes.

Replicated gradients:

* IsoExec: once per optimizer step, the trainer's finalizer (``collectives/ep_step_sum``): every MoE layer's router
  and shared-expert FP32 ``main_grad`` (each rank's partial, accumulated over the step's microbatches), one packed
  site per layer of the plan, summed over the EP group in rank order (``ordered_sum``'s owner form: one all-to-all
  of columns, FP32 adds at each column's owner, one all-gather) by ``sum_main_grads`` itself. At EP < world Megatron
  then reduces these tensors once per step as expert tensors over the expert data-parallel group (an FP32
  all-reduce, timed too).
* native: once per step, an NCCL FP32 all-reduce over DP of the native per-rank shard of the same tensors (the
  router whole, the shared expert's 1/TP shard; ``grad_reduce_in_fp32``). Megatron's distributed optimizer
  reduce-scatters instead and all-gathers BF16 parameters after the step, about three quarters of these bytes.

Every timing is the median and p90 over ``--iters`` iterations of the slowest rank's CUDA-event time after a
barrier; ``a2a_ms`` is the part spent inside ``all_to_all_single`` / ``all_gather_into_tensor`` calls. From these the
script projects each arm's communication per optimizer step (``--microbatches``, by default ``--sequences-per-step``
/ DP one-sequence microbatches, x MoE layers x the forward and backward exchange, ``--logprob-passes`` forward-only
passes and the replicated-gradient reductions) and flags every item where IsoExec exceeds native by more than
``--max-ratio``. Rank 0 prints a summary and writes the JSON receipt to ``--output``. ``FABRIC`` (exit 1): on more
than one host, the native exchange at the largest ``--tokens`` moved less than ``--min-native-GBps`` per GPU, so NCCL
is not using the inter-node fabric as configured. ``REVIEW``: at least one flagged item. ``OK`` otherwise. On one host
the receipt says ``"single_host": true`` and the timings are NVLink timings, not the fabric's.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))       # time this checkout's isoexec (its commit is the receipt's git_commit)
CONFIG = ROOT / "isoexec/models/deepseek_v4_1_flash/tests/fixtures/config.json"
#: the GLM-5.3-Flash recipe's step: 96 prompts x 4 samples, one sequence per microbatch (64 per DP6 rank at 3x8 TP4)
SEQUENCES_PER_STEP = 384
DEPLOYMENT = ROOT / "isoexec/models/deepseek_v4_1_flash/deploy/node3x8_gsm8k_lowbit.json"
SINGLE_HOST_NOTE = ("every rank ran on one host: these are intra-node (NVLink) timings and say nothing about the "
                    "inter-node fabric; only a run that spans the allocation's hosts is evidence for it")
HASH_ROUTING_KEYS = ("num_hash_layers", "n_hash_layers", "hash_layers", "num_hash_routed_layers")


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, default=CONFIG, help="model config.json (a checkpoint's or the pinned one)")
    ap.add_argument("--deployment", type=Path, default=DEPLOYMENT,
                    help="the run's declaration (deploy/*.json): the trainer's TP and EP")
    ap.add_argument("--tp", type=int, default=None, help="trainer TP (native: with sequence parallelism; default: "
                                                         "the declaration's)")
    ap.add_argument("--ep", type=int, default=None, help="trainer EP, consecutive ranks (default: the declaration's)")
    ap.add_argument("--tokens", type=int, nargs="+", default=[512, 1536],
                    help="tokens of one DP rank's microbatch (one sequence)")
    ap.add_argument("--sequences-per-step", type=int, default=SEQUENCES_PER_STEP,
                    help="sequences per optimizer step; microbatches per DP rank = this / DP unless --microbatches")
    ap.add_argument("--microbatches", type=int, default=None, help="one-sequence microbatches per DP rank per step")
    ap.add_argument("--logprob-passes", type=int, default=1, help="forward-only passes per step (old log probs)")
    ap.add_argument("--payloads", nargs="+", choices=("bf16", "lowbit"), default=["bf16", "lowbit"],
                    help="IsoExec recipes whose exchange is timed (bf16 always)")
    ap.add_argument("--native", choices=("auto", "megatron", "nccl"), default="auto",
                    help="native arm: Megatron's alltoall dispatcher, or plain NCCL collectives of its splits")
    ap.add_argument("--skew-sigma", type=float, default=0.5,
                    help="lognormal sigma of the expert popularity every rank shares (0: uniform routing)")
    ap.add_argument("--max-ratio", type=float, default=1.10, help="flag items where IsoExec / native exceeds this")
    ap.add_argument("--min-native-GBps", type=float, default=8.0,
                    help="fabric floor for the native exchange at the largest --tokens (multi-host runs only)")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", type=Path, default=None)
    a = ap.parse_args(argv)
    from isoexec.models.deepseek_v4_1_flash import deployment as D

    declared = D.load(a.deployment)
    D.admit(declared)
    a.tp = declared.trainer.tp if a.tp is None else a.tp
    a.ep = declared.trainer.ep if a.ep is None else a.ep
    a.world = declared.ranks
    if "bf16" not in a.payloads:
        a.payloads = ["bf16", *a.payloads]
    return a


# ------------------------------------------------------------------------------------- arithmetic (CPU-tested)
def stats(samples):
    """Median and p90 (nearest rank) of per-iteration milliseconds."""
    s = sorted(float(v) for v in samples)
    if not s:
        raise ValueError("no samples")
    return {"median_ms": statistics.median(s), "p90_ms": s[max(0, math.ceil(0.9 * len(s)) - 1)],
            "min_ms": s[0], "max_ms": s[-1], "iters": len(s)}


def layout(world, tp, ep):
    """Global ranks of every group: TP consecutive, DP strided by TP, EP consecutive blocks, EDP strided by EP."""
    if tp < 1 or world % tp:
        raise ValueError(f"world {world} is not a multiple of TP {tp}")
    if ep < 1 or world % ep:
        raise ValueError(f"world {world} is not a multiple of EP {ep}")
    return {"tp": [list(range(i, i + tp)) for i in range(0, world, tp)],
            "dp": [list(range(t, world, tp)) for t in range(tp)],
            "ep": [list(range(i, i + ep)) for i in range(0, world, ep)],
            "edp": [list(range(e, world, ep)) for e in range(ep)]}


def directed_pairs(groups, hosts):
    """Directed rank pairs inside the groups (self excluded), and how many of them join two hosts."""
    total = cross = 0
    for g in groups:
        for a in g:
            for b in g:
                if a != b:
                    total += 1
                    cross += hosts[a] != hosts[b]
    return {"directed": total, "cross_host": cross}


def home_rows(tokens, tp, tp_rank):
    """Rows a TP rank homes: its contiguous share of the microbatch (native: its sequence-parallel chunk)."""
    return tokens * (tp_rank + 1) // tp - tokens * tp_rank // tp


def default_microbatches(sequences_per_step, dp):
    return -(-sequences_per_step // dp)


def wire(hidden, experts):
    """Bytes per row (and per peer for the counts) each pass sends. ``out`` goes home -> owner along the send splits,
    ``back`` owner -> home along the receive splits."""
    return {"isoexec_forward": {"out": 2 * hidden + 4 + 4, "back": 2 * hidden, "counts": 8},     # row, id, weight
            "isoexec_backward": {"out": 2 * hidden, "back": 2 * hidden + 4, "counts": 0},       # dY; dX, dp
            # low-bit: k routed slots out with an id (the shared expert at home); the STE backward keeps the
            # forward's rows at each owner: dE out, dX back (dp at home)
            "isoexec_lowbit_forward": {"out": 2 * hidden + 4, "back": 2 * hidden, "counts": 8},
            "isoexec_lowbit_backward": {"out": 2 * hidden, "back": 2 * hidden, "counts": 0},
            "native_forward": {"out": 2 * hidden + 4, "back": 2 * hidden, "counts": 8 * experts},
            "native_backward": {"out": 2 * hidden, "back": 2 * hidden + 4, "counts": 0}}


def pass_bytes(spec, send, recv, me, hosts):
    """``(bytes to other ranks, bytes to other hosts)`` of one pass: ``send[p]`` rows out, ``recv[p]`` rows back to
    each peer ``p`` of the group (``hosts`` per group rank), and the counts to every peer."""
    off = xh = 0
    for p in range(len(send)):
        if p == me:
            continue
        b = send[p] * spec["out"] + recv[p] * spec["back"] + spec["counts"]
        off += b
        xh += b if hosts[p] != hosts[me] else 0
    return off, xh


def replicated_bytes(experts, hidden, inter, ep, dp, edp, tp, moe_layers):
    """Elements and bytes each rank sends for the replicated router + shared-expert gradients per step."""
    whole = experts * hidden + 3 * inter * hidden
    native = experts * hidden + 3 * inter * hidden // tp
    return {"isoexec_elements": moe_layers * whole,                      # FP32 main_grad, every MoE layer
            # the owner form: (EP - 1) / EP of the columns out to their owners, the owned columns to every peer
            "isoexec_bytes": 2 * moe_layers * whole * 4 * (ep - 1) // ep,
            "isoexec_edp_elements": moe_layers * whole if edp > 1 else 0,
            "isoexec_edp_bytes": 2 * moe_layers * whole * 4 * (edp - 1) // edp,
            "native_elements": moe_layers * native,
            "native_bytes": 2 * moe_layers * native * 4 * (dp - 1) // dp}     # ring all-reduce


def project(exchange, sums, *, microbatches, moe_layers, logprob_passes):
    """Seconds of communication per optimizer step for each arm, at each microbatch size."""
    out = []
    m_l = microbatches * moe_layers
    iso_sum = (sums["isoexec"]["per_step"]["median_ms"] + sums["isoexec_edp"]["median_ms"]) / 1e3   # once per step
    nat_sum = sums["native"]["median_ms"] / 1e3
    for e in exchange:
        p = {"tokens": e["tokens"]}
        arms = [("isoexec", e["isoexec"], iso_sum), ("native", e["native"], nat_sum)]
        if "isoexec_lowbit" in e:
            arms.insert(1, ("isoexec_lowbit", e["isoexec_lowbit"], iso_sum))
        for arm, x, rs in arms:
            fwd, bwd = x["forward"]["median_ms"], x["backward"]["median_ms"]
            q = {"exchange": m_l * (fwd + bwd) / 1e3, "forward_only_pass": m_l * fwd / 1e3, "replicated_sum": rs}
            q["step"] = q["exchange"] + logprob_passes * q["forward_only_pass"] + q["replicated_sum"]
            p[arm] = q
        p["ratio"] = _ratio(p["isoexec"]["step"], p["native"]["step"])
        if "isoexec_lowbit" in p:
            p["ratio_lowbit"] = _ratio(p["isoexec_lowbit"]["step"], p["native"]["step"])
        out.append(p)
    return out


def _ratio(iso, nat):
    return iso / nat if nat > 0 else None


def compare(exchange, projection, max_ratio):
    """Every compared item, IsoExec beside native; ``flag`` when IsoExec exceeds native by more than ``max_ratio``
    (or native has no such traffic at all)."""
    rows = []

    def add(item, iso, nat, unit):
        r = _ratio(iso, nat)
        rows.append({"item": item, "unit": unit, "isoexec": iso, "native": nat, "ratio": r,
                     "flag": (r > max_ratio) if r is not None else iso > 0})

    for e in exchange:
        t, i, n = e["tokens"], e["isoexec"], e["native"]
        add(f"exchange_forward@{t}", i["forward"]["median_ms"], n["forward"]["median_ms"], "ms per MoE layer")
        add(f"exchange_backward@{t}", i["backward"]["median_ms"], n["backward"]["median_ms"], "ms per MoE layer")
        add(f"exchange_layer@{t}", i["forward"]["median_ms"] + i["backward"]["median_ms"],
            n["forward"]["median_ms"] + n["backward"]["median_ms"], "ms per MoE layer")
        if "isoexec_lowbit" in e:
            add(f"exchange_forward_lowbit@{t}", e["isoexec_lowbit"]["forward"]["median_ms"],
                n["forward"]["median_ms"], "ms per MoE layer")
            add(f"exchange_backward_lowbit@{t}", e["isoexec_lowbit"]["backward"]["median_ms"],
                n["backward"]["median_ms"], "ms per MoE layer")
        for phase in ("forward", "backward"):          # the collectives alone, without each arm's local work
            if "a2a_median_ms" in i[phase] and "a2a_median_ms" in n[phase]:
                add(f"exchange_{phase}_a2a@{t}", i[phase]["a2a_median_ms"], n[phase]["a2a_median_ms"],
                    "ms in collectives per MoE layer")
    p0 = projection[0]
    add("replicated_grads_per_step", p0["isoexec"]["replicated_sum"], p0["native"]["replicated_sum"], "s per step")
    for p in projection:
        add(f"projected_step@{p['tokens']}", p["isoexec"]["step"], p["native"]["step"], "s per step")
        if "isoexec_lowbit" in p:
            add(f"projected_step_lowbit@{p['tokens']}", p["isoexec_lowbit"]["step"], p["native"]["step"],
                "s per step")
    return rows


def verdict(compared, exchange, *, single_host, min_native_gbps, max_ratio):
    largest = max(exchange, key=lambda e: e["tokens"])
    gbps = largest["native"]["GBps"]
    fabric_ok = None if single_host else gbps >= min_native_gbps
    flags = [c["item"] for c in compared if c["flag"]]
    result = "FABRIC" if fabric_ok is False else ("REVIEW" if flags else "OK")
    return {"result": result, "flags": flags, "ratio_bound": max_ratio, "fabric_ok": fabric_ok,
            "native_exchange_GBps": gbps, "native_exchange_tokens": largest["tokens"],
            "min_native_GBps": min_native_gbps,
            "single_host": single_host}


# ------------------------------------------------------------------------------------------------ model shapes
def model_shapes(path):
    """MoE geometry from the config through the model's own validation (``ced_geometry``)."""
    from isoexec.models.deepseek_v4_1_flash.config import ced_geometry

    raw = json.loads(Path(path).read_text())
    text = raw["text_config"]
    hashed = {k: text[k] for k in HASH_ROUTING_KEYS if text.get(k)}
    if hashed:
        raise SystemExit(f"{path}: hash-routed MoE rows {hashed}: this preflight models learned routing only")
    cfg = ced_geometry(raw, native=False)
    rows = [k.layer for k in cfg.kinds]          # EncoderBlock and DecoderBlock: every row holds MoEWeights
    return cfg, {"config": str(path), "hidden": cfg.hidden_size, "experts": cfg.n_routed_experts,
                 "top_k": cfg.num_experts_per_tok, "shared_experts": cfg.n_shared_experts,
                 "moe_intermediate": cfg.moe_intermediate_size, "attention_heads": cfg.num_attention_heads,
                 "moe_layers": len(rows), "moe_rows": rows, "hash_routed_rows": [],
                 "engram_rows": [k.layer for k in cfg.kinds if k.engram is not None],
                 "router": f"{cfg.scoring_func} / {cfg.topk_method}, learned on every row",
                 "excluded": dict(cfg.excluded)}


def isoexec_admission(cfg, tp, ep, dp):
    """Whether the V4.1 definition at this commit admits the trainer layout (``admission.admit``)."""
    from isoexec.models.deepseek_v4_1_flash.admission import Refusal, admit
    from isoexec.schema import Axis, Placement

    placement = Placement(tp=Axis(tp, 0), ep=Axis(ep, 0), dp=Axis(dp, 0), pp=Axis(1, 0),
                          etp=Axis(1 if ep > 1 else tp, 0), cp=Axis(1, 0), side="trainer", leaves=8)
    try:
        admit(cfg, placement, "v41_trainer_ep_preflight")
    except Refusal as exc:
        return {"admitted": False, "code": exc.code, "refusal": str(exc)}
    return {"admitted": True}


def git_commit():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except Exception:          # no git on the node: the receipt records None
        return None


# ------------------------------------------------------------------------------------------------- GPU section
class CommClock:
    """Brackets every ``all_to_all_single`` and ``all_gather_into_tensor`` call with CUDA events on the calling
    stream: both arms reach them through the ``torch.distributed`` attribute, except Megatron's counts all-gather,
    which goes through the alias ``tensor_parallel.mappings`` binds at import."""

    NAMES = ("all_to_all_single", "all_gather_into_tensor")

    def __init__(self):
        self.events, self.saved = [], []

    def _sites(self):
        import torch.distributed as dist

        sites = [(dist, name) for name in self.NAMES]
        try:
            from megatron.core.tensor_parallel import mappings
            sites.append((mappings, "dist_all_gather_func"))
        except Exception:          # no Megatron: the NCCL form calls torch.distributed only
            pass
        return sites

    def __enter__(self):
        import torch

        for module, name in self._sites():
            orig = getattr(module, name)
            self.saved.append((module, name, orig))

            def clocked(*args, _orig=orig, **kwargs):
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                out = _orig(*args, **kwargs)
                e.record()
                self.events.append((s, e))
                return out

            setattr(module, name, clocked)
        return self

    def __exit__(self, *exc):
        for module, name, orig in reversed(self.saved):
            setattr(module, name, orig)
        self.saved = []

    def take(self):
        ms = sum(s.elapsed_time(e) for s, e in self.events)
        self.events = []
        return ms


def timed(fn, a, *, pre=None, clock=None, warmup=None, iters=None):
    """``fn(pre())`` timed with CUDA events after a barrier; per iteration the slowest rank's time. Returns
    ``stats`` (and the a2a part when ``clock`` brackets the collectives)."""
    import torch
    import torch.distributed as dist

    warmup = a.warmup if warmup is None else warmup
    iters = a.iters if iters is None else iters
    for _ in range(warmup):
        fn(pre() if pre else None)
    torch.cuda.synchronize()
    if clock:
        clock.take()
    total, comm = [], []
    for _ in range(iters):
        state = pre() if pre else None
        torch.cuda.synchronize()
        dist.barrier(device_ids=[torch.cuda.current_device()])
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        if clock:
            clock.take()
        start.record()
        fn(state)
        end.record()
        torch.cuda.synchronize()
        total.append(start.elapsed_time(end))
        comm.append(clock.take() if clock else 0.0)
    t = torch.tensor([total, comm], device="cuda", dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    out = stats(t[0].tolist())
    if clock:
        c = stats(t[1].tolist())
        out["a2a_median_ms"], out["a2a_p90_ms"] = c["median_ms"], c["p90_ms"]
    return out


def worst(value, group=None):
    import torch
    import torch.distributed as dist

    t = torch.tensor([value], device="cuda", dtype=torch.int64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
    return int(t)


def synth_routing(a, shapes, rows, rank, tokens):
    """``(ids [rows, k] ascending, weights [rows, k] FP32)``: Gumbel top-k over one popularity every rank shares."""
    import torch

    E, k = shapes["experts"], shapes["top_k"]
    pop = torch.randn(E, generator=torch.Generator().manual_seed(a.seed)) * a.skew_sigma
    g = torch.Generator().manual_seed(a.seed * 1000003 + rank * 7919 + tokens)
    u = torch.rand(rows, E, generator=g).clamp_(1e-12, 1 - 1e-7)
    ids = (pop - torch.log(-torch.log(u))).topk(k, dim=1).indices.sort(dim=1).values
    w = torch.rand(rows, k, generator=g) + 0.5
    return ids, (w / w.sum(1, keepdim=True) * 1.5).float()


def te_permute_fusion():
    """Whether Transformer Engine's fused permute is importable (the DeepSeek V4 bridge sets
    ``moe_permute_fusion=True``; Megatron refuses that flag without these kernels)."""
    try:
        from megatron.core.transformer.moe import moe_utils
    except Exception:          # no Megatron: the NCCL form runs
        return False
    names = ("fused_permute", "fused_permute_with_probs", "fused_sort_chunks_by_index",
             "fused_sort_chunks_by_index_with_probs", "fused_unpermute")
    return all(getattr(moe_utils, n, None) is not None for n in names)


def build_native(a, shapes, tp, ep, ep_rank, ep_group, fusion):
    """Megatron-Core's alltoall dispatcher at ETP 1 (SkyRL's ``moe_token_dispatcher_type=alltoall``)."""
    import torch
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
    from megatron.core.transformer.transformer_config import TransformerConfig

    H, E, I = shapes["hidden"], shapes["experts"], shapes["moe_intermediate"]
    conf = TransformerConfig(
        num_layers=1, hidden_size=H, num_attention_heads=shapes["attention_heads"], ffn_hidden_size=I,
        moe_ffn_hidden_size=I, moe_shared_expert_intermediate_size=I * shapes["shared_experts"], num_moe_experts=E,
        moe_router_topk=shapes["top_k"], moe_token_dispatcher_type="alltoall", moe_router_dtype="fp32",
        moe_grouped_gemm=True, moe_permute_fusion=fusion, tensor_model_parallel_size=tp, sequence_parallel=tp > 1,
        expert_model_parallel_size=ep, expert_tensor_parallel_size=1, bf16=True, params_dtype=torch.bfloat16,
        add_bias_linear=False)
    pgc = ProcessGroupCollection()
    pgc.ep, pgc.tp_ep, pgc.expt_tp = ep_group, ep_group, None     # ETP 1: the expert TP x EP group is the EP group
    per = E // ep
    return MoEAlltoAllTokenDispatcher(per, list(range(ep_rank * per, (ep_rank + 1) * per)), conf, pg_collection=pgc)


def exchange(a, shapes, ctx, tokens):
    """One MoE layer's EP traffic for a microbatch of ``tokens`` per DP rank, on both arms."""
    import torch
    import torch.distributed as dist
    from isoexec.ops.moe import ep_fixed_order as epf

    dev = torch.device("cuda", torch.cuda.current_device())
    H, E = shapes["hidden"], shapes["experts"]
    rank, tp, ep, ep_group = ctx["rank"], ctx["tp"], ctx["ep"], ctx["ep_group"]
    ep_rank = rank % ep
    T = home_rows(tokens, tp, rank % tp)
    ids, w = synth_routing(a, shapes, T, rank, tokens)

    # IsoExec: ids [T, k + 1] ascending, the shared expert (id E) last, computed at home
    comm = epf.DistComm(ep_group)
    emap = epf.ExpertMap.contiguous(E, ep)
    owner_tab, local_tab = emap.tables(comm.rank, dev)
    ids_ext = torch.cat((ids, torch.full((T, 1), E, dtype=ids.dtype)), 1).to(dev)
    probs_ext = torch.cat((w, torch.ones(T, 1)), 1).to(dev)
    x = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
    rt0 = epf._plan_routes(ids_ext, owner_tab, comm)
    send, recv = list(rt0.send), list(rt0.recv)
    n = sum(recv)
    roots = torch.randn(n, H, device=dev, dtype=torch.bfloat16)
    dy = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
    l_dx = torch.randn(n, H, device=dev, dtype=torch.bfloat16)
    l_dp = torch.randn(n, device=dev, dtype=torch.float32)

    def iso_forward(_):                     # ep.py's _exchange_forward without the router and the experts
        rt = epf._plan_routes(ids_ext, owner_tab, comm)
        lids = local_tab.index_select(0, ids_ext.reshape(-1)).int()
        epf.dispatch_all(rt, comm, x, lids, probs_ext.reshape(-1))
        epf.ret(rt, comm, roots)
        return rt

    def iso_backward(rt):
        epf.dispatch_rows(rt, comm, dy)
        epf.ret(rt, comm, l_dx)
        epf.ret(rt, comm, l_dp)

    # low-bit: ep_lowbit.route_rows over the k routed slots (all live here), the outputs back; the STE backward
    # forms dE = bf16(w g) at home (lowbit_training.expert_grad) and sends it along the kept routes, dX back
    ids_k, w_k = ids.to(dev), w.to(dev)
    lid1 = (local_tab.index_select(0, ids_k.reshape(-1)) + 1).to(torch.int32)
    rtk0 = epf._plan_routes(ids_k, owner_tab, comm)
    ksend, krecv = list(rtk0.send), list(rtk0.recv)
    nk = sum(krecv)
    roots_k = torch.randn(nk, H, device=dev, dtype=torch.bfloat16)
    l_dx_k = torch.randn(nk, H, device=dev, dtype=torch.bfloat16)

    def low_forward(_):
        rt = epf._plan_routes(ids_k, owner_tab, comm)
        epf.dispatch_all(rt, comm, x, lid1)
        epf.ret(rt, comm, roots_k)
        return rt

    def low_backward(rt):
        tok = torch.div(rt.order, rt.S, rounding_mode="floor")
        dE = torch.mul(dy.index_select(0, tok).float(), w_k.reshape(-1).index_select(0, rt.order).view(-1, 1))
        epf.send_ordered(rt, comm, dE.to(torch.bfloat16))
        epf.ret(rt, comm, l_dx_k)

    # native: the same routing as a [T, E] map; its splits are IsoExec's without the shared slot at home
    nsend, nrecv = list(send), list(recv)
    nsend[ep_rank] -= T
    nrecv[ep_rank] -= T
    routing_map = torch.zeros(T, E, dtype=torch.bool).scatter_(1, ids, True).to(dev)
    probs = torch.zeros(T, E).scatter_(1, ids, w).to(dev)
    gy = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
    native_fwd = native_bwd_pre = None
    if ctx["native_impl"] == "megatron":
        disp = ctx["dispatcher"]

        def native_fwd(_):
            h = x.detach().requires_grad_(True)
            p = probs.detach().requires_grad_(True)
            tok, pr = disp.dispatch_preprocess(h, routing_map, p)
            tok, pr = disp.token_dispatch(tok, pr)
            tok, _, pr = disp.dispatch_postprocess(tok, pr)
            y = disp.combine_preprocess(tok * pr.unsqueeze(-1).to(tok.dtype))
            return disp.combine_postprocess(disp.token_combine(y))

        native_bwd_pre = lambda: native_fwd(None)        # noqa: E731
        native_bwd = lambda out: out.backward(gy)        # noqa: E731
    else:
        n_in = sum(nsend)
        n_out = sum(nrecv)
        cnt = torch.zeros(E, device=dev, dtype=torch.int64)
        cnt_all = torch.empty(ep * E, device=dev, dtype=torch.int64)
        t_out = torch.randn(n_in, H, device=dev, dtype=torch.bfloat16)
        p_out = torch.randn(n_in, device=dev, dtype=torch.float32)
        t_back = torch.randn(n_out, H, device=dev, dtype=torch.bfloat16)
        p_back = torch.randn(n_out, device=dev, dtype=torch.float32)

        def a2a(src, out_splits, in_splits):
            dst = src.new_empty((sum(out_splits),) + tuple(src.shape[1:]))
            dist.all_to_all_single(dst, src, out_splits, in_splits, group=ep_group)

        def native_fwd(_):
            dist.all_gather_into_tensor(cnt_all, cnt, group=ep_group)
            a2a(t_out, nrecv, nsend)
            a2a(p_out, nrecv, nsend)
            a2a(t_back, nsend, nrecv)

        def native_bwd(_):
            a2a(t_out, nrecv, nsend)
            a2a(t_back, nsend, nrecv)
            a2a(p_back, nsend, nrecv)

    hosts = [ctx["hosts"][g] for g in ctx["ep_ranks"]]
    out = {"tokens": tokens}
    with CommClock() as clock:
        rt = iso_forward(None)
        out["isoexec"] = {"forward": timed(iso_forward, a, clock=clock),
                          "backward": timed(iso_backward, a, pre=lambda: rt, clock=clock)}
        if "lowbit" in a.payloads:
            rtk = low_forward(None)
            out["isoexec_lowbit"] = {"forward": timed(low_forward, a, clock=clock),
                                     "backward": timed(low_backward, a, pre=lambda: rtk, clock=clock)}
        out["native"] = {"forward": timed(native_fwd, a, clock=clock),
                         "backward": timed(native_bwd, a, pre=native_bwd_pre, clock=clock)}
    w8 = wire(H, E)
    spec = {"isoexec": (w8["isoexec_forward"], w8["isoexec_backward"]),
            "isoexec_lowbit": (w8["isoexec_lowbit_forward"], w8["isoexec_lowbit_backward"]),
            "native": (w8["native_forward"], w8["native_backward"])}
    for arm, splits in (("isoexec", (send, recv)), ("isoexec_lowbit", (ksend, krecv)), ("native", (nsend, nrecv))):
        if arm not in out:
            continue
        for phase, pass_spec in zip(("forward", "backward"), spec[arm]):
            off, xh = pass_bytes(pass_spec, *splits, ep_rank, hosts)
            out[arm][phase].update(bytes_off_rank=worst(off), bytes_cross_host=worst(xh))
        if "backward" in out[arm]:
            o = out[arm]
            layer = o["forward"]["median_ms"] + o["backward"]["median_ms"]
            o["layer_ms"] = layer
            o["GBps"] = (o["forward"]["bytes_off_rank"] + o["backward"]["bytes_off_rank"]) / layer / 1e6
    # routing load: home rows, routed rows (shared slot excluded), owner rows, expert and rank imbalance
    per_expert = torch.bincount(ids.reshape(-1), minlength=E).to(dev)
    dist.all_reduce(per_expert, group=ep_group)
    owner_rows = torch.tensor([sum(nrecv)], device=dev, dtype=torch.float64)
    every = [torch.empty_like(owner_rows) for _ in range(ep)]
    dist.all_gather(every, owner_rows, group=ep_group)
    every = torch.cat(every)
    out["routing"] = {"home_rows_max": worst(T), "routed_rows_max": worst(sum(nsend)),
                      "owner_rows_max": worst(sum(nrecv)),
                      "expert_load_max_over_mean": float(per_expert.max() / per_expert.float().mean()),
                      "owner_rows_max_over_mean": float(every.max() / every.mean())}
    return out


def replicated_sums(a, shapes, ctx):
    """IsoExec's per-step ordered EP sum as the trainer's finalizer runs it (``ep_step_sum``: the plan's sites over
    every MoE layer's router and shared-expert FP32 ``main_grad``, then ``sum_main_grads``) and, at EP < world, the
    per-step EDP all-reduce; native's per-step DP all-reduce."""
    import torch
    import torch.distributed as dist
    from isoexec.ops.collectives import ep_step_sum

    H, E, I, L = shapes["hidden"], shapes["experts"], shapes["moe_intermediate"], shapes["moe_layers"]
    tp, ep, dp, edp = ctx["tp"], ctx["ep"], ctx["dp"], ctx["edp"]
    iters = max(3, a.iters // 2)

    def per_step_ep_sum():
        module, params = torch.nn.Module(), torch.nn.ParameterList()
        for _ in range(L):                       # router [E, H]; shared w1, w3 [I, H] and w2 [H, I]
            for shape in ((E, H), (I, H), (I, H), (H, I)):
                p = torch.nn.Parameter(torch.empty(shape, device="meta", dtype=torch.bfloat16))
                p.main_grad = torch.randn(shape, device="cuda", dtype=torch.float32) * 1e-6
                params.append(p)
        module.params = params
        ep_step_sum.register(list(params), ctx["ep_group"])
        plan = ep_step_sum.plan([module])
        if plan.mode != ep_step_sum.PER_STEP:
            raise RuntimeError(f"the per-step EP sum did not resolve: {plan}")
        timing = timed(lambda _: ep_step_sum.sum_main_grads(plan.sites), a, warmup=1, iters=iters)
        record = {"sites": len(plan.sites), "elements": plan.elements}
        for p in params:
            del p.main_grad
        return timing, record

    def allreduce(group, size, elements):
        if size == 1:
            return {"median_ms": 0.0, "p90_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0, "iters": 0}
        grads = [torch.randn(elements, device="cuda", dtype=torch.float32) * 1e-6 for _ in range(L)]
        return timed(lambda _: [dist.all_reduce(t, group=group) for t in grads], a, warmup=1, iters=iters)

    per_step, plan = per_step_ep_sum()
    torch.cuda.empty_cache()
    edp_stats = allreduce(ctx["edp_group"], edp, E * H + 3 * I * H)
    torch.cuda.empty_cache()
    nat = allreduce(ctx["dp_group"], dp, E * H + 3 * I * H // tp)
    torch.cuda.empty_cache()
    b = replicated_bytes(E, H, I, ep, dp, edp, tp, L)
    return {"isoexec": {"per_step": per_step, "group": ep, **plan, "bytes_off_rank": b["isoexec_bytes"],
                        "cadence": "once per optimizer step (the trainer's finalizer: ep_step_sum.sum_main_grads)",
                        "dtypes": "FP32 main_grad: router [E, H], shared w1 / w3 [I, H] and w2 [H, I]; one site "
                                  "per MoE layer, ordered_sum's owner form"},
            "isoexec_edp": dict(edp_stats, group=edp, elements=b["isoexec_edp_elements"],
                                bytes_off_rank=b["isoexec_edp_bytes"], cadence="once per step"),
            "native": dict(nat, group=dp, elements=b["native_elements"], bytes_off_rank=b["native_bytes"],
                           cadence="once per step", dtype="FP32 (grad_reduce_in_fp32)")}


def rank_info():
    import torch

    dev = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev)
    uuid = getattr(props, "uuid", None)
    return {"host": socket.gethostname(), "local_rank": int(os.environ.get("LOCAL_RANK", 0)), "device": dev,
            "gpu": props.name, "gpu_uuid": None if uuid is None else f"GPU-{uuid}",
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}


def main(argv=None):
    a = parse(argv)
    started = time.time()
    import torch
    import torch.distributed as dist

    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != a.world and a.ep > world:
        raise SystemExit(f"{world} ranks run, {a.deployment.name} declares {a.world}: pass --ep for this world")
    tp, ep = a.tp, a.ep
    cfg, shapes = model_shapes(a.config)
    groups = layout(world, tp, ep)
    if ep < 2 or shapes["experts"] % ep:
        raise SystemExit(f"EP {ep}: needs EP >= 2 dividing the {shapes['experts']} routed experts")
    dp, edp = world // tp, world // ep
    microbatches = a.microbatches or default_microbatches(a.sequences_per_step, dp)

    ranks = [None] * world
    dist.all_gather_object(ranks, dict(rank_info(), rank=rank))
    hosts = [r["host"] for r in ranks]
    single_host = len(set(hosts)) == 1

    def new_groups(kind, size):
        if size == world:
            return [dist.group.WORLD]
        return [dist.new_group(g) for g in groups[kind]] if size > 1 else [None] * len(groups[kind])

    ep_groups, dp_groups, edp_groups = new_groups("ep", ep), new_groups("dp", dp), new_groups("edp", edp)
    ctx = {"rank": rank, "tp": tp, "ep": ep, "dp": dp, "edp": edp, "hosts": hosts,
           "ep_group": ep_groups[rank // ep], "ep_ranks": groups["ep"][rank // ep],
           "dp_group": dp_groups[rank % tp], "edp_group": edp_groups[rank % ep]}

    native_note = None
    ctx["native_impl"] = "nccl"
    fusion = torch.tensor([te_permute_fusion()], device="cuda", dtype=torch.int32)
    dist.all_reduce(fusion, op=dist.ReduceOp.MIN)
    fusion = bool(fusion)
    if a.native in ("auto", "megatron"):
        try:
            ctx["dispatcher"] = build_native(a, shapes, tp, ep, rank % ep, ctx["ep_group"], fusion)
            ctx["native_impl"] = "megatron"
        except Exception as exc:          # recorded in the receipt; --native megatron refuses instead
            if a.native == "megatron":
                raise
            native_note = f"Megatron dispatcher not built ({type(exc).__name__}: {exc}); plain NCCL of its splits"
    ok = torch.tensor([ctx["native_impl"] == "megatron"], device="cuda", dtype=torch.int32)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    if not bool(ok) and ctx["native_impl"] == "megatron":
        ctx["native_impl"] = "nccl"
        native_note = "Megatron dispatcher not built on every rank; plain NCCL of its splits"

    try:
        import megatron.core as mcore
        mcore_version = getattr(mcore, "__version__", None)
    except Exception:
        mcore_version = None
    permute = ("fused permute, as the V4 bridge sets" if fusion else
               "unfused permute: Transformer Engine's fused permute is not importable here, the V4 bridge fuses it")
    native_desc = (f"megatron.core {mcore_version} MoEAlltoAllTokenDispatcher (ETP 1, sequence_parallel={tp > 1}, "
                   f"{permute})" if ctx["native_impl"] == "megatron" else
                   "plain NCCL: counts all_gather_into_tensor, token/probability all_to_all_single with the "
                   "dispatcher's splits and dtypes")

    record = {
        "script": "scripts/v41_trainer_ep_preflight.py", "git_commit": git_commit(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "single_host": single_host, **({"single_host_note": SINGLE_HOST_NOTE} if single_host else {}),
        "deployment": a.deployment.name, "world": world, "nodes": len(set(hosts)), "tp": tp, "dp": dp, "ep": ep,
        "edp": edp, "etp": 1,
        "native_sequence_parallel": tp > 1, "isoexec_admission": isoexec_admission(cfg, tp, ep, dp),
        "model": shapes, "microbatches": microbatches, "sequences_per_step": a.sequences_per_step,
        "logprob_passes": a.logprob_passes, "payloads": a.payloads,
        "routing": {"skew_sigma": a.skew_sigma, "seed": a.seed,
                    "model": "Gumbel top-k over one lognormal expert popularity shared by every rank"},
        "native_impl": native_desc, "native_permute_fusion": fusion,
        **({"native_note": native_note} if native_note else {}),
        "env": {"torch": torch.__version__, "nccl": ".".join(str(v) for v in torch.cuda.nccl.version()),
                "megatron_core": mcore_version, "cuda": torch.version.cuda,
                "NCCL": {k: v for k, v in sorted(os.environ.items()) if k.startswith("NCCL_")}},
        "ranks": ranks,
        "pairs": {kind: directed_pairs(groups[kind], hosts) for kind in ("ep", "dp", "tp", "edp")},
    }
    record["exchange"] = []
    for t in a.tokens:
        e = exchange(a, shapes, ctx, t)
        record["routing"][str(t)] = e.pop("routing")
        record["exchange"].append(e)
    record["replicated_grads"] = sums = replicated_sums(a, shapes, ctx)
    record["projection_s"] = project(record["exchange"], sums, microbatches=microbatches,
                                     moe_layers=shapes["moe_layers"], logprob_passes=a.logprob_passes)
    record["items"] = compare(record["exchange"], record["projection_s"], a.max_ratio)
    record["verdict"] = verdict(record["items"], record["exchange"], single_host=single_host,
                                min_native_gbps=a.min_native_GBps, max_ratio=a.max_ratio)
    record["elapsed_s"] = round(time.time() - started, 1)
    if rank == 0:
        report(record, a)
    dist.barrier(device_ids=[local])
    dist.destroy_process_group()
    if record["verdict"]["result"] == "FABRIC":
        raise SystemExit(1)


def _ms(t):
    return f"{t['median_ms']:.3f} (p90 {t['p90_ms']:.3f}) ms"


def _mib(*passes):
    return f"{sum(t['bytes_off_rank'] for t in passes) / 2**20:.1f} MiB"


def report(r, a):
    P = "[V41-EP-PREFLIGHT]"
    adm, pairs = r["isoexec_admission"], r["pairs"]["ep"]
    print(f"{P} world {r['world']} on {r['nodes']} host(s) (TP {r['tp']} / DP {r['dp']} / EP {r['ep']} / "
          f"EDP {r['edp']}), {r['model']['moe_layers']} MoE layers, {r['microbatches']} microbatches per DP rank per "
          f"step; EP pairs {pairs['directed']} ({pairs['cross_host']} cross-host); native {r['native_impl']}",
          flush=True)
    if not adm["admitted"]:
        print(f"{P} note: the V4.1 definition at this commit refuses this layout ({adm['refusal']})", flush=True)
    if r["single_host"]:
        print(f"{P} single host: {SINGLE_HOST_NOTE}", flush=True)
    for e in r["exchange"]:
        i, n, rt = e["isoexec"], e["native"], r["routing"][str(e["tokens"])]
        line = (f"{P} exchange per MoE layer, {e['tokens']} tokens/microbatch (home {rt['home_rows_max']}, routed "
                f"{rt['routed_rows_max']}, owner {rt['owner_rows_max']} = {rt['owner_rows_max_over_mean']:.2f}x mean): "
                f"IsoExec {_mib(i['forward'], i['backward'])}, fwd {_ms(i['forward'])} + bwd {_ms(i['backward'])} = "
                f"{i['GBps']:.1f} GB/s; native {_mib(n['forward'], n['backward'])}, fwd {_ms(n['forward'])} + bwd "
                f"{_ms(n['backward'])} = {n['GBps']:.1f} GB/s")
        if "isoexec_lowbit" in e:
            f, g = e["isoexec_lowbit"]["forward"], e["isoexec_lowbit"]["backward"]
            line += f"; IsoExec low-bit {_mib(f, g)}, fwd {_ms(f)} + STE bwd {_ms(g)}"
        print(line, flush=True)
    s = r["replicated_grads"]
    i, d, n = s["isoexec"], s["isoexec_edp"], s["native"]
    print(f"{P} replicated grads per step: IsoExec ordered EP{i['group']} sum of {i['sites']} sites "
          f"({i['elements'] / 1e6:.0f}M FP32) {i['bytes_off_rank'] / 2**30:.2f} GiB in {_ms(i['per_step'])}, EDP"
          f"{d['group']} all_reduce {d['median_ms']:.1f} ms; native DP{n['group']} all_reduce "
          f"{n['bytes_off_rank'] / 2**30:.2f} GiB in {_ms(n)}", flush=True)
    for p in r["projection_s"]:
        i, n = p["isoexec"], p["native"]
        ratio = f"{p['ratio']:.3f}" if p["ratio"] is not None else "n/a (native has no such traffic)"
        line = (f"{P} projected per step at {p['tokens']} tokens/microbatch: IsoExec {i['step']:.2f} s (F+B exchange "
                f"{i['exchange']:.2f} + {a.logprob_passes} logprob pass {i['forward_only_pass']:.2f} + replicated sum "
                f"{i['replicated_sum']:.2f}), native "
                f"{n['step']:.2f} s (F+B exchange {n['exchange']:.2f} + {a.logprob_passes} logprob pass "
                f"{n['forward_only_pass']:.2f} + all_reduce {n['replicated_sum']:.2f}); IsoExec/native {ratio}")
        if p.get("ratio_lowbit") is not None:
            line += f" (low-bit {p['ratio_lowbit']:.3f})"
        print(line, flush=True)
    v = r["verdict"]
    fabric = ("fabric not judged on one host" if v["fabric_ok"] is None else
              f"native exchange {v['native_exchange_GBps']:.1f} GB/s at {v['native_exchange_tokens']} tokens "
              f"(floor {v['min_native_GBps']:g})")
    print(f"{P} verdict {v['result']}: {fabric}; flagged above {v['ratio_bound']:g}x: "
          f"{', '.join(v['flags']) if v['flags'] else 'none'}", flush=True)
    if a.output is not None:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(r, indent=1) + "\n")
        print(f"{P} wrote {a.output} ({r['elapsed_s']} s)", flush=True)


if __name__ == "__main__":
    main()
