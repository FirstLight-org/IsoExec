"""Expert tensor parallelism with expert parallelism (EP>1, ETP>1) on SM90: the Qwen3.5-MoE layer over Megatron meshes.

Claim: with each owned expert's fc1 split by columns and its fc2 by rows over Megatron's expert-tensor group
(``nn.MoE._install_expert_tensor_owner``: the owner group gathers its routes, every member folds its ``leaves // ETP``
fc2 leaves, the fixed tree finishes over the group, and the backward finishes fc1's input-gradient leaf tree the same
way), every value the routed region computes has the bits of the 1-GPU (EP=1, TP=1) trainer program:

* forward rows of the full layer (shared expert included), with and without grad, and the router scores;
* for the routed region (the same layer without its shared expert, through the same ``nn.MoE`` binding, SP seams
  included): forward rows, router scores, the input gradient, the router weight gradient (per data shard) and every
  expert weight gradient. An expert's owner group serves every data shard of its expert-DP replica in one grouped
  GEMM, so its gradient is compared with the 1-GPU gradient over those shards concatenated in Megatron rank order
  (data shard, then TP slice), which is the order the group feeds its routes in;
* the full layer's input and weight gradients at ETP>1 equal the same layout's at ETP=1 (``sibling``) bit for bit:
  splitting experts changes no backward bit. (At TP>1 both differ from 1 GPU through the shared expert's dense TP
  backward, a tree of BF16 partials that is not ETP's; compare prints the count.)
* backward is deterministic (two steps), and the trainer->engine weight stream (``IsoExecWeightSource.iter_full``)
  yields every expert and dense tensor at its full shape, identical to the unsharded tensor.

Geometry: one Qwen3.5-35B-A3B MoE layer (H 2048, I 512, gated shared expert 512, softmax-renorm routing, weights after
fc2) with 16 experts top 4. Meshes are Megatron's ``RankGenerator`` (dense ``tp-cp-ep-dp-pp``; experts ``tp=ETP``).

Modes (each writes ``<out>/<name>/rank<r>.pt``):

* ``ref``      -- 1 process: per data shard, and per concatenated shard range a layout's expert-DP replica serves.
* ``layout``   -- ``torchrun --nproc-per-node N ep_etp_matrix_gpu.py layout NAME OUT`` (one GPU per rank, NCCL).
* ``compare``  -- ``python ep_etp_matrix_gpu.py compare OUT``: one line per layout and a summary.
* ``suite``    -- ``python ep_etp_matrix_gpu.py suite OUT``: ref, every layout that fits the visible GPUs, compare;
                  exit 0 iff all that ran passed.
"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ep_matrix_gpu as base  # noqa: E402  (the EP battery's fixture, seeds and inputs)

SITE = base.SITE
EXPERTS, TOP_K = base.EXPERTS, base.TOP_K
MAX_SHARDS = 8
STEPS = 2
ROLES = {"gate": 0, "up": 0, "down": 1}  # the ETP axis of each expert role (fc1 columns, fc2 rows)

#: name -> (world, tp, cp, ep, etp, sp, sibling). ``sibling`` is the ETP=1 layout of the same dense/EP mesh.
LAYOUTS: dict[str, tuple[int, int, int, int, int, bool, str | None]] = {
    # 4 GPUs
    "t_tp2_dp2_ep2_etp1_sp": (4, 2, 1, 2, 1, True, None),
    "t_tp2_dp2_ep2_etp2_sp": (4, 2, 1, 2, 2, True, "t_tp2_dp2_ep2_etp1_sp"),      # TP2-SP, EP2, ETP2, DP2
    "t_tp4_ep2_etp1_sp": (4, 4, 1, 2, 1, True, None),
    "t_tp4_ep2_etp2_sp": (4, 4, 1, 2, 2, True, "t_tp4_ep2_etp1_sp"),              # TP4-SP, EP2, ETP2
    "t_tp1_dp4_ep2_etp1": (4, 1, 1, 2, 1, False, None),
    "t_tp1_dp4_ep2_etp2": (4, 1, 1, 2, 2, False, "t_tp1_dp4_ep2_etp1"),           # ETP > TP
    # 8 GPUs
    "t_tp4_dp2_ep2_etp1_sp": (8, 4, 1, 2, 1, True, None),
    "t_tp4_dp2_ep2_etp4_sp": (8, 4, 1, 2, 4, True, "t_tp4_dp2_ep2_etp1_sp"),      # ETP4
    "t_tp2_dp4_ep2_etp1": (8, 2, 1, 2, 1, False, None),
    "t_tp2_dp4_ep2_etp4": (8, 2, 1, 2, 4, False, "t_tp2_dp4_ep2_etp1"),           # ETP4 > TP2
    "t_tp2_dp4_ep4_etp2_sp": (8, 2, 1, 4, 2, True, None),                         # EP4 x ETP2
    "t_tp1_dp8_ep2_etp2": (8, 1, 1, 2, 2, False, None),                           # expert DP 2
}


# ------------------------------------------------------------------------------------------------ mesh
def mesh(world: int, tp: int, cp: int, ep: int, etp: int):
    from megatron.core.parallel_state import RankGenerator

    dp = world // (tp * cp)
    assert tp * cp * dp == world and (tp * cp * dp) % (etp * ep) == 0 and EXPERTS % ep == 0
    dense = RankGenerator(tp=tp, ep=1, dp=dp, pp=1, cp=cp, order="tp-cp-ep-dp-pp")
    expert = RankGenerator(tp=etp, ep=ep, dp=world // (etp * ep), pp=1, cp=1, order="tp-cp-ep-dp-pp")
    return {"tp": dense.get_ranks("tp"), "ep": expert.get_ranks("ep"), "etp": expert.get_ranks("tp"),
            "edp": expert.get_ranks("dp")}


def coordinates(spec, rank: int) -> dict:
    """This rank's data shard, TP/EP/ETP coordinates and expert-DP replica (pure function of the mesh)."""
    world, tp, cp, ep, etp = spec[:5]
    m = mesh(world, tp, cp, ep, etp)
    out = {}
    for kind in ("tp", "ep", "etp", "edp"):
        for ranks in m[kind]:
            if rank in ranks:
                out[kind] = ranks.index(rank)
    out["shard"] = next(i for i, ranks in enumerate(m["tp"]) if rank in ranks)
    out["replica"] = out["edp"]  # ranks of one expert-DP replica share Megatron's expert ``dp`` coordinate
    return out


def replica_ranges(spec) -> list[tuple[int, int]] | None:
    """For each expert-DP replica, the contiguous data-shard range its owner groups serve; None when a replica
    serves only some TP slices of a shard (then each replica's expert gradient is a partial sum that Megatron's
    expert DDP adds, as at ETP=1 with TP > ETP x EP)."""
    world, tp = spec[0], spec[1]
    ranges: dict[int, list[int]] = {}
    for r in range(world):
        ranges.setdefault(coordinates(spec, r)["replica"], []).append(r)
    out = []
    for b in sorted(ranges):
        shards = sorted({coordinates(spec, r)["shard"] for r in ranges[b]})
        if len(ranges[b]) != len(shards) * tp:
            return None
        assert shards == list(range(shards[0], shards[-1] + 1)), f"replica {b} serves non-contiguous {shards}"
        out.append((shards[0], shards[-1] + 1))
    return out


def placement_for(groups: dict, coords: dict, spec):
    from isoexec.ops.collectives.pik_tp_invariant import _leaf_dtype, _num_leaves
    from isoexec.schema import Axis, Placement

    world, tp, cp, ep, etp, sp = spec[:6]
    one = Axis(1, 0, None)
    ax = lambda kind, n: Axis(n, coords[kind], groups[kind]) if n > 1 else one  # noqa: E731
    return Placement(tp=ax("tp", tp), ep=ax("ep", ep), dp=one, pp=one, etp=ax("etp", etp), cp=one, side="trainer",
                     leaves=_num_leaves(), leaf_dtype="bf16" if _leaf_dtype() == torch.bfloat16 else "fp32", sp=sp)


# ----------------------------------------------------------------------------------------------- build
def build(placement, device, *, shared: bool) -> torch.nn.Module:
    """nn.MoE placed at ``placement``; every held tensor is this rank's slice of its GLOBAL seeded value."""
    from isoexec import nn as inn
    from isoexec.runtimes.parallel import validate_component_placement

    text = base.text_config()
    module = inn.MoE(hidden=text["hidden_size"], num_experts=EXPERTS, top_k=TOP_K,
                     intermediate=text["moe_intermediate_size"],
                     shared_intermediate=text["shared_expert_intermediate_size"] if shared else 0,
                     routing="softmax_renorm", weight_after_fc2=True, device="meta")
    inn.place(module, placement, prefix=SITE)
    validate_component_placement(module, placement)
    tp, tp_rank = placement.tp.size, placement.tp.rank
    etp, etp_rank = placement.etp.size, placement.etp.rank
    for name, p in list(module.named_parameters()):
        full = full_tensor(name, p.shape, device)  # meta shapes are global until allocation
        part = name.split(".")
        if part[0] == "shared" and tp > 1:
            axis = module.shared.tensor_axes()[part[1]]
            if axis.kind in ("col", "row"):
                full = split(full, 0 if axis.kind == "col" else 1, tp, tp_rank)
        elif part[0] == "experts" and etp > 1:
            full = split(full, ROLES[part[2]], etp, etp_rank)
        parent, leaf = module.get_submodule(name.rsplit(".", 1)[0]), name.rsplit(".", 1)[1]
        setattr(parent, leaf, torch.nn.Parameter(full.to(p.dtype).contiguous()))
    return module


def full_tensor(name: str, shape, device) -> torch.Tensor:
    return base.seeded(name, shape, base.scale_of(name), device)


def split(t: torch.Tensor, dim: int, n: int, r: int) -> torch.Tensor:
    w = t.shape[dim] // n
    return t.narrow(dim, r * w, w)


def run_steps(module, x, gy, gs, lo, hi, gather):
    """No-grad forward, then STEPS forward/backward passes; tensors gathered to the shard's full token stream."""
    record = {}
    with torch.no_grad():
        record["no_grad"] = gather(module(x[lo:hi].clone(), None)).cpu()
    steps = []
    for _ in range(STEPS):
        module.zero_grad(set_to_none=True)
        xr = x[lo:hi].clone().requires_grad_(True)
        y, scores = module(xr, None, return_aux=True)
        (y.float() * gy[lo:hi]).sum().add((scores * gs[lo:hi]).sum()).backward()
        steps.append({"out": gather(y.detach()).cpu(), "scores": gather(scores.detach()).cpu(),
                      "dx": gather(xr.grad).cpu(),
                      "grads": {n: p.grad.detach().cpu() for n, p in module.named_parameters() if p.grad is not None}})
    record["steps"] = steps
    return record


# ------------------------------------------------------------------------------------------- reference
def run_reference(out: Path) -> None:
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    from isoexec.runtimes.parallel import trivial_placement

    base.install("trainer")
    H = base.text_config()["hidden_size"]
    record: dict = {"shards": {}, "ranges": {}}
    ranges = sorted({r for spec in LAYOUTS.values() for r in (replica_ranges(spec) or ())})
    for shared in (True, False):
        tag = "full" if shared else "routed"
        module = build(trivial_placement(side="trainer"), dev, shared=shared)
        for s in range(MAX_SHARDS):
            x, gy, gs = base.shard_inputs(s, H, dev)
            rec = run_steps(module, x, gy, gs, 0, x.shape[0], lambda t: t)
            record["shards"].setdefault(s, {})[tag] = {"no_grad": rec["no_grad"], **rec["steps"][0]}
        for a, b in ranges:
            # One forward/backward over shards a..b-1 concatenated in Megatron rank order (shard, then TP slice).
            parts = [base.shard_inputs(s, H, dev) for s in range(a, b)]
            x, gy, gs = (torch.cat([p[i] for p in parts]) for i in range(3))
            rec = run_steps(module, x, gy, gs, 0, x.shape[0], lambda t: t)
            record["ranges"].setdefault((a, b), {})[tag] = rec["steps"][0]["grads"]
        del module
    (out / "ref").mkdir(parents=True, exist_ok=True)
    torch.save(record, out / "ref" / "rank0.pt")
    print(f"[EP-ETP] ref written ({MAX_SHARDS} shards, ranges {ranges})", flush=True)


# ---------------------------------------------------------------------------------------------- layout
class _One:
    """A one-rank group stand-in for the weight source (size 1, rank 0)."""

    def size(self) -> int:
        return 1

    def rank(self) -> int:
        return 0


def weight_stream(module, groups: dict, placement, dev) -> dict:
    """Stream the layer through ``IsoExecWeightSource.iter_full`` and compare every tensor with its full value."""
    from isoexec.sync.weight_source import IsoExecWeightSource

    root = torch.nn.Module()
    root.add_module("mlp", module)
    for p in module.experts.parameters():
        p.allreduce = False  # Megatron's EP-held mark (runtimes/megatron/_binding.set_expert_parallel_attributes)
    pg = lambda kind, axis: groups[kind] if axis.size > 1 else _One()  # noqa: E731
    source = object.__new__(IsoExecWeightSource)
    source._module = root
    source._groups = SimpleNamespace(tp=pg("tp", placement.tp), pp=_One(), ep=pg("ep", placement.ep),
                                     expt_tp=pg("etp", placement.etp))
    source._tp_group, source._pp_group = source._groups.tp, source._groups.pp
    source._head_name, source._identity = None, None
    source._etp_size, source._etp_rank = placement.etp.size, placement.etp.rank
    from isoexec import nn as inn

    text = base.text_config()
    unplaced = inn.MoE(hidden=text["hidden_size"], num_experts=EXPERTS, top_k=TOP_K,
                       intermediate=text["moe_intermediate_size"],
                       shared_intermediate=text["shared_expert_intermediate_size"], routing="softmax_renorm",
                       weight_after_fc2=True, device="meta")
    global_shapes = {n: tuple(p.shape) for n, p in unplaced.named_parameters()}
    names = [m.name for m in source.metadata]
    shapes_ok = sorted(n.removeprefix("body.mlp.") for n in names) == sorted(global_shapes) and all(
        tuple(m.shape) == global_shapes[m.name.removeprefix("body.mlp.")] for m in source.metadata)
    checked, bad = 0, []
    for name, tensor in source.iter_full():
        logical = name.removeprefix("body.mlp.")
        want = full_tensor(logical, global_shapes[logical], dev).to(tensor.dtype)
        checked += 1
        if not _same(tensor, want):
            bad.append(logical)
    experts = sum(1 for n in names if ".experts." in n)
    return {"checked": checked, "bad": bad, "experts": experts, "metadata": len(names), "shapes_ok": shapes_ok}


def run_layout(name: str, out: Path) -> None:
    import torch.distributed as dist

    spec = LAYOUTS[name]
    world, tp, cp, ep, etp, sp = spec[:6]
    rank = int(os.environ["RANK"])
    local = int(os.environ.get("LOCAL_RANK", rank))
    assert int(os.environ["WORLD_SIZE"]) == world, f"{name} needs {world} ranks"
    dev = torch.device("cuda", local)
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl", device_id=dev)
    base.install("trainer")
    m = mesh(world, tp, cp, ep, etp)
    groups: dict = {}
    for kind in ("tp", "ep", "etp", "edp"):
        for ranks in m[kind]:
            handle = dist.new_group(ranks) if len(ranks) > 1 else None
            if rank in ranks:
                groups[kind] = handle
    coords = coordinates(spec, rank)
    placement = placement_for(groups, coords, spec)
    H = base.text_config()["hidden_size"]
    x, gy, gs = base.shard_inputs(coords["shard"], H, dev)
    T = x.shape[0]
    tp_r = coords["tp"]
    lo, hi = (T * tp_r // tp, T * (tp_r + 1) // tp) if sp else (0, T)

    def gather(t):
        if not sp or tp == 1:
            return t
        parts = [torch.empty_like(t) for _ in range(tp)]
        dist.all_gather(parts, t.contiguous(), group=groups["tp"])
        return torch.cat(parts)

    record: dict = {"spec": spec, **coords}
    for shared in (True, False):
        tag = "full" if shared else "routed"
        module = build(placement, dev, shared=shared)
        rec = run_steps(module, x, gy, gs, lo, hi, gather)
        rec["held"] = [int(k) for k in module.experts._modules]
        rec["resolved"] = {k: v.impl for k, v in __import__("isoexec").nn.resolved_ops(module)[SITE].items()
                           if hasattr(v, "impl")}
        slot = module.slots.expert_mlp
        rec["expert_mlp"] = getattr(getattr(slot, "fn", slot), "__name__", "?")
        if shared:
            rec["stream"] = weight_stream(module, groups, placement, dev)
        record[tag] = rec
        del module
    path = out / name
    path.mkdir(parents=True, exist_ok=True)
    torch.save(record, path / f"rank{rank}.pt")
    dist.barrier()
    dist.destroy_process_group()
    print(f"[EP-ETP] {name} rank {rank} written", flush=True)


# --------------------------------------------------------------------------------------------- compare
def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(base.bits(a), base.bits(b))


def _diff(a: torch.Tensor, b: torch.Tensor) -> str:
    if a.shape != b.shape:
        return f"shape {tuple(a.shape)} vs {tuple(b.shape)}"
    return f"{int((base.bits(a) != base.bits(b)).sum())}/{a.numel()} differ"


def _full_expert(ranks: list[dict], tag: str, e: int, role: str, replica: int, ep: int, etp: int):
    """Expert ``e``'s role gradient for one expert-DP replica, its ETP shards joined along the role's axis."""
    owner = e // (EXPERTS // ep)
    holders = sorted((r for r in ranks if r["ep"] == owner and r["replica"] == replica), key=lambda r: r["etp"])
    assert len(holders) == etp and [r["etp"] for r in holders] == list(range(etp)), (e, replica, len(holders))
    parts = [r[tag]["steps"][0]["grads"].get(f"experts.{e}.{role}") for r in holders]
    if all(p is None for p in parts):
        return None
    some = next(p for p in parts if p is not None)
    return torch.cat([torch.zeros_like(some) if p is None else p for p in parts], dim=ROLES[role])


def compare(out: Path) -> int:
    ref = torch.load(out / "ref" / "rank0.pt", weights_only=False)
    shards, ranges = ref["shards"], ref["ranges"]
    failures, summary = 0, []
    loaded: dict[str, list[dict]] = {}
    for name, spec in LAYOUTS.items():
        world = spec[0]
        files = sorted((out / name).glob("rank*.pt")) if (out / name).is_dir() else []
        if len(files) == world:
            loaded[name] = [torch.load(f, weights_only=False) for f in files]
    for name, spec in LAYOUTS.items():
        if name not in loaded:
            if (out / name).is_dir():
                print(f"[EP-ETP] {name}: FAIL incomplete")
                failures += 1
            continue
        world, tp, cp, ep, etp, sp, sibling = spec
        ranks = loaded[name]
        problems: list[str] = []
        counts = {"fwd": 0, "scores": 0, "dx": 0, "router": 0, "expert": 0, "sibling": 0, "stream": 0,
                  "full_dx_vs_1gpu": 0, "full_dx_total": 0}
        for r, rec in enumerate(ranks):
            want = shards[rec["shard"]]
            for tag in ("full", "routed"):
                got, ref_s = rec[tag], want[tag]
                for i, o in enumerate([got["no_grad"], *(s["out"] for s in got["steps"])]):
                    if _same(o, ref_s["out"]):
                        counts["fwd"] += 1
                    else:
                        problems.append(f"rank{r} {tag} fwd{i}: {_diff(o, ref_s['out'])}")
                for i, st in enumerate(got["steps"]):
                    if _same(st["scores"], ref_s["scores"]):
                        counts["scores"] += 1
                    else:
                        problems.append(f"rank{r} {tag} scores{i}: {_diff(st['scores'], ref_s['scores'])}")
                first, *rest = got["steps"]
                for again in rest:  # determinism
                    if not _same(first["dx"], again["dx"]):
                        problems.append(f"rank{r} {tag} dx nondeterministic")
                    bad = [k for k in first["grads"] if not _same(first["grads"][k], again["grads"][k])]
                    if bad:
                        problems.append(f"rank{r} {tag} grads nondeterministic: {bad[:3]}")
            routed = rec["routed"]["steps"][0]
            if _same(routed["dx"], want["routed"]["dx"]):
                counts["dx"] += 1
            else:
                problems.append(f"rank{r} routed dx: {_diff(routed['dx'], want['routed']['dx'])}")
            for tag in ("full", "routed"):  # the router's gradient comes from the routed path alone
                g, w = rec[tag]["steps"][0]["grads"]["router.weight"], want[tag]["grads"]["router.weight"]
                if _same(g, w):
                    counts["router"] += 1
                else:
                    problems.append(f"rank{r} {tag} router.weight grad: {_diff(g, w)}")
            counts["full_dx_total"] += 1
            counts["full_dx_vs_1gpu"] += _same(rec["full"]["steps"][0]["dx"], want["full"]["dx"])
            stream = rec["full"]["stream"]
            if stream["bad"] or not stream["shapes_ok"] or stream["experts"] != EXPERTS * 3:
                problems.append(f"rank{r} weight stream: bad {stream['bad'][:3]}, shapes_ok {stream['shapes_ok']}, "
                                f"{stream['experts']} expert entries")
            else:
                counts["stream"] += stream["checked"]
        # Expert weight gradients, per expert-DP replica, against the 1-GPU gradient over the shards it serves (the
        # combine passes the output gradient to the routed rows unchanged, so the full layer's equal the region's).
        served = replica_ranges(spec)
        for b, (lo, hi) in enumerate(served or ()):
            for tag in ("full", "routed"):
                want = ranges[(lo, hi)][tag]
                for e in range(EXPERTS):
                    for role in ROLES:
                        got = _full_expert(ranks, tag, e, role, b, ep, etp)
                        w = want[f"experts.{e}.{role}"]
                        if got is None:
                            got = torch.zeros_like(w)
                        if _same(got, w):
                            counts["expert"] += 1
                        else:
                            problems.append(f"replica{b} {tag} expert {e} {role} grad: {_diff(got, w)}")
        # ETP>1 against ETP=1 at the same mesh, full layer: dx and every dense parameter gradient.
        if sibling is not None and sibling in loaded:
            sib = loaded[sibling]
            for r, rec in enumerate(ranks):
                a, s = rec["full"]["steps"][0], sib[r]["full"]["steps"][0]
                if not _same(a["dx"], s["dx"]):
                    problems.append(f"rank{r} full dx vs {sibling}: {_diff(a['dx'], s['dx'])}")
                else:
                    counts["sibling"] += 1
                for k, g in a["grads"].items():
                    if k.startswith("experts."):
                        continue
                    if _same(g, s["grads"][k]):
                        counts["sibling"] += 1
                    else:
                        problems.append(f"rank{r} full {k} vs {sibling}: {_diff(g, s['grads'][k])}")
        status = "PASS" if not problems else "FAIL"
        failures += bool(problems)
        impl = ranks[0]["routed"]["expert_mlp"]
        detail = "" if not problems else " :: " + "; ".join(problems[:6])
        print(f"[EP-ETP] {name} world={world} tp={tp} ep={ep} etp={etp} sp={sp} ({impl}): {status} "
              f"bitwise fwd={counts['fwd']} scores={counts['scores']} routed_dx={counts['dx']} "
              f"router_grad={counts['router']} expert_grad={counts['expert'] if served else 'n/a'} "
              f"vs_etp1={counts['sibling'] if sibling else 'n/a'} "
              f"stream={counts['stream']} | full-layer dx==1GPU on {counts['full_dx_vs_1gpu']}/"
              f"{counts['full_dx_total']} ranks{detail}", flush=True)
        summary.append((name, status))
    print(f"[EP-ETP] {sum(s == 'PASS' for _, s in summary)}/{len(summary)} layouts PASS", flush=True)
    return failures


# ----------------------------------------------------------------------------------------------- suite
def run_suite(out: Path, names: list[str] | None = None) -> int:
    import subprocess

    out.mkdir(parents=True, exist_ok=True)
    visible = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d] or \
        [str(i) for i in range(torch.cuda.device_count())]
    me = str(Path(__file__).resolve())
    failures = 0
    if not (out / "ref" / "rank0.pt").exists():
        env0 = dict(os.environ, CUDA_VISIBLE_DEVICES=visible[0])
        failures += subprocess.run([sys.executable, me, "ref", str(out)], env=env0, check=False).returncode != 0
    for name, spec in LAYOUTS.items():
        if names and name not in names:
            continue
        if spec[0] > len(visible):
            print(f"[EP-ETP] {name}: needs {spec[0]} GPUs, {len(visible)} visible; not run", flush=True)
            continue
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(visible[:spec[0]]))
        rc = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                             f"--nproc-per-node={spec[0]}", me, "layout", name, str(out)],
                            env=env, check=False).returncode
        print(f"[EP-ETP] layout {name} rc={rc}", flush=True)
        failures += rc != 0
    failures += compare(out)
    return 1 if failures else 0


def main(argv: list[str]) -> int:
    mode = argv[0]
    if mode == "ref":
        run_reference(Path(argv[1]))
    elif mode == "layout":
        try:
            run_layout(argv[1], Path(argv[2]))
        except Exception:  # noqa: BLE001 (report and fail this layout; the suite runs the rest)
            traceback.print_exc()
            return 1
    elif mode == "compare":
        return 1 if compare(Path(argv[1])) else 0
    elif mode == "suite":
        return run_suite(Path(argv[1]), argv[2:] or None)
    else:
        raise SystemExit(f"unknown mode {mode!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
