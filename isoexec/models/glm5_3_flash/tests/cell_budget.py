"""How many bytes a MULTIPLEXED test cell puts on the one card, estimated on the host before anything is allocated,
and the refusal of a cell that cannot fit (``GLM_CELL_OVER_BUDGET``).

Each logical rank in a multiplexed test holds its own weights and buffers on the same GPU. The estimated bytes come
from the checkpoint's shard headers and the placement (``estimate``; no constant per cell), and a cell above
``fraction`` of the card is refused: skipped with the named reason in an ordinary run, FAILED before any device
allocation when the cell was asked for explicitly (``ISOEXEC_GLM53_CELL`` names it: the one-cell-per-process
runner, ``scripts/run_cells.sh``).

What is on the card in a multiplexed test process (``test_parallel_gpu.py``: ``world``, ``oracle``, ``rank_model``):

  base      the loaded architecture class at TP 1 / EP 1 (trainer-like: it holds the masters): per FP8 parameter the
            BF16 master (2 B) and the registered operand (1 B); every other tensor as stored.
  oracle    the TP 1 / EP 1 hosted model over the SAME tensors: its operand storage, 1 B per FP8 parameter.
  ranks     per logical rank: the operand storage of what the rank holds (1 B per FP8 parameter: its experts under
            EP -- ALL experts at EP 1 --, a TP shard as 1 / tp); and a COPY of every tensor the rank holds a column
            shard of (``slice_weight`` of a dim-1 shard is not a view: o_proj, the dense down projection) -- the
            registered operand, and on a trainer rank the master. Replicated tensors and row shards are the base's
            storage.
  engine    per rank the sparse layers' paged caches and the KDA layers' request state for the cell's requests; the
            oracle's and one rank's logits at a time.
  graphs    captured cells: per rank the step chains (a private pool per capture size in the in-process engine) and,
            at EP > 1, the ONE shared exchange pool (``preflight.exchange_pool_bytes``: the fitted model).
  trainer   the larger of the oracle's pass and the ranks' passes (the ranks are in flight together at the
            multiplexed barriers): BF16 gradients of every trainable tensor a rank holds (2 B per FP8 parameter),
            the dequantized backward operands of one MoE layer per rank (2 B per expert parameter of its largest
            layer) and the activations saved for the backward.

Calibration against what ran (CPU test ``test_cell_budget_cpu.py``): every cell of the four-layer slice that passed
on a 178 GiB card is admitted; on the extended slice the two cells that passed (engine TP 2 / EP 1, TP 4 / EP 4) are
admitted and the one that exhausted the card (engine TP 4 / EP 1) is refused.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from isoexec.models.glm5_3_flash import config as gcfg
from isoexec.models.glm5_3_flash import preflight

CODE = "GLM_CELL_OVER_BUDGET"
#: The cell an explicit run names (``kind-latent-tp-ep[-dp]``, ``Cell.id``): refused -> the test FAILS fast.
CELL_ENV = "ISOEXEC_GLM53_CELL"
#: Fraction of one card a cell's estimate may take (the rest: allocator rounding, the kernels' own tables, CUDA
#: context, what the estimate does not see).
FRACTION_ENV, FRACTION = "ISOEXEC_GLM53_CELL_FRACTION", 0.85
#: Bytes of the card (default: a B200 as ``torch`` reports it in ``GPU_FAULT.md``: 178.34 GiB).
CARD_ENV, CARD_BYTES = "ISOEXEC_GLM53_CARD_BYTES", int(178.34 * 2 ** 30)

VOCAB = 154880
#: Scoring one batch of hidden rows: BF16 logits of the oracle and of one rank, their FP32 widening and the
#: log-probabilities' temporaries -- bytes per token and vocabulary entry (2 + 2 + 4 + 4); with autograd the
#: gradient of the logits and of their widening on top (2 + 4).
LOGIT_BYTES, LOGIT_GRAD_BYTES = 12, 6
#: Step chains of the in-process engine (a private pool per capture size): measured 17 - 34 GiB over the 51 capture
#: sizes of 512 seats (10,503 rows) on models of 1 - 5 MoE layers (README "CUDA graphs"): the largest figure per row.
STEP_CHAIN_BYTES_PER_ROW = int(34 * 2 ** 30 / 10503)
#: Activations a trainer rank keeps for the backward of one MoE layer, per token (the brief's measured per-layer
#: memory: 8.7 GB at 512 tokens and 30 GB at 8192 at EP 8 -> 2.8 MB per token above the fixed part).
MOE_BACKWARD_BYTES_PER_TOKEN = int((30e9 - 8.7e9) / (8192 - 512))


@dataclass(frozen=True)
class Cell:
    """One multiplexed test cell. ``kind``: ``engine`` (prefill + decode, eager), ``graphs`` (captured decode
    steps), ``trainer`` (forward + backward of every rank and of the oracle), ``unit`` (one layer part under TP:
    ``rows`` are the model rows whose bodies the ranks build). ``tp`` / ``ep`` / ``dp``: the logical placement
    (``tp * dp`` ranks). ``tokens``: valid tokens scored; ``requests`` / ``max_tokens``: the engine's seats;
    ``sizes``: capture sizes."""
    kind: str
    tp: int
    ep: int = 1
    dp: int = 1
    latent: str = "bf16"
    tokens: int = 0
    requests: int = 0
    max_tokens: int = 0
    sizes: tuple = ()
    rows: tuple | None = None
    autograd: bool = False

    @property
    def id(self) -> str:
        tail = f"-{self.dp}" if self.family == "trainer" else ""
        return f"{self.kind}-{self.latent}-{self.tp}-{self.ep}{tail}"

    @property
    def ranks(self) -> int:
        return self.tp * self.dp

    @property
    def family(self) -> str:
        """``engine`` | ``graphs`` | ``trainer`` | ``unit`` (the kind up to its first underscore)."""
        return self.kind.split("_", 1)[0]


@lru_cache(maxsize=8)
def facts(root: str):
    """Geometry, index and shard headers of a checkpoint directory (host only; no payload is read)."""
    path = Path(root)
    geom = gcfg.geometry(json.loads((path / "config.json").read_text()))
    index, headers = preflight.read_headers(path)
    return SimpleNamespace(root=path, geom=geom, index=index, headers=headers)


def _column_shards(f, tp: int, rows=None) -> tuple:
    """``(FP8 parameters, other bytes)`` of ONE rank's shards of the tensors that are sharded along K (dim 1: the
    attention output projections, the dense down projection): what ``slice_weight`` copies for a rank."""
    if tp == 1:
        return 0, 0
    pre = "model.language_model.layers."
    wanted = None if rows is None else {f.geom.checkpoint_layer(r) for r in rows}
    fp8 = other = 0
    for key, shard in f.index.items():
        if not key.startswith(pre) or ".mlp.experts." in key or ".mlp.shared_experts." in key:
            continue
        if not (key.endswith(".self_attn.o_proj.weight") or key.endswith(".mlp.down_proj.weight")):
            continue
        if wanted is not None and int(key[len(pre):].split(".", 1)[0]) not in wanted:
            continue
        entry = f.headers[shard][key]
        a, b = entry["data_offsets"]
        if entry["dtype"] == "F8_E4M3":
            fp8 += (b - a) // tp
        else:
            other += (b - a) // tp
    return fp8, other


def _rank(f, tp: int, ep: int, rank: int, rows=None) -> dict:
    """``preflight.inventory`` of logical rank ``rank`` (EP rank = ``rank``), restricted to model rows ``rows``."""
    inv = preflight.inventory(f.index, f.headers, f.geom, SimpleNamespace(tp=tp, ep=ep), rank)
    if rows is None:
        return inv
    # a unit cell builds the bodies of some rows only: the operand storage of those rows
    keep = {f.geom.checkpoint_layer(r) for r in rows}
    pre = "model.language_model.layers."
    index = {k: v for k, v in f.index.items() if k.startswith(pre) and int(k[len(pre):].split(".", 1)[0]) in keep}
    return preflight.inventory(index, f.headers, f.geom, SimpleNamespace(tp=tp, ep=ep), rank)


def estimate(cell: Cell, root) -> dict:
    """Bytes ``cell`` puts on the card with the checkpoint at ``root`` (module docstring), by part, and ``total``."""
    from isoexec.models.glm5_3_flash import engine as glm_engine

    f = facts(str(root))
    geom = f.geom
    whole = _rank(f, 1, 1, 0)
    small = preflight.FP8_SMALL["fp8_checkpoint"]
    base = whole["fp8_params"] * 3 + whole["other_bytes"]
    oracle = int(whole["fp8_params"] * (1 + small))
    ranks = copies = 0
    per_rank = []
    for r in range(cell.ranks):
        inv = _rank(f, cell.tp, cell.ep, r % max(cell.ep, 1), cell.rows)
        col_fp8, col_other = _column_shards(f, cell.tp, cell.rows)
        ranks += int(inv["fp8_params"] * (1 + small))
        copies += col_fp8 * (3 if cell.family in ("trainer", "unit") else 1) + col_other
        per_rank.append(inv)
    moe_rows = sum(kind == "sparse" for kind in geom.mlp_layers)
    kda_rows = sum(kind == gcfg.LAYER_KDA for kind in geom.layers)
    engine = graphs = trainer = 0
    logits = cell.tokens * VOCAB * (LOGIT_BYTES + (LOGIT_GRAD_BYTES if cell.family == "trainer" else 0))
    if cell.family in ("engine", "graphs"):
        pages = -(-cell.max_tokens // glm_engine.BLOCK_SIZE) * cell.requests + 1
        sparse = len(geom.sparse_layers) * pages * glm_engine.BLOCK_SIZE * glm_engine.record_bytes(geom, cell.latent)
        state = kda_rows * (cell.requests + 1) * glm_engine.kda_state_bytes(geom, cell.tp)
        engine = cell.ranks * (sparse + state)
    if cell.family == "graphs":
        graphs = cell.ranks * sum(cell.sizes) * STEP_CHAIN_BYTES_PER_ROW
        if cell.ep > 1 and moe_rows:
            # the ONE shared exchange pool per rank by preflight's fitted model: the largest capacity
            # (the full capacity of the largest capture size) and the FP8 kernel's ladder's rungs over the sizes
            from isoexec.ops.moe.glm_checkpoint_sm100.ep import capacity_ladder

            ladders = [capacity_ladder(-(-size // cell.ep), geom.num_experts_per_tok, cell.ep) for size in cell.sizes]
            local = max(hi - lo for lo, hi in gcfg.expert_ownership(geom.n_routed_experts, cell.ep)) + 1
            graphs += cell.ranks * preflight.exchange_pool_bytes(
                cell.ep, max(ladder[-1] for ladder in ladders), -(-max(cell.sizes) // cell.ep), local, moe_rows,
                sum(len(ladder) for ladder in ladders), len(cell.sizes))
    if cell.family == "trainer" or cell.autograd:
        def one_pass(inv, tokens):
            largest = max(inv["expert_params"].values(), default=0)
            return (preflight.TRAINER_GRADIENT_BYTES * inv["fp8_params"] + inv["other_bytes"]
                    + preflight.TRAINER_DEQUANTIZED_BYTES * largest
                    + MOE_BACKWARD_BYTES_PER_TOKEN * tokens * len(inv["expert_params"]))
        oracle_pass = one_pass(whole if cell.rows is None else _rank(f, 1, 1, 0, cell.rows), cell.tokens)
        rank_passes = sum(one_pass(inv, -(-cell.tokens // max(cell.dp, 1))) for inv in per_rank)
        trainer = max(oracle_pass, rank_passes)
    parts = {"base": base, "oracle": oracle, "ranks": ranks, "copies": copies, "engine": engine, "graphs": graphs,
             "trainer": trainer, "logits": logits}
    return parts | {"total": sum(parts.values()), "fp8_params": whole["fp8_params"], "moe_rows": moe_rows}


def limits() -> tuple:
    """``(fraction, card bytes)`` in force (the environment's, else the defaults)."""
    return float(os.environ.get(FRACTION_ENV, FRACTION)), int(os.environ.get(CARD_ENV, CARD_BYTES))


def verdict(cell: Cell, root, fraction: float | None = None, card: int | None = None) -> dict:
    """``{"cell", "fits", "estimate", "limit", "reason", ...parts}``: ``reason`` is the named refusal when the
    estimate exceeds ``fraction`` of the card."""
    f0, c0 = limits()
    fraction, card = f0 if fraction is None else fraction, c0 if card is None else card
    est = estimate(cell, root)
    limit = int(fraction * card)
    gib = lambda v: f"{v / 2 ** 30:.1f}"
    detail = ", ".join(f"{k} {gib(est[k])}" for k in ("base", "oracle", "ranks", "copies", "engine", "graphs",
                                                    "trainer", "logits") if est[k])
    fits = est["total"] <= limit
    reason = "" if fits else (
        f"{CODE}: cell {cell.id} on {Path(str(root)).name} needs about {gib(est['total'])} GiB on one card ({detail}; "
        f"{cell.ranks} logical ranks, {est['fp8_params']} FP8 parameters, {est['moe_rows']} MoE rows), more than "
        f"{fraction:.2f} of {gib(card)} GiB = {gib(limit)} GiB")
    return {"cell": cell.id, "fits": fits, "estimate": est["total"], "limit": limit, "reason": reason, "parts": est}


def explicit(cell: Cell) -> bool:
    """Whether this process was started for exactly this cell (the one-cell-per-process runner)."""
    return os.environ.get(CELL_ENV, "") == cell.id


def admit(cell: Cell, root) -> dict:
    """Called by a multiplexed test BEFORE it touches the device: returns the verdict of an admitted cell; a
    refused cell is skipped with the named reason, or -- asked for explicitly -- failed, in both cases before
    anything is allocated for it."""
    import pytest

    v = verdict(cell, root)
    print(f"[GLM53-CELL] admit cell={cell.id} estimate={v['estimate']} limit={v['limit']} fits={v['fits']}", flush=True)
    if v["fits"]:
        return v
    if explicit(cell):
        pytest.fail(v["reason"], pytrace=False)
    pytest.skip(v["reason"])


def report(cell: Cell, v: dict, compared: int, mismatches: int, note: str = "") -> None:
    """The cell's result line (read by ``scripts/run_cells.sh``): estimate, the process's peak device bytes, the
    values compared bit for bit and how many differed."""
    import torch

    peak = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else -1
    print(f"[GLM53-CELL] result cell={cell.id} estimate={v['estimate']} peak={peak} compared={compared} "
          f"mismatches={mismatches}" + (f" note={note.replace(' ', '_')}" if note else ""), flush=True)


# ----------------------------------------------------------------------------- the cells of test_parallel_gpu.py
ENGINE_CELLS = [(2, 1), (2, 2), (4, 1), (4, 4), (8, 1), (8, 8)]
GRAPH_CELLS = [(2, 1), (2, 2), (4, 4), (8, 8)]
GRAPH_SIZES = (8, 16, 32, 64)
FINE_CELLS = [(2, 2), (4, 4), (8, 8)]
TRAINER_CELLS = [(2, 1, 1), (4, 4, 1), (2, 4, 2), (4, 8, 2), (8, 8, 1), (1, 5, 5)]
LATENTS = ("bf16", "fp8")
ENGINE_LENGTHS = [96, 61, 83]
#: (first step, prompt tokens, total tokens) of the 40 requests of a captured-decode cell
GRAPH_PLAN = [((0 if r < 36 else 6 + 6 * (r % 2)), 8 + (r * 5) % 9, 8 + (r * 5) % 9 + 6 + (r * 7) % 26) for r in range(40)]
TRAINER_LENGTHS = {1: [[70, 33]], 2: [[70, 33], [41, 58]], 5: [[37], [52, 9], [24], [45], [18, 31]]}
TRAINER_CELL_LENGTHS = {(8, 8, 1): [[150, 106]]}


def engine_cell(tp, ep, latent) -> Cell:
    return Cell("engine", tp, ep, latent=latent, tokens=sum(ENGINE_LENGTHS), requests=len(ENGINE_LENGTHS),
                max_tokens=max(ENGINE_LENGTHS))


def graph_cell(tp, ep, latent) -> Cell:
    totals = [total for _, _, total in GRAPH_PLAN]
    return Cell("graphs", tp, ep, latent=latent, tokens=sum(totals), requests=len(totals), max_tokens=max(totals),
                sizes=GRAPH_SIZES)


def trainer_cell(tp, ep, dp, latent) -> Cell:
    lengths = TRAINER_CELL_LENGTHS.get((tp, ep, dp), TRAINER_LENGTHS[dp])
    return Cell("trainer", tp, ep, dp, latent=latent, tokens=sum(n for seq in lengths for n in seq))


def fine_cell(tp, ep) -> Cell:
    """The captured-decode cell on the fine ladder (latent ``bf16``): the same engine, more capacities per size --
    which the shared exchange pool does not grow with."""
    c = graph_cell(tp, ep, "bf16")
    return Cell("graphs_fine", tp, ep, latent="bf16", tokens=c.tokens, requests=c.requests, max_tokens=c.max_tokens,
                sizes=c.sizes)


def unit_cell(name: str, tp: int, rows, ep: int = 1, latent: str = "bf16", autograd: bool = False, tokens: int = 0) -> Cell:
    """A layer part alone under TP (``name`` distinguishes the tests in the cell id): the ranks build the bodies
    of ``rows`` only. ``autograd``: the pass takes the weight gradients of everything those rows hold (the MoE
    through ``ep_moe_train``); False: the gradients are of an attention / a dense MLP alone (megabytes)."""
    return Cell(f"unit_{name}", tp, ep, latent=latent, rows=tuple(rows), tokens=tokens, autograd=autograd)


def all_cells() -> list:
    """``(pytest node name, Cell)`` of every multiplexed engine / captured / trainer cell of ``test_parallel_gpu``."""
    out = []
    for latent in LATENTS:
        for tp, ep in ENGINE_CELLS:
            out.append((f"test_engine_under_tp_and_ep_equals_the_oracle[{latent}-{tp}-{ep}]", engine_cell(tp, ep, latent)))
        for tp, ep in GRAPH_CELLS:
            out.append((f"test_engine_under_tp_and_ep_with_captured_decode_steps_equals_the_oracle[{latent}-{tp}-{ep}]",
                        graph_cell(tp, ep, latent)))
        for tp, ep, dp in TRAINER_CELLS:
            out.append((f"test_trainer_under_tp_and_ep[{latent}-{tp}-{ep}-{dp}]", trainer_cell(tp, ep, dp, latent)))
    for tp, ep in FINE_CELLS:
        out.append((f"test_engine_under_tp_and_ep_decode_steps_cross_the_rungs_of_a_fine_ladder[{tp}-{ep}]",
                    fine_cell(tp, ep)))
    return out


def main(argv=None) -> int:
    """``python -m isoexec.models.glm5_3_flash.tests.cell_budget --slice CKPT``: one line per cell -- the pytest
    node, the cell id, the estimate and the verdict (host only). ``--admitted``: the node names of the admitted
    cells only, tab-separated with the cell id (what the runner iterates)."""
    import argparse

    ap = argparse.ArgumentParser(prog="glm5_3_flash.tests.cell_budget")
    ap.add_argument("--slice", required=True, type=Path)
    ap.add_argument("--admitted", action="store_true")
    ap.add_argument("--refused", action="store_true")
    args = ap.parse_args(argv)
    for node, cell in all_cells():
        v = verdict(cell, args.slice)
        if args.admitted or args.refused:
            if v["fits"] == args.admitted:
                print(f"{node}\t{cell.id}\t{v['estimate']}")
            continue
        print(f"{cell.id:24s} {'ADMIT ' if v['fits'] else 'REFUSE'} estimate {v['estimate'] / 2 ** 30:7.1f} GiB of limit "
              f"{v['limit'] / 2 ** 30:.1f} GiB  {node}")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
