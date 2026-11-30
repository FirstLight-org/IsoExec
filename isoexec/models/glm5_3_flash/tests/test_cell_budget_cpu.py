"""The budget of the multiplexed test cells (``cell_budget``) against what is known from the runs on one B200
(178 GiB): every cell of the four-layer slice that ran is admitted; on the extended slice the two engine cells that
passed are admitted and the cell that exhausted the card -- engine TP 4 / EP 1 with the FP8 latent cache, the cause
that exceeds the card memory -- is REFUSED, as is every cell with all experts on four or more logical ranks. Host only: the
estimate reads the checkpoints' shard headers."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from isoexec.models.glm5_3_flash.tests import cell_budget as budget

L4 = Path(os.environ["ISOEXEC_GLM53_SLICE"]) if os.environ.get("ISOEXEC_GLM53_SLICE") else None
X6 = Path(os.environ["ISOEXEC_GLM53_XSLICE"]) if os.environ.get("ISOEXEC_GLM53_XSLICE") else None
GIB = 2 ** 30
needs_l4 = pytest.mark.skipif(L4 is None or not L4.is_dir(), reason="needs the four-layer slice's headers")
needs_x6 = pytest.mark.skipif(X6 is None or not X6.is_dir(), reason="needs the extended slice's headers")


@needs_l4
def test_every_cell_of_the_four_layer_slice_that_ran_is_admitted():
    """All 6 engine, 4 captured-decode and 6 trainer cells, both latent caches, the fine-ladder cells and the unit
    cells ran on GPU 5 (README "Checked on logical ranks multiplexed on one card")."""
    cells = budget.all_cells()
    assert len(cells) == 2 * (6 + 4 + 6) + 3
    verdicts = [budget.verdict(cell, L4) for _, cell in cells]
    assert all(v["fits"] and not v["reason"] for v in verdicts), [v["cell"] for v in verdicts if not v["fits"]]
    assert max(v["estimate"] for v in verdicts) < 0.75 * budget.CARD_BYTES
    units = [budget.unit_cell("dense_mlp", 8, rows=(0,)), budget.unit_cell("kda", 8, rows=(1,)),
             budget.unit_cell("sparse_attention", 8, rows=(3,), latent="fp8"),
             budget.unit_cell("weight_update", 8, rows=(0,)),
             budget.unit_cell("moe_small_rows", 8, rows=(3,), ep=8, autograd=True)]
    assert all(budget.verdict(c, L4)["fits"] for c in units)


@needs_x6
def test_the_cell_that_exhausted_the_card_is_refused_and_the_two_that_passed_are_admitted():
    passed = [budget.engine_cell(2, 1, "bf16"), budget.engine_cell(4, 4, "bf16")]         # ran: 0 differ
    for cell in passed:
        v = budget.verdict(cell, X6)
        assert v["fits"], v
    fault = budget.engine_cell(4, 1, "fp8")                                                 # GPU_FAULT.md
    assert fault.id == "engine-fp8-4-1"
    v = budget.verdict(fault, X6)
    assert not v["fits"] and v["reason"].startswith("GLM_CELL_OVER_BUDGET: cell engine-fp8-4-1 on glm53_x6_fp8")
    # the estimate is the fault's own arithmetic: 63 GiB of masters and registered operands, the oracle's and
    # four ranks' operand copies of 21 GiB each
    parts = v["parts"]
    assert abs(parts["base"] / GIB - 66.3) < 1.0 and abs(parts["oracle"] / GIB - 21.0) < 0.5
    assert abs(parts["ranks"] / GIB - 4 * 21.0) < 2.0 and 165 * GIB < v["estimate"] < 180 * GIB
    assert "4 logical ranks" in v["reason"] and "3 MoE rows" in v["reason"]
    # every expert on every one of four or eight logical ranks: refused for both latent caches
    for latent in budget.LATENTS:
        assert not budget.verdict(budget.engine_cell(4, 1, latent), X6)["fits"]
        assert not budget.verdict(budget.engine_cell(8, 1, latent), X6)["fits"]
    # EP = TP: a rank holds its share -- the estimate does not grow with the ranks
    a, b = budget.verdict(budget.engine_cell(2, 2, "bf16"), X6), budget.verdict(budget.engine_cell(8, 8, "bf16"), X6)
    assert a["fits"] and b["fits"] and abs(a["estimate"] - b["estimate"]) < 2 * GIB


@needs_x6
def test_the_extended_slices_verdicts_are_stated_for_every_cell():
    """The whole list (what ``scripts/run_cells.sh`` iterates): engine and captured cells with EP = TP and
    TP 2 / EP 1 are admitted; EP 1 under TP 4 / 8 and every trainer cell are refused (the oracle's pass alone:
    gradients of 22.5e9 FP8 parameters beside 109 GiB of weights and operands)."""
    got = {cell.id: budget.verdict(cell, X6)["fits"] for _, cell in budget.all_cells()}
    for latent in budget.LATENTS:
        assert [got[f"engine-{latent}-{tp}-{ep}"] for tp, ep in budget.ENGINE_CELLS] == [True, True, False, True, False, True]
        assert all(got[f"graphs-{latent}-{tp}-{ep}"] for tp, ep in budget.GRAPH_CELLS)
        assert not any(got[f"trainer-{latent}-{tp}-{ep}-{dp}"] for tp, ep, dp in budget.TRAINER_CELLS)
    assert all(got[f"graphs_fine-bf16-{tp}-{ep}"] for tp, ep in budget.FINE_CELLS)


@needs_x6
def test_the_fraction_and_the_card_are_configurable(monkeypatch):
    cell = budget.engine_cell(2, 1, "bf16")                    # about 130 GiB
    assert budget.verdict(cell, X6)["fits"]
    assert not budget.verdict(cell, X6, fraction=0.5)["fits"]
    assert not budget.verdict(cell, X6, card=80 * GIB)["fits"]
    monkeypatch.setenv(budget.FRACTION_ENV, "0.5")
    assert budget.limits()[0] == 0.5 and not budget.verdict(cell, X6)["fits"]
    monkeypatch.setenv(budget.FRACTION_ENV, "0.99")
    monkeypatch.setenv(budget.CARD_ENV, str(400 * GIB))
    assert budget.verdict(budget.engine_cell(8, 1, "fp8"), X6)["fits"]      # a larger card admits it


@needs_x6
def test_a_refused_cell_is_skipped_by_name_and_an_explicit_run_fails_before_any_allocation(monkeypatch, capsys):
    """``admit`` is what a test calls first: refused -> ``pytest.skip`` with the named reason; with
    ``ISOEXEC_GLM53_CELL`` naming the cell (the one-cell-per-process runner) -> ``pytest.fail``. Nothing of torch's
    CUDA API is called on either path (no device is visible here)."""
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: (_ for _ in ()).throw(AssertionError("device queried")))
    cell = budget.engine_cell(4, 1, "fp8")
    monkeypatch.delenv(budget.CELL_ENV, raising=False)
    with pytest.raises(pytest.skip.Exception, match="GLM_CELL_OVER_BUDGET"):
        budget.admit(cell, X6)
    monkeypatch.setenv(budget.CELL_ENV, cell.id)
    assert budget.explicit(cell)
    with pytest.raises(pytest.fail.Exception, match="GLM_CELL_OVER_BUDGET: cell engine-fp8-4-1"):
        budget.admit(cell, X6)
    monkeypatch.setenv(budget.CELL_ENV, "engine-bf16-2-1")
    v = budget.admit(budget.engine_cell(2, 1, "bf16"), X6)       # an admitted cell: its verdict, for the result line
    assert v["fits"] and v["estimate"] > 100 * GIB
    out = capsys.readouterr().out
    assert out.count("[GLM53-CELL] admit cell=engine-fp8-4-1") == 2 and "fits=False" in out and "fits=True" in out


@needs_l4
def test_the_estimate_is_derived_from_the_placement_not_a_constant():
    """More ranks holding every expert -> more operand copies; EP shares them; a trainer cell adds the passes; a
    captured cell adds graph pools; the exchange pool does not grow with the ladder."""
    e = lambda tp, ep: budget.estimate(budget.engine_cell(tp, ep, "bf16"), L4)
    assert e(2, 1)["ranks"] < e(4, 1)["ranks"] < e(8, 1)["ranks"]
    assert abs(e(8, 1)["ranks"] / e(2, 1)["ranks"] - 4.0) < 0.2
    assert e(8, 8)["ranks"] < 1.2 * e(2, 2)["ranks"] and e(4, 1)["base"] == e(8, 8)["base"]
    t = budget.estimate(budget.trainer_cell(2, 1, 1, "bf16"), L4)
    assert t["trainer"] > 2 * 2 * t["fp8_params"] and e(2, 1)["trainer"] == 0
    g = budget.estimate(budget.graph_cell(8, 8, "bf16"), L4)
    fine = budget.estimate(budget.fine_cell(8, 8), L4)
    assert g["graphs"] > 0 and e(8, 8)["graphs"] == 0 and fine["graphs"] == g["graphs"]
    assert budget.trainer_cell(2, 4, 2, "fp8").id == "trainer-fp8-2-4-2" and budget.trainer_cell(2, 4, 2, "fp8").ranks == 4


def test_the_tests_and_the_budget_state_one_list_of_cells():
    """``test_parallel_gpu`` takes its cells from ``cell_budget`` (the module imports without a device), and the
    node names the runner launches are the tests' ids."""
    import ast

    path = Path(budget.__file__).with_name("test_parallel_gpu.py")
    source = path.read_text()
    tree = ast.parse(source)
    for name in ("ENGINE_CELLS", "GRAPH_CELLS", "GRAPH_SIZES", "GRAPH_PLAN", "TRAINER_CELLS"):
        assert f"{name} = budget.{name}" in source, name
    tests = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    for node, _ in budget.all_cells():
        assert node.split("[")[0] in tests, node
    # every multiplexed cell test asks for admission before it touches the world
    for fn in (n for n in tree.body if isinstance(n, ast.FunctionDef)):
        body = ast.get_source_segment(source, fn)
        if fn.name in ("test_engine_under_tp_and_ep_equals_the_oracle", "test_trainer_under_tp_and_ep", "_graph_run",
                       "test_dense_mlp_under_tp_is_the_tp1_program_forward_and_backward", "test_kda_under_tp",
                       "test_sparse_attention_under_tp", "test_a_weight_update_rederives_the_shard_operands_under_tp",
                       "test_moe_input_gradient_under_ep_with_fewer_than_16_home_rows"):
            assert "_admit(" in body and body.index("_admit(") < body.index("= oracle(world"), fn.name
