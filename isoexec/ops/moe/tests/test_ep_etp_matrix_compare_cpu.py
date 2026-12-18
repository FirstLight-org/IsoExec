"""ep_etp_matrix_gpu's compare never passes a run it did not fully judge (no GPU needed).

An empty output directory, a reference with no layouts, a listed layout without all its rank files, or a rank file
from another commit/run must fail, not print ``0/0 layouts PASS`` and return 0."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ep_etp_matrix_gpu as M  # noqa: E402


def _ref(out: Path, run_id: str | None = "r1") -> None:
    (out / "ref").mkdir(parents=True)
    torch.save({"shards": {}, "ranges": {}, "provenance": {**M.provenance(), "run_id": run_id}},
               out / "ref" / "rank0.pt")


def test_empty_directory_fails(tmp_path):
    assert M.compare(tmp_path) >= 1


def test_reference_without_layouts_fails(tmp_path):
    _ref(tmp_path)
    assert M.compare(tmp_path) >= 1  # nothing named, no manifest: nothing was judged


def test_manifest_layout_missing_or_partial_fails(tmp_path):
    _ref(tmp_path)
    (tmp_path / "manifest.json").write_text(json.dumps({"run_id": "r1", "layouts": ["t_tp2_ep1_etp2"]}))
    assert M.compare(tmp_path) >= 1  # no rank files
    (tmp_path / "t_tp2_ep1_etp2").mkdir()
    torch.save({"provenance": {**M.provenance(), "run_id": "r1"}}, tmp_path / "t_tp2_ep1_etp2" / "rank0.pt")
    assert M.compare(tmp_path) >= 1  # 1 of 2 ranks


def test_stale_rank_files_fail(tmp_path):
    _ref(tmp_path)
    (tmp_path / "manifest.json").write_text(json.dumps({"run_id": "r1", "layouts": ["t_tp2_ep1_etp2"]}))
    (tmp_path / "t_tp2_ep1_etp2").mkdir()
    for r in range(2):
        torch.save({"provenance": {**M.provenance(), "run_id": "r0"}}, tmp_path / "t_tp2_ep1_etp2" / f"rank{r}.pt")
    assert M.compare(tmp_path) >= 1  # an earlier run's results


def test_stale_reference_fails(tmp_path):
    _ref(tmp_path)
    ref = torch.load(tmp_path / "ref" / "rank0.pt", weights_only=False)
    ref["provenance"]["commit"] = "0" * 40
    torch.save(ref, tmp_path / "ref" / "rank0.pt")
    assert M.compare(tmp_path, ["t_tp2_ep1_etp2"]) >= 1


def test_admitted_ep_etp_grids_are_exactly_the_validated_layouts():
    """The binding admits an (EP, ETP) grid iff this matrix has a GPU layout for it (admitted == validated)."""
    from isoexec.runtimes.megatron import _binding

    validated = {(ep, etp) for _, _, _, ep, etp, _, _ in M.LAYOUTS.values() if ep > 1 and etp > 1}
    assert set(_binding.EP_ETP_VALIDATED) == validated
    assert set(_binding.EP_ETP_DEGREES) == {etp for _, etp in validated}
    assert not set(_binding.EP_ETP_UNVALIDATED) & set(_binding.EP_ETP_DEGREES)


def test_provenance_outside_a_git_checkout_binds_to_the_sources(monkeypatch):
    import subprocess

    def no_git(*args, **kw):
        raise subprocess.CalledProcessError(128, args[0])

    here = M.provenance()
    monkeypatch.setattr(M.subprocess, "run", no_git)
    first, again = M.provenance(), M.provenance()
    assert first["commit"] == "no-git" and first == again and first["diff"] != here["diff"]
    assert first["config"] == here["config"]


def test_a_fully_judged_run_reaches_its_summary_and_passes(tmp_path, monkeypatch, capsys):
    """The other direction: a complete, current, bitwise run must return 0 and print the bound summary line (not
    raise on it, e.g. ``KeyError: 'device'``), or the suite cannot pass at all."""
    name, t = "t_tp2_ep1_etp2", torch.arange(4.0)
    prov = {**M.provenance(), "run_id": "r1"}
    side = {"out": t, "scores": t, "dx": t, "grads": {"router.weight": t}}
    step = {"out": t, "scores": t, "dx": t, "grads": {"router.weight": t}}
    monkeypatch.setattr(M, "replica_ranges", lambda spec: ())  # expert-gradient replicas: judged on GPUs only
    (tmp_path / "ref").mkdir()
    torch.save({"shards": {0: {"full": side, "routed": side}}, "ranges": {}, "provenance": prov},
               tmp_path / "ref" / "rank0.pt")
    (tmp_path / "manifest.json").write_text(json.dumps({"run_id": "r1", "layouts": [name]}))
    (tmp_path / name).mkdir()
    stream = {"bad": [], "shapes_ok": True, "experts": M.EXPERTS * 3, "checked": 1}
    for r in range(M.LAYOUTS[name][0]):
        torch.save({"shard": 0, "provenance": prov,
                    "full": {"no_grad": t, "steps": [step, step], "stream": stream},
                    "routed": {"no_grad": t, "steps": [step, step], "expert_mlp": "expert_mlp_etp2"}},
                   tmp_path / name / f"rank{r}.pt")
    assert M.compare(tmp_path) == 0
    assert f"1/1 layouts PASS (commit {prov['commit'][:12]}" in capsys.readouterr().out
    # and the same run with one wrong value is a failure, not a pass
    bad = torch.load(tmp_path / name / "rank1.pt", weights_only=False)
    bad["routed"]["steps"][0] = {**step, "dx": t + 1}
    torch.save(bad, tmp_path / name / "rank1.pt")
    assert M.compare(tmp_path) >= 1
