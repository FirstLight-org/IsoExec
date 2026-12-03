"""The low-bit recipe's derived JIT kernel list (``prebuilt_sweep``, CPU): the engine's and the trainer's signatures
at their placements, the row classes the warm launches, and the listing CLI."""
import json
from pathlib import Path

import pytest

from isoexec.models.deepseek_v4_1_flash import config as C
from isoexec.models.deepseek_v4_1_flash import prebuilt_sweep as ps

FIXTURES = Path(__file__).parent / "fixtures"


def release(recipe=C.LOWBIT_RECIPE):
    raw = json.loads((FIXTURES / "config.json").read_text())
    if recipe is not None:
        raw["isoexec_recipe"] = recipe
    return raw


def rows_of(need, kind):
    return {tuple(sorted((k, v) for k, v in json.loads(key).items() if k != "kind")): m
            for key, m in need.items() if json.loads(key)["kind"] == kind}


def test_engine_tp4_ep4_list_is_the_served_kernels():
    cfg = C.text_geometry(release())
    need = ps.signatures(cfg, C.LOWBIT_RECIPE, side="engine", tp=4, ep=4, rows=4096)
    proj = {(dict(r)["n"], dict(r)["k"]): m for r, m in rows_of(need, "v41_fp8_proj").items()}
    # wq_a | wkv, wq_a, wkv, wq_b (64 heads x 512 / 4), wq_b | indexer wq_b, indexer wq_b, Engram wkv
    assert proj == {(1792, 5120): 4096, (1280, 5120): 4096, (512, 5120): 4096, (8192, 1280): 4096,
                    (12288, 1280): 4096, (4096, 1280): 4096, (25600, 6144): 4096}
    assert all(dict(r)["rule"] == "fi" and dict(r)["segments"] == 1 for r in rows_of(need, "v41_fp8_proj"))
    codes = rows_of(need, "v41_fp8_codes")
    assert [dict(r) for r in codes] == [{"n": 5120, "k": 2048, "segments": 2, "out_dtype": "float32"}]
    assert [dict(r) for r in rows_of(need, "v41_woa_fp8")] == [{"groups": 2, "rank": 1024, "k": 4096}]
    mm = {(dict(r)["n"], dict(r)["k"], dict(r)["root_fp32"]): m for r, m in rows_of(need, "v41_bf16_mm").items()}
    # compressor ratio 1 / ratio 2 (FP32 roots), the indexer's padded weights_proj (narrow: 1024 rows), its wk
    assert mm == {(512, 5120, True): 128, (1024, 5120, True): 128, (64, 5120, False): 1024, (128, 512, False): 128}
    assert all(dict(r)["inference"] for r in rows_of(need, "v41_bf16_mm"))
    router = rows_of(need, "v41_router")
    assert list(router.values()) == [4096] and dict(next(iter(router)))["experts"] == 384
    assert {(dict(r)["n"], dict(r)["k"], dict(r)["segments"]) for r in rows_of(need, "seg_partials")} == {
        (384, 5120, 4)}


def test_trainer_side_runs_unpacked_projections_in_grad_mode():
    cfg = C.text_geometry(release())
    need = ps.signatures(cfg, C.LOWBIT_RECIPE, side="trainer", tp=1, ep=4, rows=1536)
    proj = {(dict(r)["n"], dict(r)["k"], dict(r)["segments"], dict(r)["rule"]) for r in rows_of(need, "v41_fp8_proj")}
    # wq_a, wkv, wq_b, indexer wq_b, Engram wkv (rule fi, one chain); wo_b under autograd on wo_a's decode (rule dg)
    assert proj == {(1280, 5120, 1, "fi"), (512, 5120, 1, "fi"), (32768, 1280, 1, "fi"), (4096, 1280, 1, "fi"),
                    (25600, 6144, 1, "fi"), (5120, 8192, 8, "dg")}
    assert [dict(r) for r in rows_of(need, "v41_fp8_codes")] == [
        {"n": 5120, "k": 8192, "segments": 8, "out_dtype": "bfloat16"}]
    assert not any(json.loads(k).get("inference", False) for k in need)
    # the MoE straight-through backward's FC1 recompute quantizes its routes: both warp layouts, whatever the bound
    quant = rows_of(need, "v41_fp8_quant")
    assert [(dict(r), m) for r, m in quant.items()] == [({"k": 5120, "rule": "fi"}, 2048)]
    assert ps.grid({"kind": "v41_fp8_quant"}, 2048) == [16, 2048]
    assert max(m for k, m in need.items() if json.loads(k)["kind"] != "v41_fp8_quant") == 1536
    small = ps.signatures(cfg, C.LOWBIT_RECIPE, side="trainer", tp=1, ep=4, rows=768)
    assert rows_of(small, "v41_fp8_quant") == quant
    assert not rows_of(ps.signatures(cfg, C.LOWBIT_RECIPE, side="engine", tp=4, ep=4, rows=4096), "v41_fp8_quant")


def test_bf16_recipe_derives_nothing_here():
    cfg = C.text_geometry(release(None))
    assert ps.signatures(cfg, C.RECIPE, side="engine", tp=4, ep=4, rows=4096) == {}


def test_grid_classes():
    assert ps.covered(1) == 16 and ps.covered(4096) == 4096 and ps.covered(4097) == 4112
    assert ps.grid({"kind": "v41_fp8_proj"}, 40) == [16, 32, 48]
    assert ps.grid({"kind": "v41_fp8_proj"}, 40, every=True) == list(range(1, 49))
    assert ps.grid({"kind": "v41_router"}, 5) == [1, 2, 3, 4, 5]
    with pytest.raises(ValueError, match="side"):
        ps.signatures(C.text_geometry(release()), C.LOWBIT_RECIPE, side="both", tp=4, ep=4, rows=1)


def test_listing_cli_names_what_the_store_lacks(tmp_path, capsys):
    argv = ["--config", str(FIXTURES / "config.json"), "--recipe", C.LOWBIT_RECIPE, "--engine", "4:4",
            "--max-num-batched-tokens", "4096", "--max-num-seqs", "128", "--trainer", "1:4",
            "--trainer-max-tokens", "1536", "--dir", str(tmp_path)]
    assert ps.main(argv) == 1
    out = capsys.readouterr().out
    assert "engine: tp 4 / ep 4, rows per launch 4096" in out and "trainer: tp 1 / ep 4" in out
    assert out.count("[v41-sweep] MISSING ") == len(json.loads(json.dumps(ps.signatures(
        C.text_geometry(release()), C.LOWBIT_RECIPE, side="engine", tp=4, ep=4, rows=4096))) | ps.signatures(
        C.text_geometry(release()), C.LOWBIT_RECIPE, side="trainer", tp=1, ep=4, rows=1536))
    with pytest.raises(SystemExit):
        ps.main(["--config", str(FIXTURES / "config.json"), "--engine", "4:4", "--max-num-batched-tokens", "4096",
                 "--max-num-seqs", "128", "--dir", str(tmp_path)])        # undeclared: the BF16 actor recipe
