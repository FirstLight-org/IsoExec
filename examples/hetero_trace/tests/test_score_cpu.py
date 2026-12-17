"""CPU checks of the scorer and the recorder's helpers: the twin-record refusal (IsoExec's own
``require_same_record`` over real records), packing, the comparison report on synthetic data, and the
launcher's refusals end to end (``score.py --check-only`` in a subprocess; no GPU is touched)."""

from __future__ import annotations

import copy
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))  # this worktree's isoexec, not the venv's editable install
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundle  # noqa: E402
import compare  # noqa: E402
import isoenv  # noqa: E402
import isolation  # noqa: E402
import record  # noqa: E402
import score  # noqa: E402
from test_bundle_cpu import checkpoint, synthetic  # noqa: E402


def record_of(side: str, monkeypatch, incomplete: str = "0") -> dict:
    monkeypatch.setenv("ISOEXEC_OP_CLASS", side)
    monkeypatch.setenv("ISOEXEC_OP_CLASS_INCOMPLETE", incomplete)
    return isoenv.pinned_record()


# ------------------------------------------------------------------------------ twin records ---------

def test_the_two_sides_of_this_tree_are_twins(monkeypatch):
    hopper, blackwell = record_of("sm90_100", monkeypatch), record_of("sm100_90", monkeypatch)
    assert hopper == blackwell and hopper["incomplete"] is False and "logprobs" in hopper["recipes"]
    score.require_twin(blackwell, hopper)


def test_a_different_recipe_digest_is_refused(monkeypatch):
    engine = record_of("sm90_100", monkeypatch)
    trainer = copy.deepcopy(engine)
    trainer["recipes"]["logprobs"]["digest"] = "0" * 24
    with pytest.raises(bundle.BundleRefusal, match=r"op_class.recipes.logprobs: this trainer .* the bundle's engine"):
        score.require_twin(trainer, engine)


def test_a_trainer_without_the_class_and_an_incomplete_class_are_refused(monkeypatch):
    engine = record_of("sm90_100", monkeypatch)
    with pytest.raises(bundle.BundleRefusal, match="op_class.missing: this trainer runs no op class"):
        score.require_twin(None, engine)
    with pytest.raises(bundle.BundleRefusal, match="op_class.missing: the bundle's engine runs no op class"):
        score.require_twin(engine, None)
    # The development switch on the Blackwell side: its missing ops run sm100's arch family, no twin of Hopper.
    with pytest.raises(bundle.BundleRefusal, match="op_class.incomplete"):
        score.require_twin(record_of("sm100_90", monkeypatch, incomplete="1"), engine)
    with pytest.raises(bundle.BundleRefusal, match="op_class.incomplete"):
        score.require_twin(record_of("sm100_90", monkeypatch, incomplete="1"),
                           record_of("sm90_100", monkeypatch, incomplete="1"))


def test_function_flags_are_the_declared_two_sided_function_flags():
    env = {"ISOEXEC_PIK_LEAVES": "4", "ISOEXEC_GDN_KERNEL": "cpr", "ISOEXEC_OP_CLASS": "sm90_100",
           "ISOEXEC_HETERO_BUILD_DIR": "/cache", "ISOEXEC_MODEL_PATH": "/models/x", "HOME": "/root"}
    assert isoenv.function_flags(env) == {"ISOEXEC_PIK_LEAVES": "4", "ISOEXEC_GDN_KERNEL": "cpr"}


# ------------------------------------------------------------------------------ packing --------------

def arrays_of(data: dict, tmp_path: Path) -> dict:
    bundle.write(tmp_path / "bundle", **data, manifest={"model": {"vocab": 1000}})
    return bundle.read(tmp_path / "bundle")[1]


@pytest.mark.parametrize("budget,align", [(1, 1), (16, 1), (24, 4), (10_000, 1), (40, 8)])
def test_packs_cover_every_generated_token_once_at_its_predicting_row(tmp_path, budget, align):
    data = synthetic(seed=3, sequences=9)
    arrays = arrays_of(data, tmp_path)
    packs = score.plan_packs(np.diff(arrays["prompt_offsets.npy"]), np.diff(arrays["generated_offsets.npy"]),
                             budget=budget, align=align)
    assert [i for p in packs for i in p.sequences] == list(range(9))
    seen = []
    for pack in packs:
        p = score.pack_arrays(pack, arrays)
        assert pack.total % align == 0 and p["ids"].shape == (pack.total,) and p["cu"].tolist() == [*pack.starts, pack.total]
        assert len(pack.sequences) == 1 or pack.total <= budget
        k = 0
        for i, start, length in zip(pack.sequences, pack.starts, pack.lengths):
            prompt, generated = data["prompts"][i], data["generated"][i]
            assert start % align == 0 and length == len(prompt) + len(generated) - 1
            assert p["ids"][start:start + length].tolist() == prompt + generated[:-1]
            padded_end = p["cu"][pack.sequences.index(i) + 1]
            assert not p["ids"][start + length:padded_end].any()
            for j, token in enumerate(generated):
                row = p["rows"][k]
                # Teacher forcing: the row that predicts generated[j] holds the token before it.
                assert row == start + len(prompt) - 1 + j and p["targets"][k] == token
                assert p["ids"][row] == (prompt[-1] if j == 0 else generated[j - 1])
                k += 1
        assert k == p["rows"].size == p["where"].size
        seen.extend(p["where"].tolist())
    assert seen == list(range(arrays["generated_ids.npy"].size))


def test_limit_scores_a_prefix_of_whole_sequences(tmp_path):
    arrays = arrays_of(synthetic(seed=4, sequences=6), tmp_path)
    packs = score.plan_packs(np.diff(arrays["prompt_offsets.npy"]), np.diff(arrays["generated_offsets.npy"]),
                             budget=64, align=1, limit=2)
    assert [i for p in packs for i in p.sequences] == [0, 1]
    assert score.batching(packs, 64, 1)["sequences"] == 2


# ------------------------------------------------------------------------------ comparison -----------

def scored(arrays: dict, packs, fake) -> np.ndarray:
    """What ``score.run`` assembles: one value per generated token, scattered by ``where``."""
    values = np.full(int(arrays["generated_offsets.npy"][packs[-1].sequences[-1] + 1]), np.nan, dtype="<f4")
    for pack in packs:
        p = score.pack_arrays(pack, arrays)
        values[p["where"]] = fake(p)
    return values


def test_equal_bits_pass_and_a_single_bit_is_located(tmp_path):
    data = synthetic(seed=5, sequences=7)
    arrays = arrays_of(data, tmp_path)
    offsets, engine = arrays["generated_offsets.npy"], arrays["logprobs.npy"]
    packs = score.plan_packs(np.diff(arrays["prompt_offsets.npy"]), np.diff(offsets), budget=20, align=2)
    trainer = scored(arrays, packs, lambda p: engine[p["where"]])
    result = compare.compare(engine, trainer, offsets, arrays["generated_ids.npy"])
    assert result["status"] == "pass" and result["bitwise_equal"] and result["complete"]
    assert result["mismatches"] == 0 and result["max_abs_diff"] == 0.0 and result["first_mismatches"] == []
    assert result["tokens_compared"] == engine.size and result["sequences_compared"] == 7

    sequence, position = 4, len(data["generated"][4]) - 1
    flat = int(offsets[sequence]) + position
    bits = trainer.view("<u4").copy()
    bits[flat] ^= 1  # one ulp
    result = compare.compare(engine, bits.view("<f4"), offsets, arrays["generated_ids.npy"])
    assert result["status"] == "mismatch" and result["mismatches"] == 1 and result["mismatching_sequences"] == 1
    first = result["first_mismatches"][0]
    assert (first["sequence"], first["position"], first["token"]) == (sequence, position, data["generated"][4][position])
    assert first["engine_bits"] == f"0x{int(engine.view('<u4')[flat]):08x}"
    assert int(first["trainer_bits"], 16) == int(first["engine_bits"], 16) ^ 1
    assert result["max_abs_diff"] == abs(float(bits.view("<f4")[flat]) - float(engine[flat])) > 0


def test_signed_zero_differs_and_a_prefix_is_never_a_pass(tmp_path):
    arrays = arrays_of(synthetic(seed=6, sequences=4), tmp_path)
    offsets, engine = arrays["generated_offsets.npy"], arrays["logprobs.npy"]
    trainer = engine.copy()
    trainer[0] = 0.0  # the bundle's first value is -0.0
    result = compare.compare(engine, trainer, offsets, arrays["generated_ids.npy"])
    assert result["mismatches"] == 1 and result["max_abs_diff"] == 0.0 and result["status"] == "mismatch"
    prefix = compare.compare(engine, engine[:int(offsets[2])].copy(), offsets, arrays["generated_ids.npy"])
    assert prefix["status"] == "partial_pass" and not prefix["complete"] and prefix["sequences_compared"] == 2
    with pytest.raises(ValueError, match="whole sequences"):
        compare.compare(engine, engine[:int(offsets[2]) + 1].copy(), offsets, arrays["generated_ids.npy"])
    with pytest.raises(ValueError):
        compare.compare(engine, engine[:0].copy(), offsets, arrays["generated_ids.npy"])


def test_selected_rows_of_a_toy_model_reproduce_the_engine_bits(tmp_path, monkeypatch):
    """The scorer's own path from a pack's logits to the compared values (``selected_logprobs`` with the
    head producer, chunked, scattered by ``where``) against a toy next-token model on CPU: row ``r`` of the
    logits is ``table[ids[r]]``, and the "logprob" is the selected logit itself, so equality is exact."""
    import torch

    table = torch.from_numpy(np.random.default_rng(8).standard_normal((1000, 1000)).astype("<f4"))
    data = synthetic(seed=8, sequences=11)
    data["logprobs"] = [np.asarray([float(table[prev, token]) for prev, token in zip([prompt[-1], *generated], generated)],
                                   dtype="<f4") for prompt, generated in zip(data["prompts"], data["generated"])]
    arrays = arrays_of(data, tmp_path)
    offsets = arrays["generated_offsets.npy"]

    class TP1:
        get_tensor_model_parallel_world_size = staticmethod(lambda: 1)
        get_tensor_model_parallel_rank = staticmethod(lambda: 0)
        get_tensor_model_parallel_group = staticmethod(lambda: None)

    def log_probs(logits, targets, temperature):
        assert logits.dtype == torch.float32 and logits.is_contiguous() and temperature == 1.0
        return logits.gather(1, targets.unsqueeze(1)).squeeze(1)

    monkeypatch.setattr(score, "CHUNK", 5)  # several calls per pack
    for budget, align in ((30, 1), (48, 4)):
        packs = score.plan_packs(np.diff(arrays["prompt_offsets.npy"]), np.diff(offsets), budget=budget, align=align)
        assert len(packs) > 2
        trainer = scored(arrays, packs, lambda p: score.selected_logprobs(
            table[torch.from_numpy(p["ids"])], torch.from_numpy(p["rows"]), torch.from_numpy(p["targets"]),
            producer="head", log_probs=log_probs, ps=TP1).numpy())
        result = compare.compare(arrays["logprobs.npy"], trainer, offsets, arrays["generated_ids.npy"])
        assert result["status"] == "pass" and result["tokens_compared"] == arrays["logprobs.npy"].size


def test_the_report_names_what_fell_back_during_the_build_and_the_forwards(tmp_path, monkeypatch):
    """``score.run`` on one CPU rank around a toy model: ops resolve while the model is built and forwarded, so
    ``trainer.fell_back`` holds what the class let through by the end of the run, not what it had at the start."""
    import json

    import torch
    import torch.distributed as dist

    from isoexec.ops import _dispatch, _op_class

    table = torch.from_numpy(np.random.default_rng(9).standard_normal((1000, 1000)).astype("<f4"))
    data = synthetic(seed=9, sequences=3)
    data["logprobs"] = [np.asarray([float(table[prev, token]) for prev, token in zip([prompt[-1], *generated], generated)],
                                   dtype="<f4") for prompt, generated in zip(data["prompts"], data["generated"])]
    engine = record_of("sm90_100", monkeypatch)
    flags = isoenv.function_flags(os.environ)
    bundle.write(tmp_path / "bundle", **data, manifest={
        "model": {"vocab": 1000}, "sampling": {}, "engine": {
            "side": "sm90_100", "op_class_record": engine, "function_flags": flags, "devices": [], "isoexec": {},
            "parallelism": {}}})

    class Toy(torch.nn.Module):
        def forward(self, ids, *_, packed_seq_params):
            _op_class._fall_back("toy.forward", "ops/toy_sm90", site="test")
            return table[ids]

    def build(*_):
        _op_class._fall_back("toy.build", "ops/toy_sm90", site="test")
        return Toy().eval(), {}

    class TP1:
        get_tensor_model_parallel_world_size = staticmethod(lambda: 1)
        get_tensor_model_parallel_rank = staticmethod(lambda: 0)
        get_tensor_model_parallel_group = staticmethod(lambda: None)

    def init(tp):
        dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
        return TP1

    cpu = torch.device("cpu")
    for name, value in (("is_available", lambda: True), ("set_device", lambda _: None), ("current_device", lambda: 0),
                        ("synchronize", lambda: None), ("get_device_name", lambda: "toy"),
                        ("get_device_capability", lambda: (9, 0)), ("max_memory_allocated", lambda: 0)):
        monkeypatch.setattr(torch.cuda, name, value)
    monkeypatch.setattr(torch, "device", lambda *_: cpu)
    monkeypatch.setattr(_dispatch, "ARCH", "sm90", raising=False)
    monkeypatch.setattr(score, "init_distributed", init)
    monkeypatch.setattr(score, "build_enabled", build)
    monkeypatch.setattr(score, "head_log_probs", lambda model: lambda x, t, _: x.gather(1, t.unsqueeze(1)).squeeze(1))
    monkeypatch.setattr(score, "packed_inputs", lambda pack, p, device: (torch.from_numpy(p["ids"]).unsqueeze(0), None))
    for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "HT_MODE", "HT_MODEL_CHECK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(isolation.STAGE_ENV, "run")
    _op_class._reset_for_tests()
    try:
        status = score.main(["--mode", "enabled", "--model", str(tmp_path / "Model"), "--bundle", str(tmp_path / "bundle"),
                             "--out", str(tmp_path / "out")])
    finally:
        _op_class._reset_for_tests()
        if dist.is_initialized():
            dist.destroy_process_group()
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert status == 0 and report["status"] == "pass"
    assert report["trainer"]["fell_back"] == {"toy.build": "ops/toy_sm90", "toy.forward": "ops/toy_sm90"}


def test_unscored_positions_are_mismatches_not_garbage(tmp_path):
    arrays = arrays_of(synthetic(seed=7, sequences=3), tmp_path)
    offsets, engine = arrays["generated_offsets.npy"], arrays["logprobs.npy"]
    trainer = np.full(engine.size, np.nan, dtype="<f4")
    result = compare.compare(engine, trainer, offsets, arrays["generated_ids.npy"])
    assert result["mismatches"] == engine.size == result["nonfinite_trainer"] and result["status"] == "mismatch"


def test_trainer_timing_takes_the_slowest_rank_per_pack():
    packs = [score.Pack((0, 1), (0, 8), (7, 5), 16), score.Pack((2,), (0,), (10,), 12)]
    reports = [{"forward_s": [[4.0, 1.0], [0.5, 0.25]], "score_s": [[0.1, 0.1], [0.1, 0.1]]},
               {"forward_s": [[3.0, 2.0], [0.4, 0.35]], "score_s": [[0.2, 0.1], [0.1, 0.1]]}]
    timing = score.timing_summary(packs, reports)
    assert timing["forward_tokens"] == 22 and [p["forward_s_total"] for p in timing["passes"]] == [6.0, 0.85]
    assert timing["warm"]["forward_tokens_per_s"] == pytest.approx(22 / 0.85) and timing["passes"][0]["forward_s_first_pack"] == 4.0
    assert timing["passes"][0]["logprob_s_total"] == pytest.approx(0.3)


# ------------------------------------------------------------------------------ recorder helpers -----

def test_engine_timing_and_logprob_path_checks(tmp_path):
    results = [{"ids": [1, 2, 3, 4], "finish_reason": "stop", "stamps": [(0.0, 0), (1.0, 1), (1.5, 2), (2.5, 4)]},
               {"ids": [5, 6], "finish_reason": "length", "stamps": [(0.0, 0), (2.0, 1), (2.5, 2)]}]
    timing = record.timing_summary(results, wall=3.0)
    assert timing["generated_tokens"] == 6 and timing["tokens_per_s"] == 2.0
    assert timing["finish_reasons"] == {"stop": 1, "length": 1} and timing["first_token_s"] == {"median": 1.5, "max": 2.0}
    assert timing["decode_step"]["outputs"] == 3 and timing["decode_step"]["median_s"] == 0.5

    served = {"v2_gather": {"calls": 9, "rowinv_owned": 9, "incumbent": 0, "partial": 0}, "shard_head": {"served": 90},
              "logprobs": {"declined": 0}}
    assert record.check_logprob_path([served, served]) == []
    stock = {"v2_gather": {"calls": 9, "rowinv_owned": 8, "incumbent": 1, "partial": 0}, "shard_head": {}, "logprobs": {}}
    assert "vLLM's own logprob kernel" in record.check_logprob_path([served, stock])[0]
    assert "no step was scored" in record.check_logprob_path([{"v2_gather": {}, "shard_head": {}, "logprobs": {}}])[0]
    before = {"v2_gather": {"calls": 4, "incumbent": 1}, "shard_head": {"served": 2, "reason": "x"}}
    after = {"v2_gather": {"calls": 9, "incumbent": 1}, "shard_head": {"served": 7, "reason": "y"}}
    assert record.counter_delta(after, before) == {"v2_gather": {"calls": 5, "incumbent": 0}, "shard_head": {"served": 5}}

    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text('{"prompt_ids": [1, 2, 3]}\n\n{"prompt_ids": [4], "source": "x"}\n')
    assert record.load_prompts(prompts, vocab=10) == [[1, 2, 3], [4]]
    with pytest.raises(ValueError, match="prompts.jsonl:1"):
        record.load_prompts(prompts, vocab=3)


# ------------------------------------------------------------------------------ launcher (CPU) -------

def check_only(tmp_path: Path, model: Path, *, mode: str = "enabled", **env) -> subprocess.CompletedProcess:
    full = {k: v for k, v in os.environ.items() if not k.startswith(("ISOEXEC", "PYTHONPATH"))}
    full.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", **env)
    return subprocess.run([sys.executable, str(HERE / "score.py"), "--mode", mode, "--model", str(model), "--bundle",
                           str(tmp_path / "bundle"), "--out", str(tmp_path / "out"), "--check-only"],
                          env=full, capture_output=True, text=True, timeout=600)


def engine_setup(model: Path, monkeypatch) -> dict:
    """What the Hopper engine's launcher resolves (``isoenv.py`` in a CPU subprocess): its environment,
    function flags and op-class record."""
    for name in [k for k in os.environ if k.startswith(("ISOEXEC", "PYTHONPATH"))]:
        monkeypatch.delenv(name)
    for name, value in (("ISOEXEC_OP_CLASS", "sm90_100"), ("ISOEXEC_PIK_LEAVES", "4"), ("ISOEXEC_OP_CLASS_INCOMPLETE", "0")):
        monkeypatch.setenv(name, value)
    setup = isolation.enabled_setup(str(model))
    assert setup["env"]["ISOEXEC_OP_CLASS"] == "sm90_100" and setup["function_flags"]["ISOEXEC_PIK_LEAVES"] == "4"
    assert "ISOEXEC_OP_CLASS" not in setup["function_flags"] and setup["record"]["twin_class"] == "hetero.sm90_100+sm100_90"
    return setup


def engine_bundle(tmp_path: Path, model: Path, setup: dict) -> None:
    bundle.write(tmp_path / "bundle", **synthetic(), manifest={
        "model": bundle.model_identity(model), "tokenizer": bundle.tokenizer_identity(model),
        "engine": {"side": "sm90_100", "op_class_record": setup["record"], "function_flags": setup["function_flags"]}})


def test_launcher_admits_the_twin_side_and_refuses_everything_else(tmp_path, monkeypatch):
    model = checkpoint(tmp_path / "engine-host" / "Model")
    engine_bundle(tmp_path, model, engine_setup(model, monkeypatch))

    ok = check_only(tmp_path, model, ISOEXEC_OP_CLASS="sm100_90")
    assert ok.returncode == 0 and "check-only: the bundle and the model admit this host" in ok.stdout
    assert '"twin_record": "ok"' in ok.stdout
    assert '"device": "not checked: no GPU is visible' in ok.stdout  # the test hides every GPU from the launcher
    assert not (tmp_path / "out").exists()

    flag = check_only(tmp_path, model, ISOEXEC_OP_CLASS="sm100_90", ISOEXEC_PIK_LEAVES="8")
    assert flag.returncode == 2 and "REFUSED: function_flags.ISOEXEC_PIK_LEAVES: this shell sets '8'" in flag.stderr

    none = check_only(tmp_path, model)
    assert none.returncode == 2 and "REFUSED: op_class.missing: this trainer runs no op class" in none.stderr

    other = checkpoint(tmp_path / "trainer-host" / "Model", weights=b"other weights")
    weights = check_only(tmp_path, other, mode="native")
    assert weights.returncode == 2 and "REFUSED: model.weights_sha256" in weights.stderr

    file = tmp_path / "bundle" / "logprobs.npy"
    file.write_bytes(file.read_bytes()[:-1] + b"\x7f")
    damaged = check_only(tmp_path, model, mode="native")
    assert damaged.returncode == 2 and "REFUSED: sha256 of" in damaged.stderr and "logprobs.npy" in damaged.stderr


def test_launcher_refuses_a_bundle_recorded_from_other_recipes(tmp_path, monkeypatch):
    model = checkpoint(tmp_path / "Model")
    setup = engine_setup(model, monkeypatch)
    setup["record"]["recipes"]["mm"]["digest"] = "f" * 24
    engine_bundle(tmp_path, model, setup)
    refused = check_only(tmp_path, model, ISOEXEC_OP_CLASS="sm100_90")
    assert refused.returncode == 2 and "REFUSED: op_class.recipes.mm" in refused.stderr
    assert "Run both hosts from the same IsoExec revision" in refused.stderr


def test_launcher_refuses_the_side_of_another_generations_gpu(tmp_path, monkeypatch, capsys):
    """The preflight compares the side the shell names with the GPU it can see (here a stand-in for one)."""
    model = checkpoint(tmp_path / "Model")
    engine_bundle(tmp_path, model, engine_setup(model, monkeypatch))
    argv = ["--mode", "enabled", "--model", str(model), "--bundle", str(tmp_path / "bundle"), "--out", str(tmp_path / "out")]
    for side, arch, wrong in (("sm100_90", "sm100", "sm90"), ("sm90_100", "sm90", "sm100"), ("hetero", "sm90", "sm80")):
        monkeypatch.setenv("ISOEXEC_OP_CLASS", side)
        monkeypatch.setattr(score, "visible_arch", lambda: arch)
        assert score.main([*argv, "--check-only"]) == 0
        assert f'"device": "{arch}"' in capsys.readouterr().out
        monkeypatch.setattr(score, "visible_arch", lambda: wrong)
        assert score.main([*argv, "--check-only"]) == 2
        assert "REFUSED: op_class.device: ISOEXEC_OP_CLASS=" + side in capsys.readouterr().err

    # What stops the launcher after the checks is a refusal too, not a mismatch's exit status.
    monkeypatch.setattr(score, "visible_arch", lambda: None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert score.main(argv) == 2 and "REFUSED: this run needs 1 GPU(s)" in capsys.readouterr().err
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "timing.json").write_text("{}")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert score.main(argv) == 2 and "already holds a result" in capsys.readouterr().err


@pytest.mark.parametrize("rank1,status", [(0, 0), (1, 1), (2, 2)])
def test_a_ranks_refusal_survives_torchrun(tmp_path, rank1, status):
    """Plain torchrun exits 1 for any failed rank; ``torchrun.py`` exits 2 when one refused."""
    worker = tmp_path / "worker.py"
    worker.write_text(f"import os, sys\nsys.exit({rank1} if os.environ['RANK'] == '1' else 0)\n")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}
    done = subprocess.run([sys.executable, str(HERE / "torchrun.py"), "--standalone", "--nnodes", "1", "--nproc-per-node",
                           "2", str(worker)], env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == status, done.stderr[-2000:]
