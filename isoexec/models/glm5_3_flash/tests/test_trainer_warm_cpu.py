"""The trainer's kernel warm (``prebuilt_sweep.warm_trainer``) launches the TRAINER side's derived list when the first
layer is placed, so the list must name every DeepGEMM and Triton JIT kernel a BF16 checkpoint's trainer runs at the
four-node placement (TP4 / EP32): the no-grad logprob pass (router on the home rows, the owner's per-expert loop) and
the training pass (the owner's grouped program and its backward, the dense SwiGLU adjoint, ``DGLinearFn``'s weight
gradient). ``ISOEXEC_DG_JIT_SEAL=train`` is the runtime check that nothing else compiles (DeepGEMM and Triton)."""
import json
from pathlib import Path

import pytest

from isoexec.models.glm5_3_flash import config as gcfg
from isoexec.models.glm5_3_flash import prebuilt_sweep as ps
from isoexec.ops import prebuilt_env

FIXTURES = Path(__file__).parent / "fixtures"
DEPLOY = Path(gcfg.__file__).parent / "deploy"


def _bf16_geometry():
    config = json.loads((FIXTURES / "config.json").read_text())
    config.pop("quantization_config")                      # the BF16 checkpoint's config.json
    return gcfg.geometry(config)


def _trainer(name):
    out = {}
    for key, m in ps.signatures(_bf16_geometry(), gcfg.Deployment.load(DEPLOY / f"{name}.json"),
                                sides=("trainer",)).items():
        row = json.loads(key)
        row.pop("source", None)
        out[json.dumps(row, sort_keys=True)] = m
    return out


def _row(**kw):
    return json.dumps(dict(**kw), sort_keys=True)


def test_four_node_trainer_list_is_the_bf16_trainers_kernels():
    grad = dict(inference=False)
    assert _trainer("node4x8_gsm8k_bf16") == {
        # the projections both sides form, at 1728 rows per microbatch (the 1536-token budget, and 64 packed
        # sequences each padded to a multiple of TP 4)
        _row(kind="gemm", n=4096, k=1536, **grad): 1728, _row(kind="gemm", n=3072, k=4096, **grad): 1728,
        _row(kind="seg_leaf", n=4096, k=4096, leaves=2, out_dtype="float32", mutable_weight=True, **grad): 1728,
        _row(kind="seg_leaf", n=4096, k=3072, leaves=2, out_dtype="float32", mutable_weight=True, **grad): 1728,
        _row(kind="seg_leaf", n=4096, k=2048, leaves=2, out_dtype="float32", **grad): 1728,
        _row(kind="seg_partials", n=24, k=16384, segments=4, noswap=True, single_n_tile=True, stable_weight=False,
             **grad): 1728,
        # the trainer's own: the experts' down projection on up to 32 home spans of 432 rows, the router on one
        _row(kind="gemm", n=4096, k=2048, **grad): 13824,
        _row(kind="glm_router", experts=288, hidden=4096, top_k=8, routed_scale=2.5, **grad): 432,
        _row(kind="glm_bf16_wgrad", groups=9, shapes=[[4096, 4096], [4096, 2048]], **grad): 1,
        _row(kind="glm_bf16_owner_train", experts=10, routed=288, hidden=4096, inter=2048, top_k=8,
             target_batch=128, d_max=8, **grad): 1,
        _row(kind="triton_clamped_swiglu", inter=3072, **grad): 1,
        _row(kind="triton_bi_mm", **grad): 1,
    }


def test_the_trainer_side_is_the_grad_mode_half_of_the_full_list():
    geom, dep = _bf16_geometry(), gcfg.Deployment.load(DEPLOY / "node4x8_gsm8k_bf16.json")
    full = ps.signatures(geom, dep)
    trainer = ps.signatures(geom, dep, sides=("trainer",))
    assert trainer and not any(json.loads(key)["inference"] for key in trainer)
    assert {k: m for k, m in full.items() if not json.loads(k)["inference"]} == trainer


def test_the_owner_warm_reaches_every_owner_program():
    """``projection_layout`` picks the per-expert path, or the grouped program with or without the grouped dgrad of
    the down projection and the TMA dgrad of gate|up: the warm's distributions realise each of them once."""
    row = {"experts": 10}
    geometry = [(2048, 4096, True, 2), (4096, 2048, False, 1)]         # grouped_bf16._geometry at TP4 / EP32
    programs = ps.owner_programs(row, geometry, ps.B200_SMS)
    assert [key for key, _ in programs] == [
        (False,), (True, (True, False), (True, False)), (True, (True, False), (False, False)),
        (True, (True, True), (False, False))]
    for _, counts in programs:
        assert len(counts) == 10 and counts[-1] == 0                   # the shared expert is never an owner row


def test_new_trainer_kinds_are_not_recorded_as_jit_warm_rows():
    for kind in ("glm_bf16_wgrad", "glm_bf16_owner_train", "glm_router"):
        assert kind in ps.LOCAL_KINDS


def test_warm_trainer_is_off_without_a_gpu_or_by_flag(monkeypatch):
    import torch

    geom, dep = _bf16_geometry(), gcfg.Deployment.load(DEPLOY / "node4x8_gsm8k_bf16.json")
    monkeypatch.setenv(ps.WARM_ENV, "0")
    assert ps.warm_trainer(geom, dep) is None
    monkeypatch.delenv(ps.WARM_ENV)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert ps.warm_trainer(geom, dep) is None



def test_tp_grad_sum_ladder_is_powers_of_two_and_the_bound():
    assert ps.tp_grad_sum_ladder(1) == [1]
    assert ps.tp_grad_sum_ladder(4096) == [1 << i for i in range(13)]
    assert ps.tp_grad_sum_ladder(8192) == [1 << i for i in range(14)]
    assert ps.tp_grad_sum_ladder(6144) == [1 << i for i in range(13)] + [6144]


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("bound", [85, 768, 1536, 4096, 4097, 6144, 8192, 9000])
def test_tp_grad_sum_ladder_takes_every_branch_a_microbatch_can(world, bound):
    """The head's input-gradient sum of a T-token microbatch (BF16 [T, hidden]) takes one-shot P2P, two-shot push, or
    NCCL above the trainer's P2P cap; the warm's ladder takes every branch some T in 1..bound takes."""
    pytest.importorskip("triton")
    from isoexec.ops.collectives.pik import allreduce as AR
    from isoexec.ops.collectives.pik import lane

    width = _bf16_geometry().hidden
    cap = lane._local_p2p_max_bytes()

    def branch(t):
        n = t * width
        if cap and n * 2 > cap:
            return "nccl"
        return "push" if AR._p2p_shot(n, 2, world) else "local"

    every = {branch(t) for t in range(1, bound + 1)}
    assert {branch(t) for t in ps.tp_grad_sum_ladder(bound)} == every


def test_warm_trainer_tp_sums_the_ladder_on_every_rank_once(monkeypatch):
    """Collective: every TP rank sums the same ladder of BF16 [rows, hidden] partials, then merges the same ladder of
    FP32 [rows, hidden] attention roots through ``parallel.leaf_tree`` (forward and backward), in order, on the TP
    group, once per process; the operands are non-zero and differ by rank. TP 1, a multiplexed stand-in transport, a
    process without a process group and the warm switched off sum and merge nothing."""
    import torch
    import torch.distributed as dist

    from isoexec.models.glm5_3_flash import parallel
    from isoexec.ops.collectives import tp_bytes

    group, calls, merges, input_sums = object(), {}, {}, {}
    monkeypatch.setattr(ps, "_WARMED", set())
    monkeypatch.delenv(ps.WARM_ENV, raising=False)
    assert ps.warm_trainer_tp(group, width=64, rows=40, device="cpu") is None         # no process group
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    for rank in (0, 1):
        seen = calls.setdefault(rank, [])
        monkeypatch.setattr(ps, "_WARMED", set())          # each rank is its own process
        monkeypatch.setattr(dist, "get_world_size", lambda g=None: 2)
        monkeypatch.setattr(dist, "get_rank", lambda g=None, r=rank: r)
        monkeypatch.setattr(tp_bytes, "tree_grad_sum", lambda g, grp, seen=seen: seen.append((g.clone(), grp)) or g)
        merged = merges.setdefault(rank, [])
        monkeypatch.setattr(parallel.DistTp, "merge_bf16_root",
                            lambda self, root, merged=merged: merged.append((root, self.group)) or root.bfloat16())
        summed = input_sums.setdefault(rank, [])
        monkeypatch.setattr(parallel.DistTp, "sum",
                            lambda self, x, summed=summed: summed.append((x.clone(), self.group)) or x)
        done = ps.warm_trainer_tp(group, width=64, rows=40, device="cpu", log=lambda *a, **k: None)
        assert done["sums"] == 7 and done["merges"] == 7 and done["input_sums"] == 7
        assert ps.warm_trainer_tp(group, width=64, rows=40, device="cpu", log=lambda *a, **k: None) is None
    for rank, seen in calls.items():
        assert [tuple(g.shape) for g, _ in seen] == [(r, 64) for r in (1, 2, 4, 8, 16, 32, 40)]
        assert all(grp is group and g.dtype == torch.bfloat16 and g.is_contiguous() for g, grp in seen)
        assert bool(seen[-1][0].ne(0).any())
    assert not torch.equal(calls[0][-1][0], calls[1][-1][0])
    for rank, merged in merges.items():
        assert [tuple(root.shape) for root, _ in merged] == [(r, 64) for r in (1, 2, 4, 8, 16, 32, 40)]
        assert all(grp is group and root.dtype == torch.float32 and root.is_contiguous() for root, grp in merged)
        # through the autograd entry point, so its backward ran too
        assert all(root.requires_grad and torch.equal(root.grad, torch.ones_like(root)) for root, _ in merged)
        assert bool(merged[-1][0].ne(0).any())
    assert not torch.equal(merges[0][-1][0], merges[1][-1][0])
    for rank, summed in input_sums.items():
        assert [tuple(x.shape) for x, _ in summed] == [(r, 64) for r in (1, 2, 4, 8, 16, 32, 40)]
        assert all(grp is group and x.dtype == torch.float32 for x, grp in summed)
    assert not torch.equal(input_sums[0][-1][0], input_sums[1][-1][0])
    monkeypatch.setattr(ps, "_WARMED", set())
    stand_in = type("Multiplexed", (), {"gather": None, "merge": None, "sum": None})()
    assert ps.warm_trainer_tp(stand_in, width=64, rows=40, device="cpu") is None
    monkeypatch.setenv(ps.WARM_ENV, "0")
    assert ps.warm_trainer_tp(group, width=64, rows=40, device="cpu") is None
    monkeypatch.delenv(ps.WARM_ENV)
    monkeypatch.setattr(dist, "get_world_size", lambda g=None: 1)
    assert ps.warm_trainer_tp(group, width=64, rows=40, device="cpu") is None


def test_warm_trainer_ep_sums_the_ladder_on_every_rank_once(monkeypatch):
    """Collective: every EP rank sums the same ladder of FP32 [rows, hidden] partials through the EP transport's sum
    (``ep_fixed_order.DistComm.sum``), in order, on the EP group, once per process; the partials are non-zero and
    differ by rank. EP 1, a multiplexed stand-in transport, a process without a process group and the warm switched off
    sum nothing."""
    import torch
    import torch.distributed as dist

    from isoexec.ops.moe import ep_fixed_order

    group, calls = object(), {}
    monkeypatch.setattr(ps, "_WARMED", set())
    monkeypatch.delenv(ps.WARM_ENV, raising=False)
    assert ps.warm_trainer_ep(group, width=64, rows=40, device="cpu") is None          # no process group
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    for rank in (0, 1):
        seen = calls.setdefault(rank, [])
        monkeypatch.setattr(ps, "_WARMED", set())
        monkeypatch.setattr(dist, "get_world_size", lambda g=None: 2)
        monkeypatch.setattr(dist, "get_rank", lambda g=None, r=rank: r)
        monkeypatch.setattr(ep_fixed_order.DistComm, "sum",
                            lambda self, x, seen=seen: seen.append((x.clone(), self.group)) or x)
        done = ps.warm_trainer_ep(group, width=64, rows=40, device="cpu", log=lambda *a, **k: None)
        assert done["sums"] == 7
        assert ps.warm_trainer_ep(group, width=64, rows=40, device="cpu", log=lambda *a, **k: None) is None
    for rank, seen in calls.items():
        assert [tuple(x.shape) for x, _ in seen] == [(r, 64) for r in (1, 2, 4, 8, 16, 32, 40)]
        assert all(grp is group and x.dtype == torch.float32 for x, grp in seen)
        assert bool(seen[-1][0].ne(0).any())
    assert not torch.equal(calls[0][-1][0], calls[1][-1][0])
    monkeypatch.setattr(ps, "_WARMED", set())
    stand_in = type("Multiplexed", (), {"a2a": None, "counts": None, "sum": None})()
    assert ps.warm_trainer_ep(stand_in, width=64, rows=40, device="cpu") is None
    monkeypatch.setenv(ps.WARM_ENV, "0")
    assert ps.warm_trainer_ep(group, width=64, rows=40, device="cpu") is None
    monkeypatch.delenv(ps.WARM_ENV)
    monkeypatch.setattr(dist, "get_world_size", lambda g=None: 1)
    assert ps.warm_trainer_ep(group, width=64, rows=40, device="cpu") is None


def _clean(monkeypatch):
    for name in (prebuilt_env.SEALED, prebuilt_env.ENV_ONLY, prebuilt_env.ENV_DIR, "TRITON_CACHE_MANAGER"):
        monkeypatch.setenv(name, "")                          # recorded, so the teardown removes what seal() sets
        monkeypatch.delenv(name)
    monkeypatch.setattr(prebuilt_env, "_TRITON_POINT", None)


def test_train_is_a_seal_point_and_points_combine(monkeypatch, tmp_path):
    _clean(monkeypatch)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("ISOEXEC_DG_JIT_NVCC_COMPILER", "/bin/true")
    monkeypatch.setenv(prebuilt_env.ENV_SEAL, "load,train")
    prebuilt_env.activate()
    assert prebuilt_env.seal_points() == ("load", "train")
    assert prebuilt_env.seal("train") and not prebuilt_env.seal("load")       # one process passes one point
    assert prebuilt_env.triton_seal_point() == "train"
    monkeypatch.setenv(prebuilt_env.ENV_SEAL, "load,later")
    with pytest.raises(ValueError, match="ISOEXEC_DG_JIT_SEAL"):
        prebuilt_env.activate()


def test_the_seal_refuses_a_triton_compile_after_its_point(monkeypatch, tmp_path):
    pytest.importorskip("triton")
    from isoexec.ops import prebuilt

    _clean(monkeypatch)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    monkeypatch.setenv("ISOEXEC_DG_JIT_NVCC_COMPILER", "/bin/true")
    monkeypatch.setenv(prebuilt_env.ENV_SEAL, "train")
    prebuilt_env.activate()
    assert __import__("os").environ["TRITON_CACHE_MANAGER"] == "isoexec.ops.prebuilt:TritonSealed"
    manager = prebuilt.TritonSealed("KEYA")
    assert manager.get_group("_kernel.json") is None                  # before the seal: a miss compiles
    manager.put(b"{}", "_kernel.json")
    assert prebuilt_env.seal("train")
    assert prebuilt.TritonSealed("KEYA").get_file("_kernel.json")      # a cached kernel still loads
    with pytest.raises(prebuilt.JitSealed, match="ISOEXEC_DG_JIT_SEALED triton kernel _other"):
        prebuilt.TritonSealed("KEYB").get_group("_other.json")


def test_the_seal_refuses_a_torch_extension_build_after_its_point(monkeypatch, tmp_path):
    from isoexec.ops import prebuilt

    _clean(monkeypatch)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("ISOEXEC_DG_JIT_NVCC_COMPILER", "/bin/true")
    monkeypatch.setenv(prebuilt_env.ENV_DIR, str(tmp_path / "store"))
    monkeypatch.setenv(prebuilt_env.ENV_SEAL, "train")
    prebuilt_env.activate()
    assert prebuilt_env.seal("train")
    source = tmp_path / "csrc" / "probe.cpp"
    source.parent.mkdir()
    source.write_text("int probe() { return 1; }\n")
    with pytest.raises(prebuilt.JitSealed, match="ISOEXEC_DG_JIT_SEALED torch extension isoexec_probe_ext"):
        prebuilt.load_extension(name="isoexec_probe_ext", sources=[str(source)], with_cuda=False)


def test_the_glm_store_labels_include_every_extension_either_side_loads():
    """The prebuilt store a GLM-5.3 run builds (``prebuilt build --only <PREBUILT_LABELS>``) must hold the trainer's
    GQA package (installed by every SM100 trainer process) and the BF16 MoE / MegaMoE / sampler extensions: a GRPO
    smoke on a store without gqa_sm100 built it inside the trainer's install (77 s)."""
    from isoexec.models.glm5_3_flash.preflight import PREBUILT_LABELS
    from isoexec.ops.prebuilt import EXTENSIONS

    assert {"gqa_sm100", "moe_sm100", "deepgemm_mega_ep_io", "logprobs_sm100_sampler"} <= set(PREBUILT_LABELS)
    assert set(PREBUILT_LABELS) <= {label for label, *_ in EXTENSIONS}
