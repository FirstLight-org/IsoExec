"""The class's RoPE / q/k-norm recipe on the CPU: schedule == policy at the 27B head dimension, the CPU table
(definition, pinned digest, exact rounding), the literal reference == rope_sm90's own statement, the bound kernel
source == the stated tree, registration on both sides. Builds nothing."""

from __future__ import annotations

import re

import numpy as np
import pytest
import torch

from isoexec.core import op_class_env as env
from isoexec.ops import _dispatch, _hetero_corpus as C, _hetero_source as hs, _op_class, _resolve
from isoexec.ops import schedule_policy as policy
from isoexec.ops.attention import hetero_recipe_rope as recipe
from isoexec.ops.attention.hetero_rope import reference as R, table as T

SIDE = {"sm90": "sm90_100", "sm100": "sm100_90"}
M = recipe.ROPE_27B


@pytest.fixture
def live(monkeypatch):
    def pin(arch, op_class=None):
        monkeypatch.setattr(_dispatch, "ARCH", arch)
        monkeypatch.delenv(env.INCOMPLETE_ENV, raising=False)
        monkeypatch.delenv(env.CLASS_ENV, raising=False) if op_class is None else monkeypatch.setenv(env.CLASS_ENV, op_class)
        _dispatch._assert_proven.cache_clear()
        _resolve._registry.cache_clear()
        _op_class._reset_for_tests()

    yield pin
    _dispatch._assert_proven.cache_clear()
    _resolve._registry.cache_clear()
    _op_class._reset_for_tests()


def test_the_schedule_is_the_policy_output_at_the_27b_head_dimension():
    assert policy.VERSION == recipe.POLICY_VERSION == "7.4" and recipe.HEAD_DIM_27B == 256
    cap = policy.lanes(recipe.ACCUMULATORS)
    for d in recipe.HEAD_DIMS:
        # rule 3 on the unsharded head dimension, no hardware specification for the segment: the row
        assert recipe.segment(d) == policy.reduce(d) == policy.Segments(d, 1, "tree")
        L, K = recipe.lanes(d)
        assert L <= cap and L * K == d and (2 * L > cap or d % (2 * L))
        assert sorted(c for lane in range(L) for c in recipe.members(d, lane)) == list(range(d))
    assert recipe.lanes(256) == (256, 1) and recipe.spans(256) == (1, 2, 4, 8, 16, 32, 64, 128)
    assert recipe.constants()["lanes_27b"] == [256, 1]


def test_the_hardware_specification_is_one_value_for_both_sides():
    assert recipe.ACCUMULATORS == 256 and recipe.FAMILY_ACCUMULATORS == {"sm90": 256, "sm100": 256}
    assert recipe.constants()["accumulators"] == 256
    # the families: rope_sm90's kernel is the bound source (next test); rope_sm100 declares the same recipe from
    # its own execution plan ("bit-for-bit rope_sm90 v1"), i.e. the same balanced tree over the D squares
    sm100 = (recipe.CSRC.parents[1] / "rope_sm100" / "spec.py").read_text()
    assert "bit-for-bit rope_sm90 v1" in sm100
    src = " ".join((recipe.CSRC / "qknorm.cu").read_text().split())
    assert "constexpr int U = 1 << LOGU, D = 2 * U, SEGS = U / 32;" in src
    assert "warp_tree(__fadd_rn(__fmul_rn(x0, x0), __fmul_rn(x1, x1)), tid)" in src


def test_the_bound_kernel_source_is_the_stated_program():
    src = " ".join((recipe.CSRC / "qknorm.cu").read_text().split())
    assert "if (sh.pred && (tid & ((2 << s) - 1)) == 0) acc = __fadd_rn(acc, sh.data);" in src        # spans 1..16
    assert "for (int span = 1; span < SEGS; span *= 2) #pragma unroll for (int g = 0; g + span < SEGS; g += 2 * span) " \
        "a[g] = __fadd_rn(a[g], a[g + span]);" in src                                                # spans 32..
    assert "float inv = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, float(D)), eps)));" in src
    assert "float n0 = __fmul_rn(__fmul_rn(x0, inv), g0);" in src and "g0 = __fadd_rn(1.f, g0);" in src
    common = " ".join((recipe.CSRC / "common.cuh").read_text().split())
    assert "y1 = __fsub_rn(__fmul_rn(x1, c), __fmul_rn(x2, s)); y2 = __fadd_rn(__fmul_rn(x2, c), __fmul_rn(x1, s));" in common
    for name in (*recipe.SOURCES, *recipe.HEADERS):
        code = "\n".join(line.split("//")[0] for line in (recipe.CSRC / name).read_text().splitlines())
        for banned in ("wgmma", "tcgen05", "mma.sync", "__fdividef", "__CUDA_ARCH__", "cutlass", "expf", "fmaf"):
            assert banned not in code, (name, banned)
        # the one arch-conditional part is the launch (PDL on the sm_100a build): nothing numeric inside it
        for block in re.findall(r"#if \w+_PDL\n(.*?)#(?:else|endif)", code, re.S):
            assert "_rn(" not in block and "exp" not in block and any(
                k in block for k in ("griddepcontrol", "cudaLaunchKernelEx", "pdl_begin();")), block


def test_the_literal_reference_is_the_stated_dag():
    """``reference.py`` (from ``recipe.lanes`` / ``spans``) == rope_sm90's own executable statement, on the CPU."""
    from isoexec.ops.attention.rope_sm90 import reference as F

    tab = torch.from_numpy(T.build(M["theta"], 64, 2048)[0])
    m1, m2 = F.mrope_masks(64, M["mrope_section"], True)
    for d in (256, 128, 64):
        x = C.bf16(f"t|{d}", (19, 5, d), 2.0)
        w = C.normal(f"w|{d}", (d,), 0.3).to(torch.bfloat16)
        assert C.same(R.sum_of_squares(x), F.tree_sum(x.float() * x.float()))
        for pos in (C.ints("p1", (19,), 0, 2048), C.ints("p3", (3, 19), 0, 2048)):
            want, _ = F.qk_norm_rope_recipe(x, w, pos, tab, 1e-6, m1, m2, zero_centered=True)
            assert C.same(R.qk_norm_rope(x, w, pos, tab, 1e-6, m1, m2), want)
            assert C.same(R.rope(x, pos, tab, m1, m2), F.rope_recipe(x, pos, tab, m1, m2))


def test_the_table_is_defined_by_correct_rounding_and_pinned():
    key = (M["theta"], M["rotary_dim"], M["positions"])
    tab, info = T.build(*key)
    assert tab.shape == (262144, 64) and tab.dtype == np.float32
    assert T.sha256(tab) == recipe.TABLE_SHA256[key]
    assert recipe.constants()["table_sha256"] == {"10000000.0|64|262144": recipe.TABLE_SHA256[key]}
    assert 0 < info["exactly_rounded_entries"] < 1000          # the entries NumPy's double result could not decide
    # rows evaluated entirely in multiprecision, rounded exactly
    rows = [0, 1, 2, 3, 4095, 65535, 131072, 262142, 262143]
    assert np.array_equal(T.exact_rows(M["theta"], 64, rows).view(np.uint32), tab[rows].view(np.uint32))
    # a row does not depend on the table's length or first position
    part, _ = T.build(M["theta"], 64, 300, first=70000)
    assert np.array_equal(part.view(np.uint32), tab[70000:70300].view(np.uint32))
    assert tab[0, :32].tolist() == [1.0] * 32 and tab[0, 32:].tolist() == [0.0] * 32
    # inv_j: the correctly rounded power, then one IEEE division
    inv = T.inv_freq(M["theta"], 64)
    assert inv[0] == 1.0 and inv == [1.0 / p for p in T.pow_double(M["theta"], 64)]
    import mpmath

    with mpmath.workprec(300):
        for j in (1, 7, 31):
            exact = mpmath.power(mpmath.mpf(M["theta"]), mpmath.mpf(2 * j) / 64)
            assert T.pow_double(M["theta"], 64)[j] == float(exact)


def test_the_class_table_path_makes_no_device_call(monkeypatch):
    """``Side.build_table`` is the CPU builder moved to the device: the family's device table kernel
    (``extension().table``, fp64 libdevice cos / sin -- not the same rounded operations on sm_90a and sm_100a,
    ``rope_sm100_90/tests/test_compile_cpu.py``) is never reached, on either side."""
    from isoexec.ops.attention.hetero_rope import binding

    for arch in ("sm90", "sm100"):
        s = binding.Side(arch)

        def no_extension():
            raise AssertionError("the class built its table through the device extension")

        s.ext = no_extension                      # any use of the kernel extension fails the test
        monkeypatch.setattr(s.ops, "extension", no_extension)     # s.ops is the shared family module: restore it
        tab = s.build_table(1e7, 64, 512, "cpu", mrope_section=(11, 11, 10), mrope_interleaved=True)
        assert tab.table.shape == (512, 64) and tab.table.dtype == torch.float32
        assert C.same(tab.table, binding.cpu_table(1e7, 64, 512))
        assert s.ops.build_table.__func__ is binding.Side.build_table     # the rebound family module builds it here too


def test_a_table_that_is_not_the_pinned_one_refuses(monkeypatch):
    from isoexec.ops.attention.hetero_rope import binding

    binding.cpu_table.cache_clear()
    real = T.build

    def off_by_one_ulp(theta, rot, positions, first=0):
        tab, info = real(theta, rot, positions, first)
        tab[12345, 7] = np.nextafter(tab[12345, 7], np.float32(2))
        return tab, info

    monkeypatch.setattr(T, "build", off_by_one_ulp)
    with pytest.raises(binding.TableDigestError, match="recipe pins"):
        binding.cpu_table(M["theta"], M["rotary_dim"], M["positions"])
    binding.cpu_table.cache_clear()


def test_the_digest_covers_the_table_and_the_sources():
    assert len(recipe.digest()) == 24 and recipe.digest() == hs.recipe_digest(recipe.constants(), recipe.source_digest())
    changed = {**recipe.constants(), "table_sha256": {"10000000.0|64|262144": "0" * 64}}
    assert hs.recipe_digest(changed, recipe.source_digest()) != recipe.digest()
    names = {p.name for p in recipe.source_files()}
    assert {"qknorm.cu", "rope.cu", "common.cuh", "bindings.cpp", "table.py", "ops.py", "binding.py"} <= names


@pytest.mark.parametrize("arch", ["sm90", "sm100"])
def test_both_sides_bind_the_one_recipe(live, arch):
    import importlib
    from types import SimpleNamespace

    pkg = f"isoexec.ops.attention.rope_{SIDE[arch]}"
    spec = importlib.import_module(pkg + ".spec")
    assert spec.IMPLS is recipe.IMPLS and spec.ARCH == arch and spec.OP_CLASS == SIDE[arch]
    assert _op_class.recipe("rope.apply") is recipe and _op_class.recipe("norms.qk") is recipe
    live(arch, op_class="hetero")
    assert _dispatch.selected("rope") == f"attention.rope_{SIDE[arch]}"
    rec = _op_class.record()["recipes"]
    assert rec["rope.apply"] == rec["norms.qk"] and rec["norms.qk"]["digest"] == recipe.digest()
    qk = _resolve.resolve("norms.qk", site="t", convention="rms_zero_centered")
    assert (qk.impl, qk.version, qk.provider) == (recipe.QK_IMPL, 1, f"ops.attention.rope_{SIDE[arch]}")
    assert qk.owns == {"norms.qk": recipe.QK_IMPL, "rope.apply": recipe.QK_IMPL} and qk.fn.fused_qk_norm_rope
    with pytest.raises(_resolve.ResolutionError):
        _resolve.resolve("norms.qk", site="t", convention="rms")       # not declared for the class
    kw = dict(style="neox", rotary_dim=64, theta=1e7, mrope_section=(11, 11, 10), mrope_interleaved=True)
    with pytest.raises(_resolve.ResolutionError, match="norms.qk"):
        _resolve.resolve("rope.apply", site="t", qk_norm="rms_zero_centered", **kw)   # fused: read it off norms.qk
    rope = _resolve.resolve("rope.apply", site="t", qk_norm=None, **kw)
    assert (rope.impl, rope.provider) == (recipe.ROPE_IMPL, f"ops.attention.rope_{SIDE[arch]}")
    live(arch)
    assert _resolve.resolve("norms.qk", site="t", convention="rms_zero_centered").impl.startswith(arch)
    del SimpleNamespace
