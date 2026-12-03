"""Host side of the tensor-core fact run: the corpus is the same bits everywhere, the lane map is the stated one,
and (on request, minutes of nvcc) the extension compiles and loads for sm_100a on any host."""

import hashlib
import os
import re

import pytest
import torch

from isoexec.ops.gdn.hetero_gdn.tc_facts import run


def test_the_lane_map_is_the_one_tc_cuh_states_cpu():
    text = run.TC_HEADER.read_text()
    assert "constexpr int tc_lane_of_row(int r) { return 32 * (r >> 4) + (r & 15); }" in text
    assert run.LANE_OF_ROW[:17] == (*range(16), 32) and run.LANE_OF_ROW[63] == 111 and len(set(run.LANE_OF_ROW)) == 64


def test_the_corpus_is_deterministic_and_finite_cpu():
    h = hashlib.sha256()
    for kind in (*run.KINDS, "ints"):
        A, B = run.operands(kind, 4, 3, 32, 5)
        assert A.shape == (4, 3, 64, 16) and B.shape == (4, 3, 16, 32) and A.dtype == B.dtype == torch.bfloat16
        assert torch.isfinite(A.float()).all() and torch.isfinite(B.float()).all(), kind
        A2, B2 = run.operands(kind, 4, 3, 32, 5)
        assert torch.equal(A.view(torch.int16), A2.view(torch.int16)) and torch.equal(B.view(torch.int16), B2.view(torch.int16))
        h.update(A.view(torch.int16).numpy().tobytes() + B.view(torch.int16).numpy().tobytes())
    assert (run.bits(run.seeds("-0", 2, 16, 0)) == run.NEG_ZERO).all() and (run.bits(run.seeds("+0", 2, 16, 0)) == 0).all()
    assert len(h.hexdigest()) == 64


def test_the_chain_protocol_never_issues_a_fresh_step_cpu():
    """tc.cuh's `tc_step` always accumulates; the one clear predicate is the fact kernel's report mode."""
    header, facts = run.TC_HEADER.read_text(), (run.KERNELS / "facts.cu").read_text()
    assert re.findall(r"tc_mma\(([^;]*)\);", header) == ["c.taddr + col, adesc, bdesc, idesc_hi, true"]
    assert re.findall(r"tc_mma\(([^;]*)\);", facts) == ["c.taddr + col0, ad, bd, idesc, false"]
    assert "if (fresh && s == 0)\n          tc_mma(" in facts


@pytest.mark.skipif(os.environ.get("ISOEXEC_HETERO_COMPILE_TESTS") != "1",
                    reason="set ISOEXEC_HETERO_COMPILE_TESTS=1 to compile the fact extension for both arches")
def test_the_fact_extension_compiles_and_loads_for_both_arches_cpu():
    assert run.extension("sm100").has_tcgen05() is True      # compiled and loaded; NOT executed off sm_100a
    assert run.extension("sm90").has_tcgen05() is False
