"""The conformance relations under spec.py's PRODUCTION declarations, next to the package's forced many-segment span.

The package's conftest binds a 512-key longest context so that short rows cross many segments; with only that
binding the suite never ran the schedule production binds (no target batch: one segment of the declared longest
context, 10240 keys). These run the relations that carry the release contracts (batch invariance, decode ==
prefill rows, chunked prefill, the logprob contract, CUDA-graph replay, trainer-op packing) at the declared span:
once with every row inside one segment (the production path) and once with long rows crossing it.
"""

import pytest
import torch

from isoexec.ops.attention.mla_sm90.tests._harness import cuda_ok, load_backend
from isoexec.ops.attention.mla_sm90.tests._relations import Config, run_relation
from isoexec.ops.attention.mla_sm90.tests.test_conformance_gpu import _assert_outcome

pytestmark = [pytest.mark.skipif(not cuda_ok(), reason="requires an SM90 (H100) device"),
              pytest.mark.usefixtures("declared_spec")]

RELATIONS = ("logprob_contract", "batch_composition", "decode_vs_multirow", "chunked_prefill", "cuda_graph",
             "op_packing")


@pytest.mark.parametrize("long_ctx", [8192 + 21, 10240 + 341], ids=["one-segment", "crossing"])
@pytest.mark.parametrize("relation", RELATIONS)
def test_relation_at_the_declared_span(relation, long_ctx):
    from isoexec.ops.attention.mla_sm90 import fwd, spec

    span = fwd.segment_span()
    assert spec.TARGET_BATCH is None and span == spec.LONGEST_CONTEXT == 10240, "not spec.py's declarations"
    backend, why = load_backend("mla_sm90", span)
    if backend is None:
        pytest.skip(f"mla_sm90 forward not importable: {why}")
    torch.backends.cuda.matmul.allow_tf32 = False
    _assert_outcome(run_relation(relation, backend, Config(heads=5, seg=span, long_ctx=long_ctx)))
