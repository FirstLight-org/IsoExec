"""The SM90 log-softmax's bound schedule equals schedule_policy's: the vocabulary axis at d_max = 8 shards (one
kernel leaf per shard), rule 3 with no hardware specification (G = 1, S = V / 8 per shard, adjacent tree over the
shards), L = lanes(256) interleaved lanes of 8-column strips. Every entry point (full rows, the V2 token gather,
the trainer's sampled path, the TP leaf states) reduces through the same ``leaf_state_body`` and ``merge_leaves``."""

from __future__ import annotations

import re
from pathlib import Path

from isoexec.ops import schedule_policy as policy
from isoexec.ops.logprobs.logprobs_sm90 import spec

CSRC = Path(__file__).resolve().parents[1] / "csrc"
SRC = (CSRC / "logprobs.cu").read_text()
ROWS = re.sub(r"//[^\n]*", "", (CSRC / "rows.cu").read_text())  # code only


def _const(name: str) -> int:
    return int(re.search(rf"constexpr int {name} = (\d+);", SRC).group(1))


def test_bound_schedule_is_the_policy():
    for vocab in (248320, 154880, 151936, 151680):
        seg = policy.reduce(vocab // spec.LEAVES)
        assert (seg.G, seg.S, seg.merge) == (1, vocab // spec.LEAVES, "tree"), vocab
    assert policy.lanes(spec.LANES) == spec.LANES == _const("LANES") == 256
    assert spec.LEAVES == _const("G") == 8 and spec.STRIP == _const("STRIP") == 8


def test_every_entry_point_uses_the_one_reducer_and_merge():
    # The token gather and the trainer's fused sampled path include logprobs.cu and reuse its leaf kernels and
    # merge_leaves; rows.cu defines no reduction of its own.
    assert SRC.count("__device__ __forceinline__ void merge_leaves(") == 1
    assert SRC.count("void leaf_state_body(") == 1
    assert '#include "logprobs.cu"' in (CSRC / "rows.cu").read_text()
    assert "leaf_state_body" not in ROWS and "expf" not in ROWS and "__fadd_rn" not in ROWS
    tok = ROWS[ROWS.index("at::Tensor token_rows_cuda("):]
    tok = tok[: tok.index("\n}\n")]
    assert "leaf_state_split<" in tok and "merge_gather_rows<" in tok
    loc = ROWS[ROWS.index("std::vector<at::Tensor> sampled_local_cuda("):]
    loc = loc[: loc.index("\n}\n")]
    assert "leaf_state<T, false><<<" in loc
    for name in ("void merge_gather_rows(", "void merge_gathered("):
        body = ROWS[ROWS.index(name):]
        body = body[: body.index("\n}\n")]
        assert "merge_leaves(" in body and "__fsub_rn(__fsub_rn(" in body, name
