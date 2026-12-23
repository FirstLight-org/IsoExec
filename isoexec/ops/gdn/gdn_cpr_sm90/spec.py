"""Import-light declarations for the SM90 chunk-parallel GDN core and its owned stages.
Decode, prefill and trainer forward share the recipe in csrc/recipe.cuh.
Convolution is declared separately by conv_sm90.

Engine state record: format 3 (``ops.RECORD_FORMAT``, csrc/state.cuh ``Rec::FORMAT``), 137,984 bytes per
(slot, value head). The record's format is engine-private state, not arithmetic: every format holds the same
fp32 boundary state bits, so the impl id and version below do not change with it.
"""

from isoexec.core.registry import ImplSpec
from isoexec.ops import schedule_policy as policy

#: The engine state record format this package's kernels read and write (see ``ops.RECORD_FORMAT``).
STATE_RECORD_FORMAT = 3

_SM90 = frozenset({"sm90"})
_FUSED_OPS = ("gdn.core", "gdn.l2norm", "gdn.gating")

IMPLS: tuple[ImplSpec, ...] = tuple(
    ImplSpec(op=op, impl_id="cuda_cpr_v1", version=1, supported_archs=_SM90)
    for op in _FUSED_OPS
)

#: Tokens folded by one step of the recurrence (csrc/recipe.cuh ``C``) and the key/value head width.
CHUNK = 64
HEAD_DIM = 128

#: The reducers of csrc/recipe.cuh and the schedule the policy gives each (no shortest segment, occupancy or
#: lanes are declared for them, so rule 3 gives one segment at any target batch; every chain is sequential,
#: L = ``policy.lanes()`` = 1):
#:   token_recurrence  the fp32 boundary state over a sequence's tokens: no merge, rule 1 -- chunks of CHUNK
#:                     anchored at absolute position 0, one continued chain (decode, chunked prefill and the
#:                     trainer's one call all walk the same chunks);
#:   head_dim          CHAIN128 over d (k^ k^, k^ q^, S^ w, S^ q^): k16 MMA steps in order, one segment;
#:   chunk_rows        CHAIN64 over a chunk's rows i (u, w, the outputs' delta term, the boundary update).
#: Decode splits partition value rows (outputs) only, never a reduction.
REDUCERS = {
    "token_recurrence": policy.no_merge(CHUNK),
    "head_dim": policy.reduce(HEAD_DIM, 16),
    "chunk_rows": policy.reduce(CHUNK, 16),
}
REDUCER_LANES = policy.lanes()

#: What the kernels bind (segment length, segments, merge), compared with REDUCERS by the contract tests.
BOUND = {
    "token_recurrence": (CHUNK, None, "continued"),
    "head_dim": (HEAD_DIM, 1, "tree"),
    "chunk_rows": (CHUNK, 1, "tree"),
}
BOUND_LANES = 1
