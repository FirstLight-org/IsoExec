"""SM90 MLA constants, schedule declarations and hazards; registry entries live in ops/attention/spec.py.
Forward uses FlashMLA's 64-token tile arithmetic (masked max, 4-lane butterfly, exp2f rescaling,
bf16 probabilities and fp32 accumulators) over 128-key pairs, the schedule policy's segments (rule 3) each cut into
L interleaved lanes of pairs, fp32 adjacent-tree merges over the leaves (lanes, then segments), then one bf16 root
round with L==0 or NaN replaced by 1.
Backward is numerical only; tests/README.md maps hazards and sensitivity witnesses to checks."""

from __future__ import annotations

from isoexec.ops.attention import target_batch as _target_batch

#: KV tile == page. The CUDA side states the same number as ``PAGE_BLOCK_SIZE`` in
#: ``csrc/fwd/config.h``; the two must agree, and a change to either is a recipe version bump.
PAGE = 64

# --- the softmax reducer's specification on SM90 (schedule_policy; fwd.schedule_for / fwd.lanes) -----------------

#: b, the reducer's exact block: a pair of pages. The leaf program's two warpgroups take a pair's two tiles
#: together (one running max, the first tile's P rescaled by the second's max), so a segment boundary inside a
#: pair would change the program.
PAIR = 2 * PAGE

#: The lane block: a lane's term is LANE_BLOCK consecutive keys (whole pairs), and the policy's exact block b is
#: this term (segments are whole lane blocks; lane l takes the segment's blocks l, l + L, ...). The leaf program
#: runs one lane, so the block is the pair, the base kernel's b.
LANE_BLOCK = PAIR

#: SMs of an H100 SXM (the workers a declared target batch is divided into).
DEVICE_SMS = 132

#: min_segment: the shortest segment worth a partial result of its own, in keys (whole pairs). Provisional, not
#: yet measured on H100; it is read only when a target batch below 66 is declared (p > 1), never at the RL
#: deployment's 512 (p = 1, G = 1).
SOFTMAX_SHORTEST_SEGMENT = 1024

#: The accumulators the reducer keeps for one output: None, one (O, L, M) chain per segment, lanes() = 1. A lane
#: variant (L chains over every L-th lane block, adjacent-tree merged) was measured on H100 and not landed: on the
#: production decode grid (B = 64..512, contexts [1k, 10k], 16 heads) it is 0.951x vs FlashMLA time-weighted
#: against 0.954x for one lane (B = 64 0.57x -> 0.87x, but B >= 256 and the prefill kernel slower).
LANE_ACCUMULATORS = None

#: max_segments: the most partial results the combine holds for one output (fwd.MAX_TREE_LEAVES = 1024 leaves),
#: over the L lanes of each segment.
MAX_SEGMENTS = 1024 // (LANE_ACCUMULATORS or 1)

# --- declarations the schedule policy reads; fixed when bound, never per call --------------------------------------

#: The declared longest context, in keys: max_model_len of the RL deployments (RL_SHAPES.md: 10240). Longer rows
#: are served exactly, with more segments.
LONGEST_CONTEXT = 10240

#: The optional target batch (``ISOEXEC_TARGET_BATCH``; core/flags.py). None: p = 1.
TARGET_BATCH: int | None = _target_batch.declared()

#: Heads of the MODEL (never a rank's): DeepSeek-V3 (128; 16 per rank at TP 8).
MODEL_HEADS = 128

HAZARDS = (
    "nonfinite_unused_pages",
    "logprob_contract",
    "seg_boundary_lengths",
    "phase_dependent_program",
    "null_lane_and_empty_batch",
    "occupancy_split_nondeterminism",
    "bf16_probability_cast",
)
