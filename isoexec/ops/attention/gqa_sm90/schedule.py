"""The schedule policy's cut of the sm90 GQA KV reduction, and the hardware specifications it reads (import-light).

Every segment count and length the cores run is ``schedule_policy.reduce`` (rule 3) of the specifications below
and of the declarations in ``spec.py`` (longest context, model KV heads, the deployment's optional target batch):

    p = workers(DEVICE_SMS_SM90, occupancy(target batch))     (p = 1 without a target batch)
    G = pow2floor(min(p, SOFTMAX_SEGMENT_CAP, n // SOFTMAX_SHORTEST_SEGMENT)),  n = LONGEST_CONTEXT
    S = b * ceil(n / (b * G)),  b = the head dim's KV tile;  adjacent tree (fa3/seg_merge.h)

The same cost model and the same shape of declaration as ``gqa_sm100.ops.schedule_for``; only the measured numbers
are H100's. Like there, the target batch is a deployment declaration bound at import, never a call's batch: every
batch size runs the same segments under one declaration and gives the same bits as every other batch size.
"""

from __future__ import annotations

from isoexec.ops import schedule_policy
from isoexec.ops.attention.gqa_sm90 import spec
from isoexec.ops.attention.target_batch import DEVICE_SMS_SM90

# --- the hardware specifications of the FA3 softmax reducer on H100 (measured) --------------------------------
# Measured on H100 SXM (132 SMs) with this package's kernels, Qwen3.5-35B TP8 decode (Hq 2, Hkv 1, head dim 256),
# rows of 10240 keys, CUDA-graph replay, the segment split's SPLIT path, G = 1..64 equal segments (µs):
#     B=1   210.6 114.8 64.9 41.5 32.8 34.4 46.1      B=16  218.8 124.7 79.2 80.3 90.2 103.8 132.6
#     B=4   208.7 116.9 68.3 45.4 38.0 45.5 62.9      B=32  224.5 137.2 133.7 140.9 153.4 171.0 204.2
#                                                     B=64  244.5 242.1 247.9 258.2 270.3 295.5 337.0
# (logs: /mnt/local_storage/logs/opt-gqa/minseg.log, scripts/minseg.py). With the occupancy below, p predicts the
# fastest G at every batch: B1 -> 16, B4 -> 16, B16 -> 4, B32 -> 2, B64 -> 1.

#: min_segment, in keys: the shortest segment worth a partial result of its own. 640 keys (8 tiles of 80 at head
#: dim 256, 5 of 128 at 64/128) is the fastest at batch 1 and 4; 320 is slower (34.4 vs 32.8 µs at B=1, 45.5 vs
#: 38.0 at B=4). A multiple of every head dim's KV tile, as rule 3 requires of b.
SOFTMAX_SHORTEST_SEGMENT = 640

#: max_segments: the most segments of one output in flight. 32 segments lose to 16 even where min_segment allows
#: them (B=1); the fold keeps tree_slots(n) <= 8 states and the kernel caps a row at 255 segments.
SOFTMAX_SEGMENT_CAP = 16

#: SMs one work item occupies: FA3's sm90 forward runs one CTA per SM at head dims 64/128/256 (two consumer
#: warpgroups and a producer; its shared memory admits one CTA), and a decode work item is one CTA per request
#: and KV head (PackGQA).
SMS_PER_ITEM = 1

#: The KV tile (FA3 kBlockN, causal, bf16; fa3/tile_size.h): rule 3's exact block b. Every tile boundary inside
#: a segment is a max/rescale point; a segment is whole tiles.
KEY_TILE = {64: 128, 128: 128, 256: 80}


def occupancy(kv_heads: int, batch: int) -> int:
    """SMs that one segment of every output of a single-position call occupies: one work item per request and MODEL
    KV head (not a rank's, so every tensor-parallel layout binds the same schedule), ``SMS_PER_ITEM`` SMs each."""
    if batch < 1 or kv_heads < 1:
        raise ValueError(f"occupancy needs batch >= 1 and kv_heads >= 1 (got {batch}, {kv_heads})")
    return batch * kv_heads * SMS_PER_ITEM


#: ``target_batch=DECLARED``: take the deployment's declaration (``spec.TARGET_BATCH``, which may be ``None``).
DECLARED = "declared"


def schedule_for(head_dim: int, max_context: int | None = None, *, target_batch: int | None | str = DECLARED,
                 kv_heads: int | None = None) -> schedule_policy.Segments:
    """Rule 3 for this reducer: ``n = max_context`` (default ``spec.LONGEST_CONTEXT``), ``b = KEY_TILE[head_dim]``.
    ``target_batch`` left out is the deployment's declaration; ``None`` gives ``p = 1``, hence ``G = 1``: one
    segment of the declared longest context."""
    if head_dim not in KEY_TILE:
        raise ValueError(f"gqa_sm90: no KV tile for head_dim={head_dim}")
    if isinstance(target_batch, str):
        if target_batch != DECLARED:
            raise ValueError(f"target_batch must be a batch, None or DECLARED (got {target_batch!r})")
        target_batch = spec.TARGET_BATCH
    n = spec.LONGEST_CONTEXT if max_context is None else int(max_context)
    kv_heads = spec.MODEL_KV_HEADS if kv_heads is None else kv_heads
    occupied = None if target_batch is None else occupancy(kv_heads, target_batch)
    return schedule_policy.reduce(n, b=KEY_TILE[head_dim], min_segment=SOFTMAX_SHORTEST_SEGMENT,
                                  p=schedule_policy.workers(DEVICE_SMS_SM90, occupied),
                                  max_segments=SOFTMAX_SEGMENT_CAP)


def seg_for(head_dim: int, **kw) -> int:
    """The segment span the cores hand the kernel for this head dim: ``schedule_for(head_dim, ...).S``. Rows of at
    most S keys are one segment (the one-pass bits); longer rows are served exactly, with more segments."""
    return schedule_for(head_dim, **kw).S


def record() -> dict:
    """What this process bound, for the trainer/engine comparison (``target_batch.schedule_record``)."""
    return {"target_batch": spec.TARGET_BATCH, "longest_context": spec.LONGEST_CONTEXT,
            "model_kv_heads": spec.MODEL_KV_HEADS, "sms": DEVICE_SMS_SM90,
            "min_segment": SOFTMAX_SHORTEST_SEGMENT, "max_segments": SOFTMAX_SEGMENT_CAP,
            "seg_tokens": {str(d): seg_for(d) for d in spec.SEG_HEAD_DIMS}}


__all__ = ["DECLARED", "KEY_TILE", "SMS_PER_ITEM", "SOFTMAX_SEGMENT_CAP", "SOFTMAX_SHORTEST_SEGMENT", "occupancy",
           "record", "schedule_for", "seg_for"]
