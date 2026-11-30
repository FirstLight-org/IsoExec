"""GLM-5.3-Flash pooled sparse attention on SM100: constants of the selector and the absorbed attention (README).

ONE numerical program per region: every row -- engine prefill, chunked prefill, decode and the trainer's full
sequence -- runs the absorbed (ABS) expression on the dual-rail leaf. There is no second (projected) program and no
per-token program tag. Every segment count and length comes from the numerical-schedule policy
(``isoexec.ops.schedule_policy``, version 7.4) through ``schedule.py``.
"""

from __future__ import annotations

ARCH = "sm100"
OP_SELECT = "attention.dsa.glm_kpool_nope.select"
OP_ATTN_ABS = "attention.dsa.glm_kpool_nope.attn_abs"

#: v2: the index-head sum is the policy's ONE segment of 32 heads on 8 lanes (v1: two segments of 16).
IMPL_SELECT = "sm100_glm_kpool_select_v2"
#: v3: the absorbed program on sparse_sm100's dual-rail leaf (2112-slot list), bf16 latent / V4.1 FP8 latent cache.
IMPL_ATTN_ABS = "sm100_glm_kpool_abs_v3"
IMPL_ATTN_ABS_FP8 = "sm100_glm_kpool_abs_fp8_v3"

# ---- deployment-fixed geometry (GLM-5.3-Flash config.json) ------------------------------------------
H_IDX = 32                 #: index_n_heads
D_IDX = 128                #: index_head_dim
POOL = 4                   #: index_kpool (P)
TOPK = 2048                #: index_topk
SLOTS = TOPK + POOL - 1    #: 2051 table columns = the member list's capacity
H = 64                     #: num_attention_heads
D_HEAD = 256               #: qk_nope_head_dim == v_head_dim (qk_rope_head_dim == 0)
D_LAT = 512                #: kv_lora_rank
TILE = 64                  #: the dual-rail leaf's block (list positions per online-softmax tile)

# ---- selector recipe -------------------------------------------------------------------------------
POOL_PROGRAM = ("fp32 gate+ape; softmax over the P slots per channel (max, expf, left-fold sum, IEEE "
                "div); probability -> bf16; bf16(p*k); fp32 left fold over slots from +0; one bf16 round")
SCORE_CHAIN = "mma.sync.m16n8k16 bf16xbf16->fp32, Didx in 8 ascending k-steps from zero"
SCORE_HEAD_SUM = ("one segment of 32 heads, 8 interleaved lanes (lane l: heads l, l+8, l+16, l+24, chain from +0), "
                  "lanes by the adjacent tree, then + 0")
SCORE_SCALES = "relu(dot * fp32(Didx**-0.5)) * (fp32(weight) * fp32(Hidx**-0.5))"
TIE_POLICY = "score descending (+0 == -0, NaN highest), then pool index ascending"
TABLE_LAYOUT = ("slots [0, topk): selected pools in rank order, each P ascending tokens, -1 past the "
                "selected count; slots [topk, topk+P-1): the incomplete causal tail, -1 past it; "
                "padded queries all -1")
LIST_LAYOUT = ("the members ascending (selected pools by pool index, each P tokens, then the tail), as latent cache "
               "rows, -1 padded to the policy's list capacity")

__all__ = [n for n in dir() if n.isupper()]
