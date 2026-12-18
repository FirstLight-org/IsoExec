"""DeepSeek-V4.1's native low-bit quantizers; each block lies inside one token, so every rule is batch-independent.
``rows`` cite the precision table of ``docs/v41-flash-lowbit.md``."""
from __future__ import annotations

from dataclasses import dataclass

RECIPE = "sm100_ckpt_actor"
ARITHMETIC = "deepseek_v41_ckpt_actor_v2"


@dataclass(frozen=True)
class Quantizer:
    name: str
    block: int                 # channels per scale
    codes: str
    scale: str
    rule: str
    native: str                # the native producer it equals byte for byte
    rows: tuple


Q_FI = Quantizer(
    "q_fi", 32, "e4m3", "ue8m0",
    "nm = fl(amax * fl(1/448)); e = biased_exp(nm) + (mantissa != 0) (no bump when nm <= 2^-127), at most 254; "
    "nm <= 0 -> e = 0 and zero codes; code = cvt.rn.satfinite.e4m3(clamp(fl(x * 2^(127 - e)), +-448)); no amax "
    "floor; -0 kept (0x80); BF16 or FP32 input, amax in the input's values",
    "FlashInfer mxfp8_quantize (CuTe-DSL), vLLM 0.33 before every mm_mxfp8 and the routed FC1; TRT-LLM-gen FC1 "
    "epilogue on the FP32 SwiGLU for FC2's input",
    (6, 9, 27, 30, 34, 36))

Q_DG = Quantizer(
    "q_dg", 32, "e4m3", "ue8m0",
    "on BF16 values: e = max(((bits16(amax) + 0x7f - 0x60) >> 7) - 8, 105) (the exact ceiling of amax / 448, "
    "exponent floored at 2^-22); code = e4m3_satfinite(bf16(x * 2^(127 - e)))",
    "DeepGEMM QuantizeToFP8 epilogue (kWithOutputSF), fp8_einsum wo_a -> wo_b's input",
    (23,))

Q_ATTN = Quantizer(
    "q_attn", 32, "e4m3", "ue8m0",
    "on FP32 unnormalized O and the FP32 normalizer os of its (token, head): amax = max(fl(max|o| * os), fl(1e-4)); "
    "sf = fl(amax / 448) (IEEE); e = ceil(log2 sf) from the bits; code = cvt.rn.satfinite.e4m3(fl(o * fl(os * "
    "2^-e))); O is never rounded to BF16",
    "FlashMLA mega attention (vllm-project/FlashMLA e2afa5fd) output cast",
    ("22h",))

Q_NVFP4_KV = Quantizer(
    "q_nvfp4_kv", 16, "e2m1", "e4m3",
    "s = e4m3_rn(clamp(fl(amax * fl(1/6)), 2^-9, 448)); code = cvt.rn.satfinite.e2m1(div_rn(x, s)); no global scale",
    "vLLM 0.33 fused_compress_quant_cache NVFP4 288 B compressed-KV record",
    (16,))

REQUANT_FP8_32X32 = Quantizer(
    "requant_fp8_32x32", 32 * 32, "e4m3", "ue8m0",
    "native SkyRL's export of the BF16 weight, Q = 448: s = 2^ceil(log2(clamp(amax / Q, 2^-127, 2^127))) (1 for a zero "
    "block); code = e4m3(x / s) (PyTorch's cast: nearest even, saturating, -0 kept)",
    "megatron-bridge quantize_fp8_e4m3fn_like_scale (block 32, E8M0 scale) as SkyRL's V4.1 bridge calls it at weight sync",
    ())

REQUANT_FP4_1X32 = Quantizer(
    "requant_fp4_1x32", 32, "e2m1", "ue8m0",
    "native SkyRL's export of the BF16 weight, Q = 6, the same scale rule per 1 x 32 block along K; code = "
    "bucketize(|x / s|, [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5]) (ties to the smaller magnitude), sign for x / s < 0 "
    "(-0 -> +0); low nibble = even K",
    "megatron-bridge quantize_mxfp4_e2m1_like_scale (E8M0 scale) as SkyRL's V4.1 bridge calls it for routed experts",
    ())

QUANTIZERS = {q.name: q for q in (Q_FI, Q_DG, Q_ATTN, Q_NVFP4_KV, REQUANT_FP8_32X32, REQUANT_FP4_1X32)}

#: Block-scaled MMA K32 chains over ascending K from +0; the two operand pairs fold differently.
REDUCER_FP8 = "mxchain32.e4m3_e4m3.ue8m0"
REDUCER_FP8_FP4 = "mxchain32.e4m3_e2m1.ue8m0"

#: The quantizer of each dense FP8 GEMM's activation.
DENSE_INPUTS = {
    "attn.wq_a|attn.wkv": "q_fi",
    "attn.wq_b": "q_fi",                   # q_norm's BF16 output, shared with the indexer's wq_b
    "attn.indexer.wq_b": "q_fi",
    "attn.wo_b": "q_dg",                   # wo_a's epilogue
    "ffn.shared_experts.w1|w3": "q_fi",
    "ffn.shared_experts.w2": "q_fi",       # on the double-rounded BF16 SwiGLU
    "engram.wkv": "table",                 # the Engram table row is already MXFP8
}

#: N1: the mHC mix GEMM reads ``fn`` as RN-even TF32, fed as two exact BF16 pieces.
MHC_FN = "tf32_rn_even_as_2_bf16_pieces"
#: N9: ``w_k = s_k * div_full(1.5, sum)``; the sum is the rule-2 chain in ascending expert id (schedule, not rounding).
ROUTER_RENORM = "native"
