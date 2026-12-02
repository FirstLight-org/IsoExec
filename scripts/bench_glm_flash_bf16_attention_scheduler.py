"""Run the real vLLM scheduler and assert the direct BF16 sparse selection, APC and graph path."""
import argparse
import importlib.util
import os
from pathlib import Path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--expect", required=True, choices=("causal", "scored"))
    p.add_argument("--gsm-inputs", type=Path)
    p.add_argument("--expect-kda", choices=("explicit", "fused"))
    p.add_argument("--expect-length", choices=("fixed", "live"))
    p.add_argument("--expect-kda-prefill", choices=("explicit", "packed"))
    p.add_argument("--expect-persistent-moe", action="store_true")
    p.add_argument("--expect-kda-roots", action="store_true")
    p.add_argument("--expect-kda-record-publication", action="store_true", help="check physical KDA prefix publication flags on eager calls")
    p.add_argument("--expect-kda-input-gemm", action="store_true", help="check the bound large packed KDA input GEMM")
    p.add_argument("--expect-kda-convolution", action="store_true", help="require the combined convolution/row on every actual KDA decode call")
    p.add_argument("--expect-sparse-backing", action="store_true")
    p.add_argument("--requests", type=int, default=16)
    p.add_argument("--max-batched-tokens", choices=(256, 1024), type=int, default=256)
    p.add_argument("--gsm-waves", type=int, default=1, help="reset APC between waves and verify all hashes and admission peaks")
    p.add_argument("--ablate-kda-root", action="store_true", help="alternate reference and on-chip O using the same engine")
    p.add_argument("--o-control-tree", type=Path, help="checkout with the preceding separate-leaf KDA provider")
    args = p.parse_args()
    if args.ablate_kda_root != (args.o_control_tree is not None):
        p.error("within-engine O A/B requires both --ablate-kda-root and --o-control-tree")
    if args.ablate_kda_root and (args.gsm_waves < 6 or args.gsm_inputs is None):
        p.error("alternating O requires inputs and at least six waves")
    if args.gsm_waves < 1:
        p.error("gsm-waves must be positive")
    if args.requests < 2 or args.requests > 128:
        p.error("requests must be 2..128")
    os.environ.update(VLLM_HOST_IP="127.0.0.1", NCCL_SOCKET_IFNAME="=lo", GLOO_SOCKET_IFNAME="lo",
                      NCCL_SOCKET_FAMILY="AF_INET", NCCL_IB_DISABLE="1")
    test = Path(__file__).resolve().parents[1] / "isoexec/models/glm5_3_flash/tests/prefix_cache_engine_gpu.py"
    spec = importlib.util.spec_from_file_location("prefix_cache_engine_gpu", test)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.run(checkpoint=str(args.checkpoint), member_mode=args.expect, gsm_inputs=args.gsm_inputs,
               requests=args.requests, kda_mode=args.expect_kda, length_mode=args.expect_length,
               kda_prefill=args.expect_kda_prefill, persistent_moe=args.expect_persistent_moe,
               kda_roots=args.expect_kda_roots, max_batched_tokens=args.max_batched_tokens,
               gsm_waves=args.gsm_waves, ablate_kda_root=args.ablate_kda_root, o_control_tree=args.o_control_tree,
               kda_convolution=args.expect_kda_convolution, kda_input_gemm=args.expect_kda_input_gemm,
               expect_sparse_backing=args.expect_sparse_backing, kda_publication=args.expect_kda_record_publication)
