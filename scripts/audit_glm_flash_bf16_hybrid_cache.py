"""Compare observed stock allocation with exact GLM state payloads and explicit resident-memory bounds."""
import argparse
import hashlib
import json
import re
from pathlib import Path

from isoexec.models.glm5_3_flash.engine import BLOCK_SIZE, record_bytes
from isoexec.ops.kda.glm_sm100 import record_layout as layout


def audit(config, served, server_log):
    model = config.get("text_config", config)
    kda = model["linear_attn_config"]
    layers = len(kda["kda_layers"])
    sparse = len(kda["full_attn_layers"])
    tp = served["tp"]
    heads = kda["num_heads"] // tp
    assert heads * tp == kda["num_heads"] and kda["head_dim"] == layout.HEAD_DIM
    conv = 3 * heads * kda["head_dim"] * (kda["short_conv_kernel_size"] - 1) * 2
    tuples = {
        "scheduled_open": heads * layout.REC_BYTES + conv,
        "boundary_encoded_planes_position": heads * (layout.REC["KB"] + 16) + conv,
        "boundary_raw_fp32_position_implicit_in_aligned_length": heads * kda["head_dim"]**2 * 4 + conv,
    }
    budget = served["cache_bytes_per_rank"]
    row = record_bytes(None, "bf16")
    records = {}
    for kind, width in tuples.items():
        records[kind] = dict(
            bytes_per_rank_per_layer_per_request=width, kda_bytes_for_all_layers=width*layers,
            kda_bytes_for_all_layers_at_max_seqs=width*layers*served["max_num_seqs"],
            tokens_if_every_closed_physical_block_is_kept=BLOCK_SIZE * (budget//(layers*width+sparse*BLOCK_SIZE*row)),
        )
    geometries = set(map(int,re.findall(r"attention block size to ([\d,]+) tokens", server_log.replace(",",""))))
    capacities = {int(v.replace(",","")) for v in re.findall(r"GPU KV cache size: ([\d,]+) tokens", server_log)}
    if len(geometries)!=1 or len(capacities)!=1:
        raise ValueError("expected exactly one native hybrid geometry and token capacity")
    observed=dict(physical_attention_block_tokens=geometries.pop(),reported_capacity_tokens=capacities.pop(),
                  prefix_match_tokens=served["prefix_match_unit"],requested_cache_bytes_per_rank=budget,
                  max_seqs=served["max_num_seqs"],max_model_len=served["max_model_len"],gpu_devices=served["devices"])
    return dict(native_observed=observed,policy_chunk_tokens=BLOCK_SIZE,kda_layers=layers,sparse_layers=sparse,
                heads_per_rank=heads,raw_open_record_bytes_per_head=layout.REC_BYTES,
                conv_bytes_per_layer_and_request=conv,sparse_bytes_per_layer_and_token=row,
                frozen_uniform_64_token_page_capacity=BLOCK_SIZE*(budget//((layers+sparse)*tuples["scheduled_open"])),
                kda_payloads=records)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_config",type=Path)
    parser.add_argument("native_resolved",type=Path)
    parser.add_argument("native_log",type=Path)
    args=parser.parse_args()
    data=audit(json.loads(args.model_config.read_bytes()),json.loads(args.native_resolved.read_bytes()),args.native_log.read_text(errors="replace"))
    data["sha256"]={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in vars(args).items()}
    print(json.dumps(data,indent=2))
