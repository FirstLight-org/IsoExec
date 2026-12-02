"""Check every 64-row KDA prefill residue across chunks against the frozen CUDA record and trainer."""
import argparse
import itertools
import json
from pathlib import Path
from unittest.mock import patch

import torch

from bench_glm_flash_bf16_attention import compare_bits
from bench_glm_flash_bf16_attention_kda_source import frozen_kda_extension
from isoexec.ops.kda.glm_sm100 import integration, ops
from isoexec.ops.kda.tests._fixtures import cu_of, require_sm100


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-tree", type=Path, required=True)
    parser.add_argument("--heads", type=int, choices=(1, 8, 16), required=True)
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    require_sm100()
    frozen, identity = frozen_kda_extension(a.control_tree)
    layers = [frozen, ops.extension()]
    torch.manual_seed(281 + a.heads)
    prefix = [1, 17, 48, 63] if a.smoke else list(range(1, 65))
    following = [1 + (j * 37) % 79 for j in range(len(prefix))]
    total = [l + r for l, r in zip(prefix, following)]
    starts = list(itertools.accumulate([0] + total))[:-1]
    shape = (sum(total), a.heads, 128)
    q, k, v, f = [torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(4)]
    b = torch.randn(sum(total), a.heads, device="cuda", dtype=torch.bfloat16)
    bias, alog = (torch.randn(n, device="cuda") for n in (a.heads * 128, a.heads))
    decay = integration.forget_gate(f.view(sum(total), -1), bias, alog, -5.).view(shape)
    beta = integration.sigmoid_beta(b)
    initial = torch.randn(len(prefix), a.heads, 128, 128, device="cuda")
    slots = torch.arange(1, len(prefix) + 1, device="cuda", dtype=torch.int32)
    with patch.object(ops, "extension", return_value=frozen):
        reference, state = ops.forward(q, k, v, decay, beta, cu_of(total), initial, output_final_state=True)
    receipts = {}
    for raw in (False, True):
        pools = [ops.KdaState(len(prefix) + 2, a.heads) for _ in layers]
        for pool in pools:
            pool.data[0].fill_(0xa5)
            pool.data[-1].fill_(0x37)
            for i, source in enumerate(initial):
                pool.load_state(i + 1, source)
        checks = []
        for continuation, lengths in ((False, prefix), (True, following)):
            pos = [start + (n if continuation else 0) for start, n in zip(starts, prefix)]
            take = torch.tensor([j for start, n in zip(pos, lengths) for j in range(start, start + n)], device="cuda")
            tensors = [t[take] for t in (q, k, v, f if raw else decay, b if raw else beta)]
            output = []
            for lib, pool in zip(layers, pools):
                with patch.object(ops, "extension", return_value=lib):
                    output.append(ops.prefill(*tensors, cu_of(lengths), pool, slots,
                                              raw_gate=(bias, alog, -5.) if raw else None))
            elements = compare_bits(*output, "earlier source output")
            compare_bits(output[1], reference[take], "single whole-sequence training forward")
            bytes_checked = compare_bits(pools[0].data, pools[1].data, "all active and inactive physical record bytes")
            assert torch.all(pools[1].data[0] == 0xa5) and torch.all(pools[1].data[-1] == 0x37)
            checks.append(dict(live_bf16_outputs=elements, complete_record_bytes=bytes_checked))
        checked_states = compare_bits(ops.record_state(pools[1], slots), state, "FP32 whole-sequence trainer state")
        receipts["fused" if raw else "explicit"] = dict(checks=checks, fp32_states=checked_states)
    print(json.dumps(dict(control=identity, heads=a.heads, prefixes=prefix, continuations=following,
                          policy="64-row fixed schedule, all output bytes and reconstructed states",
                          receipts=receipts)), flush=True)


if __name__ == "__main__":
    main()
