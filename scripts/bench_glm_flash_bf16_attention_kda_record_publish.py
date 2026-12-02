"""Freeze and replay mixed KDA prefix destinations, checking both physical publication paths."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from bench_glm_flash_bf16_attention import compare_bits
from bench_glm_flash_bf16_attention_kda_source import frozen_kda_extension
from isoexec.ops.kda.glm_sm100 import ops
from isoexec.ops.kda.tests._fixtures import cu_of, require_sm100


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control-tree", required=True, type=Path)
    p.add_argument("--heads", required=True, type=int)
    a = p.parse_args()
    require_sm100()
    frozen, identity = frozen_kda_extension(a.control_tree)
    local = ops.extension()
    assert local.rec_bytes() == frozen.rec_bytes() and local.carry_bytes() == frozen.carry_bytes() + 16
    h = a.heads
    torch.manual_seed(990 + h)
    lengths = [9, 8, 31, 21, 1]
    n = len(lengths)
    def tensors(count):
        shape = (count, h, 128)
        return ([torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
                + [-torch.rand(shape, device="cuda"), torch.rand((count, h), device="cuda", dtype=torch.bfloat16)])
    base = ops.KdaState(12, h)
    base.data[0].fill_(0xad)
    base.data[-1].fill_(0x3c)
    prefix, initial = {}, {}
    # Crossed output and input slots exercise phase-one open rows. Equal, nonzero
    # chunk-boundary states isolate that dependency from phase-two state transfers.
    common_state = torch.randn((h, 128, 128), device="cuda")
    for slot in (1, 3, 4, 6):
        initial[slot] = common_state
        base.load_state(slot, initial[slot])
        prefix[slot] = tensors(slot + 5)
        with patch.object(ops, "extension", return_value=frozen):
            ops.prefill(*prefix[slot], cu_of([slot + 5]), base, torch.tensor([slot], device="cuda", dtype=torch.int32))
    pools = [ops.KdaState(12, h) for _ in range(2)]
    numbers = tensors(sum(lengths))
    cu = cu_of(lengths)
    si = torch.tensor([1, 1, 3, 4, 6], device="cuda", dtype=torch.int32)
    so = torch.tensor([7, 1, 5, 6, 10], device="cuda", dtype=torch.int32)
    mask = torch.zeros(n, device="cuda", dtype=torch.bool)
    original_empty = torch.empty
    scratch = []
    graphs, outputs = [], []
    for lib, pool in zip((frozen, local), pools):
        def create(*args, **kwargs):
            buf = original_empty(*args, **kwargs)
            if lib is local and buf.dtype == torch.uint8 and tuple(buf.shape) == (n, h, local.carry_bytes()):
                scratch.append(buf)
            return buf
        with patch.object(ops, "extension", return_value=lib), patch.object(torch, "empty", create):
            def call():
                return ops.prefill(*numbers, cu, pool, si, so, has_initial=mask)
            pool.data.copy_(base.data)
            call()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs.append(call())
        graphs.append(graph)
    marker = scratch[-1][:, :, -16:-12].view(torch.int32).squeeze(-1)
    cases = [
        ([True, True, True, False, False], [7, 1, 5, 6, 10]),
        ([False, False, False, False, False], [1, 3, 4, 6, 10]),
        ([True, True, True, True, True], [3, 4, 6, 1, 10]),
    ]
    observed = []
    for valid, dst in cases:
        mask.copy_(torch.tensor(valid, device="cuda", dtype=torch.bool))
        so.copy_(torch.tensor(dst, device="cuda", dtype=torch.int32))
        for pool, graph in zip(pools, graphs):
            pool.data.copy_(base.data)
            graph.replay()
        compare_bits(*outputs, "frozen output")
        checked = compare_bits(pools[0].data, pools[1].data, "full pool including both guard slots")
        all_inputs = si.tolist()
        expected = [s not in {i for i, active in zip(all_inputs, valid) if active} and dst.count(s) == 1 for s in dst]
        assert marker.tolist() == [[int(v)] * h for v in expected]
        offset = 0
        for lane, length in enumerate(lengths):
            src = all_inputs[lane]
            suffix = [t[offset:offset + length] for t in numbers]
            seq = [torch.cat((u, v)) for u, v in zip(prefix[src], suffix)] if valid[lane] else suffix
            h0 = initial[src].unsqueeze(0) if valid[lane] else None
            with patch.object(ops, "extension", return_value=frozen):
                reference, ref_state = ops.forward(*seq, cu_of([seq[0].size(0)]), h0, output_final_state=True)
            compare_bits(outputs[1][offset:offset+length], reference[-length:], "trainer output")
            compare_bits(ops.record_state(pools[1], so[lane:lane+1]), ref_state, "trainer FP32 state")
            offset += length
        observed.append(dict(valid=valid, destinations=dst, direct_flags=expected, frozen_record_bytes=checked))
    print(json.dumps(dict(control=identity, heads=h, graph_replay=True, cases=observed)), flush=True)


if __name__ == "__main__":
    main()
