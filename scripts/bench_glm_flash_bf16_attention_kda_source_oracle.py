"""Check both implementations and the trainer's whole-sequence chunk schedule on changing cache slots."""
import random

from argparse import ArgumentParser
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from bench_glm_flash_bf16_attention_kda_source import frozen_kda_extension
import torch

from isoexec.ops.kda.glm_sm100 import integration, ops
from isoexec.ops.kda.tests._fixtures import cu_of, require_sm100


RESIDUES = [1, 14, 15, 16, 31, 47, 62, 63, 64, 65]


CASES = {
    "smoke": (1, [63], 2, False), "tp8": (8, RESIDUES, 66, False), "tp4": (16, RESIDUES, 66, False),
    "rolling23": (16, [1 + (17 * i + 13) % 83 for i in range(21)], 13, True),
    "rolling79": (16, [1 + (17 * i + 13) % 83 for i in range(77)], 13, True),
    "rolling167": (8, [1 + (17 * i + 13) % 83 for i in range(165)], 13, True),
}

@torch.inference_mode()
def run(heads, prefix, steps, rolling, frozen_module, with_convolution=False, synchronize=False):
    require_sm100()
    torch.manual_seed(719 + heads)
    lanes = len(prefix) + 2
    rng = random.Random(709 + lanes)
    sequences = list(range(len(prefix)))
    # Every live sequence starts and finishes. Interior steps pause and re-admit an arbitrary subset.
    active = [sequences if step == 0 or step == steps - 1 or not rolling else
              rng.sample(sequences, rng.randint(1, len(sequences))) for step in range(steps)]
    lengths = [n + sum(seq in group for group in active) for seq, n in enumerate(prefix)]
    total = sum(lengths)
    shape = (total, heads, 128)
    q, k, v = [torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    if with_convolution:
        from isoexec.ops.gdn.conv_sm100 import ops as conv
        raw = torch.stack([q, k, v], 1).reshape(total, -1)
        width = raw.shape[1]
        taps = torch.randn(width, 4, device="cuda", dtype=torch.float32)
        convolved = conv.varlen(raw, taps, cu_seqlens=cu_of(lengths))
        q, k, v = (t.contiguous() for t in convolved.reshape(total, 3, heads, 128).unbind(1))
        # The slot pitch exceeds the three windows and leaves protected tail/canary words.
        storage = [raw.new_full((len(prefix) + 1, width * 3 + 12), 3.125) for _ in range(2)]
        windows = [t[:, :width*3].view(-1, width, 3) for t in storage]
        raw_starts = [sum(lengths[:i]) for i in range(len(prefix))]
        for window in windows:
            window[1:].zero_()
            for slot, (start, n) in enumerate(zip(raw_starts, prefix), 1):
                size = min(3, n)
                window[slot, :, -size:] = raw[start+n-size:start+n].T
    f = torch.randn(total, heads * 128, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(total, heads, device="cuda", dtype=torch.bfloat16)
    bias, alog = (torch.randn(n, device="cuda") for n in (heads * 128, heads))
    g = integration.forget_gate(f, bias, alog, -5.0).view(shape)
    beta = integration.sigmoid_beta(b)
    initial = torch.randn(len(prefix), heads, 128, 128, device="cuda")
    trainer, trainer_state = ops.forward(q, k, v, g, beta, cu_of(lengths), initial, output_final_state=True)
    if synchronize:
        torch.cuda.synchronize()
    slots = torch.arange(1, len(prefix) + 1, device="cuda", dtype=torch.int32)
    pools = [ops.KdaState(len(prefix) + 1, heads) for _ in range(2)]
    starts = [sum(lengths[:i]) for i in range(len(prefix))]
    selected = torch.tensor([j for start, n in zip(starts, prefix) for j in range(start, start + n)], device="cuda")
    for pool in pools:
        pool.data[0].fill_(0xa5)  # a nonzero protected record for the positive null block
        for i, state in enumerate(initial):
            pool.load_state(i + 1, state)
        out = ops.prefill(*(t[selected] for t in (q, k, v, g, beta)), cu_of(prefix), pool, slots)
        if synchronize:
            torch.cuda.synchronize()
        assert torch.equal(out.view(torch.uint8), trainer[selected].view(torch.uint8))
    frozen = pools[0].data.clone()
    # One strided QKV buffer matches projection storage. Captured pointers stay fixed while data and slots change.
    packed = torch.zeros(lanes, 3, heads, 128, device="cuda", dtype=torch.bfloat16)
    raw_f, raw_b = [t.new_zeros((lanes, t.size(1))) for t in (f, b)]
    slot_input = slots.new_full((lanes,), -1)
    graphs, outputs = [], []
    for fused, pool in zip((False, True), pools):
        def decode():
            with nullcontext() if fused else patch.object(ops, "extension", return_value=frozen_module):
                operands = packed
                convolution = None
                if with_convolution:
                    if fused:
                        convolution = (windows[1], taps)
                    else:
                        mixed = conv.update(packed.flatten(1), windows[0], taps, cache_indices=slot_input, null_block_id=0)
                        operands = mixed.view_as(packed)
                return ops.decode_step_fused(*operands.unbind(1), raw_f, raw_b, bias, alog, -5.0, pool, slot_input,
                                             null_slot=0, convolution=convolution)
        decode()  # warm with only null lanes
        if synchronize:
            torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs.append(decode())
        graphs.append(graph)
    assert all(torch.equal(p.data, frozen) for p in pools)
    cursor = torch.tensor([start + n for start, n in zip(starts, prefix)], device="cuda")
    for step, sequence_ids in enumerate(active):
        ids = torch.tensor(sequence_ids, device="cuda")
        order = ids[torch.randperm(len(sequence_ids), device="cuda")]
        lane_order = torch.randperm(lanes, device="cuda")
        live, masked = lane_order[:len(sequence_ids)], lane_order[len(sequence_ids):]
        indices = cursor[order]
        cursor[order] += 1
        slot_input.fill_(-1)
        slot_input[masked[::2]] = 0
        slot_input[live] = slots[order]
        paused = sorted(set(sequences).difference(sequence_ids))
        paused_slots = slots[torch.tensor(paused, device="cuda", dtype=torch.int64)]
        before = pools[1].data[paused_slots] if paused else None
        if with_convolution:
            packed[live] = raw[indices].view(-1, 3, heads, 128)
        else:
            for dst, src in zip(packed.unbind(1), (q, k, v)):
                dst[live] = src[indices]
        raw_f[live], raw_b[live] = f[indices], b[indices]
        for graph in graphs:
            graph.replay()
            if synchronize:
                torch.cuda.synchronize()
        assert torch.equal(outputs[0].view(torch.uint8), outputs[1].view(torch.uint8)), step
        assert torch.equal(outputs[1][live].view(torch.uint8), trainer[indices].view(torch.uint8)), step
        assert not torch.count_nonzero(outputs[1][masked].view(torch.uint8)).item(), step
        assert torch.equal(pools[0].data, pools[1].data), step
        if with_convolution:
            assert torch.equal(storage[0].view(torch.uint8), storage[1].view(torch.uint8)), step
        if paused:
            assert torch.equal(before, pools[1].data[paused_slots]), step
    assert torch.equal(pools[1].data[0], frozen[0])
    assert torch.equal(ops.record_state(pools[1], slots).view(torch.uint8), trainer_state.view(torch.uint8))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--control-tree", required=True, type=Path)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--convolution", action="store_true")
    args = parser.parse_args()
    module, frozen_id = frozen_kda_extension(args.control_tree)
    run(*CASES[args.case], module, args.convolution, synchronize=args.case == "smoke")
    print("PASS", args.case, "frozen", frozen_id, flush=True)
