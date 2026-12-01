"""Compare graph decode page transitions with the frozen pointer-list and vLLM batch_memcpy."""
import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch

from bench_glm_flash_bf16_attention import cupti_breakdown
from bench_glm_flash_sparse import device_occupancy
from isoexec.models.glm5_3_flash.prefix import move
from isoexec.ops.kda.glm_sm100 import record_layout
from isoexec.ops.kda.slot_reset_sm100 import extension, transition_decode_pages


def metadata(batch, mode, capacity, cols):
    rng = random.Random(8191)
    pos = [rng.randint(1, 191) for _ in range(batch)]
    if mode == 'open':
        pos = [65] * batch
    elif mode == 'close':
        pos = [128] * batch
    elif mode == 'fresh':
        pos = [0] * batch
    elif mode == 'edges':
        pos = [(-17, 0, 63, 64, 128, 256, 2048, 160, 64, 64, 64, 64)[i % 12] for i in range(batch)]
    valid = [mode != 'edges' or i % 12 != 7 for i in range(batch)]
    table = torch.zeros(batch, cols * 2, dtype=torch.int32)[:, ::2]
    for i, p in enumerate(pos):
        c = p // 64
        if not 0 <= c < cols:
            continue
        dst = 1 + batch + i
        table[i, c] = dst
        if c:
            table[i, c - 1] = 1 + i // 2
        if mode == 'edges':
            if i % 12 == 8:
                table[i, c - 1] = capacity + 7
            elif i % 12 == 9:
                table[i, c] = -1
            elif i % 12 == 10:
                table[i, c - 1] = dst
            elif i % 12 == 11:
                table[i, c] = capacity + 9
    return pos, valid, table


def logical_oracle(layout, table, pos, valid, width):
    expected = layout.clone()
    slots = []
    for i, value in enumerate(pos):
        col = value // 64
        dst = int(table[i, col]) if valid[i] and 0 <= col < table.shape[1] else 0
        slot = dst if 0 < dst < layout.shape[0] else 0
        slots.append(slot)
        if not slot or value % 64:
            continue
        if value == 0:
            expected[slot, :width].zero_()
        else:
            src = int(table[i, col - 1])
            if 0 < src < layout.shape[0]:
                expected[slot, :width].copy_(layout[src, :width])
    return expected, slots


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--heads', type=int, default=16)
    parser.add_argument('--batch', type=int, required=True)
    parser.add_argument('--mode', choices=('open','mixed','close','fresh','edges'), required=True)
    parser.add_argument('--small', action='store_true', help='check unaligned row base, stride and partial tail')
    parser.add_argument('--rounds', type=int, default=11)
    args = parser.parse_args()
    if min(args.batch, args.heads, args.rounds) < 1:
        parser.error('positive heads, batch and rounds are required')
    capacity, columns = 2 * args.batch + 1, 24
    width = 545 if args.small else args.heads * (record_layout.REC_BYTES + 3 * 128 * 3 * 2)
    offset, pad = (1, 7) if args.small else (0, 16)
    stride = offset + width + pad
    torch.manual_seed(9451)
    source = torch.randint(0, 256, (capacity, stride), dtype=torch.uint8, device='cuda')
    stores = {arm: source.clone() for arm in ('reference','candidate')}
    raw = {arm: t[:, offset:offset+width] for arm,t in stores.items()}
    tile = 32768
    tile_offsets = torch.arange(0, width, tile, device='cuda', dtype=torch.int64)
    pool = SimpleNamespace(raw=raw['reference'], zero_page=torch.zeros(width, dtype=torch.uint8, device='cuda'),
                           tile_offsets=tile_offsets, tile_sizes=(width-tile_offsets).clamp(max=tile).int())
    req = torch.arange(args.batch, device='cuda', dtype=torch.int64)
    pos_values, valid_values, host_table = metadata(args.batch,args.mode,capacity,columns)
    # Storage views make table, positions and masks independent of contiguous-layout assumptions.
    table = torch.empty((args.batch, columns*2), dtype=torch.int32, device='cuda')[:,::2]
    table.copy_(host_table)
    pos = torch.empty(2*args.batch,dtype=torch.int64,device='cuda')[::2]
    valid = torch.empty(2*args.batch,dtype=torch.bool,device='cuda')[::2]
    pos.copy_(torch.tensor(pos_values));valid.copy_(torch.tensor(valid_values))
    def reference():
        return torch.where(valid, move(pool, table, req, pos, 64, valid), 0)
    def candidate():
        return transition_decode_pages(raw['candidate'], table, pos, valid, 64)
    providers = dict(reference=reference, candidate=candidate)
    graphs, outputs = {}, {}
    for arm, fn in providers.items():
        fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs[arm] = fn()
        graphs[arm] = graph
    def validate(values, masks, table_image):
        for arm, graph in graphs.items():
            stores[arm].copy_(source)
            graph.replay()
        want, slots = logical_oracle(source[:,offset:], table_image, values, masks, width)
        for arm in providers:
            assert outputs[arm].tolist() == slots, arm
            assert torch.equal(stores[arm][:,offset:],want), arm
            assert torch.equal(stores[arm][:,:offset],source[:,:offset]), arm
        assert torch.equal(stores['candidate'], stores['reference'])
    validate(pos_values,valid_values,host_table)
    alt_pos, alt_valid, alt_table = metadata(args.batch,'fresh' if args.mode=='edges' else 'edges',capacity,columns)
    pos.copy_(torch.tensor(alt_pos));valid.copy_(torch.tensor(alt_valid));table.copy_(alt_table)
    validate(alt_pos,alt_valid,alt_table)
    pos.copy_(torch.tensor(pos_values));valid.copy_(torch.tensor(valid_values));table.copy_(host_table)
    active = device_occupancy()
    times, clean = {arm: [] for arm in providers}, []
    for r in range(args.rounds):
        occupied=active()
        for arm in (('candidate','reference') if r%2 else ('reference','candidate')):
            stores[arm].copy_(source)
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(8):
                graphs[arm].replay()
            stop.record();stop.synchronize()
            times[arm].append(start.elapsed_time(stop)*1000/8)
        clean.append(not (occupied or active()))
    medians={a:statistics.median(v for v,ok in zip(vals,clean) if ok) if any(clean) else None for a,vals in times.items()}
    profiles={a:cupti_breakdown(fn, lambda a=a:stores[a].copy_(source)) for a,fn in providers.items()}
    print(json.dumps(dict(mode=args.mode,batch=args.batch,heads=args.heads,positions=pos_values,valid=valid_values,
                          width=width,stride=stride,capacity=capacity,pages_compared=capacity*stride,
                          host_metadata_and_all_page_bytes=True,clean=clean,rounds_us=times,median_us=medians,cupti=profiles,
                          binary_sha256=hashlib.sha256(Path(extension().__file__).read_bytes()).hexdigest())),flush=True)


if __name__=='__main__':
    main()
