"""The prefix-cache boundary store's slab through a real CuMem level-2 sleep and a staged wake (1 GPU).

Builds a CPR stack whose pools are too small for an arena of their own (every layer declined, as a small model's
are) plus the boundary store's slab, in the ``weights`` pool with ``ISOEXEC_GDN_CPR_SLEEP=1``, so the slab is the
only allocation carrying the private tag. Then ``sleep(2)``, ``wake_up(["weights"])``, ``wake_up(["kv_cache"])``
through the worker hooks, reading at every stage what cumem holds mapped under the tag and the device's used
bytes. Required: the slab is the tagged allocation; the hooks are installed by it; sleep releases it without a
host copy; it is still released after ``wake_up(["weights"])`` (the weight-broadcast window: cumem's table says
asleep and the device holds at least the slab's bytes less than after the next wake); after the staged wake it
is mapped again and a capture into it followed by a restore from it gives the pool's bytes. Reported: the
resident slab, the bytes the sleep released, the bytes mapped after each wake. Last, a level-1 sleep woken in the
other order (``kv_cache``, then ``weights``): no illegal access, and the slab is mapped at the weights wake.

vLLM 0.33's selective wake maps back every tag outside ``cumem.DEFERRABLE_TAGS`` at any wake, so the hooks list
the private tag there (``gdn_cpr_sleep._defer_private_tag``); earlier allocators map only the tags a wake names.
On both the hooks' re-map at ``kv_cache`` is the one that maps the tag.

Usage: ``python cpr_slab_sleep_gpu.py [slab MiB = 256]``.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import torch

D = 128


def main() -> int:
    slab_mb = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    os.environ.update({"ISOEXEC_GDN_KERNEL": "cpr", "ISOEXEC_GDN_NATIVE_KERNELS": "1",
                       "ISOEXEC_GDN_CHUNKED_PREFILL": "1", "ISOEXEC_GDN_CPR_SLEEP": "1",
                       "ISOEXEC_GDN_CPR_APC": "shm", "ISOEXEC_GDN_CPR_APC_MB": str(slab_mb),
                       "ISOEXEC_GDN_CPR_DECODE_TUNE": "0"})
    os.environ.pop("ISOEXEC_GDN_NATIVE_STATE", None)
    from vllm.device_allocator.cumem import CuMemAllocator
    from vllm.v1.worker import gpu_worker

    from isoexec.ops.gdn.gdn_cpr_sm90 import build_state_pool
    from isoexec.ops.gdn.gdn_cpr_sm90.engine_state import boundary_bytes, capture_boundaries, install_boundaries
    from isoexec.ops.gdn.shared import gdn_cpr_sleep as sleep
    from isoexec.ops.gdn.shared import gdn_cpr_state as cs

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    alloc = CuMemAllocator.get_instance()

    # vLLM 0.33's Worker.sleep / wake_up reduced to what they ask of the allocator (CuMemBackend.suspend/resume).
    def stock_sleep(self, level: int = 1):
        alloc.sleep(offload_tags=("weights",) if level == 1 else tuple())

    def stock_wake(self, tags=None):
        alloc.wake_up(tags)

    gpu_worker.Worker.sleep, gpu_worker.Worker.wake_up = stock_sleep, stock_wake
    model = torch.nn.Module()
    worker = object.__new__(gpu_worker.Worker)
    worker.model_runner = SimpleNamespace(model=model)

    def tagged(mapped_only=True):
        return sum(int(d.handle[1]) for d in alloc.pointer_to_data.values()
                   if d.tag == sleep.CPR_SLEEP_TAG and not (mapped_only and d.is_asleep))

    def used():
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        return total - free

    L, hk, hv, cap = 4, 2, 4, 8
    with alloc.use_memory_pool(tag="weights"):
        w = torch.zeros((2 * hk + hv) * D, 4, device=device, dtype=torch.bfloat16)
        layers = [build_state_pool(max_num_seqs=cap, chunk_size=64, conv_weight=w, conv_bias=None,
                                   A_log=torch.zeros(hv, device=device), dt_bias=torch.zeros(hv, device=device),
                                   num_k_heads=hk, head_k_dim=D, num_v_heads=hv, head_v_dim=D, activation="silu",
                                   dtype=torch.bfloat16, device=device) for _ in range(L)]
        slots = cs.cpr_apc_allocate_slab(layers)
    store = cs.CPR_APC_STORE
    ok = True

    def check(cond, msg):
        nonlocal ok
        if not cond:
            ok = False
            print("FAIL:", msg)

    slab = tagged(mapped_only=False)
    check(slots > 0 and hasattr(store, "_slab_flat"), "the slab was not allocated as a tagged arena")
    check(not sleep._ARENAS, "this stack's pools were meant to be declined (too small for an arena)")
    check(slab == store._slab_flat.numel(), f"tagged bytes {slab} != the slab's {store._slab_flat.numel()}")
    check(getattr(gpu_worker.Worker.sleep, "_ix_cpr_sleep", False), "the tagged slab did not install the hooks")
    for ly in layers:
        ly.ssm_state.random_(0, 255)
    rows = list(range(1, cap + 1))
    built = used()
    print(f"built: {L} declined layers, slab {slots} slots = {slab / 2**20:.0f} MiB tagged "
          f"{sleep.CPR_SLEEP_TAG!r} (resident, inside the weights pool); device used {built / 2**20:.0f} MiB")
    for cycle in range(2):
        worker.sleep(2)
        asleep = used()
        check(tagged() == 0, "the slab is still mapped after a level-2 sleep")
        worker.wake_up(["weights"])
        at_weights, used_weights = tagged(), used()
        worker.wake_up(["kv_cache"])
        at_kv, used_kv = tagged(), used()
        check(at_weights == 0, f"{at_weights} tagged bytes are mapped after wake(weights): the slab is resident "
                               "through the weight broadcast")
        check(used_kv - used_weights >= slab, f"the kv_cache wake added {used_kv - used_weights} B to the device, "
                                              f"less than the slab's {slab} B it is meant to map")
        check(at_kv == slab, f"after the staged wake {at_kv} of the slab's {slab} tagged bytes are mapped")
        check(len(store) == 0 and len(store._free_slots) == slots, "the store did not come back empty")
        # the slab is usable: capture every row into it, restore half of them from one checkpoint and the rest 1:1
        got = [store.reserve() for _ in rows[:4]]
        capture_boundaries(layers, rows[:4], [64] * 4, out=[(g[1], g[2]) for g in got])
        for i, g in enumerate(got):
            store.put(bytes([cycle, i]), 64, g[1], g[2], slot=g[0])
        cks = [store.get(bytes([cycle, i]))[1:] for i in (0, 0, 1, 2)]
        install_boundaries(layers, rows[4:], [64] * 4, cks)
        torch.cuda.synchronize()
        kb = boundary_bytes()
        same = all(torch.equal(ly.ssm_state[d, :, :kb], ly.ssm_state[s, :, :kb])
                   for ly in layers for d, s in zip(rows[4:], (1, 1, 2, 3)))
        check(same, "a restore from the re-mapped slab did not give the captured bytes")
        print(f"cycle {cycle}: sleep released {(built - asleep) / 2**20:.0f} MiB (slab {slab / 2**20:.0f} MiB, no host "
              f"copy); tagged bytes mapped after wake(weights) {at_weights / 2**20:.0f} MiB (device used "
              f"{used_weights / 2**20:.0f} MiB), after wake(kv_cache) {at_kv / 2**20:.0f} MiB (device used "
              f"{used_kv / 2**20:.0f} MiB); capture+restore through the slab exact: {same}")
        for ly in layers:
            ly.ssm_state.random_(0, 255)
    # kv_cache woken first: the pools' row maps are still unmapped, so nothing may be reset before the weights wake.
    worker.sleep(1)
    worker.wake_up(["kv_cache"])
    used()   # synchronizes: a write to a sleeping page surfaces here as an illegal memory access
    check(tagged() == 0, "the slab was mapped while the weights pool is asleep")
    worker.wake_up(["weights"])
    used()
    check(tagged() == slab, "the weights wake after a kv_cache wake did not map the slab")
    check(all(not ly.ssm_state.any() and not ly.slot2row.any() for ly in layers), "the pools were not reset")
    print(f"kv_cache first: slab mapped after wake(weights) {tagged() / 2**20:.0f} MiB, pools reset")
    from vllm.device_allocator import cumem

    print("the private tag was mapped back by", "vLLM's own wake(weights) (non-deferrable tag)" if at_weights
          else "the CPR hooks at wake(kv_cache)", "| cumem.DEFERRABLE_TAGS =", getattr(cumem, "DEFERRABLE_TAGS", None))
    print("RESULT", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
