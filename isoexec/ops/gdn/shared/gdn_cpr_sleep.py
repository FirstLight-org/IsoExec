"""Allocate CPR state in a discard-at-sleep CUDA VMM arena (``ISOEXEC_GDN_CPR_SLEEP=1``).

Each layer's state is a view into one tagged allocation that sleep discards with no host backup;
wake re-maps it, zeros it and resets all row bookkeeping. Every decline path is a fallback, not an error.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager

# A private cumem tag: not "weights" (backed up D2H at level-1 sleep) and not "kv_cache" (vLLM-owned).
CPR_SLEEP_TAG = "isoexec_gdn_cpr"

FLAG = "ISOEXEC_GDN_CPR_SLEEP"

# torch caching-allocator constants this module's safety argument depends on.
_ROUND_LARGE = 2 << 20  # kRoundLarge: large allocations are rounded up to this
_MIN_LARGE_ALLOC = 10 << 20  # kMinLargeAlloc: below this a 20 MiB kLargeBuffer segment is used

# Byte size of every allocation this module tagged CPR_SLEEP_TAG: the layer arenas and any other caller's (the
# prefix-cache boundary store's slab). vLLM discards them all at sleep. The hooks keep them released through a
# wake that leaves ``kv_cache`` asleep (the weight-broadcast window) and map them back at the wake that leaves
# both ``kv_cache`` and ``weights`` mapped (``_defer_private_tag``), so the hooks must be installed, and must
# re-map, whenever one exists -- also when no layer holds an arena (every layer declined, only the slab is tagged).
_TAGGED: list = []
# Layers whose state lives in a tagged arena: [(layer, flat_uint8_tensor, nbytes)].
_ARENAS: list = []
# Layers built while the flag was on whose arena was declined (ordinary, backed-up allocation). Their pools
# still belong to the same stack as the arena layers, so sleep/wake must reset their row bookkeeping too:
# otherwise the arena layers start the next step with empty maps and these keep pre-sleep ones, and the
# stack's lockstepped prefill claim (gdn_recurrent_state.assign_prefill_rows) diverges across layers.
_FALLBACK: list = []
_installed = False
_asleep = False
# While ``_asleep``: a wake has already mapped ``kv_cache`` back (the arena still waits for ``weights``).
_kv_awake = False
_accounted = False


def cpr_sleep_enabled() -> bool:
    """Whether the CPR state arena is discarded at sleep and re-created at wake (read at call time)."""
    return os.environ.get(FLAG, "0").lower() not in ("", "0", "false", "no")


def _say(msg: str) -> None:
    """Write to fd 1 rather than ``logger.info``: vLLM filters INFO out of engine subprocesses."""
    try:
        os.write(1, f"[ISOEXEC-CPR-SLEEP] pid={os.getpid()} {msg}\n".encode())
    except Exception:  # pragma: no cover - fd 1 closed
        pass


def _round_up(n: int, m: int) -> int:
    return (n + m - 1) // m * m


def alloc_cpr_arena(specs, device):
    """Carve one tagged, discard-at-sleep arena into a layer's state tensors.

    ``specs`` is ``[(attr_name, shape, dtype), ...]`` in allocation order; returns ``{attr_name: tensor}``,
    or ``None`` so the caller allocates the ordinary way.
    """
    if not cpr_sleep_enabled():
        return None
    import torch

    try:
        # The cumem VMM path must never run under stream capture (it aborts the worker).
        if torch.cuda.is_current_stream_capturing():
            return None
        from vllm.device_allocator.cumem import CuMemAllocator

        alloc = CuMemAllocator.instance  # not get_instance(): no sleep mode -> no arena
        if alloc is None:
            _say(f"INERT: {FLAG}=1 but no CuMemAllocator instance (engine built without sleep mode)")
            return None
        # Probe the cumem internals used below: a vLLM that renamed either must disable the feature,
        # not raise mid-construction.
        for _attr in ("current_tag", "pointer_to_data"):
            if not hasattr(alloc, _attr):
                _say(f"INERT: CuMemAllocator has no {_attr!r} -- vLLM's cumem surface moved")
                return None
    except Exception as e:  # pragma: no cover - vLLM absent
        _say(f"INERT: cumem unavailable ({e!r})")
        return None

    # Layout: 256 B-aligned slices of one flat uint8 buffer.
    offsets: list[tuple[str, int, int, tuple, "torch.dtype"]] = []
    cur = 0
    for name, shape, dtype in specs:
        n = 1
        for d in shape:
            n *= int(d)
        nbytes = n * torch.empty(0, dtype=dtype, device="cpu").element_size()
        cur = _round_up(cur, 256)  # keeps every view's storage offset dtype- and 16 B-aligned
        offsets.append((name, cur, nbytes, tuple(shape), dtype))
        cur += nbytes
    total = _round_up(cur, _ROUND_LARGE)
    if total < _MIN_LARGE_ALLOC:
        # A sub-10 MiB request lands in a splittable 20 MiB kLargeBuffer segment, so a later weight
        # allocation could land inside memory we mark discard-at-sleep.
        _say(f"arena declined: {total / 2**20:.1f} MiB < {_MIN_LARGE_ALLOC / 2**20:.0f} MiB (splittable segment)")
        return None

    old_tag = alloc.current_tag
    alloc.current_tag = CPR_SLEEP_TAG
    try:
        # A tag swap, not a nested ``use_memory_pool``: model build already holds a cumem MemPool context.
        flat = torch.zeros(total, dtype=torch.uint8, device=device)
    finally:
        alloc.current_tag = old_tag

    # Verify exclusivity: base pointer, our tag, exact size.
    try:
        data = alloc.pointer_to_data.get(flat.data_ptr())
        bad = None
        if data is None:
            bad = "not a cumem allocation base (served from a cached block)"
        elif data.tag != CPR_SLEEP_TAG:
            bad = f"allocation carries tag {data.tag!r}"
        elif int(data.handle[1]) != total:
            bad = f"allocation is {int(data.handle[1])} B for a {total} B request (splittable remainder)"
    except Exception as e:  # the AllocationData layout moved: decline rather than trust it
        bad = f"could not verify the allocation against cumem's table ({e!r})"
    if bad is not None:
        del flat
        torch.cuda.empty_cache()
        _say(f"arena declined: {bad}")
        return None

    out = {}
    for name, off, nbytes, shape, dtype in offsets:
        out[name] = flat[off : off + nbytes].view(dtype).view(shape)
    out["_flat"] = flat
    _TAGGED.append(total)
    install_worker_sleep_hooks()  # a tagged allocation needs the wake re-map even with no layer arena
    return out


def register_layer(layer, flat, capacity: int) -> None:
    """Record a layer whose state lives in a tagged arena, and hook the worker on first use."""
    first = not _ARENAS
    _ARENAS.append((layer, flat, int(flat.numel())))
    if first:
        _say(
            f"ARENA: {flat.numel() / 2**20:.1f} MiB per GDN layer at capacity={capacity} slots "
            f"({flat.numel() / max(capacity, 1) / 2**20:.3f} MiB/slot/layer), tag={CPR_SLEEP_TAG!r}"
        )
    install_worker_sleep_hooks()


def register_fallback_layer(layer) -> None:
    """Record a layer whose arena was declined, so sleep/wake reset it with the arena layers.

    A no-op unless the flag is on; the caller has already allocated the state the ordinary way.
    """
    if not cpr_sleep_enabled():
        return
    _FALLBACK.append(layer)
    if len(_FALLBACK) == 1:
        _say("FALLBACK: a CPR layer's arena was declined; its state is backed up at sleep and its maps reset "
             "with the arena layers")
    install_worker_sleep_hooks()


def _all_layers():
    """Every CPR layer of the stack: (layer, has_arena)."""
    return [(ly, True) for ly, _f, _n in _ARENAS] + [(ly, False) for ly in _FALLBACK]


def arena_bytes() -> int:
    return sum(n for _l, _f, n in _ARENAS)


@contextmanager
def _arena_buffers_hidden(model):
    """Hide the model buffers that are views of a CPR arena for the duration of the block.

    A level-two sleep snapshots every registered buffer to the host and its weights wake copies them all
    back. The arenas are discard-only state: snapshotting them would copy the whole pool D2H, and the
    restore would write into pages a weights-only wake leaves unmapped. Hiding them lets vLLM's own sleep
    and wake run unchanged (its offload tags, backend state and communicators included). Storage bases
    are compared, so both the flat allocation and every view of it are hidden.
    """
    discarded = {flat.untyped_storage().data_ptr() for _, flat, _ in _ARENAS}

    def kept(buffer) -> bool:
        return buffer is None or buffer.untyped_storage().data_ptr() not in discarded

    hidden = []
    for module in model.modules():
        buffers = module._buffers
        if not all(kept(b) for b in buffers.values()):
            hidden.append((module, buffers))
            module._buffers = {name: b for name, b in buffers.items() if kept(b)}
    try:
        yield
    finally:
        for module, buffers in hidden:
            module._buffers = buffers


def _reset_layer(layer, zero_arena: bool) -> None:
    """Drop every meaning a row index could have, leaving the pool as freshly built.

    ``zero_arena`` may only be true at wake; at/after sleep the arena's pages are unmapped.
    """
    if zero_arena:
        flat = getattr(layer, "_flat_arena", None)
        if flat is not None:
            flat.zero_()  # the state tensors are views of it
        else:  # declined arena: same freshly-built contents as the arena layers
            for attr in ("ssm_state", "conv_state", "entry_state", "k_buf", "v_buf", "g_buf", "b_buf"):
                t = getattr(layer, attr, None)
                if t is not None:
                    t.zero_()
    # ``pos`` is cpr's open-chunk phase counter; the sm90 state machine has no chunk phase and so no
    # such tensor. Row COUNT therefore comes off the state pool itself, which every layer has.
    pos = getattr(layer, "pos", None)
    if pos is not None:
        pos.zero_()
    for attr in ("slot2row", "last_used"):
        t = getattr(layer, attr, None)
        if t is not None:
            t.zero_()
    clock = getattr(layer, "_clock", None)
    if clock is not None:
        clock.zero_()
    layer._slot2row.clear()
    # A pending slot-map edit surviving this reset would flush after the zeroing and revive a dead row.
    pending = getattr(layer, "_slot_pending", None)
    if pending is not None:
        pending.clear()
    # Read off a row-indexed tensor, not re-derived from ``capacity``: the pool holds capacity + 1 rows
    # (row 0 is null). The state pool is the one every layer has; ``pos`` is the fallback for a caller
    # that hands this function a stand-in without one (debug branch: examples/validation/gate_cpr_tagged_sleep).
    rowed = getattr(layer, "ssm_state", None)
    if rowed is None:
        rowed = layer.pos
    rows = int(rowed.shape[0])
    layer._free = list(range(1, rows))
    # Inverse ownership indices must be reset with the maps they describe.
    if hasattr(layer, "_row2slot"):
        layer._row2slot.clear()
    if hasattr(layer, "_free_set"):
        layer._free_set = set(layer._free)
    # Both are cpr side state (the boundary chain's position mirror, the APC checkpoint stash); the
    # sm90 state machine keeps neither.
    entry_pos = getattr(layer, "_entry_pos", None)
    if entry_pos is not None:
        entry_pos.clear()
    row_pos = getattr(layer, "_row_pos", None)
    if row_pos is not None:
        row_pos.clear()
    if hasattr(layer, "_driver_managed"):
        layer._driver_managed = False
    if hasattr(layer, "_last_used_host"):
        layer._last_used_host[:] = [0] * rows
        layer._clock_host = 0
        layer._host_lru_valid = True
    apc_pending = getattr(layer, "_apc_pending", None)
    if apc_pending is not None:
        apc_pending.clear()


def _defer_private_tag() -> None:
    """Make ``CPR_SLEEP_TAG`` a tag that vLLM's selective wake maps back only when the wake names it.

    Up to vLLM 0.30 ``CuMemAllocator.wake_up(tags)`` mapped back the tags it was given and nothing else. vLLM
    0.33 maps back every asleep allocation whose tag is not in ``cumem.DEFERRABLE_TAGS`` (``weights``,
    ``kv_cache``) at ANY wake, so ``wake_up(["weights"])`` mapped the arenas and the boundary store's slab back
    for the whole weight broadcast: 7.08 GiB per GPU on Qwen3.5-35B, which made ``sync_weights`` the run's peak
    phase. Listing the tag as deferrable restores the old meaning on 0.33: the tag is mapped by ``tags=None`` or
    by a wake that names it, which ``cpr_wake_up`` issues at the wake that maps ``kv_cache``.

    Call only with the hooks installed: a deferred tag that no hook maps back would still be unmapped at the
    first step. An allocator without the list needs nothing (it maps only what a wake names).
    """
    try:
        from vllm.device_allocator import cumem

        tags = getattr(cumem, "DEFERRABLE_TAGS", None)
        if tags is None or CPR_SLEEP_TAG in tags:
            return
        cumem.DEFERRABLE_TAGS = type(tags)((*tags, CPR_SLEEP_TAG))
    except Exception as e:  # the list moved: the wake check below reports what vLLM then does with the tag
        _say(f"NOT DEFERRED: could not list {CPR_SLEEP_TAG!r} in cumem.DEFERRABLE_TAGS ({e!r})")
        return
    _say(f"DEFERRED: {CPR_SLEEP_TAG!r} listed in cumem.DEFERRABLE_TAGS; a wake that leaves kv_cache asleep "
         "(the weight broadcast) leaves the tag released")


def _tagged_state(alloc):
    """``(asleep bytes, mapped bytes)`` of the allocations tagged ``CPR_SLEEP_TAG`` in cumem's table, or
    ``None`` when the table does not say (no ``is_asleep``: an allocator surface this module does not know)."""
    asleep = mapped = 0
    for data in alloc.pointer_to_data.values():
        if data.tag != CPR_SLEEP_TAG:
            continue
        state = getattr(data, "is_asleep", None)
        if state is None:
            return None
        if state:
            asleep += int(data.handle[1])
        else:
            mapped += int(data.handle[1])
    return asleep, mapped


def _weights_asleep() -> bool:
    """Whether any ``weights`` allocation is asleep in cumem's table (False when the table does not say)."""
    from vllm.device_allocator.cumem import CuMemAllocator

    alloc = CuMemAllocator.instance
    return alloc is not None and any(
        d.tag == "weights" and getattr(d, "is_asleep", False) for d in alloc.pointer_to_data.values())


def _hold_through_partial_wake(tags) -> None:
    """After a wake that left ``kv_cache`` or ``weights`` asleep: the tag must still be released, and is released
    again if this vLLM mapped it back anyway. Never raises: a resident arena costs memory, not correctness."""
    try:
        from vllm.device_allocator.cumem import CuMemAllocator

        alloc = CuMemAllocator.instance
        state = None if alloc is None else _tagged_state(alloc)
        if state is None or not sum(state):
            return
        asleep, mapped = state
        if not mapped:
            _say(f"HELD: {asleep / 2**30:.3f} GiB tagged {CPR_SLEEP_TAG!r} still released after wake(tags={tags})")
            return
        discard = getattr(alloc, "discard", None)
        if callable(discard):
            discard((CPR_SLEEP_TAG,))
            _, still = _tagged_state(alloc) or (0, mapped)
        else:
            still = mapped
        _say(f"WARNING: wake(tags={tags}) mapped {mapped / 2**30:.3f} GiB tagged {CPR_SLEEP_TAG!r} back although "
             f"the wake does not name the tag; "
             + (f"released again ({still / 2**30:.3f} GiB still mapped)" if callable(discard) else
                "this allocator has no discard(), so it stays resident through the weight broadcast")
             + ". Correctness is unaffected.")
    except Exception as e:
        _say(f"WARNING: could not verify that {CPR_SLEEP_TAG!r} stayed released after wake(tags={tags}) ({e!r})")


def install_worker_sleep_hooks() -> None:
    """Patch ``gpu_worker.Worker.sleep``/``wake_up`` so the arena is dropped and re-created.

    Idempotent; refuses loudly (leaving stock behavior) on a vLLM surface mismatch.
    """
    global _installed
    if _installed:
        return
    try:
        import inspect

        from vllm.device_allocator.cumem import CuMemAllocator
        from vllm.v1.worker import gpu_worker as _gw

        _ = (_gw.Worker.sleep, _gw.Worker.wake_up, CuMemAllocator.wake_up)
        # Refuse here on a signature change rather than raise TypeError at the first sleep.
        _sig_sleep = list(inspect.signature(_gw.Worker.sleep).parameters)
        _sig_wake = list(inspect.signature(_gw.Worker.wake_up).parameters)
        if _sig_sleep != ["self", "level"] or _sig_wake != ["self", "tags"]:
            _say(
                f"NOT INSTALLED: Worker.sleep{tuple(_sig_sleep)} / Worker.wake_up{tuple(_sig_wake)} "
                "do not match the (self, level) / (self, tags) surface these hooks wrap"
            )
            return
    except Exception as e:  # pragma: no cover - fail to stock
        _say(f"NOT INSTALLED: worker/cumem surface mismatch ({e!r})")
        return
    if getattr(_gw.Worker.sleep, "_ix_cpr_sleep", False):
        _installed = True
        _defer_private_tag()
        return

    _orig_sleep = _gw.Worker.sleep
    _orig_wake = _gw.Worker.wake_up

    def cpr_sleep(self, level: int = 1):
        global _asleep, _kv_awake
        # Must run first and unconditionally: it retracts the boundary index advertised to the scheduler.
        # Exceptions propagate -- an index naming checkpoints no worker holds must never pass silently.
        from .gdn_cpr_state import CPR_APC_STORE, cpr_apc_store_invalidate

        apc_gib = CPR_APC_STORE.nbytes / 2**30 if CPR_APC_STORE is not None else 0.0
        cpr_apc_store_invalidate()
        _kv_awake = False
        if _asleep:
            # Already released: the pages are unmapped, so the reset below would fault.
            _say("WARNING: sleep called while already asleep; arena release skipped (already released)")
            with _arena_buffers_hidden(self.model_runner.model):
                return _orig_sleep(self, level)
        _accounting_banner()
        t0 = time.perf_counter()
        gib = arena_bytes() / 2**30
        # Drop host bookkeeping before the pages go away: no map may claim a row whose bytes are unmapped.
        for layer, _arena in _all_layers():
            _reset_layer(layer, zero_arena=False)
        _asleep = True
        _say(
            f"RELEASE: {len(_ARENAS)} layers (+{len(_FALLBACK)} declined, maps reset), {gib:.3f} GiB arena discarded at level-{level} sleep "
            f"(tag={CPR_SLEEP_TAG!r}, NO D2H backup), {apc_gib:.3f} GiB boundary store cleared, "
            f"maps reset in {time.perf_counter() - t0:.3f}s"
        )
        with _arena_buffers_hidden(self.model_runner.model):
            out = _orig_sleep(self, level)
        _check_not_backed_up(level)
        return out

    def cpr_wake_up(self, tags=None):
        global _asleep, _kv_awake
        # tags=None already re-maps our tag inside vLLM; a second wake_up([tag]) would map a mapped handle.
        woken_by_vllm = tags is None
        out = _orig_wake(self, tags)
        if not _asleep:
            return out
        # The arena's lifetime tracks kv_cache, so it stays released through the weight-broadcast window. The row
        # maps the reset below writes (slot2row, last_used, pos) live in the weights pool, so a kv_cache wake that
        # comes first leaves the restore to the weights wake: those pages are still unmapped.
        _kv_awake = _kv_awake or tags is None or "kv_cache" in tags
        if not _kv_awake or _weights_asleep():
            _hold_through_partial_wake(tags)
            return out
        t0 = time.perf_counter()
        try:
            from vllm.device_allocator.cumem import CuMemAllocator

            alloc = CuMemAllocator.instance
            if alloc is not None and not woken_by_vllm and (_TAGGED or _ARENAS):
                before = _tagged_state(alloc)
                alloc.wake_up([CPR_SLEEP_TAG])
                after = _tagged_state(alloc)
                if after is not None and after[0]:
                    # The zeroing below would fault on the unmapped pages with an illegal-address error.
                    raise RuntimeError(f"{after[0]} B tagged {CPR_SLEEP_TAG!r} are still unmapped after "
                                       f"wake_up([{CPR_SLEEP_TAG!r}])")
                mapped_now = sum(_TAGGED) if before is None else before[0]
                _say(f"RE-MAP: {mapped_now / 2**30:.3f} GiB of the {sum(_TAGGED) / 2**30:.3f} GiB in "
                     f"{len(_TAGGED)} allocation(s) tagged {CPR_SLEEP_TAG!r} (layer arenas and the boundary "
                     f"store's slab) mapped back at wake(tags={tags})")
        except Exception as e:
            _say(f"FATAL: arena re-map failed ({e!r})")
            raise
        _asleep = False
        for layer, _arena in _all_layers():
            _reset_layer(layer, zero_arena=True)  # remapped pages carry undefined contents
        _say(
            f"RESTORE: {len(_ARENAS)} layers (+{len(_FALLBACK)} declined), {arena_bytes() / 2**30:.3f} GiB "
            f"{'re-mapped by vLLM (tags=None)' if woken_by_vllm else 're-mapped'} and zeroed "
            f"in {time.perf_counter() - t0:.3f}s (tags={tags})"
        )
        return out

    cpr_sleep._ix_cpr_sleep = True
    cpr_wake_up._ix_cpr_sleep = True
    _gw.Worker.sleep = cpr_sleep
    _gw.Worker.wake_up = cpr_wake_up
    _installed = True
    _say(f"INSTALLED: Worker.sleep/wake_up hooked; arena tag={CPR_SLEEP_TAG!r} is discard-at-sleep")
    _defer_private_tag()  # after the hooks: they are what maps a deferred tag back


_backup_checked = False


def _check_not_backed_up(level: int) -> None:
    """Verify once that vLLM's sleep discarded our tag instead of copying it D2H (performance only)."""
    global _backup_checked
    if _backup_checked or not _ARENAS:
        return
    _backup_checked = True
    try:
        from vllm.device_allocator.cumem import CuMemAllocator

        alloc = CuMemAllocator.instance
        if alloc is None:
            return
        backed = sum(
            int(d.handle[1])
            for d in alloc.pointer_to_data.values()
            if d.tag == CPR_SLEEP_TAG and getattr(d, "cpu_backup_tensor", None) is not None
        )
    except Exception as e:  # pragma: no cover - diagnostic only
        _say(f"could not verify discard-at-sleep ({e!r})")
        return
    if backed:
        _say(
            f"WARNING: {backed / 2**30:.3f} GiB of the {CPR_SLEEP_TAG!r} arena was BACKED UP to host "
            f"at level-{level} sleep -- this vLLM's sleep offloads our tag too, so the D2H/H2D copy "
            "this feature exists to remove is still being paid. Correctness is unaffected."
        )
    else:
        _say(f"verified: {CPR_SLEEP_TAG!r} arena discarded at level-{level} sleep with no host backup")


def _accounting_banner() -> None:
    """One accounting line per process, printed before the first release."""
    global _accounted
    if _accounted or not _ARENAS:
        return
    _accounted = True
    n = len(_ARENAS)
    b = arena_bytes()
    _say(
        f"ACCOUNTING: {n} CPR layers x {b / n / 2**20:.1f} MiB = {b / 2**30:.3f} GiB arena; "
        f"this is what is NOT copied D2H at each sleep and NOT copied H2D at each wake, and what "
        f"stays released through the weight broadcast"
    )
