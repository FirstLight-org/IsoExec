"""Resolve GEMM identity from the installed provider and pin that object for the execution record.
The first call after an incompatible provider replacement refuses, because the recorded and the installed providers make no general twin claim."""

from __future__ import annotations

from typing import Any

from isoexec.ops._resolve import refuse, resolution


def resolve(op: str, *, site: str, out_features: int | None = None, **unused: Any):
    """The installed batch-invariant GEMM, under the impl id read off the installed object.

    ``out_features`` is the one fact a component states: the declared output width of its GEMM region (the logical
    weight's or pack's, the same on every rank and on trainer and engine). The sm100 leaf's K schedule reads it
    with the deployment's target batch (``mm_sm100/segments.schedule``); the other providers' schedules do not."""
    if out_features is not None and (type(out_features) is not int or out_features < 1):
        raise refuse(op, site=site, asked={"out_features": out_features}, on_offer=("a positive int",),
                     why="the region's output width is a positive integer.")
    if unused:
        raise refuse(op, site=site, asked=unused, on_offer=(),
                     why="which provider serves mm is not something a caller supplies; it IS the op.")
    if op != "mm":
        raise refuse(op, site=site, asked={}, on_offer=("mm",), why="the mm family states one op id.")
    from isoexec.ops._dispatch import current_arch
    if current_arch() == "sm100":
        from isoexec.ops.mm.mm_sm100 import segments
        from isoexec.ops.mm.sm100 import mm_linear
        inputs = {"schedule_digest": segments.schedule_digest(),
                  "schedule_policy_version": segments.schedule_policy.VERSION}
        if out_features is None:
            return resolution(op, "sm100_tcgen05_segtree", mm_linear, provider="ops.mm.mm_sm100", site=site,
                              inputs=inputs)
        segments.bind_region(out_features)

        def mm_region(x, w):
            return mm_linear(x, w, out_features)

        return resolution(op, "sm100_tcgen05_segtree", mm_region, provider="ops.mm.mm_sm100", site=site,
                          inputs={**inputs, "out_features": out_features, "target_batch": segments.TARGET_BATCH})
    from isoexec.ops.mm.trainer import mm_trainer, pin_recorded_impl

    impl = pin_recorded_impl()
    if impl == "sm90_wgmma_segtree":
        from isoexec.ops.mm.mm_sm90 import segments

        return resolution(op, impl, mm_trainer, provider="ops.mm.mm_sm90", site=site,
                          inputs={"segment_table_digest": segments.table_digest(),
                                  "segment_policy_version": segments.POLICY_VERSION})
    return resolution(op, impl, mm_trainer, provider="ops.mm", site=site)


__all__ = ["resolve"]
