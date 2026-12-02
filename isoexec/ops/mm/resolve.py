"""Resolve GEMM identity from the installed provider and pin that object for the execution record.
The first call after an incompatible provider replacement refuses, because the recorded and the installed providers make no general twin claim."""

from __future__ import annotations

from typing import Any

from isoexec.ops._resolve import refuse, resolution


def resolve(op: str, *, site: str, **unused: Any):
    """The installed batch-invariant GEMM, under the impl id read off the installed object."""
    if unused:
        raise refuse(op, site=site, asked=unused, on_offer=(),
                     why="which provider serves mm is not something a caller supplies; it IS the op.")
    if op != "mm":
        raise refuse(op, site=site, asked={}, on_offer=("mm",), why="the mm family states one op id.")
    from isoexec.ops import _op_class

    op_class = _op_class.requested()
    if op_class is not None:
        # The heterogeneous class: one recipe, the same impl id and digest on both devices. The provider is
        # installed here if the process has not done so yet, so the record never names a kernel that is not
        # the one ``matmul_persistent`` reaches.
        from isoexec.ops.mm import hetero_recipe as recipe
        from isoexec.ops.mm.hetero_gemm import provider
        from isoexec.ops.mm.trainer import mm_trainer, pin_recorded_impl

        provider.install(op_class)
        impl = pin_recorded_impl()
        if impl != recipe.IMPL_ID:
            raise refuse(op, site=site, asked={"op_class": op_class}, on_offer=(recipe.IMPL_ID,),
                         why=f"the installed mm provider answers {impl!r}; another provider was installed over the class's.")
        return resolution(op, impl, mm_trainer, provider=f"ops.mm.mm_{op_class}", site=site,
                          inputs={"recipe_digest": recipe.digest(), "segment_policy": recipe.SEGMENT_POLICY,
                                  "schedule_digest": recipe.schedule_digest(),
                                  "schedule_policy_version": recipe.schedule_policy.VERSION})
    from isoexec.ops._dispatch import current_arch
    if current_arch() == "sm100":
        from isoexec.ops.mm.mm_sm100 import segments
        from isoexec.ops.mm.sm100 import mm_linear
        return resolution(op, "sm100_tcgen05_segtree", mm_linear, provider="ops.mm.mm_sm100", site=site,
                          inputs={"schedule_digest": segments.schedule_digest(),
                                  "schedule_policy_version": segments.schedule_policy.VERSION})
    from isoexec.ops.mm.trainer import mm_trainer, pin_recorded_impl

    impl = pin_recorded_impl()
    if impl == "sm90_wgmma_segtree":
        from isoexec.ops.mm.mm_sm90 import segments

        return resolution(op, impl, mm_trainer, provider="ops.mm.mm_sm90", site=site,
                          inputs={"segment_table_digest": segments.table_digest(),
                                  "segment_policy_version": segments.POLICY_VERSION})
    return resolution(op, impl, mm_trainer, provider="ops.mm", site=site)


__all__ = ["resolve"]
