"""GLM E4M3 checkpoint projections on SM100 (``ue8m0``: the kernel path; ``reference_ue8m0``: its reference;
``deployment``: the deployment declaration and its schedules)."""
from .ops import merge_partials
from .schedule import ProjectionSchedule

__all__ = ["ProjectionSchedule", "merge_partials"]
