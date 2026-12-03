"""Hopper side of the heterogeneous op class's Gated DeltaNet core (recipe ``hetero_gdn_cpr_v1``; twin:
``gdn_sm100_90``).

One chunk identity for decode, (chunked) prefill and the trainer forward. This side runs the Hopper execution of
the recipe (``ops/gdn/hetero_gdn/kernels/core_sm90``: the sm90 family's kernels, so it costs what that family
costs) on every call; the Blackwell side runs the same sources with the chunk chains on tcgen05. The portable
mma.sync source (``kernels/core``) is loaded here only as the witness the batteries compare against
(``hetero_gdn/hopper.py``). The recipe, its schedule
(``schedule_policy``'s output) and its digest live in ``ops/gdn/hetero_recipe.py``, which both sides bind.
Importing this package builds nothing.
"""

from isoexec.ops.gdn.gdn_sm90_100.ops import CprState, decode, prefill
from isoexec.ops.gdn.gdn_sm90_100.spec import ARCH, IMPLS, OP_CLASS, RECIPE_ID, TWIN_OP_CLASS

__all__ = ["ARCH", "CprState", "IMPLS", "OP_CLASS", "RECIPE_ID", "TWIN_OP_CLASS", "build_state_pool", "decode",
           "gdn_core", "prefill", "refuse_incompatible_flags"]


def gdn_core(*args, **kwargs):
    """Apply the class's trainer core (this side's forward + the sm90 family's backward)."""
    from isoexec.ops.gdn.hetero_gdn.hopper_integration import gdn_core as core

    return core(*args, **kwargs)


def build_state_pool(**kwargs):
    """Construct the class's engine state (a record pool of the Hopper execution behind the shared slot map)."""
    from isoexec.ops.gdn.hetero_gdn.engine_state import build_hopper_gdn

    return build_hopper_gdn(**kwargs)


def refuse_incompatible_flags():
    """Check engine flags against the class's state contract."""
    from isoexec.ops.gdn.hetero_gdn.engine_state import refuse_incompatible_flags as check_flags

    return check_flags()
