"""The GDN short-convolution recipe of the heterogeneous op class: the ONE module ``conv_sm90_100`` (Hopper) and
``conv_sm100_90`` (Blackwell) both bind. Import-light: no torch, no kernels.

Numerical program ``hetero_conv_v1`` -- the scalar graph of ``conv_sm90`` as the schedule policy states it (that
family's recipe v2 on branch ``sm90-policy-gdn``: the tap chain seeded with +0; ``hetero_gdn/kernels/conv/
common.cuh``, derived from ``conv_sm90/csrc`` at that branch; ``conv_sm100``'s own source uses packed ``f32x2``
PTX, which does not assemble for sm_90a, and its fma recipe does not exist here). For one (token, channel),
decode, (chunked) prefill and the trainer forward alike:

    h3, h2, h1 = the three previous inputs of the same sequence (oldest first), or the carried conv state, or
                 +0.0 where neither exists; x0 = the current input; every operand widened exactly to fp32
    acc = +0;  acc = acc + w0 * h3;  acc = acc + w1 * h2;  acc = acc + w2 * h1;  acc = acc + w3 * x0
                                                                                      (mul_rn / add_rn, no fma)
    acc = acc + bias                                                                  (if bias; none in Qwen GDN)
    y   = fdividef(acc, 1 + expf(-acc))                                               (SiLU)
    out = rn(y) to the io dtype; the carried state keeps the last three inputs verbatim

``__fdividef`` IS on the value path. It is not an IEEE division: nvcc 13.0 lowers it, on sm_90a and on sm_100a
alike, to a subnormal pre-scale of both operands, one ``MUFU.RCP`` and one ``FMUL`` (read off both builds of the
reference's elementwise kernel with cuobjdump: the same floating-point instruction sequence). ``MUFU.RCP`` and
``expf``'s ``MUFU.EX2`` are the instructions the cross-device sweep SFU-X found identical on all 2^32 inputs
(project-x-het ``alloy-portable-numerics``; at CUDA 13.2.51, not this toolkit). What holds the claim for THIS
toolkit is ``hetero_gdn/battery.py::scalar_sweeps`` -- the SiLU composite and the divide over all 2^32 inputs,
fingerprinted on Hopper for the Blackwell host to reproduce (``hetero_gdn/kernels/RECIPE.md`` section 4). The
recipe keeps the family's graph rather than a new one, so the Hopper side is bit-equal to the policy-aligned
``conv_sm90`` (recipe v2; against the pre-policy v1 it differs exactly where all four products are -0, where v1
gives -0 and this chain +0 -- a test holds both statements), and pins the toolkit release like the core recipe.

Schedule (``isoexec/ops/schedule_policy.py``): the tap sum is one window of ``WIDTH`` terms with no cost
parameter, so rule 3 gives one segment, and its reducer keeps one accumulator: a sequential chain, oldest tap
first, SEEDED WITH THE REDUCER'S NEUTRAL TERM +0 (``SEED``). Nothing here is a hardware specification; there is
no compiler definition to carry.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache

from isoexec.core.registry import ImplSpec
from isoexec.ops import schedule_policy as policy
from isoexec.ops.gdn import hetero_recipe as _core

RECIPE_ID = "hetero_conv_v1"
IMPL_ID = "hetero_conv_v1"
VERSION = 1
TWIN_CLASS = "conv.hetero_conv_v1"
OPS = ("conv.short",)

POLICY_VERSION = policy.VERSION
#: Taps per channel (the model's ``linear_conv_kernel_dim``); the source states the same chain.
WIDTH = 4
ACTIVATION = "silu"
#: The tap chain's seed: the reducer's neutral term, so the chain is ``((((+0 + p0) + p1) + p2) + p3)``.
SEED = "+0"
NUMERICS_FLAGS = _core.NUMERICS_FLAGS
CUDA_TOOLKIT = _core.CUDA_TOOLKIT
TREE = _core.TREE
RecipeError = _core.RecipeError


def segments() -> policy.Segments:
    """Rule 3 for the tap sum: one window of ``WIDTH`` terms, one segment."""
    return policy.reduce(WIDTH)


def lanes() -> int:
    """One accumulator: sequential."""
    return policy.lanes(None)


def schedule() -> dict:
    seg = segments()
    if (seg.S, seg.G) != (WIDTH, 1) or lanes() != 1:
        raise RecipeError(f"policy {POLICY_VERSION} gives the tap sum {seg} on {lanes()} lanes; the source is one chain")
    return {"policy": POLICY_VERSION, "taps": {"segment": seg.S, "segments": seg.G, "lanes": lanes(),
                                               "order": "oldest tap first", "seed": SEED}}


def constants() -> dict:
    return {"recipe": RECIPE_ID, "impl": IMPL_ID, "version": VERSION, "width": WIDTH, "activation": ACTIVATION,
            "schedule": schedule(), "silu": "fdividef(a, add_rn(1, expf(-a)))", "history": "+0",
            "numerics_flags": list(NUMERICS_FLAGS), "cuda_toolkit": CUDA_TOOLKIT}


@lru_cache(None)
def source_digest() -> str:
    from isoexec.ops._hetero_build import tree_digest

    return tree_digest(str(TREE))


@lru_cache(None)
def digest() -> str:
    blob = json.dumps({"constants": constants(), "sources": source_digest()}, sort_keys=True,
                      separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:24]


def record() -> dict:
    return {"impl_id": IMPL_ID, "recipe": RECIPE_ID, "version": VERSION, "width": WIDTH, "policy": POLICY_VERSION,
            "cuda_toolkit": CUDA_TOOLKIT, "recipe_digest": digest()}


IMPLS: tuple[ImplSpec, ...] = (
    # Hosts bind the GDN row's SiLU; activation is not a declared caller input.
    ImplSpec(op="conv.short", impl_id=IMPL_ID, version=VERSION, supported_archs=frozenset({"sm90", "sm100"})),
)

__all__ = ["ACTIVATION", "CUDA_TOOLKIT", "IMPLS", "IMPL_ID", "NUMERICS_FLAGS", "OPS", "POLICY_VERSION", "RECIPE_ID",
           "RecipeError", "SEED", "TREE", "TWIN_CLASS", "VERSION", "WIDTH", "constants", "digest", "lanes", "record",
           "schedule", "segments", "source_digest"]
