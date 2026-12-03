"""The heterogeneous op class (``sm90_100`` on Hopper, ``sm100_90`` on Blackwell): what it covers, and what
a process does about the rest.

The two sides are declared bitwise twins: an op of the class binds ONE arch-neutral recipe module
(``RECIPES`` below) holding its impl id, version, published constants and digest; each side has its own
kernel package for that recipe. ``record()`` is the plain-data statement both sides produce -- equal on an
engine and a trainer that would compute the same bits -- and ``require_same_record`` refuses a difference.

Adding an op to the class (per op, in this order):
  1. a recipe module ``ops/<family>/hetero_recipe*.py`` exporting ``IMPL_ID``, ``VERSION``, ``RECIPE_ID``,
     ``digest()``, ``IMPLS`` (ImplSpec with ``supported_archs = {"sm90", "sm100"}``; a ``twin_class`` only when
     the recipe has two impl ids to equate, as the two GQA cores do) and ``TWIN_CLASS``, a key of
     ``core/registry.TWIN_PROOFS`` whose batteries compare against the other device's hashes;
  2. the two kernel packages (or one portable source built for both arches);
  3. an entry in ``RECIPES`` (op id prefix -> recipe module), and for a seam of ``ops/_dispatch.FAMILIES`` an
     entry in ``SEAM_PACKAGES``; a family that branches on the arch in its own ``resolve.py`` adds the class
     branch there (``mm/resolve.py`` is the example).
Until then the op refuses under the class (``guard``), or, with ``ISOEXEC_OP_CLASS_INCOMPLETE=1``, resolves to
the device's arch family and is listed in ``record()["incomplete"]``.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from isoexec.core import op_class_env as env

#: op id (exact, or a ``prefix.`` of ids) -> the recipe module both sides bind.
RECIPES: dict[str, str] = {
    "mm": "isoexec.ops.mm.hetero_recipe",
    "attention.core.gqa": "isoexec.ops.attention.hetero_recipe",
    # The GatedDeltaNet layer: the gated delta rule with its input l2 norm and gates (gdn.core, gdn.l2norm,
    # gdn.gating), and the short causal convolution in front of it.
    "gdn": "isoexec.ops.gdn.hetero_recipe",
    "conv.short": "isoexec.ops.gdn.hetero_recipe_conv",
    # Portable single-source operators (ops/_hetero_source.py): one csrc compiled for both device arches.
    "norms.rms": "isoexec.ops.norms.hetero_recipe",
    "norms.gated_out": "isoexec.ops.norms.hetero_recipe",
    "mlp.act": "isoexec.ops.mlp.hetero_recipe",
    "attention.gate": "isoexec.ops.attention.hetero_recipe_gate",
    "logprobs": "isoexec.ops.logprobs.hetero_recipe",
    # The engine's token draw from a head row (argmax / Gumbel-max, lowest column on ties): a statement, no op of
    # its own; an engine under the class refuses a step it does not cover (runtimes/vllm/vllm_patches).
    "logprobs.draw": "isoexec.ops.logprobs.hetero_recipe_draw",
    "rope.apply":"isoexec.ops.attention.hetero_recipe_rope",
    "norms.qk": "isoexec.ops.attention.hetero_recipe_rope",
    # Order-free eager bindings shared by both arch families (statement + battery, no kernel of the class).
    "residual.add": "isoexec.ops.residual.hetero_recipe",
    "embed.lookup": "isoexec.ops.embed.hetero_recipe",
}

#: ``ops/_dispatch`` seam -> {class: kernel package under ``isoexec.ops``}.
SEAM_PACKAGES: dict[str, dict[str, str]] = {
    "gqa": {env.HOPPER_SIDE: "attention.gqa_sm90_100", env.BLACKWELL_SIDE: "attention.gqa_sm100_90"},
    "gdn": {env.HOPPER_SIDE: "gdn.gdn_sm90_100", env.BLACKWELL_SIDE: "gdn.gdn_sm100_90"},
    "conv": {env.HOPPER_SIDE: "gdn.conv_sm90_100", env.BLACKWELL_SIDE: "gdn.conv_sm100_90"},
    "norms": {env.HOPPER_SIDE: "norms.norms_sm90_100", env.BLACKWELL_SIDE: "norms.norms_sm100_90"},
    "logprobs": {env.HOPPER_SIDE: "logprobs.logprobs_sm90_100", env.BLACKWELL_SIDE: "logprobs.logprobs_sm100_90"},
    "rope": {env.HOPPER_SIDE: "attention.rope_sm90_100", env.BLACKWELL_SIDE: "attention.rope_sm100_90"},
}

#: Op ids that are placement plumbing over a covered op's kernel, not kernels of their own: resolving them
#: under the class is not a fallback. (The row-parallel reduction's leaves are the class's ``mm`` kernel and
#: its tree is the recipe's own tree: ``ops/mm/hetero_recipe`` and ``collectives/pik/gemm._dispatch``.)
#: Empty on purpose: collectives are resolved by ``nn/_seams.py`` from the placement, not through ``guard``.
PLUMBING: frozenset[str] = frozenset()

_LOGGED: set[str] = set()
_FELL_BACK: dict[str, str] = {}


class OpClassRefusal(RuntimeError):
    """The requested op class has no implementation of what was asked for."""


def requested() -> str | None:
    """The op class of this process (``sm90_100`` / ``sm100_90``) or None. Validated against the live device."""
    if env.requested_name() is None:
        return None
    from isoexec.ops import _dispatch

    return env.class_for_arch(_dispatch.current_arch())


def recipe_module_name(op: str) -> str | None:
    """The recipe module covering ``op`` (exact id first, then the longest dotted prefix), or None."""
    parts = op.split(".")
    for n in range(len(parts), 0, -1):
        hit = RECIPES.get(".".join(parts[:n]))
        if hit is not None:
            return hit
    return None


def recipe(op: str):
    name = recipe_module_name(op)
    if name is None:
        raise OpClassRefusal(f"op {op!r} has no recipe in the heterogeneous class (covered: {sorted(RECIPES)})")
    return importlib.import_module(name)


def covers(op: str) -> bool:
    return recipe_module_name(op) is not None or op in PLUMBING


def _fall_back(what: str, native: str, *, site: str) -> None:
    """Record and announce (once per ``what``) that the class resolved ``what`` to the arch family."""
    _FELL_BACK[what] = native
    if what not in _LOGGED:
        _LOGGED.add(what)
        print(
            f"[ISOEXEC-OP-CLASS] INCOMPLETE FAMILY: {env.CLASS_ENV}={requested()} has no implementation of "
            f"{what!r}; {env.INCOMPLETE_ENV}=1 resolves it to the device's arch family ({native}) at {site}. "
            f"This process is NOT a cross-device twin for that op.",
            flush=True,
        )


def refusal(what: str, native: str, *, site: str) -> OpClassRefusal:
    cls = requested()
    return OpClassRefusal(
        f"{site}: {env.CLASS_ENV}={cls} has no implementation of {what!r} (the class covers ops "
        f"{sorted(RECIPES)} and seams {sorted(SEAM_PACKAGES)}). Refusing rather than running {native}: an arch "
        f"family's kernel is not a twin of anything on {env.DEVICE_ARCH[env.TWIN[cls]]}, so the two hosts "
        f"would silently disagree. Development only: {env.INCOMPLETE_ENV}=1 resolves the remaining ops to the "
        f"arch family, logged and recorded."
    )


def guard(op: str, *, site: str) -> None:
    """Called by ``ops/_resolve.resolve`` before a family resolves ``op``. No class requested: a no-op."""
    if requested() is None or covers(op):
        return
    native = "the arch family"
    if not env.incomplete_allowed():
        raise refusal(op, native, site=site)
    _fall_back(op, native, site=site)


def seam_package(seam: str) -> str | None:
    """The class's kernel package for a dispatch seam, or None (no class, or the seam is not covered)."""
    cls = requested()
    if cls is None:
        return None
    return SEAM_PACKAGES.get(seam, {}).get(cls)


def guard_seam(seam: str, native: str | None, *, site: str) -> None:
    """Called where a seam's kernel module is about to be USED (not merely enumerated)."""
    if requested() is None or seam in SEAM_PACKAGES:
        return
    if not env.incomplete_allowed():
        raise refusal(f"seam:{seam}", f"ops/{native}" if native else "the legacy arm", site=site)
    _fall_back(f"seam:{seam}", f"ops/{native}" if native else "legacy", site=site)


def fell_back() -> dict[str, str]:
    """``{op or seam: what it resolved to}`` for everything the incomplete switch let through so far."""
    return dict(_FELL_BACK)


def record() -> dict[str, Any] | None:
    """What a peer must match, or None when no class is requested.

    Symmetric by construction: a complete class's record names no side, so the Hopper engine's record equals
    the Blackwell trainer's exactly when they bind the same recipes at the same digests.
    """
    cls = requested()
    if cls is None:
        return None
    recipes = {}
    for op, name in sorted(RECIPES.items()):
        mod = importlib.import_module(name)
        recipes[op] = {"recipe": mod.RECIPE_ID, "impl": mod.IMPL_ID, "version": mod.VERSION, "digest": mod.digest()}
    from isoexec.ops.collectives.pik_tp_invariant import _num_leaves

    return {
        "twin_class": env.TWIN_CLASS_ID,
        "recipes": recipes,
        # The deployment's declared largest TP degree on a row-parallel K axis (``ISOEXEC_PIK_LEAVES``): the mm
        # recipe cuts such a K into d_max segments, so two processes at different d_max bind the same recipe
        # digests and compute different bits. The only runtime declaration the class's numerics read.
        "d_max": _num_leaves(),
        # A complete class reports False on both devices. Under the development switch: the arch whose family
        # serves every op the class lacks -- equal between two processes of one arch (a same-arch development
        # run compares clean), never equal across devices.
        "incomplete": f"arch-family:{env.DEVICE_ARCH[cls]}" if env.incomplete_allowed() else False,
    }


def side_record() -> dict[str, Any] | None:
    """``record()`` plus this process's own side (for receipts and logs; never compared)."""
    rec = record()
    if rec is None:
        return None
    cls = requested()
    return {**rec, "side": cls, "twin_side": env.TWIN[cls], "fell_back": fell_back()}


def require_same_record(mine: Mapping[str, Any] | None, theirs: Mapping[str, Any] | None, *, who: str,
                        here: str = "here") -> None:
    """Refuse unless the peer ``who`` binds the same class at the same recipe digests as ``here``.

    Either party running no class while the other runs one is a refusal. An incomplete class (development
    switch) matches only a peer on the same arch with the same switch: the ops it lacks then run the same
    arch-family kernels on both; across devices it is refused whatever its digests say.
    """
    if mine is None and theirs is None:
        return
    if mine is None or theirs is None:
        raise OpClassRefusal(
            f"op_class.missing: {here if mine is None else who} runs no op class and "
            f"{who if mine is None else here} runs {(theirs or mine)['twin_class']!r}; set {env.CLASS_ENV} on both"
        )
    if mine.get("incomplete", False) != theirs.get("incomplete", False):
        raise OpClassRefusal(
            f"op_class.incomplete: {here} {mine.get('incomplete', False)!r}, {who} {theirs.get('incomplete', False)!r}. "
            f"{env.INCOMPLETE_ENV}=1 resolves the ops the class lacks to the device's arch family; that is a twin "
            f"only of a process on the same arch with the same switch, never of the other device"
        )
    if mine.get("twin_class") != theirs.get("twin_class"):
        raise OpClassRefusal(f"op_class.twin_class: {here} {mine.get('twin_class')!r}, {who} {theirs.get('twin_class')!r}")
    if mine.get("d_max") != theirs.get("d_max"):
        raise OpClassRefusal(
            f"op_class.d_max: {here} {mine.get('d_max')!r}, {who} {theirs.get('d_max')!r}. ISOEXEC_PIK_LEAVES is the "
            f"deployment's declared largest row-parallel TP degree; the mm recipe cuts K into that many segments, so "
            f"it is one value on every process of the deployment"
        )
    a, b = mine.get("recipes", {}), theirs.get("recipes", {})
    for op in sorted(set(a) | set(b)):
        if a.get(op) != b.get(op):
            raise OpClassRefusal(
                f"op_class.recipes.{op}: {here} {a.get(op)!r}, {who} {b.get(op)!r}. The two sides bind different "
                f"recipes (or different vendored kernel sources) for {op!r}; they would compute different bits, "
                f"so they do not start. Run both hosts from the same IsoExec revision."
            )


def _reset_for_tests() -> None:
    _LOGGED.clear()
    _FELL_BACK.clear()


__all__ = [
    "OpClassRefusal",
    "RECIPES",
    "SEAM_PACKAGES",
    "covers",
    "fell_back",
    "guard",
    "guard_seam",
    "record",
    "recipe",
    "refusal",
    "require_same_record",
    "requested",
    "seam_package",
    "side_record",
]
