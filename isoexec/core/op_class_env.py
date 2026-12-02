"""The op-class selector: one vocabulary, one parser, read at call time.

An op class is a set of kernels that is a declared bitwise twin of a set on ANOTHER GPU generation. The
arch families (``*_sm90``, ``*_sm100``) are selected by the device alone and make no cross-arch claim. The
heterogeneous class is selected explicitly:

    ISOEXEC_OP_CLASS=sm90_100    the Hopper side   (runs on sm90 devices; twin: sm100_90)
    ISOEXEC_OP_CLASS=sm100_90    the Blackwell side (runs on sm100 devices; twin: sm90_100)
    ISOEXEC_OP_CLASS=hetero      the side of this process's device (one value for a whole deployment)

Unset (the default) selects no class: every op resolves to the device's arch family exactly as before.

``ISOEXEC_OP_CLASS_INCOMPLETE=1`` is a DEVELOPMENT switch: an op the class does not implement yet resolves to
the device's arch family (logged once per op, recorded) instead of refusing. A process that uses it is not a
cross-device twin of anything; it exists so the class's finished ops can be exercised inside a real model.
"""

from __future__ import annotations

import os

CLASS_ENV = "ISOEXEC_OP_CLASS"
INCOMPLETE_ENV = "ISOEXEC_OP_CLASS_INCOMPLETE"

HOPPER_SIDE = "sm90_100"
BLACKWELL_SIDE = "sm100_90"
#: One value for both hosts of a deployment: each process takes the side of its own device.
EITHER_SIDE = "hetero"

#: class -> the device arch tag its kernels run on (``core.arch``'s vocabulary).
DEVICE_ARCH = {HOPPER_SIDE: "sm90", BLACKWELL_SIDE: "sm100"}
#: class -> its declared twin on the other GPU generation.
TWIN = {HOPPER_SIDE: BLACKWELL_SIDE, BLACKWELL_SIDE: HOPPER_SIDE}
#: The name both sides report: a symmetric id, so an engine's record equals its trainer's.
TWIN_CLASS_ID = "hetero.sm90_100+sm100_90"

CLASSES = (HOPPER_SIDE, BLACKWELL_SIDE)
VOCABULARY = (*CLASSES, EITHER_SIDE)


class OpClassError(RuntimeError):
    """The requested op class cannot be honoured by this process (unknown name, or the wrong device)."""


def parse_op_class(value, env: str = CLASS_ENV) -> str | None:
    """Normalize one env value. Empty/absent -> None (no class); unknown refuses rather than falling back."""
    name = (value or "").strip().lower()
    if not name:
        return None
    if name not in VOCABULARY:
        raise OpClassError(
            f"{env}={value!r} names no op class; the vocabulary is {list(VOCABULARY)} (unset selects the "
            f"device's arch family). Refusing rather than falling back: a typo that falls back selects the "
            f"arch family on both hosts, and the two arch families are not cross-device twins."
        )
    return name


def requested_name() -> str | None:
    """The raw (validated) request: ``sm90_100``, ``sm100_90``, ``hetero`` or None. Reads no device."""
    return parse_op_class(os.environ.get(CLASS_ENV), CLASS_ENV)


def class_for_arch(arch: str) -> str | None:
    """The op class this process runs on a device of ``arch``, or None when no class is requested.

    ``hetero`` takes the side of the device. An explicit side on the other generation's device refuses: its
    kernels do not exist there, and running the device's arch family instead would be the silent fallback.
    """
    name = requested_name()
    if name is None:
        return None
    if name == EITHER_SIDE:
        for cls, device in DEVICE_ARCH.items():
            if device == arch:
                return cls
        raise OpClassError(
            f"{CLASS_ENV}={EITHER_SIDE} on arch {arch!r}: the heterogeneous class has a side for "
            f"{sorted(DEVICE_ARCH.values())} only"
        )
    if DEVICE_ARCH[name] != arch:
        raise OpClassError(
            f"{CLASS_ENV}={name} names the {DEVICE_ARCH[name]} side of the heterogeneous class and this "
            f"process's device is {arch!r}; set {CLASS_ENV}={TWIN[name]} (or {EITHER_SIDE}) on this host"
        )
    return name


def incomplete_allowed() -> bool:
    """The development switch: unimplemented ops of the class resolve to the arch family, loudly."""
    raw = os.environ.get(INCOMPLETE_ENV, "").strip()
    if raw not in ("", "0", "1"):
        raise OpClassError(f"{INCOMPLETE_ENV}={raw!r} must be 0 or 1")
    return raw == "1"


__all__ = [
    "BLACKWELL_SIDE",
    "CLASSES",
    "CLASS_ENV",
    "DEVICE_ARCH",
    "EITHER_SIDE",
    "HOPPER_SIDE",
    "INCOMPLETE_ENV",
    "OpClassError",
    "TWIN",
    "TWIN_CLASS_ID",
    "class_for_arch",
    "incomplete_allowed",
    "parse_op_class",
    "requested_name",
]
