"""Derive the Hopper execution's gate battery from the sm90 family's own (``gdn_cpr_sm90/tests`` at
``hetero_gdn._derive.POLICY_COMMIT``): the same tests, bound to ``hetero_gdn/ops_hopper.py`` (``kernels/core_sm90``
compiled in the class's tree) and to the Hopper side's trainer core.

    python -m isoexec.ops.gdn.hetero_gdn.tests_hopper._derive write | check

Every edit is an import rebinding (``EDITS``); no assertion, input or tolerance is touched. Not derived, and why:
``test_contract_cpu`` / ``test_schedule_policy_cpu`` / ``test_engine_state_gpu`` are about the family's package,
schedule module and pool (this class's are tested in ``ops/gdn/tests``, ``ops/tests`` and ``hetero_gdn/tests``);
``test_mma_facts_gpu`` / ``test_policy_literal_gpu`` build their own extensions inside the family's build
directory (this class's literal reference is ``hetero_gdn/reference.py``, held to both executions by
``battery.reference_corpus``); ``test_reverse_cumsum_cpu`` tests ``gdn_cpr_sm90.fla_backward``, which this class
imports rather than copies.
"""

from __future__ import annotations

import sys
from pathlib import Path

from isoexec.ops.gdn.hetero_gdn import _derive as kernels

HERE = Path(__file__).resolve().parent
ORIGIN = "isoexec/ops/gdn/gdn_cpr_sm90/tests"
FILES = ("_fixtures.py", "conftest.py", "test_backward_gpu.py", "test_composition_gpu.py",
         "test_forward_progress_gpu.py", "test_host_metadata_gpu.py", "test_identity_gpu.py", "test_packs_gpu.py",
         "test_poisoned_records_gpu.py", "test_record_encoding_gpu.py", "test_splits_and_slots_gpu.py",
         "test_stress_gpu.py", "test_trainer_host_free_gpu.py")

#: Ordered textual replacements (all occurrences).
EDITS = (
    ("from isoexec.ops.gdn.gdn_cpr_sm90 import ops as G", "from isoexec.ops.gdn.hetero_gdn import ops_hopper as G"),
    ("from isoexec.ops.gdn.gdn_cpr_sm90 import integration, ops",
     "from isoexec.ops.gdn.hetero_gdn import hopper_integration as integration\n"
     "from isoexec.ops.gdn.hetero_gdn import ops_hopper as ops"),
    ("from isoexec.ops.gdn.gdn_cpr_sm90 import integration",
     "from isoexec.ops.gdn.hetero_gdn import hopper_integration as integration"),
    ("from isoexec.ops.gdn.gdn_cpr_sm90 import ops", "from isoexec.ops.gdn.hetero_gdn import ops_hopper as ops"),
    ("from isoexec.ops.gdn.gdn_cpr_sm90.integration import gdn_cpr_sm90_core",
     "from isoexec.ops.gdn.hetero_gdn.hopper_integration import gdn_core as gdn_cpr_sm90_core"),
    ("integration.gdn_cpr_sm90_core(", "integration.gdn_core("),
    ("isoexec.ops.gdn.gdn_cpr_sm90.tests.", "isoexec.ops.gdn.hetero_gdn.tests_hopper."),
)
#: What stays the family's module on purpose: its float64 reference and the vendored FLA backward stages.
KEPT = ("isoexec.ops.gdn.gdn_cpr_sm90.reference", "isoexec.ops.gdn.gdn_cpr_sm90.fla_backward")
HEADER = ("# Derived from {origin}/{name} at {commit} by hetero_gdn/tests_hopper/_derive.py\n"
          "# (import rebinding only). Do not edit: change the origin or the derivation.\n")


def derive(name: str, text: str) -> str:
    for old, new in EDITS:
        text = text.replace(old, new)
    left = [line for line in text.splitlines() if "gdn_cpr_sm90" in line and "import" in line
            and not any(k in line for k in KEPT) and "gdn_cpr_sm90_core" not in line]
    if left:
        raise RuntimeError(f"{name}: imports of the family this derivation does not rebind: {left}")
    return HEADER.format(origin=ORIGIN, name=name, commit=kernels.POLICY_COMMIT[:12]) + text


def derived() -> dict[str, str]:
    return {name: derive(name, kernels.origin(kernels.POLICY_COMMIT, f"{ORIGIN}/{name}").decode()) for name in FILES}


def check() -> dict:
    try:
        want = derived()
    except kernels.OriginUnavailable as e:
        return {"differs": [], "origin_unavailable": str(e), "checked": 0}
    differs = [n for n, text in want.items() if not (HERE / n).is_file() or (HERE / n).read_text() != text]
    return {"differs": differs, "origin_unavailable": None, "checked": len(want)}


def main(argv) -> int:
    if (argv[0] if argv else "check") == "write":
        for name, text in derived().items():
            (HERE / name).write_text(text)
        print(f"wrote {len(FILES)} files under {HERE}")
        return 0
    out = check()
    print(out)
    return 1 if out["differs"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
