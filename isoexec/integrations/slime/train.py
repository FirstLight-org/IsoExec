"""Run slime's own training loop with the IsoExec actor.

From a slime checkout: ``python -m isoexec.integrations.slime.train <slime args> --isoexec-model-package ...``.
slime's ``train.py`` stays the loop owner; this entry parses its arguments with the IsoExec options,
pins them, and passes the actor class.
"""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    sys.path.insert(0, str(Path.cwd()))  # slime's train.py is a top-level script of its checkout
    import train as slime_train

    from slime.observability.logging_utils import configure_logger
    from slime.utils.arguments import parse_args

    from .actor import IsoExecMegatronTrainRayActor
    from .config import add_arguments, prepare_args

    args, restore_plan = parse_args(add_arguments, return_restore_plan=True)
    configure_logger()
    prepare_args(args)
    slime_train.main(args, restore_plan, actor_cls=IsoExecMegatronTrainRayActor)


if __name__ == "__main__":
    main()
