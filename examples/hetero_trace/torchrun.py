#!/usr/bin/env python3
"""``torch.distributed.run`` that keeps a rank's refusal apart from its failure.

Plain torchrun exits 1 whatever its ranks exited with, so a rank that refused (exit 2) would look like a bit
mismatch (exit 1). This is the same command line and the same process, except that it exits ``REFUSED`` when a
rank did. Any other rank failure (a mismatch, a crash) still exits 1.
"""

from __future__ import annotations

import sys

REFUSED = 2


def main() -> int:
    from torch.distributed import run
    from torch.distributed.elastic.multiprocessing.errors import ChildFailedError

    try:
        run.main()
    except ChildFailedError as error:
        if any(failure.exitcode == REFUSED for failure in error.failures.values()):
            return REFUSED
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
