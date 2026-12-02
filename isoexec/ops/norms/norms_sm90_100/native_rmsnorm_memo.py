"""The arch-neutral memo of torch's own ``_native`` RMSNorm admission predicate (an ``ops.norms`` facade export).
It selects nothing and changes no kernel of the class."""

from isoexec.ops.norms.norms_sm90.native_rmsnorm_memo import *  # noqa: F401,F403
from isoexec.ops.norms.norms_sm90.native_rmsnorm_memo import (  # noqa: F401
    install_native_rmsnorm_memo,
    native_rmsnorm_memo_counts,
    revert_native_rmsnorm_memo,
)
