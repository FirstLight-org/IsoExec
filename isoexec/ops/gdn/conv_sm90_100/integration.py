"""The op-table face of conv_sm90_100: the implementation identity and the engine / trainer adapters
(``ops/gdn/hetero_gdn/conv_integration.py`` holds the code both sides share)."""

from __future__ import annotations

from isoexec.ops.gdn.hetero_gdn.conv_integration import (IMPL, causal_conv1d_fn, causal_conv1d_update, gdn_native_conv,
                                                         install, stats, uninstall)

__all__ = ["IMPL", "causal_conv1d_fn", "causal_conv1d_update", "gdn_native_conv", "install", "stats", "uninstall"]
