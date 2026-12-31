# SPDX-License-Identifier: MIT
"""Re-export canonical CNN packer from ``tinyfused_runtime.packers.cnn``."""

from __future__ import annotations

from tinyfused_runtime.packers._shim import alias_packer

PACK_VERSION = "cnn_tfw_v2"

alias_packer(__name__, "cnn", local=("PACK_VERSION",))
