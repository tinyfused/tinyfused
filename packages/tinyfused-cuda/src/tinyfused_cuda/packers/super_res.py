# SPDX-License-Identifier: MIT
"""Re-export canonical packer from ``tinyfused_runtime.packers.super_res``."""

from __future__ import annotations

from tinyfused_runtime.packers._shim import alias_packer

alias_packer(__name__, "super_res")
