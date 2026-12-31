# SPDX-License-Identifier: MIT
"""Re-export canonical packer from ``tinyfused_runtime.packers.qwen35_vlm``."""

from __future__ import annotations

from tinyfused_runtime.packers._shim import alias_packer

alias_packer(__name__, "qwen35_vlm")
