# SPDX-License-Identifier: MIT
"""Re-export canonical UNet/VAE packer from ``tinyfused_runtime.packers.unet_sd``."""

from __future__ import annotations

import hashlib
from typing import Any

from tinyfused_runtime.packers import unet_sd as _impl
from tinyfused_runtime.packers._shim import alias_packer

PACK_VERSION = _impl.PACK_VERSION


def _module_sig(model: Any, config: dict[str, Any]) -> str:
    return _impl._module_sig_hash(hashlib.sha256(PACK_VERSION.encode("utf-8")), model, config)


alias_packer(__name__, "unet_sd", local=("PACK_VERSION", "_module_sig"))
