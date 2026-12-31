# SPDX-License-Identifier: MIT
"""Fail-closed activation of the engine drop-in hooks.

This module is byte-identical in ``tinyfused-metal`` and ``tinyfused-cuda``;
both test suites assert it. Every target ends in exactly one status string:

``installed``
    The hook patched its original library, or does so when the program imports it.
``standalone``
    The engine has no original to patch; use its library API directly.
``unsupported: <why>``
    The original exists, but this backend has no hook for it.
``disabled: TINYFUSED_DISABLE``
    The runtime environment registry disabled the engine.
``skipped: <module> not installed``
    The original (or one of its dependencies) is not importable.
``failed: <error>``
    The attempt raised and rolls back its own writes.

``install`` and ``uninstall`` never raise for a missing original, and both are
idempotent.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from tinyfused_runtime import _dropin_shared as _shared

_MOD = sys.modules[__name__]
_BACKEND = __name__.split(".")[0].rsplit("_", 1)[-1]


@dataclass(frozen=True)
class Hook(_shared.Hook):
    _backend = _BACKEND


_shared.bind_backend_module(_MOD)


def run_accelerated(
    record: dict[str, Any],
    where: str,
    call: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Run one accelerated call according to the fallback rules."""
    try:
        result = call(*args, **kwargs)
    except Exception as exc:
        accelerator_failed(record, exc, where)  # type: ignore[name-defined]
    count_accelerated(record)  # type: ignore[name-defined]
    return result
