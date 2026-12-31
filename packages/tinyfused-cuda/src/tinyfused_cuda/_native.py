# SPDX-License-Identifier: MIT
"""Thread safety and use-after-close protection for native engine handles.

This module is byte-identical in ``tinyfused-metal`` and ``tinyfused-cuda``;
both test suites assert it.
"""

from __future__ import annotations

from tinyfused_runtime._native import (
    NativeCalls as NativeCalls,
    native_call as native_call,
    native_close as native_close,
)
