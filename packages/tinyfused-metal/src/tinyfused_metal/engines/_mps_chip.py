# SPDX-License-Identifier: Apache-2.0
"""Hardware gate for MPS specializations."""

from __future__ import annotations

from tinyfused_runtime._apple_chip import chip, is_capable
from tinyfused_runtime._cuda_kernel import report_uncompared

_COMPARED = ("Apple M3 Pro",)


def refusal(engine: str, part: str) -> str | None:
    """Say why ``part`` keeps the original on this chip, or return None."""
    found = chip()
    if not is_capable(found):
        return f"the {part} needs an Apple M1 or later, this is {found or 'an unknown chip'}"
    report_uncompared(engine, found, _COMPARED)
    return None
