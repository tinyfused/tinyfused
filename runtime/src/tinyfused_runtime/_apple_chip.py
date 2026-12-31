# SPDX-License-Identifier: MIT
"""Accept the GPU of an Apple chip by its generation."""

from __future__ import annotations

import logging
import re
from functools import cache

from ._cuda_kernel import report_uncompared

_logger = logging.getLogger("tinyfused")
# From the M1 and the A14 on, the GPU has SIMD groups of 32 threads and the reductions
# over them that the kernels use. A virtual machine reports "(Virtual)" and has another GPU.
_CAPABLE = re.compile(r"Apple (M\d+|A(1[4-9]|[2-9]\d))( \w+)?")
# The generations on which the original is faster, although the answers agree. On an M1
# (40 pairs) wav2vec2 takes 27.6 ms here and 23.0 ms in PyTorch
# for one second of audio, T5 486 ms and 404 ms for 32 tokens. BART takes 1.6 % longer for
# a text of 32 tokens and the same time for 18 texts, so it never gains there.
_SLOWER = {
    "bart": frozenset({"M1"}),
    "t5": frozenset({"M1"}),
    "wav2vec2": frozenset({"M1"}),
}


@cache
def chip() -> str:
    """Read the name of the Apple chip, or "" when it cannot be read."""
    from subprocess import DEVNULL, SubprocessError, check_output

    try:
        return check_output(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            timeout=2,
            stderr=DEVNULL,
            text=True,
        ).strip()
    except (OSError, SubprocessError):
        return ""


@cache
def _report_chip(block: str, found: str) -> None:
    _logger.warning(
        "%s needs the GPU of an Apple M1 or later. This is %s, so the original "
        "stays in use.",
        block,
        found or "an unknown chip",
    )


def is_capable(found: str) -> bool:
    """Say whether this name is an Apple chip whose GPU can run the kernels."""
    return bool(_CAPABLE.fullmatch(found))


def capable_chip(block: str, found: str, *compared: str) -> bool:
    """Admit an Apple chip by its generation, and name one that nobody has compared.

    ``compared`` names the chips on which the registered comparison of the block has
    passed. This is for kernels whose arithmetic every chip since the M1 has.
    """
    if not is_capable(found):
        _report_chip(block, found)
        return False
    report_uncompared(block, found, compared)
    return True


def original_faster(block: str) -> bool:
    """Say whether the original was measured to be faster on this generation of chips."""
    slower = _SLOWER.get(block)
    # Most blocks are not in the table, and they do not need the name.
    found = _CAPABLE.fullmatch(chip()) if slower else None
    return bool(slower and found and found[1] in slower)
