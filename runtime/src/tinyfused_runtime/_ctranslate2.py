# SPDX-License-Identifier: MIT
"""What the native Whisper kernels need to know about a call of CTranslate2 4.9.4 or 4.9.5, which faster-whisper runs."""

from __future__ import annotations

import ctypes
import math

MOST_FINISHED = 16  # the finished texts that a kernel can hold


def search_limits(
    beam: int,
    patience: float,
    length_penalty: float,
    max_length: int,
    prompt: int,
    context: int,
) -> tuple[int, str]:
    """Return the number of steps, and why only CTranslate2 itself can take the call, or ``""``.

    CTranslate2 counts the prompt without its last token, which is the first input of the search.
    """
    steps = min(max_length // 2, max_length - (prompt - 1))
    if max_length > context or steps < 1:
        return steps, f"max_length={max_length}"
    # std::round of an FP32 product: halves go away from zero.
    product = ctypes.c_float(ctypes.c_float(patience).value * beam).value
    most = math.floor(product + 0.5)
    # The search goes on while fewer than `most` texts are finished, and one step can finish `beam` more.
    if most < 1 or (beam > 1 and most - 1 + beam > MOST_FINISHED):
        return steps, f"patience={patience}"
    if beam > 1 and length_penalty == 0:  # then the first finished best beam ends it
        return steps, f"length_penalty={length_penalty}"
    return steps, ""
