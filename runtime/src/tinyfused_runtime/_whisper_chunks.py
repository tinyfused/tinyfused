# SPDX-License-Identifier: MIT
"""The texts of a long recording that Whisper got in chunks.

``pipeline(..., chunk_length_s=30)`` cuts a recording into chunks that lap over. To join the tokens of two chunks the
original shifts one along the other, and for each of some 400 shifts makes two arrays and compares them: 6 ms for a pair,
nearly a second for an hour. The equal tokens of all shifts can be counted at once, as those on the diagonals of a table.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import Any

import numpy as np

TARGET = (
    "transformers.models.whisper.tokenization_whisper",
    "",
    "_find_longest_common_sequence",
)


def _overlap(left: Any, right: Any, times: Any = None) -> tuple[int, int, int, int]:
    """Return which part of the left tokens lies on which part of the right ones.

    ``times`` are those of the left and of the right tokens. Then only tokens count
    whose times are in order.
    """
    size, other = len(left), len(right)
    best = (size, size, 0, 0)
    if not size or not other:
        return best
    a, b = np.nonzero(np.array(left)[:, None] == np.array(right))
    if times is not None:
        first, second = times
        pairs = zip(a.tolist(), b.tolist(), strict=True)
        kept = np.array([first[x] <= second[y] for x, y in pairs], bool)
        a, b = a[kept], b[kept]
    shift = np.arange(1, size + other)
    matches = np.bincount(size - a + b, minlength=size + other)[1:]
    # The original favors many matches, and long parts by a little.
    score = np.where(matches > 1, matches / shift + shift / 10000.0, 0.0)
    i = int(score.argmax()) + 1
    if matches[i - 1] < 2:
        return best
    return max(0, size - i), min(size, size + other - i), max(0, i - size), min(other, i)


def _joined(sequences: list[list[int]], times: Any) -> Any:
    left, tokens = sequences[0], list[int]()
    left_times, all_times = (times[0] if times else []), list[Any]()
    for at, right in enumerate(sequences[1:], 1):
        found = _overlap(left, right, (left_times, times[at]) if times else None)
        # Each half of the overlap comes from the chunk that also has its other side.
        left_end, right_start = (found[1] + found[0]) // 2, (found[3] + found[2]) // 2
        tokens.extend(left[:left_end])
        left = right[right_start:]
        if times:
            all_times.extend(left_times[:left_end])
            left_times = times[at][right_start:]
    tokens.extend(left)
    if times is None:
        return tokens
    return tokens, [*all_times, *left_times]


def find_longest_common_sequence(original: Callable[..., Any]) -> Callable[..., Any]:
    """``_find_longest_common_sequence`` of the tokenizer of Whisper."""

    @wraps(original)
    def run(sequences: Any, token_timestamp_sequences: Any = None) -> Any:
        try:
            return _joined(sequences, token_timestamp_sequences)
        except Exception:  # noqa: BLE001 - the original says it in its own words
            return original(sequences, token_timestamp_sequences)

    return run
