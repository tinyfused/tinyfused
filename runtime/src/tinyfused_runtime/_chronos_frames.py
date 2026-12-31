# SPDX-License-Identifier: MIT
"""Data frames of many series for Chronos.

``predict_df`` asks pandas for the frequency of every series by itself, to refuse
frames where two series differ. That takes 0.1 ms for a series, and is most of what
the processor does for a thousand of them. Here pandas is asked about the first
series, if the others certainly have the same frequency. In every other case the
original looks at all of them, and says what is wrong.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from functools import wraps
from typing import Any

import numpy as np


def _one_for_all(df: Any, id_column: str, timestamp_column: str) -> Any:
    """Return the rows of the first series if all series have its frequency.

    That is so for series with the same timestamps. It is also so where all of them
    have the same step of at most a day, whenever they begin: only for longer steps
    does pandas look at the calendar, as for months or for weeks by their day.
    None where it is not certain.
    """
    ids, stamps = df[id_column], df[timestamp_column]
    if len(df) < 6 or ids.iloc[0] == ids.iloc[-1]:
        return None
    if not isinstance(stamps.dtype, np.dtype) or stamps.dtype.kind != "M":
        return None
    lengths_of = sys.modules["chronos.df_utils"].get_series_lengths
    lengths = np.array(lengths_of(df, id_column=id_column))
    size = lengths[0]
    first = df.iloc[:size]
    # A series of two has no frequency. The rows may also not be in groups.
    if lengths.min() < 3 or lengths_of(first, id_column=id_column) != [size]:
        return None
    at = stamps.to_numpy().view(np.int64)
    if (lengths == size).all() and (at.reshape(-1, size) == at[:size]).all():
        return first
    # The step from the end of a series to the start of the next one is none.
    step = np.delete(np.diff(at), lengths.cumsum()[:-1] - 1)
    unit = stamps.dtype.str.replace("M", "m")
    day = np.timedelta64(1, "D").astype(unit).astype(np.int64)
    return first if 0 < step[0] <= day and (step == step[0]).all() else None


def infer_freq_from_df(original: Callable[..., Any]) -> Callable[..., Any]:
    """``infer_freq_from_df`` of Chronos."""

    @wraps(original)
    def run(
        df: Any, id_column: str = "item_id", timestamp_column: str = "timestamp"
    ) -> Any:
        try:
            first = _one_for_all(df, id_column, timestamp_column)
        except Exception:  # noqa: BLE001 - the original says it in its own words
            first = None
        return original(
            df if first is None else first,
            id_column=id_column,
            timestamp_column=timestamp_column,
        )

    return run
