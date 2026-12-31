# SPDX-License-Identifier: MIT
"""Series are forecast in tables with others of about their length.

A table is as long as its longest series, and the network computes the empty places before the others as well. One
series of 8192 values among 255 of 300 makes that 25 times the work. The empty places do not count in the answer, so
series are sorted by length and divided wherever that saves more than another pass over the card costs.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

_Numbers = np.ndarray[Any, Any]


def in_order(rows: _Numbers, most: int) -> list[slice]:
    """Divide items into tables one after the other: the one that reaches ``most`` rows is the last of its table."""
    before = np.cumsum(rows) - rows
    found, first = [], 0
    while first < len(rows):
        last = int(np.searchsorted(before, before[first] + most))
        found.append(slice(first, last))
        first = last
    return found


def _divide(lengths: _Numbers, rows: _Numbers, part: slice, fixed: int) -> list[slice]:
    """Divide a part, longest item first, for as long as a cut saves more than ``fixed``."""
    found, left = [], [part]
    while left:
        part = left.pop()
        behind = np.cumsum(rows[part][::-1])[::-1]
        saved = (lengths[part.start] - lengths[part]) * behind
        cut = int(saved.argmax())
        if saved[cut] > fixed:
            left += [slice(part.start + cut, part.stop), slice(part.start, part.start + cut)]
        else:
            found.append(part)
    return found


def tables(lengths: Any, rows: Any, most: int, fixed: int) -> list[_Numbers]:
    """Return the places of the items of each table.

    Parameters
    ----------
    lengths
        For each item, how many positions the network computes for one of its rows.
    rows
        For each item, its rows, which stay together.
    most
        The rows of a table. An item that begins below it is still taken.
    fixed
        The time of a pass that does not depend on its size, in positions of one row.
    """
    lengths, rows = np.asarray(lengths, dtype=np.int64), np.asarray(rows, dtype=np.int64)
    places = np.arange(len(lengths))
    plain = in_order(rows, most)
    if not len(lengths) or lengths.min() == lengths.max():
        return [places[part] for part in plain]
    order = np.argsort(-lengths, kind="stable")
    ordered, beside = lengths[order], rows[order]
    parts = [piece for part in in_order(beside, most) for piece in _divide(ordered, beside, part, fixed)]
    before = sum(int(lengths[part].max() * rows[part].sum()) + fixed for part in plain)
    after = sum(int(ordered[part.start] * beside[part].sum()) + fixed for part in parts)
    if after + fixed >= before:
        return [places[part] for part in plain]
    return [np.sort(order[part]) for part in parts]


def padded(rows: Sequence[_Numbers]) -> _Numbers:
    """Stack series, the shorter ones behind NaN."""
    width = max(1, *(row.size for row in rows))
    values = np.full((len(rows), width), np.nan, dtype=np.float32)
    for value, row in zip(values, rows, strict=True):
        value[width - row.size :] = row
    return values


def by_length(
    rows: Sequence[_Numbers], patch: int, beside: int, fixed: int, forecast: Callable[[_Numbers], _Numbers]
) -> _Numbers:
    """Forecast series that stand alone, those of about one length together, and return them in their order.

    ``beside`` is what the network computes for a row besides its patches of ``patch`` values, ``fixed`` as in ``tables``.
    """
    lengths = [-(-row.size // patch) + beside for row in rows]
    found = tables(lengths, np.ones(len(rows), dtype=np.int64), len(rows), fixed)
    if len(found) == 1:
        return forecast(padded(rows))
    made = [forecast(padded([rows[i] for i in places])) for places in found]
    values = np.empty((len(rows), *made[0].shape[1:]), dtype=made[0].dtype)
    for places, part in zip(found, made, strict=True):
        values[places] = part
    return values
