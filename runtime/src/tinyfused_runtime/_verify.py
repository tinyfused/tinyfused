# SPDX-License-Identifier: MIT
"""Shadow verification of accelerated calls (``TINYFUSED_VERIFY=1``).

For the first ``TINYFUSED_VERIFY_CALLS`` accelerated calls of each engine the
routed drop-in also runs the original on the same arguments, measures how far
the native output is from it, and writes one line to stderr::

    tinyfused-verify: {"engine": "text_enc", "call": 1, "verdict": "ok", ...}

A breach of the registered threshold writes ``tinyfused-verify WARNING:``
instead. The threshold follows the precision that actually ran (the engine's
reported effective precision, else its default from ``_precision`` under
``TINYFUSED_QUANT``). The caller receives the native result object unchanged;
a failure of the shadow call is reported on the line and not raised. Nothing
is written to stdout, and the line is written directly rather than through
``warnings`` so ``-W error`` cannot turn a report into an exception.

``TINYFUSED_VERIFY_STRICT=1`` (CI) raises ``TinyfusedError`` after the line is
written when the verdict is ``breach`` or ``error`` (the shadow could not run,
so parity is unknown). ``incomparable`` and ``skipped`` (streaming) calls are
only logged: there is no parity to enforce.
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any, TextIO

from ._env import LOSSLESS_QUANT, parse_quant, verify_budget, verify_strict


class VerifiedSetter:
    """Let shadow mode compare state produced by a setter that returns None.

    The reference callable writes into a separate receiver. The real receiver
    keeps its state even when the comparison raises a strict verification error.
    """

    def __init__(
        self,
        write: Callable[..., None],
        read: Callable[[], Any],
        reference: Callable[..., Any],
    ) -> None:
        self.write = write
        self.read = read
        self.reference = reference

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        return self.write(*args, **kwargs)

    def observe(self, *args: Any, **kwargs: Any) -> Any:
        self.write(*args, **kwargs)
        return self.read()


PREFIX = "tinyfused-verify"

THRESHOLDS: Mapping[str, Mapping[str, float]] = {
    # fp32 engine output against an fp32 original model.
    "fp32": {"min_cosine": 0.9999, "max_rel_err": 0.003},
    # fp16 engine output against the caller's original (usually fp32) model.
    "lossless": {"min_cosine": 0.999, "max_rel_err": 0.02},
    # Opt-in q8 / bf12 / q4 weights change values by design.
    "quantized": {"min_cosine": 0.99, "max_rel_err": 0.15},
}
"""Parity a verified call must meet, by precision class of the weights that ran."""

_LOSSLESS_PRECISIONS = frozenset({"unquantized", "fp16", "fp32"})
"""Weight formats that keep the checkpoint's values (``+`` joins mixed formats)."""

_NUMERIC_KINDS = "biuf"


def _dtype_name(dtype: Any) -> str | None:
    return None if dtype is None else str(dtype).removeprefix("torch.")


def _as_array(value: Any) -> tuple[Any, str | None] | None:
    """Return a numeric leaf as ``(array, source dtype name)``, or None.

    Python scalars carry no dtype name (None), so they are never held to one.
    """
    import numpy as np

    if isinstance(value, np.ndarray):
        array, name = value, value.dtype.name
    elif isinstance(value, (bool, int, float)):
        array, name = np.asarray(value), None
    elif type(value).__module__ == "numpy":
        array = np.asarray(value)
        name = array.dtype.name
    elif callable(getattr(value, "detach", None)):
        name = _dtype_name(getattr(value, "dtype", None))
        tensor = value.detach()
        exact = name is not None and name.startswith(("int", "uint", "bool"))
        if not exact and callable(getattr(tensor, "float", None)):
            tensor = tensor.float()
        array = np.asarray(tensor.cpu().numpy())
    else:
        return None
    return (array, name) if array.dtype.kind in _NUMERIC_KINDS else None


def _mismatch(state: dict[str, Any], why: str) -> None:
    state["structure"] = "mismatch"
    state["why"] = why


def _leaf(
    left: tuple[Any, str | None], right: tuple[Any, str | None], state: dict[str, Any]
) -> None:
    import numpy as np

    (a, a_name), (b, b_name) = left, right
    if a.shape != b.shape:
        _mismatch(state, f"shape {a.shape} != {b.shape}")
    elif a_name is not None and b_name is not None and a_name != b_name:
        _mismatch(state, f"dtype {a_name} != {b_name}")
    elif (a.dtype.kind == "b") != (b.dtype.kind == "b"):
        _mismatch(state, f"dtype {a.dtype.name} != {b.dtype.name}")
    elif a.dtype.kind in "biu" or b.dtype.kind in "biu":
        # Token ids, labels and masks: any difference is a different answer.
        state["exact"].append(bool(np.array_equal(a, b)))
    else:
        state["arrays"].append((a, b))
        state["names"].append(state["name"])
        state["rows"].append(state["row"])


def _children(value: Any) -> list[tuple[str, Any]] | None:
    if isinstance(value, (list, tuple)):
        return [(str(index), item) for index, item in enumerate(value)]
    if (
        hasattr(value, "__dict__")
        and not callable(value)
        and type(value).__module__ != "builtins"
    ):
        return [
            (key, item) for key, item in vars(value).items() if not key.startswith("_")
        ] or None
    return None


def _mapping_pairs(
    native: Mapping[Any, Any], reference: Mapping[Any, Any], state: dict[str, Any]
) -> list[tuple[Any, Any]] | None:
    left_keys = {(type(k), k) for k in native}
    right_keys = {(type(k), k) for k in reference}
    if left_keys != right_keys:
        _mismatch(state, "keys differ")
        return None
    return [(native[key], reference[key]) for key in native]


def _walk_mapping(
    native: Mapping[Any, Any], reference: Mapping[Any, Any], state: dict[str, Any]
) -> None:
    pairs = _mapping_pairs(native, reference, state)
    if pairs is None:
        return
    for key, (left_item, right_item) in zip(native, pairs):
        _walk_named(str(key), left_item, right_item, state)


def _walk_items(
    left_items: list[tuple[str, Any]],
    right_items: list[tuple[str, Any]],
    state: dict[str, Any],
) -> None:
    if [key for key, _ in left_items] != [key for key, _ in right_items]:
        _mismatch(state, "keys differ")
        return
    for (key, left_item), (_, right_item) in zip(left_items, right_items):
        _walk_named(key, left_item, right_item, state)


def _walk_named(key: str, native: Any, reference: Any, state: dict[str, Any]) -> None:
    """Walk one item. What it holds has its name, a place in a list has none."""
    outer = state["name"], state["row"], state["path"]
    if key.isdigit():
        state["row"] = state["path"]  # what stands in one list is a row, also if each item is a record
    else:
        state["name"] = key
    state["path"] = (*state["path"], key)
    _walk(native, reference, state)
    state["name"], state["row"], state["path"] = outer


def _walk_children(native: Any, reference: Any, state: dict[str, Any]) -> None:
    import numpy as np

    if type(native) is not type(reference):
        _mismatch(state, f"type {type(native).__name__} != {type(reference).__name__}")
        return
    if isinstance(native, Mapping):
        _walk_mapping(native, reference, state)
        return
    left_items, right_items = _children(native), _children(reference)
    if left_items is None or right_items is None:
        try:
            equal = native is reference or bool(np.all(native == reference))
        except Exception:  # noqa: BLE001 - any object can be here
            equal = False
        state["unknown"] |= not equal
        return
    if isinstance(native, tuple) and not state["name"] and not all(isinstance(one, (int, float)) for one in native):
        # What Transformers returns in place of an output with names: the scores come first, features later.
        left_items, right_items = ([(k if k == "0" else f"item {k}", v) for k, v in side] for side in (left_items, right_items))
    _walk_items(left_items, right_items, state)


def _walk_str(native: Any, reference: Any, state: dict[str, Any]) -> None:
    if type(native) is not type(reference):
        _mismatch(state, f"type {type(native).__name__} != {type(reference).__name__}")
        return
    state["texts"].append(native == reference)


def _walk_array_or_children(native: Any, reference: Any, state: dict[str, Any]) -> None:
    left, right = _as_array(native), _as_array(reference)
    if left is not None and right is not None:
        _leaf(left, right, state)
        return
    if left is not None or right is not None:
        _mismatch(state, f"type {type(native).__name__} != {type(reference).__name__}")
        return
    _walk_children(native, reference, state)


def _walk(native: Any, reference: Any, state: dict[str, Any]) -> None:
    if state["structure"] == "mismatch":
        return
    if isinstance(native, str) or isinstance(reference, str):
        _walk_str(native, reference, state)
        return
    if native is None or reference is None:
        if native is not reference:
            _mismatch(state, "None on one side")
        return
    _walk_array_or_children(native, reference, state)


def _cosine(left: Any, right: Any, norm_l: float, norm_r: float) -> float:
    if norm_l == 0.0 and norm_r == 0.0:
        return 1.0
    if norm_l == 0.0 or norm_r == 0.0:
        return 0.0
    return float(left @ right / (norm_l * norm_r))


def _resolve_axis(ndim: int, row_axis: int) -> int:
    if ndim == 0:
        if row_axis not in (0, -1):
            raise ValueError(f"row_axis {row_axis} out of bounds for 0D array")
        return 0
    ax = row_axis + ndim if row_axis < 0 else row_axis
    if not (0 <= ax < ndim):
        raise ValueError(f"row_axis {row_axis} out of bounds for ndim={ndim}")
    return ax


def _unit_views(arr: Any, row_axis: int | None) -> list[Any]:
    ax = _resolve_axis(arr.ndim, row_axis) if row_axis is not None else None
    if arr.size == 0:
        return []
    if arr.ndim < 2:
        return [arr.reshape(1, -1)]
    if arr.ndim == 2:
        return [arr]
    sample = arr.reshape(arr.shape[0], -1)
    if ax is None or ax == arr.ndim - 1:
        unit = arr.reshape(-1, arr.shape[-1])
    else:
        unit = arr.reshape(-1, math.prod(arr.shape[ax + 1 :]))
    return [unit] if unit.shape == sample.shape else [unit, sample]


def _view_stats(left_2d: Any, right_2d: Any) -> tuple[float, float]:
    import numpy as np

    nl = np.linalg.norm(left_2d, axis=1)
    nr = np.linalg.norm(right_2d, axis=1)
    nd = np.linalg.norm(left_2d - right_2d, axis=1)
    row_rel = np.where(
        nd == 0.0,
        0.0,
        np.where(nr > 0.0, nd / np.where(nr > 0.0, nr, 1.0), math.inf),
    )
    dots = np.einsum("ij,ij->i", left_2d, right_2d)
    denom = nl * nr
    cos = np.where(
        denom > 0.0,
        dots / np.where(denom > 0.0, denom, 1.0),
        np.where((nl == 0.0) & (nr == 0.0), 1.0, 0.0),
    )
    return float(np.max(row_rel)), float(np.min(cos))


def _row_stats_for_leaf(
    a: Any, b: Any, *, row_axis: int | None = None
) -> tuple[float, float, bool | None]:
    import numpy as np

    if a.size == 0:
        return 0.0, 1.0, None
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    worst_rel, min_cos = 0.0, 1.0
    for a2, b2 in zip(_unit_views(a64, row_axis), _unit_views(b64, row_axis)):
        view_rel, view_cos = _view_stats(a2, b2)
        worst_rel = max(worst_rel, view_rel)
        min_cos = min(min_cos, view_cos)
    argmax_ok = (
        bool(np.array_equal(np.argmax(a64, axis=-1), np.argmax(b64, axis=-1)))
        if a64.ndim >= 1
        else None
    )
    return worst_rel, min_cos, argmax_ok


def _elementwise_metrics(
    arrays: list[tuple[Any, Any]],
    max_elem_abs: float | None,
    max_elem_rel: float | None,
) -> dict[str, Any]:
    import numpy as np

    if max_elem_abs is None and max_elem_rel is None:
        return {}
    a_lim = 0.0 if max_elem_abs is None else max_elem_abs
    r_lim = 0.0 if max_elem_rel is None else max_elem_rel
    violations = 0
    for left_arr, right_arr in arrays:
        l64 = np.asarray(left_arr, dtype=np.float64)
        r64 = np.asarray(right_arr, dtype=np.float64)
        tol = a_lim + r_lim * np.abs(r64)
        violations += int(np.count_nonzero(np.abs(l64 - r64) > tol))
    return {
        "elem_ok": violations == 0,
        "elem_violations": violations,
        "elem_abs_limit": a_lim,
        "elem_rel_limit": r_lim,
    }


def _nonfinite_metrics(
    max_elem_abs: float | None, max_elem_rel: float | None, check_argmax: bool
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "max_abs": math.inf,
        "cosine": None,
        "rel_err": math.inf,
        "worst_row_rel_err": math.inf,
        "min_row_cosine": None,
        "argmax_match": False,
        "nonfinite": True,
    }
    if max_elem_abs is not None or max_elem_rel is not None:
        out["elem_ok"] = False
    if check_argmax:
        out["require_argmax"] = True
    return out


def _aggregate_row_metrics(
    arrays: list[tuple[Any, Any]], *, row_axis: int | None = None
) -> dict[str, Any]:
    worst_rel, min_cos = 0.0, 1.0
    argmax_flags: list[bool] = []
    for left_arr, right_arr in arrays:
        row_rel, row_cos, argmax_ok = _row_stats_for_leaf(
            left_arr, right_arr, row_axis=row_axis
        )
        worst_rel = max(worst_rel, row_rel)
        min_cos = min(min_cos, row_cos)
        if argmax_ok is not None:
            argmax_flags.append(argmax_ok)
    return {
        "worst_row_rel_err": worst_rel,
        "min_row_cosine": min_cos,
        "argmax_match": all(argmax_flags) if argmax_flags else None,
    }


def _float_metrics(
    arrays: list[tuple[Any, Any]],
    *,
    max_elem_abs: float | None = None,
    max_elem_rel: float | None = None,
    check_argmax: bool = False,
    row_axis: int | None = None,
) -> dict[str, Any]:
    import numpy as np

    left = np.concatenate([a.astype(np.float64).ravel() for a, _ in arrays])
    right = np.concatenate([b.astype(np.float64).ravel() for _, b in arrays])
    if not (np.isfinite(left).all() and np.isfinite(right).all()):
        return _nonfinite_metrics(max_elem_abs, max_elem_rel, check_argmax)
    diff = left - right
    norm_l, norm_r = float(np.linalg.norm(left)), float(np.linalg.norm(right))
    norm_d = float(np.linalg.norm(diff))
    rel_err = 0.0 if norm_d == 0.0 else norm_d / norm_r if norm_r else math.inf
    metrics: dict[str, Any] = {
        "max_abs": float(np.abs(diff).max()) if diff.size else 0.0,
        "cosine": _cosine(left, right, norm_l, norm_r),
        "rel_err": rel_err,
        **_aggregate_row_metrics(arrays, row_axis=row_axis),
    }
    if check_argmax:
        metrics["require_argmax"] = True
    metrics.update(_elementwise_metrics(arrays, max_elem_abs, max_elem_rel))
    return metrics


def _summary_metrics(state: dict[str, Any]) -> dict[str, Any]:
    arrays, texts, exact = state["arrays"], state["texts"], state["exact"]
    structure = state["structure"]
    if structure == "match" and not (arrays or texts or exact):
        structure = "incomparable"
    metrics: dict[str, Any] = {
        "structure": structure,
        "leaves": len(arrays),
        "max_abs": None,
        "cosine": None,
        "rel_err": None,
        "worst_row_rel_err": None,
        "min_row_cosine": None,
        "argmax_match": None,
        "decision_match": None,
        "text_match": all(texts) if texts else None,
        "exact_leaves": len(exact),
        "exact_match": all(exact) if exact else None,
        "unknown": state["unknown"],
    }
    if "why" in state:
        metrics["why"] = state["why"]
    return metrics


def _without_padding(left: Any, right: Any, mask: Any) -> tuple[Any, Any]:
    import numpy as np

    found = _as_array(mask)
    if found is None or left.ndim != 3 or found[0].shape != left.shape[:2]:
        return left, right
    kept = found[0].astype(bool)[..., None]
    return np.where(kept, left, 0), np.where(kept, right, 0)


def compare(
    native: Any,
    reference: Any,
    *,
    max_elem_abs: float | None = None,
    max_elem_rel: float | None = None,
    check_argmax: bool = False,
    row_axis: int | None = None,
    unnamed_scores: bool = True,
    mask: Any = None,
) -> dict[str, Any]:
    """Measure a native output against the original's output.

    Parameters
    ----------
    native, reference : Any
        Outputs to compare: arrays, tensors, numbers and strings, nested in
        mappings, sequences or plain objects.
    max_elem_abs : float or None, optional
        Absolute elementwise tolerance ``a`` in ``|T - S| <= a + r * |S|``.
    max_elem_rel : float or None, optional
        Relative elementwise tolerance ``r`` in ``|T - S| <= a + r * |S|``.
    check_argmax : bool, optional
        When True, require top-1 argmax along the last axis to match.
    row_axis : int or None, optional
        Explicit unit/row axis for multi-dimensional tensors; ``None`` checks
        both leaf-vector/token and sample levels alongside global metrics.
    unnamed_scores : bool, optional
        Whether arrays that no key names can be scores, for ``decision_match``.
    mask : tensor or None, optional
        The attention mask ``[rows, tokens]`` of the call. Where it is zero, the
        vectors of ``[rows, tokens, width]`` are padding and are not compared.

    Returns
    -------
    dict[str, Any]
        ``structure`` (``match``, ``mismatch`` or ``incomparable``), ``leaves``
        (floating arrays compared), ``max_abs``, ``cosine``, ``rel_err``,
        ``worst_row_rel_err``, ``min_row_cosine``, ``argmax_match``,
        ``decision_match`` (whether scores choose the same, None without any),
        ``unknown`` (whether some part differs or cannot be compared),
        ``text_match`` (None when no string was compared), ``exact_leaves``
        and ``exact_match`` for integer and bool leaves (token ids, masks),
        which must be equal, and ``why`` for a mismatch.

    Examples
    --------
    >>> compare([1.0, 2.0], [1.0, 2.0])["max_abs"]
    0.0
    """
    state: dict[str, Any] = {
        "structure": "match",
        "arrays": [],
        "names": [],
        "name": "",
        "rows": [],
        "row": (),
        "path": (),
        "texts": [],
        "exact": [],
        "unknown": False,
    }
    _walk(native, reference, state)
    if mask is not None:
        state["arrays"] = [_without_padding(a, b, mask) for a, b in state["arrays"]]
    metrics = _summary_metrics(state)
    if metrics["structure"] == "match" and state["arrays"]:
        metrics.update(
            _float_metrics(
                state["arrays"],
                max_elem_abs=max_elem_abs,
                max_elem_rel=max_elem_rel,
                check_argmax=check_argmax,
                row_axis=row_axis,
            )
        )
        metrics["decision_match"] = _same_decisions(state, unnamed_scores)
    return metrics


_DECISIONS = ("logit", "score", "prob")
_SAME_PIXELS = 0.99


def _same_decision(name: str, left: Any, right: Any, unnamed: bool) -> bool | None:
    """Whether two arrays of scores choose the same. None for an array that is no score.

    An array is one if its name says so, or if it has no name and is not a later item of a tuple. Each row has to
    have the same best place, what comes after it can differ. A column of single scores has to have the same best
    row and the same signs. In a map with four axes, the classes are the second one. There a few pixels may differ,
    because near a border any rounding moves them.
    """
    import numpy as np

    scores = any(word in name.lower() for word in _DECISIONS)
    if left.size == 0 or left.ndim == 0 or left.ndim > 4 or not (scores or (unnamed and not name)):
        return None
    if left.ndim == 4:
        same = left.argmax(1) == right.argmax(1) if left.shape[1] > 1 else (left > 0) == (right > 0)
        return bool(same.mean() >= _SAME_PIXELS)
    if left.shape[-1] > 1:
        return bool(np.array_equal(left.argmax(-1), right.argmax(-1)))
    return bool(left.argmax() == right.argmax() and np.array_equal(left > 0, right > 0))


def _same_decisions(state: dict[str, Any], unnamed: bool) -> bool | None:
    import numpy as np

    pairs, rows, column = [], {}, {}
    for name, row, (left, right) in zip(state["names"], state["rows"], state["arrays"]):
        if left.ndim == 0:  # one score per item of a list: together they are a row
            rows.setdefault((name, row), []).append((left, right))
        else:
            pairs.append((name, left, right))
    for (name, _), items in rows.items():  # rows of one score are a column
        (pairs.append((name, *map(np.stack, zip(*items)))) if len(items) > 1 else column.setdefault(name, []).extend(items))
    pairs += [(name, *map(np.stack, zip(*items))) for name, items in column.items() if len(items) > 1]
    found = [_same_decision(name, left, right, unnamed) for name, left, right in pairs]
    return None if all(one is None for one in found) else all(one is not False for one in found)


def threshold(
    environ: Mapping[str, str] | None = None, precision: str | None = None
) -> Mapping[str, float]:
    """Return the registered parity threshold for the precision that ran.

    ``precision`` is the engine's effective weight precision (for example
    ``fp32``, ``fp16``, ``q8`` or ``fp16+bf12``); without one the active
    ``TINYFUSED_QUANT`` decides.
    """
    if precision is not None:
        parts = precision.split("+")
        if all(part == "fp32" for part in parts):
            return THRESHOLDS["fp32"]
        lossless = all(part in _LOSSLESS_PRECISIONS for part in parts)
        return THRESHOLDS["lossless" if lossless else "quantized"]
    environ = os.environ if environ is None else environ
    try:
        mode = parse_quant(environ.get("TINYFUSED_QUANT"))
    except ValueError:
        mode = "auto"
    return THRESHOLDS["lossless" if mode in LOSSLESS_QUANT else "quantized"]


def _row_limits_breached(
    metrics: Mapping[str, Any], limits: Mapping[str, float]
) -> bool:
    worst_row = metrics.get("worst_row_rel_err")
    max_row = limits.get("max_row_rel_err", limits["max_rel_err"])
    if worst_row is not None and worst_row > max_row:
        return True
    min_row_cos = metrics.get("min_row_cosine")
    min_cos = limits.get("min_row_cosine", limits["min_cosine"])
    return min_row_cos is not None and min_row_cos < min_cos


def _elem_limits_breached(
    metrics: Mapping[str, Any], limits: Mapping[str, float]
) -> bool:
    req_abs = limits.get("max_elem_abs")
    req_rel = limits.get("max_elem_rel")
    if req_abs is None and req_rel is None:
        return False
    elem_ok = metrics.get("elem_ok", metrics.get("elem_limit_ok"))
    if elem_ok is not True:
        return True
    comp_abs = metrics.get("elem_abs_limit")
    if req_abs is not None and comp_abs is not None and comp_abs > req_abs:
        return True
    comp_rel = metrics.get("elem_rel_limit")
    return req_rel is not None and comp_rel is not None and comp_rel > req_rel


def _abs_limits_breached(
    metrics: Mapping[str, Any], limits: Mapping[str, float]
) -> bool:
    if "max_abs" in limits:
        max_abs = metrics.get("max_abs")
        if max_abs is None or max_abs > limits["max_abs"]:
            return True
    return _elem_limits_breached(metrics, limits)


def _float_limits_breached(
    metrics: Mapping[str, Any], limits: Mapping[str, float]
) -> bool:
    cosine, rel_err = metrics.get("cosine"), metrics.get("rel_err")
    if cosine is None or rel_err is None:
        return True
    if cosine < limits["min_cosine"] or rel_err > limits["max_rel_err"]:
        return True
    return _row_limits_breached(metrics, limits) or _abs_limits_breached(
        metrics, limits
    )


def _metadata_breached(metrics: Mapping[str, Any]) -> bool:
    return (
        metrics["structure"] == "mismatch"
        or bool(metrics.get("nonfinite"))
        or metrics["text_match"] is False
        or metrics.get("exact_match") is False
        or metrics.get("elem_ok") is False
    )


def _argmax_breached(
    metrics: Mapping[str, Any],
    limits: Mapping[str, float],
    check_argmax: bool,
    require_ranking: bool,
) -> bool:
    required = (
        check_argmax
        or require_ranking
        or bool(limits.get("check_argmax"))
        or bool(limits.get("require_ranking"))
        or bool(metrics.get("require_argmax"))
        or bool(metrics.get("require_ranking"))
    )
    return required and metrics.get("argmax_match") is not True


def verdict(
    metrics: Mapping[str, Any],
    limits: Mapping[str, float],
    *,
    check_argmax: bool = False,
    require_ranking: bool = False,
) -> str:
    """Classify compared metrics as ``ok``, ``breach`` or ``incomparable``."""
    if metrics["structure"] == "incomparable":
        return "incomparable"
    if _metadata_breached(metrics) or _argmax_breached(
        metrics, limits, check_argmax, require_ranking
    ):
        return "breach"
    if metrics["leaves"] and _float_limits_breached(metrics, limits):
        return "breach"
    return "ok"


def _streaming(value: Any) -> bool:
    return isinstance(value, Iterator) or hasattr(value, "__anext__")


def _cuda_rng_devices(torch: Any) -> list[int]:
    cuda = getattr(torch, "cuda", None)
    if cuda is not None and cuda.is_available() and cuda.is_initialized():
        return list(range(cuda.device_count()))
    return []


def _mps_rng(torch: Any) -> tuple[Any, Any]:
    mps = getattr(torch, "mps", None)
    backend = getattr(getattr(torch, "backends", None), "mps", None)
    if (
        mps is not None
        and callable(getattr(mps, "get_rng_state", None))
        and backend is not None
        and backend.is_available()
    ):
        return mps, mps.get_rng_state()
    return None, None


@contextmanager
def _preserved_rng() -> Iterator[None]:
    # The shadow call must not shift the caller's random stream.
    torch = sys.modules.get("torch")
    fork = getattr(getattr(torch, "random", None), "fork_rng", None)
    if fork is None:
        yield
        return
    devices = _cuda_rng_devices(torch)
    mps, saved = _mps_rng(torch)
    try:
        with fork(devices=devices):
            yield
    finally:
        # fork_rng covers CPU and CUDA only; MPS keeps its own generator.
        if mps is not None and saved is not None:
            mps.set_rng_state(saved)


class FirstCalls:
    """Compare the engine with the original on a GPU where nobody has done it yet.

    For engines whose result depends on what a library picks for the card. The first
    call is compared, and later each one that is longer than all before it, because
    the choice can depend on the size. After a miss ``failed`` says why the engine
    must stay off.
    """

    def __init__(self, limits: Mapping[str, float]) -> None:
        self.limits = limits
        self.failed: str | None = None
        self._longest = 0.0

    def wanted(self, size: float) -> bool:
        return self.failed is None and size > self._longest

    def run(
        self, size: float, engine: Callable[[], Any], original: Callable[[], Any]
    ) -> Any:
        """Return the answer of the original, and remember if the engine missed it.

        An error of the engine ends the call, so the original does not run. Then ``failed``
        is set. After an error of the original it is not.
        """
        try:
            with _preserved_rng():
                got = engine()
        except Exception as error:
            self.failed = f"the engine failed on this GPU: {error}"
            raise
        expected = original()
        metrics = compare(got, expected)
        if verdict(metrics, self.limits) == "ok":
            self._longest = size
        else:
            self.failed = (
                "the first comparison on this GPU missed the limits, with relative "
                f"error {metrics['rel_err']} and cosine {metrics['cosine']}"
            )
        return expected


def _redacted_error(exc: BaseException) -> dict[str, Any]:
    name = type(exc).__name__
    code = f"SHADOW_{name.upper()}"
    errno = getattr(exc, "errno", None)
    if isinstance(errno, int) and not isinstance(errno, bool):
        return {
            "verdict": "error",
            "error": f"{name}[errno={errno}] (redacted)",
            "error_code": code,
            "errno": errno,
        }
    return {
        "verdict": "error",
        "error": f"{name} (redacted)",
        "error_code": code,
    }


def _round(value: Any) -> Any:
    if isinstance(value, float) and math.isfinite(value):
        return float(f"{value:.9g}")
    if isinstance(value, float):
        return str(value)
    return value


class Shadow:
    """Count verified calls per engine and run each shadow comparison.

    Parameters
    ----------
    budget : Callable[[], int]
        Returns the per-engine number of calls to verify (0 = off).
    stream : TextIO or None, optional
        Where report lines go; None means the current ``sys.stderr``.
    strict : Callable[[], bool], optional
        Returns whether a breach or a failed shadow raises (``TINYFUSED_VERIFY_STRICT``).
    """

    def __init__(
        self,
        budget: Callable[[], int] = verify_budget,
        stream: TextIO | None = None,
        strict: Callable[[], bool] = verify_strict,
    ) -> None:
        self._budget = budget
        self._stream = stream
        self._strict = strict
        self._used: dict[str, int] = {}
        self._lock = threading.Lock()

    def enabled(self) -> bool:
        """Return whether verification is on for this process right now. It is off for a value that is not valid."""
        try:
            return self._budget() > 0
        except ValueError:
            return False

    def _claim(self, engine: str) -> int | None:
        try:
            limit = self._budget()
        except ValueError:  # as in enabled(), for a value set while the engine ran
            return None
        with self._lock:
            used = self._used.get(engine, 0)
            if used >= limit:
                return None
            self._used[engine] = used + 1
            return used + 1

    def _emit(self, record: dict[str, Any]) -> None:
        tag = f"{PREFIX} WARNING:" if record["verdict"] == "breach" else f"{PREFIX}:"
        line = f"{tag} {json.dumps({k: _round(v) for k, v in record.items()}, sort_keys=False)}\n"
        stream = self._stream if self._stream is not None else sys.stderr
        try:
            stream.write(line)
            stream.flush()
        except (OSError, ValueError):
            pass

    def run(
        self,
        engine: str,
        native: Callable[[], Any],
        original: Callable[[], Any],
        went_native: Callable[[], bool],
        precision: Callable[[], str | None] | None = None,
    ) -> Any:
        """Run ``native``; if it was accelerated and budget remains, shadow it.

        ``precision`` returns the weight precision the native call ran with,
        which picks the threshold; None defers to ``TINYFUSED_QUANT``.

        Returns
        -------
        Any
            Exactly the object ``native()`` returned.

        Raises
        ------
        TinyfusedError
            Only with ``TINYFUSED_VERIFY_STRICT=1``, after the line is written,
            when the verdict is ``breach`` or ``error``.
        """
        start = time.perf_counter()
        result = native()
        native_ms = (time.perf_counter() - start) * 1e3
        if not went_native():
            return result
        call = self._claim(engine)
        if call is None:
            return result
        record: dict[str, Any] = {
            "engine": engine,
            "call": call,
            "native_ms": native_ms,
        }
        if _streaming(result):
            record.update(verdict="skipped", reason="streaming output is not replayed")
            self._emit(record)
            return result
        ran = precision() if precision is not None else None
        if ran is not None:
            record["precision"] = ran
        limits = threshold(precision=ran)
        try:
            with _preserved_rng():
                start = time.perf_counter()
                reference = original()
                original_ms = (time.perf_counter() - start) * 1e3
            metrics = compare(result, reference)
        except Exception as exc:  # noqa: BLE001 - record SDK failures without leaking payloads
            record.update(_redacted_error(exc))
            self._emit(record)
            self._enforce(record)
            return result
        record["original_ms"] = original_ms
        record["speedup"] = original_ms / native_ms if native_ms > 0 else None
        record.update(metrics)
        record["verdict"] = verdict(metrics, limits)
        record["threshold"] = dict(limits)
        self._emit(record)
        self._enforce(record)
        return result

    def _enforce(self, record: Mapping[str, Any]) -> None:
        """Raise for a breach or an unverifiable call when strict mode is on."""
        if record["verdict"] not in ("breach", "error") or not self._strict():
            return
        from ._models import TinyfusedError

        engine, call = record["engine"], record["call"]
        if record["verdict"] == "breach":
            detail = (
                f"breached its parity threshold (cosine {record.get('cosine')}, "
                f"rel_err {record.get('rel_err')}, exact_match {record.get('exact_match')}, "
                f"text_match {record.get('text_match')})"
            )
        else:
            detail = f"could not be verified ({record.get('error')})"
        raise TinyfusedError(
            f"TINYFUSED_VERIFY_STRICT: {engine} call {call} {detail}; "
            "the native result was not returned"
        )


SHADOW = Shadow()
"""Process-wide verifier the routed drop-ins share."""

__all__ = [
    "PREFIX",
    "SHADOW",
    "THRESHOLDS",
    "Shadow",
    "compare",
    "threshold",
    "verdict",
    "verify_budget",
    "verify_strict",
]
