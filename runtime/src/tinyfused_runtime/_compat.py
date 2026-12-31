# SPDX-License-Identifier: MIT
"""Upstream version matrix: the versions tinyfused is tested against, and where an install stands.

The gated upstream libraries take their tested versions from ``TESTED`` in
``_native_hooks`` (the table the drop-ins enforce: an untested version routes
every call to the original). Frameworks the drop-ins do not gate on, such as
``torch``, are declared in ``FRAMEWORKS`` and reported as advisory.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from ._native_hooks import (
    backend_hooks,
    explicit_only,
    tested_modules,
    tested_releases,
)
from ._release_trial import newer

FRAMEWORKS: Mapping[str, tuple[str, ...]] = {
    # Measured: Apple M3 Pro (Metal) and RTX 3090 (CUDA 12.6) soak and GPU suites.
    "torch": ("2.14.1", "2.15.0"),
}
"""Framework versions the suites ran on; not enforced by any drop-in."""

TRACKED = (
    "transformers",
    "sentence-transformers",
    "torch",
    "faster-whisper",
    "rembg",
    "chronos-forecasting",
)
"""Distributions the doctor always reports, installed or not."""


def _key(version: str) -> tuple[int, ...]:
    release = version.split("+", 1)[0]
    return tuple(int(part) for part in re.findall(r"\d+", release))


def _tested(backend: str | None) -> dict[str, tuple[str, ...]]:
    return {**tested_releases(tested_modules(backend)), **FRAMEWORKS}


def version_matrix(backend: str | None = None) -> dict[str, dict[str, Any]]:
    """Return ``oldest``, ``stable``, ``latest`` and every ``tested`` version per distribution.

    ``stable`` is the version the evidence soak runs on: the newest tested one.
    ``backend`` (``metal`` or ``cuda``) leaves out what only the other one serves.

    Examples
    --------
    >>> version_matrix()["transformers"]["oldest"]
    '4.49.0'
    """
    matrix = {}
    for distribution, versions in _tested(backend).items():
        ordered = sorted(versions, key=_key)
        matrix[distribution] = {
            "oldest": ordered[0],
            "stable": ordered[-1],
            "latest": ordered[-1],
            "tested": list(versions),
            "gated": distribution not in FRAMEWORKS,
        }
    return matrix


def _status(installed: str | None, row: Mapping[str, Any]) -> str:
    if installed is None:
        return "not-installed"
    key = _key(installed)
    if installed in row["tested"]:
        return "tested"
    if not row["gated"] and any(_key(version) == key for version in row["tested"]):
        return "tested"
    if key < _key(row["oldest"]):
        return "older-than-oldest"
    if key > _key(row["latest"]):
        return "newer-than-latest"
    return "untested"


def compatibility(
    installed: Mapping[str, str | None], backend: str | None = None
) -> list[dict[str, Any]]:
    """Place each tracked (or installed and tested) distribution in the version matrix.

    Parameters
    ----------
    installed : Mapping[str, str or None]
        Installed version per distribution name; None or missing = not installed.
    backend : str or None
        ``metal`` or ``cuda``, or None for the versions of both.

    Returns
    -------
    list[dict[str, Any]]
        One row per distribution: ``distribution``, ``installed``, ``oldest``,
        ``stable``, ``latest``, ``status`` (``tested``, ``untested``,
        ``explicit-only``, ``older-than-oldest``, ``newer-than-latest`` or ``not-installed``) and
        a ``message`` saying what the status means for routing.
    """
    matrix = version_matrix(backend)
    names = [
        *TRACKED,
        *(name for name in matrix if name not in TRACKED and installed.get(name)),
    ]
    hooked = backend_hooks(backend)
    rows = []
    for name in names:
        row = matrix[name]
        version = installed.get(name)
        status = _status(version, row)
        if explicit_only(name, version, hooked):
            status = "explicit-only"
            message = f"calls use the original {name} {version} unless an install names the engine"
        elif status in ("tested", "not-installed"):
            message = ""
        elif row["gated"] and newer(name, version, row["tested"]):
            message = f"not one of the tested releases ({', '.join(row['tested'])}): the first calls are compared with the original {name}"
        elif row["gated"]:
            message = f"calls use the original {name} (tinyfused is tested on {', '.join(row['tested'])})"
        else:
            message = f"advisory: suites ran on {name} {', '.join(row['tested'])}"
        rows.append(
            {
                "distribution": name,
                "installed": version,
                "oldest": row["oldest"],
                "stable": row["stable"],
                "latest": row["latest"],
                "status": status,
                "message": message,
            }
        )
    return rows
