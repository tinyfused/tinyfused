# SPDX-License-Identifier: MIT
"""Zero-copy ``.tfw`` weight packers runnable via ``python -m tinyfused_metal.packers.<name>``."""

from __future__ import annotations

import importlib.util as _importlib_util
import pathlib as _pathlib
import sys as _sys

if _importlib_util.find_spec("tinyfused_runtime") is None:
    _parents = _pathlib.Path(__file__).resolve().parents
    if len(_parents) > 5:
        _rt = _parents[5] / "runtime" / "src"
        if _rt.is_dir() and str(_rt) not in _sys.path:
            _sys.path.append(str(_rt))

from tinyfused_metal import ENGINES

__all__ = list(ENGINES)
