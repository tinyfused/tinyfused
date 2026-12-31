# SPDX-License-Identifier: MIT
"""Recognize the exact SDK functions an accelerated call stands in for."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from types import FunctionType
from typing import Any

from .. import _dropin


@cache
def _digest(path: str) -> str:
    return _dropin.content_digest(Path(path))


def pinned(sources: Mapping[str, str]) -> bool:
    """Whether every imported module still has its recorded source digest."""
    return all(
        _digest(sys.modules[name].__file__ or "") == digest
        for name, digest in sources.items()
    )


def defined_in(module: Any, fn: Any, name: str) -> bool:
    """Whether ``fn`` is the function that ``module``'s own file calls ``name``."""
    return (
        type(fn) is FunctionType
        and fn.__globals__ is vars(module)
        and fn.__code__.co_filename == module.__file__
        and fn.__qualname__ == name
    )


def methods_defined_in(module: Any, names: tuple[str, ...]) -> bool:
    """Check functions and ``Class.method`` names against the module's file."""
    return all(defined_in(module, _live(module, name), name) for name in names)


def _live(module: Any, name: str) -> Any:
    owner, _, attribute = name.rpartition(".")
    return vars(getattr(module, owner) if owner else module).get(attribute)
