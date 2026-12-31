# SPDX-License-Identifier: MIT
"""Thread safety and use-after-close protection for native engine handles.

ctypes releases the GIL during a foreign call, so two threads can be inside
one native engine at once, and every engine keeps per-handle scratch state.
A class that owns a raw handle inherits :class:`NativeCalls`, marks each
method that passes the handle to C with :func:`native_call`, and marks
``close`` with :func:`native_close`. Calls on one handle are then serialized
(one writer), and a call after ``close()`` raises ``RuntimeError`` instead of
passing NULL to C. For parallelism, create one handle per thread.
"""

from __future__ import annotations

import functools
import threading
from collections.abc import Callable
from typing import Any, TypeVar

F = TypeVar("F", bound=Callable[..., Any])


class NativeCalls:
    """Mixin for classes that own a raw native handle.

    Set ``_handle_attr`` to the attribute holding the handle when it is not
    ``_handle``. A helper object that borrows another object's handle (a SAM
    predictor borrows its model's) overrides :meth:`_native_owner`.
    """

    _handle_attr = "_handle"
    _call_lock: threading.RLock

    def _native_owner(self) -> Any:
        """Return the object whose handle and lock guard this object's calls."""
        return self

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:  # noqa: ARG004 - signature mirrors __init__
        obj = super().__new__(cls)
        obj._call_lock = threading.RLock()
        return obj


def native_call(method: F) -> F:
    """Serialize ``method`` on its handle and refuse it after ``close()``."""

    @functools.wraps(method)
    def guarded(self: Any, *args: Any, **kwargs: Any) -> Any:
        owner = self._native_owner()
        with owner._call_lock:
            if not getattr(owner, owner._handle_attr, None):
                raise RuntimeError(f"{type(owner).__name__} is closed")
            return method(self, *args, **kwargs)

    return guarded  # type: ignore[return-value]


def native_close(method: F) -> F:
    """Run ``close`` under the handle lock, so it never races an in-flight call."""

    @functools.wraps(method)
    def guarded(self: Any, *args: Any, **kwargs: Any) -> Any:
        lock = getattr(self, "_call_lock", None)
        if lock is None:  # __init__ failed before the object was fully built
            return method(self, *args, **kwargs)
        with lock:
            return method(self, *args, **kwargs)

    return guarded  # type: ignore[return-value]
