# SPDX-License-Identifier: MIT
"""Dispatch accounting and fallback warnings."""

import os
import warnings
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock, RLock
from types import MappingProxyType
from weakref import WeakSet

from ._models import Reason, TinyfusedFallbackWarning, _Record


class DispatchCall(_Record):
    """Identify the backend selected for a single call.

    Parameters
    ----------
    block : str
        Canonical block ID.
    backend : str
        Selected backend name, or ``original`` for fallback.

    Examples
    --------
    >>> DispatchCall('example', 'cpu').backend
    'cpu'
    """

    __slots__ = _fields = ("block", "backend")
    __match_args__ = _fields
    block: str
    backend: str

    def __init__(self, block: str, backend: str) -> None:
        object.__setattr__(self, "block", block)
        object.__setattr__(self, "backend", backend)


class Invocation:
    """Read dispatch telemetry for one invocation.

    Parameters
    ----------
    invocation_id : str
        Identifier for the measured invocation.

    Examples
    --------
    >>> with invocation('request-1') as scope:
    ...     CallCounters('example').record('cpu')
    >>> scope.id, scope.calls[0].block, scope.dispatch['cpu']
    ('request-1', 'example', 1)
    """

    def __init__(self, invocation_id: str) -> None:
        self._id = invocation_id
        self._calls: list[DispatchCall] = []
        self._closed = False
        self._lock = Lock()

    @property
    def id(self) -> str:
        """Return the ID you passed to ``invocation()``.

        Returns
        -------
        str
            Invocation identifier.

        Examples
        --------
        >>> with invocation('request-1') as scope:
        ...     print(scope.id)
        request-1
        """
        return self._id

    @property
    def calls(self) -> tuple[DispatchCall, ...]:
        """Return a snapshot of the calls in recording order.

        Returns
        -------
        tuple[DispatchCall, ...]
            Individual calls recorded in the invocation.

        Examples
        --------
        >>> with invocation('request-1') as scope:
        ...     CallCounters('example').record('original')
        >>> scope.calls[0].backend
        'original'
        """
        with self._lock:
            return tuple(self._calls)

    @property
    def dispatch(self) -> Mapping[str, int]:
        """Return invocation totals by backend, including fallback calls.

        Returns
        -------
        Mapping[str, int]
            Immutable snapshot that returns zero for an unseen backend.

        Examples
        --------
        >>> with invocation('request-1') as scope:
        ...     CallCounters('example').record('cpu')
        >>> scope.dispatch['cpu'], scope.dispatch['original']
        (1, 0)
        """
        return MappingProxyType(Counter(call.backend for call in self.calls))

    def _record(self, call: DispatchCall) -> None:
        with self._lock:
            if not self._closed:
                self._calls.append(call)

    def _close(self) -> None:
        with self._lock:
            self._closed = True


_active_invocation: ContextVar[Invocation | None] = ContextVar(
    "tinyfused_invocation", default=None
)


@contextmanager
def invocation(invocation_id: str) -> Iterator[Invocation]:
    """Record each routed call while you run an invocation in this context.

    Nested scopes record calls in the innermost active scope. Propagate the
    context explicitly with ``contextvars.copy_context()`` when using a worker
    thread, and wait for its work before leaving the scope.

    Parameters
    ----------
    invocation_id : str
        Identifier to associate with the measured invocation.

    Yields
    ------
    Invocation
        Read the individual calls and aggregate counts during or after the scope.

    Examples
    --------
    >>> counters = CallCounters('example')
    >>> with invocation('request-1') as scope:
    ...     counters.record('cpu')
    >>> dict(scope.dispatch)
    {'cpu': 1}
    """
    scope = Invocation(invocation_id)
    token = _active_invocation.set(scope)
    try:
        yield scope
    finally:
        scope._close()
        _active_invocation.reset(token)


class CallCounters:
    """Count a block's routed calls across threads.

    Parameters
    ----------
    block : str
        Canonical block ID.

    Examples
    --------
    >>> counters = CallCounters('example')
    >>> counters.record('cpu')
    >>> counters.snapshot()['cpu']
    1
    """

    def __init__(self, block: str) -> None:
        self._block = block
        self._calls: Counter[str] = Counter()
        self._lock = RLock()
        _COUNTERS.add(self)

    def record(self, backend: str) -> None:
        """Count a selection for the block and the active invocation.

        Parameters
        ----------
        backend : str
            Selected backend name, or ``original`` for fallback.

        Returns
        -------
        None

        Examples
        --------
        >>> counters = CallCounters('example')
        >>> counters.record('original')
        >>> counters.snapshot()['original']
        1
        """
        with self._lock:
            self._calls[backend] += 1
        scope = _active_invocation.get()
        if scope is not None:
            scope._record(DispatchCall(self._block, backend))

    def snapshot(self) -> Mapping[str, int]:
        """Return an immutable copy of the running counts.

        Returns
        -------
        Mapping[str, int]
            Counts by backend, with zero for unseen backends.

        Examples
        --------
        >>> counters = CallCounters('example')
        >>> previous = counters.snapshot()
        >>> counters.record('cpu')
        >>> previous['cpu']
        0
        """
        with self._lock:
            return MappingProxyType(self._calls.copy())


_COUNTERS: WeakSet[CallCounters] = WeakSet()
_warned: set[tuple[str, Reason]] = set()
_warning_lock = RLock()


def _before_fork() -> None:
    _warning_lock.acquire()


def _after_fork_parent() -> None:
    _warning_lock.release()


def _after_fork_child() -> None:
    global _warning_lock
    _warning_lock = RLock()
    for counter in list(_COUNTERS):
        counter._lock = RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_before_fork,
        after_in_parent=_after_fork_parent,
        after_in_child=_after_fork_child,
    )


def warn_fallback(block: str, reason: Reason, *, quiet: bool) -> None:
    """Emit one warning per block and fallback reason in the current process.

    A warning filter that promotes the advisory to an error still allows
    fallback to proceed.

    Parameters
    ----------
    block : str
        Canonical block ID.
    reason : Reason
        Reason the block falls back to the original implementation.
    quiet : bool
        Whether to suppress the warning and keep it eligible to emit later.

    Returns
    -------
    None

    Examples
    --------
    >>> warn_fallback('example', Reason.UNTESTED_VERSION, quiet=True)
    """
    if quiet:
        return

    key = block, reason
    with _warning_lock:
        if key in _warned:
            return
        _warned.add(key)

    try:
        warnings.warn(
            f"{block} is using the original ({reason})",
            TinyfusedFallbackWarning,
            stacklevel=2,
        )
    except TinyfusedFallbackWarning:
        pass
