# SPDX-License-Identifier: MIT
"""Activation requests shared by the meta installer and its native backend."""

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from threading import RLock, local
from time import monotonic_ns
from typing import Any


@dataclass(frozen=True)
class NativeIntent:
    """Keep the latest options and the cutoff for import events."""

    options: Mapping[str, Any] = field(default_factory=dict)
    enabled: bool = True
    generation: int = 0
    # Whether the user asked for this engine by name since the last uninstall.
    named: bool = False


def named_targets(targets: str | Iterable[str] | None) -> tuple[str, ...]:
    """Return the engine names and categories exactly as the user gave them."""
    if targets is None:
        return ()
    return (targets,) if isinstance(targets, str) else tuple(targets)


class NativeIntents:
    """Record activation intent without importing a backend."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._requests: dict[str, NativeIntent] = {}
        self._installed: set[str] = set()

    def get(self, engine: str) -> NativeIntent:
        """Return the requested state, defaulting to automatic activation."""
        with self._lock:
            return self._requests.get(engine, _DEFAULT)

    def for_import(self, engine: str, generation: int) -> NativeIntent | None:
        """Take the request only if this import still owns automatic activation."""
        current = self.get(engine)
        return current if current.enabled and generation > current.generation else None

    def enable(
        self,
        engines: Iterable[str],
        options: Mapping[str, Any],
        named: tuple[str, ...] = (),
    ) -> dict[str, NativeIntent]:
        """Record explicit options, keeping any previous cancellation cutoff.

        ``named`` holds what the user wrote, so an engine that only a category
        or a bare install selected is not in it.
        """
        requests = {}
        with self.lock():
            for name in engines:
                previous = self._requests.get(name, _DEFAULT)
                current = previous
                by_name = previous.named or name in named
                if (
                    not previous.enabled
                    or by_name != previous.named
                    or previous.options.keys() != options.keys()
                    or any(
                        previous.options[key] is not value
                        for key, value in options.items()
                    )
                ):
                    current = replace(
                        previous, options=dict(options), enabled=True, named=by_name
                    )
                    self.retain(previous)
                    self._requests[name] = current
                requests[name] = current
        return requests

    def disable(self, engines: Iterable[str]) -> None:
        """Cancel activation requests made before this uninstall."""
        with self.lock():
            generation = monotonic_ns()
            for name in engines:
                self.retain(self._requests.get(name, _DEFAULT))
                self._requests[name] = NativeIntent(
                    enabled=False, generation=generation
                )

    def installed(self, engine: str) -> bool:
        """Return whether the engine has committed hooks."""
        with self._lock:
            return engine in self._installed

    def mark_installed(self, engine: str, installed: bool) -> None:
        """Record a successful patch or restore while holding the intent lock."""
        with self._lock:
            if installed:
                self._installed.add(engine)
            else:
                self._installed.discard(engine)

    @contextmanager
    def commit(self, engine: str, expected: NativeIntent) -> Iterator[bool]:
        """Serialize a patch transaction against changes to its request."""
        with self.lock():
            current = self._requests.get(engine, _DEFAULT)
            yield current is expected and current.enabled

    def retain(self, value: object) -> None:
        """Defer finalization while the calling thread owns an intent transaction."""
        retained = getattr(_LOCKED, "displaced", None)
        if retained is not None:
            retained.append(value)

    @contextmanager
    def lock(self) -> Iterator[None]:
        """Serialize cancellation and restore as one transaction."""
        retained = getattr(_LOCKED, "displaced", None)
        if retained is not None:
            with self._lock:
                yield
            return
        displaced: list[object] = []
        _LOCKED.displaced = displaced
        try:
            with self._lock:
                yield
        finally:
            del _LOCKED.displaced
            # Releasing user options can run finalizers that reenter install.
            displaced.clear()


_LOCKED = local()
_DEFAULT = NativeIntent()
ACTIVATING = ContextVar("tinyfused_activating_native", default=False)
INTENTS = {"tinyfused-metal": NativeIntents(), "tinyfused-cuda": NativeIntents()}
