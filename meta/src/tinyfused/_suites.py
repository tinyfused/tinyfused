# SPDX-License-Identifier: MIT
"""Activate the native backend suite for this machine.

``tinyfused-metal`` serves Apple Silicon macOS and ``tinyfused-cuda`` serves
Linux on x86_64 or aarch64; every other host has no suite. The suite module is
imported when :func:`install` or :func:`uninstall` runs, including automatic
activation by ``tinyfused.auto``. Importing ``tinyfused`` alone is lazy.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple, Protocol, cast

from tinyfused_runtime import Status, _native_hooks, parse_env
from tinyfused_runtime._models import UnknownTargetError
from tinyfused_runtime._native_hooks import (
    TESTED,
    UPSTREAMS,
    upstream_scope,
    watched_upstreams,
)
from tinyfused_runtime._native_hooks import (
    distribution_version as _distribution_version,
)
from tinyfused_runtime._release_trial import newer
from tinyfused_runtime._native_intent import INTENTS, named_targets

from ._categories import CATEGORIES

OK = "ok"
DISABLED = "disabled: TINYFUSED_DISABLE"

# (sys.platform, machine names) -> distribution serving that host.
_SUITES = (
    ("darwin", frozenset({"arm64", "aarch64"}), "tinyfused-metal"),
    ("linux", frozenset({"x86_64", "amd64", "aarch64", "arm64"}), "tinyfused-cuda"),
)


class SuiteStatus(NamedTuple):
    """Result of :func:`install` or :func:`uninstall`.

    Parameters
    ----------
    suite : str or None
        Distribution serving this host, or None when no suite does.
    status : str
        ``ok`` when the suite ran; otherwise why it did not:
        ``unsupported: ...``, ``skipped: <suite> not installed``,
        ``disabled: TINYFUSED_DISABLE`` or ``failed: <error>``.
    engines : Mapping[str, str]
        The suite's status per engine, empty unless ``status`` is ``ok``.
    """

    suite: str | None
    status: str
    engines: Mapping[str, str]


class _Suite(Protocol):
    def install(
        self, targets: str | Sequence[str] | None = None, **options: Any
    ) -> dict[str, str]: ...

    def uninstall(
        self, targets: str | Sequence[str] | None = None
    ) -> dict[str, str]: ...


def _host() -> tuple[str, str]:
    return sys.platform, os.uname().machine.lower() if hasattr(os, "uname") else ""


def _present(module: str) -> bool:
    if module in sys.modules:
        return sys.modules[module] is not None
    return importlib.util.find_spec(module) is not None


def _suite_for_host() -> str | None:
    system, machine = _host()
    for name, machines, suite in _SUITES:
        if system == name and machine in machines:
            return suite
    return None


def _run(action: str, targets: str | Sequence[str] | None, options: Any) -> SuiteStatus:
    suite = _suite_for_host()
    if suite is None:
        system, machine = _host()
        return SuiteStatus(
            None, f"unsupported: no native suite for {system} {machine}", {}
        )
    module = suite.replace("-", "_")
    try:
        if not _present(module):
            return SuiteStatus(suite, f"skipped: {suite} not installed", {})
        backend = cast(_Suite, importlib.import_module(module))
        if action == "install":
            engines = backend.install(targets, **options)
        else:
            engines = backend.uninstall(targets)
    except UnknownTargetError:
        raise  # an unknown engine name is the caller's error
    except Exception as error:
        return SuiteStatus(suite, f"failed: {type(error).__name__}: {error}", {})
    return SuiteStatus(suite, OK, dict(engines))


def _activate(
    module: str,
    upstream: str,
    engines: list[str],
    generation: int,
    export: tuple[str, str] | None = None,
) -> bool:
    if export is None and parse_env().disable_all:
        return False
    if not _present(module):
        return False
    backend = importlib.import_module(module)
    if activate := getattr(backend, "_install_after_import", None):
        args = (upstream, engines, generation)
        return (activate(*args) if export is None else activate(*args, export)) is True
    return False


def _tested_scope(scope: str) -> bool:
    if scope in getattr(_native_hooks, "CHECKED_BY_CONTENT", ()):
        return True
    distribution, versions = TESTED[scope]
    found = _distribution_version(distribution)
    return found in versions or newer(distribution, found, versions)


def tested_watch(name: str) -> bool:
    """Check a watched import's version without importing a native suite."""
    return any(
        _tested_scope(scope)
        for scope in TESTED
        if name == scope or name.startswith(scope + ".")
    )


def _watch(
    module: str, name: str, engines: list[str]
) -> Callable[[int, tuple[str, str] | None], bool]:
    """Group hooks on a shared loader by their SDK version pins."""
    groups: dict[str, list[str]] = {}
    for engine in engines:
        groups.setdefault(upstream_scope(name, engine), []).append(engine)

    def activate(generation: int, export: tuple[str, str] | None = None) -> bool:
        # A pending hook needs a retry but must not starve the other groups.
        results = [
            _activate(module, scope, group, generation, export)
            for scope, group in groups.items()
            if _tested_scope(scope)
        ]
        return bool(results) and all(results)

    return activate


def upstream_callbacks() -> dict[str, Callable[[int, tuple[str, str] | None], bool]]:
    """Build native import watches without loading a backend or its originals."""
    suite = _suite_for_host()
    if suite is None:
        return {}
    module = suite.replace("-", "_")
    if not _present(module):
        return {}
    return {
        name: _watch(module, name, engines)
        for name, engines in watched_upstreams(suite.removeprefix("tinyfused-")).items()
    }


def _remember_disabled_install(
    suite: str, targets: str | Sequence[str] | None, options: Mapping[str, Any]
) -> None:
    if targets is None:
        selected = tuple(UPSTREAMS)
    else:
        selected = tuple(
            name
            for item in named_targets(targets)
            for name in CATEGORIES.get(item, (item,))
            if name in UPSTREAMS
        )
    INTENTS[suite].enable(selected, options, named_targets(targets))


def install(targets: str | Sequence[str] | None = None, **options: Any) -> SuiteStatus:
    """Install the native suite's drop-in hooks for this machine, failing closed.

    Each hook patches its original library only when that library is
    installed; the suite reports every engine's outcome. A missing or broken
    suite, an unsupported host, or ``TINYFUSED_DISABLE=1`` leaves every
    original untouched and is reported, never raised. Per-engine IDs in
    ``TINYFUSED_DISABLE`` are honoured by the suite.

    On Metal, ``zonos3`` is installed only if ``targets`` names it, because it
    missed its registered limits on 3 of 10 clips. A call without targets and
    the categories skip it and say so in the status. The name counts until
    :func:`uninstall`.

    Parameters
    ----------
    targets : str or Sequence[str] or None, optional
        Engine names or category aliases, or None for every engine of the suite.
    **options
        Hook options; each hook receives only the ones it accepts.

    Returns
    -------
    SuiteStatus
        The suite, its overall status and the status of each engine.

    Raises
    ------
    KeyError
        A target is neither a suite engine nor a category alias.
    ValueError
        A tinyfused environment variable has an invalid value.

    Examples
    --------
    >>> import tinyfused
    >>> result = tinyfused.install()
    >>> result.status.split(":")[0] in {"ok", "unsupported", "skipped", "disabled", "failed"}
    True
    """
    if parse_env().disable_all:
        suite = _suite_for_host()
        if suite is not None:
            _remember_disabled_install(suite, targets, options)
        return SuiteStatus(suite, DISABLED, {})
    return _run("install", targets, options)


def active_suite_status() -> dict[str, Status]:
    """Return live status snapshots from an already-loaded host suite without importing it."""
    suite = _suite_for_host()
    if suite is None:
        return {}
    module_name = suite.replace("-", "_")
    backend = sys.modules.get(module_name)
    if backend is None:
        return {}
    status_fn = getattr(backend, "status", None)
    if not callable(status_fn):
        return {}
    return dict(cast("Mapping[str, Status]", status_fn()))


def _uninstall_auto() -> None:
    auto = sys.modules.get("tinyfused.auto")
    if auto is not None:
        uninstall_fn = getattr(auto, "_uninstall", None)
        if callable(uninstall_fn):
            uninstall_fn()


def uninstall(targets: str | Sequence[str] | None = None) -> SuiteStatus:
    """Revert the hooks :func:`install` applied; idempotent and never raises for a missing suite.

    Parameters
    ----------
    targets : str or Sequence[str] or None, optional
        Engine names or category aliases, or None for every engine of the suite.

    Returns
    -------
    SuiteStatus
        The suite, its overall status and the status of each engine.

    Raises
    ------
    KeyError
        A target is neither a suite engine nor a category alias.

    Examples
    --------
    >>> import tinyfused
    >>> tinyfused.uninstall() == tinyfused.uninstall()
    True
    """
    if targets is None:
        _uninstall_auto()
    return _run("uninstall", targets, {})
