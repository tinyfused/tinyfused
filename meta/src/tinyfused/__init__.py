# SPDX-License-Identifier: MIT
"""Inspect installed tinyfused blocks and activate the native backend suite."""

from __future__ import annotations

from tinyfused_runtime import Status, parse_env

from ._blocks import _Block, _entry_points

TYPE_CHECKING = False
if TYPE_CHECKING:
    from ._categories import CATEGORIES
    from ._suites import SuiteStatus, install, uninstall
    from .doctor import doctor

__all__ = ["CATEGORIES", "SuiteStatus", "doctor", "install", "status", "uninstall"]

# The native suite front door and the doctor load on first use, so importing
# tinyfused stays cheap.
_LAZY = frozenset({"CATEGORIES", "SuiteStatus", "doctor", "install", "uninstall"})


def __getattr__(name: str) -> object:
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if name == "CATEGORIES":
        from ._categories import CATEGORIES as categories

        value: object = categories
    elif name == "doctor":
        from importlib import import_module

        # The submodule is callable: importing it rebinds the package attribute
        # to the module, so the attribute is the module either way.
        value = import_module(".doctor", __name__)
    else:
        from . import _suites

        value = getattr(_suites, name)
    globals()[name] = value
    return value


def status() -> dict[str, Status]:
    """Return the status of each installed block and active native suite engine.

    The operation loads block descriptors, inspects any already-loaded native
    suite passively without importing new suites or original libraries, and
    leaves patch state untouched.

    Returns
    -------
    dict[str, Status]
        Snapshots by canonical block or engine ID, in alphabetical order.

    Raises
    ------
    ValueError
        A tinyfused environment setting is invalid or two installed entry
        points register the same block ID.
    Exception
        An installed block fails to load or report its status. The block's
        exception propagates to the caller.

    Examples
    --------
    >>> from tinyfused import status
    >>> snapshots = status()
    >>> sorted(snapshots) == list(snapshots)
    True
    """
    parse_env()
    snapshots: dict[str, Status] = {}
    for entry in _entry_points():
        block: _Block = entry.load()
        snapshots[entry.name] = block.status()
    from ._suites import active_suite_status

    for name, snapshot in active_suite_status().items():
        snapshots.setdefault(name, snapshot)
    return dict(sorted(snapshots.items()))
