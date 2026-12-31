# SPDX-License-Identifier: MIT
"""Snapshots and reason codes for Python blocks."""

from collections import Counter
from collections.abc import Mapping
from enum import Enum
from types import MappingProxyType
from typing import NoReturn


def _frozen(action: str, name: str) -> NoReturn:
    from dataclasses import FrozenInstanceError

    raise FrozenInstanceError(f"cannot {action} field {name!r}")


class _Record:
    # A frozen value record without importing dataclasses, which loads inspect.
    # Subclasses set __slots__ and _fields and assign fields with object.__setattr__.
    __slots__ = ()
    _fields: tuple[str, ...] = ()

    def _values(self) -> tuple[object, ...]:
        return tuple(getattr(self, name) for name in self._fields)

    def __setattr__(self, name: str, value: object) -> None:
        _frozen("assign to", name)

    def __delattr__(self, name: str) -> None:
        _frozen("delete", name)

    def __eq__(self, other: object) -> bool:
        if other.__class__ is not self.__class__ or not isinstance(other, _Record):
            return NotImplemented
        return self._values() == other._values()

    def __hash__(self) -> int:
        return hash(self._values())

    def __repr__(self) -> str:
        fields = ", ".join(f"{name}={getattr(self, name)!r}" for name in self._fields)
        return f"{type(self).__qualname__}({fields})"

    def __reduce__(self) -> tuple[type, tuple[object, ...]]:
        return type(self), self._values()


# The GPU of every block that runs on a model of GPU on which nobody has compared it
# with the original. It is here because importing this module costs nothing.
UNCOMPARED: dict[str, str] = {}


def distribution_version(distribution: str) -> str:
    """Read your block's version from installed distribution metadata.

    Parameters
    ----------
    distribution : str
        Distribution name from your project's metadata.

    Returns
    -------
    str
        Installed version, including any local build identifier. An uninstalled
        source checkout uses ``0.0.0``.

    Raises
    ------
    ValueError
        If the installed distribution lacks a nonempty ``Version`` field.

    Examples
    --------
    >>> distribution_version("tinyfused-example-source-only")
    '0.0.0'
    """
    from importlib import metadata

    try:
        package_metadata = metadata.metadata(distribution)
    except metadata.PackageNotFoundError:
        return "0.0.0"

    version = package_metadata["Version"] if "Version" in package_metadata else None
    if not isinstance(version, str) or not version.strip():
        raise ValueError(
            f"Installed distribution {distribution!r} has no Version metadata"
        )
    return version


class Reason(str, Enum):
    """Use a stable string to determine why a block selected its current path.

    Examples
    --------
    >>> str(Reason.UNTESTED_VERSION)
    'untested-version'
    >>> Reason('missing-capability') is Reason.MISSING_CAPABILITY
    True
    """

    OK = "ok"
    NOT_PATCHED = "not-patched"
    DISABLED = "disabled"
    UNTESTED_VERSION = "untested-version"
    UNSUPPORTED_PLATFORM = "unsupported-platform"
    MISSING_CAPABILITY = "missing-capability"
    UNSUPPORTED_ARGUMENTS = "unsupported-arguments"
    ORIGINAL_FASTER = "original-faster"
    NOT_ENOUGH_MEMORY = "not-enough-memory"
    OWNERSHIP_CONFLICT = "ownership-conflict"
    BACKEND_ERROR = "backend-error"

    __str__ = str.__str__


class Status(_Record):
    """Inspect an immutable snapshot of a block's eligibility and routed calls.

    Parameters
    ----------
    block : str
        Canonical block ID.
    version : str
        Block distribution version, including any local build identifier.
    original_version : str or None
        Detected version of the original distribution, if available.
    tested : bool
        Whether the detected version is among the versions the block accelerates.
    active : bool
        Whether any installed route is eligible to accelerate calls, including
        routes that survive an ownership conflict.
    backend : str or None
        Backend eligible to accelerate calls, if any.
    reason : Reason
        Reason for the reported state.
    calls : Mapping[str, int]
        Counts by backend, including ``original``. The snapshot copies this
        mapping and returns zero when you index it with an unseen backend.
    uncompared_card : str or None, optional
        Name of the GPU if the block runs on a model of GPU on which nobody has
        compared it with the original yet.

    Examples
    --------
    >>> status = Status('example', '0.0.0', '1.0', True, True, 'cpu', Reason.OK, {'cpu': 2})
    >>> status.calls['cpu'], status.calls['original']
    (2, 0)
    """

    __slots__ = _fields = (
        "block",
        "version",
        "original_version",
        "tested",
        "active",
        "backend",
        "reason",
        "calls",
        "uncompared_card",
    )
    __match_args__ = _fields
    block: str
    version: str
    original_version: str | None
    tested: bool
    active: bool
    backend: str | None
    reason: Reason
    calls: Mapping[str, int]
    uncompared_card: str | None

    def __init__(
        self,
        block: str,
        version: str,
        original_version: str | None,
        tested: bool,
        active: bool,
        backend: str | None,
        reason: Reason,
        calls: Mapping[str, int],
        uncompared_card: str | None = None,
    ) -> None:
        set_field = object.__setattr__
        set_field(self, "block", block)
        set_field(self, "version", version)
        set_field(self, "original_version", original_version)
        set_field(self, "tested", tested)
        set_field(self, "active", active)
        set_field(self, "backend", backend)
        set_field(self, "reason", reason)
        set_field(self, "calls", MappingProxyType(Counter(calls)))
        set_field(self, "uncompared_card", uncompared_card)


class PatchResult(_Record):
    """Inspect the outcome after you patch or unpatch a block.

    Parameters
    ----------
    applied : bool
        Whether the block's routing patch is in place after the operation.
    reason : Reason
        Reason for the reported outcome.

    Examples
    --------
    >>> result = PatchResult(False, Reason.NOT_PATCHED)
    >>> result.applied, result.reason.value
    (False, 'not-patched')
    """

    __slots__ = _fields = ("applied", "reason")
    __match_args__ = _fields
    applied: bool
    reason: Reason

    def __init__(self, applied: bool, reason: Reason) -> None:
        object.__setattr__(self, "applied", applied)
        object.__setattr__(self, "reason", reason)


class TinyfusedError(RuntimeError):
    """Catch an unexpected failure after the accelerated path starts.

    The accelerated exception is available as ``__cause__``.

    Parameters
    ----------
    message : str
        Description of the failed operation.

    Examples
    --------
    >>> try:
    ...     raise TinyfusedError('example: cpu backend failed')
    ... except TinyfusedError as error:
    ...     print(error)
    example: cpu backend failed
    """


class TinyfusedFallbackWarning(UserWarning):
    """Identify a warning when a guard selects the original implementation.

    Parameters
    ----------
    message : str
        Description of the block and the fallback reason.

    Examples
    --------
    >>> import warnings
    >>> with warnings.catch_warnings(record=True) as seen:
    ...     warnings.simplefilter('always', TinyfusedFallbackWarning)
    ...     warnings.warn('example: using the original', TinyfusedFallbackWarning)
    >>> len(seen)
    1
    """


class UnknownTargetError(KeyError):
    """Distinguish invalid suite targets from errors inside an installer."""
