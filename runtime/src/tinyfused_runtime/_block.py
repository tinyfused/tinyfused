# SPDX-License-Identifier: MIT
"""Guard decisions shared by a block's patch, status, and call routes."""

from __future__ import annotations

import sys
from collections.abc import Callable, Collection
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

from . import _patch
from ._env import Config, _routed_config, parse_env, size_limits
from ._models import UNCOMPARED, PatchResult, Reason, Status, TinyfusedError
from ._patch import PatchTarget, _InstalledPatch, _PatchEntry, _ReleaseCoordinator
from ._telemetry import CallCounters, warn_fallback

if TYPE_CHECKING:
    from typing_extensions import Self

_FAIL_CLOSED_CONFIG = Config(disable_all=True, disabled_blocks=frozenset(), quiet=False)


class _InstallObserver:
    """Observe Block installations created by the current context atomically."""

    __slots__ = ("_token", "created", "seen_block")

    def __init__(self) -> None:
        self.seen_block = False
        self.created: list[tuple[Block, _InstalledPatch]] = []
        self._token: Any = None

    def __enter__(self) -> Self:
        self._token = _INSTALL_OBSERVER.set(self)
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._token is not None:
            _INSTALL_OBSERVER.reset(self._token)
            self._token = None


class _ExpectedUnpatch:
    """Scope Block.unpatch() to specific owned _InstalledPatch generations."""

    __slots__ = ("_expected", "_token")

    def __init__(self, expected: dict[int, _InstalledPatch]) -> None:
        self._expected = expected
        self._token: Any = None

    def __enter__(self) -> None:
        self._token = _EXPECTED_UNPATCH.set(self._expected)

    def __exit__(self, *_exc: object) -> None:
        if self._token is not None:
            _EXPECTED_UNPATCH.reset(self._token)
            self._token = None


_INSTALL_OBSERVER: ContextVar[_InstallObserver | None] = ContextVar(
    "_tinyfused_install_observer", default=None
)
_EXPECTED_UNPATCH: ContextVar[dict[int, _InstalledPatch] | None] = ContextVar(
    "_tinyfused_expected_unpatch", default=None
)


def _notify_block_patch(block: Block, patch: _InstalledPatch | None) -> None:
    observer = _INSTALL_OBSERVER.get()
    if observer is None:
        return
    observer.seen_block = True
    if patch is not None:
        observer.created.append((block, patch))


def _expected_unpatch_for(block: Block) -> _InstalledPatch | None:
    expected = _EXPECTED_UNPATCH.get()
    return None if expected is None else expected.get(id(block))


class Block:
    """Manage a block's in-place patch, dispatch guards, and counters.

    Parameters
    ----------
    block : str
        Canonical block ID, matching the entry-point name and disable selector.
    version : str
        Block version from ``distribution_version``.
    tested : Collection[str]
        Exact original versions approved for acceleration.
    original_version : callable
        Return the original version or ``None`` without importing the original.
    backend : str
        Accelerated backend ID. The ID ``original`` is reserved for fallback.
    platform : callable or None, optional
        Return whether the current platform is eligible.
    capability : callable or None, optional
        Return whether the accelerated backend is available. You can load an
        optional dependency here and return ``False`` when it is unavailable.
    free_threaded : bool, optional
        Whether the accelerated backend supports running with the GIL
        disabled. Matches ``free_threaded`` in ``block.toml``. When ``False``,
        a free-threaded interpreter running without the GIL selects the
        original with ``UNSUPPORTED_PLATFORM``.

    Raises
    ------
    ValueError
        If the accelerated backend ID is empty or reserved.

    Examples
    --------
    >>> block = Block("example", "0.0.0", tested={"1.0"},
    ...               original_version=lambda: "1.0", backend="cpu")
    >>> block.status().active
    False
    """

    def __init__(
        self,
        block: str,
        version: str,
        *,
        tested: Collection[str],
        original_version: Callable[[], str | None],
        backend: str,
        platform: Callable[[], bool] | None = None,
        capability: Callable[[], bool] | None = None,
        free_threaded: bool = False,
        release: Callable[[], object] | None = None,
    ) -> None:
        if not backend or backend == "original":
            raise ValueError("Choose a nonempty backend ID other than 'original'.")
        self._id = block
        self._version = version
        self._tested = frozenset(tested)
        self._original_version = original_version
        self._backend = backend
        self._platform = platform
        self._capability = capability
        self._free_threaded = free_threaded
        self._release = release
        self._coordinator = _ReleaseCoordinator(release)
        self._counters = CallCounters(block)
        self._patch: _InstalledPatch | None = None
        self._last_reason = Reason.NOT_PATCHED

    def patch(self, *targets: PatchTarget) -> PatchResult:
        """Install the routing patch for all targets in one operation.

        Parameters
        ----------
        *targets : PatchTarget
            One target per original function. Reuse these objects when you
            call ``patch`` again after ``unpatch``.

        Returns
        -------
        PatchResult
            Whether routing is installed and the reason for its current state.
            A closed guard keeps routing installed and selects the original.

        Raises
        ------
        ValueError
            If targets are empty on first install, a function occurs twice,
            the targets of an active install change, or configuration is invalid.

        Examples
        --------
        >>> from types import ModuleType
        >>> original = ModuleType("original")
        >>> original.read = lambda n: n + 1
        >>> block = Block("example", "0.0.0", tested={"1.0"},
        ...               original_version=lambda: "1.0", backend="cpu")
        >>> block.patch(PatchTarget(original, "read", lambda n: n + 1)).applied
        True
        >>> block.unpatch().applied
        False
        """
        reason = self._eligible(parse_env())
        target_keys = _patch._target_keys(targets)
        while True:
            if not self._coordinator.begin_install(target_keys):
                return PatchResult(False, Reason.OWNERSHIP_CONFLICT)
            result = self._try_patch_locked(targets, target_keys, reason)
            if result is not None:
                return result

    def _try_patch_locked(
        self,
        targets: tuple[PatchTarget, ...],
        target_keys: frozenset[Any],
        reason: Reason,
    ) -> PatchResult | None:
        release_fn: Callable[[], object] | None = None
        reserved = False
        applied = False
        try:
            with _patch._PATCH_LOCK:
                state = self._coordinator.reserve_install(target_keys)
                if state == "conflict":
                    return PatchResult(False, Reason.OWNERSHIP_CONFLICT)
                if state == "wait":
                    return None
                reserved = True
                try:
                    result = self._patch_locked(targets, reason)
                    applied = result.applied
                    return result
                finally:
                    applied_keys, patch_id = self._applied_install_info(applied)
                    release_fn = self._coordinator.end_install(
                        applied, applied_keys, patch_id
                    )
        finally:
            if release_fn is not None:
                self._coordinator._run_release(release_fn)
            elif reserved and not applied:
                _patch._drain_ready_releases()

    def _applied_install_info(
        self, applied: bool
    ) -> tuple[frozenset[Any] | None, int | None]:
        patch = self._patch if applied else None
        if patch is None:
            return None, None
        return _patch._target_keys(patch.targets), id(patch)

    def _owns_patch(self, patch: _InstalledPatch) -> bool:
        with _patch._PATCH_LOCK:
            return self._patch is patch

    def _owns_active_patch(self) -> bool:
        with _patch._PATCH_LOCK:
            return self._patch is not None

    def _unpatch_permitted(self) -> bool:
        with _patch._PATCH_LOCK:
            expected = _expected_unpatch_for(self)
            return expected is None or self._patch is expected

    def _patch_locked(
        self, targets: tuple[PatchTarget, ...], reason: Reason
    ) -> PatchResult:
        if self._patch is not None:
            _notify_block_patch(self, None)
            return _repatch(self._patch, targets, reason)
        if not targets or len({target._function for target in targets}) != len(targets):
            raise ValueError(
                "Pass one PatchTarget per original function, with at least one target."
            )
        if not _InstalledPatch.can_install(targets):
            _notify_block_patch(self, None)
            self._last_reason = Reason.OWNERSHIP_CONFLICT
            return PatchResult(False, Reason.OWNERSHIP_CONFLICT)
        return self._install(targets, reason)

    def _install(self, targets: tuple[PatchTarget, ...], reason: Reason) -> PatchResult:
        patch = _InstalledPatch(
            targets, release=self._release, coordinator=self._coordinator
        )
        self._patch = patch
        try:
            if not patch.install(self._dispatch, manage_coordinator=False):
                reason = Reason.OWNERSHIP_CONFLICT
        finally:
            if not patch.enabled:
                self._patch = None
        self._last_reason = reason
        _notify_block_patch(self, patch if patch.enabled else None)
        return PatchResult(patch.enabled, reason)

    def refuse(self, reason: Reason) -> PatchResult:
        """Decline to patch and keep the reason for ``status``.

        Parameters
        ----------
        reason : Reason
            What the block found before it could name its targets.

        Returns
        -------
        PatchResult
            Not applied, with this reason. An installed patch keeps its own.

        Examples
        --------
        >>> block = Block("example", "0.0.0", tested={"1.0"},
        ...               original_version=lambda: "1.0", backend="cpu")
        >>> block.refuse(Reason.UNTESTED_VERSION).applied
        False
        >>> str(block.status().reason)
        'untested-version'
        """
        with _patch._PATCH_LOCK:
            if self._patch is None:
                self._last_reason = reason
        return PatchResult(False, reason)

    def unpatch(self) -> PatchResult:
        """Restore all owned targets to their captured implementations.

        Returns
        -------
        PatchResult
            ``NOT_PATCHED`` once the targets are restored, or
            ``OWNERSHIP_CONFLICT`` if a target was changed outside this patch.
            An ownership conflict leaves the entire group untouched.

        Examples
        --------
        >>> block = Block("example", "0.0.0", tested={"1.0"},
        ...               original_version=lambda: "1.0", backend="cpu")
        >>> block.unpatch().reason == Reason.NOT_PATCHED
        True
        """
        release_fn: Callable[[], object] | None = None
        unpatched = False
        with _patch._PATCH_LOCK:
            patch = self._patch
            expected = _expected_unpatch_for(self)
            if expected is not None and patch is not expected:
                return PatchResult(False, Reason.NOT_PATCHED)
            if patch is not None:
                if not patch.owns_targets():
                    return PatchResult(False, Reason.OWNERSHIP_CONFLICT)
                target_keys = _patch._target_keys(patch.targets)
                patch.remove()
                self._patch = None
                unpatched = True
                release_fn = self._coordinator.begin_release(target_keys)
            self._last_reason = Reason.NOT_PATCHED
        if release_fn is not None:
            self._coordinator._run_release(release_fn)
        elif unpatched:
            _patch._drain_ready_releases()
        return PatchResult(False, Reason.NOT_PATCHED)

    def status(self) -> Status:
        """Snapshot patch ownership, guard eligibility, and lifetime dispatch.

        Returns
        -------
        Status
            Current dispatch eligibility, latest call-specific reason when
            eligible, and copied counters by backend. An ownership conflict
            can leave some routes eligible while reporting ``OWNERSHIP_CONFLICT``.

        Raises
        ------
        ValueError
            If a registered environment variable has an invalid value.

        Examples
        --------
        >>> block = Block("example", "0.0.0", tested={"1.0"},
        ...               original_version=lambda: "1.0", backend="cpu")
        >>> block.status().calls["original"]
        0
        """
        config = parse_env()
        original_version = self._safe_original_version()
        with _patch._PATCH_LOCK:
            patch = self._patch
            reason = self._last_reason
            owned = patch is not None and patch.owns_targets()
            routed = owned or (patch is not None and patch.routes_calls())
        active = False
        if routed:
            base_reason = self._eligible_for_version(config, original_version)
            active = base_reason is Reason.OK
            reason = _routed_reason(base_reason, reason)
        if patch is not None and not owned:
            reason = Reason.OWNERSHIP_CONFLICT
        return Status(
            self._id,
            self._version,
            original_version,
            original_version in self._tested,
            active,
            self._backend if active else None,
            reason,
            self._counters.snapshot(),
            UNCOMPARED.get(self._id),
        )

    def _safe_original_version(self) -> str | None:
        try:
            return self._original_version()
        except Exception:  # noqa: BLE001 — version probe must fail closed
            return None

    def _eligible(self, config: Config) -> Reason:
        return self._eligible_for_version(config, self._safe_original_version())

    def _platform_reason(self) -> Reason | None:
        if not self._free_threaded and _gil_disabled():
            return Reason.UNSUPPORTED_PLATFORM
        if self._platform is not None and not _safe_probe(self._platform):
            return Reason.UNSUPPORTED_PLATFORM
        if self._capability is not None and not _safe_probe(self._capability):
            return Reason.MISSING_CAPABILITY
        if self._backend == "metal" and _safe_original_faster(self._id):
            return Reason.ORIGINAL_FASTER
        return None

    def _eligible_for_version(
        self, config: Config, original_version: str | None
    ) -> Reason:
        if config.disabled(self._id):
            return Reason.DISABLED
        if original_version not in self._tested:
            return Reason.UNTESTED_VERSION
        return self._platform_reason() or Reason.OK

    def _dispatch(
        self, patch: _InstalledPatch, entry: _PatchEntry, /, *args: Any, **kwargs: Any
    ) -> Any:
        if not patch.begin_call():
            return entry.original(*args, **kwargs)
        try:
            config = _dispatch_config()
            reason = self._eligible(config)
            if reason is Reason.OK:
                reason = _guarded(entry, args, kwargs)
            self._set_reason(patch, reason)
            if reason is not Reason.OK:
                warn_fallback(self._id, reason, quiet=config.quiet)
            else:
                return self._run_accelerated(patch, entry, args, kwargs)
        finally:
            self._finish_call(patch)
        self._counters.record("original")
        return entry.original(*args, **kwargs)

    def _finish_call(self, patch: _InstalledPatch) -> None:
        try:
            patch.end_call()
        except Exception as error:  # noqa: BLE001 — release failure must not mask call result
            import logging

            logging.getLogger(__name__).warning(
                "Could not release tinyfused %s after call: %s",
                self._id,
                _safe_error_detail(error),
            )

    def _run_accelerated(
        self,
        patch: _InstalledPatch,
        entry: _PatchEntry,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        self._counters.record(self._backend)
        try:
            return entry.target._accelerated(*args, **kwargs)
        except entry.target._passthrough:
            raise
        except Exception as error:
            self._set_reason(patch, Reason.BACKEND_ERROR)
            raise TinyfusedError(
                f"{self._id} backend {self._backend} failed"
            ) from error

    def _set_reason(self, patch: _InstalledPatch, reason: Reason) -> None:
        # Steady state repeats the last reason; take the lock only to change it.
        if self._last_reason is reason:
            return
        with _patch._PATCH_LOCK:
            if self._patch is patch:
                self._last_reason = reason


_apple_chip_mod: Any = None


def _safe_error_detail(error: BaseException) -> str:
    name = type(error).__name__
    try:
        from ._doctor import _redact_message

        text = str(error)
        for attr in ("filename", "filename2"):
            raw = getattr(error, attr, None)
            if raw:
                text = text.replace(str(raw), "<redacted-path>")
        detail = _redact_message(text)
    except Exception:  # noqa: BLE001 — broken exception formatting must not crash logger
        return name
    return f"{name}: {detail}" if detail else name


def _dispatch_config() -> Config:
    try:
        return _routed_config()
    except ValueError:
        return _FAIL_CLOSED_CONFIG


def _safe_probe(probe: Callable[[], bool]) -> bool:
    try:
        return bool(probe())
    except Exception:  # noqa: BLE001 — capability/platform probe must fail closed
        return False


def _safe_original_faster(block: str) -> bool:
    try:
        return _original_faster(block)
    except Exception:  # noqa: BLE001 — chip probe must fail closed
        return True


def _original_faster(block: str) -> bool:
    # Imported here because it brings logging, which the import of the runtime avoids.
    global _apple_chip_mod
    mod = _apple_chip_mod
    if mod is None:
        from . import _apple_chip as mod

        _apple_chip_mod = mod
    return bool(mod.original_faster(block)) and size_limits()


def _guarded(
    entry: _PatchEntry, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Reason:
    guard = entry.target._guard
    answer = entry.accepts(args, kwargs) and (guard is None or guard(*args, **kwargs))
    if isinstance(answer, Reason):
        return answer
    return Reason.OK if answer else Reason.UNSUPPORTED_ARGUMENTS


def _repatch(
    patch: _InstalledPatch, targets: tuple[PatchTarget, ...], reason: Reason
) -> PatchResult:
    if not patch.owns_targets():
        return PatchResult(False, Reason.OWNERSHIP_CONFLICT)
    if targets and targets != patch.targets:
        raise ValueError(
            "Unpatch the block before changing its targets. Reuse the installed PatchTarget objects for a repeated patch."
        )
    return PatchResult(True, reason)


def _routed_reason(eligibility: Reason, last_call: Reason) -> Reason:
    # While eligible, a call-specific fallback reason outranks plain OK.
    if eligibility is Reason.OK and last_call in {
        Reason.UNSUPPORTED_ARGUMENTS,
        Reason.ORIGINAL_FASTER,
        Reason.NOT_ENOUGH_MEMORY,
        Reason.BACKEND_ERROR,
    }:
        return last_call
    return eligibility


def _gil_disabled() -> bool:
    # sys._is_gil_enabled exists from Python 3.13; earlier interpreters always hold the GIL.
    is_gil_enabled = getattr(sys, "_is_gil_enabled", None)
    return is_gil_enabled is not None and not is_gil_enabled()
