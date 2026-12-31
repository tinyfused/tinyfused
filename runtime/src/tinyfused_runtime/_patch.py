# SPDX-License-Identifier: MIT
"""Ownership and code switching for in-place Python patches."""

import os
import sys
from collections.abc import Callable
from functools import lru_cache, partial
from threading import Condition, Lock, RLock, get_ident
from types import CodeType, FunctionType, ModuleType
from typing import Any, ClassVar, TypeGuard
from weakref import WeakSet

from ._models import Reason

# Guards every patch, unpatch and ownership change. Dispatch reads without it.
_PATCH_LOCK = RLock()
_RELEASE_LOCK = Lock()
_RELEASE_COND = Condition(_RELEASE_LOCK)
_MISSING = object()
_DISPATCH_CONSTANT = "tinyfused dispatch"
_COMPILER_ORIGINALS: dict[int, FunctionType] = {}
_ACTIVE_PATCHES: WeakSet["_InstalledPatch"] = WeakSet()
_ACTIVE_COORDINATORS: WeakSet["_ReleaseCoordinator"] = WeakSet()
_RESERVED_COORDINATORS: set["_ReleaseCoordinator"] = set()
_BUSY_COORDINATORS: set["_ReleaseCoordinator"] = set()
_PENDING_RELEASES: set["_ReleaseCoordinator"] = set()
_WAITING_ON: dict[int, tuple["_ReleaseCoordinator", ...]] = {}


_TargetKey = tuple[str, int, str] | tuple[str, FunctionType]


def _target_keys(targets: tuple["PatchTarget", ...]) -> frozenset[_TargetKey]:
    keys: list[_TargetKey] = []
    for target in targets:
        keys.append(("attr", id(target._owner), target._name))
        keys.append(("func", target._function))
    return frozenset(keys)


def _before_fork() -> None:
    _PATCH_LOCK.acquire()
    _RELEASE_LOCK.acquire()


def _after_fork_parent() -> None:
    _RELEASE_LOCK.release()
    _PATCH_LOCK.release()


def _after_fork_child() -> None:
    global _PATCH_LOCK, _RELEASE_LOCK, _RELEASE_COND
    _PATCH_LOCK = RLock()
    _RELEASE_LOCK = Lock()
    _RELEASE_COND = Condition(_RELEASE_LOCK)
    _RESERVED_COORDINATORS.clear()
    _BUSY_COORDINATORS.clear()
    _PENDING_RELEASES.clear()
    _WAITING_ON.clear()
    for patch in list(_ACTIVE_PATCHES):
        patch._reset_after_fork()
    for coord in list(_ACTIVE_COORDINATORS):
        coord._reset_after_fork()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_before_fork,
        after_in_parent=_after_fork_parent,
        after_in_child=_after_fork_child,
    )


class PatchTarget:
    """Capture a directly defined Python function or method for in-place patching.

    Parameters
    ----------
    owner : ModuleType or type
        Module or class that directly defines the function or descriptor.
    name : str
        Attribute name on ``owner``.
    accelerated : callable
        Synchronous implementation with the original calling convention.
    guard : callable or None, optional
        Return ``True`` for supported arguments, or a ``Reason`` to name why the
        original has to run. Inspect only metadata such as
        types and flags. Accept the original calling convention, including
        ``self`` or ``cls`` for methods.
    passthrough : tuple of type[BaseException], optional
        Expected upstream exception classes. Matching exceptions from this
        target's accelerated implementation propagate unchanged, including
        instances of subclasses. Cover each listed class with an oracle test.

    Raises
    ------
    TypeError
        If the target is missing, inherited, or is something other than a
        synchronous Python function, ordinary method, classmethod or staticmethod.
        Also raised if ``passthrough`` is not a tuple of exception classes.

    Examples
    --------
    >>> from types import ModuleType
    >>> original = ModuleType("original")
    >>> original.read = lambda n: n + 1
    >>> target = PatchTarget(original, "read", lambda n: n + 1)
    """

    def __init__(
        self,
        owner: ModuleType | type,
        name: str,
        accelerated: Callable[..., Any],
        guard: Callable[..., bool | Reason] | None = None,
        passthrough: tuple[type[BaseException], ...] = (),
    ) -> None:
        descriptor = vars(owner).get(name)
        function = descriptor
        if isinstance(descriptor, (classmethod, staticmethod)):
            function = descriptor.__func__
        if not _is_synchronous_function(function):
            raise TypeError(
                f"Patch target {owner.__name__}.{name} must directly define a synchronous Python function"
            )
        exception_types = tuple(passthrough) if isinstance(passthrough, tuple) else None
        if exception_types is None or any(
            not isinstance(error_type, type)
            or not issubclass(error_type, BaseException)
            for error_type in exception_types
        ):
            raise TypeError("passthrough must be a tuple of BaseException classes")
        self._owner = owner
        self._name = name
        self._descriptor = descriptor
        self._function: FunctionType = function
        self._code = function.__code__
        self._signature = vars(function).get("__signature__", _MISSING)
        self._accelerated = accelerated
        self._guard = guard
        self._passthrough = exception_types

    def _entry_code(
        self, original: FunctionType, dispatch: Callable[..., Any]
    ) -> CodeType:
        """Build the entry point after preserving the unmodified callable."""
        return _trampoline_code(self._function, dispatch)

    def _expose(self, original: FunctionType) -> None:
        """Link the original where tools look for it while the patch is active."""

    def _conceal(self, original: FunctionType) -> None:
        """Undo ``_expose``."""

    def _matches(self, code: CodeType, call_signature: object) -> bool:
        return (
            vars(self._owner).get(self._name) is self._descriptor
            and self._function.__code__ is code
            and vars(self._function).get("__signature__", _MISSING) is call_signature
        )


def _is_synchronous_function(function: object) -> TypeGuard[FunctionType]:
    # inspect costs several milliseconds to import; load it on first patch, not on import.
    from inspect import isasyncgenfunction, iscoroutinefunction, isgeneratorfunction

    return (
        isinstance(function, FunctionType)
        and not isgeneratorfunction(function)
        and not iscoroutinefunction(function)
        and not isasyncgenfunction(function)
    )


class TorchForwardTarget(PatchTarget):
    """Route Dynamo to the saved forward before it encounters a dispatch partial.

    Each installed entry keeps its own original. An in-flight compiler call
    can outlive unpatch or a subsequent installation on another class.
    """

    def _entry_code(
        self, original: FunctionType, dispatch: Callable[..., Any]
    ) -> CodeType:
        self.original = original
        return _trampoline_code(self._function, dispatch, original=original)

    def _expose(self, original: FunctionType) -> None:
        # torch.fx looks up the arguments of a forward in its code object, and
        # follows this link first.
        vars(self._function).setdefault("__wrapped__", original)

    def _conceal(self, original: FunctionType) -> None:
        if vars(self._function).get("__wrapped__") is original:
            del vars(self._function)["__wrapped__"]


_TORCH_ROUTE = """
        import torch
        if torch.compiler.is_compiling():
            from tinyfused_runtime._patch import _COMPILER_ORIGINALS
            return _COMPILER_ORIGINALS["tinyfused original"](*args, **kwargs)
"""


_LEGACY_TORCH_ROUTE = """
        import torch
        if torch.compiler.is_compiling():
            from __tinyfused_owner__ import _target
            return _target.original(*args, **kwargs)
"""


@lru_cache(maxsize=32)
def _entry_template(cells: int, route: str) -> CodeType:
    # Let the running interpreter initialize real closure slots. Merely
    # adding co_freevars to ordinary code can crash frame.f_locals on 3.11+.
    # Only generated indices and fixed source enter the compiler.
    names = ", ".join(f"cell{i}" for i in range(cells))
    source = f"""def factory({names}):
    def entry(*args, **kwargs):
        if False:
            ({names})
{route}
        dispatch = "tinyfused dispatch"
        return dispatch(*args, **kwargs)
"""
    module = compile(source, "<tinyfused dispatch>", "exec", dont_inherit=True)
    (factory,) = (c for c in module.co_consts if isinstance(c, CodeType))
    (entry,) = (c for c in factory.co_consts if isinstance(c, CodeType))
    if len(entry.co_freevars) != cells:
        raise RuntimeError("Python discarded required closure slots")
    return entry


def _trampoline_code(
    function: FunctionType,
    dispatch: Callable[..., Any],
    legacy: CodeType | None = None,
    *,
    original: FunctionType | None = None,
) -> CodeType:
    # The 0.1.3 adapters supplied the compiler branch as a code object.
    # Recover only the import name, and build a safe closure for it too.
    adapter = None
    route = _TORCH_ROUTE if original is not None else ""
    if legacy is not None:
        if legacy.co_names[:3] != (
            "torch",
            "compiler",
            "is_compiling",
        ) or legacy.co_names[4:] != ("_target", "original"):
            raise ValueError("Unknown compiler entry")
        adapter = legacy.co_names[3]
        route = _LEGACY_TORCH_ROUTE
    freevars = function.__code__.co_freevars
    template = _entry_template(len(freevars), route)
    # Dynamo accepts a literal key in LOAD_CONST, but rejects a function.
    bindings = {_DISPATCH_CONSTANT: dispatch, "tinyfused original": id(original)}
    constants = tuple(bindings.get(value, value) for value in template.co_consts)
    names = tuple(
        adapter if adapter is not None and name == "__tinyfused_owner__" else name
        for name in template.co_names
    )
    code = template.replace(co_consts=constants, co_freevars=freevars, co_names=names)
    if original is not None:
        _bind_compiler_entry(dispatch, original)
    return code


def _bind_compiler_entry(dispatch: Callable[..., Any], original: FunctionType) -> None:
    """Keep the original alive until the last frame using this entry returns."""
    from weakref import finalize

    key = id(original)
    _COMPILER_ORIGINALS[key] = original
    # Instrumentation may copy the code object. Copies share the dispatch partial.
    finalize(dispatch, _COMPILER_ORIGINALS.pop, key, None)


class _PatchEntry:
    def __init__(self, target: PatchTarget, route: Callable[..., Any]) -> None:
        from inspect import Signature, signature

        function = target._function
        self.target = target
        self.original = FunctionType(
            target._code,
            function.__globals__,
            function.__name__,
            function.__defaults__,
            function.__closure__,
        )
        self.original.__qualname__ = function.__qualname__
        self.original.__kwdefaults__ = function.__kwdefaults__
        if sys.version_info >= (3, 14):
            from annotationlib import Format

            self.public_signature = signature(
                function, annotation_format=Format.FORWARDREF
            )
        else:
            self.public_signature = signature(function)
        # The clone exposes the actual call shape without decorator metadata.
        signatures: tuple[Signature, ...] = (signature(self.original),)
        if "__wrapped__" in vars(function) or (
            target._signature is not _MISSING and target._signature is not None
        ):
            signatures += (self.public_signature,)
        self._call_shapes: list[tuple[Signature, frozenset[str]]] = [
            (call_signature, _PatchEntry._positional_only_names(call_signature))
            for call_signature in signatures
        ]
        self._positional_ranges = tuple(map(_PatchEntry._range, signatures))
        self._kwarg_cache: dict[tuple[int, tuple[str, ...]], bool] = {}
        dispatch = partial(route, self)
        self.code = target._entry_code(self.original, dispatch)

    @staticmethod
    def _positional_only_names(call_signature: Any) -> frozenset[str]:
        # With **kwargs, Python collects these names there; binding must ignore them.
        from inspect import Parameter

        parameters = call_signature.parameters.values()
        if not any(parameter.kind is Parameter.VAR_KEYWORD for parameter in parameters):
            return frozenset()
        return frozenset(
            parameter.name
            for parameter in parameters
            if parameter.kind is Parameter.POSITIONAL_ONLY
        )

    @staticmethod
    def _range(call_signature: Any) -> tuple[int, float]:
        # Without keyword arguments, Signature.bind accepts exactly the calls whose
        # positional count lies in [required positional, all positional] (unbounded
        # with *args), and none when a keyword-only parameter has no default.
        from inspect import Parameter

        parameters = call_signature.parameters.values()
        positional = [
            parameter
            for parameter in parameters
            if parameter.kind
            in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if any(
            parameter.kind is Parameter.KEYWORD_ONLY
            and parameter.default is Parameter.empty
            for parameter in parameters
        ):
            return 1, 0
        most: float = len(positional)
        if any(parameter.kind is Parameter.VAR_POSITIONAL for parameter in parameters):
            most = float("inf")
        required = sum(parameter.default is Parameter.empty for parameter in positional)
        return required, most

    def accepts(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
        if not kwargs:
            count = len(args)
            return all(
                required <= count <= most for required, most in self._positional_ranges
            )
        key = (len(args), tuple(kwargs))
        cached = self._kwarg_cache.get(key)
        if cached is not None:
            return cached
        ok = self._binds(args, kwargs)
        if len(self._kwarg_cache) < 64:
            self._kwarg_cache[key] = ok
        return ok

    def _binds(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
        try:
            for call_signature, positional_names in self._call_shapes:
                # Python collects these names in **kwargs. Ignore them for binding.
                bound_kwargs = kwargs
                if not positional_names.isdisjoint(kwargs):
                    bound_kwargs = {
                        name: value
                        for name, value in kwargs.items()
                        if name not in positional_names
                    }
                call_signature.bind(*args, **bound_kwargs)
        except TypeError:
            return False
        return True

    def _activate(self) -> None:
        function = self.target._function
        vars(function)["__signature__"] = self.public_signature
        self.target._expose(self.original)
        if function.__code__ is not self.code:
            function.__code__ = self.code

    def _restore(self) -> None:
        function = self.target._function
        if function.__code__ is self.code:
            function.__code__ = self.target._code
        self.target._conceal(self.original)
        if vars(function).get("__signature__", _MISSING) is self.public_signature:
            if self.target._signature is _MISSING:
                del vars(function)["__signature__"]
            else:
                vars(function)["__signature__"] = self.target._signature


def _would_deadlock(tid: int, blockers: tuple["_ReleaseCoordinator", ...]) -> bool:
    visited: set[int] = set()
    frontier: set[int] = set()
    for blocker in blockers:
        frontier.update(blocker._owner_tids())
    while frontier:
        owner = frontier.pop()
        if owner == tid:
            return True
        if owner in visited:
            continue
        visited.add(owner)
        for waited in _WAITING_ON.get(owner, ()):
            frontier.update(waited._owner_tids())
    return False


def _set_membership(
    members: set["_ReleaseCoordinator"],
    coord: "_ReleaseCoordinator",
    present: bool,
) -> None:
    if present:
        members.add(coord)
    else:
        members.discard(coord)


def _pop_ready_peers_locked() -> list[
    tuple["_ReleaseCoordinator", Callable[[], object]]
]:
    ready: list[tuple[_ReleaseCoordinator, Callable[[], object]]] = []
    for coord in list(_PENDING_RELEASES):
        release_fn = coord._pop_ready_release_locked()
        if release_fn is not None:
            ready.append((coord, release_fn))
    return ready


def _drain_ready_releases() -> None:
    while True:
        with _RELEASE_COND:
            if not _PENDING_RELEASES:
                return
            ready = _pop_ready_peers_locked()
        if not ready:
            return
        for coord, release_fn in ready:
            coord._run_peer_release(release_fn)


def _log_deferred_release_error(error: BaseException) -> None:
    import logging

    from ._block import _safe_error_detail

    logging.getLogger(__name__).warning(
        "Could not run deferred tinyfused release: %s",
        _safe_error_detail(error),
    )


class _ReleaseCoordinator:
    """Coordinate block-level release across repatch generations.

    Prevents a draining old installation's deferred ``release()`` from firing
    after a newer installation is patched on the same block, while still
    ensuring ``release()`` runs once after unpatch once all in-flight calls
    across every generation have drained.
    """

    def __init__(self, release: Callable[[], object] | None = None) -> None:
        self._release = release
        self._inflight = 0
        self._inflight_tids: dict[int, int] = {}
        self._patched = False
        self._installing = 0
        self._release_pending = False
        self._releasing = False
        self._releasing_tid: int | None = None
        self._current_patch_id: int | None = None
        self._current_keys: frozenset[_TargetKey] = frozenset()
        self._installing_by_tid: dict[int, list[frozenset[_TargetKey]]] = {}
        self._unreleased_keys: set[_TargetKey] = set()
        self._gen_keys: dict[int, frozenset[_TargetKey]] = {}
        self._gen_inflight: dict[int, int] = {}
        _ACTIVE_COORDINATORS.add(self)

    def _reset_after_fork(self) -> None:
        self._inflight = 0
        self._inflight_tids.clear()
        self._installing = 0
        self._release_pending = False
        self._releasing = False
        self._releasing_tid = None
        self._current_patch_id = None
        self._current_keys = frozenset()
        self._installing_by_tid.clear()
        self._unreleased_keys.clear()
        self._gen_keys.clear()
        self._gen_inflight.clear()

    def _owner_tids(self) -> set[int]:
        owners = set(self._inflight_tids)
        if self._releasing_tid is not None:
            owners.add(self._releasing_tid)
        return owners

    def _blocking_keys(self) -> frozenset[_TargetKey]:
        if self._release is None:
            return frozenset()
        if self._releasing or (self._release_pending and self._inflight > 0):
            return frozenset(self._unreleased_keys)
        keys: set[_TargetKey] = set()
        for patch_id, count in self._gen_inflight.items():
            if count > 0 and patch_id != self._current_patch_id:
                keys.update(self._gen_keys.get(patch_id, ()))
        return frozenset(keys)

    def _installing_keys(self) -> set[_TargetKey]:
        keys: set[_TargetKey] = set()
        for key_sets in self._installing_by_tid.values():
            for key_set in key_sets:
                keys.update(key_set)
        return keys

    def _active_target_keys(self) -> frozenset[_TargetKey]:
        keys = self._installing_keys()
        if self._patched:
            keys.update(self._current_keys)
        if self._releasing:
            keys.update(self._unreleased_keys)
        for patch_id, count in self._gen_inflight.items():
            if count > 0:
                keys.update(self._gen_keys.get(patch_id, ()))
        return frozenset(keys)

    def _peer_blocks_release_locked(self) -> bool:
        if not self._unreleased_keys:
            return False
        for other in _BUSY_COORDINATORS:
            if other is not self and not other._active_target_keys().isdisjoint(
                self._unreleased_keys
            ):
                return True
        return False

    def _sync_reservation_locked(self) -> None:
        _set_membership(_RESERVED_COORDINATORS, self, bool(self._blocking_keys()))
        _set_membership(_BUSY_COORDINATORS, self, bool(self._active_target_keys()))
        _set_membership(
            _PENDING_RELEASES,
            self,
            self._release is not None and self._release_pending,
        )

    def _pop_ready_release_locked(self) -> Callable[[], object] | None:
        ready = (
            not self._patched
            and self._installing == 0
            and not self._releasing
            and self._release_pending
            and self._inflight == 0
            and not self._peer_blocks_release_locked()
        )
        if not ready:
            return None
        self._release_pending = False
        if self._release is not None:
            self._releasing = True
            self._releasing_tid = get_ident()
        self._sync_reservation_locked()
        return self._release

    def _run_release_body(self, release_fn: Callable[[], object]) -> None:
        try:
            release_fn()
        finally:
            with _RELEASE_COND:
                self._releasing = False
                self._releasing_tid = None
                if (
                    not self._release_pending
                    and self._inflight == 0
                    and not self._patched
                ):
                    self._unreleased_keys.clear()
                self._sync_reservation_locked()
                _RELEASE_COND.notify_all()

    def _run_release(self, release_fn: Callable[[], object]) -> None:
        try:
            self._run_release_body(release_fn)
        finally:
            _drain_ready_releases()

    def _run_peer_release(self, release_fn: Callable[[], object]) -> None:
        try:
            self._run_release_body(release_fn)
        except Exception as error:  # noqa: BLE001 — isolate deferred peer release failure
            _log_deferred_release_error(error)

    def _blocking_coordinators(
        self, target_keys: frozenset[_TargetKey]
    ) -> tuple["_ReleaseCoordinator", ...]:
        blockers: list[_ReleaseCoordinator] = []
        if self._releasing:
            blockers.append(self)
        if target_keys:
            for other in _RESERVED_COORDINATORS:
                if other is not self and not other._blocking_keys().isdisjoint(
                    target_keys
                ):
                    blockers.append(other)
        return tuple(blockers)

    def begin_install(self, target_keys: frozenset[_TargetKey] = frozenset()) -> bool:
        """Wait outside ``_PATCH_LOCK`` until no conflicting release is active."""
        tid = get_ident()
        with _RELEASE_COND:
            try:
                while blockers := self._blocking_coordinators(target_keys):
                    if _would_deadlock(tid, blockers):
                        return False
                    _WAITING_ON[tid] = blockers
                    _RELEASE_COND.wait()
                return True
            finally:
                _WAITING_ON.pop(tid, None)

    def reserve_install(self, target_keys: frozenset[_TargetKey] = frozenset()) -> str:
        """Re-check and reserve install atomically while ``_PATCH_LOCK`` is held."""
        tid = get_ident()
        with _RELEASE_COND:
            blockers = self._blocking_coordinators(target_keys)
            if blockers:
                return "conflict" if _would_deadlock(tid, blockers) else "wait"
            self._installing += 1
            if target_keys:
                self._installing_by_tid.setdefault(tid, []).append(target_keys)
            self._sync_reservation_locked()
            return "reserved"

    def acquire_install(self, target_keys: frozenset[_TargetKey] = frozenset()) -> bool:
        """Wait and reserve install for callers that manage the coordinator directly."""
        while True:
            if not self.begin_install(target_keys):
                return False
            state = self.reserve_install(target_keys)
            if state == "reserved":
                return True
            if state == "conflict":
                return False

    def _pop_installing_keys_locked(self) -> None:
        tid = get_ident()
        stack = self._installing_by_tid.get(tid)
        if not stack:
            return
        stack.pop()
        if not stack:
            self._installing_by_tid.pop(tid, None)

    def end_install(
        self,
        applied: bool,
        target_keys: frozenset[_TargetKey] | None = None,
        patch_id: int | None = None,
    ) -> Callable[[], object] | None:
        with _RELEASE_COND:
            if self._installing > 0:
                self._installing -= 1
            self._pop_installing_keys_locked()
            if applied:
                self._patched = True
                self._release_pending = False
                self._current_patch_id = patch_id
                self._current_keys = target_keys or frozenset()
                if self._release is not None and target_keys:
                    self._unreleased_keys.update(target_keys)
                self._sync_reservation_locked()
                _RELEASE_COND.notify_all()
                return None
            self._sync_reservation_locked()
            return self._pop_ready_release_locked()

    def finish_install(
        self,
        applied: bool,
        target_keys: frozenset[_TargetKey] | None = None,
        patch_id: int | None = None,
    ) -> None:
        release_fn = self.end_install(applied, target_keys, patch_id)
        if release_fn is not None:
            self._run_release(release_fn)
        elif not applied:
            _drain_ready_releases()

    def on_call_start(
        self,
        patch_id: int | None = None,
        target_keys: frozenset[_TargetKey] = frozenset(),
    ) -> None:
        tid = get_ident()
        with _RELEASE_COND:
            self._inflight += 1
            self._inflight_tids[tid] = self._inflight_tids.get(tid, 0) + 1
            if patch_id is not None:
                self._gen_inflight[patch_id] = self._gen_inflight.get(patch_id, 0) + 1
                if target_keys:
                    self._gen_keys[patch_id] = target_keys
                    if self._release is not None:
                        self._unreleased_keys.update(target_keys)
                self._sync_reservation_locked()

    def _decrement_gen_inflight_locked(self, patch_id: int | None) -> tuple[bool, bool]:
        if patch_id is None or patch_id not in self._gen_inflight:
            return False, False
        count = self._gen_inflight[patch_id]
        if count <= 1:
            self._gen_inflight.pop(patch_id, None)
            self._gen_keys.pop(patch_id, None)
            return True, patch_id != self._current_patch_id
        self._gen_inflight[patch_id] = count - 1
        return False, False

    def on_call_end(self, patch_id: int | None = None) -> None:
        tid = get_ident()
        with _RELEASE_COND:
            if self._inflight > 0:
                self._inflight -= 1
            count = self._inflight_tids.get(tid, 0)
            if count <= 1:
                self._inflight_tids.pop(tid, None)
            else:
                self._inflight_tids[tid] = count - 1
            gen_drained, detached_drained = self._decrement_gen_inflight_locked(
                patch_id
            )
            if gen_drained:
                self._sync_reservation_locked()
            release_fn = self._pop_ready_release_locked()
            has_pending = bool(_PENDING_RELEASES)
            if detached_drained and release_fn is None:
                _RELEASE_COND.notify_all()
        if release_fn is not None:
            self._run_release(release_fn)
        elif gen_drained and has_pending:
            _drain_ready_releases()

    def begin_release(
        self, target_keys: frozenset[_TargetKey] | None = None
    ) -> Callable[[], object] | None:
        with _RELEASE_COND:
            self._patched = False
            self._current_patch_id = None
            self._current_keys = frozenset()
            if self._release is not None:
                if target_keys is not None:
                    self._unreleased_keys.update(target_keys)
                self._release_pending = True
            else:
                self._unreleased_keys.clear()
            self._sync_reservation_locked()
            return self._pop_ready_release_locked()

    def schedule_release(
        self, target_keys: frozenset[_TargetKey] | None = None
    ) -> None:
        release_fn = self.begin_release(target_keys)
        if release_fn is not None:
            self._run_release(release_fn)
        else:
            _drain_ready_releases()


class _InstalledPatch:
    # Functions routed by any installed patch, across all blocks. Only
    # install() and remove() change it, with _PATCH_LOCK held by the caller.
    _owned: ClassVar[set[FunctionType]] = set()

    @classmethod
    def can_install(cls, targets: tuple[PatchTarget, ...]) -> bool:
        return all(
            target._function not in cls._owned
            and target._matches(target._code, target._signature)
            for target in targets
        )

    def __init__(
        self,
        targets: tuple[PatchTarget, ...],
        release: Callable[[], object] | None = None,
        *,
        coordinator: _ReleaseCoordinator | None = None,
    ) -> None:
        self.targets = targets
        self._target_keys = _target_keys(targets)
        self.enabled = False
        self._entries: list[_PatchEntry] = []
        self._release = release
        self._coordinator = (
            coordinator if coordinator is not None else _ReleaseCoordinator(release)
        )
        self._inflight_lock = Lock()
        self._inflight = 0
        _ACTIVE_PATCHES.add(self)

    def _reset_after_fork(self) -> None:
        self._inflight_lock = Lock()
        self._inflight = 0

    def begin_call(self) -> bool:
        with self._inflight_lock:
            if not self.enabled:
                return False
            self._inflight += 1
            self._coordinator.on_call_start(id(self), self._target_keys)
            return True

    def end_call(self) -> None:
        with self._inflight_lock:
            if self._inflight > 0:
                self._inflight -= 1
        self._coordinator.on_call_end(id(self))

    def schedule_release(self) -> None:
        self._coordinator.schedule_release()

    def owns_targets(self) -> bool:
        return self.enabled and all(
            entry.target._matches(entry.code, entry.public_signature)
            for entry in self._entries
        )

    def routes_calls(self) -> bool:
        # A reference to the patched function can survive a rebinding.
        return self.enabled and any(
            entry.target._function.__code__ is entry.code for entry in self._entries
        )

    def _activate_entries(
        self, route: Callable[..., Any], attempted: list[_PatchEntry]
    ) -> bool:
        for target in self.targets:
            self._entries.append(_PatchEntry(target, partial(route, self)))
        if not all(
            target._matches(target._code, target._signature) for target in self.targets
        ):
            return False
        for entry in self._entries:
            attempted.append(entry)
            entry._activate()
        with self._inflight_lock:
            self.enabled = True
        return True

    def install(
        self, route: Callable[..., Any], *, manage_coordinator: bool = True
    ) -> bool:
        target_keys = _target_keys(self.targets)
        if manage_coordinator and not self._coordinator.acquire_install(target_keys):
            return False
        functions = tuple(target._function for target in self.targets)
        self._owned.update(functions)
        attempted: list[_PatchEntry] = []
        try:
            return self._activate_entries(route, attempted)
        except BaseException:
            for entry in reversed(attempted):
                entry._restore()
            raise
        finally:
            if not self.enabled:
                self._release_entries()
                self._owned.difference_update(functions)
            if manage_coordinator:
                self._coordinator.finish_install(
                    self.enabled,
                    target_keys if self.enabled else None,
                    id(self) if self.enabled else None,
                )

    def remove(self) -> None:
        attempted: list[_PatchEntry] = []
        with self._inflight_lock:
            self.enabled = False
        try:
            for entry in self._entries:
                attempted.append(entry)
                entry._restore()
        except BaseException:
            for entry in reversed(attempted):
                entry._activate()
            with self._inflight_lock:
                self.enabled = True
            raise
        self._release_entries()
        self._owned.difference_update(target._function for target in self.targets)

    def _release_entries(self) -> None:
        # Entry code holds a dispatch partial pointing back to the entry.
        # Code objects are not GC-tracked. Break that link only after rollback
        # can no longer need it. In-flight frames retain their own code.
        for entry in self._entries:
            entry.code = entry.target._code
        self._entries.clear()
