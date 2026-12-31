# SPDX-License-Identifier: MIT
"""Activate installed blocks for originals you import.

Import ``tinyfused.auto`` before using an original library. Auto also installs
the host native suite when available. Auto patches each
block once, after its original executes successfully. For an original already
imported, activation is immediate. If an import is already in progress,
activation waits for it to finish in the background. Modules deferred by
``importlib.util.LazyLoader`` activate when that loader executes their code.
For fully imported originals, enabled native hooks install on materialized
exports before auto returns. Later imports can activate native hooks in
the background once the import lock is released. Access to a lazy export
prepares only that export's hooks. Installed routes check eligibility on
each call. If auto was disabled at import time, read the export again or
call ``tinyfused.install`` after enabling it to activate earlier aliases.

Automatic activation of later imports relies on three private helpers of
``importlib._bootstrap`` (``_find_spec``, ``_get_module_lock`` and
``_lock_unlock_module``), present in CPython 3.10 to 3.14. If a Python version
lacks one of them, auto logs a warning, activates only originals that are
already imported, and leaves the import system untouched; call each block's
``patch()`` yourself after importing its original.

Other import hooks keep working. Auto wraps the resolution function instead of
adding a finder, so finders such as pytest's assertion rewriter or coverage
keep their position in ``sys.meta_path`` and their own loaders still run.

Raises
------
ValueError
    A registered tinyfused environment variable has an invalid value, or two
    installed entry points register the same block ID. Unknown ``TINYFUSED_*``
    names only warn.

Examples
--------
>>> import tinyfused.auto
>>> import tinyfused
>>> isinstance(tinyfused.status(), dict)
True
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
from collections import defaultdict
from collections.abc import Callable
from copy import copy
from importlib import _bootstrap
from importlib.abc import Loader
from importlib.machinery import ModuleSpec
from importlib.util import LazyLoader
from threading import RLock, Thread
from time import monotonic_ns
from types import ModuleType
from typing import Any, NamedTuple, cast
from weakref import ref

from tinyfused_runtime import Reason, _native_hooks, parse_env
from tinyfused_runtime._block import (
    _ExpectedUnpatch,
    _InstallObserver,
    _safe_error_detail,
)
from tinyfused_runtime._native_intent import ACTIVATING
from tinyfused_runtime._native_loaders import defer_class_loader

from . import _suites
from ._blocks import _Block, _entry_points

_logger = logging.getLogger(__name__)

_IMPORT_API = ("_find_spec", "_get_module_lock", "_lock_unlock_module")

# typeshed omits these private CPython names; each is bound once with its type.
_FindSpec = Callable[
    [str, "list[str] | None", "ModuleType | None"], "ModuleSpec | None"
]
_NativeCallback = Callable[[int, "tuple[str, str] | None"], bool]
_LazyModule: type[ModuleType] = importlib.util._LazyModule  # type: ignore[attr-defined]


def _private(name: str) -> Any:
    """Return ``importlib._bootstrap.<name>``, or None if this Python lacks it."""
    return getattr(_bootstrap, name, None)


def _import_api_missing() -> list[str]:
    return [
        name for name in _IMPORT_API if not callable(getattr(_bootstrap, name, None))
    ]


def _import_chain(name: str) -> tuple[str, ...]:
    parts = name.split(".")
    return tuple(".".join(parts[:end]) for end in range(1, len(parts) + 1))


def _import_in_progress(name: str) -> bool:
    return any(
        getattr(_private("_get_module_lock")(parent), "owner", None) is not None
        for parent in _import_chain(name)
    )


# Earlier 0.1.2 runtimes only declared the CLIP route.
_RETAINED_LOADERS: dict[str, str] = getattr(
    _native_hooks, "RETAINED_LOADERS", {_native_hooks.CLIP_MODEL_MODULE: "CLIPModel"}
)


def _retained_names(name: str) -> list[str]:
    """Keep retained class methods within the same version scope as their hooks."""
    scoped = getattr(_native_hooks, "RETAINED_SCOPED_LOADERS", {}).get(name)
    names = [scoped] if scoped and _suites._tested_scope(name) else []
    if scoped and not _suites._tested_scope(name.partition(".")[0]):
        return names
    return names + [
        attr
        for source, attr in _RETAINED_LOADERS.items()
        if name in ("transformers", source)
    ]


class _BlockCallback(NamedTuple):
    label: str
    block: _Block
    unpatch: Callable[[], object] | None


class _ActivatedBlock(NamedTuple):
    label: str
    unpatch: Callable[[], object]
    tokens: tuple[tuple[ref[Any], ref[Any]], ...]


_DeferredItem = tuple["ref[ModuleType]", str, str, Callable[[str], bool]]


def _try_deferred_item(item: _DeferredItem) -> tuple[bool, bool]:
    mod_ref, name, attr, activate = item
    current = mod_ref()
    if current is None or sys.modules.get(name) is not current:
        return False, False
    if _import_in_progress(name):
        return True, False
    return True, bool(activate(attr))


class _DeferredOwnerEntry:
    __slots__ = ("cancel", "items")

    def __init__(self, cancel: Callable[[], None] | None) -> None:
        self.cancel = cancel
        self.items: list[_DeferredItem] = []


class _DeferredOwnerRegistry:
    """Share one deferred class-loader registration across root and leaf exports."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._owners: dict[int, _DeferredOwnerEntry] = {}

    def reset_lock(self) -> None:
        self._lock = RLock()

    def register(self, owner: type, item: _DeferredItem) -> Callable[[], None] | None:
        owner_id = id(owner)
        with self._lock:
            entry = self._owners.get(owner_id)
            if entry is None:
                entry = self._create_entry(owner, owner_id)
                self._owners[owner_id] = entry
            entry.items.append(item)
            has_cancel = entry.cancel is not None
        return self._make_cancel(owner_id, item) if has_cancel else None

    def _create_entry(self, owner: type, owner_id: int) -> _DeferredOwnerEntry:
        def dispatch() -> bool:
            return self._dispatch(owner_id)

        cancel = defer_class_loader(owner, dispatch)
        return _DeferredOwnerEntry(cancel if callable(cancel) else None)

    def _dispatch(self, owner_id: int) -> bool:
        with self._lock:
            entry = self._owners.get(owner_id)
            items = list(entry.items) if entry is not None else []
        if not items:
            return True
        any_alive = False
        for item in items:
            alive, activated = _try_deferred_item(item)
            if activated:
                return True
            any_alive = any_alive or alive
        return not any_alive

    def _make_cancel(self, owner_id: int, item: _DeferredItem) -> Callable[[], None]:
        def cancel() -> None:
            base_cancel: Callable[[], None] | None = None
            with self._lock:
                entry = self._owners.get(owner_id)
                if entry is not None and item in entry.items:
                    entry.items.remove(item)
                    if not entry.items:
                        self._owners.pop(owner_id, None)
                        base_cancel = entry.cancel
            if base_cancel is not None:
                base_cancel()

        return cancel


def _defer_class_loaders(
    name: str,
    module: ModuleType,
    activate: Callable[[str], bool],
    registry: _DeferredOwnerRegistry | None = None,
) -> list[Callable[[], None]]:
    cleanups: list[Callable[[], None]] = []
    mod_ref = ref(module)
    owners = registry if registry is not None else _DeferredOwnerRegistry()
    namespace = ModuleType.__getattribute__(module, "__dict__")
    try:
        for attr in _retained_names(name):
            if isinstance(owner := namespace.get(attr), type):
                cancel = owners.register(owner, (mod_ref, name, attr, activate))
                if callable(cancel):
                    cleanups.append(cancel)
    except BaseException:
        for cancel in reversed(cleanups):
            cancel()
        raise
    return cleanups


def _resolve_block_unpatch(entry: Any, block: _Block) -> Callable[[], object] | None:
    unpatch = getattr(block, "unpatch", None)
    if callable(unpatch):
        return cast(Callable[[], object], unpatch)
    module_name = getattr(entry, "module", None) or getattr(
        getattr(block, "patch", None), "__module__", None
    )
    if isinstance(module_name, str):
        mod_unpatch = getattr(sys.modules.get(module_name), "unpatch", None)
        if callable(mod_unpatch):
            return cast(Callable[[], object], mod_unpatch)
    return None


_DELEGATING_PATCHED_REASONS = frozenset(
    {
        Reason.DISABLED,
        Reason.MISSING_CAPABILITY,
        Reason.UNSUPPORTED_PLATFORM,
        Reason.ORIGINAL_FASTER,
        Reason.OWNERSHIP_CONFLICT,
    }
)


def _block_already_patched(block: _Block) -> bool:
    try:
        snapshot = block.status()
    except Exception:  # noqa: BLE001 — third-party status probe must fail closed
        return False
    if getattr(snapshot, "active", False):
        return True
    return bool(getattr(snapshot, "tested", False)) and (
        getattr(snapshot, "reason", None) in _DELEGATING_PATCHED_REASONS
    )


def _live_owned_tokens(
    tokens: tuple[tuple[ref[Any], ref[Any]], ...],
) -> dict[int, Any]:
    owned: dict[int, Any] = {}
    for blk_ref, patch_ref in tokens:
        blk = blk_ref()
        patch = patch_ref()
        if blk is not None and patch is not None and blk._owns_patch(patch):
            owned[id(blk)] = patch
    return owned


def _safe_unpatch(
    label: str,
    unpatch: Callable[[], object],
    expected: dict[int, Any] | None = None,
) -> tuple[object | None, bool]:
    try:
        if expected:
            with _ExpectedUnpatch(expected):
                return unpatch(), True
        return unpatch(), True
    except Exception as error:  # noqa: BLE001 — isolate third-party unpatch failure
        _logger.warning(
            "Could not deactivate tinyfused %s: %s",
            label,
            _safe_error_detail(error),
        )
        return None, False


def _unpatch_activated_block(record: _ActivatedBlock) -> bool:
    """Attempt to unpatch an auto-owned block; return True to retain for retry."""
    if record.tokens:
        owned = _live_owned_tokens(record.tokens)
        if not owned:
            return False
        _safe_unpatch(record.label, record.unpatch, owned)
        return bool(_live_owned_tokens(record.tokens))
    result, ok = _safe_unpatch(record.label, record.unpatch)
    return (not ok) or getattr(result, "reason", None) is Reason.OWNERSHIP_CONFLICT


def _unpatch_activated_records(records: list[_ActivatedBlock]) -> None:
    retained: list[_ActivatedBlock] = []
    for record in reversed(records):
        if _unpatch_activated_block(record):
            retained.append(record)
    if retained:
        retained.reverse()
        with _AUTO_BLOCKS_LOCK:
            _AUTO_ACTIVATED_BLOCKS.extend(retained)


class _AfterExec:
    def __init__(self, loader: Loader, finder: _AutoFinder, name: str) -> None:
        self._loader = loader
        self._finder = finder
        self._name = name

    def __getattr__(self, name: str) -> Any:
        return getattr(self._loader, name)

    def as_loader(self) -> Loader:
        """Return this wrapper as the loader it stands in for (importlib duck-types)."""
        return cast(Loader, self)

    def create_module(self, spec: ModuleSpec) -> ModuleType | None:
        spec.loader = self._loader
        try:
            return self._loader.create_module(spec)
        finally:
            spec.loader = self.as_loader()

    def exec_module(self, module: ModuleType) -> None:
        if module.__spec__ is not None and module.__spec__.loader is self.as_loader():
            module.__spec__.loader = self._loader
        if module.__loader__ is self.as_loader():
            module.__loader__ = self._loader
        self._loader.exec_module(module)
        if isinstance(self._loader, LazyLoader) and type(module) is _LazyModule:
            spec = ModuleType.__getattribute__(module, "__spec__")
            self._finder.wrap_lazy_loader(spec, self._name)
        else:
            self._finder.after_exec(self._name, sys.modules.get(self._name, module))


class _AutoFinder:
    _tinyfused_auto_finder = True

    def __init__(
        self,
        callbacks: dict[str, list[_BlockCallback]],
        native: dict[str, _NativeCallback],
    ) -> None:
        self._pending = callbacks
        self._native = native
        self._lock = RLock()
        self._disabled = False
        self._watched_modules: list[
            tuple[ref[ModuleType], type[ModuleType], type[ModuleType]]
        ] = []
        self._deferred_cleanups: list[
            tuple[ref[ModuleType], tuple[Callable[[], None], ...]]
        ] = []
        self._deferred_owners = _DeferredOwnerRegistry()
        self._activated_blocks: list[_ActivatedBlock] = []
        self._find_spec: _FindSpec = _private("_find_spec")

    def find_spec(
        self,
        name: str,
        path: list[str] | None = None,
        target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        spec = self._find_spec(name, path, target)
        if (
            self._disabled
            or spec is None
            or target is not None
            or spec.loader is None
            or not (name in self._pending or self._watches_native(name))
            or not hasattr(spec.loader, "exec_module")
            or not hasattr(spec.loader, "create_module")
        ):
            return spec
        # A finder can reuse its spec or loader.
        wrapped = copy(spec)
        wrapped.loader = _AfterExec(spec.loader, self, name).as_loader()
        return wrapped

    def _watches_native(self, name: str) -> bool:
        return (
            not self._disabled and name in self._native and _suites.tested_watch(name)
        )

    def patch(self, name: str) -> None:
        if self._disabled or sys.modules.get(name) is None:
            return
        with self._lock:
            callbacks = self._pending.pop(name, [])
        for cb in callbacks:
            self._activate_block(cb)

    def _activate_block(self, cb: _BlockCallback) -> None:
        already_patched = _block_already_patched(cb.block)
        with _InstallObserver() as observed:
            try:
                result = cb.block.patch()
            except Exception as error:  # noqa: BLE001 — isolate block activation failure
                _logger.warning("Could not activate tinyfused %s: %s", cb.label, error)
                return
        if cb.unpatch is None or not getattr(result, "applied", False):
            return
        if observed.seen_block:
            if not observed.created:
                return
            tokens = tuple((ref(blk), ref(patch)) for blk, patch in observed.created)
        elif already_patched:
            return
        else:
            tokens = ()
        self._record_activated_block(_ActivatedBlock(cb.label, cb.unpatch, tokens))

    def _record_activated_block(self, record: _ActivatedBlock) -> None:
        with self._lock:
            unpatch_now = self._disabled
            if not unpatch_now:
                self._activated_blocks.append(record)
        if unpatch_now:
            _unpatch_activated_records([record])

    def _make_watched_type(
        self,
        name: str,
        original_type: type[ModuleType],
        generation: int,
    ) -> tuple[type[ModuleType], Callable[[str | None], bool]]:
        background_done = False
        ready: set[str] = set()
        finder = self

        def activate(attr: str | None = None) -> bool:
            nonlocal background_done
            if finder._disabled:
                return False
            if attr is None:
                if not background_done:
                    background_done = self.patch_native(name, generation)
                return background_done
            if attr not in ready and self.patch_native(name, generation, (name, attr)):
                ready.add(attr)
            return attr in ready

        class WatchedModule(original_type):  # type: ignore[valid-type, misc]
            _tinyfused_watch = (self, activate)

            def __getattribute__(self, attr: str) -> Any:
                if (
                    not finder._disabled
                    and not attr.startswith("_")
                    and attr not in ready
                    and not ACTIVATING.get()
                    and not _import_in_progress(name)
                ):
                    activate(attr)
                return original_type.__getattribute__(self, attr)

        return WatchedModule, activate

    def _prune_dead_watched_locked(self) -> None:
        self._watched_modules[:] = [
            item for item in self._watched_modules if item[0]() is not None
        ]

    def _make_watched_ref(self, module: ModuleType) -> ref[ModuleType]:
        finder_ref = ref(self)

        def _on_watched_unload(_dead: ref[ModuleType]) -> None:
            finder = finder_ref()
            if finder is not None:
                with finder._lock:
                    finder._prune_dead_watched_locked()

        return ref(module, _on_watched_unload)

    def _rollback_watched(
        self,
        module: ModuleType,
        watched_entry: tuple[ref[ModuleType], type[ModuleType], type[ModuleType]],
    ) -> None:
        _mod_ref, original_type, watched_type = watched_entry
        with self._lock:
            if watched_entry in self._watched_modules:
                self._watched_modules.remove(watched_entry)
            self._prune_dead_watched_locked()
        if type(module) is watched_type:
            try:
                module.__class__ = original_type
            except TypeError:
                pass

    def _publish(self, name: str, module: ModuleType, generation: int) -> None:
        original_type = type(module)
        watched_type, activate = self._make_watched_type(
            name, original_type, generation
        )
        watched_entry = (self._make_watched_ref(module), original_type, watched_type)
        with self._lock:
            self._prune_dead_watched_locked()
            if self._disabled or self._watched_activation(module) is not None:
                return
            module.__class__ = watched_type
            self._watched_modules.append(watched_entry)
        try:
            if self._disabled:
                self._rollback_watched(module, watched_entry)
                return
            self._record_deferred_cleanups(
                module,
                _defer_class_loaders(name, module, activate, self._deferred_owners),
            )
        except BaseException:
            self._rollback_watched(module, watched_entry)
            raise

    def _record_deferred_cleanups(
        self, module: ModuleType, cleanups: list[Callable[[], None]]
    ) -> None:
        if not cleanups:
            return
        callbacks = tuple(cleanups)
        finder_ref = ref(self)
        record: list[tuple[ref[ModuleType], tuple[Callable[[], None], ...]]] = []

        def _on_module_unload(_dead: ref[ModuleType]) -> None:
            finder = finder_ref()
            if finder is not None:
                with finder._lock:
                    if record and record[0] in finder._deferred_cleanups:
                        finder._deferred_cleanups.remove(record[0])
                    finder._prune_dead_watched_locked()
            for cancel in callbacks:
                cancel()

        entry = (ref(module, _on_module_unload), callbacks)
        record.append(entry)
        with self._lock:
            run_now = callbacks if self._disabled else ()
            if not self._disabled:
                self._deferred_cleanups.append(entry)
        for cancel in run_now:
            cancel()

    def _restore_find_spec(self) -> None:
        current = _private("_find_spec")
        if (
            getattr(current, "__self__", None) is self
            and getattr(current, "__func__", None) is type(self).find_spec
        ):
            _bootstrap._find_spec = self._find_spec  # type: ignore[attr-defined]

    @staticmethod
    def _restore_watched_modules(
        watched: list[tuple[ref[ModuleType], type[ModuleType], type[ModuleType]]],
    ) -> None:
        for mod_ref, original_type, watched_type in watched:
            mod = mod_ref()
            if mod is not None and type(mod) is watched_type:
                try:
                    mod.__class__ = original_type
                except TypeError:
                    pass

    def deactivate(self, *, unpatch_blocks: bool = True) -> None:
        """Undo TinyFused's own import hooks without clobbering third-party hooks."""
        with self._lock:
            self._disabled = True
            self._pending.clear()
            watched = list(self._watched_modules)
            self._watched_modules.clear()
            deferred = list(self._deferred_cleanups)
            self._deferred_cleanups.clear()
            blocks = list(self._activated_blocks)
            self._activated_blocks.clear()
        self._restore_find_spec()
        for _mod_ref, callbacks in deferred:
            for cancel in callbacks:
                cancel()
        self._restore_watched_modules(watched)
        if unpatch_blocks:
            _unpatch_activated_records(blocks)
        elif blocks:
            with _AUTO_BLOCKS_LOCK:
                _AUTO_ACTIVATED_BLOCKS.extend(blocks)

    def _watched_activation(self, module: ModuleType) -> Callable[[], bool] | None:
        owner, activate = getattr(type(module), "_tinyfused_watch", (None, None))
        return cast("Callable[[], bool]", activate) if owner is self else None

    def _try_publish(self, name: str, module: ModuleType, generation: int) -> None:
        try:
            # One route owns an import event, including all of its retries.
            if not self._disabled and self._watched_activation(module) is None:
                self._publish(name, module, generation)
        except Exception as error:  # noqa: BLE001 — export watch failure must not break import
            _logger.warning("Could not watch tinyfused exports for %s: %s", name, error)

    def _activate_loaded(self, name: str, module: ModuleType, generation: int) -> None:
        if activate := self._watched_activation(module):
            activate()
        else:
            self.patch_native(name, generation)

    def schedule(self, name: str, generation: int, native_only: bool = False) -> None:
        try:
            Thread(
                target=self.patch_after_in_progress_import,
                args=(name, generation, native_only),
                daemon=True,
            ).start()
        except Exception as error:  # noqa: BLE001 — thread spawn failure must not break import
            _logger.warning(
                "Could not schedule tinyfused hooks for %s: %s", name, error
            )

    def after_exec(self, name: str, module: ModuleType) -> None:
        if self._disabled:
            return
        if self._watches_native(name):
            generation = monotonic_ns()
            self._try_publish(name, module, generation)
            self.schedule(name, generation, native_only=True)
        self.patch(name)

    def patch_native(
        self, name: str, generation: int, export: tuple[str, str] | None = None
    ) -> bool:
        if self._disabled:
            return False
        activate = self._native[name]
        context = ACTIVATING.set(True)
        try:
            return activate(generation, export)
        except Exception as error:  # noqa: BLE001 — isolate native hook failure
            _logger.warning(
                "Could not activate tinyfused native hooks for %s: %s", name, error
            )
            return False
        finally:
            ACTIVATING.reset(context)

    def wrap_lazy_loader(self, spec: ModuleSpec, name: str) -> None:
        if spec.loader is not None and not isinstance(spec.loader, _AfterExec):
            spec.loader = _AfterExec(spec.loader, self, name).as_loader()

    def patch_if_loaded(self, name: str, generation: int) -> None:
        module = sys.modules.get(name)
        if module is None:
            return
        # A normal attribute read would run a LazyLoader module's body.
        spec = ModuleType.__getattribute__(module, "__dict__").get("__spec__")
        if getattr(spec, "_initializing", False):
            return
        if spec is not None and type(module) is _LazyModule:
            self.wrap_lazy_loader(spec, name)
        else:
            self.patch(name)
            if self._watches_native(name):
                if callable(_private("_get_module_lock")):
                    self._try_publish(name, module, generation)
                # Previously captured exports bypass WatchedModule. The original
                # has finished importing, so install its materialized hooks now.
                self._activate_loaded(name, module, generation)

    def patch_after_in_progress_import(
        self, name: str, generation: int, native_only: bool
    ) -> None:
        # Wait on the existing import without initiating an import or blocking
        # the thread that may be halfway through executing the original.
        for parent in _import_chain(name):
            _private("_lock_unlock_module")(parent)
        if self._disabled:
            return
        if native_only:
            if (module := sys.modules.get(name)) is not None:
                self._activate_loaded(name, module, generation)
        else:
            self.patch_if_loaded(name, generation)


def _activation_callbacks() -> dict[str, list[_BlockCallback]]:
    parse_env()
    callbacks: dict[str, list[_BlockCallback]] = defaultdict(list)
    for entry in _entry_points():
        try:
            block: _Block = entry.load()
            callbacks[block.original_import].append(
                _BlockCallback(
                    f"block {entry.name}",
                    block,
                    _resolve_block_unpatch(entry, block),
                )
            )
        except Exception as error:  # noqa: BLE001 — isolate broken entry point
            _logger.warning("Could not load tinyfused block %s: %s", entry.name, error)
    return callbacks


_ACTIVE_FINDERS: list[Any] = globals().get("_ACTIVE_FINDERS", [])
_ACTIVE_FINDER: Any = globals().get("_ACTIVE_FINDER")
_AUTO_ACTIVATED_BLOCKS: list[_ActivatedBlock] = globals().get(
    "_AUTO_ACTIVATED_BLOCKS", []
)
_AUTO_BLOCKS_LOCK: RLock = globals().get("_AUTO_BLOCKS_LOCK") or RLock()


def _after_fork_child() -> None:
    global _AUTO_BLOCKS_LOCK
    _AUTO_BLOCKS_LOCK = RLock()
    for finder in list(_ACTIVE_FINDERS):
        finder._lock = RLock()
        finder._deferred_owners.reset_lock()
    active = _ACTIVE_FINDER
    if active is not None:
        active._lock = RLock()
        active._deferred_owners.reset_lock()


if not globals().get("_fork_registered") and hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_child)
    _fork_registered = True


def _pop_carried_blocks() -> list[_ActivatedBlock]:
    with _AUTO_BLOCKS_LOCK:
        carried = list(_AUTO_ACTIVATED_BLOCKS)
        _AUTO_ACTIVATED_BLOCKS.clear()
    return carried


def _deactivate_all_finders(*, unpatch_blocks: bool = True) -> None:
    global _ACTIVE_FINDER
    carried = _pop_carried_blocks() if unpatch_blocks else []
    finders = list(_ACTIVE_FINDERS)
    _ACTIVE_FINDERS.clear()
    if _ACTIVE_FINDER is not None and _ACTIVE_FINDER not in finders:
        finders.append(_ACTIVE_FINDER)
    _ACTIVE_FINDER = None
    seen: set[int] = set()
    for finder in reversed(finders):
        seen.add(id(finder))
        finder.deactivate(unpatch_blocks=unpatch_blocks)
    _deactivate_chained_finders(seen, unpatch_blocks=unpatch_blocks)
    if carried:
        _unpatch_activated_records(carried)


def _deactivate_chained_finders(seen: set[int], *, unpatch_blocks: bool = True) -> None:
    while True:
        current = _private("_find_spec")
        owner = getattr(current, "__self__", None)
        if (
            owner is None
            or id(owner) in seen
            or not getattr(owner, "_tinyfused_auto_finder", False)
            or getattr(current, "__func__", None) is not type(owner).find_spec
        ):
            break
        seen.add(id(owner))
        owner.deactivate(unpatch_blocks=unpatch_blocks)


def _uninstall() -> None:
    global _installed
    _deactivate_all_finders(unpatch_blocks=True)
    _installed = False


def _install() -> None:
    global _ACTIVE_FINDER
    _deactivate_all_finders(unpatch_blocks=False)
    callbacks = _activation_callbacks()
    native = _suites.upstream_callbacks()
    if not callbacks and not native:
        return

    names = dict.fromkeys((*callbacks, *native))
    finder = _AutoFinder(callbacks, native)
    _ACTIVE_FINDERS.append(finder)
    _ACTIVE_FINDER = finder
    missing = _import_api_missing()
    if missing:
        _logger.warning(
            "tinyfused.auto cannot watch imports on Python %s (importlib._bootstrap lacks %s); "
            "activating only originals that are already imported. Call each block's patch() "
            "after importing its original.",
            sys.version.split()[0],
            ", ".join(missing),
        )
        for name in names:
            finder.patch_if_loaded(name, monotonic_ns())
        return
    # Wrap resolution itself so importlib traverses the finder chain once,
    # including when every finder reports a miss.
    _bootstrap._find_spec = finder.find_spec  # type: ignore[attr-defined]
    for name in names:
        generation = monotonic_ns()
        # Read the lock first so an import finishing between these checks is
        # seen either as in progress or as a fully loaded module.
        if _import_in_progress(name):
            finder.schedule(name, generation)
        else:
            finder.patch_if_loaded(name, generation)


if not globals().get("_installed"):
    _install()
    _installed = True
