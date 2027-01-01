# SPDX-License-Identifier: MIT
"""Stateless and backend-parameterized drop-in helpers shared by Metal and CUDA.

Per-backend mutable state (``_BACKEND``, ``_TOTALS``, ``_ENGINE_STATS``,
``_INTENTS``, ``_CURRENT_ROUTE``, ``_ROUTE_TALLY``, ``_SHADOW_ORIGINAL``,
``_AUTO_UPSTREAM``, ``_AUTO_EXPORT``, ``_AWAITED``, ``_REQUEST``,
``_LOAD_REFERENCE``, ``_PART_OF_ANOTHER``) is bound onto each backend's
``_dropin`` module via :func:`bind_backend_module`, while ``run_accelerated``
stays defined directly in each byte-identical backend ``_dropin.py``.
"""

from __future__ import annotations

import gc
import hashlib
import importlib
import importlib.util
import inspect
import os
import re
import sys
import threading
from collections.abc import (
    Callable,
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
    Sequence,
)
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass, replace
from functools import cached_property, partial, partialmethod, update_wrapper, wraps
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FunctionType, ModuleType
from typing import Any, ClassVar, NoReturn, TypeVar, cast
from weakref import WeakSet, ref

from tinyfused_runtime import _env, _native_hooks, _release_trial, _verify
from tinyfused_runtime._categories import CATEGORIES
from tinyfused_runtime._gradients import as_recorded, recorded
from tinyfused_runtime._model_watch import follow_loaded_torch
from tinyfused_runtime._models import UNCOMPARED, Reason, Status
from tinyfused_runtime._native import clear_card_error
from tinyfused_runtime._native_hooks import (
    TESTED,
    explicit_reason,
    needs_name,
)
from tinyfused_runtime._native_hooks import (
    distribution_version as _distribution_version,
)
from tinyfused_runtime._native_intent import (
    ACTIVATING,
    INTENTS,
    NativeIntent,
    named_targets,
)
from tinyfused_runtime._native_loaders import (
    ClassLoaderPatch,
    InPlacePatch,
    after_import,
    importable,
)
from tinyfused_runtime._protocols import BackendModule

INSTALLED = "installed"
STANDALONE = "standalone"
UNINSTALLED = "uninstalled"
NOT_INSTALLED = "not installed"
DISABLED = "disabled: TINYFUSED_DISABLE"

_MISSING = object()
_Method = Callable[..., Any]
_MethodFactory = Callable[[_Method], _Method]
_Target = tuple[str, str, str, _MethodFactory]

HF_LOAD_OPTIONS = (
    "cache_dir",
    "local_files_only",
    "token",
    "revision",
    "trust_remote_code",
    "device_map",
    "device",
    "torch_dtype",
    "dtype",
    "low_cpu_mem_usage",
)

# Rows the native Moonshine beam search runs per clip, and its self-attention cache.
MOONSHINE_MAX_BEAMS = 8
MOONSHINE_MAX_TOKENS = 511
_EARLY_STOPPING = {False: 0, True: 1, "never": 2}


def under(module: str, root: str) -> bool:
    return module == root or module.startswith(root + ".")


@dataclass(frozen=True)
class Hook:
    """How one engine plugs into its original library."""

    _backend: ClassVar[str] = ""

    upstreams: tuple[str, ...]
    block_ids: tuple[str, ...]
    unsupported: str = ""

    @classmethod
    def registered(cls, engine: str, *, unsupported: str = "") -> Hook | None:
        """Leave the engine standalone if the installed runtime predates its hook."""
        upstreams = _native_hooks.upstreams_for(engine, cls._backend)
        return cls(upstreams, (engine,), unsupported) if upstreams else None

    @property
    def tested(self) -> dict[str, tuple[str, tuple[str, ...]]]:
        """Return tested distribution metadata for each supported upstream."""
        return {name: TESTED[name] for name in self.upstreams if name in TESTED}

    def upstream_for(self, module: str) -> str:
        return next((name for name in self.upstreams if under(module, name)), module)


class AttrPatch:
    """Replace one attribute in place and restore exactly what was there.

    An attribute the owner only inherited is deleted on restore instead of
    being shadowed, and a ``classmethod`` or ``staticmethod`` is put back as
    the same descriptor object.
    """

    _stacks: dict[tuple[int, str], list[AttrPatch]] = {}
    _stacks_lock = threading.Lock()

    def __init__(
        self,
        owner: Any,
        name: str,
        value: Any,
        *,
        ordinary_class: bool = False,
        namespace: dict[str, Any] | None = None,
    ) -> None:
        self.owner = owner
        self.name = name
        self._namespace = namespace
        self._class_owner = ordinary_class
        self._class_attrs = (
            type.__getattribute__(owner, "__dict__") if self._class_owner else None
        )
        self._original = self._attributes().get(name, _MISSING)
        self._value = value
        self._stack_key = (id(owner), name)

    def _attributes(self) -> Mapping[str, Any]:
        if self._class_attrs is not None:
            return cast("Mapping[str, Any]", self._class_attrs)
        if self._namespace is not None:
            return self._namespace
        if isinstance(self.owner, ModuleType):
            return cast(
                "Mapping[str, Any]", ModuleType.__getattribute__(self.owner, "__dict__")
            )
        return cast("Mapping[str, Any]", vars(self.owner))

    def _write(self, value: Any) -> None:
        if self._namespace is not None:
            if value is _MISSING:
                del self._namespace[self.name]
            else:
                self._namespace[self.name] = value
        elif self._class_owner:
            if value is _MISSING:
                type.__delattr__(self.owner, self.name)
            else:
                type.__setattr__(self.owner, self.name, value)
        elif value is _MISSING:
            delattr(self.owner, self.name)
        else:
            setattr(self.owner, self.name, value)

    def _pop_stack(self) -> bool:
        """Remove this patch from its owner/name stack; return True if superseded above."""
        with AttrPatch._stacks_lock:
            stack = AttrPatch._stacks.get(self._stack_key)
            if stack is None or self not in stack:
                return False
            idx = stack.index(self)
            if idx < len(stack) - 1:
                above = stack[idx + 1]
                if above._original is self._value:
                    above._original = self._original
                stack.pop(idx)
                return True
            stack.pop(idx)
            if not stack:
                AttrPatch._stacks.pop(self._stack_key, None)
            return False

    def apply(self) -> None:
        """Write the prepared replacement."""
        if self._namespace is None:
            with AttrPatch._stacks_lock:
                stack = AttrPatch._stacks.setdefault(self._stack_key, [])
                if self not in stack:
                    stack.append(self)
        self._write(self._value)

    def restore(self) -> None:
        """Undo the patch; safe to call more than once and in any uninstall order."""
        if self._namespace is None and self._pop_stack():
            return
        if self._attributes().get(self.name, _MISSING) is not self._value:
            return
        self._write(self._original)


class ItemPatch:
    """Replace one mapping item in place and restore exactly what was there."""

    def __init__(
        self, owner: Any, key: Any, value: Any, *, deferred: bool = False
    ) -> None:
        self.owner = owner
        self.key = key
        self._original = owner.get(key, _MISSING)
        self._value = value
        if not deferred:
            try:
                self.apply()
            except Exception:
                self.restore()
                raise

    def apply(self) -> None:
        """Write the prepared item."""
        self.owner[self.key] = self._value

    def restore(self) -> None:
        """Undo the patch; safe to call more than once."""
        if self.owner.get(self.key, _MISSING) is not self._value:
            return
        if self._original is _MISSING:
            self.owner.pop(self.key, None)
        else:
            self.owner[self.key] = self._original


_Patch = TypeVar("_Patch", bound=AttrPatch | InPlacePatch | ItemPatch)


def restore_all(actions: Iterable[Callable[[], None]]) -> None:
    error = None
    for restore in actions:
        try:
            restore()
        except Exception as exc:
            if error is None:
                error = exc
    if error is not None:
        raise error


def ordinary_owner(owner: Any) -> bool:
    """Accept class and module attributes served by ordinary mutation slots."""
    owner_type = type(owner)
    for base in (type, ModuleType):
        if issubclass(owner_type, base):
            if (
                base is type
                and inspect.getattr_static(owner_type, "__getattribute__")
                is not type.__getattribute__
            ):
                return False
            return all(
                inspect.getattr_static(owner_type, slot)
                is inspect.getattr_static(base, slot)
                for slot in ("__setattr__", "__delattr__")
            )
    return False


def ordinary_attribute(owner: Any, name: str) -> bool:
    """Check that the attribute has no custom mutation callback."""
    return ordinary_owner(owner) and not inspect.isdatadescriptor(
        inspect.getattr_static(type(owner), name, _MISSING)
    )


def prepare_attr_patch(owner: Any, name: str, replacement: Any) -> AttrPatch:
    """Prepare a callback-free attribute write for a locked commit."""
    if not ordinary_attribute(owner, name):
        raise TypeError(f"Cannot patch {name} with custom attribute mutation")
    return AttrPatch(owner, name, replacement, ordinary_class=isinstance(owner, type))


def instance_namespace(model: Any) -> dict[str, Any] | None:
    namespace = getattr(model, "__dict__", None)
    return cast("dict[str, Any]", namespace) if type(namespace) is dict else None


def _class_method(owner: Any, attribute: str) -> Any:
    return getattr(type(owner), attribute).__get__(owner, type(owner))


class _InstanceRoute:
    """A route held in one model's namespace.

    A deep copy or a pickle of the model gets the class's own (stock) method
    bound to the copy, never this route: the route calls the original model.
    """

    def __init__(self, owner: Any, attribute: str, routed: Callable[..., Any]) -> None:
        self._owner = owner
        self._attribute = attribute
        self._routed = routed
        update_wrapper(self, routed)
        self._tinyfused_route = id(self)  # a wrapper of the caller copies the attributes, but has another identity

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._routed(*args, **kwargs)

    def __reduce__(self) -> tuple[Any, tuple[Any, str]]:
        return (_class_method, (self._owner, self._attribute))


def _make_weak_sub_route(
    p_ref: Any, a_ref: Any, orig: Callable[..., Any], route_key: str
) -> Callable[..., Any]:
    @wraps(orig)
    def _weak_sub_route(*args: Any, **kwargs: Any) -> Any:
        parent_obj = p_ref()
        att_obj = a_ref()
        if parent_obj is None or att_obj is None:
            return orig(*args, **kwargs)
        return att_obj._sub_routes[route_key](*args, **kwargs)

    return _weak_sub_route


class _ModelAttachmentBase:
    _mod: ClassVar[BackendModule]

    def __init__(
        self,
        model: Any,
        key: str,
        record: dict[str, Any],
        native: Any,
        methods: Mapping[str, Callable[..., Any]],
        block_ids: tuple[str, ...],
        upstream: str,
        activation: Any,
    ) -> None:
        mod = self._mod
        self.native = native
        self.record = record
        self._activation = activation.child(record)
        if getattr(native, "closes_without_memory", False):
            self._activation.close_engine = native.close
        self._patches: list[AttrPatch] = []
        self._sub_routes: dict[str, Callable[..., Any]] = {}
        for name, value in ((key, self), ("tinyfused", record), *methods.items()):
            owner, attribute, namespace = self._target_slot(model, name)
            if name in methods:
                value = self._wrap_route(
                    model, owner, name, attribute, methods[name], block_ids, upstream
                )
            self._patches.append(
                mod.AttrPatch(owner, attribute, value, namespace=namespace)
            )

    @staticmethod
    def _target_slot(model: Any, name: str) -> tuple[Any, str, dict[str, Any]]:
        *parents, attribute = name.split(".")
        owner = model
        for parent in parents:
            owner = getattr(owner, parent)
        namespace = vars(owner)
        descriptor = inspect.getattr_static(type(owner), attribute, _MISSING)
        if type(namespace) is not dict or inspect.isdatadescriptor(descriptor):
            raise TypeError(f"Cannot attach an instance route to {attribute}")
        return owner, attribute, namespace

    def _wrap_route(
        self,
        model: Any,
        owner: Any,
        name: str,
        attribute: str,
        replacement: Callable[..., Any],
        block_ids: tuple[str, ...],
        upstream: str,
    ) -> _InstanceRoute:
        mod = self._mod
        orig_bound = getattr(owner, attribute)
        routed = mod._route(
            orig_bound,
            recorded(
                block_ids[0],
                owner,
                attribute,
                orig_bound,
                replacement,
                mod._SHADOW_ORIGINAL,
            ),
            block_ids,
            upstream,
            self._activation,
        )
        if owner is not model:
            # Keep only weak references to the parent model & attachment on child submodules
            # so retaining a child (e.g. model.get_encoder()) never pins the parent or native handle.
            self._sub_routes[name] = routed
            routed = _make_weak_sub_route(ref(model), ref(self), orig_bound, name)
        return _InstanceRoute(owner, attribute, routed)

    def apply(self) -> None:
        for patch in self._patches:
            patch.apply()

    def restore(self) -> None:
        self._activation.invalidate()
        self._mod.restore_patches(self._patches)

    # A deep copy or a pickle of the model carries no native state.
    def __deepcopy__(self, memo: dict[int, Any]) -> None:
        return None

    def __reduce__(self) -> tuple[Any, tuple[()]]:
        return (type(None), ())


class ActivationBase:
    """Own accelerated callables until revoked; running calls keep their own reference."""

    _mod: ClassVar[BackendModule]

    def __init__(self, record: dict[str, Any] | None = None) -> None:
        self._lock = threading.Lock()
        self._methods: dict[int, _Method] | None = {}
        self._next_index = 0
        self._children: WeakSet[ActivationBase] = WeakSet()
        self._record = record
        # Closes an engine that belongs to one model and keeps much memory of its own between calls.
        self.close_engine: Callable[[], None] | None = None

    def child(self, record: dict[str, Any]) -> Any:
        child = type(self)(record)
        with self._lock:
            if self._methods is None:
                child.invalidate()
            else:
                self._children.add(child)
        return child

    @property
    def active(self) -> bool:
        with self._lock:
            return self._methods is not None

    def add(self, method: _Method) -> int:
        with self._lock:
            if self._methods is None:
                return -1
            index = self._next_index
            self._next_index += 1
            self._methods[index] = method
            return index

    def discard(self, index: int) -> None:
        with self._lock:
            method = None if self._methods is None else self._methods.pop(index, None)
        self._mod._INTENTS.retain(method)

    def get(self, index: int) -> _Method | None:
        methods = self._methods
        return methods.get(index) if methods is not None and index >= 0 else None

    def invalidate(self) -> None:
        with self._lock:
            methods, self._methods = self._methods, None
            children = list(self._children)
            self._children.clear()
            if self._record is not None:
                self._record["active"] = False
        for child in children:
            child.invalidate()
        self._mod._INTENTS.retain(methods)


def accepted(fn: Callable[..., Any], options: Mapping[str, Any]) -> dict[str, Any]:
    params = inspect.signature(fn).parameters.values()
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return dict(options)
    names = {p.name for p in params}
    return {key: value for key, value in options.items() if key in names}


def missing_upstream(exc: ImportError, package: str) -> str | None:
    """Name the third-party module behind ``exc``, or None for an internal bug."""
    name = exc.name or ""
    root = name.split(".")[0]
    if not root or root in (package, "tinyfused_runtime"):
        return None
    return name


def restore_entry(package: str, name: str) -> _Method | None:
    module = sys.modules.get(f"{package}.engines.{name}")
    if module is None:
        return None
    attrs = vars(module)
    return cast("_Method | None", attrs.get("uninstall") or attrs.get("disable"))


def disabled(block_ids: tuple[str, ...]) -> bool:
    """Return whether ``TINYFUSED_DISABLE`` turns off any of ``block_ids``. A value that no one can read does."""
    raw = _env._raw_disable_env()
    if raw is None or raw == "0":
        return False
    if raw == "1":
        return True
    try:
        config = _env._config(raw, "0")
    except ValueError:
        return True
    return any(config.disabled(block) for block in block_ids)


def upstream_version(mod: BackendModule, distribution: str) -> str | None:
    """Return the installed version of an upstream distribution, or None."""
    return cast("str | None", mod._distribution_version(distribution))


def untested_upstream(mod: BackendModule, upstream: str) -> str | None:
    """Name the first version that the hook was not tested with, as ``doctor`` does."""
    if upstream not in TESTED:
        return f"untested upstream: {upstream}"
    if upstream in _native_hooks.CHECKED_BY_CONTENT:
        return None
    second = _native_hooks.UPSTREAM_PINS.get(upstream)
    for distribution, versions in filter(None, (TESTED[upstream], second)):
        found = mod._distribution_version(distribution)
        if found not in versions and not _release_trial.admit(mod._BACKEND, upstream, distribution, found, versions):
            return (
                f"untested upstream version: {distribution} {found or 'unknown'} "
                f"(tested: {', '.join(versions)})"
            )
    return None


def tested_upstream(mod: BackendModule, upstream: str) -> bool:
    return mod._untested_upstream(upstream) is None


def kept_out(mod: BackendModule, block_ids: tuple[str, ...]) -> bool:
    """Tell whether an installation has to leave out an engine because it is disabled."""
    return not mod._AWAITED.get() and mod.disabled(block_ids)


@contextmanager
def awaited(mod: BackendModule) -> Iterator[None]:
    token = mod._AWAITED.set(True)
    try:
        yield
    finally:
        mod._AWAITED.reset(token)


def available_tested_upstream(
    mod: BackendModule, upstream: str, block_ids: tuple[str, ...] = ()
) -> bool:
    """Check both import scope and the distribution contract before legacy patching."""
    return (
        mod._present(upstream)
        and not mod._kept_out(block_ids)
        and mod._tested_upstream(upstream)
    )


def eligible(
    mod: BackendModule, block_ids: tuple[str, ...], upstream: str, *, warn: bool = True, compared: bool = False
) -> bool:
    """Whether an engine may run. ``compared`` tells that its calls get a trial on an untested release."""
    if mod.disabled(block_ids):
        return False
    untested = mod._untested_upstream(upstream)
    if untested is None and not compared and (release := _release_trial.RELEASES.get((mod._BACKEND, upstream))):
        untested = f"{release} was not tested, and nothing compares the calls of this engine with the original"
    if untested is not None:
        if warn:
            mod.warn_load_fallback(block_ids[0], untested)
        return False
    return True


def legacy_install(mod: BackendModule, engine: str) -> Callable[[_Method], _Method]:
    """Apply the shared version gate before performing any legacy interception."""

    def decorate(install: _Method) -> _Method:
        signature = inspect.signature(install)

        @wraps(install)
        def run(*args: Any, **kwargs: Any) -> Any:
            suite_mod = importlib.import_module(f"{mod.__package__}._suite")
            options = signature.bind(*args, **kwargs).arguments
            hook = suite_mod.ENGINE_SPECS[engine].hook
            if hook is None:
                return False
            request = mod._request(engine, options)
            with mod._requested(engine, request):
                if not any(
                    mod.available_tested_upstream(name, hook.block_ids)
                    for name in hook.upstreams
                ):
                    return False
                result = install(*args, **kwargs)
            with mod._INTENTS.commit(engine, request) as allowed:
                if not allowed:
                    return False
                if result is not False:
                    mod._INTENTS.mark_installed(engine, True)
            return result

        return run

    return decorate


def engine_uninstall(mod: BackendModule, engine: str) -> Callable[[_Method], _Method]:
    """Cancel queued and in-flight installation before restoring a legacy hook."""

    def decorate(uninstall: _Method) -> _Method:
        @wraps(uninstall)
        def run() -> None:
            with mod._INTENTS.lock():
                mod._INTENTS.disable((engine,))
                uninstall()
                mod._INTENTS.mark_installed(engine, False)

        return run

    return decorate


class DropIns:
    """Install and uninstall the hooks of one backend suite."""

    _mod: ClassVar[BackendModule]

    def __init__(
        self, package: str, hooks: Mapping[str, Hook], engines: Sequence[str]
    ) -> None:
        self._package = package
        self._hooks = dict(hooks)
        self._engines = tuple(engines)
        self._intents = INTENTS[package.replace("_", "-")]
        self._waiting: dict[str, list[Callable[[], None]]] = {}

    def _expand_targets(self, items: Sequence[str]) -> list[str]:
        return list(
            dict.fromkeys(
                engine
                for name in items
                for engine in ((name,) if name in self._engines else CATEGORIES[name])
                if engine in self._engines
            )
        )

    def targets(self, targets: str | Sequence[str] | None) -> list[str]:
        """Return the selected engine names; raise ``KeyError`` for unknown ones."""
        if targets is None:
            return list(self._engines)
        items = named_targets(targets)
        unknown = [
            name
            for name in items
            if name not in self._engines and name not in CATEGORIES
        ]
        if unknown:
            from tinyfused_runtime._models import UnknownTargetError

            raise UnknownTargetError(
                f"Unknown {self._package} engine target(s): {', '.join(unknown)}. "
                f"Valid targets: {', '.join((*self._engines, *CATEGORIES))}"
            )
        return self._expand_targets(items)

    def _module(self, name: str) -> Any:
        return importlib.import_module(f"{self._package}.engines.{name}")

    def _entry(self, name: str, *attrs: str) -> Callable[..., Any]:
        module = self._module(name)
        for attr in attrs:
            fn: Callable[..., Any] | None = getattr(module, attr, None)
            if fn is not None:
                return fn
        raise AttributeError(f"{module.__name__} defines none of {', '.join(attrs)}")

    def _no_hook(self, name: str) -> str | None:
        hook = self._hooks.get(name)
        if hook is None:
            return STANDALONE
        if hook.unsupported:
            return f"unsupported: {hook.unsupported}"
        return None

    def _serving_upstreams(self, hook: Hook) -> list[str] | str:
        mod = self._mod
        present = [module for module in hook.upstreams if mod._present(module)]
        if not present:
            return f"skipped: {' or '.join(hook.upstreams)} not installed"
        serving = [module for module in present if mod._tested_upstream(module)]
        if not serving:
            return f"unsupported: {mod._untested_upstream(present[0])}"
        return serving

    def _upstream_precheck(
        self, name: str, hook: Hook, request: NativeIntent
    ) -> str | None:
        serving = self._serving_upstreams(hook)
        if isinstance(serving, str):
            return serving
        if not request.named and all(needs_name(name, module) for module in serving):
            return f"skipped: {explicit_reason(name)}"
        return None

    def _precheck(self, name: str, request: NativeIntent) -> str | None:
        status = self._no_hook(name)
        if status is not None:
            return status
        hook = self._hooks[name]
        if self._mod._AUTO_EXPORT.get() is None and self._mod._kept_out(hook.block_ids):
            return DISABLED
        return self._upstream_precheck(name, hook, request)

    def _cancel(self, name: str) -> None:
        for cancel in self._waiting.pop(name, ()):
            cancel()

    def _serving_modules(self, name: str) -> list[str]:
        mod = self._mod
        return [
            module
            for module in self._hooks[name].upstreams
            if mod._present(module) and mod._tested_upstream(module)
        ]

    def _await_original(self, name: str, request: NativeIntent) -> bool:
        """Leave the engine until the program imports one of its originals, unless already imported."""
        mod = self._mod
        self._cancel(name)
        serving = self._serving_modules(name)
        if mod._AUTO_UPSTREAM.get() is not None or any(
            module in sys.modules for module in serving
        ):
            return False

        def apply() -> None:
            if self._intents.get(name) is request:
                with mod._awaited():
                    status = self._apply(name, request)
                if status.startswith(("failed:", "unsupported:")):
                    mod.warn_load_fallback(name, status)

        self._waiting[name] = [after_import(module, apply) for module in serving]
        return True

    def _invoke_installer(self, name: str, request: NativeIntent) -> str | None:
        if self._await_original(name, request):
            return None
        mod = self._mod
        fn = self._entry(name, "install", "enable")
        with mod._requested(name, request):
            if fn(**accepted(fn, request.options)) is False:
                if mod.disabled(self._hooks[name].block_ids):
                    return DISABLED
                return "unsupported: no compatible upstream class is available"
        return None

    def _apply(self, name: str, request: NativeIntent) -> str:
        try:
            status = self._precheck(name, request) or self._invoke_installer(
                name, request
            )
            if status is not None:
                return status
        except ImportError as exc:
            missing = missing_upstream(exc, self._package)
            if missing is None:
                return f"failed: {type(exc).__name__}: {exc}"
            return f"skipped: {missing} not installed"
        except Exception as exc:
            return f"failed: {type(exc).__name__}: {exc}"
        with self._intents.commit(name, request) as allowed:
            if allowed:
                self._intents.mark_installed(name, True)
                self._mod.follow_loaded_torch()
                return INSTALLED
        return NOT_INSTALLED

    def install(
        self, targets: str | Sequence[str] | None, options: Mapping[str, Any]
    ) -> dict[str, str]:
        """Install each selected hook and return its status; never raises for one target."""
        selected = self.targets(targets)
        requests = self._intents.enable(selected, options, named_targets(targets))
        return {name: self._apply(name, requests[name]) for name in selected}

    def install_after_import(
        self,
        upstream: str,
        targets: Sequence[str],
        generation: int,
        export: tuple[str, str] | None = None,
    ) -> bool:
        mod = self._mod
        context = mod._AUTO_UPSTREAM.set(upstream)
        targeted = mod._AUTO_EXPORT.set(export)
        pending = False
        try:
            for name in targets:
                if intent := self._intents.for_import(name, generation):
                    status = self._apply(name, intent)
                    if status.startswith("failed:"):
                        mod.warn_load_fallback(name, status)
                    pending |= status == DISABLED or status.startswith(
                        ("failed:", "skipped:")
                    )
        finally:
            mod._AUTO_EXPORT.reset(targeted)
            mod._AUTO_UPSTREAM.reset(context)
        return not pending

    def _uninstall_one(self, name: str) -> str:
        mod = self._mod
        status = self._no_hook(name)
        if status is not None:
            return status
        self._cancel(name)
        was_active = self._intents.installed(name)
        if restore := restore_entry(self._package, name):
            try:
                restore()
            except Exception as exc:
                return f"failed: {type(exc).__name__}: {exc}"
        self._intents.mark_installed(name, False)
        mod._reset_engine_stats(name)
        return UNINSTALLED if was_active else NOT_INSTALLED

    def uninstall(self, targets: str | Sequence[str] | None) -> dict[str, str]:
        """Revert each selected hook; idempotent and safe without any original."""
        selected = self.targets(targets)
        with self._intents.lock():
            self._intents.disable(selected)
            done = {name: self._uninstall_one(name) for name in selected}
            left = (hook for name, hook in self._hooks.items() if self._intents.installed(name))
            _release_trial.keep(self._mod._BACKEND, chain.from_iterable(hook.upstreams for hook in left))
            return done

    def status(
        self,
        version: str,
        device_name: Callable[[], str | None] | None = None,
    ) -> dict[str, Status]:
        """Return live status snapshots for currently installed suite engines."""
        installed = [name for name in self._engines if self._intents.installed(name)]
        if not installed:
            return {}
        device = device_name() if device_name is not None else None
        return {
            name: self._mod._engine_status(name, self._hooks.get(name), version, device)
            for name in installed
        }


def publish_patches(
    restore_fn: Callable[[list[Any], int], None],
    owned: list[Any],
    planned: Iterable[Any],
) -> None:
    """Publish prepared writes and restore only the new entries on failure."""
    start = len(owned)
    try:
        for patch in planned:
            owned.append(patch)
            patch.apply()
    except Exception:
        with suppress(Exception):
            restore_fn(owned, start)
        raise


class LiveDevices(Sequence[str]):
    """Expose the added LoudKit device only while its hook is eligible."""

    def __init__(
        self, devices: tuple[str, ...], device: str, active: Callable[[], bool]
    ) -> None:
        self._stock = devices
        self._installed = (*devices, device)
        self._active = active

    def _values(self) -> tuple[str, ...]:
        return self._installed if self._active() else self._stock

    def __getitem__(self, index: Any) -> Any:
        return self._values()[index]

    def __repr__(self) -> str:
        return repr(self._values())

    def __iter__(self) -> Iterator[str]:
        return iter(self._values())

    def __len__(self) -> int:
        return len(self._values())


class LiveRegistry(MutableMapping[str, Any]):
    """Expose an added builder only while its execution device is visible."""

    def __init__(
        self,
        stock: dict[str, Any],
        device: str,
        builder: _Method,
        active: Callable[[], bool],
    ) -> None:
        self._stock = stock
        self._device = device
        self._builder = builder
        self._active = active
        self._added = True

    def _visible(self) -> bool:
        return self._added and self._device not in self._stock and self._active()

    def __getitem__(self, key: str) -> Any:
        if key == self._device and self._visible():
            return self._builder
        return self._stock[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._stock[key] = value

    def __delitem__(self, key: str) -> None:
        if key == self._device and self._visible():
            self._added = False
        else:
            del self._stock[key]

    def __iter__(self) -> Iterator[str]:
        yield from self._stock
        if self._visible():
            yield self._device

    def __len__(self) -> int:
        return len(self._stock) + int(self._visible())


def defining_class(owner: type, name: str) -> type | None:
    defining = next(base for base in owner.__mro__ if name in vars(base))
    return defining if InPlacePatch.supports(defining, name) else None


def optional_export(module: Any, name: str) -> Any:
    try:
        return getattr(module, name, None) if name else module
    except (AttributeError, ImportError, RuntimeError):
        # Lazy upstream exports can exist in the index but require extras.
        return None


@dataclass(frozen=True)
class _ResolvedMethod:
    owner: Any
    name: str
    descriptor: Any
    original: _Method
    in_place: bool
    defining_class: type | None

    def patch(
        self, factory: _MethodFactory
    ) -> AttrPatch | InPlacePatch | ClassLoaderPatch:
        if self.defining_class is not None:
            return ClassLoaderPatch(self.owner, self.defining_class, self.name, factory)
        if self.in_place:
            return InPlacePatch(self.owner, self.name, factory, deferred=True)
        method: Any = factory(self.original)
        if isinstance(self.descriptor, classmethod):
            method = classmethod(method)
        elif isinstance(self.descriptor, staticmethod):
            method = staticmethod(method)
        return prepare_attr_patch(self.owner, self.name, method)

    def unchanged(self) -> bool:
        return (
            inspect.getattr_static(self.owner, self.name, _MISSING) is self.descriptor
        )


def resolve_method(owner: Any, name: str, *, in_place: bool) -> _ResolvedMethod | None:
    if not ordinary_attribute(owner, name):
        return None
    descriptor = inspect.getattr_static(owner, name, _MISSING)
    if descriptor is _MISSING:
        return None
    original = (
        descriptor.__func__
        if isinstance(descriptor, (classmethod, staticmethod))
        else optional_export(owner, name)
    )
    if not callable(original):
        return None
    defining = (
        defining_class(owner, name)
        if in_place and isinstance(descriptor, classmethod)
        else None
    )
    return _ResolvedMethod(
        owner,
        name,
        descriptor,
        original,
        in_place and defining is None and InPlacePatch.supports(owner, name),
        defining,
    )


@dataclass
class _PreparedMethod:
    key: tuple[str, str, str]
    resolved: _ResolvedMethod
    patch: AttrPatch | InPlacePatch | ClassLoaderPatch
    registered: list[int]
    activation: Any
    ready: threading.Event
    published: bool = False

    def apply(self) -> bool:
        if not self.resolved.unchanged():
            return False
        try:
            self.patch.apply()
        except (AttributeError, TypeError):
            if isinstance(self.patch, AttrPatch) and (
                self.patch._attributes().get(self.patch.name) is not self.patch._value
            ):
                return False
            raise
        return True


def auto_background(mod: BackendModule) -> bool:
    return mod._AUTO_UPSTREAM.get() is not None and mod._AUTO_EXPORT.get() is None


def prepare_module(mod: BackendModule, name: str) -> ModuleType | None:
    upstream = mod._AUTO_UPSTREAM.get()
    if upstream is not None and not under(name, upstream):
        return None
    if not mod._auto_background():
        return importlib.import_module(name)
    module = sys.modules.get(name)
    if module is not None:
        spec = ModuleType.__getattribute__(module, "__dict__").get("__spec__")
        if not getattr(spec, "_initializing", False):
            return module
    return None


def optional_module(mod: BackendModule, name: str) -> ModuleType | None:
    try:
        return mod._prepare_module(name)
    except ImportError:
        return None


def _match_export_targets(
    eligible_targets: list[_Target], attribute: str
) -> list[_Target]:
    matches = [
        target for target in eligible_targets if (target[1] or target[2]) == attribute
    ]
    if matches and not matches[0][1]:
        # Module functions can cooperate, e.g. DeepFilterNet init and enhance.
        return [target for target in eligible_targets if target[0] == matches[0][0]]
    return matches


def targeted(mod: BackendModule, targets: Iterable[_Target]) -> list[_Target]:
    upstream = mod._AUTO_UPSTREAM.get()
    export = mod._AUTO_EXPORT.get()
    eligible_targets = (
        list(targets)
        if upstream is None
        else [target for target in targets if under(target[0], upstream)]
    )
    if export is None:
        return eligible_targets
    return _match_export_targets(eligible_targets, export[1])


def namespace_of(module: Any) -> Mapping[str, Any]:
    """Return what is in a module without triggering lazy imports."""
    try:
        return cast("Mapping[str, Any]", object.__getattribute__(module, "__dict__"))
    except AttributeError:
        return {}


def materialized_export(module: ModuleType, name: str) -> Any:
    namespace = namespace_of(module)
    if (found := namespace.get(name)) is not None:
        return found
    class_to_module = namespace.get("_class_to_module")
    if not isinstance(class_to_module, Mapping):
        return None
    sub = class_to_module.get(name)
    leaf = sys.modules.get(f"{module.__name__}.{sub}") if isinstance(sub, str) else None
    if leaf is None:
        return None
    leaf_dict = namespace_of(leaf)
    if getattr(leaf_dict.get("__spec__"), "_initializing", False):
        return None
    return leaf_dict.get(name)


def source_module(module: str, name: str) -> str:
    """Name the module whose import makes this export."""
    namespace = namespace_of(sys.modules.get(module))
    table = namespace.get("_class_to_module")
    sub = None
    if isinstance(table, Mapping) and name not in namespace:
        sub = table.get(name) or table.get(name.removesuffix("Fast"))
    return f"{module}.{sub}" if isinstance(sub, str) else module


def target_export(mod: BackendModule, module: ModuleType | None, name: str) -> Any:
    if module is None or not name:
        return module
    if mod._auto_background():
        return mod._materialized_export(module, name)
    return mod._optional_export(module, name)


def resolve_exports(
    mod: BackendModule, targets: list[_Target]
) -> dict[tuple[str, str], Any]:
    export = mod._AUTO_EXPORT.get()
    modules = {
        name: (
            sys.modules.get(export[0])
            if export and under(export[0], name)
            else mod._optional_module(name)
        )
        for name in dict.fromkeys(t[0] for t in targets)
    }
    return {
        (module, cls): mod._target_export(modules[module], cls)
        for module, cls in dict.fromkeys(target[:2] for target in targets)
    }


def route_stack_state(
    mod: BackendModule, activation: Any
) -> tuple[tuple[Any, ...], bool]:
    current = mod._CURRENT_ROUTE.get()
    prev: tuple[Any, ...] = current[2] if current and len(current) > 2 else ()
    return prev, any(e and e[0] is activation for e in prev)


def merge_outer_tally(
    outer_tally: list[Any] | None, rec_id: int, acc_delta: int, orig_delta: int
) -> None:
    if not outer_tally:
        return
    if len(outer_tally) <= 2 or outer_tally[2] is None or outer_tally[2] == rec_id:
        outer_tally[0] += acc_delta
        outer_tally[1] += orig_delta


def call_tracked_original(
    mod: BackendModule,
    original: _Method,
    activation: Any,
    upstream: str,
    prev: tuple[Any, ...],
    rec: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    if not (isinstance(rec, dict) and ("engine" in rec or "calls" in rec)):
        return original(*args, **kwargs)
    outer_tally = mod._ROUTE_TALLY.get()
    rec_id = id(rec)
    local_tally: list[Any] = [0, 0, rec_id]
    tally_tok = mod._ROUTE_TALLY.set(local_tally)
    entry: list[Any] = [activation]
    frame: list[Any] = [activation, upstream, (*prev, entry)]
    cur_tok = mod._CURRENT_ROUTE.set(frame)
    try:
        result = original(*args, **kwargs)
    finally:
        entry.clear()
        frame.clear()
        mod._CURRENT_ROUTE.reset(cur_tok)
        mod._ROUTE_TALLY.reset(tally_tok)
        acc_delta, orig_delta = local_tally[0], local_tally[1]
        local_tally.clear()
        merge_outer_tally(outer_tally, rec_id, acc_delta, orig_delta)
    if orig_delta == 0:
        mod.count_original(rec)
    return result


def dispatch_accelerated(
    mod: BackendModule,
    method: _Method,
    original: _Method,
    block_ids: tuple[str, ...],
    activation: Any,
    upstream: str,
    prev: tuple[Any, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    frame_run: list[Any] = (
        [activation, upstream, prev] if prev else [activation, upstream]
    )
    context = mod._CURRENT_ROUTE.set(frame_run)
    try:
        if (mod._BACKEND, upstream) in _release_trial.UNTESTED and not _release_trial.INSIDE.get():
            one = _release_trial.trial(
                mod._BACKEND, block_ids[0], upstream, original, args, mod._default_precision(block_ids[0]), activation
            )
            size = _release_trial.size((args, kwargs))
            twice = _release_trial.replayable(args, kwargs, (block_ids[0], upstream), original)
            if one is None or not twice or not one.covers(size):
                return _tried(mod, one, method, original, block_ids[0], activation, args, kwargs, twice, size)
        try:
            if not mod._ROUTE_TALLY.get() and mod._verify.SHADOW.enabled():
                if isinstance(method, mod._verify.VerifiedSetter):
                    mod._shadowed(
                        block_ids[0], method.observe, method.reference, args, kwargs
                    )
                    return None
                return mod._shadowed(block_ids[0], method, original, args, kwargs)
            return method(*args, **kwargs)
        except Exception as failure:
            clear_card_error()
            full = _out_of_memory(failure)
            if (
                not (full or _own_mistake(failure))
                # A method that draws random numbers draws others here, which are as good as the first.
                or not _release_trial.replayable(_release_trial.without_owner(args, original), kwargs)
            ):
                raise
            reason = MEMORY_FULL if full else f"{MISTAKE} ({type(failure).__name__}: {failure})"
        # Out of the handler, where nothing holds the tensors of the failed run any more.
        if full and _make_room(mod, activation):
            reason += ". This model stays with the original"
        mod.note_delegation(getattr(activation, "_record", None), reason)
        return shadow_original(mod, original, args, kwargs)
    finally:
        frame_run.clear()
        mod._CURRENT_ROUTE.reset(context)


MEMORY_FULL = "the kernels ran out of memory, and the original may need less"
_NO_MEMORY = re.compile(r"(?<!illegal )memory|outofmemory|alloc|newbuffer|pinned host|(?:failed|unable) to (?:reserve|upload)|\boom\b", re.IGNORECASE)


def _out_of_memory(failure: BaseException) -> bool:
    """Tell whether an accelerated path stopped because the device had no memory left."""
    from tinyfused_runtime import TinyfusedError

    if isinstance(failure, TinyfusedError):
        return _names_memory(failure)
    return "out of memory" in str(failure).lower() and _own_mistake(failure)  # PyTorch, in our code around the engine


MISTAKE = "a check of TinyFused failed"
_OWN_CODE = {"tinyfused", "tinyfused_runtime", "tinyfused_metal", "tinyfused_cuda", "torch", "numpy"} | sys.stdlib_module_names


def _own_mistake(failure: BaseException) -> bool:
    """Tell whether our code around an engine failed, and neither the engine, nor the original, nor code of the caller."""
    from tinyfused_runtime import TinyfusedError

    step, packages = failure.__traceback__, set()
    while step is not None:
        packages.add(str(step.tb_frame.f_globals.get("__name__")).partition(".")[0])
        step = step.tb_next
    return not isinstance(failure, TinyfusedError) and packages <= _OWN_CODE


def _names_memory(failure: BaseException) -> bool:
    # The engines have many words for it, and some only name the allocation that failed.
    text = str(failure)
    return not text.startswith("TINYFUSED_VERIFY_STRICT") and _NO_MEMORY.search(text) is not None


def or_original(mod: BackendModule, record: dict[str, Any] | None, attempt: Callable[[], Any], original: Callable[[], Any]) -> Any:
    """Return what ``attempt`` makes with an engine, or the answer of the original if that runs out of memory.

    For a method that the routes do not reach. ``attempt`` holds no code of the caller.
    """
    try:
        return attempt()
    except Exception as failure:
        clear_card_error()
        if not _names_memory(failure):
            raise
    _make_room(mod, None)
    mod.note_delegation(record, MEMORY_FULL)
    return original()


def _make_room(mod: BackendModule, activation: Any) -> bool:
    """Free memory for the original after an engine ran out of it. Tell whether that closed the engine."""
    close = getattr(activation, "close_engine", None)
    if close is not None:
        activation.invalidate()
        close()
    _empty_cache()
    return close is not None


def _empty_cache() -> None:
    """Give back what PyTorch keeps for later calls."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is None or not hasattr(torch, "cuda"):
        return
    torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def none_if_full(attempt: Callable[[], Any]) -> Any:
    """Return what ``attempt`` makes with an engine, or None if that runs out of memory."""
    try:
        return attempt()
    except Exception as failure:
        clear_card_error()
        if not _names_memory(failure):
            raise
    _empty_cache()
    return None


def _tried(
    mod: BackendModule,
    one: _release_trial.Trial | None,
    method: _Method,
    original: _Method,
    block: str,
    activation: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    twice: bool,
    size: int,
) -> Any:
    """Answer a call on an untested release of the upstream as the original does."""
    record: Any = getattr(activation, "_record", None)

    def uncompared() -> Any:
        mod.count_original(record)
        return shadow_original(mod, original, args, kwargs)

    if one is None:
        return uncompared()
    reason = one.refused
    if reason is None and not twice:
        reason = f"{one.release} was not tested, and a call that draws random numbers or changes its arguments cannot be compared"
    if reason is not None:
        return mod.delegate(record, original, reason, *args, **kwargs)
    setter = isinstance(method, mod._verify.VerifiedSetter)
    full: list[bool] = []

    def engine() -> Any:
        try:
            return (method.observe if setter else method)(*args, **kwargs)
        except Exception as failure:
            clear_card_error()
            if _out_of_memory(failure):
                full.append(True)
            raise

    def expected() -> Any:
        if full:
            _make_room(mod, activation)
        return shadow_original(mod, method.reference if setter else original, args, kwargs)

    unclear = one.unclear
    outer, tally = mod._ROUTE_TALLY.get(), [0, 0]
    scope = mod._ROUTE_TALLY.set(tally)
    try:
        answer = one.run(
            engine,
            expected,
            lambda: tally[0] > 0,
            partial(mod._default_precision, block),
            uncompared,
            size,
            _release_trial.padding(getattr(original, "__self__", args[0] if args else None), kwargs),
        )
    finally:
        mod._ROUTE_TALLY.reset(scope)
        if outer:
            outer[0] += tally[0]
            outer[1] += tally[1]
    if one.refused is not None:
        mod.warn_load_fallback(block, one.refused)
    if setter and (one.refused is not None or one.unclear != unclear):
        shadow_original(mod, original, args, kwargs)  # the engine wrote its answer into the object
    return None if setter else answer


def route_accepts(
    mod: BackendModule,
    activation: Any,
    index: int,
    block_ids: tuple[str, ...],
    upstream: str,
    ready: Callable[[], bool] | None,
) -> bool:
    _, suppressed = route_stack_state(mod, activation)
    return (
        (ready is None or ready())
        and activation.get(index) is not None
        and not mod._SHADOW_ORIGINAL.get()
        and not suppressed
        and mod._eligible(block_ids, upstream, warn=False, compared=True)
    )


def route(
    mod: BackendModule,
    original: _Method,
    accelerated: _Method,
    block_ids: tuple[str, ...],
    upstream: str,
    activation: Any,
    registered: list[int] | None = None,
    ready: Callable[[], bool] | None = None,
) -> _Method:
    index = activation.add(accelerated)
    if registered is not None:
        registered.append(index)

    @wraps(original)
    def routed(*args: Any, **kwargs: Any) -> Any:
        method = activation.get(index) if ready is None or ready() else None
        prev, suppressed = route_stack_state(mod, activation)
        if method is None or mod._SHADOW_ORIGINAL.get() or suppressed:
            return original(*args, **kwargs)
        if not mod._eligible(block_ids, upstream, compared=True):
            rec = getattr(activation, "_record", None)
            return call_tracked_original(
                mod, original, activation, upstream, prev, rec, args, kwargs
            )
        return dispatch_accelerated(
            mod, method, original, block_ids, activation, upstream, prev, args, kwargs
        )

    def accepts() -> bool:
        """Return whether a call that came now would get to the accelerated method."""
        return route_accepts(mod, activation, index, block_ids, upstream, ready)

    routed.accepts = accepts  # type: ignore[attr-defined]
    return routed


def engine_stat_locked(mod: BackendModule, engine: str) -> dict[str, Any]:
    stat = mod._ENGINE_STATS.get(engine)
    if stat is None:
        stat = {
            "accelerated": 0,
            "original": 0,
            "last_fallback_reason": None,
            "uncompared_card": None,
        }
        mod._ENGINE_STATS[engine] = stat
    return stat


def record_engine_call(
    mod: BackendModule, engine: str | None, kind: str, card: str | None = None
) -> None:
    if not engine:
        return
    with mod._TOTALS_LOCK:
        stat = engine_stat_locked(mod, engine)
        stat[kind] = stat.get(kind, 0) + 1
        if card:
            stat["uncompared_card"] = card


def record_engine_fallback(
    mod: BackendModule, engine: str | None, reason: str
) -> None:
    if not engine:
        return
    with mod._TOTALS_LOCK:
        engine_stat_locked(mod, engine)["last_fallback_reason"] = reason


def tally(
    mod: BackendModule, kind: str, record: dict[str, Any] | None = None
) -> None:
    with mod._TOTALS_LOCK:
        mod._TOTALS[kind] = mod._TOTALS.get(kind, 0) + 1
    scope = mod._ROUTE_TALLY.get()
    if not scope:
        return
    if (
        len(scope) > 2
        and scope[2] is not None
        and (record is None or id(record) != scope[2])
    ):
        return
    scope[kind == "original"] += 1


def shadow_original(
    mod: BackendModule,
    original: _Method,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    active: list[bool] = [True]
    token = mod._SHADOW_ORIGINAL.set(active)
    try:
        return original(*args, **kwargs)
    finally:
        active.clear()
        mod._SHADOW_ORIGINAL.reset(token)


def shadowed(
    mod: BackendModule,
    engine: str,
    method: _Method,
    original: _Method,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    precision: Callable[[], str | None] | None = None,
) -> Any:
    tally_buf = [0, 0]
    scope = mod._ROUTE_TALLY.set(tally_buf)
    try:
        return mod._verify.SHADOW.run(
            engine,
            lambda: method(*args, **kwargs),
            partial(shadow_original, mod, original, args, kwargs),
            lambda: bool(tally_buf) and tally_buf[0] > 0 and tally_buf[1] == 0,
            precision=precision or partial(mod._default_precision, engine),
        )
    finally:
        tally_buf.clear()
        mod._ROUTE_TALLY.reset(scope)


def part(mod: BackendModule, original: _Method, method: _Method, block: str, upstream: str, record: dict[str, Any]) -> _Method:
    """Route a method of a part of a model, which has no activation of its own."""

    @wraps(original)
    def call(*args: Any, **kwargs: Any) -> Any:
        if mod._SHADOW_ORIGINAL.get() or not mod._eligible((block,), upstream):
            return original(*args, **kwargs)
        if not _release_trial.replayable(args, kwargs):
            return method(*args, **kwargs)
        instead = partial(shadow_original, mod, original, args, kwargs)
        try:
            return or_original(mod, record, partial(method, *args, **kwargs), instead)
        except Exception as failure:
            if not _own_mistake(failure):
                raise
            reason = f"{MISTAKE} ({type(failure).__name__}: {failure})"
        mod.note_delegation(record, reason)
        return instead()

    call._tinyfused_route = id(call)  # type: ignore[attr-defined]
    return call


def verified(
    mod: BackendModule,
    engine: str,
    accelerated: _Method,
    original: _Method,
    precision: Callable[[], str | None],
) -> _Method:
    """Put a hook that bypasses ``_route`` under ``TINYFUSED_VERIFY``."""

    @wraps(accelerated)
    def call(*args: Any, **kwargs: Any) -> Any:
        if mod._SHADOW_ORIGINAL.get():
            return original(*args, **kwargs)
        if bool(mod._ROUTE_TALLY.get()) or not mod._verify.SHADOW.enabled():
            attempt = partial(accelerated, *args, **kwargs)
        else:
            attempt = partial(mod._shadowed, engine, accelerated, original, args, kwargs, precision)
        if not _release_trial.replayable(args, kwargs):
            return attempt()
        return or_original(mod, None, attempt, partial(shadow_original, mod, original, args, kwargs))

    return call


def new_record(mod: BackendModule, engine: str, **extra: Any) -> dict[str, Any]:
    """Build the ``model.tinyfused`` status record every drop-in publishes."""
    return {
        "engine": engine,
        "backend": mod._BACKEND,
        "active": True,
        "calls": {"accelerated": 0, "original": 0},
        **extra,
    }


def calls_dict(record: dict[str, Any]) -> dict[str, int]:
    return cast(
        dict[str, int],
        record.setdefault("calls", {"accelerated": 0, "original": 0}),
    )


def count_accelerated(mod: BackendModule, record: dict[str, Any] | None) -> None:
    """Count one call the native path completed. On an untested release a call that is only compared counts as that."""
    if mod._SHADOW_ORIGINAL.get():
        return
    kind = "compared" if _release_trial.INSIDE.get() else "accelerated"
    engine: str | None = None
    card: str | None = None
    if record is not None:
        calls = calls_dict(record)
        calls[kind] = calls.get(kind, 0) + 1
        engine = str(record.get("engine", "")) or None
        if card := mod.UNCOMPARED.get(engine or ""):
            record["uncompared_card"] = card
    mod._record_engine_call(engine, kind, card)
    mod._tally(kind, record)


def count_original(mod: BackendModule, record: dict[str, Any] | None) -> None:
    """Count one call the original served, without a fallback warning."""
    if mod._SHADOW_ORIGINAL.get():
        return
    engine: str | None = None
    if record is not None:
        calls_dict(record)["original"] += 1
        engine = str(record.get("engine", "")) or None
    mod._record_engine_call(engine, "original")
    mod._tally("original", record)


def _torch_is_compiling() -> bool:
    compiler = getattr(sys.modules.get("torch"), "compiler", None)
    fn = getattr(compiler, "is_compiling", None)
    return bool(fn()) if callable(fn) else False


def make_delegate(mod: BackendModule) -> Callable[..., Any]:
    def delegate(
        record: dict[str, Any] | None,
        original: _Method,
        reason: str,
        /,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Hand a call a gate rejected to the original: count it, warn once per reason."""
        if not _torch_is_compiling():
            mod.note_delegation(record, reason)
        original = as_recorded(original)
        route_var = getattr(mod, "_CURRENT_ROUTE", None)
        current = None if route_var is None else route_var.get()
        if not current:
            return original(*args, **kwargs)
        entry: list[Any] = [current[0]]
        prev = current[2] if len(current) > 2 else ()
        frame: list[Any] = [current[0], current[1], (*prev, entry)]
        token = route_var.set(frame)
        try:
            return original(*args, **kwargs)
        finally:
            entry.clear()
            frame.clear()
            route_var.reset(token)

    return delegate


def note_delegation(
    mod: BackendModule,
    record: dict[str, Any] | None,
    reason: str,
    *,
    warn: bool = True,
    engine: str | None = None,
) -> None:
    """Count one call handed to the original and warn the first time per reason."""
    if mod._SHADOW_ORIGINAL.get():
        return
    mod.count_original(record)
    if record is not None:
        record["last_fallback_reason"] = reason
        seen = record.setdefault("fallback_reasons", {})
        first = reason not in seen
        seen[reason] = seen.get(reason, 0) + 1
        engine = engine or str(record.get("engine", "tinyfused"))
    else:
        first, engine = True, engine or "tinyfused"
    if warn and first:
        mod.warn_load_fallback(engine, "unsupported upstream call", reason)
    mod._record_engine_fallback(engine, reason)


def autocast_enabled(torch: Any, tensor: Any) -> bool:
    """Check global and device autocast across supported Torch releases."""
    return device_autocast_enabled(torch, getattr(tensor, "device", None))


def device_autocast_enabled(torch: Any, placement: Any) -> bool:
    """Check autocast for code that has model placement but no input tensor."""
    if torch.is_autocast_enabled():
        return True
    device = getattr(placement, "type", None) or str(placement or "cpu").split(":")[0]
    if device == "cuda":
        return False
    try:
        return bool(torch.is_autocast_enabled(device))
    except TypeError:
        return device != "cpu" or bool(torch.is_autocast_cpu_enabled())


def inference_context(torch: Any, model: Any, tensor: Any) -> bool:
    """Check whether an inference-only kernel can preserve the call context."""
    return not (
        getattr(model, "training", False)
        or torch.is_grad_enabled()
        or autocast_enabled(torch, tensor)
    )


def config_flag(options: Mapping[str, Any], config: Any, name: str) -> bool:
    """Resolve nullable Transformers forward options through the model config."""
    value = options.get(name)
    return bool(getattr(config, name, False) if value is None else value)


def strided_tensor(torch: Any, tensor: Any) -> bool:
    """Check that the tensor can be passed through dense host conversion."""
    return isinstance(tensor, torch.Tensor) and tensor.layout == torch.strided


# For other settings a zero says something: max_time=0.0 stops a search at once.
_ZERO_IS_OFF = frozenset(
    {"no_repeat_ngram_size", "encoder_no_repeat_ngram_size", "min_length", "min_new_tokens", "top_k"}
    | {"diversity_penalty", "epsilon_cutoff", "eta_cutoff"}
)


def generation_settings_supported(config: Any, *handled: str) -> bool:
    """Reject nondefault generation settings the native decoder cannot honor."""
    try:
        defaults = vars(type(config)())
    except TypeError:
        return False
    # Transformers 5 keeps None for what nobody set. Files of earlier releases name these values, which do nothing.
    filled = getattr(type(config), "_get_default_generation_params", dict)()
    accepted_keys = {
        "bos_token_id",
        "pad_token_id",
        "eos_token_id",
        "decoder_start_token_id",
        "max_length",
        "max_new_tokens",
        "do_sample",
        "num_beams",
        "num_return_sequences",
        "forced_bos_token_id",
        "forced_eos_token_id",
        "transformers_version",
        *handled,
    }
    return all(
        name.startswith("_")
        or name in accepted_keys
        or value == defaults.get(name)
        or (defaults.get(name) is None and (value is False or value == {} or value == filled.get(name) or (name in _ZERO_IS_OFF and value == 0)))
        or (name == "use_cache" and value is True)
        for name, value in vars(config).items()
    )


def generation_options_rejected(options: Mapping[str, Any], *allowed: str) -> list[str]:
    """Name the options beyond native generation controls and the adapter's inputs."""
    return sorted(
        options.keys()
        - {"attention_mask", "num_beams", "do_sample", "max_new_tokens", *allowed}
    )


def switched_off(config: Any, options: Mapping[str, Any]) -> str | None:
    """Name a setting of the model that the call switches off with None, which the native decoders do not tell from a missing one."""
    limited = options.get("max_new_tokens") is not None
    return next(
        (
            name
            for name, value in options.items()
            if value is None and getattr(config, name, None) is not None and not (limited and name == "max_length")
        ),
        None,
    )


def generation_setting(
    config: Any, options: Mapping[str, Any], name: str, default: Any = None
) -> Any:
    """Return a generation option with the model's default applied."""
    value = options.get(name, getattr(config, name, None))
    return default if value is None else value


@dataclass(frozen=True)
class MoonshineSearch:
    """A Moonshine ``generate`` call the native decoder reproduces."""

    max_new_tokens: int
    num_beams: int
    length_penalty: float
    early_stopping: int


def moonshine_generation_rejected(
    config: Any, options: Mapping[str, Any]
) -> str | None:
    """Return why the native decoder cannot honor this request, or None."""
    rejected = generation_options_rejected(
        options,
        "input_values",
        "max_length",
        "decoder_start_token_id",
        "eos_token_id",
        "num_return_sequences",
        "length_penalty",
        "early_stopping",
    )
    if rejected:
        return f"generate options {rejected}"
    if config is not None and not generation_settings_supported(
        config, "length_penalty", "early_stopping"
    ):
        return "generation_config settings"
    return _moonshine_beam_settings_rejected(config, options)


def _moonshine_beam_settings_rejected(
    config: Any, options: Mapping[str, Any]
) -> str | None:
    if generation_setting(config, options, "do_sample", False):
        return "do_sample=True"
    sequences = generation_setting(config, options, "num_return_sequences", 1)
    if sequences != 1:
        return f"num_return_sequences={sequences}"
    beams = generation_setting(config, options, "num_beams", 1)
    if type(beams) is not int or beams < 1:
        return f"num_beams={beams}"
    if beams > MOONSHINE_MAX_BEAMS:
        return f"num_beams={beams} (native beam search runs 1..{MOONSHINE_MAX_BEAMS})"
    for name in ("forced_bos_token_id", "forced_eos_token_id"):
        if getattr(config, name, None) is not None:
            return name
    return None


def _moonshine_tokens_match(
    config: Any, options: Mapping[str, Any], start: int, eos: int
) -> bool:
    bos = getattr(config, "bos_token_id", start)
    decoder_start = generation_setting(config, options, "decoder_start_token_id", bos)
    effective_eos = options.get("eos_token_id", getattr(config, "eos_token_id", eos))
    return (
        type(decoder_start) is int
        and decoder_start == start
        and type(effective_eos) is int
        and effective_eos == eos
    )


def _moonshine_token_limit(config: Any, options: Mapping[str, Any]) -> int | str:
    limit = generation_setting(config, options, "max_new_tokens")
    prompt_tokens = 0
    if limit is None:
        limit = generation_setting(config, options, "max_length")
        kind = type(config)
        unset = options.get("max_length") is None and kind.__name__ == "GenerationConfig"
        prompt_tokens = 0 if unset and limit == kind().max_length else 1
    if limit is None:
        return 0
    if type(limit) is int and limit > prompt_tokens:
        return limit - prompt_tokens
    return "max_new_tokens or max_length"


def _validate_moonshine_beam_bounds(
    beams: int, limit: int, penalty: Any, early: Any
) -> str | None:
    if beams > 1:
        if limit == 0:
            return "max_new_tokens or max_length unset"
        if limit > MOONSHINE_MAX_TOKENS:
            return (
                "max_new_tokens or max_length beyond the native cache "
                f"({MOONSHINE_MAX_TOKENS} tokens)"
            )
        if type(penalty) not in (int, float) or not -1 <= penalty <= 4:
            return f"length_penalty={penalty!r}"
    if not any(early is key for key in (False, True)) and early != "never":
        return f"early_stopping={early!r}"
    return None


def moonshine_search(
    model: Any, options: Mapping[str, Any], start: int, eos: int
) -> MoonshineSearch | str:
    """Resolve a Moonshine ``generate`` call into a native search, or say why not."""
    config = getattr(model, "generation_config", None)
    if rejected := moonshine_generation_rejected(config, options):
        return rejected
    tokens = config if config is not None else getattr(model, "config", None)
    if not _moonshine_tokens_match(tokens, options, start, eos):
        return "decoder_start_token_id or eos_token_id"
    limit = _moonshine_token_limit(config, options)
    if isinstance(limit, str):
        return limit
    beams = generation_setting(config, options, "num_beams", 1)
    penalty = generation_setting(config, options, "length_penalty", 1.0)
    early = generation_setting(config, options, "early_stopping", False)
    if err := _validate_moonshine_beam_bounds(beams, limit, penalty, early):
        return err
    return MoonshineSearch(
        limit, beams, float(penalty) if beams > 1 else 1.0, _EARLY_STOPPING[early]
    )


def as_array(value: Any) -> Any:
    """Transfer an upstream tensor to host memory, or leave array inputs alone."""
    if hasattr(value, "detach"):
        host = value.detach().cpu()
        if str(host.dtype) == "torch.bfloat16":
            host = host.float()
        return host.numpy()
    return value


CHECKPOINT_WEIGHTS = (
    "*.safetensors",
    "*.safetensors.index.json",
    "pytorch_model*.bin",
    "pytorch_model.bin.index.json",
)


def cached_snapshot(
    repo_id: str,
    *,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    weights: tuple[str, ...] = CHECKPOINT_WEIGHTS,
) -> Path | None:
    """Return a cached snapshot holding ``config.json`` and root weights, or None."""
    from huggingface_hub import try_to_load_from_cache  # type: ignore[import-not-found]

    config = try_to_load_from_cache(
        repo_id, "config.json", cache_dir=cache_dir, revision=revision
    )
    if not isinstance(config, str):
        return None
    root = Path(config).parent
    if weights and not any(next(root.glob(pattern), None) for pattern in weights):
        return None
    return root


def snapshot_path(
    mod: BackendModule, ref: Any, model: Any, options: Mapping[str, Any]
) -> Path:
    """Resolve the checkpoint used by an upstream model to local files."""
    if not isinstance(ref, (str, Path)) or not str(ref):
        raise ValueError("expected a model ID or local checkpoint")
    path = Path(ref)
    if path.exists():
        return path
    config = getattr(model, "config", None)
    if config is None:
        config = getattr(getattr(model, "model", None), "config", None)
    revision = getattr(config, "_commit_hash", None) or options.get("revision")
    cache_dir = options.get("cache_dir")
    if cached := mod.cached_snapshot(str(ref), revision=revision, cache_dir=cache_dir):
        return cached
    from huggingface_hub import snapshot_download

    def fetch(*patterns: str) -> Path:
        return Path(
            snapshot_download(
                str(ref),
                revision=revision,
                cache_dir=cache_dir,
                local_files_only=options.get("local_files_only", False),
                token=options.get("token"),
                allow_patterns=["*.json", "*.model", "*.txt", *patterns],
                ignore_patterns=["*/*"],
            )
        )

    root = fetch("*.safetensors")
    if next(root.glob("*.safetensors"), None) is None:
        root = fetch("*.bin")
    return root


def _tfw_mod(mod: BackendModule) -> Any:
    return importlib.import_module(f"{mod.__package__}.tfw")


def write_cached_pack(
    mod: BackendModule, output: Path, pack: Callable[[Path], Any]
) -> Path:
    tfw = _tfw_mod(mod)
    with mod._PACK_LOCK:
        if not output.is_file() or not tfw.tfw_sidecar_path(output).is_file():
            with TemporaryDirectory(dir=output.parent) as temp:
                staged = Path(temp) / output.name
                pack(staged)
                staged.replace(output)
                tfw.tfw_sidecar_path(staged).replace(tfw.tfw_sidecar_path(output))
    return output


def _checkpoint_files(source: Path) -> list[Path]:
    if not source.is_dir():
        return [source]
    return [
        path
        for path in source.iterdir()
        if path.is_file()
        and path.suffix in {".json", ".safetensors", ".bin", ".pth", ".ckpt"}
    ]


def cached_pack(
    mod: BackendModule,
    engine: str,
    source: Path,
    pack: Callable[[Path, Path], Any],
    variant: str = "",
    cache_dir: Path | None = None,
    *,
    version: str,
) -> Path:
    """Reuse a native pack keyed by the local checkpoint, its files and the packer."""
    tfw = _tfw_mod(mod)
    files = _checkpoint_files(source)
    if not files:
        raise ValueError(f"no checkpoint files in {source}")
    signature = tfw.source_signature(
        *files,
        version=f"{engine}-dropin-1:{version}:{source.resolve()}"
        + (f":{variant}" if variant else ""),
    )
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    output = (cache_dir or tfw.default_cache_dir(engine)) / f"{signature}.tfw"
    return mod._write_cached_pack(output, lambda staged: pack(source, staged))


def checkpoint_pack_path(mod: BackendModule, engine: str, reference: str | Path) -> Path:
    """Give each checkpoint reference its own native pack destination."""
    tfw = _tfw_mod(mod)
    path = Path(reference)
    identity = str(path.resolve()) if path.exists() else str(reference)
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return tfw.default_cache_dir(engine) / f"dropin-{digest}.tfw"


def cached_state_pack(
    mod: BackendModule,
    engine: str,
    state: Mapping[str, Any],
    options: str,
    pack: Callable[[Mapping[str, Any], Path], Any],
    *,
    version: str,
) -> Path:
    """Key a pack by the loaded tensors, the configuration and the packer's version."""
    import numpy as np  # type: ignore[import-not-found]

    digest = hashlib.sha256(f"{version}:{options}".encode())
    arrays = {}
    for key, tensor in sorted(state.items()):
        array = np.asarray(as_array(tensor))
        if array.dtype.hasobject:
            raise ValueError(f"Expected a numeric checkpoint tensor for {key}")
        digest.update(repr((key, array.dtype.str, array.shape)).encode("utf-8"))
        digest.update(
            memoryview(np.ascontiguousarray(array)).cast("B") if array.size else b""
        )
        arrays[key] = array
    output = mod.checkpoint_pack_path(engine, digest.hexdigest())
    return mod._write_cached_pack(output, lambda staged: pack(arrays, staged))


def require_cuda_vit_heads(config: Any) -> None:
    """Limit automatic mixed DINOv2 and simple ViTPose to 64-wide heads."""
    heads = getattr(config, "num_attention_heads", 0)
    if not heads or getattr(config, "hidden_size", None) != heads * 64:
        raise ValueError("mixed CUDA ViT requires a head dimension of 64")


def model_input_matches(mod: BackendModule, torch: Any, model: Any, tensor: Any) -> bool:
    """Check the tensor contract before native inference or host conversion."""
    return (
        mod.strided_tensor(torch, tensor)
        and tensor.device == mod.model_device(model)
        and tensor.dtype == mod.model_dtype(model)
        and mod.inference_context(torch, model, tensor)
    )


def inference_dtype(mod: BackendModule, torch: Any, model: Any, tensor: Any) -> Any:
    """Return a supported native forward's dtype, or None for stock execution."""
    if not mod.strided_tensor(torch, tensor) or not mod.inference_context(
        torch, model, tensor
    ):
        return None
    dtype = getattr(model, "dtype", tensor.dtype)
    if dtype not in (torch.float32, torch.float16) or tensor.dtype != dtype:
        return None
    return dtype


def generation_options_supported(
    mod: BackendModule, options: Mapping[str, Any], *allowed: str
) -> bool:
    """Accept only native generation controls and the adapter's input names."""
    return not mod.generation_options_rejected(options, *allowed)


def generation_request(
    mod: BackendModule,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *allowed: str,
    default_limit: int | None = None,
) -> tuple[Any, int] | None:
    """Extract one input and the token limit (explicit, else the default) of a call."""
    if not generation_options_supported(mod, kwargs, "input_ids", "inputs", *allowed):
        return None
    inputs = (
        *args,
        *(kwargs[name] for name in ("input_ids", "inputs") if name in kwargs),
    )
    limit = kwargs.get("max_new_tokens", default_limit)
    if len(inputs) != 1 or inputs[0] is None or type(limit) is not int:
        return None
    return inputs[0], limit


def _valid_token_ids(torch: Any, ids: Any) -> bool:
    return (
        isinstance(ids, torch.Tensor)
        and ids.dtype in (torch.int64, torch.int32)
        and ids.layout == torch.strided
        and ids.ndim == 2
        and all(ids.shape)
    )


def _valid_attention_mask(torch: Any, ids: Any, mask: Any) -> bool:
    return (
        isinstance(mask, torch.Tensor)
        and mask.dtype in (torch.int64, torch.int32, torch.bool)
        and mask.device == ids.device
        and mask.layout == torch.strided
        and mask.shape == ids.shape
    )


def generation_tensors(torch: Any, ids: Any, mask: Any) -> bool:
    """Validate Transformers token IDs and their optional dense attention mask."""
    return _valid_token_ids(torch, ids) and (
        mask is None or _valid_attention_mask(torch, ids, mask)
    )


def dense_attention(ids: Any, attention_mask: Any, pad_token_id: Any) -> bool:
    """Check that the stock decoder would attend to every provided token."""
    if attention_mask is None:
        return type(pad_token_id) is int and not (ids == pad_token_id).any()
    mask = as_array(attention_mask)
    return (
        getattr(mask, "shape", None) == ids.shape and (mask == 1).all().item() is True
    )


def tensor_like(mod: BackendModule, value: Any, source: Any) -> Any:
    """Return a result on the input tensor's device, or preserve NumPy callers."""
    if hasattr(source, "detach"):
        return mod.torch_module().as_tensor(
            value, device=source.device, dtype=source.dtype
        )
    return value


def unsupported_call(
    mod: BackendModule,
    original: _Method,
    engine: str,
    detail: str,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Delegate when the requested call is outside native coverage before dispatch."""
    mod.warn_load_fallback(engine, "unsupported upstream call", detail)
    return original(*args, **kwargs)


CONFIG_BOOKKEEPING = frozenset(
    {"_name_or_path", "transformers_version", "_commit_hash", "torch_dtype", "dtype"}
)


def checkpoint_config(
    config: Any, reference: Any, options: Mapping[str, Any]
) -> bool:
    """Whether ``config`` is the loaded checkpoint's own config.json, unedited."""
    name = getattr(config, "_name_or_path", None)
    if reference is None or not name or str(name) != str(reference):
        return False
    try:
        fresh = type(config).from_pretrained(
            name,
            revision=getattr(config, "_commit_hash", None) or options.get("revision"),
            cache_dir=options.get("cache_dir"),
            local_files_only=True,
        )
        given, stored = config.to_dict(), fresh.to_dict()
    except Exception:
        return False

    def keep(values: Any) -> Any:
        if not isinstance(values, dict):
            return values
        return {
            k: keep(v) for k, v in values.items() if k not in CONFIG_BOOKKEEPING
        }

    return bool(keep(given) == keep(stored))


def make_hf_neutral_options(
    load_reference: ContextVar[Any],
) -> dict[str, Callable[[Any, Mapping[str, Any]], bool]]:
    """Build the neutral HF load-option predicate map bound to ``load_reference``."""
    return {
        "_from_auto": lambda value, options: True,
        "_from_pipeline": lambda value, options: True,
        "_commit_hash": lambda value, options: (
            value is None
            or options.get("config") is None
            or value == getattr(options["config"], "_commit_hash", None)
        ),
        "force_download": lambda value, options: True,
        "proxies": lambda value, options: True,
        "code_revision": lambda value, options: True,
        "resume_download": lambda value, options: True,
        "subfolder": lambda value, options: not value,
        "variant": lambda value, options: value is None,
        "use_safetensors": lambda value, options: value in (None, True),
        "adapter_kwargs": lambda value, options: (
            not (value or {}).get("_adapter_model_path")
        ),
        "config": lambda value, options: (
            value is None
            or checkpoint_config(value, load_reference.get(), options)
        ),
    }


LOUDKIT_STAGES = (
    ("token_generator", ("generate", "teacher_forced_logits")),
    ("mel_decoder", ("decode",)),
    ("vocoder", ("synthesize",)),
)


def loudkit_stage(
    mod: BackendModule, method: _Method, record: dict[str, Any], where: str
) -> _Method:
    from tinyfused_runtime import TinyfusedError

    @wraps(method)
    def accelerated(*args: Any, **kwargs: Any) -> Any:
        try:
            return method(*args, **kwargs)
        except TinyfusedError as exc:
            record["last_error"] = str(exc.__cause__ or exc)
            raise
        except Exception as exc:
            if getattr(exc, "code", None) == "cancelled":
                raise
            mod.accelerator_failed(record, exc, where)

    return accelerated


def wrap_loudkit_stages(mod: BackendModule, engine: Any, record: dict[str, Any]) -> None:
    for stage, names in LOUDKIT_STAGES:
        target = getattr(engine, stage)
        for name in names:
            method = getattr(target, name, None)
            if method is not None:
                setattr(
                    target,
                    name,
                    loudkit_stage(mod, method, record, f"loudkit.{stage}.{name}"),
                )


class LoudKitStage:
    def __init__(
        self,
        route_fn: Callable[..., _Method],
        target: Any,
        stock: _Method,
        names: tuple[str, ...],
        activation: Any,
    ) -> None:
        self._target = route_fn(
            stock, lambda: target, ("loudkit",), "loudkit", activation
        )
        for name in names:
            native = getattr(target, name, None)
            if callable(native):

                def fallback(*args: Any, _name: str = name, **kwargs: Any) -> Any:
                    return getattr(stock(), _name)(*args, **kwargs)

                setattr(
                    self,
                    name,
                    route_fn(fallback, native, ("loudkit",), "loudkit", activation),
                )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target(), name)


def route_loudkit_engine(
    mod: BackendModule, engine: Any, build_stock: _Method, activation: Any
) -> Any:
    lock = threading.Lock()
    stock: Any = None

    def get_stock() -> Any:
        nonlocal stock
        with lock:
            if stock is None:
                stock = build_stock()
            return stock

    def stock_method(name: str) -> _Method:
        def invoke(*args: Any, **kwargs: Any) -> Any:
            return getattr(get_stock(), name)(*args, **kwargs)

        return invoke

    routed = copy(engine)
    for stage, names in LOUDKIT_STAGES:

        def stock_stage(name: str = stage) -> Any:
            return getattr(get_stock(), name)

        object.__setattr__(
            routed,
            stage,
            LoudKitStage(
                mod._route, getattr(engine, stage), stock_stage, names, activation
            ),
        )
    for name in ("synthesize", "stream", "synthesize_tokens", "warm"):
        native = getattr(engine, name, None)
        if callable(native):
            object.__setattr__(
                routed,
                name,
                mod._route(
                    stock_method(name), native, ("loudkit",), "loudkit", activation
                ),
            )
    return routed


def loudkit_upstream_execution(
    execution: Any, backend: str, upstream_device: str
) -> Any:
    prefix = f"tinyfused-{backend}"
    device = getattr(execution, "device", "") or ""
    if device.split(":", 1)[0] != prefix:
        return execution
    fields = {}
    for name in ("device", "generator_device", "renderer_device"):
        value = getattr(execution, name, None)
        if value and value.split(":", 1)[0] == prefix:
            fields[name] = upstream_device + value[len(prefix) :]
    return replace(execution, **fields)


def loudkit_builder(
    mod: BackendModule,
    backend: str,
    build: _Method,
    original: _Method | None,
    registry: Mapping[str, _Method],
    require: _Method,
    upstream_device: str,
    activation: Any,
) -> _Method:
    """Add load fallback and a shared status record to a LoudKit registry builder."""

    def build_stock(ckpt: Any, execution: Any, algorithm: Any) -> Any:
        stock = original
        if stock is None:
            require(upstream_device)
            stock = registry.get(upstream_device)
        if stock is None or stock is routed_builder:
            raise RuntimeError(
                f"LoudKit's original {upstream_device} backend is unavailable"
            )
        stock_execution = loudkit_upstream_execution(
            execution, backend, upstream_device
        )
        return stock(ckpt, stock_execution, algorithm)

    def builder(ckpt: Any, execution: Any, algorithm: Any) -> Any:
        try:
            if backend == "metal" and getattr(algorithm, "euler_grid", None):
                raise ValueError("an explicit Euler time grid")
            engine = build(ckpt, execution, algorithm)
            record = dict(getattr(engine, "tinyfused", {}))
            record.update(engine="loudkit", backend=backend, active=True)
            object.__setattr__(engine, "tinyfused", record)
            wrap_loudkit_stages(mod, engine, record)
            return route_loudkit_engine(
                mod,
                engine,
                lambda: build_stock(ckpt, execution, algorithm),
                activation.child(record),
            )
        except Exception as exc:
            mod.warn_load_fallback("loudkit", exc, str(getattr(ckpt, "path", "")))

        return build_stock(ckpt, execution, algorithm)

    routed_builder = mod._route(
        build_stock, builder, ("loudkit",), "loudkit", activation
    )
    return routed_builder


class EngineStatus(Status):
    """Immutable snapshot of one installed native suite engine (Spec O4)."""

    __slots__ = ("device", "last_fallback_reason")
    _fields: tuple[str, ...] = (  # type: ignore[assignment]
        "block",
        "version",
        "original_version",
        "tested",
        "active",
        "backend",
        "reason",
        "calls",
        "uncompared_card",
        "device",
        "last_fallback_reason",
    )
    __match_args__ = _fields
    device: str | None
    last_fallback_reason: str | None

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
        device: str | None = None,
        last_fallback_reason: str | None = None,
    ) -> None:
        super().__init__(
            block,
            version,
            original_version,
            tested,
            active,
            backend,
            reason,
            calls,
            uncompared_card,
        )
        object.__setattr__(self, "device", device)
        object.__setattr__(self, "last_fallback_reason", last_fallback_reason)


def warn_load_fallback(
    mod: BackendModule, block: str, reason: Any, detail: str = ""
) -> str:
    """Emit ``TinyfusedFallbackWarning`` for a load-time fallback and return the formatted reason."""
    import warnings

    from tinyfused_runtime import TinyfusedFallbackWarning
    from tinyfused_runtime._block import _dispatch_config

    clear_card_error()
    reason_text = re.sub(r"^tf_\w+_create failed: ", "", str(reason))
    full = f"{reason_text}: {detail}" if detail else reason_text
    mod._record_engine_fallback(block, full)
    if not _dispatch_config().quiet:
        try:
            warnings.warn(
                f"{block} is using the original ({full})",
                TinyfusedFallbackWarning,
                stacklevel=4,
            )
        except TinyfusedFallbackWarning:
            pass
    return full


def present(mod: BackendModule, module: str) -> bool:
    if upstream := mod._AUTO_UPSTREAM.get():
        return module == upstream and sys.modules.get(module) is not None
    try:
        return importable(module)
    except (ImportError, KeyError, ValueError):
        return sys.modules.get(module) is not None


def accelerator_failed(
    record: dict[str, Any] | None, exc: BaseException, where: str
) -> NoReturn:
    """Raise ``TinyfusedError`` for a failure after the accelerated path started."""
    from tinyfused_runtime import TinyfusedError

    detail = f"{type(exc).__name__}: {exc}"
    if record is not None:
        record["last_error"] = detail
    raise TinyfusedError(
        f"{where}: accelerated path failed ({detail}); the original was not rerun"
    ) from exc


def request(mod: BackendModule, engine: str, options: Mapping[str, Any]) -> NativeIntent:
    current = mod._REQUEST.get()
    if current is not None and current[0] == engine:
        return current[1]
    return mod._INTENTS.enable((engine,), options, named=(engine,))[engine]


@contextmanager
def requested(mod: BackendModule, engine: str, req: NativeIntent) -> Iterator[None]:
    context = mod._REQUEST.set((engine, req))
    activating = ACTIVATING.set(True)
    try:
        yield
    finally:
        ACTIVATING.reset(activating)
        mod._REQUEST.reset(context)


def install_request(mod: BackendModule, engine: str) -> NativeIntent:
    current = mod._REQUEST.get()
    if current is None or current[0] != engine:
        raise RuntimeError(f"No installation request for {engine}")
    return current[1]


@contextmanager
def commit_install(mod: BackendModule, engine: str) -> Iterator[bool]:
    with mod._INTENTS.commit(engine, mod.install_request(engine)) as allowed:
        yield allowed


def restore_patches(mod: BackendModule, patches: list[Any], start: int = 0) -> None:
    """Restore siblings in reverse order and retain entries that need a retry."""

    def restore(index: int) -> None:
        patch = patches[index]
        patch.restore()
        mod._INTENTS.retain(patch)
        del patches[index]

    mod._restore_all(partial(restore, i) for i in reversed(range(start, len(patches))))


def reset_engine_stats(mod: BackendModule, engine: str) -> None:
    with mod._TOTALS_LOCK:
        mod._ENGINE_STATS.pop(engine, None)


def snapshot_engine_stats(
    mod: BackendModule, engine: str
) -> tuple[dict[str, int], str | None, str | None]:
    """Return the same counters as the record of a model, the last reason for the original and the untested card."""
    with mod._TOTALS_LOCK:
        stat = mod._ENGINE_STATS.get(engine)
        if stat is None:
            return {"accelerated": 0, "original": 0}, None, None
        return (
            {kind: stat[kind] for kind in ("accelerated", "original", "compared") if kind in stat},
            cast("str | None", stat["last_fallback_reason"]),
            cast("str | None", stat["uncompared_card"]),
        )


def hook_upstream_version(
    mod: BackendModule, hook: Hook | None
) -> tuple[str | None, bool]:
    if hook is None:
        return None, True
    for upstream in hook.upstreams:
        if not mod._present(upstream):
            continue
        tested_entry = TESTED.get(upstream)
        if tested_entry is None:
            return None, True
        distribution, _ = tested_entry
        known = mod._tested_upstream(upstream) and (mod._BACKEND, upstream) not in _release_trial.RELEASES
        return mod.upstream_version(distribution), known
    return None, True


def engine_status(
    mod: BackendModule, name: str, hook: Hook | None, version: str, device: str | None
) -> EngineStatus:
    is_disabled = hook is not None and mod.disabled(hook.block_ids)
    orig_version, is_tested = mod._hook_upstream_version(hook)
    calls, fallback_reason, card = mod._snapshot_engine_stats(name)
    return EngineStatus(
        block=name,
        version=version,
        original_version=orig_version,
        tested=is_tested,
        active=not is_disabled,
        backend=mod._BACKEND,
        reason=Reason.DISABLED if is_disabled else Reason.OK,
        calls=calls,
        uncompared_card=card or mod.UNCOMPARED.get(name),
        device=device,
        last_fallback_reason=fallback_reason,
    )


def call_totals(mod: BackendModule) -> dict[str, int]:
    with mod._TOTALS_LOCK:
        return dict(mod._TOTALS)


def default_precision(mod: BackendModule, engine: str) -> str:
    """The engine's default weight precision under ``TINYFUSED_QUANT``."""
    from tinyfused_runtime._env import parse_quant
    from tinyfused_runtime._precision import effective_precision

    try:
        quant = parse_quant(os.environ.get("TINYFUSED_QUANT"))
    except ValueError:
        quant = "auto"
    return effective_precision(engine, mod._BACKEND, quant)[0]


def lazy_stock(load: Callable[[], Any]) -> Callable[[], Any]:
    """Capture one stock loader and initialize its object on first use."""
    lock = threading.RLock()
    stock = _MISSING

    def get() -> Any:
        nonlocal stock
        with lock:
            if stock is _MISSING:
                stock = load()
            return stock

    return get


def content_digest(path: Path, chunk: int = 1 << 22) -> str:
    """SHA-256 of a file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def torch_module() -> Any:
    """Load Torch only when adapting an upstream tensor."""
    return sys.modules.get("torch") or importlib.import_module("torch")


def _model_param_attr(model: Any, attr: str) -> Any:
    value = getattr(model, attr, None)
    if value is None and (parameters := getattr(model, "parameters", None)):
        value = getattr(next(parameters(), None), attr, None)
    return value


def model_device(model: Any) -> Any:
    """Read the device used by a loaded model's tensors."""
    return _model_param_attr(model, "device")


def model_dtype(model: Any) -> Any:
    """Read the dtype of the model's parameters."""
    return _model_param_attr(model, "dtype")


def return_model_output(config: Any, options: Mapping[str, Any]) -> bool:
    """Resolve the requested Transformers output format."""
    return_dict = options.get("return_dict")
    return bool(
        getattr(config, "use_return_dict", True) if return_dict is None else return_dict
    )


_LOAD_REF_KEYS = (
    "pretrained_model_name_or_path",
    "model_id",
    "model_id_or_path",
    "model_name_or_path",
    "repo_id",
    "checkpoint_path",
)


def load_options(
    mod: BackendModule,
    args: tuple[Any, ...],
    options: Mapping[str, Any],
    *allowed: str,
) -> None:
    """Reject options that could change the checkpoint or native model semantics."""
    neutral = mod.HF_NEUTRAL_OPTIONS
    unsupported = {
        key
        for key in set(options) - set(_LOAD_REF_KEYS) - set(allowed)
        if not (key in neutral and neutral[key](options[key], options))
    }
    if args or unsupported:
        raise ValueError(
            f"unsupported load options: {', '.join(sorted(unsupported)) or 'positional arguments'}"
        )


@contextmanager
def loads_a_part(mod: BackendModule) -> Iterator[None]:
    """Leave alone what a library loads inside, for a model that is attached itself."""
    token = mod._PART_OF_ANOTHER.set(True)
    try:
        yield
    finally:
        mod._PART_OF_ANOTHER.reset(token)


def pretrained_reference(
    mod: BackendModule, ref: Any, model: Any, options: Mapping[str, Any]
) -> str | Path:
    """Keep normal repository IDs and pin refs when upstream selection requires it."""
    if not isinstance(ref, (str, Path)) or not str(ref):
        raise ValueError("expected a model ID or local checkpoint")
    config = getattr(model, "config", None) or getattr(
        getattr(model, "model", None), "config", None
    )
    if getattr(config, "_commit_hash", None) or any(
        options.get(key)
        for key in ("local_files_only", "revision", "token", "cache_dir")
    ):
        return mod.snapshot_path(ref, model, options)
    return ref


def _extract_load_ref(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Any:
    if args:
        return args[0]
    return next((kwargs[key] for key in _LOAD_REF_KEYS if key in kwargs), None)


_OVERRIDE_METHOD_TYPES = (FunctionType, property, cached_property, partialmethod)


def _is_override_method(name: str, value: Any, known: type) -> bool:
    return (
        isinstance(value, _OVERRIDE_METHOD_TYPES)
        and (not name.startswith("__") or name in ("__init__", "__call__"))
        and name != "_init_weights"
        and hasattr(known, name)
    )


def _outside_overrides(cls: type, library: set[str]) -> list[str]:
    inside = [c.__module__.partition(".")[0] in library for c in cls.__mro__]
    if True not in inside:
        return []
    first = inside.index(True)
    known = cls.__mro__[first]
    return sorted(
        name
        for outside in cls.__mro__[:first]
        for name, value in vars(outside).items()
        if _is_override_method(name, value, known)
    )


class ModelPatchesBase:
    """Own transactional class patches and live model attachments for one hook."""

    _mod: ClassVar[BackendModule]

    def __init__(self, engine: str, *, runs_engine: bool = True) -> None:
        mod = self._mod
        suite = importlib.import_module(f"{mod.__package__}._suite")
        self.engine = engine
        self._runs_engine = runs_engine
        spec = suite.ENGINE_SPECS.get(engine)
        self._hook = (spec.hook if spec else None) or mod.Hook((), (engine,))
        self._key = f"_tinyfused_{engine}"
        self._lock = threading.RLock()
        self._activation = mod.Activation()
        self._patches: dict[tuple[str, str, str], Any] = {}
        self._models: WeakSet[Any] = WeakSet()
        self._failed_restores: set[Any] = set()
        self._loading: dict[int, object] = {}
        self._waiting: dict[tuple[Any, ...], Callable[[], None]] = {}

    def owns_function(
        self, module: str, name: str, function: Any, *, cls: str = ""
    ) -> bool:
        """Recognize a repeated install without trusting a foreign wrapper."""
        with self._lock:
            method = self._patches.get((module, cls, name))
            return (
                method is not None
                and isinstance(method.patch, InPlacePatch)
                and hasattr(method.patch, "owns")
                and method.patch.owns(function)
            )

    def _routed_factory(
        self,
        module: str,
        factory: Callable[[_Method], _Method],
        activation: Any,
        registered: list[int],
        ready: Callable[[], bool],
    ) -> Callable[[_Method], _Method]:
        mod = self._mod

        def make(original: _Method) -> _Method:
            return mod._route(
                original,
                factory(original),
                self._hook.block_ids,
                self._hook.upstream_for(module),
                activation,
                registered,
                ready,
            )

        return make

    def _discard_unpublished(self, prepared: list[Any] | None) -> None:
        for method in prepared or ():
            if not method.published:
                self._discard_prepared(method)

    def _partition_import_targets(
        self, target_list: list[_Target]
    ) -> tuple[list[_Target], dict[str, list[_Target]]]:
        mod = self._mod
        ready: list[_Target] = []
        later: dict[str, list[_Target]] = {}
        for target in target_list:
            module = mod._source(target[0], target[1])
            (ready if module in sys.modules else later.setdefault(module, [])).append(
                target
            )
        return ready, later

    def _register_waiting_imports(
        self, later: dict[str, list[_Target]], req: NativeIntent, required: bool
    ) -> bool:
        mod = self._mod
        waiting = False
        for module, group in later.items():
            upstream = self._hook.upstream_for(group[0][0])
            if mod._present(upstream) and mod._tested_upstream(upstream):
                self._await_import(module, group, req, required)
                waiting = True
        return waiting

    def _await_imports(
        self, targets: Iterable[_Target], req: NativeIntent, required: bool
    ) -> tuple[list[_Target], bool]:
        """Return ready targets and whether others wait until their module is imported."""
        mod = self._mod
        target_list = list(targets)
        if mod._AUTO_UPSTREAM.get() is not None or mod._kept_out(self._hook.block_ids):
            return target_list, False
        ready, later = self._partition_import_targets(target_list)
        if required and (ready or len(later) > 1):
            return target_list, False
        return ready, self._register_waiting_imports(later, req, required)

    def _await_import(
        self, module: str, targets: list[_Target], req: NativeIntent, required: bool
    ) -> None:
        mod = self._mod

        def patch() -> None:
            try:
                with mod._awaited(), mod._requested(self.engine, req):
                    self.install(*targets, required=required)
            except Exception as exc:
                mod.warn_load_fallback(self.engine, exc)

        key = (module, *(target[:3] for target in targets))
        self._waiting.pop(key, lambda: None)()
        self._waiting[key] = after_import(module, patch)

    def _commit_prepared(
        self,
        req: NativeIntent,
        activation: Any,
        prepared: list[Any] | None,
        required: bool,
        waiting: bool,
    ) -> bool:
        if prepared is None:
            return False
        with self._mod._INTENTS.commit(self.engine, req) as allowed, self._lock:
            if not allowed or activation is not self._activation:
                return False
            return self._install_resolved(prepared, required) or waiting

    def install(
        self, *targets: _Target, required: bool = False, **options: Any
    ) -> bool:
        """Patch methods present in installed upstream versions, now or on import."""
        mod = self._mod
        req = mod._request(self.engine, options)
        ready, waiting = self._await_imports(targets, req, required)
        with self._lock:
            activation = self._activation
            pending = [target for target in ready if target[:3] not in self._patches]
        with mod._requested(self.engine, req):
            prepared = self._prepare(pending, activation, required)
        try:
            return self._commit_prepared(req, activation, prepared, required, waiting)
        finally:
            self._discard_unpublished(prepared)

    def _prepare(
        self, targets: list[_Target], activation: Any, required: bool
    ) -> list[Any] | None:
        mod = self._mod
        pending = [
            target
            for target in mod._targeted(targets)
            if mod._tested_upstream(self._hook.upstream_for(target[0]))
        ]
        if mod._AUTO_EXPORT.get() is None and mod._kept_out(self._hook.block_ids):
            return None
        exports = mod._resolve_exports(pending)
        return self._prepare_targets(pending, exports, activation, required)

    def _prepare_targets(
        self,
        pending: list[_Target],
        exports: Mapping[tuple[str, str], Any],
        activation: Any,
        required: bool,
    ) -> list[Any] | None:
        prepared: list[Any] = []
        ready = threading.Event()
        complete = False
        try:
            for target in pending:
                method = self._prepare_method(
                    target, exports.get(target[:2]), activation, ready
                )
                if method is not None:
                    prepared.append(method)
                elif required:
                    return None
            complete = True
            return prepared
        finally:
            if not complete:
                for method in prepared:
                    self._discard_prepared(method)

    @staticmethod
    def _discard_prepared(method: Any) -> None:
        for index in method.registered:
            method.activation.discard(index)

    def _prepare_method(
        self,
        target: _Target,
        owner: Any,
        activation: Any,
        ready: threading.Event,
    ) -> Any:
        mod = self._mod
        module, cls, name, factory = target
        retain = (
            not cls
            or target[:3] in getattr(_native_hooks, "TORCH_METHODS", ())
            or (mod._AUTO_UPSTREAM.get() is not None and name == "from_pretrained")
        )
        resolved = (
            mod._resolve_method(owner, name, in_place=retain)
            if owner is not None
            else None
        )
        if resolved is None:
            return None
        indices: list[int] = []
        try:
            patch = resolved.patch(
                self._routed_factory(module, factory, activation, indices, ready.is_set)
            )
        except BaseException:
            for index in indices:
                activation.discard(index)
            raise
        return mod._PreparedMethod(
            target[:3], resolved, patch, indices, activation, ready
        )

    def _apply_one(self, method: Any, applied: list[tuple[str, str, str]]) -> bool:
        self._patches[method.key] = method
        applied.append(method.key)
        method.published = method.apply()
        if not method.published:
            del self._patches[applied.pop()]
        return bool(method.published)

    def _finalize_install(self, methods: list[Any]) -> bool:
        if methods:
            methods[0].ready.set()
        installed = any(method.published for method in self._patches.values())
        if installed:
            self._mod._INTENTS.mark_installed(self.engine, True)
        return installed

    def _install_resolved(self, methods: list[Any], required: bool) -> bool:
        applied: list[tuple[str, str, str]] = []
        try:
            for method in methods:
                if method.key in self._patches:
                    continue
                if not self._apply_one(method, applied) and required:
                    self._restore_patches(applied)
                    return False
        except Exception:
            with suppress(Exception):
                self._restore_patches(applied)
            raise
        return self._finalize_install(methods)

    def _restore_patches(self, keys: Iterable[tuple[str, str, str]]) -> None:
        self._mod._restore_all(
            partial(self._restore_patch, key) for key in reversed(tuple(keys))
        )

    def _restore_patch(self, key: tuple[str, str, str]) -> None:
        method = self._patches[key]
        method.published = False
        self._discard_prepared(method)
        method.patch.restore()
        self._mod._INTENTS.retain(method)
        del self._patches[key]

    def uninstall(self) -> None:
        """Restore class and instance attributes without importing the upstream."""
        with self._mod._INTENTS.lock(), self._lock:
            self._mod._INTENTS.disable((self.engine,))
            self._restore()

    def _restore(self) -> None:
        mod = self._mod
        self._activation.invalidate()
        self._activation = mod.Activation()
        self._loading.clear()
        mod._restore_all(
            [
                *(self._waiting.pop(key) for key in list(self._waiting)),
                *(
                    partial(self._restore_model, model)
                    for model in set(self._models) | self._failed_restores
                ),
                *(partial(self._restore_patch, key) for key in reversed(self._patches)),
            ]
        )
        mod._INTENTS.mark_installed(self.engine, False)

    def _restore_model(self, model: Any) -> None:
        try:
            model.restore()
        except Exception:
            self._failed_restores.add(model)
            raise
        self._models.discard(model)
        self._failed_restores.discard(model)

    def detach(self, model: Any) -> None:
        """Restore the attributes of an individual model before reloading it."""
        namespace = self._mod._instance_namespace(model)
        with self._lock:
            self._loading.pop(id(model), None)
            if namespace is not None and (attachment := namespace.get(self._key)):
                self._restore_model(attachment)

    def state(self, model: Any) -> Any:
        """Return the usable attachment for an upstream object."""
        return (
            None
            if self._mod.disabled(self._hook.block_ids)
            else self._attachment(model)
        )

    def _attachment(self, model: Any) -> Any:
        return getattr(model, self._key, None)

    def _refuse_overrides(self, cls: type) -> None:
        library = {key[0].partition(".")[0] for key in self._patches}
        library |= {"transformers", "transformers_modules"}
        names = _outside_overrides(cls, library)
        if names:
            raise ValueError(f"a subclass of the model replaces {', '.join(names)}")

    def _attach(
        self,
        model: Any,
        setup: Callable[[dict[str, Any]], Any],
        record: dict[str, Any],
        activation: Any,
        upstream: str,
    ) -> Any:
        mod = self._mod
        suite = importlib.import_module(f"{mod.__package__}._suite")
        check = getattr(suite, "require_capability", None)
        if check and self._runs_engine:
            check(self.engine)
        native, methods = setup(record)
        return mod._ModelAttachment(
            model,
            self._key,
            record,
            native,
            methods,
            self._hook.block_ids,
            upstream,
            activation,
        )

    def _publish_attachment(self, key: int, pending: object, attachment: Any) -> Any:
        with self._lock:
            if self._loading.get(key) is not pending:
                return None
            self._models.add(attachment)
            try:
                attachment.apply()
            except Exception:
                self._restore_model(attachment)
                raise
            return attachment

    def _begin_load(
        self, model: Any, key: int, pending: object
    ) -> tuple[Any, Any, bool]:
        """Claim a load slot; returns ``(existing_or_current, found_existing, claimed)``."""
        mod = self._mod
        namespace = mod._instance_namespace(model)
        if namespace is None:
            return None, False, False
        with self._lock:
            current = mod._CURRENT_ROUTE.get()
            if not self._patches or not current or current[0] is not self._activation:
                return None, False, False
            if existing := namespace.get(self._key):
                return existing, True, False
            if key in self._loading:
                return None, False, False
            self._loading[key] = pending
            return current, False, True

    def load(
        self,
        model: Any,
        setup: Callable[[dict[str, Any]], Any],
        detail: str = "",
        *,
        record: dict[str, Any] | None = None,
    ) -> Any:
        """Try to attach a native model before accelerated inference begins."""
        mod = self._mod
        key, pending = id(model), object()
        state, found_existing, claimed = self._begin_load(model, key, pending)
        if found_existing:
            return state
        if not claimed:
            return None
        shared = record is not None
        active_record = mod.new_record(self.engine) if record is None else record
        published = None
        try:
            try:
                attachment = self._attach(
                    model, setup, active_record, state[0], state[1]
                )
                published = self._publish_attachment(key, pending, attachment)
            finally:
                if published is None and not shared:
                    active_record["active"] = False
            return published
        except Exception as exc:
            mod.warn_load_fallback(self.engine, exc, detail)
            return None
        finally:
            with self._lock:
                if self._loading.get(key) is pending:
                    del self._loading[key]

    def _attach_loaded(
        self,
        model: Any,
        ref_val: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        setup: Callable[..., Any],
    ) -> None:
        mod = self._mod

        def attach(record: dict[str, Any]) -> Any:
            self._refuse_overrides(type(model))
            if getattr(model, "_hf_peft_config_loaded", False) is True:
                raise ValueError("a PEFT adapter in the checkpoint")
            return setup(model, ref_val, args, kwargs, record)

        token = mod._LOAD_REFERENCE.set(ref_val)
        try:
            self.load(model, attach, str(ref_val))
        finally:
            mod._LOAD_REFERENCE.reset(token)

    def loader(
        self,
        setup: Callable[
            [Any, Any, tuple[Any, ...], dict[str, Any], dict[str, Any]], Any
        ],
        matches: Callable[[Any, Any], bool] | None = None,
    ) -> Callable[[_Method], _Method]:
        """Wrap an upstream classmethod that returns a loaded model."""
        mod = self._mod
        loading = threading.local()

        def factory(original: _Method) -> _Method:
            @wraps(original)
            def loaded(cls: Any, *args: Any, **kwargs: Any) -> Any:
                if getattr(loading, "active", False) or mod._PART_OF_ANOTHER.get():
                    return original(cls, *args, **kwargs)
                loading.active = True
                try:
                    model = original(cls, *args, **kwargs)
                finally:
                    loading.active = False
                ref_val = _extract_load_ref(args, kwargs)
                if matches is None or matches(model, ref_val):
                    self._attach_loaded(model, ref_val, args[1:], kwargs, setup)
                return model

            return loaded

        return factory


def _init_backend_state(mod: ModuleType, backend: str) -> dict[str, Any]:
    package = mod.__package__ or ""
    load_reference: ContextVar[Any] = ContextVar(
        f"tinyfused_{backend}_load_reference", default=None
    )
    return {
        "_MOD": mod,
        "_BACKEND": backend,
        "_MISSING": _MISSING,
        "_PACK_LOCK": threading.Lock(),
        "_AUTO_UPSTREAM": ContextVar(
            f"tinyfused_{backend}_auto_upstream", default=None
        ),
        "_AUTO_EXPORT": ContextVar(f"tinyfused_{backend}_auto_export", default=None),
        "_AWAITED": ContextVar(f"tinyfused_{backend}_awaited_import", default=False),
        "_INTENTS": INTENTS[package.replace("_", "-")],
        "_REQUEST": ContextVar(f"tinyfused_{backend}_install_request", default=None),
        "_CURRENT_ROUTE": ContextVar(
            f"tinyfused_{backend}_current_route", default=None
        ),
        "_ROUTE_TALLY": ContextVar(f"tinyfused_{backend}_route_tally", default=None),
        "_SHADOW_ORIGINAL": ContextVar(
            f"tinyfused_{backend}_shadow_original", default=False
        ),
        "_TOTALS": {"accelerated": 0, "original": 0},
        "_TOTALS_LOCK": threading.Lock(),
        "_ENGINE_STATS": {},
        "_LOAD_REFERENCE": load_reference,
        "_PART_OF_ANOTHER": ContextVar(
            f"tinyfused_{backend}_part_of_another", default=False
        ),
        "HF_NEUTRAL_OPTIONS": make_hf_neutral_options(load_reference),
    }


def _make_backend_classes(mod: ModuleType) -> dict[str, Any]:
    class Activation(ActivationBase):
        _mod = cast("BackendModule", mod)

    class _ModelAttachment(_ModelAttachmentBase):
        _mod = cast("BackendModule", mod)

    class _DropIns(DropIns):
        _mod = cast("BackendModule", mod)

    class ModelPatches(ModelPatchesBase):
        _mod = cast("BackendModule", mod)

    class _LoudKitStage(LoudKitStage):
        def __init__(
            self,
            target: Any,
            stock: _Method,
            names: tuple[str, ...],
            activation: Any,
        ) -> None:
            super().__init__(mod._route, target, stock, names, activation)  # type: ignore[attr-defined]

    _DropIns.__name__ = "DropIns"
    return {
        "Activation": Activation,
        "_ModelAttachment": _ModelAttachment,
        "DropIns": _DropIns,
        "ModelPatches": ModelPatches,
        "_LoudKitStage": _LoudKitStage,
    }


_STATELESS_EXPORTS: dict[str, Any] = {
    "_env": _env,
    "_native_hooks": _native_hooks,
    "_verify": _verify,
    "CATEGORIES": CATEGORIES,
    "CHECKPOINT_WEIGHTS": CHECKPOINT_WEIGHTS,
    "_CONFIG_BOOKKEEPING": CONFIG_BOOKKEEPING,
    "DISABLED": DISABLED,
    "INSTALLED": INSTALLED,
    "_LOUDKIT_STAGES": LOUDKIT_STAGES,
    "NOT_INSTALLED": NOT_INSTALLED,
    "STANDALONE": STANDALONE,
    "UNINSTALLED": UNINSTALLED,
    "HF_LOAD_OPTIONS": HF_LOAD_OPTIONS,
    "MOONSHINE_MAX_BEAMS": MOONSHINE_MAX_BEAMS,
    "MOONSHINE_MAX_TOKENS": MOONSHINE_MAX_TOKENS,
    "_EARLY_STOPPING": _EARLY_STOPPING,
    "MoonshineSearch": MoonshineSearch,
    "EngineStatus": EngineStatus,
    "AttrPatch": AttrPatch,
    "ItemPatch": ItemPatch,
    "LiveDevices": LiveDevices,
    "LiveRegistry": LiveRegistry,
    "_InstanceRoute": _InstanceRoute,
    "_ResolvedMethod": _ResolvedMethod,
    "_PreparedMethod": _PreparedMethod,
    "accelerator_failed": accelerator_failed,
    "_accepted": accepted,
    "as_array": as_array,
    "as_recorded": as_recorded,
    "recorded": recorded,
    "cached_snapshot": cached_snapshot,
    "_checkpoint_config": checkpoint_config,
    "content_digest": content_digest,
    "_defining_class": defining_class,
    "dense_attention": dense_attention,
    "disabled": disabled,
    "generation_tensors": generation_tensors,
    "lazy_stock": lazy_stock,
    "_loudkit_upstream_execution": loudkit_upstream_execution,
    "_missing_upstream": missing_upstream,
    "model_device": model_device,
    "model_dtype": model_dtype,
    "require_cuda_vit_heads": require_cuda_vit_heads,
    "_restore_entry": restore_entry,
    "return_model_output": return_model_output,
    "torch_module": torch_module,
    "_under": under,
    "TESTED": TESTED,
    "_distribution_version": _distribution_version,
    "follow_loaded_torch": follow_loaded_torch,
    "UNCOMPARED": UNCOMPARED,
    "Reason": Reason,
    "Status": Status,
    "ACTIVATING": ACTIVATING,
    "INTENTS": INTENTS,
    "NativeIntent": NativeIntent,
    "ClassLoaderPatch": ClassLoaderPatch,
    "after_import": after_import,
    "importable": importable,
    "InPlacePatch": InPlacePatch,
    "_restore_all": restore_all,
    "_instance_namespace": instance_namespace,
    "_class_method": _class_method,
    "ordinary_owner": ordinary_owner,
    "ordinary_attribute": ordinary_attribute,
    "prepare_attr_patch": prepare_attr_patch,
    "_resolve_method": resolve_method,
    "_optional_export": optional_export,
    "_namespace": namespace_of,
    "_materialized_export": materialized_export,
    "_source": source_module,
    "_merge_outer_tally": merge_outer_tally,
    "_calls": calls_dict,
    "_torch_is_compiling": _torch_is_compiling,
    "autocast_enabled": autocast_enabled,
    "device_autocast_enabled": device_autocast_enabled,
    "inference_context": inference_context,
    "config_flag": config_flag,
    "strided_tensor": strided_tensor,
    "generation_settings_supported": generation_settings_supported,
    "generation_options_rejected": generation_options_rejected,
    "generation_setting": generation_setting,
    "_moonshine_generation_rejected": moonshine_generation_rejected,
    "_moonshine_tokens_match": _moonshine_tokens_match,
    "_moonshine_token_limit": _moonshine_token_limit,
    "moonshine_search": moonshine_search,
}

_MOD_BOUND_FUNCS: tuple[tuple[str, Callable[..., Any]], ...] = (
    ("upstream_version", upstream_version),
    ("warn_load_fallback", warn_load_fallback),
    ("_present", present),
    ("_untested_upstream", untested_upstream),
    ("_tested_upstream", tested_upstream),
    ("available_tested_upstream", available_tested_upstream),
    ("_kept_out", kept_out),
    ("_awaited", awaited),
    ("_eligible", eligible),
    ("_request", request),
    ("_requested", requested),
    ("install_request", install_request),
    ("commit_install", commit_install),
    ("legacy_install", legacy_install),
    ("engine_uninstall", engine_uninstall),
    ("restore_patches", restore_patches),
    ("_route_stack_state", route_stack_state),
    ("_call_tracked_original", call_tracked_original),
    ("_dispatch_accelerated", dispatch_accelerated),
    ("_route_accepts", route_accepts),
    ("_route", route),
    ("_engine_stat_locked", engine_stat_locked),
    ("_record_engine_call", record_engine_call),
    ("_record_engine_fallback", record_engine_fallback),
    ("_reset_engine_stats", reset_engine_stats),
    ("_snapshot_engine_stats", snapshot_engine_stats),
    ("_hook_upstream_version", hook_upstream_version),
    ("_engine_status", engine_status),
    ("_tally", tally),
    ("call_totals", call_totals),
    ("_default_precision", default_precision),
    ("_shadowed", shadowed),
    ("verified", verified),
    ("_part", part),
    ("or_original", or_original),
    ("_shadow_original", shadow_original),
    ("_auto_background", auto_background),
    ("_prepare_module", prepare_module),
    ("_optional_module", optional_module),
    ("_targeted", targeted),
    ("_target_export", target_export),
    ("_resolve_exports", resolve_exports),
    ("new_record", new_record),
    ("count_accelerated", count_accelerated),
    ("count_original", count_original),
    ("note_delegation", note_delegation),
    ("load_options", load_options),
    ("snapshot_path", snapshot_path),
    ("cached_pack", cached_pack),
    ("_write_cached_pack", write_cached_pack),
    ("checkpoint_pack_path", checkpoint_pack_path),
    ("cached_state_pack", cached_state_pack),
    ("model_input_matches", model_input_matches),
    ("inference_dtype", inference_dtype),
    ("generation_options_supported", generation_options_supported),
    ("generation_request", generation_request),
    ("tensor_like", tensor_like),
    ("unsupported_call", unsupported_call),
    ("loads_a_part", loads_a_part),
    ("pretrained_reference", pretrained_reference),
    ("_loudkit_stage", loudkit_stage),
    ("_wrap_loudkit_stages", wrap_loudkit_stages),
    ("_route_loudkit_engine", route_loudkit_engine),
    ("loudkit_builder", loudkit_builder),
)


def _bind_mod_fn(mod: ModuleType, name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    bound = partial(fn, mod)
    update_wrapper(bound, fn)
    bound.__name__ = name
    return bound


def bind_backend_module(mod: ModuleType) -> None:
    """Populate a backend ``_dropin`` module with its isolated state and shared helpers."""
    backend = mod.__name__.split(".")[0].rsplit("_", 1)[-1]
    ns = mod.__dict__
    ns.update(_STATELESS_EXPORTS)
    ns.update(_init_backend_state(mod, backend))
    ns.update(_make_backend_classes(mod))
    for name, fn in _MOD_BOUND_FUNCS:
        ns[name] = _bind_mod_fn(mod, name, fn)
    ns["delegate"] = make_delegate(cast("BackendModule", mod))
    ns["retain_displaced"] = lambda value: ns["_INTENTS"].retain(value)
    ns["publish_patches"] = lambda owned, planned: publish_patches(
        ns["restore_patches"], owned, planned
    )
