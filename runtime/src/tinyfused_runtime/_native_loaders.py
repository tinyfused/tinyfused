# SPDX-License-Identifier: MIT
"""Shared in-place routing for native loaders and deferred auto activation."""

from __future__ import annotations

import inspect
import os
import sys
from collections.abc import Callable
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec
from threading import RLock, local
from types import FunctionType, ModuleType
from typing import Any, cast
from weakref import ref

from ._native_intent import ACTIVATING
from ._patch import _trampoline_code

_Method = Callable[..., Any]
_MethodFactory = Callable[[_Method], _Method]


_INPLACE_LOCK = RLock()
_INPLACE_OWNED: set[FunctionType] = set()
_MISSING_SIG = object()


def _after_fork_child() -> None:
    global _INPLACE_LOCK
    _INPLACE_LOCK = RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_child)


def _noop_dispatch(*args: Any, **kwargs: Any) -> Any:
    return None


def _clone_function(function: FunctionType) -> FunctionType:
    cloned = FunctionType(
        function.__code__,
        function.__globals__,
        function.__name__,
        function.__defaults__,
        function.__closure__,
    )
    cloned.__qualname__ = function.__qualname__
    cloned.__kwdefaults__ = function.__kwdefaults__
    return cloned


def _function_signature(function: FunctionType) -> Any:
    if sys.version_info >= (3, 14):
        from annotationlib import Format

        return inspect.signature(function, annotation_format=Format.FORWARDREF)
    return inspect.signature(function)


def _resolve_direct_function(owner: Any, name: str) -> FunctionType:
    from tinyfused_runtime import PatchTarget

    PatchTarget(owner, name, _noop_dispatch)
    descriptor = vars(owner)[name]
    func: object = (
        descriptor.__func__
        if isinstance(descriptor, (classmethod, staticmethod))
        else descriptor
    )
    if not isinstance(func, FunctionType):
        raise TypeError(f"{owner.__name__}.{name} is not a Python function")
    return func


class InPlacePatch:
    """Switch a directly-defined Python function or method's ``__code__`` in place.

    Preserves the function object's identity (so prior ``from pkg import fn``
    references route through the patch and revert on :meth:`restore`) and its
    public ``inspect.signature``. Target validation delegates to
    :class:`tinyfused_runtime.PatchTarget`.

    Parameters
    ----------
    owner : Any
        Module or class that directly defines ``name`` in ``vars(owner)``.
    name : str
        Attribute name on ``owner`` (function, method, ``classmethod``, or
        ``staticmethod``).
    make_replacement : Callable[[FunctionType], Callable[..., Any]]
        Factory receiving a standalone clone of the original function and
        returning the replacement callable. Invoked before ``__code__`` is
        switched so no call can observe an uninitialized ``original``.
    """

    @staticmethod
    def supports(owner: Any, name: str) -> bool:
        """Return whether ``owner`` directly defines ``name`` as a patchable function."""
        try:
            _resolve_direct_function(owner, name)
        except TypeError:
            return False
        return True

    def __init__(
        self,
        owner: Any,
        name: str,
        make_replacement: Callable[[FunctionType], Callable[..., Any]],
        *,
        deferred: bool = False,
    ) -> None:
        self.owner = owner
        self.name = name
        function = self._function = _resolve_direct_function(owner, name)
        self._orig_code = function.__code__
        self._orig_signature = vars(function).get("__signature__", _MISSING_SIG)
        self._public_signature = _function_signature(function)
        self.original = _clone_function(function)
        vars(self.original)["__signature__"] = self._public_signature
        from ._native_hooks import TORCH_FUNCTIONS, TORCH_METHODS

        compiled = (
            (owner.__name__, name) in TORCH_FUNCTIONS
            if isinstance(owner, ModuleType)
            else (owner.__module__, owner.__name__, name) in TORCH_METHODS
        )
        self._code = _trampoline_code(
            function,
            make_replacement(self.original),
            original=self.original if compiled else None,
        )
        self._active = False
        if not deferred:
            self.apply()

    def owns(self, function: Any) -> bool:
        """Check both the live export and the code we published on it."""
        with _INPLACE_LOCK:
            return (
                self._active
                and function is self._function
                and function.__code__ is self._code
            )

    def apply(self) -> None:
        """Publish the trampoline while its function still has the expected code."""
        function = self._function
        with _INPLACE_LOCK:
            if function in _INPLACE_OWNED or function.__code__ is not self._orig_code:
                raise RuntimeError(f"{function.__qualname__} changed during patching")
            function.__code__ = self._code
            vars(function)["__signature__"] = self._public_signature
            _INPLACE_OWNED.add(function)
            self._active = True

    def restore(self) -> None:
        """Restore the original ``__code__`` and ``__signature__``; idempotent."""
        with _INPLACE_LOCK:
            if not self._active:
                return
            self._active = False
            if self._function.__code__ is self._code:
                self._function.__code__ = self._orig_code
            if (
                vars(self._function).get("__signature__", _MISSING_SIG)
                is self._public_signature
            ):
                if self._orig_signature is _MISSING_SIG:
                    del vars(self._function)["__signature__"]
                else:
                    vars(self._function)["__signature__"] = self._orig_signature
            _INPLACE_OWNED.discard(self._function)


class _ClassLoaderRoutes:
    def __init__(self, owner: type, name: str) -> None:
        self.methods: dict[int, list[ClassLoaderPatch]] = {}
        self.pending: dict[int, Callable[[], bool]] = {}
        self.patch = InPlacePatch(owner, name, self.dispatch, deferred=True)

    def _head_for(self, cls: type) -> ClassLoaderPatch | None:
        for base in type.__getattribute__(cls, "__mro__"):
            chain = self.methods.get(id(base))
            if chain:
                return chain[-1]
        return None

    def _prev_in_chain(
        self, owner_key: int, current: ClassLoaderPatch
    ) -> ClassLoaderPatch | None:
        chain = self.methods.get(owner_key)
        if not chain:
            return None
        for idx in range(len(chain) - 1, -1, -1):
            if chain[idx] is current:
                return chain[idx - 1] if idx > 0 else None
        return None

    def _lower_in_mro(self, owner_key: int, cls: type) -> ClassLoaderPatch | None:
        seen = False
        for base in type.__getattribute__(cls, "__mro__"):
            bid = id(base)
            if not seen:
                seen = bid == owner_key
                continue
            lower = self.methods.get(bid)
            if lower:
                return lower[-1]
        return None

    def call_after(
        self,
        owner_key: int,
        current: ClassLoaderPatch,
        cls: type,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        with _INPLACE_LOCK:
            nxt = self._prev_in_chain(owner_key, current) or self._lower_in_mro(
                owner_key, cls
            )
        if nxt is None:
            return self.patch.original(cls, *args, **kwargs)
        return nxt._method(cls, *args, **kwargs)

    def dispatch(self, original: _Method) -> _Method:
        def load(cls: type, *args: Any, **kwargs: Any) -> Any:
            key = id(cls)
            with _INPLACE_LOCK:
                activate = self.pending.get(key)
            activated = activate is not None and not ACTIVATING.get() and activate()
            with _INPLACE_LOCK:
                if activated and self.pending.get(key) is activate:
                    del self.pending[key]
                    self.restore_if_empty()
                entry = self._head_for(cls)
            if entry is None:
                return original(cls, *args, **kwargs)
            return entry._method(cls, *args, **kwargs)

        return load

    def restore_if_empty(self) -> None:
        if not self.methods and not self.pending:
            self.patch.restore()
            _CLASS_LOADERS.pop(self.patch._function, None)


_CLASS_LOADERS: dict[FunctionType, _ClassLoaderRoutes] = {}


def _noop_cancel() -> None:
    return None


def _prepare_routes(defining: type, name: str) -> _ClassLoaderRoutes:
    function = _resolve_direct_function(defining, name)
    with _INPLACE_LOCK:
        routes = _CLASS_LOADERS.get(function)
    if routes is not None:
        return routes
    candidate = _ClassLoaderRoutes(defining, name)
    with _INPLACE_LOCK:
        return _CLASS_LOADERS.get(function, candidate)


def _defining_classmethod(owner: type, name: str) -> type | None:
    if not isinstance(inspect.getattr_static(owner, name, None), classmethod):
        return None
    defining = next(base for base in owner.__mro__ if name in vars(base))
    if not InPlacePatch.supports(defining, name):
        return None
    return defining


def _register_pending_loader(
    candidate: _ClassLoaderRoutes,
    function: FunctionType,
    key: int,
    activate: Callable[[], bool],
) -> bool:
    with _INPLACE_LOCK:
        routes = _CLASS_LOADERS.get(function)
        if routes is None:
            candidate.patch.apply()
            routes = _CLASS_LOADERS[function] = candidate
        if key in routes.methods:
            return False
        return routes.pending.setdefault(key, activate) is activate


def _make_defer_cancel(
    func_ref: ref[FunctionType], act_ref: ref[Callable[[], bool]], key: int
) -> Callable[[], None]:
    def cancel() -> None:
        fn = func_ref()
        act = act_ref()
        if fn is None or act is None:
            return
        with _INPLACE_LOCK:
            current = _CLASS_LOADERS.get(fn)
            if current is not None and current.pending.get(key) is act:
                del current.pending[key]
                current.restore_if_empty()

    return cancel


def defer_class_loader(owner: type, activate: Callable[[], bool]) -> Callable[[], None]:
    """Make an already captured class loader check auto activation at call time.

    Returns an idempotent cancel callback that removes this pending entry and
    restores the original classmethod code when no TinyFused routes remain.
    """
    name = "from_pretrained"
    defining = _defining_classmethod(owner, name)
    if defining is None:
        return _noop_cancel
    # Validate weakrefability before mutating the target classmethod.
    act_ref = ref(activate)
    candidate = _prepare_routes(defining, name)
    function = candidate.patch._function
    func_ref = ref(function)
    key = id(owner)
    if not _register_pending_loader(candidate, function, key, activate):
        return _noop_cancel
    return _make_defer_cancel(func_ref, act_ref, key)


def _look_up(
    name: str, path: Any, target: Any = None, without: Any = None
) -> ModuleSpec | None:
    """Ask the finders one after another, as an import does."""
    for finder in list(sys.meta_path):
        find = None if finder is without else getattr(finder, "find_spec", None)
        if find is not None and (spec := find(name, path, target)) is not None:
            return cast(ModuleSpec, spec)
    return None


def importable(module: str) -> bool:
    """Tell whether there is such a module, without importing the packages around it, as ``importlib.util.find_spec`` does."""
    if module in sys.modules:
        return sys.modules[module] is not None
    name, path = "", None
    for part in module.split("."):
        name = f"{name}.{part}" if name else part
        if name in sys.modules:
            found: Any = sys.modules[name]
            path = getattr(found, "__dict__", {}).get(
                "__path__", ()
            )  # a lookup could make a lazy package import something
        else:
            found = _look_up(name, path)
            path = getattr(found, "submodule_search_locations", None) or ()
        if found is None:
            return False
    return True


class _Waiting(MetaPathFinder):
    """Lets the other finders load a module and runs what waits for it. Without that it is not in ``sys.meta_path``.

    One library can import another one before it has its own classes, as sentence_transformers does with transformers.
    So everything that waits runs when the import that the program asked for is over.
    """

    def __init__(self) -> None:
        self.actions: dict[str, list[Callable[[], object]]] = {}
        self.thread = local()  # depth: awaited modules inside each other whose code runs now, done: those that ran

    def update(self, module: str, action: Callable[[], object], *, waits: bool) -> None:
        with _INPLACE_LOCK:
            actions = self.actions.setdefault(module, [])
            if waits:
                actions.append(action)
            elif action in actions:
                actions.remove(action)
            if not actions:
                del self.actions[module]
            if self.actions and self not in sys.meta_path:
                sys.meta_path.insert(0, self)
            elif not self.actions and self in sys.meta_path:
                sys.meta_path.remove(self)

    def find_spec(
        self, name: str, path: Any = None, target: Any = None
    ) -> ModuleSpec | None:
        if name not in self.actions:
            return None
        spec = _look_up(name, path, target, self)
        if spec is None or spec.loader is None:
            return spec
        execute = spec.loader.exec_module

        def exec_module(module: ModuleType) -> None:
            mine = vars(self.thread)
            mine["depth"] = mine.get("depth", 0) + 1
            try:
                execute(module)
                mine.setdefault("done", []).append(module.__name__)
            finally:
                mine["depth"] -= 1
                for done_name in mine.pop("done", ()) if not mine["depth"] else ():
                    for action in list(self.actions.get(done_name, ())):
                        self.update(done_name, action, waits=False)
                        action()

        spec.loader.exec_module = exec_module  # type: ignore[method-assign]
        return spec


_WAITING = _Waiting()


def after_import(module: str, action: Callable[[], object]) -> Callable[[], None]:
    """Call ``action`` when the program has imported ``module``: now if it has, and never if it does not.

    The function that is returned takes this back.
    """
    if module in sys.modules:
        action()
    else:
        _WAITING.update(module, action, waits=True)
    return lambda: _WAITING.update(module, action, waits=False)


class ClassLoaderPatch:
    """Route retained classmethods, including a loader shared by several classes."""

    def __init__(
        self, owner: type, defining: type, name: str, factory: _MethodFactory
    ) -> None:
        self.owner = owner
        self._routes = _prepare_routes(defining, name)
        self.function = self._routes.patch._function
        self._key = id(owner)

        def call_next(cls: type, *args: Any, **kwargs: Any) -> Any:
            return self._routes.call_after(self._key, self, cls, *args, **kwargs)

        self._method = factory(call_next)

    def apply(self) -> None:
        """Publish the prepared route and take over any deferred activation."""
        with _INPLACE_LOCK:
            routes = _CLASS_LOADERS.get(self.function)
            if routes is None:
                try:
                    self._routes.patch.apply()
                except Exception:
                    self._routes.patch.restore()
                    raise
                routes = _CLASS_LOADERS[self.function] = self._routes
            elif (
                routes.patch._orig_code is not self._routes.patch._orig_code
                or self.function.__code__ is not routes.patch._code
            ):
                raise RuntimeError("class loader changed during patching")
            self._routes = routes
            chain = routes.methods.setdefault(self._key, [])
            if self in chain:
                raise RuntimeError("class loader already routed")
            chain.append(self)
            routes.pending.pop(self._key, None)

    def restore(self) -> None:
        """Restore the shared loader when its last route is removed."""
        with _INPLACE_LOCK:
            routes = self._routes
            chain = routes.methods.get(self._key)
            if not chain or self not in chain:
                return
            chain.remove(self)
            if not chain:
                del routes.methods[self._key]
            routes.restore_if_empty()
