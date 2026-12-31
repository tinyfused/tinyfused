# SPDX-License-Identifier: MIT
"""Prototype of a cache key that owns no live Python containers from a module."""

from __future__ import annotations

from collections import OrderedDict
from types import (
    FunctionType,
    GetSetDescriptorType,
    MethodType,
    MethodWrapperType,
    UnionType,
)
from typing import Any
from weakref import ref

from . import _model_watch as shared
from ._model_watch import _namespaces, _Snapshot, _values, _Walk

_METADATA = (UnionType, property, classmethod, GetSetDescriptorType)


def frozen(kind: type) -> bool:
    """Whether this is the dictionary of Diffusers that holds the settings of a layer, and holds them again as attributes."""
    return kind.__name__ == "FrozenDict" and kind.__module__ == "diffusers.configuration_utils"


class _Uncacheable(TypeError):
    """Keep the one checked call but do not publish an ambiguous cache key."""


class _Identity:
    """Identity of a live referent. Do not compare weak references by value."""

    def __init__(self, obj: Any) -> None:
        try:
            self.live = ref(obj)
        except TypeError as error:
            raise _Uncacheable(type(obj).__name__) from error

    def __eq__(self, other: object) -> bool:
        saved = self.live()
        return (
            isinstance(other, _Identity) and saved is not None and saved is other.live()
        )


class _Scalar(_Identity):
    """Keep scalar equality for shape-only checks without retaining tensor attributes."""

    def __init__(self, tensor: Any) -> None:
        super().__init__(tensor)
        self.value = tensor.detach()

    def __eq__(self, other: object) -> bool:
        return super().__eq__(other) or (
            isinstance(other, _Scalar) and bool(self.value == other.value)
        )


class _Image:
    """Number aliases while reading a live graph and keep immutable data only."""

    def __init__(self, torch: Any, shapes: bool = False) -> None:
        self._seen: set[int] = set()
        self._active: set[int] = set()
        self._scalar = torch.Tensor if shapes else None
        self._atoms: tuple[type, ...] = (
            type(None),
            bool,
            int,
            float,
            bytes,
            complex,
            str,
            range,
        )
        self._atoms += tuple(
            getattr(torch, name)
            for name in ("dtype", "device", "Size")
            if hasattr(torch, name)
        )

    def fields(self, data: Any, ignore: tuple[str, ...] = ()) -> tuple[Any, ...]:
        return tuple(
            (self.token(key), self.token(value))
            for key, value in data.items()
            if key not in ignore
        )

    def token(self, value: Any) -> Any:
        kind = type(value)
        if kind is self._scalar and value.numel() == 1:
            return _Scalar(value)
        if kind in self._atoms:
            return kind, value
        if kind in _METADATA:
            return self._metadata(value)
        if kind is MethodWrapperType and isinstance(value.__self__, type):
            return (
                kind,
                _Identity(value.__self__),
                _Identity(value.__objclass__),
                value.__name__,
            )
        if kind in (dict, OrderedDict, list, tuple, set, frozenset):
            return self._container(value)
        if kind is ref or kind.__module__ == "transformers.core_model_loading":
            return self._note(value)
        if frozen(kind):
            return self._container(value), self.fields(vars(value))
        if isinstance(value, (dict, list, tuple, set, frozenset)):
            raise _Uncacheable(kind.__name__)
        return _Identity(value)

    def _note(self, value: Any) -> Any:
        if type(value) is not ref:
            return type(value)  # tells how the weights were read, and no layer computes with it
        target = value()  # an LSTM keeps a reference to each of its weights
        return ref, target if target is None else _Identity(target)

    def _metadata(self, value: Any) -> tuple[Any, ...]:
        # These built-ins do not support weakrefs. A descriptor can lead to
        # the model through a closure, and even a union can own a local class.
        # Check the live components as well as the wrapper's address.
        key = id(value)
        if key in self._active:
            raise _Uncacheable("recursive descriptor")
        self._active.add(key)
        try:
            return type(value), key, self._parts(value)
        finally:
            self._active.remove(key)

    def _parts(self, value: Any) -> tuple[Any, ...]:
        kind = type(value)
        if kind is UnionType:
            return tuple(self.token(item) for item in value.__args__)
        if kind is property:
            methods = value.fget, value.fset, value.fdel
            return tuple(self._accessor(fn) for fn in methods), self.token(
                value.__doc__
            )
        if kind is classmethod:
            return self._accessor(value.__func__), self.token(vars(value))
        if kind is GetSetDescriptorType:
            return _Identity(value.__objclass__), self.token(value.__name__)
        raise _Uncacheable(kind.__name__)

    def _accessor(self, fn: Any) -> Any:
        if type(fn) in (FunctionType, MethodType):
            return (
                _Identity(fn),
                _Identity(fn.__code__),
                self.token(fn.__defaults__),
                self.token(fn.__kwdefaults__),
            )
        return self.token(fn)

    def _container(self, value: Any) -> tuple[Any, ...]:
        # A plain list or dict cannot be weakly referenced. The address alone
        # never earns a hit. Walk all contents again on every comparison.
        key = id(value)
        if key in self._seen:
            return ("alias", key)
        self._seen.add(key)
        if isinstance(value, dict):
            fields = self.fields(value)
        else:
            fields = tuple(self.token(item) for item in value)
        return type(value), key, fields


def _describe(
    torch: Any,
    walk: _Walk,
    names: tuple[str, ...],
    derived: tuple[str, ...],
    shapes: bool,
) -> tuple[Any, ...]:
    image = _Image(torch, shapes)
    layers = tuple(
        (_Identity(m), _Identity(type(m)), id(vars(m)), image.fields(vars(m), derived))
        for m in walk.modules
    )
    classes = tuple(dict.fromkeys(type(m) for m in walk.modules))
    # Distinct bases can expose identical fields but change isinstance or super.
    lineage = tuple(tuple(_Identity(base) for base in cls.__mro__) for cls in classes)
    options = tuple(image.fields(_values(ns)) for ns in _namespaces(classes))
    methods = tuple(image.token(item) for item in shared._codes(classes, names))
    return layers, lineage, options, methods


def _paths(torch: Any, walk: _Walk) -> tuple[Any, ...]:
    image = _Image(torch)
    parents = tuple(
        image.token(parent)
        for parent in walk.containers
        if isinstance(parent, dict)
        and any(isinstance(v, torch.nn.Module) for v in parent.values())
    )
    return parents, tuple(image.token(key) for _, key in walk.places)


class Record(_Snapshot):
    """Keep weak identities and give each native handle a single owner."""

    def __init__(
        self, snapshot: _Snapshot, torch: Any, model: Any, values: bool
    ) -> None:
        from ._watch_fast import Pinned

        if snapshot.tensors and not snapshot._fast_types_ok:
            raise _Uncacheable("custom tensor")
        self._root = snapshot._root
        self._watched = snapshot._watched
        self._guard: Any = None
        self._shapes = not values
        self._derived = snapshot._derived
        self._names = snapshot._names
        self._ids = snapshot._ids
        self._marks = snapshot._marks
        self._mark_gen = snapshot._mark_gen
        self._has_inference = snapshot._has_inference
        self._changes = snapshot._changes
        self._layout = snapshot._layout
        self._homes = snapshot._homes
        self.tensors = snapshot.tensors
        walk = _Walk(torch, model, self._derived)
        self._layers = tuple(_Identity(m) for m in walk.modules)
        self._paths = _paths(torch, walk)
        self._image = _describe(torch, walk, self._names, self._derived, self._shapes)
        # A dirty dictionary must not reset the reference tensor versions.
        self._pins = None
        if snapshot._fast_watch:
            self._pins = Pinned(self._weights, snapshot._fast_watch, snapshot._free_watch)
            snapshot._fast_watch = 0

    @property
    def generation(self) -> int:
        guard = self._guard
        if self._watched and guard is not None and guard.layer_handle:
            return int(guard.stamp)
        return 0

    def at_once(self, model: Any, gen: int, details: bool = True) -> bool:
        guard = self._guard
        return bool(
            gen
            and self._watched
            and guard is not None
            and guard.pw is shared._PYWATCH
            and guard.pins is self._pins
            and self._mark_gen == shared._MARK_GEN
            and self._root.matches(model)
            and guard.at_once(model, gen, details)
        )

    @property
    def tensors(self) -> list[Any]:
        return [item() for item in self._weights]

    @tensors.setter
    def tensors(self, live: list[Any]) -> None:
        self._weights = tuple(ref(x) for x in live)

    def same_layout(self, model: Any) -> bool:
        import torch

        if not self._root.matches(model):
            return False
        walk = _Walk(torch, model, self._derived)
        return self._image == _describe(
            torch, walk, self._names, self._derived, self._shapes
        )

    def _current(self) -> list[Any]:
        import torch

        model = self._root.model()
        if model is None or not self._root.matches(model):
            raise ValueError("model is gone or replaced")
        walk = _Walk(torch, model, self._derived)
        if self._layers != tuple(_Identity(m) for m in walk.modules):
            raise ValueError("changed layers")
        if self._paths != _paths(torch, walk):
            raise ValueError("changed tensor paths")
        tensors = [owner[key] for owner, key in walk.places]
        if len(tensors) != len(self._weights) or any(
            hold() is not live
            for hold, live in zip(self._weights, tensors, strict=True)
        ):
            raise ValueError("changed tensors")
        return tensors

    def same_memory(self) -> bool:
        return [x.data_ptr() for x in self._current()] == self._changes[0]

    def same_tensors(self) -> bool:
        return self._changing(self._current()) == self._changes

    def _fast_moved(self, model: Any) -> tuple[bool, bool | None]:
        guard = self._guard
        if guard is None:
            return False, None
        if not self._watched:
            tensors = self.tensors
            if any(x is None for x in tensors):
                return False, None
            if self._placed(tensors) != self._layout:
                return True, None
            result = self._changing(tensors) != self._changes
            if not guard.matches(model):
                return False, None
            return True, result
        pw = shared._PYWATCH
        if pw is None or guard.pw is not pw:
            return False, None
        observed: tuple[bool, bool | None] = guard.checked(model, self)
        return observed

    def moved(self, model: Any) -> bool | None:
        handled, changed = self._fast_moved(model)
        if handled:
            return changed
        state = self._checked(model)
        if state is None:
            return None
        _, tensors, guard, changes = state
        moved = any(
            ref() is not x for ref, x in zip(self._weights, tensors, strict=True)
        )
        changed = moved or changes != self._changes
        if not changed:
            self._guard = guard
        return changed

    def _generation(self) -> int:
        pw = shared._PYWATCH if self._watched else None
        return pw.gen() if pw is not None else 0

    def _unchanged(self, model: Any, generation: int, guard: Any) -> bool:
        # A list can change during the tensor read without any dict event.
        matches = guard.matches(model) if guard is not None else self.same_layout(model)
        return bool(matches) and generation == self._generation()

    def _checked(
        self, model: Any, *, following: bool = False
    ) -> tuple[tuple[Any, ...], list[Any], Any, tuple[list[Any], ...]] | None:
        # A collection of another watched model can also advance the global
        # generation. Re-read everything once, never publish the raced answer.
        for _ in range(2):
            generation = self._generation()
            state = self._read(model)
            if state is None:
                return None
            image, tensors, guard = state
            if following and self._housed(tensors) != self._homes:
                return None
            changes = self._changing(tensors)
            if self._unchanged(model, generation, guard):
                return image, tensors, guard, changes
        return None

    def _read(self, model: Any) -> tuple[tuple[Any, ...], list[Any], Any] | None:
        import torch

        from ._watch_fast import arm
        from ._watch_plain import plan

        self._guard = None
        if not self._root.matches(model):
            return None
        pw = shared._PYWATCH if self._watched else None
        stamp = pw.gen() if pw is not None else 0
        walk = _Walk(torch, model, self._derived)
        guard: Any = arm(torch, walk, self, pw, stamp) if stamp else None
        if not self._watched:
            guard = plan(torch, walk, self)
        image = _describe(torch, walk, self._names, self._derived, self._shapes)
        tensors = [owner[key] for owner, key in walk.places]
        if self._image != image or self._placed(tensors) != self._layout:
            return None
        return image, tensors, guard

    def follow(self) -> bool:
        from ._watch_fast import Pinned

        model = self._root.model()
        state = self._checked(model, following=True)
        if state is None:
            return False
        image, tensors, _, changes = state
        self._guard = None
        self._pins = None
        self._image = image
        self.tensors = tensors
        self._ids = [id(x) for x in tensors]
        self._marks = [shared._mark_value(x) for x in tensors]
        self._mark_gen = shared._MARK_GEN
        self._changes = changes
        self._has_inference = any(x is None for x in self._changes[1])
        pw = shared._PYWATCH
        if (
            self._watched
            and pw is not None
            and tensors
            and pw.make_tensor_watch is not None
            and pw.free_tensor_watch is not None
        ):
            handle = pw.make_tensor_watch(tensors, list(map(type, tensors)))
            if handle:
                self._pins = Pinned(self._weights, handle, pw.free_tensor_watch)
        return True


def record(snapshot: _Snapshot, torch: Any, model: Any, values: bool) -> Record | None:
    """Capture the graph before the slow checks, without persisting an opaque leaf."""
    try:
        return Record(snapshot, torch, model, values)
    except (_Uncacheable, RecursionError):
        return None
