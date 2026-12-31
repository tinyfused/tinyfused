# SPDX-License-Identifier: MIT
"""Recheck what a CPython dictionary or type event cannot see."""

from __future__ import annotations

import sys
from collections import OrderedDict
from itertools import chain
from operator import attrgetter, is_
from types import FunctionType, UnionType
from typing import Any
from weakref import ref

from . import _model_watch as shared
from ._watch_plain import Plain, plan
from ._watch_record import _Image, frozen

# A full pass over 64 small Linear layers cost about 24 ordinary field
# comparisons on the test host. This only controls when to rebuild a guard.
_STABLE_CALLS = 24
_TRACKED = (dict, OrderedDict, list, tuple, set, frozenset, property, classmethod)


_ATOMS = (type(None), bool, int, float, str)


class _Slow(Exception):
    """A graph requiring full comparison even when no dictionary changed."""


class _Unusual(TypeError):
    """A descriptor that needs its full image on every call."""


class _Values:
    """A tuple or dictionary of plain values, as ``__defaults__`` and ``__kwdefaults__`` are."""

    __slots__ = ("address", "items", "kinds")

    def __init__(self, data: Any) -> None:
        self.address, self.items, self.kinds = self._read(data)
        if type(data) not in (tuple, dict) or any(kind not in _ATOMS for kind in self.kinds):
            raise _Unusual

    @staticmethod
    def _read(data: Any) -> tuple[int, tuple[Any, ...], tuple[type, ...]]:
        keys = tuple(data) if type(data) is dict else ()
        values = tuple(data.values()) if keys else tuple(data)
        return id(data), keys + values, tuple(map(type, keys + values))

    def match(self, data: Any) -> bool:
        return data is not None and self._read(data) == (self.address, self.items, self.kinds)


class _Function:
    """A function with its code and defaults, none of them kept alive."""

    __slots__ = ("code", "function", "options")

    def __init__(self, fn: Any) -> None:
        if type(fn) is not FunctionType:
            raise _Unusual
        self.function, self.code = ref(fn), ref(fn.__code__)
        self.options = [None if x is None else _Values(x) for x in (fn.__defaults__, fn.__kwdefaults__)]

    def match(self, fn: Any) -> bool:
        if fn is None or fn is not self.function() or fn.__code__ is not self.code():
            return False
        usual, named = self.options
        return (fn.__defaults__ is None if usual is None else usual.match(fn.__defaults__)) and (
            fn.__kwdefaults__ is None if named is None else named.match(fn.__kwdefaults__)
        )


class _Held:
    """One value on a descriptor: plain, a union of classes, a dictionary of these, or a live object."""

    __slots__ = ("kind", "parts", "value")

    def __init__(self, x: Any) -> None:
        self.kind, self.parts, self.value = type(x), None, x
        if self.kind in _ATOMS:
            return
        if self.kind is UnionType:
            self.value, self.parts = id(x), [_Held(item) for item in x.__args__]
        elif self.kind is dict:
            self.value, self.parts = (id(x), tuple(x)), [_Held(item) for item in x.values()]
        elif self.kind in (*_TRACKED, FunctionType) or isinstance(x, (dict, list, tuple, set, frozenset)):
            raise _Unusual
        else:
            try:
                self.value = ref(x)
            except TypeError as error:
                raise _Unusual from error

    def match(self, x: Any) -> bool:
        kind = type(x)
        if kind is not self.kind:
            return False
        if kind in _ATOMS:
            return bool(x == self.value)
        if self.parts is None:
            return x is self.value()
        address, items = (id(x), x.__args__) if kind is UnionType else ((id(x), tuple(x)), x.values())
        return address == self.value and all(part.match(item) for part, item in zip(self.parts, items, strict=True))


class _Descriptor:
    """Compare a property or a classmethod in place. Building its image again costs ten times as much."""

    __slots__ = ("address", "functions", "kind", "options")

    def __init__(self, item: Any) -> None:
        self.kind, self.address = type(item), id(item)
        self.functions = [None if fn is None else _Function(fn) for fn in self._accessors(item)]
        self.options = [(key, _Held(x)) for key, x in self._options(item)]

    @staticmethod
    def _accessors(item: Any) -> tuple[Any, ...]:
        if type(item) is property:
            return item.fget, item.fset, item.fdel
        if type(item) is classmethod:
            return (item.__func__,)
        raise _Unusual

    @staticmethod
    def _options(item: Any) -> tuple[tuple[str, Any], ...]:
        return (("__doc__", item.__doc__),) if type(item) is property else tuple(vars(item).items())

    def match(self, item: Any) -> bool:
        if type(item) is not self.kind or id(item) != self.address:
            return False
        for saved, fn in zip(self.functions, self._accessors(item), strict=True):
            if fn is not None if saved is None else not saved.match(fn):
                return False
        options = self._options(item)
        return len(options) == len(self.options) and all(
            key == name and saved.match(x) for (name, saved), (key, x) in zip(self.options, options, strict=True)
        )


_PROPERTY = attrgetter("fget", "fset", "fdel", "__doc__")
_FUNCTION = attrgetter("__code__", "__defaults__", "__kwdefaults__")


def _lasting(fn: Any) -> bool:
    """Whether a function belongs to an imported module and holds nothing of a model."""
    return (
        type(fn) is FunctionType
        and fn.__closure__ is None
        and fn.__kwdefaults__ is None
        and not vars(fn)
        and "<locals>" not in fn.__qualname__
        and all(type(x) in _ATOMS for x in fn.__defaults__ or ())
        and fn.__globals__ is vars(sys.modules.get(fn.__module__, sys))
    )


class _Library:
    """Descriptors written in imported modules. These may be kept alive, so one pass compares identities."""

    def __init__(self) -> None:
        self.properties: list[Any] = []
        self.methods: list[Any] = []
        self.functions: list[Any] = []
        self.parts: list[Any] = []
        self.notes: list[Any] = []

    def add(self, item: Any) -> bool:
        if type(item) is property:
            functions = [fn for fn in (item.fget, item.fset, item.fdel) if fn is not None]
            if type(item.__doc__) not in _ATOMS or not all(map(_lasting, functions)):
                return False
            self.properties.append(item)
        elif type(item) is classmethod:
            functions, notes = [item.__func__], self._copied(vars(item))
            if not _lasting(item.__func__) or any(type(x) not in (*_ATOMS, dict) for x in notes.values()):
                return False
            self.methods.append(item)
            self.notes.append(notes)
        else:
            return False
        self.functions += functions
        return True

    @staticmethod
    def _copied(notes: dict[str, Any]) -> dict[str, Any]:
        """Copy the annotations as well, a dictionary that somebody can write to."""
        return {key: dict(x) if type(x) is dict else x for key, x in notes.items()}

    def seal(self) -> None:
        self.parts = self._parts()

    def _parts(self) -> list[Any]:
        return [
            *chain.from_iterable(map(_PROPERTY, self.properties)),
            *map(attrgetter("__func__"), self.methods),
            *chain.from_iterable(map(_FUNCTION, self.functions)),
        ]

    def match(self) -> bool:
        return all(map(is_, self._parts(), self.parts)) and all(
            vars(item) == saved for item, saved in zip(self.methods, self.notes, strict=True)
        )


class Pinned:
    """Keep the original comparison handle coupled to its exact tensor weakrefs."""

    def __init__(self, weights: Any, handle: int, free: Any) -> None:
        self.weights, self.handle, self.free = weights, handle, free

    def __del__(self) -> None:
        handle = getattr(self, "handle", 0)
        if handle and self.free is not None:
            self.handle = 0
            self.free(handle)


class Guard:
    """One generation of watched owners and one immutable borrowed tensor handle."""

    def __init__(
        self, torch: Any, walk: Any, snapshot: Any, pw: Any, stamp: int
    ) -> None:
        self.pw, self.stamp = pw, stamp
        self.pending = 0
        self.stable = 0
        self.plain = plan(torch, walk, snapshot)
        self.modules = [(ref(m), ref(type(m)), id(vars(m))) for m in walk.modules]
        self.empty: list[Any] = []
        self.simple: list[Any] = []
        self.complex: list[Any] = []
        self.descriptors: list[Any] = []
        self.library = _Library()
        self.names: list[Any] = []
        watched: list[Any] = []
        self.ordered: list[Any] = []
        seen: set[int] = set()
        for module in walk.modules:
            owner = ref(module)
            if pw.watch_dict(vars(module)) != 1:
                raise _Slow
            watched.append(vars(module))
            for name, value in vars(module).items():
                if name not in snapshot._derived:
                    self._scan(torch, seen, owner, (name,), value, watched)
        classes = tuple(dict.fromkeys(type(m) for m in walk.modules))
        self._types(torch, seen, classes, watched)
        self.library.seal()
        codes = shared._codes(classes, snapshot._names)
        half = len(codes) // 2
        self.functions = [
            (ref(fn), ref(code))
            for fn, code in zip(codes[:half], codes[half:], strict=True)
            if code is not None
        ]
        self.weights = snapshot._weights
        self.pins = snapshot._pins
        self.layer_handle = 0
        self.held = False
        self.loose = self.empty
        if (
            self.pins is not None
            and self.pins.weights is self.weights
            and self.pins.free is pw.free_tensor_watch
            and not snapshot._derived
            and getattr(pw, "make_model_watch", None) is not None
            and pw.free_model_watch is not None
            and pw.check_model_watch is not None
        ):
            # Only lend objects we can pin again, or whose end is an event of a
            # watched dictionary. A function can go without one, and stays in Python.
            modules = list(walk.modules)
            inside = {id(value) for data in watched for value in data.values()}
            self.held = self._hangs(walk, watched, inside)
            sets = [source() for source in self.empty] if self.held else []
            sets = [item for item in sets if id(item) in inside]
            lent = set(map(id, sets))
            self.loose = [source for source in self.empty if id(source()) not in lent]
            self.layer_handle = pw.make_model_watch(
                modules, list(map(type, modules)), list(map(vars, modules)), [], sets, [], []
            )

    def __del__(self) -> None:
        handle = getattr(self, "layer_handle", 0)
        if handle:
            self.layer_handle = 0
            self.pw.free_model_watch(handle)

    @staticmethod
    def _hangs(walk: Any, watched: list[Any], inside: set[int]) -> bool:
        """Whether watched dictionaries hold every layer and every tensor."""
        dicts = set(map(id, watched))
        return all(id(owner) in dicts for owner, _ in walk.places) and all(
            id(module) in inside for module in walk.modules[1:]
        )

    def at_once(self, model: Any, gen: int, details: bool = True) -> bool:
        """Compare all of it, or without ``details`` only what one native call sees.

        The latter is for the second look of one request, around the read of the weights.
        """
        if not self.layer_handle or not gen or gen != self.stamp:
            return False
        if self.held:
            # The native call compares the generation first. While it stands, the
            # watched dictionaries still hold every object that the handles name.
            same = self.pw.check_model_watch(self.layer_handle, self.pins.handle, gen) == 1
            return bool(same and (not details or self._details_match(self.loose)))
        # Keep every borrowed address alive through the native call. A cache
        # entry can outlive a removed child, even when the root still exists.
        modules = [source() for source, _, _ in self.modules]
        weights = [source() for source in self.weights]
        if modules[0] is not model or any(x is None for x in modules + weights):
            return False
        return bool(
            self._details_match(self.empty)
            and self.pw.check_model_watch(self.layer_handle, self.pins.handle, gen) == 1
        )

    def _types(self, torch: Any, seen: set[int], classes: tuple[type, ...], watched: list[Any]) -> None:
        bases = dict.fromkeys(b for cls in classes for b in cls.__mro__)
        for cls in bases:
            if cls is object:
                continue
            if self.pw.watch_type(cls) != 1:
                raise _Slow
            if cls is not torch.nn.Module:
                for name, value in shared._values(vars(cls)).items():
                    self._scan(torch, seen, ref(cls), (name,), value, watched)

    def _scan(
        self, torch: Any, seen: set[int], owner: Any, path: tuple[Any, ...], item: Any, watched: list[Any]
    ) -> None:
        kind = type(item)
        # A descriptor can be reinitialized, or its function's code replaced,
        # without an assignment to the class dictionary.
        if (kind not in _TRACKED and not frozen(kind)) or id(item) in seen:
            return
        seen.add(id(item))
        if isinstance(item, dict):
            self._watch_items(item, watched)
            for key, value in item.items():
                self._scan(torch, seen, owner, (*path, key), value, watched)
            if frozen(kind):
                self._watch_items(vars(item), watched)
                # A path cannot lead to an attribute, so what changes without an event has to be in the dictionary too.
                if any(type(x) in _TRACKED and id(x) not in seen for x in vars(item).values()):
                    raise _Slow
        elif kind is tuple:
            for key, value in enumerate(item):
                self._scan(torch, seen, owner, (*path, key), value, watched)
        else:
            self._mutable(torch, owner, path, item)

    def _watch_items(self, item: Any, watched: list[Any]) -> None:
        if self.pw.watch_dict(item) != 1:
            raise _Slow
        watched.append(item)
        if type(item) is not dict and len(item) > 1:  # an ordered one can be sorted anew without an event
            if any(type(k) not in (str, int) for k in item):
                raise _Slow
            self.ordered.append((ref(item), tuple(item)))

    def _mutable(
        self, torch: Any, owner: Any, path: tuple[Any, ...], item: Any
    ) -> None:
        if type(item) is set and not item:
            self.empty.append(ref(item))
            return
        if any(type(k) not in (str, int) for k in path):
            raise _Slow
        if type(item) is list and all(type(x) in (str, int, float, bool) for x in item):
            self.simple.append(
                (owner, path, id(item), tuple(item), tuple(map(type, item)))
            )
        elif self.library.add(item):
            return
        elif type(item) is set and all(type(x) is str for x in item):
            self.names.append((owner, path, id(item), frozenset(item)))
        else:
            try:
                self.descriptors.append((owner, path, _Descriptor(item)))
            except _Unusual:
                self.complex.append((owner, path, _Image(torch).token(item)))

    @staticmethod
    def _resolve(owner: Any, path: Any) -> Any:
        value: Any = vars(owner())
        for key in path:
            value = value[key]
        return value

    def _mutable_matches(self, empty: list[Any]) -> bool:
        for source in empty:
            current = source()
            if current is None or current:
                return False
        for owner, path, address, contents, kinds in self.simple:
            data = self._resolve(owner, path)
            if (
                id(data) != address
                or tuple(map(type, data)) != kinds
                or tuple(data) != contents
            ):
                return False
        for owner, path, address, contents in self.names:
            data = self._resolve(owner, path)
            if id(data) != address or data != contents or any(type(x) is not str for x in data):
                return False
        return self.library.match() and self._objects_match()

    def _objects_match(self) -> bool:
        for owner, path, saved in self.descriptors:
            if not saved.match(self._resolve(owner, path)):
                return False
        for owner, path, saved in self.complex:
            import torch

            if _Image(torch).token(self._resolve(owner, path)) != saved:
                return False
        for source, keys in self.ordered:
            if tuple(source()) != keys:
                return False
        return True

    def matches(self, model: Any) -> bool:
        if self.modules[0][0]() is not model:
            return False
        for source, kind, address in self.modules:
            current = source()
            if (
                current is None
                or type(current) is not kind()
                or id(vars(current)) != address
            ):
                return False
        return self._details_match(self.empty)

    def _details_match(self, empty: list[Any]) -> bool:
        for method, code in self.functions:
            fn = method()
            if fn is None or fn.__code__ is not code():
                return False
        return self._mutable_matches(empty)

    def checked(self, model: Any, snapshot: Any) -> tuple[bool, bool | None]:
        stamp = self.pw.gen()
        if stamp == self.stamp:
            fields: Guard | Plain = self
        else:
            # Compare every field on every request after a generation change.
            # Delay rebuilding the native guard while unrelated writes recur.
            if self.pending != stamp:
                self.pending = stamp
                self.stable = 0
            # A combined native answer also backs PackedModel's settings.
            # PackedModel checks the layers on both sides of the weight read.
            # Rebuild on the second check, after one stable plain comparison.
            limit = 1 if self.layer_handle else _STABLE_CALLS
            if self.stable >= limit or self.plain is None:
                return False, None
            self.stable += 1
            fields = self.plain
        result = self.moved(snapshot)
        if result is None or not fields.matches(model) or self.pw.gen() != stamp:
            return False, None
        return True, result

    def moved(self, snapshot: Any) -> bool | None:
        # Native entries borrow Python objects. Pin *these* tensors locally
        # through the call and reject before entering C if any already died.
        live = [source() for source in self.weights]
        if any(x is None for x in live):
            return None
        pins = self.pins
        if (
            pins is not None
            and pins.weights is self.weights
            and pins.free is self.pw.free_tensor_watch
            and pins.handle
            and self.pw.check_tensor_watch is not None
            and self.pw.check_tensor_watch(pins.handle) == 2
        ):
            return False
        if snapshot._placed(live) != snapshot._layout:
            return None
        return bool(snapshot._changing(live) != snapshot._changes)


def arm(torch: Any, walk: Any, snapshot: Any, pw: Any, stamp: int) -> Guard | None:
    """Watch dictionaries and types only after the original watcher was available."""
    try:
        return Guard(torch, walk, snapshot, pw, stamp)
    except (_Slow, TypeError, RecursionError):
        return None
