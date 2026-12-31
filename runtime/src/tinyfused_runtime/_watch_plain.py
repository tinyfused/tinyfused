# SPDX-License-Identifier: MIT
"""Recheck common module fields in Python without rebuilding the object graph."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any
from weakref import ref

from . import _model_watch as shared
from ._watch_record import _METADATA, _Image, frozen


class _Fields:
    """A comparison plan containing only built-in keys, scalar values and weak identities."""

    def __init__(self, data: Any, torch: Any, nested: bool = False) -> None:
        if any(type(key) not in (str, int) for key in data):
            raise TypeError("custom keys need full comparison")
        self.count = len(data)
        self.keys = tuple(data) if nested else None
        self.atoms: list[Any] = []
        self.empty: list[Any] = []
        self.weak: list[Any] = []
        self.tables: list[Any] = []
        self.containers: list[Any] = []
        for key, value in data.items():
            self._field(key, value, torch)

    def _field(self, key: Any, value: Any, torch: Any) -> None:
        kind = type(value)
        if kind in (bool, int, float, bytes, complex, str, type(None)):
            self.atoms.append((key, value))
        elif kind in (dict, OrderedDict, list, tuple, set) and not value:
            self.empty.append((key, kind, id(value)))
        elif kind in (dict, OrderedDict):
            self.tables.append((key, kind, id(value), _Fields(value, torch, True)))
        elif kind in _METADATA or frozen(kind) or isinstance(value, (list, tuple, set, frozenset)):
            self.containers.append((key, _Image(torch).token(value)))
        else:
            self.weak.append((key, ref(value)))

    def matches(self, data: Any) -> bool:
        if len(data) != self.count or (
            self.keys is not None and tuple(data) != self.keys
        ):
            return False
        for key, kind, address in self.empty:
            live = data[key]
            if type(live) is not kind or id(live) != address or live:
                return False
        return self._leaves(data) and self._nested(data)

    def _leaves(self, data: Any) -> bool:
        for key, value in self.atoms:
            live = data[key]
            if live is not value and (type(live) is not type(value) or live != value):
                return False
        for key, source in self.weak:
            live = source()
            if live is None or data[key] is not live:
                return False
        return True

    def _nested(self, data: Any) -> bool:
        for key, kind, address, table in self.tables:
            live = data[key]
            if type(live) is not kind or id(live) != address or not table.matches(live):
                return False
        for key, image in self.containers:
            import torch

            if _Image(torch).token(data[key]) != image:
                return False
        return True


class Plain:
    """Check all layers, class settings and code identities on every request."""

    def __init__(self, torch: Any, walk: Any, snapshot: Any) -> None:
        self.names = snapshot._names
        self.derived = snapshot._derived
        self.layers = [
            (
                ref(m),
                ref(type(m)),
                id(vars(m)),
                _Fields(shared._without(vars(m), self.derived), torch),
            )
            for m in walk.modules
        ]
        classes = tuple(dict.fromkeys(type(m) for m in walk.modules))
        self.classes = [
            (ref(cls), tuple(ref(base) for base in cls.__mro__)) for cls in classes
        ]
        self.options = [
            _Fields(shared._values(ns), torch) for ns in shared._namespaces(classes)
        ]
        self.codes = [
            None if value is None else ref(value)
            for value in shared._codes(classes, self.names)
        ]

    def matches(self, model: Any) -> bool:
        if self.layers[0][0]() is not model:
            return False
        for source, kind, address, fields in self.layers:
            layer = source()
            if layer is None or type(layer) is not kind() or id(vars(layer)) != address:
                return False
            if not fields.matches(shared._without(vars(layer), self.derived)):
                return False
        return self._same_classes()

    def _same_classes(self) -> bool:
        classes: list[type] = []
        for source, lineage in self.classes:
            cls = source()
            if cls is None or len(cls.__mro__) != len(lineage):
                return False
            if any(
                saved() is not base
                for saved, base in zip(lineage, cls.__mro__, strict=True)
            ):
                return False
            classes.append(cls)
        namespaces = shared._namespaces(classes)
        if len(namespaces) != len(self.options):
            return False
        for fields, namespace in zip(self.options, namespaces, strict=True):
            if not fields.matches(shared._values(namespace)):
                return False
        current = shared._codes(classes, self.names)
        return all(
            item is None if saved is None else item is not None and saved() is item
            for item, saved in zip(current, self.codes, strict=True)
        )


def plan(torch: Any, walk: Any, snapshot: Any) -> Plain | None:
    """Use a full graph comparison if field checks cannot represent this model."""
    try:
        return Plain(torch, walk, snapshot)
    except (TypeError, RecursionError):
        return None
