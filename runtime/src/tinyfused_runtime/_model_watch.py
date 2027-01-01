# SPDX-License-Identifier: MIT
"""Check a PyTorch model once, then only notice that it is no longer the same.

A hook may run its kernel only on the network and the weights it was made for. To
find that out it hashes the description of every layer and the bytes of every
weight. That takes longer than many calls, so the answer is kept, yes or no, until
something about the model changes.

What counts as a change: a module, parameter, buffer or attribute that was
replaced, added, removed or reordered, also inside plain lists and dictionaries; a
hook; a method replaced on an instance, or one that runs a layer on its class; an
option on the class of a layer or its bases, where Ultralytics keeps some; and for
every tensor its address, layout, type, version counter and ``requires_grad``. A
step of an optimizer counts as well, because the fused ones leave no version. So does
a layer that takes the place of another, because PEFT merges an adapter unseen before
it puts the first layer back. An object of another kind, such as a configuration,
counts by identity only. A hook that depends on its fields has to read them itself.

What does not count: a write that PyTorch does not record in the version counter,
as in ``weight.data.add_(1)``. The same holds for an adapter that is merged in another
model with the same layers, as long as no layer is exchanged in either of them. A
kernel that reads the live weights computes with the new values. A hook that keeps
copies has to compare the values as well, with ``Reference``.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cache, partial
from itertools import chain, count
from operator import eq, is_, methodcaller
from threading import RLock
from types import FunctionType
from typing import Any
from weakref import WeakSet, ref

from ._torch_state import metal_flag

_METHODS = ("__call__", "_call_impl", "_wrapped_call_impl", "forward", "_conv_forward")
_UNREADABLE = (AttributeError, LookupError, TypeError, ValueError)
_NOTES = {f"_can_set_{part}_implementation_cached_value" for part in ("attn", "experts")}  # of Transformers 5


@dataclass(frozen=True)
class _PyWatch:
    gen: Callable[[], int]
    watch_dict: Callable[[Any], int]
    watch_type: Callable[[Any], int]
    check_vars: Callable[[list[Any], list[Any], list[Any]], int]
    check_tensors: Callable[[list[Any], list[Any], list[Any], list[Any]], int] | None = None
    calibrate_tensors: Callable[[list[Any], int, int, int], int] | None = None
    make_tensor_watch: Callable[[list[Any], list[Any]], int] | None = None
    check_tensor_watch: Callable[[int], int] | None = None
    free_tensor_watch: Callable[[int], None] | None = None
    fp_create: Callable[[list[int], list[int], int], int] | None = None
    fp_check: Callable[[int, int], int] | None = None
    fp_free: Callable[[int], None] | None = None
    fp_start: Callable[[int, int], int] | None = None
    fp_finish: Callable[[int, int], int] | None = None
    make_model_watch: Callable[..., int] | None = None
    check_model_watch: Callable[[int, int, int], int] | None = None
    free_model_watch: Callable[[int], None] | None = None


_PYWATCH: _PyWatch | None = None
_TENSOR_PROBE_DONE = False
_PROBE_ATTEMPTS = 8  # chance values in memory near a probe can hide which offset is the right one


def register_pywatch(
    gen: Callable[[], int],
    watch_dict: Callable[[Any], int],
    watch_type: Callable[[Any], int],
    check_vars: Callable[[list[Any], list[Any], list[Any]], int],
    check_tensors: Callable[[list[Any], list[Any], list[Any], list[Any]], int] | None = None,
    calibrate_tensors: Callable[[list[Any], int, int, int], int] | None = None,
    make_tensor_watch: Callable[[list[Any], list[Any]], int] | None = None,
    check_tensor_watch: Callable[[int], int] | None = None,
    free_tensor_watch: Callable[[int], None] | None = None,
    fp_create: Callable[[list[int], list[int], int], int] | None = None,
    fp_check: Callable[[int, int], int] | None = None,
    fp_free: Callable[[int], None] | None = None,
    fp_start: Callable[[int, int], int] | None = None,
    fp_finish: Callable[[int, int], int] | None = None,
    make_model_watch: Callable[..., int] | None = None,
    check_model_watch: Callable[[int, int, int], int] | None = None,
    free_model_watch: Callable[[int], None] | None = None,
) -> None:
    """Register the native PEP 699 dict/type watcher + C module-vars/tensor validator once per process."""
    global _PYWATCH
    if _PYWATCH is None:
        _PYWATCH = _PyWatch(
            gen,
            watch_dict,
            watch_type,
            check_vars,
            check_tensors,
            calibrate_tensors,
            make_tensor_watch,
            check_tensor_watch,
            free_tensor_watch,
            fp_create,
            fp_check,
            fp_free,
            fp_start,
            fp_finish,
            make_model_watch,
            check_model_watch,
            free_model_watch,
        )


def register_library(path: str, prefix: str, fingerprint: Callable[[Any], tuple[Any, ...]] | None = None) -> bool:
    """Register the watcher that the engine library at ``path`` exports, see native/common/tf_pywatch.h.

    False stands for a library without a watcher, so that the next one is asked.
    """
    import ctypes

    if _PYWATCH is not None:
        return True
    # Unlike CDLL, PyDLL keeps the GIL, which the Python C API needs.
    lib = ctypes.PyDLL(path)
    obj, u64, integer = ctypes.py_object, ctypes.c_ulonglong, ctypes.c_int

    def export(name: str, result: Any, *arguments: Any) -> Any:
        function = getattr(lib, f"{prefix}_pywatch_{name}", None)
        if function is not None:
            function.argtypes, function.restype = list(arguments), result
        return function

    start = export("init", integer)
    if start is None:
        return False
    if start() != 1:  # Python before 3.12 cannot watch
        return True
    fast = (
        export("calibrate_tensors", integer, obj, u64, u64, integer),
        export("make_tensor_watch", u64, obj, obj),
        export("check_tensor_watch", integer, u64),
        export("free_tensor_watch", None, u64),
    )
    whole = {
        "make_model_watch": export("make_model_watch", u64, *(obj,) * 7),
        "check_model_watch": export("check_model_watch", integer, u64, u64, u64),
        "free_model_watch": export("free_model_watch", None, u64),
    }
    register_pywatch(
        export("gen", u64),
        export("dict", integer, obj),
        export("type", integer, obj),
        export("check_vars", integer, obj, obj, obj),
        export("check_tensors", integer, obj, obj, obj, obj),
        *(fast if None not in fast else (None,) * 4),
        *(fingerprint(lib) if fingerprint else ()),
        **(whole if None not in whole.values() else {}),
    )
    return True


def _probe_tensors(torch: Any) -> list[Any]:
    """Make the CPU tensors that differ in one field each, in the order that calibrate_tensors expects."""
    empty = partial(torch.empty, device="cpu")  # whatever the default device is
    with torch.inference_mode(False), torch.no_grad():
        t0 = empty((3, 5, 7), dtype=torch.float16)
        t_view = t0.view(3, 5, 7)
        t_shape2 = empty((2, 4), dtype=torch.float16)
        t_off13 = t0.view(-1)[13:]
        t_off29 = t0.view(-1)[29:]
        t_f32 = empty((3, 5, 7), dtype=torch.float32)
        t_i64 = empty((3, 5, 7), dtype=torch.int64)
        t_v5 = empty((3, 5, 7), dtype=torch.float16)
        for _ in range(5):
            t_v5.add_(1)
        t_v11 = empty((3, 5, 7), dtype=torch.float16)
        for _ in range(11):
            t_v11.add_(1)
        t_neg = torch.ops.aten._neg_view(t0)
        t_rg1_a = empty((3, 5, 7), dtype=torch.float16, requires_grad=True)
        t_rg1_b = empty((3, 5, 7), dtype=torch.float16, requires_grad=True)
        t_rg0_a = empty((3, 5, 7), dtype=torch.float16, requires_grad=True)
        t_rg0_a.requires_grad_(False)
        t_rg0_b = empty((3, 5, 7), dtype=torch.float16, requires_grad=True)
        t_rg0_b.requires_grad_(False)
        return [
            t0, t_view, t_shape2, t_off13, t_off29,
            t_f32, t_i64, t_v5, t_v11, t_neg,
            t_rg1_a, t_rg1_b, t_rg0_a, t_rg0_b,
        ]


def _ensure_tensor_probe(torch: Any, pw: _PyWatch) -> None:
    """Live-calibrate C TensorImpl field offsets once per process using throwaway CPU tensors."""
    global _TENSOR_PROBE_DONE
    if _TENSOR_PROBE_DONE or pw.calibrate_tensors is None:
        return
    _TENSOR_PROBE_DONE = True
    held = []  # tensors of failed attempts stay, so that the next ones lie elsewhere
    try:
        for _ in range(_PROBE_ATTEMPTS):
            held.append(_probe_tensors(torch))
            where = (int(held[-1][0].data_ptr()), int(held[-1][5].data_ptr()))
            if pw.calibrate_tensors(held[-1], *where, int(torch.Tensor.__basicsize__)):
                return
    except (RuntimeError, *_UNREADABLE):
        return


def pywatch_handle() -> _PyWatch | None:
    """Return the active native watcher if registered, else None."""
    return _PYWATCH


class _Walk:
    """Everything reachable from a model through modules and built-in containers."""

    def __init__(self, torch: Any, model: Any, derived: tuple[str, ...] = ()) -> None:
        self._tensor = torch.Tensor
        self._derived = derived
        self._module = torch.nn.Module
        self.modules: list[Any] = []
        self.containers: list[Any] = []
        # The place of each tensor, because another tensor can take that place.
        self.places: list[tuple[Any, Any]] = []
        seen: set[int] = set()
        self._todo = [model]
        while self._todo:
            item = self._todo.pop()
            if id(item) not in seen:
                seen.add(id(item))
                self._visit(item)

    def _visit(self, item: Any) -> None:
        if isinstance(item, self._module):
            self.modules.append(item)
            self._open(vars(item), _without(vars(item), self._derived).items())
        elif isinstance(item, dict):
            self.containers.append(item)
            self._open(item, item.items())
        elif isinstance(item, (list, tuple, set, frozenset)):
            if isinstance(item, (list, set)):
                self.containers.append(item)
            ordered = item if isinstance(item, (list, tuple)) else tuple(item)
            self._open(ordered, enumerate(ordered))

    def _open(self, owner: Any, items: Iterable[tuple[Any, Any]]) -> None:
        for key, value in items:
            if isinstance(value, self._tensor):
                self.places.append((owner, key))
            else:
                self._todo.append(value)


def _without(attributes: dict[str, Any], names: tuple[str, ...]) -> dict[str, Any]:
    if not names:
        return attributes
    return {k: v for k, v in attributes.items() if k not in names}


def _plain(container: Any) -> Any:
    for kind in (dict, list):
        if isinstance(container, kind):
            return kind(container)
    return set(container)


def _codes(classes: Iterable[type], names: tuple[str, ...]) -> list[Any]:
    methods = [getattr(cls, name, None) for cls in classes for name in names]
    return [*methods, *(getattr(method, "__code__", None) for method in methods)]


def _namespaces(classes: Iterable[type]) -> list[Any]:
    """Return the attributes of the classes and of their bases below ``Module``."""
    from torch.nn import Module

    bases = dict.fromkeys(b for cls in classes for b in cls.__mro__)
    return [vars(b) for b in bases if b not in (Module, object)]


def _is_lazy_annotations(raw: dict[str, Any], key: str, value: Any) -> bool:
    """Return True for Python 3.10-3.14 lazy annotation caches carrying no mutation."""
    if key == "__annotate_func__":
        return value is None
    if key not in ("__annotations__", "__annotations_cache__") or type(value) is not dict:
        return False
    if not value:
        return True
    if key == "__annotations_cache__":
        existing = raw.get("__annotations__")
        if type(existing) is dict and existing.keys() == value.keys():
            return True
        annotate = raw.get("__annotate_func__")
        if callable(annotate):
            try:
                return bool(annotate(1) == value)
            except Exception:  # noqa: BLE001
                return False
    return False


def _values(names: Any) -> dict[str, Any]:
    """Return what is no method. The methods that run a layer are compared by name.

    Others may change: Transformers empties ``tie_weights`` on the class while it
    loads another model. It also notes on the class what it once read in its source.
    """
    raw = dict(names)
    return {
        k: v
        for k, v in raw.items()
        if not callable(v) and k not in _NOTES and not _is_lazy_annotations(raw, k, v)
    }


def _same_options(names: Any, saved: dict[str, Any]) -> bool:
    return names == saved or _values(names) == _values(saved)


def _versions(tensors: list[Any], has_inference: bool = False) -> list[int | None]:
    if has_inference:
        return [None if x.is_inference() else x._version for x in tensors]
    try:
        return [x._version for x in tensors]
    except RuntimeError:
        # A tensor made in inference mode has no counter.
        return [None if x.is_inference() else x._version for x in tensors]


class _Root:
    """Read live attributes without holding the model or its mutable dictionary."""

    def __init__(self, model: Any) -> None:
        self.model = ref(model)
        self.namespace = id(vars(model))
        self.callbacks: list[str] = []

    def weaken_callbacks(self, saved: dict[str, Any]) -> None:
        # A saved bound method or closure can also lead back to the model.
        for key, value in saved.items():
            if callable(value):
                try:
                    saved[key] = ref(value)
                except TypeError:
                    continue
                self.callbacks.append(key)

    def __getitem__(self, key: Any) -> Any:
        return vars(self.model())[key]

    def matches(self, model: Any) -> bool:
        return self.model() is model and id(vars(model)) == self.namespace

    def attributes(self) -> dict[str, Any]:
        current = vars(self.model())
        if self.callbacks:
            current = dict(current)
            for key in self.callbacks:
                current[key] = ref(current[key])
        return current


class _Snapshot:
    """The parts of one model, and the state of its tensors, at one moment."""

    def __init__(
        self,
        torch: Any,
        model: Any,
        methods: tuple[str, ...],
        derived: tuple[str, ...],
    ) -> None:
        walk = _Walk(torch, model, derived)
        # The model itself must stay free to be collected, so it is not kept here.
        self._modules = walk.modules[1:]
        self._types = [type(m) for m in walk.modules]
        self._root = _Root(model)
        self._sub_vars = [vars(m) for m in self._modules]
        self._derived = derived
        # The class has a derived attribute before the layer computes its own.
        self._computing = [
            i
            for i, m in enumerate(walk.modules)
            if any(hasattr(m, name) for name in derived)
        ]
        filled = [c for c in walk.containers if c]
        self._empty = [c for c in walk.containers if not c]
        self._filled = filled
        self._attributes = [dict(v) for v in self._own()]
        self._root.weaken_callbacks(self._attributes[0])
        self._contents = [_plain(c) for c in filled]
        # Another child brings other weights, but the places in the old one stay.
        self._parents = [
            (c, content)
            for c, content in zip(filled, self._contents, strict=True)
            if isinstance(c, dict)
            and any(isinstance(x, torch.nn.Module) for x in c.values())
        ]
        self._ordered = [c for c in filled if isinstance(c, dict)]
        self._keys = list(chain.from_iterable(self._ordered))
        self._classes = tuple(dict.fromkeys(self._types))
        self._names = _METHODS + methods
        self._methods = _codes(self._classes, self._names)
        self._shared = _namespaces(self._classes)
        self._defaults = [dict(names) for names in self._shared]
        # A plain tensor attribute lives in vars(model), unlike a parameter.
        root_vars = vars(model)
        self._places = [
            (self._root if owner is root_vars else owner, key)
            for owner, key in walk.places
        ]
        self.tensors = self._current()
        self._ids = [id(x) for x in self.tensors]
        self._marks = [_mark_value(x) for x in self.tensors]
        self._mark_gen = _MARK_GEN
        self._has_inference = False
        self._changes = self._changing(self.tensors)
        self._has_inference = any(v is None for v in self._changes[1])
        self._layout = self._placed(self.tensors)
        self._homes = self._housed(self.tensors)
        self._root_type = type(model)
        self._sub_types = self._types[1:]
        self._empty_non_dict = [c for c in self._empty if not isinstance(c, dict)]
        self._filled_non_dict = [
            (c, content)
            for c, content in zip(filled, self._contents, strict=True)
            if not isinstance(c, dict)
        ]
        self._listed = self._in_lists()
        self._multi_ordered = [
            c for c in self._ordered if type(c) is not dict and len(c) > 1
        ]
        self._multi_keys = list(chain.from_iterable(self._multi_ordered))
        half = len(self._methods) // 2
        self._code_pairs = list(
            {
                id(fn): (fn, code)
                for fn, code in zip(
                    self._methods[:half], self._methods[half:], strict=True
                )
                if code is not None
            }.values()
        )
        self._watched = False
        self._watch_gen = 0
        self._tensor_types = [type(x) for x in self.tensors]
        self._tensor_fns: list[Any] | None = None
        self._tensor_expected: list[list[Any]] | None = None
        self._fast_watch: int = 0
        self._free_watch: Callable[[int], None] | None = None
        self._layer_watch: int = 0
        self._free_layers: Callable[[int], None] | None = None
        self._init_fast_tensors(torch)
        self._arm_pywatch()

    def __del__(self) -> None:
        h = getattr(self, "_fast_watch", 0)
        free = getattr(self, "_free_watch", None)
        if h and free is not None:
            self._fast_watch = 0
            free(h)
        h, free = getattr(self, "_layer_watch", 0), getattr(self, "_free_layers", None)
        if h and free is not None:
            self._layer_watch = 0
            free(h)

    def _note_layers(self) -> None:
        """Note natively what the watchers do not report, so that ``at_once`` needs one call for all of it.

        Without a note the parts are compared one after another, as with an older library.
        """
        pw = _PYWATCH
        if not self._watched or pw is None or pw.make_model_watch is None:
            return
        lists = [c for c in self._empty_non_dict if type(c) is list]
        sets = [c for c in self._empty_non_dict if type(c) is set]
        functions = [fn for fn, _ in self._code_pairs]
        if len(lists) + len(sets) != len(self._empty_non_dict) or any(
            type(fn) is not FunctionType for fn in functions
        ):
            return
        self._layer_watch = pw.make_model_watch(
            self._modules, self._sub_types, self._sub_vars,
            lists, sets, functions, [code for _, code in self._code_pairs],
        )
        self._free_layers = pw.free_model_watch

    def _rebuild_fast_watch(self) -> None:
        if self._fast_watch and self._free_watch is not None:
            self._free_watch(self._fast_watch)
            self._fast_watch = 0
        pw = _PYWATCH
        if (
            pw is None
            or pw.make_tensor_watch is None
            or not self.tensors
            or not self._fast_types_ok
        ):
            return
        h = pw.make_tensor_watch(self.tensors, self._tensor_types)
        if h:
            self._fast_watch = h
            self._free_watch = pw.free_tensor_watch

    def _init_fast_tensors(self, torch: Any) -> None:
        tensor_cls = torch.Tensor
        param_cls = torch.nn.Parameter
        self._fast_types_ok = bool(self.tensors) and all(
            t is tensor_cls or t is param_cls for t in self._tensor_types
        )
        if not self._fast_types_ok:
            return
        if not self._has_inference:
            self._tensor_fns = [
                tensor_cls.shape,
                tensor_cls.stride,
                tensor_cls.dtype,
                tensor_cls.is_neg,
                tensor_cls.requires_grad,
                tensor_cls.data_ptr,
                tensor_cls._version,
            ]
            self._tensor_expected = [*self._layout, *self._changes]
        pw = _PYWATCH
        if pw is not None:
            _ensure_tensor_probe(torch, pw)
            self._rebuild_fast_watch()

    def _arm_pywatch(self) -> None:
        pw = _PYWATCH
        if pw is None:
            return
        from torch.nn import Module

        bases = tuple(
            dict.fromkeys(
                (
                    *(
                        b
                        for cls in self._classes
                        for b in cls.__mro__
                        if b not in (Module, object)
                    ),
                    *(
                        b
                        for cls in dict.fromkeys(self._tensor_types)
                        for b in cls.__mro__
                        if b is not object
                    ),
                )
            )
        )
        dicts = (
            vars(self._root.model()),
            *self._sub_vars,
            *(c for c in self._empty if isinstance(c, dict)),
            *(c for c in self._filled if isinstance(c, dict)),
        )
        if all(pw.watch_dict(d) == 1 for d in dicts) and all(
            pw.watch_type(b) == 1 for b in bases
        ):
            # The generation stays 0, which no watcher has. So the next check compares
            # everything once more, and a write before the watch began is not lost.
            self._watched = True

    def _own(self) -> list[dict[str, Any]]:
        """Return the attributes of each layer without the derived ones."""
        attributes = [self._root.attributes(), *self._sub_vars]
        for i in self._computing:
            attributes[i] = _without(attributes[i], self._derived)
        return attributes

    def _changing(self, tensors: list[Any]) -> tuple[list[Any], ...]:
        return (
            list(map(methodcaller("data_ptr"), tensors)),
            _versions(tensors, self._has_inference),
        )

    @staticmethod
    def _placed(tensors: list[Any]) -> tuple[list[Any], ...]:
        return (
            [x.shape for x in tensors],
            [x.stride() for x in tensors],
            [x.dtype for x in tensors],
            [x.is_neg() for x in tensors],
            # PEFT merges through ``data``, but it has frozen the weights before.
            [x.requires_grad for x in tensors],
        )

    @staticmethod
    def _housed(tensors: list[Any]) -> list[tuple[type, Any]]:
        return [(type(x), x.device) for x in tensors]

    def same_layout(self, model: Any) -> bool:
        """Compare all attributes and filled containers, one level after another.

        An attribute passes if it is the same object or equal to it. In both cases
        its recorded content is compared here as well, so nothing is left out.
        """
        modules = (model, *self._modules)
        return (
            [type(m) for m in modules] == self._types
            and self._root.matches(model)
            and all(map(is_, map(vars, self._modules), self._sub_vars))
            and all(map(eq, self._own(), self._attributes))
            and self._same_containers()
            and all(map(_same_options, self._shared, self._defaults))
            and _codes(self._classes, self._names) == self._methods
        )

    def _same_containers(self) -> bool:
        return (
            all(map(eq, self._filled, self._contents))
            and list(chain.from_iterable(self._ordered)) == self._keys
        )

    def unmarked(self) -> bool:
        """Tell whether no tensor was marked as written since."""
        if self._mark_gen == _MARK_GEN:
            return True
        if list(map(_MARKS.get, self._ids)) != self._marks:
            return False
        self._mark_gen = _MARK_GEN
        return True

    def same_memory(self) -> bool:
        """Look in the recorded places whether each tensor is where it was."""
        pointers = list(map(methodcaller("data_ptr"), self._current()))
        return self._same_parents() and pointers == self._changes[0]

    def _same_parents(self) -> bool:
        return all(c == content for c, content in self._parents)

    def same_tensors(self) -> bool:
        """Look in the recorded places for tensors that were written or replaced.

        An equal tensor passes as an attribute, so ``same_layout`` does not see it.
        """
        return (
            self._same_parents()
            and self._changing(self._current()) == self._changes
        )

    def _current(self) -> list[Any]:
        return [owner[key] for owner, key in self._places]

    def _in_lists(self) -> list[tuple[Any, Any, Any]]:
        """Return the tensors that no watched dictionary holds, with their places."""
        return [
            (owner, key, owner[key])
            for owner, key in self._places
            if not isinstance(owner, dict)
        ]

    def _fast_containers_unchanged(self, model: Any) -> bool:
        if type(model) is not self._root_type or not self._root.matches(model):
            return False
        if any(self._empty_non_dict):
            return False
        if any(fn.__code__ is not code for fn, code in self._code_pairs):
            return False
        return self._same_rest()

    def _same_rest(self) -> bool:
        """Compare the few containers that only Python can compare."""
        for container, saved in self._filled_non_dict:
            if container != saved:
                return False
        for owner, key, x in self._listed:
            if owner[key] is not x:
                return False
        return (
            not self._multi_ordered
            or list(chain.from_iterable(self._multi_ordered)) == self._multi_keys
        )

    @property
    def generation(self) -> int:
        """The generation of the watchers at which everything was compared last, 0 where ``at_once`` has no answer."""
        return self._watch_gen if self._layer_watch else 0

    def at_once(self, model: Any, gen: int, details: bool = True) -> bool:
        """Tell in one native call that nothing has changed since the full comparison at this generation.

        False says nothing. The model may have changed, or it has to be compared part by part.
        """
        pw = _PYWATCH
        return (
            gen != 0
            and gen == self._watch_gen
            and pw is not None
            and pw.check_model_watch is not None
            and self._mark_gen == _MARK_GEN
            and type(model) is self._root_type
            and self._root.matches(model)
            and pw.check_model_watch(self._layer_watch, self._fast_watch, gen) == 1
            and self._same_rest()
        )

    def _check_fast_tensors(self, pw: _PyWatch) -> int:
        if (
            self._fast_watch
            and pw.check_tensor_watch is not None
            and pw.check_tensor_watch(self._fast_watch) == 2
        ):
            return 2
        if (
            pw.check_tensors is not None
            and self._tensor_fns is not None
            and self._tensor_expected is not None
        ):
            return pw.check_tensors(
                self.tensors, self._tensor_types, self._tensor_fns, self._tensor_expected
            )
        return -1

    def _fast_moved(self, model: Any) -> tuple[bool, bool | None]:
        """O(1) dict/type check when PEP 699 pywatch is clean; uses C tensor validator."""
        pw = _PYWATCH
        if not self._watched or pw is None or pw.gen() != self._watch_gen:
            return False, None
        if not self._fast_containers_unchanged(model):
            return True, None
        vrc = pw.check_vars(self._modules, self._sub_types, self._sub_vars)
        if vrc <= 0:
            return vrc == 0, None
        trc = self._check_fast_tensors(pw)
        if trc >= 0:
            return True, None if trc == 0 else (trc == 1)
        if self._placed(self.tensors) != self._layout:
            return True, None
        return True, self._changing(self.tensors) != self._changes

    def moved(self, model: Any) -> bool | None:
        """Tell whether tensors of the same form have other memory or other values.

        None stands for a model that differs in more than that.
        """
        handled, result = self._fast_moved(model)
        if handled:
            return result
        # A freed dictionary can be replaced at the same address. Its destruction
        # changes the generation, so watch the current dict before comparing it.
        pw = _PYWATCH if self._watched else None
        gen = pw.gen() if pw is not None and pw.watch_dict(vars(model)) == 1 else 0
        # Hooks go into containers that were empty.
        if any(self._empty) or not self.same_layout(model):
            return None
        tensors = self._current()
        if self._placed(tensors) != self._layout:
            return None
        changed = self._changing(tensors) != self._changes
        if not changed and gen:
            self._watch_gen = gen
        return changed

    def follow(self) -> bool:
        """Watch the present tensors if they are of the same kind and on the same device."""
        tensors = self._current()
        if self._housed(tensors) != self._homes:
            return False
        self.tensors = tensors
        self._listed = self._in_lists()
        self._ids = [id(x) for x in tensors]
        self._marks = [_mark_value(x) for x in tensors]
        self._mark_gen = _MARK_GEN
        self._changes = self._changing(tensors)
        self._has_inference = any(v is None for v in self._changes[1])
        self._tensor_types = [type(x) for x in tensors]
        if self._tensor_expected is not None:
            if self._has_inference:
                self._tensor_expected = None
            else:
                self._tensor_expected = [*self._layout, *self._changes]
        self._rebuild_fast_watch()
        return True

    def same_weights(self, other: _Snapshot) -> bool:
        return (
            len(self.tensors) == len(other.tensors)
            and all(map(is_, self.tensors, other.tensors))
            and self._marks == other._marks
            and self._changes == other._changes
            and self._layout == other._layout
        )


class Entry:
    """The answer about one model, and what the hook has prepared for it."""

    def __init__(
        self,
        snapshot: _Snapshot,
        layout: bool,
        weights: bool | None,
        values: bool = True,
    ) -> None:
        self.snapshot = snapshot
        self.weights = weights
        self.accepted = layout and weights is True
        self.plan: Any = None
        self._values = values
        # While these hold the memory, no other weights can get the same address.
        self._storage = (
            [x.detach() for x in snapshot.tensors] if weights and values else []
        )

    def refuse(self) -> None:
        """Leave the model to the original library until its layers change."""
        self.accepted = False
        self.plan = None

    def same_memory(self) -> bool:
        """Tell whether the weights are still in the memory that this entry keeps.

        This is much quicker than ``valid`` and sees no write in place.
        """
        try:
            return self.snapshot.same_memory()
        except (RuntimeError, *_UNREADABLE):
            return False

    def at_once(self, model: Any, gen: int, details: bool = True) -> bool:
        """Tell quickly that this answer accepts the model and still holds. False says nothing."""
        try:
            return self.accepted and self.snapshot.at_once(model, gen, details)
        except (RuntimeError, *_UNREADABLE):
            return False

    def valid(self, model: Any) -> bool:
        """Compare only what the answer rests on.

        Other weights stay a reason to refuse whatever happens to the layers, and
        the other way round. A refusal that lasts too long is no wrong result, so
        a tensor or a hook that was only added does not end it.
        """
        if self.at_once(model, self.snapshot.generation):
            return True
        if not self.snapshot.unmarked():
            return False
        try:
            if self.accepted:
                return self._current(self.snapshot.moved(model))
            if self.weights is False:
                return self.snapshot.same_tensors()
            return self.snapshot.same_layout(model)
        except (RuntimeError, *_UNREADABLE):
            # Two different tensors in one place have no single truth value.
            return False

    def _current(self, moved: bool | None) -> bool:
        if not moved or self._values:
            return moved is False
        # A plan may point to the old memory.
        self.plan = None
        return self.snapshot.follow()


class Reference:
    """The values that copies in a kernel were made from.

    Small tensors are joined, because on a GPU many short comparisons take longer
    than a few long ones. No temporary tensor is larger than 32 MiB, and only one
    flag per joined group stays until all of them are read together.
    """

    _GROUP = 32 << 20

    def __init__(self, tensors: Iterable[Any]) -> None:
        self._groups: list[tuple[list[Any], Any]] = [
            (group, _joined(group).clone()) for group in self._grouped(tensors)
        ]

    def _grouped(self, tensors: Iterable[Any]) -> list[list[Any]]:
        """Split the tensors in an order that depends only on their form."""
        closed: list[list[Any]] = []
        groups: dict[tuple[Any, Any], list[Any]] = {}
        for tensor in tensors:
            live = tensor.detach().reshape(-1)
            if live.numel() and live.data_ptr() != tensor.data_ptr():
                raise ValueError("A comparison needs the memory of the weights")
            for part in live.split(self._GROUP // live.element_size()):
                group = groups.setdefault((part.dtype, part.device), [])
                if sum(x.nbytes for x in group) + part.nbytes > self._GROUP:
                    closed.append(list(group))
                    group.clear()
                group.append(part)
        return [group for group in (*closed, *groups.values()) if group]

    def follow(self, tensors: Iterable[Any]) -> bool:
        """Watch these tensors from now on if they hold the saved values.

        ``model.to(dtype)`` there and back makes new tensors with the same values.
        """
        groups = self._grouped(tensors)
        saved = [values for _, values in self._groups]
        if [_form(group) for group in groups] != [
            _form(group) for group, _ in self._groups
        ]:
            return False
        before = self._groups
        self._groups = list(zip(groups, saved, strict=True))
        if self.current():
            return True
        self._groups = before
        return False

    def current(self, *others: Reference) -> bool:
        """Compare all values on their device and wait for it once."""
        return self.launch(*others)()

    def launch(self, *others: Reference) -> Callable[[], bool]:
        """Start the comparison. The function returned waits for the answer.

        A kernel can run in the meantime. Its result may only leave the hook if the
        answer is yes.
        """
        import torch

        groups = chain(self._groups, *(other._groups for other in others))
        flags = [_difference(live, saved) for live, saved in groups]
        if not flags:
            return lambda: True
        changed = torch.stack(flags).any()
        if changed.device.type == "mps":
            # MPS keeps work back until somebody waits, except for an event.
            torch.mps.event.Event().record()
        return lambda: not bool(changed)


def _difference(live: list[Any], saved: Any) -> Any:
    flag = metal_flag(live, saved)
    return (_joined(live) != saved).any() if flag is None else flag[0].bool()


def _form(parts: list[Any]) -> list[tuple[Any, ...]]:
    return [(x.dtype, x.device, x.numel()) for x in parts]


def _joined(parts: list[Any]) -> Any:
    import torch

    return parts[0] if len(parts) == 1 else torch.cat(parts)


class SameLayers:
    """A layout check for a kernel that was made from this very model.

    Its layers have to be the same objects with the same attributes. Tensors may
    differ, because the check of the weights reads those. ``ignored`` names attributes
    that do not change what the network computes, as ``training`` without dropout.
    """

    def __init__(
        self, model: Any, methods: tuple[str, ...] = (), ignored: tuple[str, ...] = ()
    ) -> None:
        self._methods = _METHODS + methods
        self._ignored = ignored
        self._first = self._parts(model)

    def __call__(self, model: Any) -> bool:
        return self._parts(model) == self._first

    def _parts(self, model: Any) -> list[Any]:
        import torch

        def leaf(value: Any) -> Any:
            # A container has its own place in the list below.
            inner = isinstance(value, (torch.Tensor, dict, list, set))
            return type(value) if inner else value

        walk = _Walk(torch, model)
        types = [type(m) for m in walk.modules]
        classes = tuple(dict.fromkeys(types))
        parts: list[Any] = [types, _codes(classes, self._methods)]
        parts.extend(map(_values, _namespaces(classes)))
        for owner in (*map(vars, walk.modules), *walk.containers):
            if isinstance(owner, set):
                parts.append(set(owner))
            else:
                items = owner.items() if isinstance(owner, dict) else enumerate(owner)
                kept = [(key, leaf(x)) for key, x in items if key not in self._ignored]
                parts.append(kept)
        return parts


# For each tensor that a hook looked at, by its identity, when it was last marked as
# written. No tensor is kept; weakref callbacks evict entries when tensors are collected.
# PyTorch calls the two functions below in programs that do something else, so they take
# no lock, and each step on the dictionary is atomic.
_MARKS: dict[int, int] = {}
_MARK_REFS: dict[int, ref[Any]] = {}
_CLOCK = count(1)
_MARK_GEN = 0


def _forget_mark(key: int, dead: ref[Any]) -> None:
    if _MARK_REFS.get(key) is dead:
        _MARK_REFS.pop(key, None)
        _MARKS.pop(key, None)


def _mark_value(tensor: Any) -> int:
    key = id(tensor)
    value = _MARKS.get(key)
    if value is not None:
        existing = _MARK_REFS.get(key)
        if existing is None or existing() is tensor:
            return value
        _MARKS.pop(key, None)
        _MARK_REFS.pop(key, None)
    _MARKS[key] = 0
    try:
        _MARK_REFS[key] = ref(tensor, lambda dead, k=key: _forget_mark(k, dead))
    except TypeError:
        pass
    return 0


def _mark(tensors: Iterable[Any]) -> None:
    """Give up what is known about the values of these tensors."""
    global _MARK_GEN
    for tensor in tensors:
        key = id(tensor)
        if key in _MARKS:
            existing = _MARK_REFS.get(key)
            if existing is None or existing() is tensor:
                _MARKS[key] = next(_CLOCK)
                _MARK_GEN += 1


def _after_step(optimizer: Any, args: Any, kwargs: Any) -> None:
    """Mark the tensors that an optimizer has just written.

    Raising their versions would be simpler, but then autograd could refuse a
    backward pass of the user that works without the hook.
    """
    listed = chain.from_iterable(group["params"] for group in optimizer.param_groups)
    # A step leaves a frozen weight alone. A missing gradient by itself proves nothing,
    # because an optimizer may clear them within the step.
    _mark(x for x in listed if x.requires_grad or x.grad is not None)


def _held(module: Any, kind: str) -> dict[str, Any]:
    """Return the layers, parameters or buffers of a module.

    TorchScript keeps them elsewhere, and a layer that was never initialized has none.
    A class may define ``parameters`` or ``modules`` in its own way.
    """
    held = getattr(module, "__dict__", {}).get(kind)
    return held if isinstance(held, dict) else {}


def _after_registration(parent: Any, name: str, layer: Any) -> None:
    """Mark the weights of a layer that takes the place of another.

    PEFT and Diffusers exchange a layer for one with an adapter, merge the adapter
    into the weights through ``data`` and put the first layer back. Then all objects,
    addresses and versions are the old ones. This runs for every layer of every model
    that is built. A new model has nothing to exchange, so it leaves at once. A
    compiler reads this function as a part of the model, and nothing is written then.
    """
    import torch

    if torch.compiler.is_compiling():
        return
    before = _held(parent, "_modules").get(name)
    if layer is None or before is None or before is layer:
        return
    layers = {id(layer): layer}
    todo = [layer]
    while todo:
        found = todo.pop()
        for kind in ("_parameters", "_buffers"):
            _mark(list(_held(found, kind).values()))
        new = {id(x): x for x in list(_held(found, "_modules").values())}
        todo += [x for key, x in new.items() if key not in layers]
        layers.update(new)


@cache
def _follow_writers() -> None:
    from torch.nn.modules.module import register_module_module_registration_hook
    from torch.optim.optimizer import register_optimizer_step_post_hook

    register_optimizer_step_post_hook(_after_step)
    register_module_module_registration_hook(_after_registration)


def follow_loaded_torch() -> None:
    """Register both functions now if torch is loaded, and with the first check otherwise.

    ``torch.compile`` notes how many functions follow the registration of a layer when a
    model builds one while it runs, as some models of Transformers do. The first check of
    another model would then have it compiled again. With this call at the installation, a
    model that is compiled after it is compiled once.
    """
    if {"torch.nn.modules.module", "torch.optim.optimizer"} <= sys.modules.keys():
        _follow_writers()


def writes(tensor: Any) -> tuple[int, int]:
    """Return two numbers that change with a write, for a hook that compares by itself.

    The second one changes with a step of an optimizer, because the fused ones do not
    raise the version counter, and when the layer of the tensor takes the place of
    another. A write through ``.data`` alone shows in neither.
    """
    _follow_writers()
    return tensor._version, _mark_value(tensor)


def global_hooks() -> bool:
    """Tell whether the program asked PyTorch to call it at every layer of every model."""
    from torch.nn.modules import module as every

    return bool(every._global_forward_hooks or every._global_forward_pre_hooks)


class LoadedWeights:
    """Notice that a model no longer is what an engine loaded from the checkpoint.

    ``model.to(device)`` keeps the parameters and their number of writes, and puts a copy
    in the place of each buffer. A write through ``.data`` shows in neither.
    """

    def __init__(self, model: Any) -> None:
        # These references keep the address of a replaced tensor from being used again.
        self._parameters = list(model.parameters())
        self._writes = self._now(self._parameters)
        self._buffers = dict(model.named_buffers())
        self._buffer_writes = self._now(self._buffers.values())
        self._modules = list(model.modules())
        self._calls = self._layers(model)

    @staticmethod
    def _now(tensors: Iterable[Any]) -> list[Any]:
        return [None if one.is_inference() else writes(one) for one in tensors]

    @staticmethod
    def _layers(model: Any) -> list[Any]:
        """Return what runs with the calls of each layer. An adapter replaces the ``forward`` of the model itself."""
        return [
            (tuple(layer._forward_pre_hooks), tuple(layer._forward_hooks), None if layer is model else vars(layer).get("forward"))
            for layer in model.modules()
        ]

    def _same_buffers(self, model: Any) -> bool:
        live = dict(model.named_buffers())
        if live.keys() != self._buffers.keys() or self._now(self._buffers.values()) != self._buffer_writes:
            return False
        if not all(map(is_, live.values(), self._buffers.values())):
            if not all(map(_equal_values, live.values(), self._buffers.values())):
                return False
            self._buffers, self._buffer_writes = live, self._now(live.values())
        return True

    def same(self, model: Any) -> bool:
        live = list(model.parameters())
        return (
            len(live) == len(self._parameters)
            and all(map(is_, live, self._parameters))
            and self._now(live) == self._writes
            and self._same_buffers(model)
            and len(layers := list(model.modules())) == len(self._modules)
            and all(map(is_, layers, self._modules))
            and self._layers(model) == self._calls
            and not global_hooks()
        )


def _equal_values(one: Any, other: Any) -> bool:
    """Compare a buffer with the one it replaced, which may be on another device and in another precision."""
    import torch

    one, other = (x.detach().to_dense().cpu() if x.is_sparse else x.detach().cpu() for x in (one, other))
    return one.shape == other.shape and torch.equal(one, other.to(one.dtype))


class _ModelKey(ref[Any]):
    """Keep distinct models apart even when their equality methods disagree."""

    def __init__(self, model: Any, callback: Callable[[Any], None] | None = None) -> None:
        # ref.__new__ already installed the callback.
        self._address = id(model)

    def __hash__(self) -> int:
        return self._address

    def __eq__(self, other: object) -> bool:
        live = self()
        return self is other or (live is not None and isinstance(other, _ModelKey) and live is other())


class ModelWatch:
    """Keep the answers of two slow checks for as long as they are valid.

    Parameters
    ----------
    layout : callable
        Tell from the layers and their attributes whether the kernel computes what
        this network computes. It runs again after one of them changed.
    weights : callable
        Tell whether the kernel accepts these tensors: their values, type and
        place. It runs only for an accepted layout, and again after one changed.
    methods : tuple of str, optional
        Further methods of the layers that the kernel replaces.
    copies : bool, optional
        Whether a plan holds copies of the weights. New copies may come only from
        weights that were checked at that moment. A write through ``.data`` does not
        show in a version counter, so the weights are checked again after every
        change of the layers.
    derived : tuple of str, optional
        Attributes that a layer computes from the size of the request, like the anchors
        of a detector. They are not compared, so the hook has to look at them itself.
    values : bool, optional
        Whether the check of the weights reads their values. If only their form
        counts, the answer holds for all weights of the same type, shape and device,
        also after ``model.to(dtype)`` there and back. The plan is dropped then, and
        the old weights are not kept in memory.

    A check refuses a model with ``False`` or by failing to read it. An
    ``OSError``, ``RuntimeError`` or ``MemoryError`` can go away by itself, so it
    is raised and nothing is kept.
    """

    def __init__(
        self,
        layout: Callable[[Any], bool],
        weights: Callable[[Any], bool],
        *,
        methods: tuple[str, ...] = (),
        copies: bool = False,
        derived: tuple[str, ...] = (),
        values: bool = True,
    ) -> None:
        self._copies = copies
        self._derived = derived
        self._values = values
        self._layout = layout
        self._weights = weights
        self._methods = methods
        self._entries: dict[_ModelKey, Entry] = {}
        owner = ref(self)

        def forget(dead: _ModelKey) -> None:
            watch = owner()
            if watch is not None:
                watch._entries.pop(dead, None)

        self._forget = forget
        self._lock = RLock()
        self._pid = os.getpid()
        _WATCHES.add(self)

    def _ensure_pid(self) -> None:
        pid = os.getpid()
        if self._pid != pid:
            self._lock = RLock()
            self._entries.clear()
            self._pid = pid

    def clear(self) -> None:
        self._ensure_pid()
        with self._lock:
            self._entries.clear()

    def last(self, model: Any) -> Entry | None:
        """Return the last answer without a check. The model may have changed since."""
        self._ensure_pid()
        return self._entries.get(_ModelKey(model))

    def known(self, model: Any) -> Entry | None:
        """Return the answer for an unchanged model, or None if it has to be checked."""
        entry = self.last(model)
        if entry is None or (self._copies and entry.accepted and entry.plan is None):
            return None
        return entry if entry.valid(model) else None

    def refuses(self, model: Any) -> bool:
        """Tell whether the model is known to be refused, which is quick to check."""
        entry = self.last(model)
        return entry is not None and not entry.accepted and entry.valid(model)

    def overlap(self, model: Any, launch: Callable[[Any], Any]) -> Any:
        """Launch the plan of the last answer and check the model while it runs.

        This is only for a kernel that reads the live weights and does its work after
        the launch returns. The output is given out only if nothing has changed, and
        otherwise None. The entry keeps the memory of the weights, so a launch that
        comes too late cannot read memory that was freed. ``launch`` returns None if
        the plan does not fit the request. After an error the caller runs the kernel
        in the ordinary way, which reports it.
        """
        entry = self.last(model)
        if entry is None or not entry.accepted or entry.plan is None:
            return None
        try:
            output = launch(entry.plan)
        except RuntimeError:
            return None
        return output if output is not None and entry.valid(model) else None

    def learn(self, model: Any) -> Entry:
        """Run the slow checks and keep the answer."""
        import torch

        from ._watch_record import record

        _follow_writers()
        self._ensure_pid()
        with self._lock:
            key = _ModelKey(model, self._forget)
            previous = self._entries.pop(key, None)
            snapshot = _Snapshot(torch, model, self._methods, self._derived)
            saved = record(snapshot, torch, model, self._values)
            # A cacheable record owns its own weak layer guard. Only an
            # uncached snapshot needs a native note for its retained layers.
            if saved is None:
                snapshot._note_layers()
            layout = _passes(self._layout, model)
            weights = None
            if previous is not None and snapshot.same_weights(previous.snapshot):
                weights = previous.weights
                if weights and self._copies:
                    weights = None
            if layout and weights is None:
                weights = _passes(self._weights, model)
            entry = Entry(snapshot, layout, weights, self._values)
            if not entry.valid(model):
                entry.accepted = False
            elif saved is not None:
                entry.snapshot = saved
                if entry.valid(model):
                    self._entries[key] = entry
                else:
                    entry.accepted = False
            return entry


def _passes(check: Callable[[Any], bool], model: Any) -> bool:
    try:
        return bool(check(model))
    except _UNREADABLE:
        return False


_WATCHES: WeakSet[ModelWatch] = WeakSet()


def _after_fork_child() -> None:
    _MARKS.clear()
    _MARK_REFS.clear()
    pid = os.getpid()
    for watch in list(_WATCHES):
        watch._lock = RLock()
        watch._entries.clear()
        watch._pid = pid


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_child)
