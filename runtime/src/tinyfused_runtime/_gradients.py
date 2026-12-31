# SPDX-License-Identifier: MIT
"""Kernels in calls that record gradients.

The parameters of a loaded model ask for gradients, and most examples call it without
``torch.no_grad()``. The kernels record nothing. So their answer gets one node in the
graph of autograd, which stands for the whole call: whoever asks for a gradient makes it
run the original with the same inputs, as ``torch.utils.checkpoint`` does, and gets the
gradient of the original. Nobody else pays for it.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
from itertools import chain, starmap
from operator import attrgetter
from typing import Any
from weakref import ref

from ._torch_state import checksums, runs_now

_Method = Callable[..., Any]
# Engines for models all of whose answers come from parameters that ask for gradients. A forecast also returns the scale of its
# input, and Whisper keeps the positions of its encoder as they are.
_ENGINES = frozenset(
    {
        "audio_ext",
        "clap",
        "cnn",
        "swin_segformer",
        "t5bart",
        "text_enc",
        "vit",
        "vitpose",
        "wav2vec2",
    }
)
# Their methods whose originals record gradients. ``generate`` and the like switch them off themselves.
_METHODS = frozenset(
    {
        "forward",
        "get_image_features",
        "get_text_features",
        "get_audio_features",
        "encode_image",
        "encode_text",
    }
)
_REQUIRES_GRAD, _HOOKS, _VERSION = map(attrgetter, ("requires_grad", "_backward_hooks", "_version"))
_REPLAY_LAYOUT = attrgetter("dtype", "device", "shape")
# The tables of a module, and those of PyTorch for all modules, in which hooks are registered.
_TABLES = ("_forward_pre_hooks", "_forward_hooks", "_backward_pre_hooks", "_backward_hooks")


class _Paused:
    """A call that records gradients, while its kernels run without them."""

    def __init__(self) -> None:
        self.declined = False  # whether the original answers it
        self.packs: list[Any] = []  # what tells whether the model still has the weights of the kernels


_PAUSED: ContextVar[_Paused | None] = ContextVar("tinyfused_gradients_paused", default=None)


def answered_with(packed: Any) -> None:
    """Remember the pack whose weights the kernels of this call use, for the time when somebody asks for the gradient."""
    if (paused := _PAUSED.get()) is not None:
        paused.packs.append(packed)


def as_recorded(original: _Method) -> _Method:
    """Give the original that answers a declined call the gradients of its caller back."""
    paused = _PAUSED.get()
    if paused is None:
        return original

    def call(*args: Any, **kwargs: Any) -> Any:
        paused.declined = True
        token = _PAUSED.set(None)
        try:
            with sys.modules["torch"].enable_grad():
                return original(*args, **kwargs)
        finally:
            _PAUSED.reset(token)

    return call


def _tensors(value: Any, *place: Any) -> Iterator[tuple[tuple[Any, ...], Any]]:
    """Yield the tensors of an answer or of the arguments of a call, each with its place in there."""
    if isinstance(value, Mapping):
        parts: Any = value.items()
    elif isinstance(value, (tuple, list)):
        parts = enumerate(value)
    else:
        if isinstance(value, sys.modules["torch"].Tensor):
            yield place, value
        return
    for key, part in parts:
        yield from _tensors(part, *place, key)


def _floats(value: Any) -> Iterator[tuple[tuple[Any, ...], Any]]:
    """Yield the tensors that can have a gradient."""
    return ((place, tensor) for place, tensor in _tensors(value) if tensor.is_floating_point())


def _versions(tensors: list[Any]) -> list[Any]:
    """Return the numbers that count the writes into each tensor. One made in inference mode has none."""
    try:
        return list(map(_VERSION, tensors))
    except RuntimeError:
        return [None if tensor.is_inference() else tensor._version for tensor in tensors]


def _autocast(torch: Any, device: str) -> bool:
    try:
        return bool(torch.is_autocast_enabled(device))
    except TypeError:  # PyTorch 2.3 has a query without an argument for each device
        return bool(torch.is_autocast_enabled() or torch.is_autocast_cpu_enabled())


def _compiling(torch: Any) -> bool:
    asks = getattr(getattr(torch, "compiler", None), "is_compiling", None)
    return bool(callable(asks) and asks())


def _keeps_graphs_elsewhere(torch: Any) -> bool:
    """Tell whether the caller decides what a graph keeps, as a checkpoint does that counts the tensors in it."""
    hooks = getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None)
    return hooks is not None and hooks(True) is not None


class _Weights:
    """The weights of a module, which take far longer to find than to look at.

    A module with other tensors has other weights than the kernels, whose gate then declines its calls.
    """

    def __init__(self, module: Any) -> None:
        self.asked = False  # whether anybody has wanted a gradient
        self._module = ref(module)
        self._parameters: list[Any] = []
        self._buffers: list[Any] = []
        self._fitted: list[dict[str, Any]] = []

    def asking(self, torch: Any, inputs: list[Any]) -> tuple[list[Any], list[Any]] | None:
        """Return the parameters that ask for the gradient of a call, and the buffers. Without any the lists are empty.

        None says that the gate of the kernels has to see the call as it is, which declines it.
        """
        if self.asked or not runs_now() or _keeps_graphs_elsewhere(torch) or any(map(_REQUIRES_GRAD, inputs)):
            return None  # whoever asks for the gradient of an input will compute it
        parameters, buffers = self.now()
        if not any(map(_REQUIRES_GRAD, parameters)):
            return [], []
        whole = all(map(_REQUIRES_GRAD, parameters)) and not any(map(_HOOKS, parameters))
        if not whole or parameters[0].is_inference() or _autocast(torch, parameters[0].device.type):
            return None
        return parameters, buffers

    def now(self) -> tuple[list[Any], list[Any]]:
        """Return the parameters and the buffers."""
        parameters = [tensor() for tensor in self._parameters]
        buffers = [tensor() for tensor in self._buffers]
        if not parameters or any(tensor is None for tensor in (*parameters, *buffers)):
            module = self._module()
            if module is None:
                return [], []
            parameters, buffers = list(module.parameters()), list(module.buffers())
            self._parameters = [ref(tensor) for tensor in parameters]
            self._buffers = [ref(tensor) for tensor in buffers]
            self._fitted = [vars(layer) for layer in module.modules() if hasattr(type(layer), "set_shift_and_window_size")]
        return parameters, buffers

    def windows(self) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """Return the windows of Swin layers, which each call fits to its input for the calls after it."""
        return [(layer, {name: layer[name] for name in ("shift_size", "window_size")}) for layer in self._fitted]


def _replay_layout(behind: tuple[list[Any], list[Any]] | None) -> list[Any] | None:
    """Capture precision and shape before dispatch. Lazy buffers have no shape yet."""
    if behind is None:
        return None
    try:
        return list(map(_REPLAY_LAYOUT, chain(*behind))) if behind[0] else []
    except (RuntimeError, ValueError):
        return None


class _Call:
    """What a node needs to run the original again."""

    def __init__(
        self,
        original: _Method,
        alone: ContextVar[Any],
        module: Any,
        weights: _Weights,
        packs: list[Any],
        inputs: tuple[tuple[Any, ...], dict[str, Any]],
        parameters: list[Any],
        buffers: list[Any],
        layout: list[Any],
    ) -> None:
        self.original, self.alone, self.module = original, alone, module
        self.weights, self.inputs = weights, inputs
        self.parameters, self.tensors = parameters, [*parameters, *buffers]
        self.versions = _versions(self.tensors)
        self.layout = layout
        self.windows = weights.windows()
        self.places: tuple[Any, ...] = ()
        torch = sys.modules["torch"]
        self.packs = set(packs)
        self.sums = None if packs else checksums(torch, self.tensors)  # kernels without a pack pay for this in every call
        # The scales of CLIP and CLAP are beside the layers that a pack knows, and the kernels read them in every call.
        scales = [p for p in module._parameters.values() if p is not None and p.numel() == 1]
        self.scales = [(p, p.detach().clone()) for p in scales]
        self.next_hook = torch.utils.hooks.RemovableHandle.next_id  # counts all hooks of all modules

    def _check(self, torch: Any) -> None:
        """Raise the error of PyTorch if the model has other weights than in the call.

        PyTorch does not count a write through ``.data``, and its own graph would use some of the new values without a word. The original
        would use nothing else here. So the values are read too, which happens for the first gradient of a model and not in its calls.
        """
        now = [*self.module.parameters(), *self.module.buffers()]
        same = len(now) == len(self.tensors) and all(a is b for a, b in zip(now, self.tensors))
        if (
            not same
            or _versions(now) != self.versions
            or list(map(_REPLAY_LAYOUT, now)) != self.layout
            or not all(torch.equal(scale, saved) for scale, saved in self.scales)
            or not all(packed.same_weights() for packed in self.packs)
            or self.sums is not None and checksums(torch, now) != self.sums
        ):
            raise RuntimeError(
                "one of the variables needed for gradient computation has been modified: "
                f"the weights of {type(self.module).__name__} changed after the call"
            )

    def _is_later(self, number: int, hook: Any) -> bool:
        # Transformers registers hooks of its own when somebody first asks for hidden states, and counts on them afterwards.
        return number >= self.next_hook and not str(getattr(hook, "__module__", "")).startswith("transformers.")

    @contextmanager
    def _without_later_hooks(self, torch: Any) -> Iterator[None]:
        """Take the hooks away that were registered after the call, since the graph of the original would not know them."""
        every = torch.nn.modules.module
        tables = [getattr(every, f"_global{name}", None) for name in _TABLES]
        tables += [vars(module).get(name) for module in self.module.modules() for name in _TABLES]
        changed = [(table, dict(table)) for table in tables if table and any(starmap(self._is_later, table.items()))]
        for table, saved in changed:
            for number in [number for number, hook in saved.items() if self._is_later(number, hook)]:
                del table[number]
        try:
            yield
        finally:
            for table, saved in changed:  # in their order, with those that the original has registered itself
                added = {number: hook for number, hook in table.items() if number not in saved}
                table.clear()
                table.update(saved)
                table.update(added)

    @contextmanager
    def _as_in_the_call(self, torch: Any) -> Iterator[None]:
        training = [module for module in self.module.modules() if module.training]
        # The graph of the caller runs the hooks of the parameters, so that of the original must not.
        hooks = [(p, p._backward_hooks) for p in self.parameters if p._backward_hooks]
        device = self.parameters[0].device.type
        autocast = torch.autocast(device, enabled=False) if _autocast(torch, device) else nullcontext()
        windows = self.weights.windows()
        alone = self.alone.set(True)
        try:
            for module in training:
                module.training = False
            for parameter, _ in hooks:
                parameter._backward_hooks = None
            for layer, window in self.windows:
                layer.update(window)
            with torch.enable_grad(), autocast, self._without_later_hooks(torch):
                yield
        finally:
            for parameter, saved in hooks:
                parameter._backward_hooks = saved
            for module in training:
                module.training = True
            for layer, window in windows:
                layer.update(window)
            self.alone.reset(alone)

    def gradients(self, torch: Any, wanted: tuple[Any, ...]) -> tuple[Any, ...]:
        """Run the original with the inputs of the call and return the gradient of each parameter."""
        higher = torch.is_grad_enabled()  # the caller differentiates the gradient too
        asking = [p for p in self.parameters if p.requires_grad]
        if not asking:  # frozen after the call
            return (None,) * len(self.parameters)
        self.weights.asked = True
        with torch.no_grad():
            self._check(torch)
        args, kwargs = self.inputs
        with self._as_in_the_call(torch):
            answer = dict(_floats(self.original(*args, **kwargs)))
            pairs = [(answer[place], w) for place, w in zip(self.places, wanted) if w is not None]
            pairs = [(a, w) for a, w in pairs if a.requires_grad]
            if not pairs:
                return (None,) * len(self.parameters)
            outputs, grads = zip(*pairs)
            found = torch.autograd.grad(
                outputs, asking, grads, create_graph=higher, allow_unused=True
            )
        by_parameter = dict(zip(map(id, asking), found))
        return tuple(by_parameter.get(id(p)) for p in self.parameters)


_NODES: dict[Any, Any] = {}


def _node(torch: Any) -> Any:
    """Return the function of autograd, which exists only where PyTorch does."""
    if torch not in _NODES:

        class TinyfusedOriginal(torch.autograd.Function):  # type: ignore[misc]
            """Its backward asks the original."""

            @staticmethod
            def forward(ctx: Any, call: _Call, answers: dict[Any, Any], *_parameters: Any) -> tuple[Any, ...]:
                # The node must not keep the answers, which keep the node.
                ctx.call, call.places = call, tuple(answers)
                ctx.set_materialize_grads(False)
                # Autograd notices when one of these changes before the backward pass, and lets go of them after it.
                ctx.save_for_backward(*(tensor for _, tensor in _tensors(call.inputs)))
                return tuple(answers.values())

            @staticmethod
            def backward(ctx: Any, *wanted: Any) -> tuple[Any, ...]:
                _ = ctx.saved_tensors
                return (None, None, *ctx.call.gradients(torch, wanted))

        _NODES[torch] = TinyfusedOriginal
    return _NODES[torch]


def _replaced(answer: Any, place: tuple[Any, ...], tensor: Any) -> Any:
    """Return an answer with another tensor in one place."""
    if not place:
        return tensor
    part = _replaced(answer[place[0]], place[1:], tensor)
    if isinstance(answer, tuple):
        return (*answer[: place[0]], part, *answer[place[0] + 1 :])
    answer[place[0]] = part
    return answer


def _attached(torch: Any, call: _Call, answer: Any, inputs: list[Any]) -> Any:
    """Return an answer of the kernels that stands in the graph like one of the original."""
    # An answer can be one of the inputs, as the output of an encoder that the caller had run before.
    tensors = {p: t for p, t in _floats(answer) if not any(t is given for given in inputs)}
    if not tensors or any(map(_REQUIRES_GRAD, tensors.values())):
        return answer
    # PyTorch lets nobody write into a view that comes from a node, so the node gives none out.
    views = {place: tensor for place, tensor in tensors.items() if tensor._is_view()}
    whole = {id(tensor) for place, tensor in tensors.items() if place not in views}
    for place, view in views.items():
        if id(view._base) in whole:
            del tensors[place]  # becomes a view of that one again
        else:
            tensors[place] = view.detach()
    _node(torch).apply(call, tensors, *call.parameters)
    for place, view in views.items():
        tensor = tensors.get(place)
        if tensor is None:
            tensor = view._base.as_strided(view.size(), view.stride(), view.storage_offset())
        answer = _replaced(answer, place, tensor)
    return answer


def recorded(
    engine: str,
    module: Any,
    name: str,
    original: _Method,
    accelerated: _Method,
    alone: ContextVar[Any],
) -> _Method:
    """Let the kernels answer calls that record gradients too.

    ``alone`` is set while the original runs for a gradient, so that no route in it is taken.
    A call that no kernel takes gets the original, and with it the graph of the original.
    """
    torch: Any = sys.modules.get("torch")
    network = getattr(getattr(torch, "nn", None), "Module", None)
    if engine not in _ENGINES or name not in _METHODS or network is None or not isinstance(module, network):
        return accelerated
    weights = _Weights(module)

    @wraps(accelerated)
    def method(*args: Any, **kwargs: Any) -> Any:
        if _compiling(torch) or not torch.is_grad_enabled() or module.training:
            return accelerated(*args, **kwargs)
        inputs = [tensor for _, tensor in _tensors((args, kwargs))]
        behind = weights.asking(torch, inputs)
        # A cast can preserve both Parameter identity and its version.
        layout = _replay_layout(behind)
        if behind is None or layout is None:
            return accelerated(*args, **kwargs)
        paused = _Paused()
        token = _PAUSED.set(paused)
        try:
            with torch.no_grad():
                answer = accelerated(*args, **kwargs)
        finally:
            _PAUSED.reset(token)
        if paused.declined or not behind[0]:
            return answer
        call = _Call(original, alone, module, weights, paused.packs, (args, kwargs), *behind, layout)
        return _attached(torch, call, answer, inputs)

    return method
