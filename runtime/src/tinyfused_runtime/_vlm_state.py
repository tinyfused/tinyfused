# SPDX-License-Identifier: MIT
"""Verify packed vision-language models without running serialization hooks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ._torch_state import FingerprintState, FloatingState, plain_layer

CHANGED = "model state changed"


def generation_tensors(hooks: Any, torch: Any, model: Any, ids: Any, mask: Any) -> bool:
    """Check token placement and autocast before copying inputs to the host."""
    return bool(
        hooks.generation_tensors(torch, ids, mask)
        and ids.device == hooks.model_device(model)
        and not hooks.autocast_enabled(torch, ids)
    )


def run_until_full(
    hooks: Any,
    record: dict[str, Any],
    where: str,
    same: Callable[[], bool],
    generate: Callable[..., Any],
    *args: Any,
) -> Any | str:
    """Generate and count the call, or return why the original has to answer.

    ``same`` waits for the check of the weights that ``begin`` started. The engine starts only after a yes, so
    changed weights never reach it, and every error of the engine goes to the caller.

    ``generate`` itself returns a reason where the text is still open at a limit of the engine, for example at the
    end of its decoder. Nobody can know that before, and it is not a failure: no input was consumed and no random
    number was drawn, so the original starts from the same state.
    """
    if not same():
        return CHANGED
    try:
        result = generate(*args)
    except Exception as exc:
        hooks.accelerator_failed(record, exc, where)
        raise
    if not isinstance(result, str):
        hooks.count_accelerated(record)
    return result


def _serialization_hooks(model: Any) -> bool:
    return any(
        getattr(layer, "_state_dict_pre_hooks", None)
        or getattr(layer, "_state_dict_hooks", None)
        for _, layer in model.named_modules()
    )


def _buffers_match(torch: Any, model: Any, saved: dict[str, Any], device: Any) -> bool:
    current = dict(model.named_buffers())
    return current.keys() == saved.keys() and all(
        value.device == device
        and value.dtype == saved[name].dtype
        and torch.equal(value, saved[name].to(device))
        for name, value in current.items()
    )


def _own_buffers(layers: list[Any]) -> list[tuple[int, str, Any]]:
    """Name every buffer by the position of its layer. ``named_buffers`` walks over the whole model for it."""
    return [
        (at, name, value)
        for at, layer in enumerate(layers)
        for name, value in layer._buffers.items()
        if value is not None
    ]


def _same_buffers(torch: Any, layers: list[Any], saved: list[tuple[int, str, Any]], device: Any) -> bool:
    current = _own_buffers(layers)
    return len(current) == len(saved) and all(
        place == old_place
        and name == old_name
        and value.device == device
        and value.dtype == old.dtype
        and torch.equal(value, old.to(device))
        for (place, name, value), (old_place, old_name, old) in zip(current, saved, strict=True)
    )


def _fingerprinted(torch: Any, model: Any, weights: FingerprintState) -> Callable[[Any], bool]:
    # Collected once: the walks over all layers took longer than the encoder of Florence-2. The state notices a
    # layer that was added or replaced, before it asks the model for its state.
    layers = list(model.modules())
    saved = [(at, name, value.detach().clone()) for at, name, value in _own_buffers(layers)]

    def plain(device: Any) -> bool:
        return (
            plain_layer(model)
            and not any(
                getattr(layer, "_state_dict_pre_hooks", None)
                or getattr(layer, "_state_dict_hooks", None)
                for layer in layers
            )
            and _same_buffers(torch, layers, saved, device)
        )

    def start(device: Any) -> Callable[[], bool] | None:
        return weights.start(torch, model, device) if plain(device) else None

    def unchanged(device: Any) -> bool:
        return plain(device) and weights.matches(torch, model, device)

    unchanged.start = start  # type: ignore[attr-defined]
    return unchanged


def begin(unchanged: Callable[[Any], bool], device: Any) -> Callable[[], bool] | None:
    """Start the check that ``checkpoint`` returned.

    Returns None after a change that shows at once, or the function that waits for the card and tells
    whether the weights are the same. A check that has no ``start`` is made here as a whole.
    """
    start: Callable[[Any], Callable[[], bool] | None] | None = getattr(unchanged, "start", None)
    if start is not None:
        return start(device)
    return (lambda: True) if unchanged(device) else None


def checkpoint(torch: Any, model: Any) -> Callable[[Any], bool]:
    """Keep weight precision strict while tracking rotary and integer buffers. ``begin`` runs the result."""
    if _serialization_hooks(model):
        raise ValueError("state_dict hooks on a vision-language model")
    module_cls = getattr(getattr(torch, "nn", None), "Module", None)
    state_cls: type[FingerprintState | FloatingState] = (
        FingerprintState
        if isinstance(module_cls, type) and isinstance(model, module_cls)
        else FloatingState
    )
    weights = state_cls(torch, model, dtype=model.dtype)
    if isinstance(weights, FingerprintState):
        return _fingerprinted(torch, model, weights)
    buffers = {name: value.detach().clone() for name, value in model.named_buffers()}

    def unchanged(device: Any) -> bool:
        return (
            plain_layer(model)
            and not _serialization_hooks(model)
            and _buffers_match(torch, model, buffers, device)
            and weights.matches(torch, model, device)
        )

    return unchanged
