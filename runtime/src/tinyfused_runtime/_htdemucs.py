# SPDX-License-Identifier: MIT
"""Demucs 4.0.1 owns splitting, shifts and mixing. Replace only eligible forwards."""

from __future__ import annotations

import importlib
import inspect
import random
from collections.abc import Callable
from contextvars import ContextVar
from functools import wraps
from typing import Any

from . import _audio
from ._torch_state import Float32FingerprintState, Float32State

_SOURCES = ("drums", "bass", "other", "vocals")


def _candidate(sdk: Any, model: Any) -> Any:
    if isinstance(model, sdk.BagOfModels):
        if len(model.models) != 1:
            return None
        model = model.models[0]
    if type(model) is not sdk.HTDemucs:
        return None
    if (
        tuple(model.sources) != _SOURCES
        or model.audio_channels != 2
        or model.samplerate != 44100
    ):
        return None
    return model


def _position(model: Any) -> tuple[Any, ...]:
    encoder = model.crosstransformer
    return (
        encoder.emb,
        encoder.sin_random_shift,
        encoder.max_period,
        encoder.weight_pos_embed,
    )


def _configuration(model: Any) -> tuple[Any, ...]:
    return (
        model.segment,
        _position(model),
        model.use_train_segment,
        model.nfft,
        model.hop_length,
        model.cac,
        getattr(model, "freq_emb_scale", None),
    )


def _normalization(model: Any) -> bool:
    # GroupNorm and LayerNorm use a fixed epsilon in both native kernels.
    return all(
        getattr(layer, "eps", 1e-5) == 1e-5 for _, layer in model.named_modules()
    )


class _Checkpoint:
    def __init__(self, hooks: Any, model: Any) -> None:
        self.config = _configuration(model)
        if "forward" in vars(model):
            raise ValueError("custom HTDemucs forward")
        if (
            not model.use_train_segment
            or not model.cac
            or model.nfft != 4096
            or model.hop_length != 1024
        ):
            raise ValueError("unsupported HTDemucs transform")
        if getattr(model, "freq_emb_scale", None) != 0.2:
            raise ValueError("unsupported frequency embedding scale")
        if _position(model) != ("sin", 0, 10000, 1):
            raise ValueError("unsupported HTDemucs position encoding")
        if not _normalization(model):
            raise ValueError("unsupported HTDemucs normalization")
        torch = hooks.torch_module()
        nn_mod = getattr(getattr(torch, "nn", None), "Module", None)
        state_cls = (
            Float32FingerprintState
            if isinstance(nn_mod, type) and isinstance(model, nn_mod)
            else Float32State
        )
        self.state: Float32FingerprintState | Float32State = state_cls(
            torch, model, device=hooks.model_device(model)
        )

    def matches(self, torch: Any, model: Any, device: Any) -> bool:
        return (
            self.config == _configuration(model)
            and _normalization(model)
            and self.state.matches(torch, model, device)
        )


def _supported(hooks: Any, torch: Any, model: Any, mix: Any) -> bool:
    return (
        hooks.model_input_matches(torch, model, mix)
        and mix.dtype == torch.float32
        and mix.ndim == 3
        and mix.shape[1] == 2
        and all(mix.shape)
    )


def _separate(hooks: Any, native: Any, mix: Any, **options: Any) -> Any:
    import numpy as np

    # Demucs 4.0.1 CrossTransformerEncoder._get_pos_embedding consumes
    # one draw even for the fixed zero shift. Subsequent shifts depend on it.
    random.randrange(1)
    pcm = hooks.as_array(mix)
    stems = np.stack([native.separate(stereo, **options) for stereo in pcm])
    return hooks.tensor_like(stems, mix)


class _Route:
    def __init__(
        self, patches: Any, hooks: Any, load: Callable[..., Any], target: str
    ) -> None:
        self.patches = patches
        self.hooks = hooks
        self.load = load
        self.target = target
        self.active: ContextVar[Any] = ContextVar("htdemucs_model", default=None)

    def supports_device(self, *devices: Any) -> bool:
        return _audio.supports_device(self.hooks.torch_module(), self.target, *devices)

    def setup(self, model: Any, record: dict[str, Any]) -> Any:
        original = model.forward
        checkpoint = _Checkpoint(self.hooks, model)
        native = _audio.load(self.hooks.torch_module(), self.target, self.load, model)
        segment = int(model.segment * 44100)
        ask = getattr(native, "options_for", None)

        @wraps(original)
        def forward(mix: Any) -> Any:
            if self.active.get() is not model:
                return original(mix)
            torch = self.hooks.torch_module()
            if not _supported(self.hooks, torch, model, mix):
                return self.hooks.delegate(
                    record, original, "mix dtype, shape or context", mix
                )
            if mix.shape[-1] != segment or not self.supports_device(mix.device):
                return self.hooks.delegate(record, original, "segment or device", mix)
            if not checkpoint.matches(torch, model, mix.device):
                return self.hooks.delegate(
                    record, original, "changed HTDemucs state", mix
                )
            try:
                # Demucs hands over the mix on the device where it would compute.
                options = ask(mix) if ask else {}
            except (RuntimeError, ValueError) as error:
                return self.hooks.delegate(record, original, str(error), mix)
            return self.hooks.run_accelerated(
                record,
                "htdemucs.separate",
                _separate,
                self.hooks,
                native,
                mix,
                **options,
            )

        return native, {"forward": forward}

    def attach(self, model: Any, candidate: Any) -> Any:
        state = self.patches.load(
            candidate, lambda record: self.setup(candidate, record)
        )
        if state is None or candidate is model:
            return state
        bag = self.patches.load(
            model, lambda record: (state.native, {}), record=state.record
        )
        if bag is None or bag.native is not state.native:
            return None
        return bag

    def wrap(self, original: Callable[..., Any]) -> Callable[..., Any]:
        signature = inspect.signature(original)

        @wraps(original)
        def apply(*args: Any, **kwargs: Any) -> Any:
            options = _audio.bind(signature, args, kwargs)
            if options is None or options.get("pool") is not None:
                # The SDK passes its pool through every recursive call.
                return original(*args, **kwargs)
            model = options["model"]
            sdk = importlib.import_module("demucs.apply")
            candidate = _candidate(sdk, model)
            if candidate is None or options.get("num_workers", 0):
                return self.hooks.unsupported_call(
                    original,
                    "htdemucs",
                    "expected a single four-stem separator without workers",
                    *args,
                    **kwargs,
                )
            if not self.supports_device(
                self.hooks.model_device(candidate),
                getattr(options["mix"], "device", None),
                options.get("device"),
            ):
                return self.hooks.unsupported_call(
                    original, "htdemucs", "unsupported device", *args, **kwargs
                )
            state = self.attach(model, candidate)
            token = self.active.set(candidate if state is not None else None)
            try:
                return original(*args, **kwargs)
            finally:
                self.active.reset(token)

        return apply


def install(patches: Any, hooks: Any, load: Callable[..., Any], target: str) -> bool:
    """Preserve the SDK's public apply_model signature and import aliases."""
    route = _Route(patches, hooks, load, target)
    return bool(patches.install(("demucs.apply", "", "apply_model", route.wrap)))
