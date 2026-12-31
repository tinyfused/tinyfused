# SPDX-License-Identifier: MIT
"""Silero v5 clips and speech timestamps. Stock keeps the live TorchScript stream."""

from __future__ import annotations

import hashlib
import inspect
import sys
from functools import partial, wraps
from pathlib import Path
from threading import Lock
from typing import Any, Callable, NoReturn, Protocol
from weakref import WeakSet

from ._speech import SpeechHooks

_ENGINE = "silero_vad"
_JIT = "85c48e1f0ecb604e5d2a268f3ccfb912d4f7e935acdc86af5a3fc5b0aea7b29a"
_HELPER_CODE = "53a55bcf1b642fea9097c2041e44b39eec956953277b78cea1d3e30c697ab5f2"

# The largest difference between a native and an original score that
# get_speech_timestamps accepts. A score this close to a threshold could fall on
# the other side of it, so the original decides such a clip.
SCORE_LIMIT = 1e-5
# The cell state of this network grows with the length of the speech, up to 2,500
# after ten minutes, and the absolute error of the engine's state grows with it.
# A suite whose engine passed the comparison of long recordings sets a longer limit.
CLIP_SECONDS = 20

_FORM = "the audio is not one float32 CPU clip of at least 32 ms at 8 or 16 kHz"
_RANGE = "the samples are not finite or lie outside -1 to 1"
_WEIGHTS = "the model is in training mode or its weights changed"
_AUTOCAST = "CPU autocast changes the precision of the scores"
_CHANGED = "the model is wrapped, or its methods or the hooks of all modules changed"
_PROGRESS = "a progress callback runs after every frame"
_LENGTH = "the clip has more than {} s of audio"
_THRESHOLD = "a score lies too close to a threshold"
_HELPERS = "the helper functions are not those of silero-vad 5.1.2"
_FILE = (
    "the model was not loaded by its path alone, or its weights are not those of "
    "silero-vad 5.1.2"
)


class Clip(Protocol):
    def predict_clip(self, audio: Any, rate: int, /) -> tuple[Any, Any]: ...


class _Backend(SpeechHooks, Protocol):
    def new_record(self, engine: str, /) -> dict[str, Any]: ...
    def count_accelerated(self, record: dict[str, Any], /) -> None: ...
    def accelerator_failed(
        self, record: dict[str, Any], error: Exception, where: str, /
    ) -> NoReturn: ...
    def device_autocast_enabled(self, torch: Any, placement: Any, /) -> bool: ...
    def prepare_attr_patch(self, owner: Any, name: str, replacement: Any, /) -> Any: ...


def _verified_helpers(module: Any) -> bool:
    """Tell whether get_speech_timestamps is the code that the hook was tested with."""
    try:
        source = Path(module.__file__).read_bytes()
    except (AttributeError, OSError, TypeError):
        return False
    return hashlib.sha256(source).hexdigest() == _HELPER_CODE


def _official(path: Any) -> bool:
    source = Path(path)
    return (
        source.name == "silero_vad.jit"
        and hashlib.sha256(source.read_bytes()).hexdigest() == _JIT
    )


def _fingerprint(model: Any) -> bytes | None:
    """Check current CPU weights, including writes through an alias."""
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if value.device.type != "cpu" or not value.is_contiguous():
            return None
        digest.update(str((name, value.shape, value.dtype)).encode())
        digest.update(value.detach().numpy())
    return digest.digest()


def _mono(torch: Any, x: Any) -> bool:
    return (
        type(x) is torch.Tensor
        and x.device.type == "cpu"
        and x.dtype == torch.float32
        and not x.requires_grad
        and (x.ndim == 1 or (x.ndim == 2 and x.shape[0] == 1))
    )


def _pcm(torch: Any, x: Any, sr: Any, seconds: int = CLIP_SECONDS) -> Any:
    """Return the samples, or say in a ValueError why the engine cannot take them."""
    import numpy as np  # type: ignore[import-not-found]

    if type(sr) is not int or sr not in (8000, 16000):
        raise ValueError(_FORM)
    if not _mono(torch, x) or x.shape[-1] < sr * 32 // 1000:
        raise ValueError(_FORM)
    if x.shape[-1] > seconds * sr:
        raise ValueError(_LENGTH.format(seconds))
    audio = x.numpy().reshape(-1)
    if not audio.flags.c_contiguous:
        raise ValueError(_FORM)
    if not np.isfinite(audio).all() or np.abs(audio).max() > 1:
        raise ValueError(_RANGE)
    return audio


def _squeeze_1d(x: Any) -> Any:
    while x.ndim > 1 and x.shape[0] == 1:
        x = x.squeeze(0)
    return x


def _wave(torch: Any, audio: Any, rate: Any) -> tuple[Any, Any]:
    """Prepare audio as get_speech_timestamps does, down to whole frames."""
    x = _squeeze_1d(audio if torch.is_tensor(audio) else torch.Tensor(audio))
    if x.ndim != 1 or type(rate) is not int:
        raise ValueError(_FORM)
    if rate > 16000 and rate % 16000 == 0:
        x, rate = x[:: rate // 16000], 16000
    missing = rate * 32 // 1000 - len(x)
    if len(x) and missing > 0:
        x = torch.nn.functional.pad(x, (0, missing))
    return x.contiguous(), rate


def _levels(options: Any) -> tuple[float, float]:
    speech = float(options["threshold"])
    silence = options["neg_threshold"]
    return speech, speech - 0.15 if silence is None else float(silence)


def _undecided(scores: Any, levels: tuple[float, float]) -> bool:
    """Tell whether an accepted score error could change a speech decision."""
    import numpy as np

    values = scores.numpy().astype(np.float64)
    return any(bool((np.abs(values - v) <= SCORE_LIMIT).any()) for v in levels)


def _steps(model: Any) -> tuple[Any, ...]:
    """Return what runs when somebody resets the model and calls it on a frame."""
    kind, own = type(model), vars(model)
    # TorchScript keeps its methods on the instance after the first access.
    methods = tuple(getattr(model, n, None) for n in ("forward", "reset_states"))
    inner = own.get("_call_impl"), own.get("_wrapped_call_impl")
    return kind, kind.__call__, *methods, *inner


def _global_hooks(torch: Any) -> bool:
    hooks = torch.nn.modules.module
    return bool(hooks._global_forward_hooks or hooks._global_forward_pre_hooks)


class _Replay:
    """Stand in for the model while the SDK turns finished scores into timestamps."""

    def __init__(self, scores: Any) -> None:
        self._scores = iter(scores)

    def reset_states(self) -> None:
        pass

    def __call__(self, chunk: Any, rate: int) -> Any:
        return next(self._scores)


def _infer(torch: Any, model: Any, native: Clip, audio: Any, rate: int) -> Any:
    import numpy as np

    scores, state = native.predict_clip(audio, rate)
    chunk = rate * 32 // 1000
    count = (len(audio) + chunk - 1) // chunk
    if scores.shape != (1, count) or state.shape != (2, 1, 128):
        raise ValueError("Invalid Silero clip dimensions")
    if any(v.dtype != np.float32 or not np.isfinite(v).all() for v in (scores, state)):
        raise ValueError("Invalid Silero scores or state")
    if scores.min() < 0 or scores.max() > 1:
        raise ValueError("Invalid speech probability")
    # The next stock step sees the tail of the zero-padded final chunk.
    tail = np.zeros((1, chunk // 8), dtype=np.float32)
    samples = audio[count * chunk - tail.size :]
    tail[0, : len(samples)] = samples
    model._state = torch.from_numpy(state)
    model._context = torch.from_numpy(tail)
    model._last_sr = rate
    model._last_batch_size = 1
    return torch.from_numpy(scores)


def _arguments(x: Any, sr: Any) -> tuple[Any, Any]:
    return x, sr


class _LazyClip:
    """Streaming callers never need packed weights or a device handle."""

    def __init__(self, opener: Callable[[Any], Clip], backend: _Backend) -> None:
        self._opener: Callable[[Any], Clip] | None = opener
        self._backend = backend
        self._lock = Lock()
        self._clip: Clip | None = None

    def get(self, model: Any, record: dict[str, Any]) -> Clip | None:
        with self._lock:
            if self._opener is not None:
                try:
                    self._clip = self._opener(model)
                except Exception as error:
                    record["active"] = False
                    record["last_fallback_reason"] = self._backend.warn_load_fallback(
                        _ENGINE, error
                    )
                self._opener = None
            return self._clip


class _Served:
    """One hooked model with its engine, its own method and its status record."""

    def __init__(
        self,
        backend: _Backend,
        model: Any,
        opener: Callable[[Any], Clip],
        signature: bytes,
        seconds: int,
    ) -> None:
        self.backend = backend
        self.model = model
        self.stock = model.audio_forward
        self.record = backend.new_record(_ENGINE)
        self.torch = backend.torch_module()
        self._signature = signature
        self.seconds = seconds
        self._steps = _steps(model)
        self._lazy = _LazyClip(opener, backend)

    def _admit(self, x: Any, rate: Any) -> tuple[Any, Clip | None]:
        """Return the samples and the engine, or raise with the reason against it."""
        audio = _pcm(self.torch, x, rate, self.seconds)
        if self.backend.device_autocast_enabled(self.torch, "cpu"):
            raise ValueError(_AUTOCAST)
        if self.model.training or _fingerprint(self.model) != self._signature:
            raise ValueError(_WEIGHTS)
        return audio, self._lazy.get(self.model, self.record)

    def _untouched(self, model: Any) -> bool:
        """Tell whether a call of this model runs the network and nothing else."""
        if model is not self.model or _global_hooks(self.torch):
            return False
        return all(a is b for a, b in zip(_steps(model), self._steps, strict=True))

    def original(self, *args: Any, **kwargs: Any) -> Any:
        self.backend.count_original(self.record)
        return self.stock(*args, **kwargs)

    def predict(self, *args: Any, **kwargs: Any) -> Any:
        try:
            x, rate = _arguments(*args, **kwargs)
            audio, native = self._admit(x, rate)
        except (TypeError, ValueError, RuntimeError, AttributeError) as error:
            self.backend.note_delegation(self.record, str(error))
            return self.stock(*args, **kwargs)
        if native is None:
            return self.original(*args, **kwargs)
        return self.backend.run_accelerated(
            self.record,
            "silero audio_forward",
            lambda: _infer(self.torch, self.model, native, audio, rate),
        )

    def scores(self, options: dict[str, Any]) -> Any:
        """Score a clip for get_speech_timestamps, or leave it to the SDK with None."""
        backend, record = self.backend, self.record
        try:
            if options["progress_tracking_callback"]:
                raise ValueError(_PROGRESS)
            if not self._untouched(options["model"]):
                raise ValueError(_CHANGED)
            levels = _levels(options)
            x, rate = _wave(self.torch, options["audio"], options["sampling_rate"])
            audio, native = self._admit(x, rate)
        except (TypeError, ValueError, RuntimeError, AttributeError) as error:
            backend.note_delegation(record, str(error))
            return None
        if native is None:
            backend.count_original(record)
            return None
        try:
            scores = _infer(self.torch, self.model, native, audio, rate)[0]
        except Exception as error:
            backend.accelerator_failed(record, error, "silero timestamps")
        if _undecided(scores, levels):
            backend.note_delegation(record, _THRESHOLD)
            return None
        backend.count_accelerated(record)
        return scores


class SileroHook:
    def __init__(self, backend: _Backend, seconds: int = CLIP_SECONDS) -> None:
        self.backend = backend
        self.seconds = seconds
        self._activation = backend.Activation()
        self._patches: list[Any] = []
        self._routes: WeakSet[Any] = WeakSet()
        self._lock = Lock()

    def _attach(
        self,
        model: Any,
        opener: Callable[[Any], Clip],
        signature: bytes,
        activation: Any,
    ) -> None:
        served = _Served(self.backend, model, opener, signature, self.seconds)
        stock, record = served.stock, served.record

        @wraps(stock)
        def original(*args: Any, **kwargs: Any) -> Any:
            return served.original(*args, **kwargs)

        method = self.backend._route(
            original,
            partial(served.predict),
            (_ENGINE,),
            _ENGINE,
            activation.child(record),
        )
        method._silero_served = served
        if hasattr(stock, "schema"):
            method.schema = stock.schema
        # Do not keep a loaded module alive after its caller lets it go.
        method._silero_binding = (model, stock)
        with self._lock:
            if activation.active:
                self._routes.add(method)
                model.tinyfused = record
                model.audio_forward = method

    def _loader(
        self, init: Callable[..., Any], opener: Callable[[Any], Clip], activation: Any
    ) -> Callable[..., Any]:
        @wraps(init)
        def load(*args: Any, **kwargs: Any) -> Any:
            model = init(*args, **kwargs)
            if not activation.active or not self.backend._eligible((_ENGINE,), _ENGINE):
                return model
            try:
                if len(args) == 1 and not kwargs and _official(args[0]):
                    signature = _fingerprint(model)
                    if signature is not None:
                        self._attach(model, opener, signature, activation)
                else:
                    self.backend.warn_load_fallback(_ENGINE, _FILE)
            except Exception as error:
                self.backend.warn_load_fallback(_ENGINE, error)
            return model

        return load

    def _timestamps(
        self, sdk: Callable[..., Any], verified: bool
    ) -> Callable[..., Any]:
        """Score the whole clip in one call and leave the decisions to the SDK."""
        signature = inspect.signature(sdk)

        @wraps(sdk)
        def native(*args: Any, **kwargs: Any) -> Any:
            try:
                call = signature.bind(*args, **kwargs)
            except TypeError:
                return sdk(*args, **kwargs)
            call.apply_defaults()
            method = getattr(call.arguments["model"], "audio_forward", None)
            served = getattr(method, "_silero_served", None)
            if served and not verified:
                self.backend.note_delegation(served.record, _HELPERS)
                return sdk(*args, **kwargs)
            scores = served and served.scores(call.arguments)
            if scores is None:
                return sdk(*args, **kwargs)
            call.arguments["model"] = _Replay(scores)
            return sdk(*call.args, **call.kwargs)

        routed: Callable[..., Any] = self.backend._route(
            sdk, native, (_ENGINE,), _ENGINE, self._activation
        )
        return routed

    def install(self, opener: Callable[[Any], Clip]) -> bool | None:
        if self._patches:
            return None
        module = self.backend._optional_module("silero_vad.model")
        init = getattr(module, "init_jit_model", None)
        if not callable(init):
            return False
        activation = self._activation

        load = self._loader(init, opener, activation)
        patches = [self.backend.prepare_attr_patch(module, "init_jit_model", load)]
        utilities = sys.modules.get(init.__module__)
        if utilities not in (None, module):
            # The hubconf.py of the Silero repository takes the loader from here.
            patches.append(
                self.backend.prepare_attr_patch(utilities, "init_jit_model", load)
            )
        if callable(getattr(utilities, "get_speech_timestamps", None)):
            timestamps = partial(
                self._timestamps, verified=_verified_helpers(utilities)
            )
            # In place, so that a reference taken before this import follows.
            patches.append(
                self.backend.InPlacePatch(
                    utilities, "get_speech_timestamps", timestamps, deferred=True
                )
            )
        with self.backend.commit_install(_ENGINE) as allowed:
            if not allowed or activation is not self._activation:
                return False
            if not self._patches:
                self.backend.publish_patches(self._patches, tuple(patches))
        return None

    def uninstall(self) -> None:
        self._activation.invalidate()
        self._activation = self.backend.Activation()
        with self._lock:
            for method in list(self._routes):
                model, stock = method._silero_binding
                if model.audio_forward is method:
                    model.audio_forward = stock
            self._routes.clear()
        self.backend.restore_patches(self._patches)
