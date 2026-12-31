# SPDX-License-Identifier: MIT
"""Moonshine's Transformers loader and the shared native greedy path."""

from __future__ import annotations

import sys
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from threading import Lock
from typing import Any

from . import _sound_files
from ._generation_methods import (
    preserve_methods as preserve_methods,
    sdk_method,
)
from ._native_hooks import MOONSHINE_MODEL_MODULE
from ._torch_state import FingerprintState, plain_layer

# Official UsefulSensors weights and matching model configs, including local copies.
_SNAPSHOTS = {
    "867cd2215804859c55aa972d740bd5002be149b4e7526328c895d2408848c736": "47a43777a14e17b1ffd5f533e021d4d18c3c475cbb96de0947ce409e16444ded",
    "e020c79d0a979a7ec099f718ff1cd2f19e92aead230d69654bca5975a8e1b862": "f2073049d85ebf3d02825a35e6355004d59310568a1098779e4421b01333a2b1",
}

# Tiny. Its FP16 original gave other tokens than the engine on one of 64 clips.
_ONLY_FP32 = "867cd2215804859c55aa972d740bd5002be149b4e7526328c895d2408848c736"


# The engines decode the clips of a batch together.
MAX_CLIPS = 32
_STEM = ((127, 64), (7, 3), (3, 2))  # kernel and stride of the convolutions, which add no padding
_MIN_SAMPLES = 127 + 64 * (6 + 3 * 2)
_APART = 64 * 3 * 2  # samples between two frames
_ONLY_TOGETHER = "Moonshine clips filled up with silence"


def fill_up(rows: list[list[int]], pad: int) -> list[list[int]]:
    """Give all clips the length of the longest answer, as ``generate`` does."""
    longest = max(map(len, rows))
    return [row + [pad] * (longest - len(row)) for row in rows]


def _original_model(model: Any, _ref: Any) -> bool:
    module = sys.modules.get(MOONSHINE_MODEL_MODULE) or sys.modules.get("transformers")
    cls = vars(module).get("MoonshineForConditionalGeneration") if module else None
    return type(model) is cls and all(
        name not in vars(model) and sdk_method(cls, name)
        for name in ("generate", "forward")
    )


def _checkpoint(hooks: Any, path: Path) -> str:
    weights = hooks.content_digest(path / "model.safetensors")
    if _SNAPSHOTS.get(weights) != hooks.content_digest(path / "config.json"):
        raise ValueError("unqualified Moonshine weights or config")
    return str(weights)


def _inputs(hooks: Any, torch: Any, model: Any, audio: Any) -> bool:
    return bool(
        _clip_error(hooks, torch, model, audio) is None
        and 16000 <= audio.shape[1] <= 480000
        and audio.device == model.device
        and not hooks.autocast_enabled(torch, audio)
    )


def _frames(samples: int) -> int:
    for kernel, stride in _STEM:
        samples = (samples - kernel) // stride + 1
    return samples


def _own_frames(hooks: Any, torch: Any, audio: Any, mask: Any) -> list[int] | str | None:
    """Count the frames that begin in the sound of each clip, or name what the engines do not know.

    None: no clip is filled up. A processor fills up the shorter clips of a batch with silence,
    and its mask says where. The original hides the frames that begin in this silence from every
    attention, but its first normalization counts them.
    """
    if mask is None:
        return None
    if not (
        hooks.strided_tensor(torch, mask)
        and mask.shape == audio.shape
        and mask.device == audio.device
        and mask.dtype in (torch.int32, torch.int64, torch.bool)
    ):
        return "Moonshine attention mask"
    samples = mask.shape[1]
    sounds = mask.sum(1)
    inside = torch.arange(samples, device=mask.device) < sounds[:, None]
    known = ((mask == inside) & (inside | (audio == 0))).all()
    known, *sounds = torch.cat([known[None].to(sounds.dtype), sounds]).cpu().tolist()  # one transfer for all
    if not known or min(sounds) < 1:
        return "Moonshine attention mask"
    if min(sounds) == samples:
        return None
    return [min(_frames(samples), (sound - 1) // _APART + 1) for sound in sounds]


def _saved(torch: Any, model: Any) -> Any:
    half = model.dtype == torch.float16
    return FingerprintState(
        torch,
        model,
        dtype=torch.float16 if half else torch.float32,
        round_dtypes=() if half else (torch.float16,),
    )


class _Config:
    """The settings of a model as they were when this was made."""

    def __init__(self, config: Any) -> None:
        self._saved = config.to_dict()
        self._own = deepcopy(vars(config))

    def same(self, config: Any) -> bool:
        # ``to_dict`` takes a quarter of a millisecond, so it answers only where the attributes differ.
        return bool(vars(config) == self._own or config.to_dict() == self._saved)


class Attached:
    """Layers, config and weights of a model as they were when an explicit installation took it over."""

    def __init__(self, torch: Any, model: Any) -> None:
        self._state = _saved(torch, model)
        self._config = _Config(model.config)
        self._lock = Lock()

    def change(self, torch: Any, model: Any) -> str | None:
        """Name what is different now, None if nothing is. ``model.half()`` after the load is no change."""
        if not plain_layer(model) or not self._config.same(model.config):
            return "modified Moonshine model"
        with self._lock:
            if (model.dtype, self._state.dtype) == (torch.float16, torch.float32):
                self._state.round_to(torch, torch.float16)
        with torch.no_grad():
            same = self._state.matches(torch, model, model.device)
        return None if same else "modified Moonshine weights"


class _Decoder:
    """Open native state only after the actual call establishes device and eligibility."""

    def __init__(
        self, hooks: Any, model: Any, path: Path, build: Callable[[Path], Any]
    ) -> None:
        self.hooks = hooks
        self.path = path
        self.build = build
        self.weights = _checkpoint(hooks, path)
        self.state = _saved(hooks.torch_module(), model)
        self.config = _Config(model.config)
        self.handle: Any = None
        self.lock = Lock()
        self.failure: str | None = None

    def matches(self, torch: Any, model: Any, device: Any) -> bool:
        """Compare the weights with those saved at load, also after model.half()."""
        with self.lock:
            if (model.dtype, self.state.dtype) == (torch.float16, torch.float32):
                self.state.round_to(torch, torch.float16)
        return bool(self.state.matches(torch, model, device))

    def _build(self) -> Any:
        if _checkpoint(self.hooks, self.path) != self.weights:
            raise ValueError("Moonshine checkpoint changed since load")
        handle = self.build(self.path)
        try:
            if _checkpoint(self.hooks, self.path) != self.weights:
                raise ValueError("Moonshine checkpoint changed during packing")
        except Exception:
            handle.close()
            raise
        return handle

    def open(self) -> Any:
        with self.lock:
            if self.failure:
                return self.failure
            if self.handle is None:
                try:
                    self.handle = self._build()
                except Exception as exc:  # noqa: BLE001 - only preparation can delegate
                    self.failure = f"Moonshine preparation: {exc}"
                    return self.failure
            return self.handle


def _placement(torch: Any, backend: str, device: Any) -> bool:
    if backend == "metal":
        return bool(device.type == "mps")
    return bool(
        device.type == "cuda" and device.index == 0 and torch.cuda.current_device() == 0
    )


def _measured_fp16(torch: Any, model: Any, backend: str) -> bool:
    """Tell whether an FP16 model gave equal tokens on this kind of card.

    Base did on an A10G. On a Tesla T4 it differed on 3 of 64 clips.
    """
    if model.dtype != torch.float16 or backend != "cuda":
        return True
    return bool(torch.cuda.get_device_capability(0)[0] >= 8)


def _search(hooks: Any, model: Any, options: dict[str, Any]) -> Any:
    search = hooks.moonshine_search(model, options, 1, 2)
    if isinstance(search, str):
        return search
    if search.num_beams != 1 or not 1 <= search.max_new_tokens <= 193:
        return "Moonshine greedy generation budget"
    return search


def _padding(model: Any, eos: int) -> int | str:
    config = getattr(model, "generation_config", None)
    if config is None:
        return "missing Moonshine generation_config"
    pad = getattr(config, "pad_token_id", None)
    if pad is None:
        return eos
    if type(pad) is not int or not 0 <= pad < 2**63:
        return "Moonshine generation_config.pad_token_id"
    return pad


def _clip_error(hooks: Any, torch: Any, model: Any, audio: Any) -> str | None:
    if not hooks.strided_tensor(torch, audio) or audio.ndim != 2:
        return "Moonshine audio input"
    batch, samples = audio.shape
    if not 1 <= batch <= MAX_CLIPS:
        return f"batch of {batch} clips"
    if not _MIN_SAMPLES <= samples < 2**31:
        return "Moonshine audio length"
    if audio.dtype not in (torch.float32, torch.float16) or audio.dtype != model.dtype:
        return "Moonshine audio dtype"
    return None


def explicit_request(
    hooks: Any,
    torch: Any,
    model: Any,
    audio: Any,
    options: dict[str, Any],
    start: int,
    eos: int,
) -> tuple[Any, int, list[int] | None] | str:
    """Prepare an explicit greedy or beam call before decoding any row: its search, padding token
    and, where silence fills up a clip, the frames of each clip.

    An unset greedy length is the native audio-length default. An explicit
    overrun would otherwise be silently truncated by the greedy decoder.
    """
    pad = _padding(model, eos)
    if isinstance(pad, str):
        return pad
    search = hooks.moonshine_search(model, options, start, eos)
    if isinstance(search, str):
        return search
    if search.max_new_tokens > hooks.MOONSHINE_MAX_TOKENS:
        return "max_new_tokens or max_length beyond the native cache"
    if error := _clip_error(hooks, torch, model, audio):
        return error
    own = _own_frames(hooks, torch, audio, options.get("attention_mask"))
    if isinstance(own, str):
        return own
    if not torch.isfinite(audio).all():
        return "nonfinite audio"
    return search, pad, own


def explicit_together(
    engine: Any, audio: Any, request: tuple[Any, int, list[int] | None], quant: str
) -> bool | str:
    """Say whether the clips of an explicit call are decoded together, or why nothing else would do."""
    search, _, own = request
    if search.num_beams == 1 and quant == "fp16" and _together(engine, audio, own):
        return True
    return _ONLY_TOGETHER if own else False


def _audio_error(
    hooks: Any, torch: Any, model: Any, backend: str, audio: Any
) -> str | None:
    if not _inputs(hooks, torch, model, audio):
        return "Moonshine audio"
    if not _placement(torch, backend, audio.device):
        return "Moonshine device"
    if not _measured_fp16(torch, model, backend):
        return "Moonshine in FP16 on a card before Ampere"
    return None


def _extract_audio(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[bool, Any]:
    if len(args) > 1 or (args and "input_values" in kwargs):
        return False, None
    return True, args[0] if args else kwargs.get("input_values")


def _request(
    native: _Decoder,
    model: Any,
    backend: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    if native.failure:
        return native.failure
    if native.weights == _ONLY_FP32 and str(model.dtype) == "torch.float16":
        return "Moonshine Tiny in FP16"
    ok, audio = _extract_audio(args, kwargs)
    if not ok:
        return "Moonshine positional arguments"
    pad = _padding(model, 2)
    if isinstance(pad, str):
        return pad
    hooks = native.hooks
    search = _search(hooks, model, kwargs)
    if isinstance(search, str):
        return search
    torch = hooks.torch_module()
    error = _audio_error(hooks, torch, model, backend, audio)
    if error is not None:
        return error
    own = _own_frames(hooks, torch, audio, kwargs.get("attention_mask"))
    return own if isinstance(own, str) else (audio, own, search, pad)


def _model_error(native: _Decoder, torch: Any, model: Any, audio: Any) -> str | None:
    if not plain_layer(model) or not native.config.same(model.config):
        return "modified Moonshine model"
    if not torch.isfinite(audio).all():
        return "nonfinite audio"
    with torch.no_grad():
        if not native.matches(torch, model, audio.device):
            return "modified Moonshine weights"
    return None


def _fp16_ran(engine: Any) -> None:
    if engine.last_formats != frozenset({"fp16"}):
        raise RuntimeError(f"unexpected Moonshine precision: {engine.last_formats}")


def _together(engine: Any, audio: Any, own: list[int] | None) -> Any:
    """Return the method of the engine that decodes these clips together, or None.

    Only this method knows a clip that is filled up, so such a clip gets it even alone.
    """
    clips, samples = audio.shape
    takes = getattr(engine, "takes_clips", None)
    if (clips == 1 and not own) or (takes and not takes(samples)):
        return None
    return getattr(engine, "transcribe_clips", None)


def _one_by_one(engine: Any, backend: str, clips: Any, limit: int) -> list[list[int]]:
    rows = []
    for clip in clips:
        ids, _ = engine.transcribe_ids(
            clip,
            quant="fp16",
            max_new_tokens=limit,
            steps_per_batch=4 if backend == "metal" else 1,
        )
        _fp16_ran(engine)
        rows.append(ids)
    return rows


def _generate(native: _Decoder, model: Any, record: dict[str, Any]) -> Any:
    hooks = native.hooks
    original = model.generate

    def generate(*args: Any, **kwargs: Any) -> Any:
        def delegate(reason: str) -> Any:
            return hooks.delegate(record, original, reason, *args, **kwargs)

        request = _request(native, model, record["backend"], args, kwargs)
        if isinstance(request, str):
            return delegate(request)
        audio, own, search, pad = request
        torch = hooks.torch_module()
        if error := _model_error(native, torch, model, audio):
            return delegate(error)
        engine = native.open()
        if isinstance(engine, str):
            return delegate(engine)
        together = _together(engine, audio, own)
        if own and not together:
            return delegate(_ONLY_TOGETHER)
        clips = () if together else audio.detach().float().cpu().numpy()

        def infer() -> Any:
            limit = search.max_new_tokens
            if together:
                rows = together(audio, limit, own)
                _fp16_ran(engine)
            else:
                rows = _one_by_one(engine, record["backend"], clips, limit)
            record["effective_precision"] = "fp16"
            return torch.tensor(
                fill_up(rows, pad), dtype=torch.long, device=audio.device
            )

        return hooks.run_accelerated(record, "Moonshine generate", infer)

    return preserve_methods(hooks, model, record, generate)


class Loader:
    """Give automatic and explicit installation one owner for from_pretrained."""

    def __init__(self, hooks: Any, build: Callable[[Path], Any]) -> None:
        self.hooks = hooks
        self.build = build
        self.patches = hooks.ModelPatches("moonshine")
        self.explicit: Any = None

    def setup(
        self,
        model: Any,
        ref: Any,
        args: tuple[Any, ...],
        options: dict[str, Any],
        record: dict[str, Any],
    ) -> Any:
        hooks = self.hooks
        hooks.load_options(args, options, *hooks.HF_LOAD_OPTIONS)
        if hooks._default_precision("moonshine") != "fp16":
            raise ValueError(
                "use explicit installation for another Moonshine precision"
            )
        path = hooks.snapshot_path(ref, model, options)
        native = _Decoder(hooks, model, path, self.build)
        record.update(precision="fp16", effective_precision=None, checkpoint=str(path))
        return native, {"generate": _generate(native, model, record)}

    def factory(self, original: Any) -> Any:
        automatic = self.patches.loader(self.setup, matches=_original_model)(original)

        def loaded(cls: Any, *args: Any, **kwargs: Any) -> Any:
            explicit = self.explicit
            if explicit is None:
                return automatic(cls, *args, **kwargs)
            model = original(cls, *args, **kwargs)
            if not _original_model(model, None):
                return model
            # The automatic classes pass on the config that they have read, and it is judged by where the model comes from.
            ref = args[0] if args else kwargs.get("pretrained_model_name_or_path")
            token = self.hooks._LOAD_REFERENCE.set(ref)
            try:
                return explicit(model, *args, **kwargs)
            finally:
                self.hooks._LOAD_REFERENCE.reset(token)

        return loaded

    def install(self) -> bool:
        installed = self.patches.install(
            (
                "transformers",
                "MoonshineForConditionalGeneration",
                "from_pretrained",
                self.factory,
            ),
            required=True,
        )
        # A help for its pipeline, which the model does not need.
        if installed:
            self.patches.install(*_sound_files.targets("AutomaticSpeechRecognitionPipeline"))
        return bool(installed)

    def uninstall(self) -> None:
        self.patches.uninstall()
        self.explicit = None
