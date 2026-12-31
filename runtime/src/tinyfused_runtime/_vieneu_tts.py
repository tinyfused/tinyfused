# SPDX-License-Identifier: MIT
"""VieNeu v3 Turbo keeps its own sampling, retries and streaming sessions."""

from __future__ import annotations

import inspect
import sys
from contextlib import suppress
from copy import deepcopy
from functools import wraps
from pathlib import Path
from threading import Lock
from typing import Any

from . import _native_hooks as registry
from ._generation_methods import bind_class_method, sdk_method
from ._torch_state import FingerprintState, plain_layer, supports_device

_REVISION = "6aa02b01e445cc585582cf0ba480bc3ea6c8dd68"
_CLASS = "VieNeuTTSv3Turbo"
_BACKBONE = {
    "config.json": "a9f8d9c4b4736448ab355d1a98cfe48f5e39aecf2916c37b0806c228612e9a2d",
    "model.safetensors": "119003a9e121760d1c3b9b50bd675bfde8d5f3de2b12641cf97a17d3883a5da7",
    "tokenizer.json": "6cc6bcbe380b8c37bd9f2514e37c5dfa3e00e122c6e3125dae5c4afe48e39158",
}
_CODEC = {
    "configuration_moss_audio_tokenizer.py": "b2d67dc4581e70f4b69b2d7eccefe32581d0c5192fe4d97fe1830e94a255b8aa",
    "modeling_moss_audio_tokenizer.py": "b14af7c188944da5101adbd4aaa9c3617d66b83507f0efbd6eb416381a105930",
    "config.json": "b38892f8ba00efc18af2ad9eca999c7603f871548c2e7f99258cb1cefc70ee06",
    "model-00001-of-00001.safetensors": "34d9880d805eecb21bde975202b1c256dbd0eb98c8680b9d3aeffd2bc6ac2f67",
    "model.safetensors.index.json": "2bf639e2c37c8502b1d0d92bf616b8108cb9975d42f587487a103682575b1d6d",
}
_SDK = "d0024491a29d55bf314aa46c8debe46ad349ecf9e86e582df003b84084c5647b"
_LOCK = "80fd6e15ecd9d962ff04d90821f112506431afe734ae394f060d7955168b579b"


def qualified(hooks: Any, model: Path, codec: Path) -> bool:
    """Only pack the same local MOSS shard that the original loader resolved."""
    if len(list(codec.glob("*.safetensors"))) != 1:
        return False
    if any(
        (codec / name).exists()
        for name in (
            "adapter_config.json",
            "pytorch_model.bin",
            "pytorch_model.bin.index.json",
        )
    ):
        return False
    return all(
        hooks.content_digest(directory / name) == digest
        for directory, files in ((model, _BACKBONE), (codec, _CODEC))
        for name, digest in files.items()
    )


_CODEC_METHODS = (
    "decode",
    "batch_decode",
    "_decode_frame",
    "_prepare_codes_batch",
    "_restore_channels_from_codec",
    "_codec_inference_autocast",
    "_raise_if_plain_decode_conflicts_with_active_session",
)


def _original_methods(model: Any) -> bool:
    codec = model.audio_tokenizer
    cls = type(codec)
    autocast = cls._codec_inference_autocast
    return (
        sdk_method(type(model), "_Tnq_to_moss_codes")
        and inspect.unwrap(autocast).__globals__["__name__"] == cls.__module__
        and all(
            sdk_method(cls, name)
            for name in _CODEC_METHODS
            if name != "_codec_inference_autocast"
        )
        and sdk_method(type(codec.quantizer), "decode_codes")
    )


def _sources(hooks: Any, model: Any, path: Path) -> bool:
    codec = model.audio_tokenizer
    cls = type(codec)
    files = (
        (type(model), _SDK),
        (model._decode_codes.__func__.__code__, _LOCK),
        (cls, _CODEC["modeling_moss_audio_tokenizer.py"]),
        (type(codec.config), _CODEC["configuration_moss_audio_tokenizer.py"]),
    )
    return (
        cls.__name__ == "MossAudioTokenizerModel"
        and Path(codec.config._name_or_path).resolve() == path
        and all(
            hooks.content_digest(Path(inspect.getfile(obj))) == pin
            for obj, pin in files
        )
        and _original_methods(model)
    )


class _Handle:
    def __init__(self, hooks: Any, engine: Any, model: Path, codec: Path) -> None:
        self.hooks = hooks
        self.engine = engine
        self.model = model
        self.codec = codec
        self.lock = Lock()
        self.native: Any = None
        self.capture = sys.modules[registry.VIENEU_MODULE].CAPTURE_LOCK

    @property
    def loaded(self) -> bool:
        return self.native is not None

    def get(self) -> Any:
        with self.capture.shared(), self.lock:
            if self.hooks._BACKEND == "cuda" and not supports_device(None, "cuda"):
                raise ValueError("VieNeu requires CUDA device zero")
            if not self.loaded:
                if not qualified(self.hooks, self.model, self.codec):
                    raise ValueError("VieNeu snapshot changed before first use")
                self.native = self.engine.from_pretrained(
                    self.model, codec_dir=self.codec
                )
            return self.native

    def __del__(self) -> None:
        if self.native is not None and self.hooks._BACKEND == "cuda":
            with (
                suppress(Exception),
                self.capture.shared(),
                self.hooks.torch_module().cuda.device(0),
            ):
                self.native.close()


def _option_signature(value: Any) -> tuple[Any, ...]:
    # Python equates 1 and 1.0, but convolutions require integer strides.
    if type(value) is tuple:
        return (tuple, tuple((type(item), item) for item in value))
    return (type(value), value)


def _layer_options(layer: Any) -> tuple[Any, ...]:
    # RoPE periods, context windows, strides and activation settings live
    # outside state_dict(). Capture their immutable values, not the layer.
    return (
        getattr(type(layer), "forward", None),
        tuple(
            (key, _option_signature(value))
            for key, value in vars(layer).items()
            if type(value) in (int, float, str, bool)
            or callable(value)
            or (
                type(value) is tuple
                and all(type(item) in (int, float) for item in value)
            )
        ),
    )


def _settings(model: Any) -> tuple[Any, ...]:
    codec = model.audio_tokenizer
    return (
        model.device,
        model.dtype,
        model._Tnq_to_moss_codes,
        codec.sampling_rate,
        codec.downsample_rate,
        codec.number_channels,
        codec.enable_channel_interleave,
        codec.compute_dtype,
        codec.attention_implementation,
        tuple(getattr(codec, name) for name in _CODEC_METHODS),
        tuple(_layer_options(layer) for _, layer in codec.named_modules()),
        codec.quantizer.decode_codes,
    )


def _idle(codec: Any) -> bool:
    return (
        codec._active_decode_session is None
        and codec._batch_decode_streaming_session is None
        and all(
            getattr(layer, "_streaming_state", None) is None
            for _, layer in codec.named_modules()
        )
    )


def _codes(torch: Any, codes: Any) -> Any:
    if type(codes) is not torch.Tensor or codes.dtype != torch.int64:
        return None
    if codes.device.type != "cpu" or codes.layout != torch.strided:
        return None
    if codes.ndim != 2 or codes.shape[1] != 16 or not 1 <= codes.shape[0] <= 1024:
        return None
    return _indices(codes.numpy())


def _indices(array: Any) -> Any:
    return array if array.min() >= 0 and array.max() < 1024 else None


class _Guard:
    def __init__(self, torch: Any, model: Any, target: str) -> None:
        self.model = model
        self.torch = torch
        self.target = target
        self.codec = model.audio_tokenizer
        self.config = deepcopy(self.codec.config)
        self.settings = _settings(model)
        self.state = FingerprintState(
            torch, self.codec, dtype=torch.float32, include_buffers=True
        )

    def _unchanged(self) -> bool:
        return (
            self.codec is self.model.audio_tokenizer
            and supports_device(self.model.device, self.target)
            and supports_device(self.codec.device, self.target)
            and plain_layer(self.codec)
            and _idle(self.codec)
            and self.config == self.codec.config
            and self.settings == _settings(self.model)
            and self.state.matches(self.torch, self.codec, self.codec.device)
        )

    def prepare(self, hooks: Any, codes: Any) -> Any:
        torch = self.torch
        if (
            torch.jit.is_tracing()
            or torch.compiler.is_compiling()
            or hooks.device_autocast_enabled(torch, self.target)
        ):
            return None
        with suppress(AttributeError, TypeError, ValueError, RuntimeError):
            data = _codes(torch, codes)
            if data is not None and self._unchanged():
                return data
        return None


def _validate_model(torch: Any, model: Any, target: str) -> None:
    if model.dtype != torch.float32 or not supports_device(model.device, target):
        raise ValueError("VieNeu requires a supported FP32 device")
    if not supports_device(model.audio_tokenizer.device, target):
        raise ValueError("MOSS requires the same device as VieNeu")
    if target == "cuda" and model.audio_tokenizer.compute_dtype is not None:
        raise ValueError("MOSS autocast changes CUDA decoder precision")
    if "decode_codes" in vars(model.audio_tokenizer.quantizer):
        raise ValueError("MOSS quantizer override")
    if any(name in vars(model.audio_tokenizer) for name in _CODEC_METHODS):
        raise ValueError("MOSS decoder overrides")


def _attach(
    hooks: Any, engine: Any, model: Any, options: dict[str, Any], record: dict[str, Any]
) -> Any:
    torch = hooks.torch_module()
    target = "cuda" if hooks._BACKEND == "cuda" else "mps"
    backbone = Path(options["checkpoint_path"]).resolve() / "update"
    codec = Path(options["moss_tokenizer_path"]).resolve()
    _validate_model(torch, model, target)
    if not qualified(hooks, backbone, codec) or not _sources(hooks, model, codec):
        raise ValueError("unqualified VieNeu or MOSS snapshot")
    native = _Handle(hooks, engine, backbone, codec)
    with native.capture.shared(), torch.no_grad():
        guard = _Guard(torch, model, target)
    original = model._decode_codes
    record.update(variant="moss_decode", effective_precision="fp32", revision=_REVISION)

    @wraps(original)
    def decode(codes: Any) -> Any:
        with native.capture.shared(), torch.no_grad():
            data = guard.prepare(hooks, codes)
        if data is None or type(model)._decode_codes is not original.__func__:
            return hooks.delegate(
                record,
                bind_class_method(model, "_decode_codes"),
                "unsupported MOSS state or codes",
                codes,
            )
        try:
            handle = native.get()
        except (ImportError, OSError, RuntimeError, TypeError, ValueError) as error:
            return hooks.delegate(record, original, str(error), codes)
        with native.capture.shared(), torch.no_grad():
            return hooks.run_accelerated(record, "MOSS decode", handle.decode, data)

    return native, {"_decode_codes": decode}


def install(hooks: Any, patches: Any, engine: Any) -> bool:
    distribution, tested = registry.FRAMEWORK_PINS["vieneu_tts"]
    if registry.distribution_version(distribution) not in tested:
        return False

    def factory(original: Any) -> Any:
        params = inspect.signature(original)

        @wraps(original)
        def initialize(self: Any, *args: Any, **kwargs: Any) -> None:
            patches.detach(self)
            original(self, *args, **kwargs)
            if type(self) is not getattr(sys.modules[registry.VIENEU_MODULE], _CLASS):
                return
            options = params.bind(self, *args, **kwargs)
            options.apply_defaults()
            values = options.arguments
            if values.get("model_subfolder") != "update":
                return
            if "_decode_codes" not in vars(self):
                patches.load(
                    self, lambda record: _attach(hooks, engine, self, values, record)
                )

        return initialize

    return bool(patches.install((registry.VIENEU_MODULE, _CLASS, "__init__", factory)))
