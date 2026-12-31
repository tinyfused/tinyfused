# SPDX-License-Identifier: MIT
"""KittenML computes everything up to the pitch, energy and harmonics. Route Pico's decoder.

Moving the pitch by 0.001 Hz changes the audio by about the limit of the comparison, and
only the original computes its own pitch to the bit.
"""

from __future__ import annotations

import ctypes
import json
import sys
from collections import OrderedDict
from collections.abc import Callable
from copy import copy
from functools import wraps
from importlib import import_module
from pathlib import Path
from types import FunctionType
from typing import Any

from ._harmonics import harmonics
from ._torch_state import metal_flag, supports_device

_MODULE = "kittenml.kittentts2_tiny.model"
_WEIGHTS = "kitten_tts_2_pico_en.safetensors"
# The backend packer separately pins the acoustic safetensors digest.
FRONTEND_FILES = {
    "config.json": "1600abd72549d49eca909e12778e3562a7999f2aa90686072952f48a427a63b2",
    "vocab.json": "f96ba7baac25095152c28d9d23bca33685cd7411aad802f9fb1c9a3d2b06d046",
    "voices_en.npz": "48496124eef320b70ccf741d871e401889597d5e14e15e6b2116bdc6100f1a0c",
    "g2p/cmu_misaki_us.json": "ae564e1a76df3501058a5ec99d135d016759c9475042fb6c3811374daee1ef04",
    "g2p/g2p_bart_en_us/config.json": "8deb3537fb29c63cd9f20d75515ae06e4c92f1b6db0703a2d45bca95b33a53a4",
    "g2p/g2p_bart_en_us/generation_config.json": "79a11240b01c6d34cab0b122b63a2b2dd5938c4d37d1530e14144d27e8ba6272",
    "g2p/g2p_bart_en_us/model.safetensors": "dc4a02e62d4fcb4bb4097ecf00db89b8e1a12a549a52ab6adfbba220b80a55c5",
}
_REVISION = "a5632deac7d92f6178db814d933eba746a97f2dc"
_HIDDEN = 192
# The engine takes 4096. On CUDA longer utterances are not faster than the original.
_MAX_FRAMES = {"mps": 4096, "cuda": 512}
# The cards that passed the comparison.
_CUDA_CARDS = ("Tesla T4", "NVIDIA A10G", "NVIDIA GeForce RTX 3090")
_CONTAINERS = frozenset({dict, OrderedDict, set, type(None)})
_F32 = ctypes.POINTER(ctypes.c_float)
_I32 = ctypes.POINTER(ctypes.c_int32)


def _decode(
    engine: Any,
    torch: Any,
    generator: Any,
    text: Any,
    pitch: Any,
    energy: Any,
    style: Any,
) -> Any:
    """Stand in for the original's ``Decoder.forward``, with the waveform on the CPU."""
    import numpy as np

    frames = text.shape[-1]
    parts = [text.transpose(1, 2), pitch, energy, style]
    parts.append(harmonics(torch, generator, pitch))
    sizes = [part.numel() for part in parts]
    rows = 120 * frames + 1
    if sizes != [frames * _HIDDEN, 2 * frames, 2 * frames, 128, rows * 22]:
        raise ValueError(f"Unexpected KittenTTS decoder inputs {sizes}")
    # One array for all inputs. The engine copies it on the CUDA device, and on Metal
    # one transfer brings it to the host.
    inputs = torch.cat([part.reshape(-1) for part in parts])
    if inputs.is_cuda:
        torch.cuda.current_stream(inputs.device).synchronize()
    else:
        inputs = inputs.cpu()
    starts = np.cumsum([0, *sizes[:-1]]) * ctypes.sizeof(ctypes.c_float)
    first = inputs.data_ptr()
    pointers = [ctypes.cast(int(first + start), _F32) for start in starts]
    audio = _F32()
    length = ctypes.c_int32()
    lib = engine._lib
    with engine._call_lock:
        status = lib.tf_kitten_tts_decode(
            engine._handle,
            *pointers[:3],
            frames,
            pointers[3],
            1,
            ctypes.byref(audio),
            ctypes.byref(length),
            pointers[4],
        )
        if status:
            raise RuntimeError(lib.tf_kitten_tts_last_error().decode(errors="replace"))
        if not audio or length.value != 600 * frames:
            raise RuntimeError("Invalid KittenTTS waveform length")
        wave = np.ctypeslib.as_array(audio, shape=(length.value,)).copy()
    return torch.from_numpy(wave)


class _Network:
    """The original's modules with another decoder, for its own inference code."""

    def __init__(self, net: Any, decoder: Callable[..., Any]) -> None:
        self._net = net
        self.decoder = decoder

    def __getattr__(self, name: str) -> Any:
        return getattr(self._net, name)


def _local_pico(model: Any) -> bool:
    return bool(
        model.runtime == "torch"
        and model.weights == "fp32"
        and model.config.get("family") == "pico"
        and model.config["languages"]["en"].get("weights_file") == _WEIGHTS
        and model.local_dir is not None
    )


def _sdk_loaders(cls: Any) -> bool:
    # functools.wraps copies __module__ and __name__ even when a foreign
    # loader redirects the SDK to different weights before activation.
    source = import_module(_MODULE).__file__
    for name in ("_torch_model", "_fetch"):
        code = getattr(vars(cls).get(name), "__code__", None)
        if code is None or code.co_filename != source or code.co_name != name:
            return False
    return True


def _no_tf32(torch: Any, device: Any) -> bool:
    """Whether the original computes in FP32. The engine always does.

    The flags are read, never changed. PyTorch uses TF32 only where a flag reads "tf32",
    so "none", which ``allow_tf32 = False`` leaves, is IEEE too. Its default allows TF32
    for convolutions and RNNs. That has no effect on cards before compute capability 8.0.
    """
    fp32 = {"ieee", "none"}
    try:
        matmul = torch.backends.cuda.matmul
        cudnn = torch.backends.cudnn
        absent = torch.cuda.get_device_capability(device)[0] < 8
        if not hasattr(cudnn, "conv"):
            return not matmul.allow_tf32 and (absent or not cudnn.allow_tf32)
        others = {cudnn.conv.fp32_precision, cudnn.rnn.fp32_precision}
        allowed = fp32 | {"tf32"} if absent else fp32
        return matmul.fp32_precision in fp32 and others <= allowed
    except (AttributeError, RuntimeError):
        return False


def other_policy(torch: Any, device: Any, target: str) -> str | None:
    """Why the original computes with other rounding than the engine, if it does."""
    if torch.get_default_dtype() != torch.float32 or torch.is_autocast_enabled(target):
        return "expected FP32 without autocast"
    if target == "cuda" and not _no_tf32(torch, device):
        return (
            "TF32 is on; set torch.backends.cudnn.allow_tf32 and "
            "torch.backends.cuda.matmul.allow_tf32 to False and create a new model"
        )
    return None


def _other_card(torch: Any, device: Any, target: str) -> str | None:
    if target == "cuda" and torch.cuda.get_device_name(device) not in _CUDA_CARDS:
        return "this card has not passed the comparison with the original"
    return None


def _candidate(model: Any, lang: str, target: str) -> bool:
    return bool(
        lang == "en"
        and type(model) is import_module(_MODULE).KittenTTS2Tiny
        and _sdk_loaders(type(model))
        and _local_pico(model)
        and model.device is not None
        and supports_device(model.device, target)
        and "_torch_model" not in vars(model)
        and "_fetch" not in vars(model)
    )


def _attributes(layer: Any) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Sort a layer's own attributes: plain settings, tensors, and whether one is code.

    The engine has the settings built in, such as the noise level, and the tensors, such
    as a window. The first test only saves time, a decoder has thousands of attributes.
    """
    settings, tensors, code = {}, {}, False
    for name, value in vars(layer).items():
        if type(value) in _CONTAINERS:
            continue
        if isinstance(value, (bool, int, float, str, tuple)):
            settings[name] = value
        elif hasattr(value, "detach"):
            tensors[name] = value
        elif callable(value):
            code = True
    # A model can be loaded before eval(). The mode counts at each call.
    settings.pop("training", None)
    return settings, tensors, code


class _Layers:
    """What the layers of a decoder are now, read in one pass."""

    def __init__(self, model: Any) -> None:
        self.setup: list[tuple[Any, ...]] = []
        self.loose: dict[str, Any] = {}
        self.modified: set[int] = set()
        for name, layer in model.named_modules():
            settings, tensors, code = _attributes(layer)
            hooks = layer._forward_pre_hooks
            self.setup.append(
                (name, id(layer), type(layer), tuple(hooks.items()), settings)
            )
            # weight_norm's hooks compute their weights again before each call.
            normed = {getattr(hook, "name", None) for hook in hooks.values()}
            for key in tensors.keys() - normed:
                self.loose[f"{name}.{key}"] = tensors[key]
            if layer.training or layer._forward_hooks or code:
                self.modified.add(id(layer))


def _methods(model: Any) -> list[tuple[type, str, Any]]:
    """Every method of the layers' classes and their bases. The engine replaces them."""
    layers = dict.fromkeys(type(layer) for _, layer in model.named_modules())
    classes = dict.fromkeys(base for cls in layers for base in cls.__mro__)
    return [
        (cls, name, member)
        for cls in classes
        for name, member in list(vars(cls).items())
        if callable(member) or isinstance(member, (classmethod, staticmethod, property))
    ]


def _from_its_file(cls: type, member: Any) -> bool:
    if not isinstance(member, FunctionType) or cls.__module__.startswith("torch."):
        return True
    source = getattr(sys.modules.get(cls.__module__), "__file__", None)
    return member.__code__.co_filename == source and member.__qualname__.startswith(
        cls.__qualname__ + "."
    )


def _tensors(model: Any) -> dict[str, Any]:
    return dict([*model.named_parameters(), *model.named_buffers()])


def _kinds(tensors: dict[str, Any]) -> list[tuple[Any, ...]]:
    return [(name, t.shape, t.dtype, t.device) for name, t in tensors.items()]


def _values(tensors: dict[str, Any]) -> list[Any]:
    return [t.detach().reshape(-1) for t in tensors.values()]


def _same_values(torch: Any, live: list[Any], saved: Any) -> bool:
    """Compare with one joined copy. Tensor by tensor would await the GPU each time."""
    flag = metal_flag(live, saved)
    if flag is not None:
        return not flag.item()
    return bool(torch.equal(torch.cat(live), saved))


class DecoderState:
    """The layers and weights of an original's decoder, as its engine has them."""

    def __init__(self, torch: Any, decoder: Any) -> None:
        tensors = _tensors(decoder)
        layers = _Layers(decoder)
        self.layers = layers.setup
        self.methods = _methods(decoder)
        # A method that was replaced before the model was made is not the original's.
        self.shipped = all(_from_its_file(cls, fn) for cls, _, fn in self.methods)
        self.loose = {name: value.clone() for name, value in layers.loose.items()}
        self.kinds = _kinds(tensors)
        self.values = torch.cat(_values(tensors))

    def to(self, device: Any) -> None:
        """Follow a model that its owner moved to another device."""
        self.kinds = [(*kind[:-1], device) for kind in self.kinds]
        self.values = self.values.to(device)

    def _same_loose(self, torch: Any, live: dict[str, Any]) -> bool:
        return (
            live.keys() == self.loose.keys()
            and _kinds(live) == _kinds({name: self.loose[name] for name in live})
            and all(
                torch.equal(value, self.loose[name]) for name, value in live.items()
            )
        )

    def _same_code(self, torch: Any, decoder: Any, layers: list[Any]) -> bool:
        now = _Layers(decoder)
        return (
            self.shipped
            and now.setup == self.layers
            and now.modified.isdisjoint(map(id, layers))
            and _methods(decoder) == self.methods
            and self._same_loose(torch, now.loose)
        )

    def matches(self, torch: Any, decoder: Any, layers: list[Any]) -> bool:
        """Compare with the live decoder. `layers` are those that must run unchanged."""
        if not self._same_code(torch, decoder, layers):
            return False
        tensors = _tensors(decoder)
        return _kinds(tensors) == self.kinds and _same_values(
            torch, _values(tensors), self.values
        )


def settle_weights(decoder: Any) -> None:
    """Leave plain weights in the layers, as the original's call does.

    ``weight_norm`` starts with results that need gradients. A model that still has them
    cannot be copied or pickled.
    """
    for layer in decoder.modules():
        for hook in layer._forward_pre_hooks.values():
            name = getattr(hook, "name", None)
            if name and getattr(layer, name).requires_grad:
                hook(layer, None)


def no_global_hooks(torch: Any) -> bool:
    module = torch.nn.modules.module
    return not (module._global_forward_hooks or module._global_forward_pre_hooks)


class _Checkpoint:
    def __init__(
        self, hooks: Any, model: Any, stock: Any, load: Callable[..., Any]
    ) -> None:
        directory = Path(model.local_dir)
        for name, digest in FRONTEND_FILES.items():
            if hooks.content_digest(directory / name) != digest:
                raise ValueError(f"Unrecognized KittenTTS Pico file {name}")
        for name, loaded in (
            ("config.json", model.config),
            ("vocab.json", model.vocab),
        ):
            if json.loads((directory / name).read_bytes()) != loaded:
                raise ValueError(f"Changed KittenTTS {name}")
        # Never bless parameters already exposed to the caller. The packer
        # validates the local safetensors digest against the approved release.
        self.stock = stock
        self.stock_call = type(stock).__call__
        self.device = self.stock.device
        self.decoder = DecoderState(hooks.torch_module(), self.stock.net.decoder)
        self.engine = load(directory)
        native = self.engine._lib.tf_kitten_tts_decode
        native.argtypes = [
            ctypes.c_void_p,
            *[_F32] * 3,
            ctypes.c_int32,
            _F32,
            ctypes.c_int32,
            ctypes.POINTER(_F32),
            _I32,
            _F32,
        ]
        native.restype = ctypes.c_int

    def matches(self, torch: Any, model: Any) -> bool:
        return bool(
            type(self.stock).__call__ is self.stock_call
            and model._torch.get(_WEIGHTS) is self.stock
            and self.stock.device == self.device
            and no_global_hooks(torch)
        )

    def has_decoder(self, torch: Any) -> bool:
        """Whether the decoder is still the one the engine has. Takes milliseconds."""
        decoder = self.stock.net.decoder
        return self.decoder.matches(torch, decoder, list(decoder.modules()))


def _attach(patches: Any, hooks: Any, model: Any, load: Callable[..., Any]) -> Any:
    if _WEIGHTS in model._torch:
        return None
    # Keep SDK exceptions outside ModelPatches.load. In particular a stock
    # constructor failure must never be retried after consuming torch RNG.
    stock = model._torch_model("en")

    def setup(record: dict[str, Any]) -> Any:
        checkpoint = _Checkpoint(hooks, model, stock, load)
        record.update(
            revision=_REVISION, device=str(checkpoint.device), precision="fp32"
        )
        return checkpoint, {}

    return patches.load(model, setup)


def _decoder(hooks: Any, record: Any, checkpoint: Any, torch: Any, limit: int) -> Any:
    def run(text: Any, *features: Any) -> Any:
        reason = None
        if text.shape[-1] > limit:
            reason = f"expected at most {limit} frames"
        elif not checkpoint.has_decoder(torch):
            reason = "changed KittenTTS decoder"
        if reason:
            decoder = checkpoint.stock.net.decoder
            return hooks.delegate(record, decoder, reason, text, *features)
        settle_weights(checkpoint.stock.net.decoder)
        return hooks.run_accelerated(
            record,
            "kitten_tts.decode",
            _decode,
            checkpoint.engine,
            torch,
            checkpoint.stock.net.decoder.generator,
            text,
            *features,
        )

    return run


def install(patches: Any, hooks: Any, load: Callable[..., Any], target: str) -> bool:
    """Attach the SDK route without importing torch or opening a checkpoint."""

    def wrap(original: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(original)
        def run(
            self: Any, lang: str, tokens: list[int], style: Any, speed: float
        ) -> Any:
            state = patches.state(self)

            def stock(reason: str) -> Any:
                return hooks.delegate(
                    state.record if state else None,
                    original,
                    reason,
                    self,
                    lang,
                    tokens,
                    style,
                    speed,
                )

            if not _candidate(self, lang, target):
                return stock("expected local Pico EN torch FP32 on device zero")
            torch = hooks.torch_module()
            place = torch, self.device, target
            if reason := _other_card(*place) or other_policy(*place):
                return stock(reason)
            if state is None:
                state = _attach(patches, hooks, self, load)
            if state is None or not state.native.matches(torch, self):
                return stock("unavailable or changed KittenTTS graph")
            checkpoint = state.native
            model = copy(checkpoint.stock)
            model.net = _Network(
                model.net,
                _decoder(hooks, state.record, checkpoint, torch, _MAX_FRAMES[target]),
            )
            return model(tokens, style, speed)

        return run

    return bool(patches.install((_MODULE, "KittenTTS2Tiny", "_run", wrap)))
