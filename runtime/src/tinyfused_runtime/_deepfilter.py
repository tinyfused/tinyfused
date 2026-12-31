# SPDX-License-Identifier: MIT OR Apache-2.0
"""Shared routing for DeepFilterNet3 0.5.6. Audio stays on the host."""

from __future__ import annotations

import hashlib
import importlib
import inspect
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from threading import Lock
from typing import Any

from . import _audio

_CONFIG = "415eb925d44990d938fb739f514aa3662c1ec0ea836cff044fa1291b82cb4290"
_STATE = "855634f6a27c4a9df60718a923d26ca0d76013211df89b689d7b23e38afd9ff7"


def _signature(model: Any, device: Any) -> str:
    """Check actual values, including writes through a detached tensor alias."""
    digest = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        if tensor.device != device or str(tensor.dtype) not in (
            "torch.float32",
            "torch.int64",
        ):
            return ""
        data = tensor.detach().cpu().contiguous().numpy()
        digest.update(key.encode())
        digest.update(str(tuple(data.shape)).encode())
        digest.update(data.tobytes())
    return digest.hexdigest()


def _layers(model: Any) -> tuple[int, ...]:
    return tuple(id(layer) for layer in model.modules())


def _plain(torch: Any, model: Any) -> bool:
    hooks = torch.nn.modules.module
    if hooks._global_forward_hooks or hooks._global_forward_pre_hooks:
        return False
    return all(
        "forward" not in vars(layer)
        and not layer._forward_hooks
        and not layer._forward_pre_hooks
        # The packer folds BatchNorm into the convolution with this epsilon.
        and (not hasattr(layer, "running_var") or layer.eps == 1e-5)
        for layer in model.modules()
    )


def _known_config(config: Path) -> bool:
    try:
        contents = config.read_bytes()
    except OSError:
        return False
    return hashlib.sha256(contents).hexdigest() == _CONFIG


class Checkpoint:
    """Only reuse a pack for the released full-filter checkpoint and SDK settings."""

    def __init__(self, model: Any, config: Path) -> None:
        if not _known_config(config):
            raise ValueError("unrecognized DeepFilterNet3 config")
        self.layers = _layers(model)
        self.device = next(model.parameters()).device
        self.config = config

    def matches(self, torch: Any, model: Any, sdk: Any) -> bool:
        """Check model identity, filter mode and global SDK normalization."""
        if self.layers != _layers(model) or not _plain(torch, model):
            return False
        if not model.run_erb or model.lsnr_droput or model.nb_df != 96:
            return False
        if sdk.get_norm_alpha(False) != 0.99:
            return False
        if not _known_config(self.config):
            return False
        return _signature(model, self.device) == _STATE


class _Filter:
    def __init__(self, model: Any, state: Any, config: Path) -> None:
        self.state = state
        self.checkpoint = Checkpoint(model, config)
        self.config = config
        self.lock = Lock()
        self.engine: Any = None

    def get(
        self, hooks: Any, load: Callable[..., Any], model: Any, record: dict[str, Any]
    ) -> Any:
        with self.lock:
            if record["active"] and self.engine is None:
                try:
                    self.engine = load(model, self.config)
                except Exception as exc:  # noqa: BLE001 - construction may fail before native work
                    record["active"] = False
                    hooks.warn_load_fallback("deepfilternet3", exc)
            return self.engine


def _configuration(sdk: Any, options: Any) -> Path:
    base = (
        options.get("model_base_dir")
        or options.get("default_model")
        or sdk.DEFAULT_MODEL
    )
    return Path(sdk.get_model_basedir(base)) / "config.ini"


def _full_filter(model: Any, options: Any, epoch: list[Any]) -> bool:
    return (
        type(model).__module__ == "df.deepfilternet3"
        and not options.get("post_filter")
        and not options.get("mask_only")
        and options.get("epoch", "best") not in (None, "none")
        and (not epoch or bool(epoch[0]))
    )


def _input_supported(hooks: Any, torch: Any, audio: Any) -> bool:
    return (
        isinstance(audio, torch.Tensor)
        and audio.device.type == "cpu"
        and audio.dtype == torch.float32
        and audio.layout == torch.strided
        and not audio.requires_grad
        and audio.ndim == 2
        and all(audio.shape)
        and not hooks.autocast_enabled(torch, audio)
    )


def _options_supported(options: Any, model: Any) -> bool:
    return (
        options.get("pad", True) is True
        and options.get("atten_lim_db") in (None, 0)
        and not options.keys() - {"model", "df_state", "audio", "pad", "atten_lim_db"}
        and getattr(model, "run_df", True) is True
        and not getattr(model, "post_filter", False)
    )


def _same_device(actual: Any, requested: Any) -> bool:
    return actual.type == requested.type and (
        requested.index is None or actual.index == requested.index
    )


class _Route:
    def __init__(
        self, patches: Any, hooks: Any, load: Callable[..., Any], target: str
    ) -> None:
        self.patches = patches
        self.hooks = hooks
        self.load = load
        self.target = target

    @property
    def sdk(self) -> Any:
        # The package also exports a function named enhance.
        return importlib.import_module("df.enhance")

    def initialize(self, original: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(original)
        def init(*args: Any, **kwargs: Any) -> Any:
            result = original(*args, **kwargs)
            model, state, _, *epoch = result

            def setup(record: dict[str, Any]) -> Any:
                options = inspect.signature(original).bind(*args, **kwargs).arguments
                if not _full_filter(model, options, epoch) or not _options_supported(
                    {}, model
                ):
                    raise ValueError("expected full DeepFilterNet3")
                return _Filter(model, state, _configuration(self.sdk, options)), {}

            self.patches.load(model, setup)
            return result

        return init

    def placement(self, torch: Any, model: Any, device: Any, audio: Any) -> bool:
        parameter = next(model.parameters(), None)
        target = torch.device(device)
        if parameter is None:
            return False
        if target.type == "cpu":
            return bool(parameter.device == audio.device) and _audio.supports_device(
                torch, self.target, parameter.device
            )
        if target.type != self.target or not _same_device(parameter.device, target):
            return False
        if (
            target.type == "cuda"
            and parameter.device.index != torch.cuda.current_device()
        ):
            return False
        return not self.hooks.autocast_enabled(torch, parameter)

    def _open(self, model: Any, config: Path) -> Any:
        device = next(model.parameters()).device
        index = device.index if device.type == "cuda" else 0
        return _audio.load(
            self.hooks.torch_module(),
            self.target,
            self.load,
            model,
            config,
            index=index,
        )

    def enhance(self, original: Callable[..., Any]) -> Callable[..., Any]:
        signature = inspect.signature(original)

        @wraps(original)
        def call(*args: Any, **kwargs: Any) -> Any:
            options = _audio.bind(signature, args, kwargs)
            if (
                options is None
                or (state := self.patches.state(options["model"])) is None
            ):
                return original(*args, **kwargs)
            model, audio = options["model"], options["audio"]

            def delegate(reason: str) -> Any:
                return self.hooks.delegate(
                    state.record, original, reason, *args, **kwargs
                )

            if options["df_state"] is not state.native.state or not _options_supported(
                options, model
            ):
                return delegate("filter state or enhance options")
            torch = self.hooks.torch_module()
            if not _input_supported(self.hooks, torch, audio):
                return delegate("audio tensor")
            device = self.sdk.get_device()
            if not self.placement(torch, model, device, audio):
                return delegate("device")
            if not state.native.checkpoint.matches(torch, model, self.sdk):
                return delegate("changed DeepFilterNet3 model or configuration")
            native = state.native.get(self.hooks, self._open, model, state.record)
            if native is None:
                return delegate("native load failed")
            return self.execute(torch, state.record, native, model, device, audio)

        return call

    def execute(
        self,
        torch: Any,
        record: dict[str, Any],
        native: Any,
        model: Any,
        device: Any,
        audio: Any,
    ) -> Any:
        with torch.no_grad():
            model.eval()
            if hasattr(model, "reset_h0"):
                model.reset_h0(batch_size=audio.shape[0], device=device)
            return self.hooks.run_accelerated(
                record, "deepfilternet3.enhance", self.infer, native, audio
            )

    def infer(self, native: Any, audio: Any) -> Any:
        import numpy as np

        pcm = np.asarray(self.hooks.as_array(audio))
        result = np.stack([native.enhance(channel) for channel in pcm])
        return self.hooks.tensor_like(result, audio)


def install(patches: Any, hooks: Any, load: Callable[..., Any], target: str) -> bool:
    """Attach the backend loader to both SDK exports as one transaction."""
    route = _Route(patches, hooks, load, target)
    return bool(
        patches.install(
            ("df.enhance", "", "init_df", route.initialize),
            ("df.enhance", "", "enhance", route.enhance),
            required=True,
        )
    )
