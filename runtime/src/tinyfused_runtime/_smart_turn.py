# SPDX-License-Identifier: MIT
"""Pipecat keeps preprocessing, segmentation, the decision threshold and callbacks."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from tinyfused_runtime._native_hooks import SMART_TURN_V2, distribution_version

_WINDOW = 16 * 16000
_CONFIG = "31aa20aebdee3f961077a9482f909efce4d46199aabd848def1c4d9456e2c716"
_WEIGHTS = "0c4429a3f55d42d055e08903eb961f6ec4021c9e35d489007f3dc4981b6b028b"


def _waveform(values: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """Preserve the normalized samples and accept only prefix masks."""
    length = int(np.count_nonzero(mask))
    if length < 400 or not np.all(mask[:length] == 1) or not np.isfinite(values).all():
        return None
    data = np.empty(_WINDOW + 1, dtype=np.float32)
    data[:-1] = values
    data[-1] = length
    return data


def _predict(native: Any, torch: Any, data: np.ndarray, device: Any) -> dict[str, Any]:
    score = native.forward(data)
    if not np.isfinite(score).all():
        raise ValueError("NaN values detected in logits")
    return {"logits": torch.as_tensor(score.reshape(1, 1), device=device)}


def _ieee(operation: Any) -> bool:
    # Read the effective per-operation setting on modern PyTorch. Older
    # releases expose only the allow_tf32 flag.
    precision = getattr(operation, "fp32_precision", None)
    if precision is None:
        return not bool(operation.allow_tf32)
    return bool(precision == "ieee")


def _cuda_fp32(torch: Any, device: Any) -> bool:
    """Require matching math for the prefix graph on devices that support TF32."""
    if torch.cuda.get_device_capability(device)[0] < 8:
        return True
    try:
        cudnn = torch.backends.cudnn
        return _ieee(torch.backends.cuda.matmul) and _ieee(
            getattr(cudnn, "conv", cudnn)
        )
    except (AttributeError, RuntimeError):
        return False


def _standard_graph(torch: Any, model: Any) -> bool:
    # Top-level hooks still run around the patched forward. Any hook on a
    # submodule, including a global one, needs the upstream implementation.
    hooks = torch.nn.modules.module
    if hooks._global_forward_hooks or hooks._global_forward_pre_hooks:
        return False
    return all(
        not name or not _customized(layer) for name, layer in model.named_modules()
    )


def _customized(layer: Any) -> bool:
    return bool(
        layer.training
        or layer._forward_hooks
        or layer._forward_pre_hooks
        or {"forward", "_call_impl", "_conv_forward"} & vars(layer).keys()
    )


class _LiveEndpoint:
    """Compare the live model against the original before running packed weights."""

    def __init__(self, torch: Any, model: Any) -> None:
        self.layout = [(name, tuple(p.shape)) for name, p in model.named_parameters()]
        self.layers = [(name, id(layer)) for name, layer in model.named_modules()]
        self.reference = self._flatten(torch, model, model.device)
        if self.reference is None:
            raise ValueError("unexpected Smart Turn parameters")

    def _flatten(self, torch: Any, model: Any, device: Any) -> Any:
        values: list[Any] = []
        for name, p in model.named_parameters():
            if (
                type(p) is not torch.nn.Parameter
                or p.device != device
                or p.dtype != torch.float32
            ):
                return None
            if (
                len(values) >= len(self.layout)
                or (name, tuple(p.shape)) != self.layout[len(values)]
            ):
                return None
            values.append(p.detach().flatten())
        if not values or len(values) != len(self.layout):
            return None
        return torch.cat(values)

    def matches(self, torch: Any, model: Any, device: Any) -> bool:
        if not _standard_graph(torch, model):
            return False
        if self.layers != [(name, id(layer)) for name, layer in model.named_modules()]:
            return False
        current = self._flatten(torch, model, device)
        if current is None:
            return False
        self.reference = self.reference.to(device)
        return bool(torch.equal(current, self.reference))


class SmartTurnHook:
    """Route the verified v2 checkpoint through a suite-owned plan."""

    def __init__(
        self, hooks: Any, pack: Callable[..., Any], detector: Callable[..., Any]
    ) -> None:
        self.hooks = hooks
        self.pack = pack
        self.detector = detector
        self.patches = hooks.ModelPatches("turn_detect")
        self.cuda = hooks._BACKEND == "cuda"

    def accepts_device(self, device: Any) -> bool:
        if self.cuda:
            return bool(device.type == "cuda" and device.index == 0)
        return bool(device.type == "mps")

    def accepts_length(self, samples: int) -> bool:
        # The CUDA prefix kernels cover through 448 queries. Longer calls
        # stay in Pipecat, where the full attention path is faster on T4.
        return not self.cuda or samples <= 448 * 320

    def _open(self, directory: Path) -> Any:
        if (directory / "model.safetensors.index.json").exists():
            raise ValueError("Smart Turn v2 requires the single-file checkpoint")
        if self.hooks.content_digest(directory / "config.json") != _CONFIG:
            raise ValueError("unsupported Smart Turn v2 configuration")
        if self.hooks.content_digest(directory / "model.safetensors") != _WEIGHTS:
            raise ValueError("unsupported Smart Turn v2 weights")

        # The native handle retains the weights. Release its temporary pathname immediately.
        with TemporaryDirectory(prefix="smart-turn-") as work:
            path = self.pack(
                directory, Path(work) / "endpoint.tfw", variant="smart-turn-v2"
            )
            native = self.detector(path, precision="f32")
            if not native.smart_turn_active:
                native.close()
                raise ValueError("unsupported Smart Turn v2 plan layout")
            return native

    def _matching_mask(self, torch: Any, mask: Any, values: Any) -> bool:
        return (
            self.hooks.strided_tensor(torch, mask)
            and mask.device == values.device
            and mask.shape == values.shape
            and mask.dtype in (torch.int32, torch.int64, torch.bool)
        )

    def _inference_precision(self, torch: Any, model: Any, values: Any) -> bool:
        if self.hooks.inference_dtype(torch, model, values) != torch.float32:
            return False
        if not self.accepts_device(values.device):
            return False
        return not self.cuda or _cuda_fp32(torch, values.device)

    def _inputs(
        self, torch: Any, model: Any, values: Any, mask: Any
    ) -> np.ndarray | None:
        if torch.get_default_dtype() != torch.float32:
            return None
        if not self._inference_precision(torch, model, values):
            return None
        if values.device != self.hooks.model_device(model):
            return None
        if values.shape != (1, _WINDOW) or not self._matching_mask(torch, mask, values):
            return None
        data = _waveform(
            values.detach().cpu().numpy()[0], mask.detach().cpu().numpy()[0]
        )
        if data is not None and self.accepts_length(int(data[-1])):
            return data
        return None

    def _setup(
        self,
        model: Any,
        ref: Any,
        args: tuple[Any, ...],
        options: dict[str, Any],
        record: dict[str, Any],
    ) -> Any:
        self.hooks.load_options(
            args, options, "local_files_only", "cache_dir", "revision", "token"
        )
        if distribution_version("transformers") != "4.57.6":
            raise ValueError("Smart Turn v2 requires Transformers 4.57.6")
        torch = self.hooks.torch_module()
        if self.hooks.model_dtype(model) != torch.float32:
            raise ValueError("expected FP32 endpoint model")
        directory = self.hooks.snapshot_path(ref, model, options)
        live = _LiveEndpoint(torch, model)
        native = self._open(directory)
        original = model.forward
        record.update(precision="fp32", variant="smart-turn-v2")

        @wraps(original)
        def forward(
            input_values: Any, attention_mask: Any = None, labels: Any = None
        ) -> Any:
            data = (
                None
                if labels is not None
                else self._inputs(torch, model, input_values, attention_mask)
            )
            if data is None or not live.matches(torch, model, input_values.device):
                return self.hooks.delegate(
                    record,
                    original,
                    "unsupported Smart Turn v2 input or device",
                    input_values,
                    attention_mask,
                    labels,
                )
            return self.hooks.run_accelerated(
                record,
                "Smart Turn v2 forward",
                _predict,
                native,
                torch,
                data,
                input_values.device,
            )

        return native, {"forward": forward}

    def install(self) -> bool:
        return bool(
            self.patches.install(
                (
                    SMART_TURN_V2,
                    "_Wav2Vec2ForEndpointing",
                    "from_pretrained",
                    self.patches.loader(self._setup),
                )
            )
        )

    def uninstall(self) -> None:
        self.patches.uninstall()
