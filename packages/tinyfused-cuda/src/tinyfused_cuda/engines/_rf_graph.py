# SPDX-License-Identifier: Apache-2.0
"""Keep Transformers' full detection result and replace only its vision encoder."""

from __future__ import annotations

import sys
from collections.abc import Callable
from copy import deepcopy
from functools import partial, wraps
from inspect import getattr_static
from threading import RLock
from typing import Any

from tinyfused_runtime._cuda_graph import CapturedForward
from tinyfused_runtime._cuda_kernel import COMPARED, capable_card
from tinyfused_runtime._generation_methods import bind_class_method, sdk_method
from tinyfused_runtime._native_hooks import RF_MODEL_MODULE, distribution_version
from tinyfused_runtime._torch_state import FloatingState, plain_layer, supports_device

_CONFIG = "bee6f42c3ab26f9c11064a72080d87c6298d7b7fa0b49c0403ddb4db22020071"
_WEIGHTS = "497b1dbcc8f9d115b806fb82d140d7e22e5b5c3fba45abefef39dd4f99c1f737"
_PACKAGES = {
    "transformers": "5.27.0",
    "torch": "2.14.1+cu126",
    "cuda-bindings": "12.9.7",
    "triton": "3.8.0",
}


def _original(model: Any, ref: Any) -> bool:
    module = sys.modules.get(RF_MODEL_MODULE)
    return module is not None and type(model) is vars(module).get(
        "RfDetrForObjectDetection"
    )


def _package_refusal() -> str | None:
    for package, needed in _PACKAGES.items():
        found = distribution_version(package)
        if found != needed:
            return f"needs {package} {needed}, found {found or 'none'}"
    return None


def _refusal(model: Any) -> str | None:
    """Say why a detector of the SDK keeps its original encoder."""
    if reason := _package_refusal():
        return reason
    if not sdk_method(type(model), "forward"):
        return "customized RF-DETR forward method"
    size = model.config.backbone_config.image_size
    if size != 384:
        return f"needs the Nano model with image size 384, found {size}"
    encoder = model.model.backbone
    if not (plain_layer(encoder) and sdk_method(type(encoder), "forward")):
        return "customized RF-DETR encoder"
    if not supports_device(None, "cuda"):
        return "needs CUDA device 0 as the current device"
    return None


def _call_refusal(torch: Any, args: tuple[Any, ...]) -> str:
    device = getattr(args[0], "device", None) if args else None
    if getattr(device, "type", None) == "cuda":
        if not capable_card("rf_detr", torch.cuda, device, *COMPARED):
            return "RF-DETR needs a GPU with compute capability 7.5 or later"
    return "RF-DETR input or encoder state"


def _pixels(torch: Any, pixels: Any, target: str) -> bool:
    return (
        type(pixels) is torch.Tensor
        and pixels.shape == (1, 3, 384, 384)
        and pixels.dtype == torch.float32
        and pixels.layout == torch.strided
        and supports_device(pixels.device, target)
    )


def _mask(torch: Any, mask: Any, device: Any) -> bool:
    return (
        type(mask) is torch.Tensor
        and mask.shape == (1, 384, 384)
        and mask.device == device
        and mask.dtype in (torch.int64, torch.bool)
        and mask.layout == torch.strided
    )


def _inputs(torch: Any, pixels: Any, mask: Any, target: str) -> bool:
    return (
        _pixels(torch, pixels, target)
        and _mask(torch, mask, pixels.device)
        and not torch.is_grad_enabled()
        and not torch.jit.is_tracing()
        and not torch.compiler.is_compiling()
        and not torch.is_autocast_enabled(target)
    )


def _internal_collector(hook: Any) -> bool:
    # Transformers 5.27 installs output collectors on the encoder layers.
    # Their only consumer is the feature projector covered by our graph.
    module = sys.modules.get("transformers.utils.output_capturing")
    factory = getattr(module, "install_output_capuring_hook", None)
    code = getattr(factory, "__code__", None)
    return bool(
        code is not None
        and getattr(hook, "__globals__", None) is vars(module)
        and any(
            nested is getattr(hook, "__code__", None)
            and getattr(nested, "co_name", None) == "output_capturing_hook"
            for nested in code.co_consts
        )
    )


def _settings(encoder: Any) -> tuple[Any, ...]:
    return tuple(
        (
            type(m).forward,
            m.extra_repr(),
            getattr(m, "eps", None),
            getattr(m, "data_format", None),
            getattr(m, "global_attention", None),
            getattr(m, "num_windows", None),
            getattr(m, "scaling", None),
            getattr(m, "head_dim", None),
            getattr(m, "window_partition_after_attention", None),
            getattr(m, "window_unpartition_before_attention", None),
            getattr(m, "window_unpartition", None),
        )
        for m in encoder.modules()
    )


def _qualified(torch: Any, pixels: Any) -> bool:
    return bool(
        pixels.is_contiguous()
        and capable_card("rf_detr", torch.cuda, pixels.device, *COMPARED)
        and not torch.cuda.is_current_stream_capturing()
        and torch.backends.cuda.matmul.fp32_precision == "none"
        and torch.backends.cudnn.conv.fp32_precision == "tf32"
        and torch.backends.cudnn.enabled
        and not torch.backends.cudnn.deterministic
        and not torch.backends.cudnn.benchmark
        and not torch.are_deterministic_algorithms_enabled()
    )


def _block(layer: Any, x: Any) -> Any:
    from ._rf_residual import add_scaled

    tokens = (
        layer.window_unpartition_before_attention(x) if layer.global_attention else x
    )
    attention = layer.attention(layer.norm1(tokens), attention_mask=None)[0]
    if layer.global_attention:
        attention = layer.window_partition_after_attention(tokens.shape, attention)
    y = add_scaled(x, attention.contiguous(), layer.layer_scale1.lambda1)
    return add_scaled(y, layer.mlp(layer.norm2(y)), layer.layer_scale2.lambda1)


def _vision(encoder: Any, pixels: Any) -> Any:
    """Keep SDK convolutions, attention and GEMM widths before the top-k boundary."""
    vision = encoder.backbone
    hidden = vision.embeddings(pixels).contiguous()
    maps = []
    for index, layer in enumerate(vision.encoder.layer, 1):
        hidden = _block(layer, hidden)
        if index in vision.config.out_indices:
            feature = vision.layernorm(hidden)[:, 1:]
            feature = vision.window_unpartition(feature, 384, 384)
            maps.append(feature.reshape(1, 24, 24, -1).permute(0, 3, 1, 2).contiguous())
    return encoder.projector(tuple(maps))


class Encoder:
    """Retain exactly one captured forward per attached model."""

    def __init__(self, encoder: Any) -> None:
        self.encoder = encoder
        self.graph: CapturedForward | None = None
        self.lock = RLock()

    def close(self) -> None:
        with self.lock:
            self.graph = None

    def features(self, torch: Any, pixels: Any, mask: Any) -> tuple[Any, Any]:
        with self.lock:
            tensors = (*self.encoder.parameters(), *self.encoder.buffers())
            pointers = tuple(t.data_ptr() for t in tensors)
            if self.graph is None or self.graph.pointers != pointers:
                # A graph captured inside inference mode would not work under no_grad.
                with torch.inference_mode(False), torch.no_grad():
                    self.graph = CapturedForward(
                        partial(_vision, self.encoder), pixels, tensors
                    )
            output = self.graph.run(pixels)
        resized = torch.nn.functional.interpolate(
            mask[None].float(), size=output.shape[-2:]
        )
        return output, resized.to(torch.bool)[0]


def _accepts(torch: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    return (
        len(args) == 2
        and not kwargs
        and _inputs(torch, args[0], args[1], "cuda")
        and _qualified(torch, args[0])
    )


def _validated_encoder(
    hooks: Any, model: Any, ref: Any, options: dict[str, Any]
) -> Any:
    if reason := _refusal(model):
        raise ValueError(reason)
    root = hooks.snapshot_path(ref, model, {**options, "local_files_only": True})
    if (
        hooks.content_digest(root / "config.json") != _CONFIG
        or hooks.content_digest(root / "model.safetensors") != _WEIGHTS
    ):
        raise ValueError("unqualified RF-DETR Nano checkpoint")
    return model.model.backbone


def _attach(
    hooks: Any,
    model: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    record: dict[str, Any],
) -> Any:
    hooks.load_options(args, options, *hooks.HF_LOAD_OPTIONS)
    torch = hooks.torch_module()
    encoder = _validated_encoder(hooks, model, ref, options)
    config = deepcopy(encoder.backbone.config)
    settings = _settings(encoder)
    state = FloatingState(
        torch,
        encoder,
        device=model.device,
        dtype=torch.float32,
        include_buffers=True,
        allowed_hook=_internal_collector,
    )
    native = Encoder(encoder)
    record.update(precision="fp32", scope="model.backbone", variant="nano")

    def unchanged(device: Any) -> bool:
        return bool(
            not model.training
            and not encoder.training
            and config == encoder.backbone.config
            and settings == _settings(encoder)
            and all(p.is_contiguous() for p in encoder.parameters())
            and state.matches(torch, encoder, device)
        )

    forward = _route(hooks, record, native, unchanged)
    return native, {"model.backbone.forward": forward}


def _route(
    hooks: Any,
    record: dict[str, Any],
    native: Encoder,
    unchanged: Callable[[Any], bool],
) -> Callable[..., Any]:
    torch = hooks.torch_module()
    encoder = native.encoder
    original = encoder.forward
    owner_forward = getattr_static(type(encoder), "forward")

    @wraps(original)
    def forward(*args: Any, **kwargs: Any) -> Any:
        if getattr_static(type(encoder), "forward", None) is not owner_forward:
            current = bind_class_method(encoder, "forward")
            return hooks.delegate(
                record, current, "RF-DETR method changed", *args, **kwargs
            )
        if not _accepts(torch, args, kwargs) or not unchanged(args[0].device):
            return hooks.delegate(
                record, original, _call_refusal(torch, args), *args, **kwargs
            )
        return hooks.run_accelerated(
            record, "rf_detr encoder", native.features, torch, *args
        )

    return forward


def install(hooks: Any, patches: Any) -> bool:
    setup = partial(_attach, hooks)
    return bool(
        patches.install(
            (
                "transformers",
                "RfDetrForObjectDetection",
                "from_pretrained",
                patches.loader(setup, matches=_original),
            )
        )
    )
