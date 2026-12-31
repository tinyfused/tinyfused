# SPDX-License-Identifier: Apache-2.0
"""Fuse only Nano's FP32 DINOv2 layer scales and residuals on the MPS stream."""

from __future__ import annotations

import sys
from copy import deepcopy
from functools import cache, partial, wraps
from inspect import getattr_static
from typing import Any

from tinyfused_runtime._generation_methods import bind_class_method, sdk_method
from tinyfused_runtime._native_hooks import RF_MODEL_MODULE
from tinyfused_runtime._torch_state import FloatingState, plain_layer, supports_device

from .._dropin import warn_load_fallback
from ._mps_chip import refusal

_CONFIG = "bee6f42c3ab26f9c11064a72080d87c6298d7b7fa0b49c0403ddb4db22020071"
_WEIGHTS = "497b1dbcc8f9d115b806fb82d140d7e22e5b5c3fba45abefef39dd4f99c1f737"

_SOURCE = """
#include <metal_stdlib>
using namespace metal;

kernel void rf_add_scaled(device const float *residual, device const float *x,
                          device const float *scale, device float *out,
                          uint i [[thread_position_in_grid]]) {
    // Preserve the intermediate FP32 rounding of the SDK's two MPS kernels.
    volatile float product = x[i] * scale[i % 384];
    out[i] = product + residual[i];
}
"""


@cache
def _shader() -> Any:
    return sys.modules["torch"].mps.compile_shader(_SOURCE).rf_add_scaled


def _buffer(torch: Any, tensor: Any, shape: tuple[int, ...], device: Any) -> bool:
    return bool(
        type(tensor) in (torch.Tensor, torch.nn.Parameter)
        and tensor.shape == shape
        and tensor.dtype == torch.float32
        and tensor.layout == torch.strided
        and tensor.device == device
        and tensor.is_contiguous()
        and tensor.storage_offset() == 0
        and not tensor.is_neg()
    )


def add_scaled(shader: Any, residual: Any, x: Any, scale: Any) -> Any:
    torch = sys.modules["torch"]
    device = x.device
    shape = (4, 145, 384)
    if not (
        supports_device(device, "mps")
        and _buffer(torch, x, shape, device)
        and _buffer(torch, residual, shape, device)
        and _buffer(torch, scale, (384,), device)
    ):
        raise ValueError("unexpected RF-DETR Nano Metal buffers")
    result = x.new_empty(shape)
    if not _buffer(torch, result, shape, device):
        raise ValueError("unexpected RF-DETR Nano output buffer")
    shader(residual, x, scale, result, threads=x.numel())
    return result


def _block(layer: Any, x: Any, shader: Any) -> Any:
    tokens = (
        layer.window_unpartition_before_attention(x) if layer.global_attention else x
    )
    attention = layer.attention(layer.norm1(tokens), attention_mask=None)[0]
    if layer.global_attention:
        attention = layer.window_partition_after_attention(tokens.shape, attention)
    y = add_scaled(shader, x, attention, layer.layer_scale1.lambda1)
    return add_scaled(shader, y, layer.mlp(layer.norm2(y)), layer.layer_scale2.lambda1)


def _features(encoder: Any, shader: Any, pixels: Any, mask: Any) -> tuple[Any, Any]:
    torch = sys.modules["torch"]
    vision = encoder.backbone
    hidden = vision.embeddings(pixels).contiguous()
    stages = []
    for index, layer in enumerate(vision.encoder.layer, 1):
        hidden = _block(layer, hidden, shader)
        if index in vision.config.out_indices:
            stages.append(hidden)

    # The SDK projects stages 3, 6, 9 and 12 after the final attention block.
    maps = []
    for stage in stages:
        patches = vision.window_unpartition(vision.layernorm(stage)[:, 1:], 384, 384)
        maps.append(patches.reshape(1, 24, 24, 384).permute(0, 3, 1, 2).contiguous())
    output = encoder.projector(tuple(maps))
    resized = torch.nn.functional.interpolate(
        mask[None].float(), size=output.shape[-2:]
    )
    return output, resized.to(torch.bool)[0]


def _original(model: Any, ref: Any) -> bool:
    torch = sys.modules.get("torch")
    module = sys.modules.get(RF_MODEL_MODULE)
    return (
        sys.platform == "darwin"
        and module is not None
        and torch is not None
        and type(model) is vars(module).get("RfDetrForObjectDetection")
        and getattr(sys.modules.get("transformers"), "__version__", None) == "5.27.0"
        and getattr(torch, "__version__", "").split("+")[0] == "2.8.0"
        and callable(getattr(getattr(torch, "mps", None), "compile_shader", None))
        and torch.backends.mps.is_available()
        and sdk_method(type(model), "forward")
        and model.config.backbone_config.image_size == 384
        and _tested_chip()
    )


def _tested_chip() -> bool:
    reason = refusal("rf_detr", "RF-DETR encoder")
    if reason:
        warn_load_fallback("rf_detr", reason)
    return reason is None


def _inputs(torch: Any, image: Any, mask: Any) -> bool:
    return (
        type(image) is torch.Tensor
        and image.shape == (1, 3, 384, 384)
        and image.dtype == torch.float32
        and image.layout == torch.strided
        and image.is_contiguous()
        and supports_device(image.device, "mps")
        and type(mask) is torch.Tensor
        and mask.shape == (1, 384, 384)
        and mask.device == image.device
        and mask.dtype in (torch.int64, torch.bool)
        and mask.layout == torch.strided
        and not torch.is_grad_enabled()
        and not torch.jit.is_tracing()
        and not torch.compiler.is_compiling()
        and not torch.is_autocast_enabled("mps")
    )


def _collector(hook: Any) -> bool:
    # Only the SDK's own hidden-state collector is replaced by the stage list.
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
    keys = (
        "eps",
        "data_format",
        "global_attention",
        "num_windows",
        "scaling",
        "head_dim",
        "window_partition_after_attention",
        "window_unpartition_before_attention",
        "window_unpartition",
    )
    return tuple(
        (
            getattr_static(type(m), "forward", None),
            getattr_static(type(m), "__call__", None),
            m.extra_repr(),
            *(getattr(m, k, None) for k in keys),
        )
        for m in encoder.modules()
    )


def _nano(config: Any) -> bool:
    # AutoModel and pipeline can pass a different live config for the same files.
    fixed = {
        "apply_layernorm": True,
        "reshape_hidden_states": True,
        "image_size": 384,
        "patch_size": 16,
        "hidden_size": 384,
        "num_channels": 3,
        "stage_names": ["stem", *(f"stage{i}" for i in range(1, 13))],
        "window_block_indexes": [0, 1, 2, 4, 5, 7, 8, 10, 11],
        "num_windows": 2,
        "num_hidden_layers": 12,
        "num_attention_heads": 6,
        "drop_path_rate": 0.0,
        "return_dict": True,
        "out_indices": [3, 6, 9, 12],
        "out_features": ["stage3", "stage6", "stage9", "stage12"],
    }
    return all(getattr(config, key, None) == value for key, value in fixed.items())


def _sdk_forward(instance: Any, name: str) -> bool:
    module = sys.modules.get(RF_MODEL_MODULE)
    if (
        module is None
        or type(instance) is not vars(module).get(name)
        or "forward" in vars(instance)
    ):
        return False
    method = getattr_static(type(instance), "forward")
    # wraps copies the public module name. Verify the executing namespace instead.
    for _ in range(4):
        source = getattr(method, "__globals__", {}).get("__name__")
        if source == RF_MODEL_MODULE:
            return bool(method.__qualname__ == name + ".forward")
        # GradientCheckpointingLayer.__init_subclass__ decorates every DINOv2 layer.
        wrapper = getattr(getattr(method, "__code__", None), "co_name", None)
        if (source, wrapper) not in (
            ("transformers.backbone_utils", "wrapper"),
            ("transformers.utils.generic", "wrapper"),
            ("transformers.utils.output_capturing", "wrapper"),
            ("transformers.modeling_layers", "forward_with_checkpointing"),
        ):
            return False
        method = getattr(method, "__wrapped__", None)
    return False


def _sdk_layers(torch: Any, encoder: Any) -> bool:
    vision = encoder.backbone
    layers = vision.encoder.layer
    return (
        _sdk_forward(encoder, "RfDetrConvEncoder")
        and _sdk_forward(vision, "RfDetrDinov2Backbone")
        and _sdk_forward(vision.encoder, "RfDetrDinov2Encoder")
        and len(layers) == 12
        and sdk_method(torch.nn.Identity, "forward")
        and all(
            _sdk_forward(layer, "RfDetrDinov2Layer")
            and _sdk_forward(layer.layer_scale1, "RfDetrDinov2LayerScale")
            and _sdk_forward(layer.layer_scale2, "RfDetrDinov2LayerScale")
            and type(layer.drop_path) is torch.nn.Identity
            and "forward" not in vars(layer.drop_path)
            for layer in layers
        )
    )


def _attach(
    hooks: Any,
    model: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    record: dict[str, Any],
) -> Any:
    hooks.load_options(args, options, *hooks.HF_LOAD_OPTIONS)
    root = hooks.snapshot_path(ref, model, {**options, "local_files_only": True})
    if (
        hooks.content_digest(root / "config.json") != _CONFIG
        or hooks.content_digest(root / "model.safetensors") != _WEIGHTS
    ):
        raise ValueError("unqualified RF-DETR Nano checkpoint")
    encoder = model.model.backbone
    torch = hooks.torch_module()
    vision = encoder.backbone
    if not _nano(vision.config):
        raise ValueError("unqualified RF-DETR Nano configuration")
    if not plain_layer(encoder) or not _sdk_layers(torch, encoder):
        raise ValueError("customized RF-DETR encoder")
    config = deepcopy(vision.config)
    settings = _settings(encoder)
    state = FloatingState(
        torch,
        encoder,
        device=model.device,
        dtype=torch.float32,
        include_buffers=True,
        allowed_hook=_collector,
    )
    shader = _shader()
    record.update(precision="fp32", scope="model.backbone", variant="nano")
    original = encoder.forward
    owner = getattr_static(type(encoder), "forward")

    def unchanged(device: Any) -> bool:
        return bool(
            not model.training
            and not encoder.training
            and getattr(encoder, "backbone", None) is vision
            and config == getattr(vision, "config", None)
            and state.matches(torch, encoder, device)
            and settings == _settings(encoder)
            and all(p.is_contiguous() and not p.is_neg() for p in encoder.parameters())
            and all(
                _buffer(torch, scale.lambda1, (384,), device)
                for layer in encoder.backbone.encoder.layer
                for scale in (layer.layer_scale1, layer.layer_scale2)
            )
        )

    @wraps(original)
    def forward(*args: Any, **kwargs: Any) -> Any:
        if getattr_static(type(encoder), "forward", None) is not owner:
            current = bind_class_method(encoder, "forward")
            return hooks.delegate(
                record, current, "RF-DETR method changed", *args, **kwargs
            )
        if (
            len(args) != 2
            or kwargs
            or not _inputs(torch, *args)
            or not unchanged(args[0].device)
        ):
            return hooks.delegate(
                record, original, "RF-DETR input or encoder state", *args, **kwargs
            )
        return hooks.run_accelerated(
            record, "rf_detr residual", _features, encoder, shader, *args
        )

    return shader, {"model.backbone.forward": forward}


def install(hooks: Any, patches: Any) -> bool:
    return bool(
        patches.install(
            (
                "transformers",
                "RfDetrForObjectDetection",
                "from_pretrained",
                patches.loader(partial(_attach, hooks), matches=_original),
            )
        )
    )
