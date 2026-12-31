# SPDX-License-Identifier: MIT
"""Shared ViTPose heatmaps and Transformers drop-in implementation."""

from __future__ import annotations

import importlib
import importlib.util
import json
import threading
from functools import partial, wraps
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime._torch_state import refused_context

# Names the layout of the simple-decoder pack; a new layout gets a new name, so a
# pack written in an older layout is never handed to the engine.
_VIT_PACK = "vit-commuted-head-2"

_POSE_OPTIONS = frozenset(
    {
        "dataset_index",
        "flip_pairs",
        "labels",
        "return_dict",
        "output_attentions",
        "output_hidden_states",
    }
)


def _pair(value: Any) -> tuple[int, ...]:
    return (value, value) if isinstance(value, int) else tuple(value)


def packed_geometry_mismatch(config: Any, raw: dict[str, Any]) -> str | None:
    """Name the first field where Transformers' config differs from what the packer reads.

    The packer reads ``config.json`` with its own defaults; Transformers fills the
    same fields from its config classes. Both must describe the same network.
    """
    backbone = config.backbone_config
    packed = raw.get("backbone_config") or {}
    simple = raw.get("use_simple_decoder", True)
    layers = backbone.num_hidden_layers
    sides = zip(_pair(backbone.image_size), _pair(backbone.patch_size), strict=True)
    fields = {
        "image_size": (
            _pair(backbone.image_size),
            _pair(packed.get("image_size", (256, 192))),
        ),
        "patch_size": (
            _pair(backbone.patch_size),
            _pair(packed.get("patch_size", (16, 16))),
        ),
        # Transformers cuts the rest off, which the batched layout cannot.
        "image_size of whole patches": (
            simple and any(side % patch for side, patch in sides),
            False,
        ),
        "num_attention_heads": (
            backbone.num_attention_heads,
            packed.get("num_attention_heads", 12),
        ),
        "num_hidden_layers": (
            backbone.num_hidden_layers,
            packed.get("num_hidden_layers", 12),
        ),
        "layer_norm_eps": (
            backbone.layer_norm_eps,
            packed.get("layer_norm_eps", 1e-12),
        ),
        "num_experts": (backbone.num_experts, packed.get("num_experts", 1)),
        "hidden_act": (backbone.hidden_act, "gelu"),
        # The head reads the last of the chosen layers, and the kernels run them all.
        "out_indices": (max(i % (layers + 1) for i in backbone.out_indices), layers),
        "use_simple_decoder": (config.use_simple_decoder, simple),
        "scale_factor": (
            config.scale_factor if simple else None,
            raw.get("scale_factor", 4) if simple else None,
        ),
    }
    return next((name for name, (live, read) in fields.items() if live != read), None)


def _pack(pack: Any, dataset: int, source: Path, output: Path) -> Any:
    return pack(source, output, dataset=dataset, decode=False)


def _pack_vit(pack: Any, dataset: int, source: Path, output: Path) -> Any:
    return pack(source, output, dataset=dataset)


class PoseExpertsBase:
    """One native plan per dataset expert of a checkpoint, packed on first use."""

    _mod: Any

    def __init__(self, source: Path, config: Any, *, input_dtype: Any = None) -> None:
        mod = self._mod
        raw = json.loads((source / "config.json").read_text(encoding="utf-8"))
        mismatch = packed_geometry_mismatch(config, raw)
        if mismatch is not None:
            raise ValueError(f"config.json and the loaded config differ in {mismatch}")
        self.source = source
        self.num_experts = int(config.backbone_config.num_experts)
        self.image_size = _pair(config.backbone_config.image_size)
        # The batched ViT layout rounds the projections and head to FP16.
        self.input_dtype = input_dtype
        self.fp32 = (
            (mod._BACKEND == "metal" or not config.use_simple_decoder)
            and input_dtype is not None
            and input_dtype == mod.torch_module().float32
        )
        self.batched = bool(config.use_simple_decoder) and not self.fp32
        self._plans: dict[int, Any] = {}
        self._lock = threading.Lock()
        self.plan(0)  # Validate the checkpoint while the stock model still serves.

    def plan(self, dataset: int) -> Any:
        mod = self._mod
        with self._lock:
            if dataset not in self._plans:
                pkg = mod.__name__.rpartition(".engines.")[0]
                packer = importlib.import_module(f"{pkg}.packers.vitpose")
                if self.batched:
                    pack = partial(_pack_vit, packer.pack_vitpose_vit, dataset)
                    variant = f"{_VIT_PACK}:dataset={dataset}"
                    engine: Any = mod.ViTEngine
                else:
                    pack = partial(_pack, packer.pack_vitpose_weights, dataset)
                    variant = f"dataset={dataset}"
                    engine = (
                        partial(mod.ViTPose, precision="f32")
                        if self.fp32
                        else mod.ViTPose
                    )
                path = mod._cached_pose_pack(self.source, pack, variant, packer)
                self._plans[dataset] = engine(path)
            return self._plans[dataset]

    @property
    def has_device_forward(self) -> bool:
        """True when a CUDA tensor can go to the engine without a host round trip."""
        return (
            self.batched and getattr(self.plan(0), "has_device_forward", False) is True
        )

    @property
    def takes_f16(self) -> bool:
        """True when the engine reads FP16 pixels and rounds its heatmaps to FP16 by itself."""
        return (
            self.input_dtype == self._mod.torch_module().float16
            and getattr(self.plan(0), "supports_f16_pixel_input", False) is True
        )

    def heatmaps(self, pixels: Any, dataset: int) -> Any:
        """``[B, 3, H, W]`` crops -> ``[B, K, h, w]`` heatmaps from one expert."""
        plan = self.plan(dataset)
        if self.batched:
            if isinstance(pixels, np.ndarray):
                return plan.forward_pixel_values(pixels)
            if self.takes_f16:
                return plan.forward_device(pixels, out_dtype=pixels.dtype)
            return plan.forward_device(pixels)
        shape = tuple(plan.manifest["config"]["heatmap_shape"])
        return np.stack(
            [
                plan.forward(np.ascontiguousarray(crop.transpose(1, 2, 0)))
                .reshape(shape)
                .transpose(2, 0, 1)
                for crop in pixels
            ]
        )

    def close(self) -> None:
        with self._lock:
            plans, self._plans = self._plans, {}
        for plan in plans.values():
            plan.close()


def _around_the_model(mod: Any) -> Any:
    """What cuts out the people and finds their key points on the card, None in a package without it."""
    name = f"{mod.__name__.rpartition('.engines.')[0]}._pose"
    return (
        importlib.import_module(name)
        if importlib.util.find_spec(name) is not None
        else None
    )


def _dataset(mod: Any, native: Any, kwargs: dict[str, Any], batch: int) -> int | str:
    """Return the one dataset expert a call uses, or why the call is not covered."""
    if native.num_experts == 1:
        return 0  # Stock ignores dataset_index without experts.
    index = kwargs.get("dataset_index")
    values = np.asarray(mod.as_array(index)).reshape(-1)
    if (
        values.size != batch
        or values.dtype.kind not in "iu"
        or len(set(values.tolist())) != 1
        or not 0 <= int(values[0]) < native.num_experts
    ):
        return "dataset_index must be one in-range expert for the whole batch"
    return int(values[0])


def _unsupported_options(mod: Any, config: Any, kwargs: dict[str, Any]) -> str | None:
    if kwargs.keys() - _POSE_OPTIONS:
        return f"pose options {sorted(kwargs.keys() - _POSE_OPTIONS)}"
    if kwargs.get("flip_pairs") is not None or kwargs.get("labels") is not None:
        return "flip_pairs or labels"
    if any(
        mod.config_flag(kwargs, config, name)
        # Transformers returns the states that the backbone was asked for as well.
        or getattr(config.backbone_config, name, False)
        for name in ("output_attentions", "output_hidden_states")
    ):
        return "output_attentions or output_hidden_states"
    return None


def _unsupported_crops(
    mod: Any, torch: Any, model: Any, native: Any, pixel_values: Any
) -> str | None:
    if mod.inference_dtype(torch, model, pixel_values) is None:
        return refused_context(
            model, "pixel_values dtype, layout or inference context"
        )
    if native.input_dtype is not None and pixel_values.dtype != native.input_dtype:
        return "pose plan precision differs from the current input dtype"
    if pixel_values.device != mod.model_device(model):
        return "pixel_values device differs from the model"
    shape = tuple(pixel_values.shape)
    if len(shape) != 4 or shape[1:] != (3, *native.image_size) or not shape[0]:
        return f"image shape {shape}"
    return None


def _pose_gate(
    mod: Any,
    torch: Any,
    model: Any,
    native: Any,
    pixel_values: Any,
    call_args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> int | str:
    """Return the dataset expert of a covered call, or the first reason it is not."""
    if call_args:
        return "positional arguments after pixel_values"
    reason = _unsupported_crops(mod, torch, model, native, pixel_values)
    if reason is None:
        reason = _unsupported_options(mod, model.config, kwargs)
    if reason is not None:
        return reason
    if native.num_experts > 1:
        index = kwargs.get("dataset_index")
        if not isinstance(index, torch.Tensor) or index.device != pixel_values.device:
            return "dataset_index must be a tensor on the input device"
    return _dataset(mod, native, kwargs, pixel_values.shape[0])


def _native_pixels(mod: Any, native: Any, pixel_values: Any) -> Any:
    """Keep a CUDA tensor on the device when the engine takes one, else a host array."""
    if (
        getattr(pixel_values, "is_cuda", False) is True
        and getattr(native, "has_device_forward", False) is True
    ):
        if getattr(native, "takes_f16", False) is not True:
            pixel_values = pixel_values.float()
        return pixel_values.contiguous()
    return np.asarray(mod.as_array(pixel_values), dtype=np.float32)


def _pose_output(
    native: Any,
    torch: Any,
    pixels: Any,
    dataset: int,
    pixel_values: Any,
    dtype: Any,
    return_dict: bool,
) -> Any:
    heatmaps = torch.as_tensor(
        native.heatmaps(pixels, dataset), device=pixel_values.device, dtype=dtype
    )
    if not return_dict:
        return (heatmaps,)
    outputs = importlib.import_module("transformers.models.vitpose.modeling_vitpose")
    return outputs.VitPoseEstimatorOutput(heatmaps=heatmaps)


def load_dropin(mod: Any, model: Any, ref: Any, options: dict[str, Any]) -> Any:
    if mod._BACKEND == "cuda" and model.config.use_simple_decoder:
        mod.require_cuda_vit_heads(model.config.backbone_config)
    return mod.PoseExperts(
        mod.snapshot_path(ref, model, options),
        model.config,
        input_dtype=mod.model_dtype(model),
    )


def pose_setup(
    mod: Any,
    model: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    record: dict[str, Any],
) -> Any:
    mod.load_options(
        # The native attention replaces the module, so any backend choice
        # computes the same function.
        args,
        options,
        *mod.HF_LOAD_OPTIONS,
        "attn_implementation",
    )
    if getattr(model.config, "model_type", None) != "vitpose":
        raise ValueError("expected model_type=vitpose")
    native = mod._load_dropin(model, ref, options)
    record["precision"] = "fp32" if native.fp32 else "mixed"
    original = model.forward
    packed = mod.PackedModel(mod.torch_module(), model)

    @wraps(original)
    def forward(pixel_values: Any = None, *call_args: Any, **kwargs: Any) -> Any:
        torch = mod.torch_module()
        dataset = _pose_gate(mod, torch, model, native, pixel_values, call_args, kwargs)
        if not isinstance(dataset, str) and not packed.unchanged(model):
            dataset = "layers or weights changed after loading"
        if isinstance(dataset, str):
            return mod.delegate(
                record, original, dataset, pixel_values, *call_args, **kwargs
            )
        return mod.run_accelerated(
            record,
            "vitpose forward",
            _pose_output,
            native,
            torch,
            _native_pixels(mod, native, pixel_values),
            dataset,
            pixel_values,
            mod.inference_dtype(torch, model, pixel_values),
            mod.return_model_output(model.config, kwargs),
        )

    around = mod._around_the_model()
    if around is not None:
        around.attach(model, native, record)
    return native, {"forward": forward}


def install_vitpose(mod: Any) -> bool:
    """Accelerate ``transformers.VitPoseForPoseEstimation`` and the image processor before and after it."""
    around = mod._around_the_model()
    return mod._patches.install(
        (
            "transformers",
            "VitPoseForPoseEstimation",
            "from_pretrained",
            mod._patches.loader(mod._pose_setup),
        ),
        *(() if around is None else around.targets()),
    )


def uninstall_vitpose(mod: Any) -> None:
    """Restore the upstream ViTPose loader, models and image processor."""
    mod._patches.uninstall()
    around = mod._around_the_model()
    if around is not None:
        around.detach()
