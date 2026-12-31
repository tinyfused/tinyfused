# SPDX-License-Identifier: MIT
"""Native ViTPose heatmaps for a batch of normalized crops, and the Transformers drop-in.

The batched simple decoder uses the ``vit`` engine with FP16 weights.
FP32 Metal hooks and classic decoders run one crop per plan execution.

This file is byte-identical in ``tinyfused_metal`` and ``tinyfused_cuda``.
"""

from __future__ import annotations

import sys
from typing import Any

from tinyfused_runtime._vision import PackedModel
from tinyfused_runtime.engines import vitpose as _shared
from tinyfused_runtime.engines.vitpose import (
    _VIT_PACK,
    PoseExpertsBase,
    _pack,
    _pack_vit,
    packed_geometry_mismatch,
)

from .._dropin import (
    HF_LOAD_OPTIONS,
    _BACKEND,
    ModelPatches,
    as_array,
    cached_pack,
    config_flag,
    delegate,
    inference_dtype,
    load_options,
    model_device,
    model_dtype,
    require_cuda_vit_heads,
    return_model_output,
    run_accelerated,
    snapshot_path,
    torch_module,
)
from .turn_detect import Operation as _Operation, TurnDetector
from .vit import ViTEngine

_SELF = sys.modules[__name__]


class Operation(_Operation):
    engine = "vitpose"


class ViTPose(TurnDetector):
    engine = "vitpose"

    def __call__(self, value: Any) -> Any:
        config = self.manifest["config"]
        shape = (-1, 3) if config["decode"] else tuple(config["heatmap_shape"])
        return self.forward(value).reshape(shape)


class PoseExperts(PoseExpertsBase):
    """One native plan per dataset expert of a checkpoint, packed on first use."""

    _mod = _SELF


_patches = ModelPatches("vitpose")


def _cached_pose_pack(source: Any, pack: Any, variant: str, packer: Any) -> Any:
    return cached_pack(
        "vitpose", source, pack, variant=variant, version=packer.PACK_VERSION
    )


def _load_dropin(model: Any, ref: Any, options: dict[str, Any]) -> PoseExperts:
    return _shared.load_dropin(_SELF, model, ref, options)


def _around_the_model() -> Any:
    return _shared._around_the_model(_SELF)


def _pose_setup(
    model: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    record: dict[str, Any],
) -> Any:
    return _shared.pose_setup(_SELF, model, ref, args, options, record)


def install() -> bool:
    """Accelerate ``transformers.VitPoseForPoseEstimation`` and the image processor before and after it."""
    return _shared.install_vitpose(_SELF)


def uninstall() -> None:
    """Restore the upstream ViTPose loader, models and image processor."""
    _shared.uninstall_vitpose(_SELF)


__all__ = [
    "HF_LOAD_OPTIONS",
    "PackedModel",
    "PoseExperts",
    "ViTEngine",
    "ViTPose",
    "Operation",
    "_BACKEND",
    "_VIT_PACK",
    "as_array",
    "cached_pack",
    "config_flag",
    "delegate",
    "inference_dtype",
    "install",
    "load_options",
    "model_device",
    "model_dtype",
    "packed_geometry_mismatch",
    "require_cuda_vit_heads",
    "return_model_output",
    "run_accelerated",
    "snapshot_path",
    "torch_module",
    "uninstall",
]
