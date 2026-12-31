# SPDX-License-Identifier: MIT
"""Config-driven weight packer for tinyfused bare-Metal ViT Engine."""

from __future__ import annotations

import pathlib
import sys
from typing import Any

from tinyfused_metal.tfw import atomic_tfw_output, atomic_write_text
from tinyfused_runtime.packers import vit as _shared
from tinyfused_runtime.packers._vit_shared import (
    ACT_GELU_EXACT,
    ACT_GELU_QUICK,
    ACT_GELU_TANH,
    ALIGN,
    HEAD_CLIP_PROJ,
    HEAD_DINOV2,
    HEAD_DPT_DEPTH,
    HEAD_SIGLIP_MAP,
    HEAD_TEXT_POOL,
    HEAD_VIT_CLS,
    PAGE_SIZE,
    _VIT_OPTIONAL_KEYS,
    _TfwWriter,
    _TrackedWeightStore,
    _WeightStore,
    _act_from_str,
    _pad_patch_weight,
    _pad_rows_8,
    _read_preprocessor,
    _verify_vit_weights,
    pack_clip_siglip_layers,
    resolve_hf_model_dir,
)
from tinyfused_runtime.packers._vit_shared import (
    _pack_dinov3 as _rt_pack_dinov3,
)
from tinyfused_runtime.packers._vit_shared import (
    _pack_text_tower as _rt_pack_text_tower,
)
from tinyfused_runtime.packers._vit_shared import (
    _pack_vit_cls as _rt_pack_vit_cls,
)

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "v2"

_SELF = sys.modules[__name__]
_no_depth = _shared._no_depth


def _pack_signature(
    root: pathlib.Path, weights: _WeightStore, fp32: bool, tower: str = "vision"
) -> str:
    return _shared.metal_pack_signature(
        root, weights, fp32, pack_version=PACK_VERSION, tower=tower
    )


def _pack_dinov3(
    ws: Any, w: Any, cfg: dict[str, Any], model_dir: pathlib.Path
) -> tuple[str, dict[str, Any]]:
    return _rt_pack_dinov3(ws, w, cfg, model_dir, patch_w_f32=False, extra_cfg=_no_depth())


def _pack_text_tower(
    ws: Any, w: Any, cfg: dict[str, Any], is_siglip: bool
) -> tuple[str, dict[str, Any]]:
    return _rt_pack_text_tower(
        ws, w, cfg, is_siglip, patch_w_f32=False, extra_cfg=_no_depth()
    )


def _pack_vit_cls(
    ws: Any, w: Any, cfg: dict[str, Any], model_dir: pathlib.Path
) -> tuple[str, dict[str, Any]]:
    return _rt_pack_vit_cls(ws, w, cfg, model_dir, patch_w_f32=False, extra_cfg=_no_depth())


def pack_vit_weights(
    model_id_or_dir: str | pathlib.Path,
    out_path: pathlib.Path,
    force: bool = False,
    *,
    dino_fp32: bool = False,
    tower: str = "vision",
) -> pathlib.Path:
    """Pack a HF ViT or CLIP/SigLIP text model into `<out_path>` (.tfw) + `<out_path>.json`."""
    return _shared.pack_vit_weights_for_backend(
        _SELF,
        model_id_or_dir,
        out_path,
        backend="metal",
        force=force,
        dino_fp32=dino_fp32,
        tower=tower,
    )


__all__ = [
    "ACT_GELU_EXACT",
    "ACT_GELU_QUICK",
    "ACT_GELU_TANH",
    "ALIGN",
    "HEAD_CLIP_PROJ",
    "HEAD_DINOV2",
    "HEAD_DPT_DEPTH",
    "HEAD_SIGLIP_MAP",
    "HEAD_TEXT_POOL",
    "HEAD_VIT_CLS",
    "PACK_VERSION",
    "PAGE_SIZE",
    "_VIT_OPTIONAL_KEYS",
    "_TfwWriter",
    "_TrackedWeightStore",
    "_WeightStore",
    "_act_from_str",
    "_no_depth",
    "_pack_dinov3",
    "_pack_signature",
    "_pack_text_tower",
    "_pack_vit_cls",
    "_pad_patch_weight",
    "_pad_rows_8",
    "_read_preprocessor",
    "_verify_vit_weights",
    "atomic_tfw_output",
    "atomic_write_text",
    "pack_clip_siglip_layers",
    "pack_vit_weights",
    "resolve_hf_model_dir",
]

if __name__ == "__main__":
    _shared.cli_main(pack_vit_weights)
