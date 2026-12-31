# SPDX-License-Identifier: MIT
"""Config-driven weight packer for tinyfused Bare-CUDA ViT Engine."""

from __future__ import annotations

import pathlib
import sys

from tinyfused_cuda.tfw import atomic_tfw_output, atomic_write_text
from tinyfused_runtime.packers import vit as _shared
from tinyfused_runtime.packers._common import safe_open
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
    _pack_dinov3,
    _pack_text_tower,
    _pack_vit_cls,
    _pad_patch_weight,
    _pad_rows_8,
    _read_preprocessor,
    _verify_vit_weights,
    resolve_hf_model_dir,
)
from tinyfused_runtime.packers._vit_shared import (
    pack_clip_siglip_layers as _pack_clip_siglip_layers,
)

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "vit_tfw_v3"

_SELF = sys.modules[__name__]


def pack_vit_weights(
    model_id_or_dir: str | pathlib.Path,
    out_path: pathlib.Path,
    force: bool = False,
    tower: str = "vision",
) -> pathlib.Path:
    """Pack a HF ViT or CLIP/SigLIP text model into `<out_path>` (.tfw) + `<out_path>.json`."""
    return _shared.pack_vit_weights_for_backend(
        _SELF,
        model_id_or_dir,
        out_path,
        backend="cuda",
        force=force,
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
    "_pack_clip_siglip_layers",
    "_pack_dinov3",
    "_pack_text_tower",
    "_pack_vit_cls",
    "_pad_patch_weight",
    "_pad_rows_8",
    "_read_preprocessor",
    "_verify_vit_weights",
    "atomic_tfw_output",
    "atomic_write_text",
    "pack_vit_weights",
    "resolve_hf_model_dir",
    "safe_open",
]

if __name__ == "__main__":
    _shared.cli_main(pack_vit_weights)
