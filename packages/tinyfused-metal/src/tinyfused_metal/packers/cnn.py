# SPDX-License-Identifier: MIT
"""Re-export canonical CNN packer from ``tinyfused_runtime.packers.cnn``."""

from __future__ import annotations

import pathlib
from typing import Any

from tinyfused_runtime.packers import cnn as _impl
from tinyfused_runtime.packers._shim import alias_packer

PACK_VERSION = "cnn_tfw_v1"


def pack_hf_resnet(model: Any, tfw_path: str | pathlib.Path) -> pathlib.Path:
    return _impl.pack_hf_resnet(
        model, tfw_path, round_keep_sums=False, check_gamma_fp16=True
    )


def pack_hf_convnext(model: Any, tfw_path: str | pathlib.Path) -> pathlib.Path:
    return _impl.pack_hf_convnext(
        model, tfw_path, round_keep_sums=False, check_gamma_fp16=True
    )


def pack_timm_efficientnet(
    model: Any,
    tfw_path: str | pathlib.Path,
    *,
    round_keep_sums: bool = False,
    check_gamma_fp16: bool = True,
) -> pathlib.Path:
    return _impl.pack_timm_efficientnet(
        model,
        tfw_path,
        round_keep_sums=round_keep_sums,
        check_gamma_fp16=check_gamma_fp16,
    )


def pack_hf_cnn(model: Any, tfw_path: str | pathlib.Path) -> pathlib.Path:
    return _impl.pack_hf_cnn(
        model, tfw_path, round_keep_sums=False, check_gamma_fp16=True
    )


alias_packer(
    __name__,
    "cnn",
    local=(
        "PACK_VERSION",
        "CnnGraphPacker",
        "pack_hf_resnet",
        "pack_hf_convnext",
        "pack_timm_efficientnet",
        "pack_hf_cnn",
    ),
)


class CnnGraphPacker(_impl.CnnGraphPacker):
    """Metal CNN graph packer defaulting to standard FP16 weight rounding."""

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        in_c: int = 3,
        arch: str = "cnn",
        fold: bool = True,
        *,
        round_keep_sums: bool = False,
        check_gamma_fp16: bool = True,
    ) -> None:
        super().__init__(
            tfw_path,
            in_c=in_c,
            arch=arch,
            fold=fold,
            round_keep_sums=round_keep_sums,
            check_gamma_fp16=check_gamma_fp16,
        )
