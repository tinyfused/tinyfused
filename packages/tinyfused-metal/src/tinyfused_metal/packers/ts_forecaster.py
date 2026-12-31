# SPDX-License-Identifier: MIT
"""Zero-PyTorch unified ``.tfw`` weight packer for ``ts_forecaster``."""

from __future__ import annotations

import pathlib

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime.packers._ts_forecaster_shared import (
    _ST_DTYPES as _ST_DTYPE_MAP,
    SafetensorsLoader as _SafeStore,
    _MmapSafetensorsFile as _SafetensorsReader,
    compute_t5_rel_pos_lut,
    fold_batchnorm1d_affine as _fold_batchnorm1d_affine,
)
from tinyfused_runtime.packers.ts_forecaster import (
    PACKER_FORMAT_ID as _PACKER_FORMAT,
    detect_model_family,
    pack_ts_forecaster_core,
    resolve_model_dir_http,
    ts_forecaster_cli,
)

from tinyfused_metal.tfw import (
    TFW_TENSOR_ALIGN,
    TfwWriter,
    atomic_output,
    cache_is_fresh,
    default_cache_dir,
    source_signature,
    tfw_sidecar_path,
)

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "ts-forecaster"


def resolve_model_dir(model_id_or_dir: str | pathlib.Path) -> pathlib.Path:
    """Resolve a local model directory or download a HuggingFace repo without PyTorch."""
    return resolve_model_dir_http(
        model_id_or_dir,
        default_cache_dir_fn=default_cache_dir,
        atomic_output_fn=atomic_output,
        user_agent="tinyfused-metal/ts_forecaster",
    )


def fold_batchnorm1d_affine(
    weight: np.ndarray | None,
    bias: np.ndarray | None,
    running_mean: np.ndarray,
    running_var: np.ndarray,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold eval-mode ``BatchNorm1d`` into static FP32 ``(scale, shift)``."""
    return _fold_batchnorm1d_affine(weight, bias, running_mean, running_var, eps=eps)


def compute_t5_bidirectional_rel_lut(
    num_buckets: int = 32,
    max_distance: int = 128,
) -> np.ndarray:
    """Compute exact bidirectional T5 relative-position bucket LUT."""
    return compute_t5_rel_pos_lut(num_buckets, max_distance, bucket_multiple=2)


def pack_ts_forecaster_weights(
    model_id_or_dir: str | pathlib.Path,
    out_tfw_path: str | pathlib.Path,
    *,
    model_family: str | None = None,
    force: bool = False,
    patchtst_fp32: bool = False,
) -> pathlib.Path:
    """Pack a Chronos-Bolt or PatchTST checkpoint into a unified ``.tfw`` binary."""
    from tinyfused_metal import _dropin

    return pack_ts_forecaster_core(
        model_id_or_dir,
        out_tfw_path,
        pack_version=PACK_VERSION,
        cuda=False,
        resolve_dir_fn=resolve_model_dir,
        dropin_mod=_dropin,
        tfw_writer_cls=TfwWriter,
        tensor_align=TFW_TENSOR_ALIGN,
        source_signature_fn=source_signature,
        cache_is_fresh_fn=cache_is_fresh,
        tfw_sidecar_path_fn=tfw_sidecar_path,
        model_family=model_family,
        force=force,
        patchtst_fp32=patchtst_fp32,
    )


def main() -> None:
    ts_forecaster_cli(pack_ts_forecaster_weights, default_cache_dir, allow_family=True)


if __name__ == "__main__":
    main()
