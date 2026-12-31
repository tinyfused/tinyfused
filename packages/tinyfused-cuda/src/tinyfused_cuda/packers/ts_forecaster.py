# SPDX-License-Identifier: MIT
"""Zero-PyTorch unified ``.tfw`` weight packer for Bare-CUDA ``ts_forecaster``."""

from __future__ import annotations

import pathlib

from tinyfused_runtime.packers._ts_forecaster_shared import (
    _ST_DTYPES,
    SafetensorsLoader,
    _MmapSafetensorsFile,
    compute_t5_rel_pos_lut,
    fold_batchnorm1d_affine,
)
from tinyfused_runtime.packers.ts_forecaster import (
    PACKER_FORMAT_ID,
    detect_model_family,
    pack_ts_forecaster_core,
    ts_forecaster_cli,
)

from tinyfused_cuda.tfw import (
    TFW_TENSOR_ALIGN,
    TfwWriter,
    cache_is_fresh,
    default_cache_dir,
    source_signature,
    tfw_sidecar_path,
)

__all__ = [
    "PACKER_FORMAT_ID",
    "SafetensorsLoader",
    "compute_t5_rel_pos_lut",
    "detect_model_family",
    "fold_batchnorm1d_affine",
    "pack_ts_forecaster_weights",
]

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "ts-forecaster"


def _resolve_model_dir(model_id_or_dir: str | pathlib.Path) -> pathlib.Path:
    p = pathlib.Path(model_id_or_dir)
    if p.is_dir() and (p / "config.json").is_file():
        return p
    from tinyfused_cuda._dropin import cached_snapshot

    if (cached := cached_snapshot(str(model_id_or_dir))) is not None:
        return cached
    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

    return pathlib.Path(
        snapshot_download(
            repo_id=str(model_id_or_dir),
            allow_patterns=["config.json", "*.safetensors", "*.safetensors.index.json"],
        )
    )


def pack_ts_forecaster_weights(
    model_id_or_dir: str | pathlib.Path,
    out_tfw_path: str | pathlib.Path,
    *,
    force: bool = False,
    patchtst_fp32: bool = False,
) -> pathlib.Path:
    """Pack a Chronos-Bolt or Granite PatchTST checkpoint into ``.tfw`` + ``.tfw.json``."""
    from tinyfused_cuda import _dropin

    return pack_ts_forecaster_core(
        model_id_or_dir,
        out_tfw_path,
        pack_version=PACK_VERSION,
        cuda=True,
        resolve_dir_fn=_resolve_model_dir,
        dropin_mod=_dropin,
        tfw_writer_cls=TfwWriter,
        tensor_align=TFW_TENSOR_ALIGN,
        source_signature_fn=source_signature,
        cache_is_fresh_fn=cache_is_fresh,
        tfw_sidecar_path_fn=tfw_sidecar_path,
        force=force,
        patchtst_fp32=patchtst_fp32,
    )


def main() -> None:
    """CLI entry point to pack a Chronos-Bolt or PatchTST checkpoint."""
    ts_forecaster_cli(pack_ts_forecaster_weights, default_cache_dir, allow_family=False)


if __name__ == "__main__":
    main()
