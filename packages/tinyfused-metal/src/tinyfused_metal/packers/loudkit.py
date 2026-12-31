# SPDX-License-Identifier: MIT
"""Zero-PyTorch unified ``.tfw`` weight packer for Bare-Metal LoudKit & Chatterbox."""

from __future__ import annotations

import pathlib

from tinyfused_runtime.packers.loudkit import (
    MultiTensorStore as _MultiTensorStore,
    SafetensorsReader as _SafetensorsReader,
    _quantize_q8_g32,
    load_voice_profile_arrays,
    pack_loudkit_metal,
)

from tinyfused_metal import tfw as _tfw

from ._conv_streams import stream as _stream

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "2"
# Release 1 wrote the matrices row by row: the same sizes in another order.
PACKER_FORMAT = "tinyfused_loudkit_2"

__all__ = [
    "PACKER_FORMAT",
    "PACK_VERSION",
    "_MultiTensorStore",
    "_SafetensorsReader",
    "_quantize_q8_g32",
    "load_voice_profile_arrays",
    "pack_loudkit_weights",
]


def pack_loudkit_weights(
    source: str | pathlib.Path,
    out_path: str | pathlib.Path,
    *,
    s3gen_path: str | pathlib.Path | None = None,
    include_q8: bool = False,
    force: bool = False,
) -> pathlib.Path:
    """Pack a LoudKit or Chatterbox checkpoint into a canonical 16 KB-aligned ``.tfw``."""
    return pack_loudkit_metal(
        source,
        out_path,
        tfw_mod=_tfw,
        stream_fn=_stream,
        pack_version=PACK_VERSION,
        packer_format=PACKER_FORMAT,
        s3gen_path=s3gen_path,
        include_q8=include_q8,
        force=force,
    )
