# SPDX-License-Identifier: MIT
"""Bare-Metal Nemotron Parse single-page document inference."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from tinyfused_runtime.engines import nemotron_parse as _shared
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods
from tinyfused_runtime.engines.nemotron_parse import (
    _DEFAULT_PROMPT,
    _ENGINE,
    _FORMATS,
    preprocess_page,
)

from tinyfused_metal import _dropin, load_library, shader_path
from tinyfused_metal._native import NativeCalls
from tinyfused_metal.packers.nemotron_parse import (
    PACKER_FORMAT,
    pack_nemotron_parse_weights,
    resolve_model_dir,
)
from tinyfused_metal.tfw import default_cache_dir, validate_tfw

_SHADER = "tf_nemotron_parse.metal"


@attach_methods(
    {
        "_error": _shared.nemotron_error,
        "close": _shared.nemotron_close,
        "encode_pixels": _shared.nemotron_encode_pixels,
        "encode": _shared.nemotron_encode,
        "_prefix": _shared.nemotron_prefix,
        "_format": staticmethod(_shared.nemotron_format),
        "first_logits": _shared.nemotron_first_logits,
        "decode": _shared.nemotron_decode,
        "generate_ids": _shared.nemotron_generate_ids,
        "generate": _shared.nemotron_generate,
    }
)
class BareMetalNemotronParse(NativeCalls):
    """Owns an encoder and cached NoPE decoder for one page at a time."""

    def __init__(
        self,
        weights: str | Path,
        *,
        lib_path: str | Path | None = None,
        kernel_path: str | Path | None = None,
        tokenizer_path: str | Path | None = None,
        max_context: int | None = None,
        device: int = 0,
        interactive: bool = False,
    ) -> None:
        self._handle: int | None = None
        weights = Path(weights)
        manifest = validate_tfw(weights)
        _shared.init_nemotron_meta(
            self,
            manifest,
            packer_format=PACKER_FORMAT,
            tokenizer_path=tokenizer_path,
            max_context=max_context,
            interactive=interactive,
        )
        lib = _shared.bind_nemotron_lib(
            load_library(_ENGINE, Path(lib_path) if lib_path is not None else None)
        )
        self._lib = lib
        shader = (
            Path(kernel_path)
            if kernel_path is not None
            else shader_path(_SHADER, _ENGINE)
        )
        self._handle = lib.tf_np_create(
            os.fsencode(weights),
            os.fsencode(shader),
            self.max_context if self._fixed_context else 0,
            device,
        )
        if not self._handle:
            raise RuntimeError(self._error())

    from_pretrained = _shared.make_nemotron_from_pretrained(
        resolve_model_dir, pack_nemotron_parse_weights
    )

    @staticmethod
    def _pack_path(model: str | Path) -> Path:
        slug = str(model).strip("/").replace("/", "__")
        return default_cache_dir(_ENGINE) / (slug + ".tfw")

    @classmethod
    def pack(cls, directory: Path) -> Path:
        """Create or reuse the pack that ``from_pretrained`` opens for a local model."""
        return pack_nemotron_parse_weights(directory, cls._pack_path(directory))


_patches = _dropin.ModelPatches(_ENGINE)


def install() -> bool:
    """Enable NVIDIA Parse 2.0 generation for future SDK loads."""
    from tinyfused_runtime import _nemotron_parse

    return _nemotron_parse.install(_dropin, _patches, BareMetalNemotronParse)


def uninstall() -> None:
    """Restore the SDK loader and live model instances."""
    _patches.uninstall()


__all__ = [
    "BareMetalNemotronParse",
    "_DEFAULT_PROMPT",
    "_FORMATS",
    "install",
    "preprocess_page",
    "uninstall",
]
