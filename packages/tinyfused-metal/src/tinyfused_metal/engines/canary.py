# SPDX-License-Identifier: MIT
"""Zero-PyTorch bare-Metal engine for NVIDIA Canary 1B speech recognition and translation."""

from __future__ import annotations

import ctypes
import os
import pathlib
import threading
from collections.abc import Mapping
from typing import Any

from tinyfused_runtime.engines._ctypes_wrapper import attach_methods, load_cached_lib
from tinyfused_runtime.engines.canary import (
    _F32P,
    _F64P,
    _I32P,
    CONFIG_FIELDS,
    DEC_QUANTS,
    DEFAULT_MAX_NEW_TOKENS,
    EARLY_STOPPING,
    MAX_BEAMS,
    CanaryResult,
    Decoded,
    Encoded,
    build_prompt_for,
    configure_canary_lib,
    detokenize,
    encoder_frames,
    feature_matrix,
    finish_canary_init,
    lang_code,
    last_canary_error as _last_error,
    load_canary_sidecar,
    make_canary_methods,
    validate_canary_options,
)

from tinyfused_metal import _dropin, load_library, shader_path
from tinyfused_metal._native import NativeCalls
from tinyfused_metal.packers.canary import CANARY_LANGUAGES, pack_canary_weights
from tinyfused_metal.tfw import default_cache_dir, tfw_sidecar_path, validate_tfw

_DYLIB = "libtf_canary_metal.dylib"
_LIB_LOCK = threading.Lock()
_LIB: ctypes.CDLL | None = None

# profile -> (encoder layers per command buffer, decoder steps per command buffer).
# "interactive": -1 commits after every Macaron sub-block and 1 decoder step per command
# buffer, so no command buffer holds the GPU past a 60 Hz UI frame (measured < 4 ms on M3 Pro).
PROFILES: dict[str, tuple[int, int]] = {"interactive": (-1, 1), "throughput": (0, 32)}


def _configure_lib(lib: ctypes.CDLL) -> None:
    configure_canary_lib(lib, cuda=False)


_LIB_CACHE: dict[str, ctypes.CDLL] = {}


def _load_lib() -> ctypes.CDLL:
    """Load the engine library once: registered suite entry first, then env / ``_libs``."""
    global _LIB
    if _LIB is not None:
        return _LIB
    _LIB = load_cached_lib(
        None,
        engine="canary",
        lib_name=_DYLIB,
        env_var="TINYFUSED_METAL_LIB_DIR",
        backend_label="Metal",
        pkg_file=__file__,
        loader=ctypes.CDLL,
        load_library=load_library,
        configure=_configure_lib,
        cache=_LIB_CACHE,
        lock=_LIB_LOCK,
    )
    return _LIB


def _lang_code(lang: str) -> str:
    return lang_code(lang, CANARY_LANGUAGES)


def build_prompt(
    special_tokens: Mapping[str, int],
    source_lang: str,
    target_lang: str | None = None,
    punctuation: bool = True,
) -> list[int]:
    """Return the Canary task prompt ids (same as the HF chat template renders)."""
    return build_prompt_for(
        CANARY_LANGUAGES, special_tokens, source_lang, target_lang, punctuation
    )


def _feature_matrix(features: Any) -> Any:
    return feature_matrix(features, cuda=False)


@attach_methods(
    make_canary_methods(
        cuda=False,
        languages=CANARY_LANGUAGES,
        pack_weights_fn=pack_canary_weights,
        default_cache_dir_fn=default_cache_dir,
    ),
    destroy_fn="tf_cn_destroy",
)
class BareMetalCanary(NativeCalls):
    """Thread-safe native handle around ``libtf_canary_metal.dylib``."""

    early_stopping_values = tuple(EARLY_STOPPING)

    def __init__(
        self,
        tfw_path: str | os.PathLike[str],
        *,
        dec_quant: str = "bf12",
        profile: str = "interactive",
    ) -> None:
        validate_canary_options(dec_quant, profile, PROFILES)
        self._encoded = False
        self._lib = _load_lib()
        self.tfw_path = pathlib.Path(tfw_path)
        self.dec_quant = dec_quant
        self.layers_per_commit, self.steps_per_batch = PROFILES[profile]
        validate_tfw(self.tfw_path)
        load_canary_sidecar(self, tfw_sidecar_path(self.tfw_path))
        self._handle: int | None = self._lib.tf_cn_create(
            str(shader_path("tf_metal_common.metal", "canary")).encode("utf-8"),
            str(shader_path("tf_canary.metal", "canary")).encode("utf-8"),
            str(shader_path("tf_transformer_dec.metal", "canary")).encode("utf-8"),
            str(self.tfw_path).encode("utf-8"),
        )
        finish_canary_init(self)


_patches = _dropin.ModelPatches("canary")


def install() -> bool:
    """Attach the shared Canary SDK adapter to the Metal engine."""
    from tinyfused_runtime import _canary

    return _canary.install(_dropin, _patches, BareMetalCanary)


def uninstall() -> None:
    """Restore the class methods owned by the Metal adapter."""
    _patches.uninstall()


__all__ = [
    "BareMetalCanary",
    "CONFIG_FIELDS",
    "CanaryResult",
    "DEC_QUANTS",
    "DEFAULT_MAX_NEW_TOKENS",
    "Decoded",
    "EARLY_STOPPING",
    "Encoded",
    "MAX_BEAMS",
    "PROFILES",
    "build_prompt",
    "detokenize",
    "encoder_frames",
    "install",
    "uninstall",
]
