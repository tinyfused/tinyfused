# SPDX-License-Identifier: MIT
"""Zero-PyTorch bare-CUDA engine for NVIDIA Canary 1B speech recognition and translation."""

from __future__ import annotations

import ctypes
import json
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

from tinyfused_cuda import _dropin, load_library
from tinyfused_cuda._native import NativeCalls, native_call
from tinyfused_cuda.packers.canary import CANARY_LANGUAGES, pack_canary_weights
from tinyfused_cuda.tfw import default_cache_dir, tfw_sidecar_path, validate_tfw

from .._suite import cdll

_SO = "libtf_canary_cuda.so"
_LIB_LOCK = threading.Lock()
_LIB: ctypes.CDLL | None = None

# profile -> decoder steps per CUDA Graph replay (the host reads the 64-byte DecState header
# between replays). Smaller batches stop sooner after EOS; larger ones amortise the sync.
PROFILES: dict[str, int] = {"interactive": 8, "throughput": 32}


def _configure_lib(lib: ctypes.CDLL) -> None:
    configure_canary_lib(lib, cuda=True)


_LIB_CACHE: dict[str, ctypes.CDLL] = {}


def _load_lib() -> ctypes.CDLL:
    """Load the engine library once: registered suite entry first, then env / ``_libs``."""
    global _LIB
    if _LIB is not None:
        return _LIB
    _LIB = load_cached_lib(
        None,
        engine="canary",
        lib_name=_SO,
        env_var="TINYFUSED_CUDA_LIB_DIR",
        backend_label="CUDA",
        pkg_file=__file__,
        loader=cdll,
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
    return feature_matrix(features, cuda=True)


@attach_methods(
    make_canary_methods(
        cuda=True,
        languages=CANARY_LANGUAGES,
        pack_weights_fn=pack_canary_weights,
        default_cache_dir_fn=default_cache_dir,
    ),
    destroy_fn="tf_cn_destroy",
)
class BareCudaCanary(NativeCalls):
    """Thread-safe native handle around ``libtf_canary_cuda.so``."""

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
        self.steps_per_batch = PROFILES[profile]
        validate_tfw(self.tfw_path)
        load_canary_sidecar(self, tfw_sidecar_path(self.tfw_path))
        # None: the native core resolves tf_canary_cuda.cuh / tf_transformer_dec_cuda.cuh itself
        # (TF_CUDA_SHADER_DIR, the wheel's _shaders/ or the repository native/ tree).
        self._handle: int | None = self._lib.tf_cn_create(
            None, None, str(self.tfw_path).encode("utf-8")
        )
        finish_canary_init(self)

    @native_call
    def audit_kernels(self) -> tuple[int, dict[str, dict[str, int]]]:
        """Return ``(max local bytes, per-kernel regs / local / shared)`` of the engine kernels."""
        buf = ctypes.create_string_buffer(16384)
        max_local = int(self._lib.tf_cn_audit_kernels(self._handle, buf, len(buf)))
        if max_local < 0:
            raise RuntimeError(f"tf_cn_audit_kernels failed: {_last_error(self._lib)}")
        info: dict[str, dict[str, int]] = json.loads(buf.value.decode("utf-8"))
        return max_local, info

    @native_call
    def bf12_stats(self) -> dict[str, int]:
        """BF12 planes built at load: matrices, FP16 escapes and device bytes."""
        mats, esc, nbytes = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_longlong(0)
        ready = self._lib.tf_cn_bf12_stats(
            self._handle, ctypes.byref(mats), ctypes.byref(esc), ctypes.byref(nbytes)
        )
        return {
            "ready": int(ready),
            "matrices": mats.value,
            "escapes": esc.value,
            "bytes": int(nbytes.value),
        }


_patches = _dropin.ModelPatches("canary")


def install() -> bool:
    """Enable Canary acceleration for future SDK loads."""
    from tinyfused_runtime import _canary

    return _canary.install(_dropin, _patches, BareCudaCanary)


def uninstall() -> None:
    """Restore the Canary SDK loader and live instances."""
    _patches.uninstall()


__all__ = [
    "BareCudaCanary",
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
