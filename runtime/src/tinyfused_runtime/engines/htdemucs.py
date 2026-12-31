# SPDX-License-Identifier: MIT
"""Shared HTDemucs v4 ctypes bindings and separation logic for CUDA and Metal."""

from __future__ import annotations

import ctypes as C
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import CTypesABI, make_raise_native, native_call

_HANDLE = C.c_void_p

_COMMON_SIGNATURES = {
    "create": ([C.c_char_p, C.c_char_p, C.c_int], _HANDLE),
    "destroy": ([_HANDLE], None),
    "last_error": ([], C.c_char_p),
}


def bind_htdemucs_lib(lib: Any, *, has_cufft_dc: bool) -> Any:
    """Bind ``tf_htdemucs_*`` ctypes signatures on ``lib``."""
    sep_args = (
        [_HANDLE, _HANDLE, C.c_int, C.c_int, C.c_int, _HANDLE]
        if has_cufft_dc
        else [_HANDLE, _HANDLE, C.c_int, C.c_int, _HANDLE]
    )
    return CTypesABI(
        "tf_htdemucs", {**_COMMON_SIGNATURES, "separate": (sep_args, C.c_int)}
    ).bind(lib)


def validate_htdemucs_meta(
    meta: dict[str, Any],
    packer_format: str,
    sources: Sequence[str],
    config_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    if meta.get("format") != packer_format or meta.get("source_names") != list(sources):
        raise ValueError("Expected HTDemucs four-stem weights")
    if not isinstance(meta.get("config"), dict):
        raise ValueError("Missing HTDemucs weights configuration")  # noqa: TRY004 - invalid manifest contents
    return config_fn(meta["config"])


htdemucs_raise_native = make_raise_native(
    "tf_htdemucs_last_error", "HTDemucs GPU call failed"
)


def _run_htdemucs_separate(
    self: Any,
    stereo: Any,
    sampling_rate: int,
    interactive: bool | None,
    cufft_dc: bool | None,
) -> np.ndarray:
    expected_sr = self.sample_rate
    if sampling_rate != expected_sr:
        raise ValueError(f"HTDemucs requires {expected_sr} Hz stereo PCM")
    pcm = np.ascontiguousarray(stereo, dtype=np.float32)
    if (
        pcm.ndim != 2
        or pcm.shape[0] != 2
        or not 1 <= pcm.shape[1] <= 2**31 - 1
        or not np.isfinite(pcm).all()
    ):
        raise ValueError("Expected nonempty finite stereo PCM of shape [2, samples]")
    length = pcm.shape[1]
    stems = np.empty((len(self.sources), 2, length), dtype=np.float32)
    mode = self.interactive if interactive is None else bool(interactive)
    if cufft_dc is None:
        rc = self._lib.tf_htdemucs_separate(
            self._handle, pcm.ctypes.data, length, int(mode), stems.ctypes.data
        )
    else:
        rc = self._lib.tf_htdemucs_separate(
            self._handle,
            pcm.ctypes.data,
            length,
            int(mode),
            int(cufft_dc),
            stems.ctypes.data,
        )
    if rc:
        self._raise_native()
    return stems


def make_htdemucs_methods(
    *,
    model_id: str,
    sample_rate: int,
    pack_weights_fn: Callable[[str | Path, str | Path | None], Path],
    has_cufft_dc: bool,
) -> dict[str, Any]:
    @classmethod
    def from_pretrained(
        cls: type[Any],
        model: str | Path = model_id,
        *,
        tfw_path: str | Path | None = None,
        **kwargs: Any,
    ) -> Any:
        return cls(pack_weights_fn(model, tfw_path), **kwargs)

    if has_cufft_dc:

        @native_call
        def separate(
            self: Any,
            stereo: Any,
            *,
            sampling_rate: int = sample_rate,
            interactive: bool | None = None,
            cufft_dc: bool = False,
        ) -> np.ndarray:
            """Return float32 stems of shape `[4, 2, samples]` for `[2, samples]` PCM.

            ``cufft_dc`` adds the alternating term that some cuFFT plans make of an
            imaginary DC bin. An inverse FFT of a real signal has no such term.
            """
            return _run_htdemucs_separate(
                self, stereo, sampling_rate, interactive, cufft_dc
            )

    else:

        @native_call
        def separate(  # type: ignore[misc]
            self: Any,
            stereo: Any,
            *,
            sampling_rate: int = sample_rate,
            interactive: bool | None = None,
        ) -> np.ndarray:
            """Return float32 stems of shape `[4, 2, samples]` for `[2, samples]` PCM."""
            return _run_htdemucs_separate(
                self, stereo, sampling_rate, interactive, None
            )

    return {
        "from_pretrained": from_pretrained,
        "_raise_native": htdemucs_raise_native,
        "separate": separate,
    }


def htdemucs_checkpoint_options(model: Any) -> dict[str, Any]:
    init_args, options = model._init_args_kwargs
    if len(init_args) > 1:
        raise ValueError("unsupported positional HTDemucs checkpoint options")
    return dict(options, sources=tuple(model.sources), segment=model.segment)
