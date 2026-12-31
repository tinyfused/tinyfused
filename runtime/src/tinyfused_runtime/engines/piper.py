# SPDX-License-Identifier: MIT
"""Shared Piper TTS (VITS HiFi-GAN) ctypes bindings and synthesis logic for CUDA and Metal."""

from __future__ import annotations

import ctypes
import json
import pathlib
from typing import Any, Optional, Tuple

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import bind_signatures, decode_last_error, native_call

_PIPER_BASE_SIGNATURES = {
    "create": ([ctypes.c_char_p] * 4, ctypes.c_void_p),
    "destroy": ([ctypes.c_void_p], None),
    "last_error": ([], ctypes.c_char_p),
    "sample_rate": ([ctypes.c_void_p], ctypes.c_int),
    "hop_length": ([ctypes.c_void_p], ctypes.c_int),
    "audio_ptr": ([ctypes.c_void_p], ctypes.POINTER(ctypes.c_float)),
    "synthesize": (
        [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ],
        ctypes.c_int,
    ),
}

_PIPER_CUDA_SIGNATURES = {
    "device_name": ([ctypes.c_void_p], ctypes.c_char_p),
    "cubin_path": ([ctypes.c_void_p], ctypes.c_char_p),
}


def bind_piper_lib(lib: Any, *, include_cuda_queries: bool = False) -> Any:
    """Bind ``tf_pp_*`` ctypes signatures on ``lib``."""
    sigs = (
        {**_PIPER_BASE_SIGNATURES, **_PIPER_CUDA_SIGNATURES}
        if include_cuda_queries
        else _PIPER_BASE_SIGNATURES
    )
    return bind_signatures(lib, "tf_pp", sigs)


def refuse_multi_speaker(tfw_path: pathlib.Path) -> None:
    """Fail closed on voices the native engine would synthesize unconditioned.

    The bare engine parses ``has_speakers`` but applies no speaker embedding,
    so a multi-speaker voice would produce wrong audio for every speaker.
    """
    meta_path = pathlib.Path(f"{tfw_path}.json")
    if meta_path.exists() and json.loads(meta_path.read_text(encoding="utf-8")).get(
        "has_speakers", False
    ):
        raise NotImplementedError(
            f"{tfw_path.name}: multi-speaker Piper voices are not supported by "
            "the bare engine (no speaker conditioning)"
        )


def dp_noise(ext_dp_noise: Optional[np.ndarray], n_ids: int) -> Optional[np.ndarray]:
    """Pointer to caller duration-predictor noise; native reads 2 * n_ids floats."""
    if ext_dp_noise is None:
        return None
    arr = np.ascontiguousarray(ext_dp_noise, dtype=np.float32).reshape(-1)
    if arr.size != 2 * n_ids:
        raise ValueError(
            f"ext_dp_noise must hold {2 * n_ids} floats (2 per phoneme), got {arr.size}"
        )
    return arr


def _synthesize_core(
    self: Any,
    phoneme_ids: list[int] | np.ndarray,
    noise_scale: float,
    length_scale: float,
    noise_w: float,
    speaker_id: int,
    seed: int,
    lpc: int,
    want_durations: bool,
    ext_dp_noise: Optional[np.ndarray],
) -> Tuple[np.ndarray, Optional[np.ndarray], dict[str, float]]:
    ids_arr = np.ascontiguousarray(phoneme_ids, dtype=np.int32)
    n_ids = int(ids_arr.shape[0])
    if n_ids == 0:
        return (
            np.zeros(0, dtype=np.float32),
            (np.zeros(0, dtype=np.int64) if want_durations else None),
            {"ms_enc_dp": 0.0, "ms_flow": 0.0, "ms_dec": 0.0},
        )

    dur_arr = np.zeros(n_ids, dtype=np.int32) if want_durations else None
    dur_ptr = (
        dur_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        if dur_arr is not None
        else None
    )
    noise_arr = dp_noise(ext_dp_noise, n_ids)
    dp_ptr = None if noise_arr is None else noise_arr.ctypes.data_as(ctypes.c_void_p)

    m1, m2, m3 = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    n_samples = int(
        self.lib.tf_pp_synthesize(
            self.handle,
            ids_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            n_ids,
            ctypes.c_float(noise_scale),
            ctypes.c_float(length_scale),
            ctypes.c_float(noise_w),
            ctypes.c_int(speaker_id),
            ctypes.c_uint64(seed),
            ctypes.c_int(lpc),
            dp_ptr,
            None,  # z noise: native reads T_mel*D floats, unknowable here
            None,
            0,
            dur_ptr,
            ctypes.byref(m1),
            ctypes.byref(m2),
            ctypes.byref(m3),
        )
    )
    if n_samples < 0:
        err = decode_last_error(self.lib, "tf_pp_last_error", "unknown")
        raise RuntimeError(f"tf_pp_synthesize failed: {err}")

    if n_samples == 0:
        audio = np.zeros(0, dtype=np.float32)
    else:
        ptr = self.lib.tf_pp_audio_ptr(self.handle)
        audio = np.ctypeslib.as_array(ptr, shape=(n_samples,)).copy()

    durs_out = (
        (dur_arr.astype(np.int64) * self.hop_length) if dur_arr is not None else None
    )
    return audio, durs_out, {"ms_enc_dp": m1.value, "ms_flow": m2.value, "ms_dec": m3.value}


@native_call
def piper_synthesize_cuda(
    self: Any,
    phoneme_ids: list[int] | np.ndarray,
    noise_scale: float = 0.667,
    length_scale: float = 1.0,
    noise_w: float = 0.8,
    speaker_id: int = 0,
    seed: int = 0,
    lpc: int = 0,
    want_durations: bool = False,
    ext_dp_noise: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], dict[str, float]]:
    """Synthesize one phoneme-id sequence.

    ``lpc`` is the Metal engine's commit-pacing switch; the CUDA kernels ignore it.
    """
    return _synthesize_core(
        self,
        phoneme_ids,
        noise_scale,
        length_scale,
        noise_w,
        speaker_id,
        seed,
        lpc,
        want_durations,
        ext_dp_noise,
    )


@native_call
def piper_synthesize_metal(
    self: Any,
    phoneme_ids: list[int],
    noise_scale: float,
    length_scale: float,
    noise_w: float,
    speaker_id: int = 0,
    seed: int = 0,
    lpc: int = 1,
    want_durations: bool = False,
    ext_dp_noise: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], dict[str, float]]:
    return _synthesize_core(
        self,
        phoneme_ids,
        noise_scale,
        length_scale,
        noise_w,
        speaker_id,
        seed,
        lpc,
        want_durations,
        ext_dp_noise,
    )


def make_piper_voice_loader(hook: Any, handle_cls: type) -> Any:
    """Build ``load_bare_cuda_voice`` / ``load_bare_metal`` with the standard Piper signature."""

    def load_voice(
        model_path: str | pathlib.Path,
        config_path: str | pathlib.Path | None = None,
        use_cuda: bool = False,
        espeak_data_dir: str | pathlib.Path | None = None,
        download_dir: str | pathlib.Path | None = None,
        include_alignments: bool = False,
        *,
        profile: str | None = None,
        lpc: int | None = None,
        lazy_ort: bool | None = None,
        tfw_path: str | pathlib.Path | None = None,
        seed: int | None = None,
    ) -> Any:
        del use_cuda
        return hook.load_voice(
            handle_cls,
            model_path,
            config_path,
            espeak_data_dir,
            download_dir,
            include_alignments,
            engine="piper",
            profile=profile,
            lpc=lpc,
            lazy_ort=lazy_ort,
            tfw_path=tfw_path,
            seed=seed,
        )

    return load_voice
