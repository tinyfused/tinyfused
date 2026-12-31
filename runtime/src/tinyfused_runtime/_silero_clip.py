# SPDX-License-Identifier: MIT
"""Shared host ABI for independent Silero clips."""

import ctypes as C
from typing import Any


def predict(
    lib: Any, handle: Any, audio: Any, sampling_rate: int, size: int, mode: int
) -> tuple[Any, Any]:
    import numpy as np  # type: ignore[import-not-found]

    scores = np.empty((1, (audio.size + size - 1) // size), dtype=np.float32)
    state = np.empty((2, 1, 128), dtype=np.float32)
    fn = lib.tf_silero_vad_predict_clip
    fn.argtypes = [
        C.c_void_p,
        C.c_void_p,
        C.c_size_t,
        C.c_int,
        C.c_int,
        C.c_void_p,
        C.c_void_p,
    ]
    fn.restype = C.c_int
    if fn(
        handle,
        audio.ctypes.data,
        audio.size,
        sampling_rate,
        mode,
        scores.ctypes.data,
        state.ctypes.data,
    ):
        raise RuntimeError(
            lib.tf_silero_vad_last_error().decode("utf-8", errors="replace")
        )
    return scores, state
