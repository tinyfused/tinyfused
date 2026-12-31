# SPDX-License-Identifier: MIT OR Apache-2.0
"""Shared DeepFilterNet3 engine logic for 48 kHz mono float32 PCM."""

from __future__ import annotations

import ctypes as C
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import bind_signatures, decode_last_error, make_close, native_call

_F32 = C.POINTER(C.c_float)

_SIGNATURES = {
    "create": ([C.c_char_p, C.c_char_p, C.c_int], C.c_void_p),
    "destroy": ([C.c_void_p], None),
    "last_error": ([], C.c_char_p),
    "enhance": ([C.c_void_p, _F32, C.c_int, C.c_int, _F32], C.c_int),
}


def load_deepfilternet3_lib(
    lib_name: str,
    pkg_file: str | os.PathLike[str],
    loader: Callable[[str], Any],
    lib_path: str | Path | None = None,
) -> Any:
    if lib_path is None:
        lib_path = Path(pkg_file).resolve().parents[1] / "_libs" / lib_name
    lib = loader(os.fspath(lib_path))
    return bind_signatures(lib, "tf_deepfilternet3", _SIGNATURES)


def df3_error(self: Any) -> str:
    return decode_last_error(
        self._lib, "tf_deepfilternet3_last_error", "DeepFilterNet3 failed"
    )


@native_call
def df3_enhance(
    self: Any,
    pcm: Any,
    *,
    sample_rate: int = 48000,
    interactive: bool = False,
) -> np.ndarray:
    """Return delay-compensated PCM of the same length as the input."""
    if sample_rate != self.sample_rate:
        raise ValueError("DeepFilterNet3 requires 48000 Hz PCM")
    samples = np.asarray(pcm)
    if samples.ndim != 1 or samples.dtype.kind not in "fiu":
        raise ValueError("DeepFilterNet3 expects a one-dimensional real PCM array")
    if samples.size > np.iinfo(np.int32).max - 128:
        raise ValueError("DeepFilterNet3 PCM clip is too large")
    samples = np.require(samples, dtype=np.float32, requirements=["C", "A"])
    if not np.isfinite(samples).all():
        raise ValueError("DeepFilterNet3 PCM must be finite")
    output = np.empty(samples.shape, dtype=np.float32)
    status = self._lib.tf_deepfilternet3_enhance(
        self._handle,
        samples.ctypes.data_as(_F32),
        samples.size,
        int(bool(interactive)),
        output.ctypes.data_as(_F32),
    )
    if status:
        raise RuntimeError(self._error())
    return output


df3_close = make_close("tf_deepfilternet3_destroy")


def load_deepfilter_dropin(
    model: Any,
    config: Path,
    *,
    cached_state_pack: Callable[..., Path],
    pack_fn: Callable[..., Path],
    version: Any,
    engine_cls: type[Any],
    use_cuda_device: bool,
) -> Any:
    signature = config.read_text(encoding="utf-8")
    packed = cached_state_pack(
        "deepfilternet3",
        model.state_dict(),
        signature,
        lambda state, path: pack_fn(state, path, config=config),
        version=version,
    )
    if use_cuda_device:
        device = next(model.parameters()).device
        index = device.index if device.type == "cuda" else 0
        return engine_cls(packed, device_id=index)
    return engine_cls(packed)


def make_deepfilternet3_from_checkpoint(pack_fn: Any) -> Any:
    @classmethod
    def from_checkpoint(
        cls: type[Any],
        source: Any,
        tfw_path: str | Path,
        *,
        config: Any = None,
        **kwargs: Any,
    ) -> Any:
        return cls(pack_fn(source, tfw_path, config=config), **kwargs)

    return from_checkpoint
