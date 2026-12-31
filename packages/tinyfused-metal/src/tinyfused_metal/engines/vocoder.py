# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper and drop-in hook for Bare-Metal Neural Vocoders (Vocos + BigVGAN)."""

from __future__ import annotations

import ctypes
import json
import pathlib
from functools import partial
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime import _vocoder

from tinyfused_metal import _dropin, load_library
from tinyfused_metal._dropin import ModelPatches, cached_pack, snapshot_path
from tinyfused_metal._native import NativeCalls, native_call, native_close
from tinyfused_metal.tfw import validate_tfw

# The handles themselves: the id of a freed handle can come back on a new one.
_BOUND_LIBS: set[ctypes.CDLL] = set()


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    lib = load_library("vocoder", pathlib.Path(lib_path) if lib_path is not None else None)
    if lib not in _BOUND_LIBS:
        lib.tf_vocoder_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        lib.tf_vocoder_create.restype = ctypes.c_void_p
        lib.tf_vocoder_destroy.argtypes = [ctypes.c_void_p]
        lib.tf_vocoder_destroy.restype = None
        lib.tf_vocoder_last_error.argtypes = []
        lib.tf_vocoder_last_error.restype = ctypes.c_char_p
        lib.tf_vocoder_forward_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.tf_vocoder_forward_f32.restype = ctypes.c_int
        lib.tf_vocoder_reserve.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.tf_vocoder_reserve.restype = ctypes.c_int
        lib.tf_vocoder_decode_buffers.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.tf_vocoder_decode_buffers.restype = ctypes.c_int
        _BOUND_LIBS.add(lib)
    return lib


class BareMetalVocoder(NativeCalls):
    """Unified Bare-Metal Vocos & BigVGAN vocoder engine."""

    device_type = "mps"
    dtypes = ("torch.float32",)

    def __init__(self, tfw_path: str | pathlib.Path, lib_path: str | pathlib.Path | None = None) -> None:
        self.tfw_path = pathlib.Path(tfw_path)
        self._meta = json.loads(pathlib.Path(f"{self.tfw_path}.json").read_text(encoding="utf-8"))
        self.config: dict[str, Any] = self._meta["config"]
        self.mode = int(self.config["mode"])
        self.in_c = int(self.config["in_c"])
        self.pad_mode = int(self.config.get("pad_mode", 0))
        self._lib = _load_lib(lib_path)
        validate_tfw(self.tfw_path)
        self._handle = self._lib.tf_vocoder_create(None, str(self.tfw_path).encode())
        if not self._handle:
            err = self._lib.tf_vocoder_last_error()
            raise RuntimeError(f"tf_vocoder_create failed: {err.decode() if err else 'unknown'}")
        self.last_ms = 0.0

    @native_close
    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.tf_vocoder_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def out_len_for(self, t_len: int) -> int:
        if self.mode == 0:
            return (t_len if self.pad_mode == 1 else t_len - 1) * int(self.config["hop"])
        up = 1
        for r in self.config["up_rates"]:
            up *= int(r)
        return t_len * up

    @native_call
    def decode(self, mel_ntc: np.ndarray) -> np.ndarray:
        """Synthesize waveform `[B, T_wav]` FP32 from mel/features `[B, T, C]` FP32."""
        arr = np.ascontiguousarray(mel_ntc, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        B, T, _ = arr.shape
        wav = np.empty((B, self.out_len_for(T)), dtype=np.float32)
        out_len = ctypes.c_int(0)
        ms = ctypes.c_double(0.0)
        rc = self._lib.tf_vocoder_forward_f32(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            B, T,
            wav.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(out_len),
            ctypes.byref(ms),
        )
        if rc != 0:
            err = self._lib.tf_vocoder_last_error()
            raise RuntimeError(f"tf_vocoder_forward_f32 failed: {err.decode() if err else rc}")
        self.last_ms = float(ms.value)
        return wav[:, : out_len.value]

    @native_call
    def has_room(self, b_sz: int, t_len: int) -> bool:
        """Whether the GPU has the memory for a call of :meth:`decode_tensors`. It is taken here."""
        return bool(self._lib.tf_vocoder_reserve(self._handle, int(b_sz), int(t_len)))

    @native_call
    def decode_tensors(self, torch: Any, features: Any, out: Any) -> None:
        """Decode features ``[B, C, T]`` into samples, both contiguous FP32 tensors on the GPU."""
        # The storage of a tensor on this device is its MTLBuffer. No earlier work on these buffers may be left.
        torch.mps.synchronize()
        x, y = ((t.untyped_storage().data_ptr(), t.storage_offset() * t.element_size()) for t in (features, out))
        if self._lib.tf_vocoder_decode_buffers(self._handle, *x, int(features.shape[0]), int(features.shape[2]), *y) != 0:
            err = self._lib.tf_vocoder_last_error()
            raise RuntimeError(f"tf_vocoder_decode_buffers failed: {err.decode() if err else 'unknown'}")


_patches = ModelPatches("vocoder")


def _load_dropin(ref: Any, model: Any, options: dict[str, Any]) -> BareMetalVocoder:
    from ..packers.vocoder import PACK_VERSION, pack_hf_vocos

    source = snapshot_path(ref, model, options)

    def pack(_source: pathlib.Path, staged: pathlib.Path) -> pathlib.Path:
        return pack_hf_vocos(model, staged)

    variant = _vocoder.pack_variant(source, model)
    return BareMetalVocoder(cached_pack("vocoder", source, pack, variant=variant, version=PACK_VERSION))


def install() -> bool:
    """Accelerate ``vocos.Vocos`` neural vocoder models on Metal."""
    setup = partial(_vocoder.setup, _dropin, _load_dropin)
    return _patches.install(("vocos", "Vocos", "from_pretrained", _patches.loader(setup, matches=_vocoder.matches_model)))


def uninstall() -> None:
    """Restore upstream ``vocos.Vocos`` loaders and release native handles."""
    _patches.uninstall()
