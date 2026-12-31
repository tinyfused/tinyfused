# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper for the bare-CUDA ``phonon_tts`` engine."""

from __future__ import annotations

import ctypes
import pathlib
import threading

from tinyfused_runtime.engines import phonon_tts as _shared
from tinyfused_runtime.engines._ctypes_wrapper import del_close, enter_self, exit_close
# Tokenizer (pure Python)
from tinyfused_runtime.engines.phonon_tts import (
    DEFAULT_MODEL_ID,
    PRECISIONS,
    PhononTokenizer,
    StepResult,
    last_error as _last_error,
    onig_to_python,
)

# Native library

from tinyfused_cuda import _dropin, load_library, shader_path
from tinyfused_cuda._native import NativeCalls, native_call
from tinyfused_cuda.tfw import default_cache_dir, validate_tfw

from .._suite import cdll

_LIB_NAME = "libtf_phonon_tts_cuda.so"
_LIB_LOCK = threading.Lock()
_LIB_CACHE: dict[str, ctypes.CDLL] = {}


class _PhononInfo(ctypes.Structure):
    """Exact mirror of ``struct PhononInfo`` in ``tf_phonon_tts_engine.cpp``."""

    _fields_ = [
        ("d_model", ctypes.c_int32),
        ("num_layers", ctypes.c_int32),
        ("vocab_size", ctypes.c_int32),
        ("latent_dim", ctypes.c_int32),
        ("voice_dim", ctypes.c_int32),
        ("default_voice_frames", ctypes.c_int32),
        ("frame_size", ctypes.c_int32),
        ("sample_rate", ctypes.c_int32),
        ("max_ctx", ctypes.c_int32),
        ("max_chunk_frames", ctypes.c_int32),
        ("precision", ctypes.c_int32),
        ("bf12_matrices", ctypes.c_int32),
        ("audio_bos_token_id", ctypes.c_int32),
        ("graphs", ctypes.c_int32),
        ("frame_kernels", ctypes.c_int32),
        ("max_local_bytes", ctypes.c_int32),
        ("graph_launches", ctypes.c_int32),
        ("pad0", ctypes.c_int32),
        ("eos_threshold", ctypes.c_float),
        ("temperature", ctypes.c_float),
    ]


def _configure_lib(lib: ctypes.CDLL) -> None:
    _shared.configure_phonon_lib(
        lib, info_type=_PhononInfo, has_device_id=True, has_graphs=True
    )


def _load_lib(lib_path: pathlib.Path | None = None) -> ctypes.CDLL:
    return _shared.load_phonon_lib(
        lib_path,
        lib_name=_LIB_NAME,
        env_var="TINYFUSED_CUDA_LIB_DIR",
        backend_label="CUDA",
        pkg_file=__file__,
        loader=cdll,
        load_library=load_library,
        configure=_configure_lib,
        cache=_LIB_CACHE,
        lock=_LIB_LOCK,
    )


class BareCudaPhononTTS(NativeCalls):
    """Bare-CUDA 24 kHz streaming TTS for ``gradium/phonon-31m-en``."""

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        precision: str = "bf12",
        max_ctx: int = 1024,
        lib_path: str | pathlib.Path | None = None,
        device_id: int = 0,
        graphs: bool = True,
    ) -> None:
        if precision not in PRECISIONS:
            raise ValueError(
                f"precision must be one of {sorted(PRECISIONS)}, got {precision!r}"
            )
        self.tfw_path = pathlib.Path(tfw_path)
        self._handle: int | None = None
        self._lib = _load_lib(pathlib.Path(lib_path) if lib_path is not None else None)
        self._meta = validate_tfw(self.tfw_path)
        _shared.init_phonon_tokenizer(self)
        cuh = str(shader_path("tf_phonon_tts_cuda.cuh", "phonon_tts")).encode("utf-8")
        handle = self._lib.tf_phonon_create(
            cuh,
            str(self.tfw_path).encode("utf-8"),
            PRECISIONS[precision],
            int(max_ctx),
            int(device_id),
        )
        if not handle:
            raise RuntimeError(f"tf_phonon_create failed: {_last_error(self._lib)}")
        self._handle = int(handle)
        info = _PhononInfo()
        if self._lib.tf_phonon_get_info(self._handle, ctypes.byref(info)) != 0:
            self.close()
            raise RuntimeError(f"tf_phonon_get_info failed: {_last_error(self._lib)}")
        _shared.init_phonon_info(self, info, precision)
        self.frame_kernels = int(info.frame_kernels)
        self.max_local_bytes = int(info.max_local_bytes)
        self.device_id = int(device_id)
        self.graphs = True
        self.set_graphs(graphs)

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_dir: str | pathlib.Path = DEFAULT_MODEL_ID,
        *,
        cache_dir: str | pathlib.Path | None = None,
        precision: str = "bf12",
        max_ctx: int = 1024,
        lib_path: str | pathlib.Path | None = None,
        device_id: int = 0,
        graphs: bool = True,
        force_pack: bool = False,
    ) -> BareCudaPhononTTS:
        tfw = _shared.pack_phonon_pretrained(
            "tinyfused_cuda.packers.phonon_tts", model_id_or_dir, cache_dir, default_cache_dir, force_pack
        )
        return cls(
            tfw, precision=precision, max_ctx=max_ctx, lib_path=lib_path,
            device_id=device_id, graphs=graphs,
        )

    @native_call
    def set_graphs(self, enabled: bool) -> None:
        """Replay frame steps as CUDA Graphs (default) or launch the same kernels eagerly."""
        if self._lib.tf_phonon_set_graphs(self._handle, 1 if enabled else 0) != 0:
            raise RuntimeError(f"tf_phonon_set_graphs failed: {_last_error(self._lib)}")
        self.graphs = bool(enabled)

    @property
    @native_call
    def graph_launches(self) -> int:
        """Frame steps served by CUDA Graph launches since the engine was created."""
        info = _PhononInfo()
        if self._lib.tf_phonon_get_info(self._handle, ctypes.byref(info)) != 0:
            raise RuntimeError(f"tf_phonon_get_info failed: {_last_error(self._lib)}")
        return int(info.graph_launches)

    __enter__ = enter_self
    __exit__ = exit_close
    close = _shared.phonon_close
    __del__ = del_close
    tokenize = _shared.phonon_tokenize
    frames_after_eos = _shared.phonon_frames_after_eos
    max_frames = _shared.phonon_max_frames
    _voice_array = _shared.phonon_voice_array
    prefill = _shared.phonon_prefill
    step = _shared.phonon_step
    generate_latents = _shared.phonon_generate_latents
    reset_decoder = _shared.phonon_reset_decoder
    decode_latents = _shared.phonon_decode_latents
    stream = _shared.phonon_stream
    _start = _shared.phonon_start
    synthesize = _shared.phonon_synthesize


_patches = _dropin.ModelPatches("phonon_tts")


def install() -> bool:
    """Enable deterministic generation on supported Phonon models."""
    from tinyfused_runtime import _phonon_tts

    return _phonon_tts.install(_dropin, _patches, BareCudaPhononTTS)


def uninstall() -> None:
    """Remove loader and instance hooks."""
    _patches.uninstall()


__all__ = [
    "BareCudaPhononTTS",
    "DEFAULT_MODEL_ID",
    "PRECISIONS",
    "PhononTokenizer",
    "StepResult",
    "install",
    "onig_to_python",
    "uninstall",
]
