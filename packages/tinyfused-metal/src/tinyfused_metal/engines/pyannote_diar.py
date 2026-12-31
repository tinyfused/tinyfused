# SPDX-License-Identifier: MIT
"""Bare-Metal pyannote speaker diarization (segmentation-3.0 + WeSpeaker ResNet34)."""

from __future__ import annotations

import ctypes
import json
import pathlib
import threading
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime import _pyannote
from tinyfused_runtime.engines import pyannote_diar as _shared
from tinyfused_runtime.engines._ctypes_wrapper import (
    del_close,
    enter_self,
    exit_close,
    make_close,
)
from tinyfused_runtime.engines.pyannote_diar import (
    _LIB_NAME,
    _STAGE_FEATURES,
    _STAGE_LSTM,
    _STAGE_OUTPUT,
    PyannoteDiarInfo as _PyannoteDiarInfo,
    PyannoteDiarizationBase,
    last_error as _last_error,
)

from tinyfused_metal import _dropin, load_library, shader_path
from tinyfused_metal._native import NativeCalls, native_call
from tinyfused_metal.tfw import default_cache_dir, tfw_sidecar_path, validate_tfw

_LIB_FILE = "libtf_pyannote_diar_metal.dylib"
_LIB_LOCK = threading.Lock()
_LIB_CACHE: dict[str, ctypes.CDLL] = {}

MODE_THROUGHPUT = 0
MODE_UI_GUARD = -2


def _configure_lib(lib: ctypes.CDLL) -> None:
    _shared.configure_pd_lib(lib, is_cuda=False)


def _load_lib(lib_path: pathlib.Path | None = None) -> ctypes.CDLL:
    return _shared.load_pd_lib(
        lib_path,
        lib_file=_LIB_FILE,
        env_var="TINYFUSED_METAL_LIB_DIR",
        backend_label="Metal",
        pkg_file=__file__,
        loader=ctypes.CDLL,
        load_library=load_library,
        configure=_configure_lib,
        cache=_LIB_CACHE,
        lock=_LIB_LOCK,
    )


def _f32p(arr: Any) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _contiguous(value: Any) -> Any:
    return np.ascontiguousarray(value, dtype=np.float32)


def _waveform_batch(waveforms: Any) -> Any:
    return _shared.waveform_batch(waveforms, _contiguous)


class _PyannoteEngine(NativeCalls):
    """Shared handle lifecycle for the two pyannote_diar engine families."""

    _family = -1
    _family_name = ""

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        mode: int = MODE_THROUGHPUT,
        lib_path: str | pathlib.Path | None = None,
    ) -> None:
        self.tfw_path = pathlib.Path(tfw_path)
        if mode not in (MODE_THROUGHPUT, MODE_UI_GUARD):
            raise ValueError(
                f"mode must be {MODE_THROUGHPUT} (throughput) or {MODE_UI_GUARD} (60 Hz UI guard)"
            )
        self.mode = int(mode)
        self._handle: int | None = None
        self._lib = _load_lib(pathlib.Path(lib_path) if lib_path is not None else None)
        validate_tfw(self.tfw_path)
        _shared.load_pyannote_meta(self, tfw_sidecar_path(self.tfw_path))
        msl = str(shader_path("tf_pyannote_diar.metal", _LIB_NAME)).encode("utf-8")
        handle = self._lib.tf_pd_create(msl, str(self.tfw_path).encode("utf-8"))
        _shared.finish_pyannote_init(self, handle)

    __enter__ = enter_self
    __exit__ = exit_close
    close = make_close("tf_pd_destroy")
    __del__ = del_close
    num_frames = _shared.pd_num_frames


class BareMetalPyannoteSegmentation(_PyannoteEngine):
    """PyanNet (pyannote/segmentation-3.0) on bare Metal."""

    _family = 0
    _family_name = "pyannet"

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        mode: int = MODE_THROUGHPUT,
        lib_path: str | pathlib.Path | None = None,
    ) -> None:
        super().__init__(tfw_path, mode=mode, lib_path=lib_path)
        _shared.init_segmentation_attrs(self)

    @classmethod
    def from_pretrained(
        cls,
        model: str | pathlib.Path,
        *,
        cache_dir: str | pathlib.Path | None = None,
        mode: int = MODE_THROUGHPUT,
        lib_path: str | pathlib.Path | None = None,
        force_pack: bool = False,
    ) -> BareMetalPyannoteSegmentation:
        return cls(_pack(model, cache_dir, force_pack), mode=mode, lib_path=lib_path)

    @native_call
    def _run(self, waveforms: Any, stage: int, width: int) -> Any:
        wav = _waveform_batch(waveforms)
        batch, samples = int(wav.shape[0]), int(wav.shape[1])
        frames = int(self._lib.tf_pd_num_frames(self._handle, samples))
        if frames < 1:
            raise ValueError(f"{samples} samples is too short for PyanNet")
        out = np.empty((batch, frames, width), dtype=np.float32)
        ms = ctypes.c_double(0.0)
        rc = self._lib.tf_pd_segment_f32(
            self._handle,
            _f32p(wav),
            batch,
            samples,
            stage,
            self.mode,
            _f32p(out),
            ctypes.byref(ms),
        )
        if rc != 0:
            raise RuntimeError(f"tf_pd_segment_f32 failed: {_last_error(self._lib)}")
        self.last_ms = float(ms.value)
        return out

    __call__ = _shared.seg_call
    sincnet = _shared.seg_sincnet
    lstm = _shared.seg_lstm
    multilabel = _shared.seg_multilabel


class BareMetalPyannoteEmbedding(_PyannoteEngine):
    """WeSpeaker ResNet34 (pyannote/wespeaker-voxceleb-resnet34-LM) on bare Metal."""

    _family = 1
    _family_name = "wespeaker_resnet34"

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        mode: int = MODE_THROUGHPUT,
        lib_path: str | pathlib.Path | None = None,
    ) -> None:
        super().__init__(tfw_path, mode=mode, lib_path=lib_path)
        self.embed_dim = int(self.info.embed_dim)
        self.min_num_samples = int(self.info.min_num_samples)

    @classmethod
    def from_pretrained(
        cls,
        model: str | pathlib.Path = "pyannote/wespeaker-voxceleb-resnet34-LM",
        *,
        cache_dir: str | pathlib.Path | None = None,
        mode: int = MODE_THROUGHPUT,
        lib_path: str | pathlib.Path | None = None,
        force_pack: bool = False,
    ) -> BareMetalPyannoteEmbedding:
        return cls(_pack(model, cache_dir, force_pack), mode=mode, lib_path=lib_path)

    @native_call
    def __call__(self, waveforms: Any, weights: Any = None) -> Any:
        """Embeddings ``[B, S, 256]``; ``weights`` is ``[B, S, F]``, ``[B, F]`` or ``None``."""
        wav = _waveform_batch(waveforms)
        batch, samples = int(wav.shape[0]), int(wav.shape[1])
        mask, speakers, frames = _shared.validate_embed_weights(weights, batch, _contiguous)
        out = np.empty((batch, max(speakers, 1), self.embed_dim), dtype=np.float32)
        ms = ctypes.c_double(0.0)
        rc = self._lib.tf_pd_embed_f32(
            self._handle,
            _f32p(wav),
            batch,
            samples,
            None if mask is None else _f32p(mask),
            speakers,
            frames,
            _STAGE_OUTPUT,
            self.mode,
            _f32p(out),
            ctypes.byref(ms),
        )
        if rc != 0:
            raise RuntimeError(f"tf_pd_embed_f32 failed: {_last_error(self._lib)}")
        self.last_ms = float(ms.value)
        return out

    @native_call
    def fbank(self, waveforms: Any) -> Any:
        """Kaldi log-mel fbank ``[B, T, 80]`` before mean subtraction (stage tap)."""
        wav = _waveform_batch(waveforms)
        batch, samples = int(wav.shape[0]), int(wav.shape[1])
        frames = int(self._lib.tf_pd_num_frames(self._handle, samples))
        if frames < 1:
            raise ValueError(f"{samples} samples is too short for the fbank")
        out = np.empty((batch, frames, int(self.info.feat_dim)), dtype=np.float32)
        ms = ctypes.c_double(0.0)
        rc = self._lib.tf_pd_embed_f32(
            self._handle,
            _f32p(wav),
            batch,
            samples,
            None,
            0,
            0,
            _STAGE_FEATURES,
            self.mode,
            _f32p(out),
            ctypes.byref(ms),
        )
        if rc != 0:
            raise RuntimeError(f"tf_pd_embed_f32 failed: {_last_error(self._lib)}")
        return out


def _pack(
    model: str | pathlib.Path, cache_dir: str | pathlib.Path | None, force: bool
) -> pathlib.Path:
    from tinyfused_metal.packers.pyannote_diar import pack_pyannote_diar_weights

    return _shared.pack_pyannote_model(
        pack_pyannote_diar_weights, default_cache_dir, model, cache_dir, force
    )


class BareMetalPyannoteDiarization(PyannoteDiarizationBase):
    """Stage 1 + Stage 2 on bare Metal, Stage 3 in NumPy: audio in, speaker turns out."""


# ============================================================================
# Stage 3 (pure NumPy host pipeline)
from tinyfused_runtime.engines.pyannote_diar import (
    DiarizationParams,
    SegmentationGeometry,
    agglomerative_clusters,
    aggregate_chunks,
    binarize_turns,
    centroid_linkage,
    chunk_waveform,
    cluster_embeddings,
    diarize,
    embedding_masks,
    fcluster_distance,
    powerset_to_multilabel,
    reconstruct,
    speaker_count,
)
# End of Stage 3
# ============================================================================


_DROPIN = _dropin.ModelPatches("pyannote_diar")


def _load_pyannote_dropin(
    segmenter: Any, embedder: Any
) -> BareMetalPyannoteDiarization:
    from ..packers import pyannote_diar

    return _pyannote.load_pair(
        pyannote_diar,
        BareMetalPyannoteSegmentation,
        BareMetalPyannoteEmbedding,
        BareMetalPyannoteDiarization,
        segmenter,
        embedder,
        device="mps",
    )


def install() -> bool:
    """Accelerate both neural stages of supported pyannote diarization pipelines."""
    return _DROPIN.install(
        (
            "pyannote.audio",
            "Pipeline",
            "from_pretrained",
            _DROPIN.loader(_pyannote.setup(_dropin, _load_pyannote_dropin)),
        )
    )


def uninstall() -> None:
    """Restore the pyannote loader and the original inference stages."""
    _DROPIN.uninstall()
