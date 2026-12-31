# SPDX-License-Identifier: MIT
"""Bare-CUDA pyannote speaker diarization (segmentation-3.0 + WeSpeaker ResNet34)."""

from __future__ import annotations

import ctypes
import json
import pathlib
import sys
import threading
import warnings
from functools import partial
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime import _pyannote
from tinyfused_runtime._env import resolve_weight_quant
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
    follows_streams as _follows,
    last_error as _last_error,
)

from tinyfused_cuda._native import NativeCalls, native_call
from tinyfused_cuda.tfw import default_cache_dir, tfw_sidecar_path, validate_tfw

from .. import _dropin
from .._suite import cdll

_LIB_FILE = "libtf_pyannote_diar_cuda.so"
_SHADER_FILE = "tf_pyannote_diar_cuda.cuh"
_LIB_LOCK = threading.Lock()
_LIB_CACHE: dict[str, ctypes.CDLL] = {}

MODE_GRAPH = 0
MODE_EAGER = 1
_NO_STREAM = -1
EMBEDDING_QUANT = {"auto": "auto", "fp32": "fp32", "fp16": "fp16"}


def _configure_lib(lib: ctypes.CDLL) -> None:
    _shared.configure_pd_lib(lib, is_cuda=True)


def _load_lib(lib_path: pathlib.Path | None = None) -> ctypes.CDLL:
    from tinyfused_cuda import load_library

    return _shared.load_pd_lib(
        lib_path,
        lib_file=_LIB_FILE,
        env_var="TINYFUSED_CUDA_LIB_DIR",
        backend_label="CUDA",
        pkg_file=__file__,
        loader=cdll,
        load_library=load_library,
        configure=_configure_lib,
        cache=_LIB_CACHE,
        lock=_LIB_LOCK,
    )


def _shader() -> bytes:
    from tinyfused_cuda import shader_path

    try:
        return str(shader_path(_SHADER_FILE, _LIB_NAME)).encode("utf-8")
    except FileNotFoundError:
        return b""


def _on_card(value: Any) -> bool:
    return bool(getattr(value, "is_cuda", False))


def _f32p(arr: Any) -> Any:
    if _on_card(arr):
        return ctypes.cast(arr.data_ptr(), ctypes.POINTER(ctypes.c_float))
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _contiguous(value: Any) -> Any:
    if _on_card(value):
        return value.detach().float().contiguous()
    return np.ascontiguousarray(value, dtype=np.float32)


def _results(
    device: int,
    source: Any,
    shape: tuple[int, ...],
    mask: Any = None,
    follows: bool = True,
) -> tuple[Any, int]:
    given = [source] if mask is None else [source, mask]
    cards = {x.device for x in given if _on_card(x)}
    if not cards:
        return np.empty(shape, dtype=np.float32), _NO_STREAM
    torch = sys.modules["torch"]
    if _on_card(source):
        out = torch.empty(shape, dtype=torch.float32, device=source.device)
    else:
        out = np.empty(shape, dtype=np.float32)
    streams = [torch.cuda.current_stream(card) for card in cards]
    here = all(map(_on_card, given)) and [card.index for card in cards] == [device]
    if follows and here:
        return out, int(streams[0].cuda_stream)
    for stream in streams:
        stream.synchronize()
    return out, _NO_STREAM


def _waveform_batch(waveforms: Any) -> Any:
    return _shared.waveform_batch(waveforms, _contiguous)


def _prepare_frame_out(
    engine: Any, waveforms: Any, width: int, err_noun: str
) -> tuple[Any, int, int, Any, int]:
    wav = _waveform_batch(waveforms)
    batch, samples = int(wav.shape[0]), int(wav.shape[1])
    frames = int(engine._lib.tf_pd_num_frames(engine._handle, samples))
    if frames < 1:
        raise ValueError(f"{samples} samples is too short for {err_noun}")
    out, stream = _results(
        engine.device_id, wav, (batch, frames, width), follows=engine._follows
    )
    return wav, batch, samples, out, stream


class _PyannoteEngine(NativeCalls):
    """Shared handle lifecycle for the two pyannote_diar engine families."""

    _family = -1
    _family_name = ""

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        mode: int = MODE_GRAPH,
        device_id: int = 0,
        lib_path: str | pathlib.Path | None = None,
    ) -> None:
        self.tfw_path = pathlib.Path(tfw_path)
        if mode not in (MODE_GRAPH, MODE_EAGER):
            raise ValueError(
                f"mode must be {MODE_GRAPH} (CUDA Graph replay) or {MODE_EAGER} (eager launches)"
            )
        self.mode = int(mode)
        self.device_id = int(device_id)
        self._handle: int | None = None
        self._lib = _load_lib(pathlib.Path(lib_path) if lib_path is not None else None)
        self._follows = _follows(self._lib)
        validate_tfw(self.tfw_path)
        _shared.load_pyannote_meta(self, tfw_sidecar_path(self.tfw_path))
        handle = self._lib.tf_pd_create(
            _shader(), str(self.tfw_path).encode("utf-8"), self.device_id
        )
        _shared.finish_pyannote_init(self, handle)

    __enter__ = enter_self
    __exit__ = exit_close
    close = make_close("tf_pd_destroy")
    __del__ = del_close
    num_frames = _shared.pd_num_frames

    @native_call
    def _call(self, name: str, stream: int, *args: Any) -> float:
        ms = ctypes.c_double(0.0)
        if self._follows:
            call, last = getattr(self._lib, f"{name}_ex"), (stream,)
        else:
            call, last = getattr(self._lib, name), ()
        if call(self._handle, *args, ctypes.byref(ms), *last) != 0:
            raise RuntimeError(f"{name} failed: {_last_error(self._lib)}")
        return float(ms.value)

    @native_call
    def audit_kernels(self) -> tuple[int, dict[str, Any]]:
        """(largest per-thread local frame in bytes, per-kernel register/local/shared usage)."""
        buf = ctypes.create_string_buffer(8192)
        worst = int(self._lib.tf_pd_audit_kernels(self._handle, buf, len(buf)))
        if worst < 0:
            raise RuntimeError(f"tf_pd_audit_kernels failed: {_last_error(self._lib)}")
        report: dict[str, Any] = json.loads(buf.value.decode("utf-8"))
        return worst, report


class BareCudaPyannoteSegmentation(_PyannoteEngine):
    """PyanNet (pyannote/segmentation-3.0) on bare CUDA."""

    _family = 0
    _family_name = "pyannet"

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        mode: int = MODE_GRAPH,
        device_id: int = 0,
        lib_path: str | pathlib.Path | None = None,
    ) -> None:
        super().__init__(tfw_path, mode=mode, device_id=device_id, lib_path=lib_path)
        _shared.init_segmentation_attrs(self)

    @classmethod
    def from_pretrained(
        cls,
        model: str | pathlib.Path,
        *,
        cache_dir: str | pathlib.Path | None = None,
        mode: int = MODE_GRAPH,
        device_id: int = 0,
        lib_path: str | pathlib.Path | None = None,
        force_pack: bool = False,
    ) -> BareCudaPyannoteSegmentation:
        return cls(
            _pack(model, cache_dir, force_pack),
            mode=mode,
            device_id=device_id,
            lib_path=lib_path,
        )

    @native_call
    def _run(self, waveforms: Any, stage: int, width: int) -> Any:
        wav, batch, samples, out, stream = _prepare_frame_out(
            self, waveforms, width, "PyanNet"
        )
        self.last_ms = self._call(
            "tf_pd_segment_f32",
            stream,
            _f32p(wav),
            batch,
            samples,
            stage,
            self.mode,
            _f32p(out),
        )
        return out

    __call__ = _shared.seg_call
    sincnet = _shared.seg_sincnet
    lstm = _shared.seg_lstm
    multilabel = _shared.seg_multilabel


class BareCudaPyannoteEmbedding(_PyannoteEngine):
    """WeSpeaker ResNet34 (pyannote/wespeaker-voxceleb-resnet34-LM) on bare CUDA."""

    _family = 1
    _family_name = "wespeaker_resnet34"

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        mode: int = MODE_GRAPH,
        device_id: int = 0,
        lib_path: str | pathlib.Path | None = None,
        quant: str | None = None,
    ) -> None:
        self.quant = resolve_weight_quant("pyannote_diar", quant, EMBEDDING_QUANT)
        super().__init__(tfw_path, mode=mode, device_id=device_id, lib_path=lib_path)
        if self.quant == "fp16" and not self.info.has_half:
            warnings.warn(
                "pyannote_diar: FP16 needs 61 KiB of shared memory per block, 85 from Ampere on, which this GPU "
                "does not have. The speaker network runs in FP32.",
                stacklevel=2,
            )
        if self.quant != "fp32":
            self.quant = "fp16" if self.info.has_half else "fp32"
        self.embed_dim = int(self.info.embed_dim)
        self.min_num_samples = int(self.info.min_num_samples)

    @classmethod
    def from_pretrained(
        cls,
        model: str | pathlib.Path = "pyannote/wespeaker-voxceleb-resnet34-LM",
        *,
        cache_dir: str | pathlib.Path | None = None,
        mode: int = MODE_GRAPH,
        device_id: int = 0,
        lib_path: str | pathlib.Path | None = None,
        force_pack: bool = False,
        quant: str | None = None,
    ) -> BareCudaPyannoteEmbedding:
        return cls(
            _pack(model, cache_dir, force_pack),
            mode=mode,
            device_id=device_id,
            lib_path=lib_path,
            quant=quant,
        )

    @native_call
    def __call__(self, waveforms: Any, weights: Any = None) -> Any:
        """Embeddings ``[B, S, 256]``; ``weights`` is ``[B, S, F]``, ``[B, F]`` or ``None``."""
        wav = _waveform_batch(waveforms)
        batch, samples = int(wav.shape[0]), int(wav.shape[1])
        mask, speakers, frames = _shared.validate_embed_weights(weights, batch, _contiguous)
        out, stream = _results(
            self.device_id,
            wav,
            (batch, max(speakers, 1), self.embed_dim),
            mask,
            self._follows,
        )
        self.last_ms = self._call(
            "tf_pd_embed_f32",
            stream,
            _f32p(wav),
            batch,
            samples,
            None if mask is None else _f32p(mask),
            speakers,
            frames,
            _STAGE_OUTPUT,
            self.mode,
            self.quant == "fp16",
            _f32p(out),
        )
        return out

    @native_call
    def fbank(self, waveforms: Any) -> Any:
        """Kaldi log-mel fbank ``[B, T, 80]`` before mean subtraction (stage tap)."""
        wav, batch, samples, out, stream = _prepare_frame_out(
            self, waveforms, int(self.info.feat_dim), "the fbank"
        )
        self._call(
            "tf_pd_embed_f32",
            stream,
            _f32p(wav),
            batch,
            samples,
            None,
            0,
            0,
            _STAGE_FEATURES,
            self.mode,
            0,
            _f32p(out),
        )
        return out


def _pack(
    model: str | pathlib.Path, cache_dir: str | pathlib.Path | None, force: bool
) -> pathlib.Path:
    from tinyfused_cuda.packers.pyannote_diar import pack_pyannote_diar_weights

    return _shared.pack_pyannote_model(
        pack_pyannote_diar_weights, default_cache_dir, model, cache_dir, force
    )


class BareCudaPyannoteDiarization(PyannoteDiarizationBase):
    """Stage 1 + Stage 2 on bare CUDA, Stage 3 in NumPy: audio in, speaker turns out."""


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


def _load_pyannote_dropin(segmenter: Any, embedder: Any) -> BareCudaPyannoteDiarization:
    from ..packers import pyannote_diar

    return _pyannote.load_pair(
        pyannote_diar,
        BareCudaPyannoteSegmentation,
        BareCudaPyannoteEmbedding,
        BareCudaPyannoteDiarization,
        segmenter,
        embedder,
        device="cuda",
    )


def _load_network(model: Any) -> Any:
    from ..packers import pyannote_diar

    if _pyannote.is_speaker_network(model):
        return _pyannote.load_embedding(pyannote_diar, BareCudaPyannoteEmbedding, model)
    return _pyannote.load_segmentation(
        pyannote_diar, BareCudaPyannoteSegmentation, model, device="cuda"
    )


def install() -> bool:
    """Accelerate supported pyannote diarization pipelines, and each of their networks alone."""
    pipeline, network = _pyannote.separate_loaders(
        _DROPIN.loader(_pyannote.setup(_dropin, _load_pyannote_dropin)),
        _DROPIN.loader(
            _pyannote.setup_network(_dropin, _load_network),
            lambda model, ref: (
                _pyannote.is_speaker_network(model)
                or _pyannote.is_segmentation_network(model)
            ),
        ),
    )
    return _DROPIN.install(
        ("pyannote.audio", "Pipeline", "from_pretrained", pipeline),
        ("pyannote.audio", "Model", "from_pretrained", network),
        (
            "pyannote.audio",
            "Inference",
            "slide",
            partial(_pyannote.windows_on_card, _dropin),
        ),
    )


def uninstall() -> None:
    """Restore the pyannote loader and the original inference stages."""
    _DROPIN.uninstall()
