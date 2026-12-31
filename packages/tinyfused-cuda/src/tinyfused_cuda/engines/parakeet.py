# SPDX-License-Identifier: MIT
"""Standalone Bare-CUDA Parakeet (TDT 0.6B v3 & Ultra) inference engine.

Zero PyTorch / NeMo / MLX / ONNX dependencies at runtime!
Consumes the EXACT SAME .tfw + .tfw.json format as tinyfused-metal, supporting
`nvidia/parakeet-tdt-0.6b-v3`, `moondream/parakeet-ultra`, and `selcukkubur/parakeet-ultra-mlx`.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import pathlib
from collections.abc import Sequence
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime.engines.cohere2 import load_audio_16k as _load_audio_16k
from tinyfused_runtime.engines.parakeet import (
    AlignedToken,
    ParakeetResult,
    bind_parakeet_lib,
    decode_sp_pieces as _decode_sp_pieces,
    init_parakeet_buffers,
    merge_overlap_tokens as _merge_overlap_tokens,
    parakeet_transcribe_call,
    transcribe_chunked_cuda,
)

from tinyfused_cuda import (
    _dropin,
    _parakeet_generation,
    _parakeet_input,
    load_library,
    shader_path,
)
from tinyfused_cuda._native import NativeCalls, native_call, native_close
from tinyfused_cuda.packers.parakeet import pack_parakeet_weights, resolve_hf_dir
from tinyfused_cuda.tfw import default_cache_dir, validate_tfw

_LIB: ctypes.CDLL | None = None


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = bind_parakeet_lib(load_library("parakeet"), cuda=True)
    return _LIB


def _packed_path(model_dir: pathlib.Path) -> pathlib.Path:
    key = hashlib.sha256(f"{model_dir.resolve()}:fp16".encode()).hexdigest()[:12]
    return default_cache_dir("parakeet") / f"pk_{key}_fp16.tfw"


class BareCudaParakeet(NativeCalls):
    MAX_OUT = 40960
    MAX_FRAMES = 32768  # of the features of a clip that is computed alone, 5 min 27 s
    MAX_CLIPS = 32  # that one native call decodes together
    MAX_BATCH_OUT = 4096

    def __init__(
        self,
        model_dir: pathlib.Path,
        *,
        tfw_path: pathlib.Path | None = None,
        dec_quant: str = "q8",
        enable_bf12: bool = True,
        use_graph: bool = True,
        mel_mode: int = -1,
    ):
        self.lib = _load_lib()
        self.model_dir = model_dir
        self.dec_quant = dec_quant
        self.dec_qmode = {"fp16": 0, "q8": 1, "bf12": 2}[dec_quant]
        self.use_graph = 1 if use_graph else 0
        self.mel_mode = mel_mode

        tfw_path = _packed_path(model_dir) if tfw_path is None else tfw_path
        pack_parakeet_weights(model_dir, tfw_path, enc_quant="fp16")
        self.tfw_path = tfw_path
        meta = validate_tfw(tfw_path)
        self.config = meta["config"]
        self.vocabulary: list[str] = meta["vocabulary"]
        self.durations: list[int] = self.config["durations"]
        self.sample_rate = int(self.config["sample_rate"])
        self.time_ratio = (int(self.config["hop_length"]) * 8) / float(self.sample_rate)

        common_cuh = shader_path("tf_cuda_common.cuh", "parakeet")
        pk_cuh = shader_path("tf_parakeet_cuda.cuh", "parakeet")
        try:
            self._handle = self.lib.tf_pk_create(
                str(common_cuh).encode(),
                str(pk_cuh).encode(),
                str(tfw_path).encode(),
                1 if (enable_bf12 or dec_quant == "bf12") else 0,
            )
            if not self._handle:
                err = self.lib.tf_pk_last_error()
                raise RuntimeError(f"tf_pk_create failed: {err.decode() if err else 'unknown'}")
            self.device_name = self.lib.tf_pk_device_name(self._handle).decode()
            self.cubin_path = self.lib.tf_pk_cubin_path(self._handle).decode()
        except (ImportError, OSError, ValueError, KeyError) as exc:
            raise RuntimeError(f"Parakeet CUDA initialization failed: {exc}") from exc

        init_parakeet_buffers(self, self.MAX_OUT)

    @classmethod
    def from_pretrained(
        cls,
        hf_id_or_path: str | pathlib.Path = "nvidia/parakeet-tdt-0.6b-v3",
        *,
        tfw_path: pathlib.Path | None = None,
        dec_quant: str = "q8",
        enable_bf12: bool = True,
        use_graph: bool = True,
        mel_mode: int = -1,
    ) -> "BareCudaParakeet":
        return cls(
            resolve_hf_dir(str(hf_id_or_path)),
            tfw_path=tfw_path,
            dec_quant=dec_quant,
            enable_bf12=enable_bf12,
            use_graph=use_graph,
            mel_mode=mel_mode,
        )

    @native_call
    def audit_kernels(self) -> tuple[int, dict[str, Any]]:
        buf = ctypes.create_string_buffer(8192)
        max_local = self.lib.tf_pk_audit_kernels(self._handle, buf, 8192)
        return int(max_local), json.loads(buf.value.decode())

    @native_call
    def bf12_stats(self) -> dict[str, Any]:
        esc, nbytes = ctypes.c_int(0), ctypes.c_size_t(0)
        ok = self.lib.tf_pk_bf12_stats(self._handle, ctypes.byref(esc), ctypes.byref(nbytes))
        return {"built": bool(ok), "total_esc": esc.value, "total_bytes": nbytes.value}

    @native_call
    def has_room(self, frames: int) -> bool:
        """Whether the card has the memory for ``generate_features`` with so many frames."""
        room = self.lib.tf_pk_has_room(self._handle, frames)
        if room < 0:
            raise RuntimeError(f"Parakeet buffers failed: {self.lib.tf_pk_last_error()!r}")
        return bool(room)

    @native_call
    def generate_features(
        self, features: np.ndarray, capacity: int
    ) -> tuple[list[int], list[int]]:
        """Return Transformers' full greedy alignment including the start step."""
        x = np.ascontiguousarray(features, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != 128 or not 1 <= len(x) <= self.MAX_FRAMES:
            raise ValueError(f"expected 1..{self.MAX_FRAMES} feature frames of width 128")
        if not 1 <= capacity <= self.MAX_OUT:
            raise ValueError("invalid Parakeet output capacity")
        n = self.lib.tf_pk_generate_features(
            self._handle,
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(x),
            self._otok,
            self._odur,
            capacity,
        )
        if not 1 <= n <= capacity:
            raise RuntimeError(f"Parakeet generation failed: {self.lib.tf_pk_last_error()!r}")
        return [8192, *self._otok[:n]], [0, *self._odur[:n]]

    @native_call
    def generate_batch(
        self, features: int, stream: int, frames: int, lengths: Sequence[int], capacity: int
    ) -> list[tuple[list[int], list[int]]]:
        """``generate_features`` for the clips of one FP32 tensor [clips, frames, 128] on this card."""
        if not 1 <= capacity <= self.MAX_BATCH_OUT:
            raise ValueError("invalid Parakeet output capacity")
        rows: list[tuple[list[int], list[int]]] = []
        for first in range(0, len(lengths), self.MAX_CLIPS):
            part = np.asarray(lengths[first : first + self.MAX_CLIPS], dtype=np.int32)
            tokens = np.empty((2, len(part), capacity), dtype=np.int32)
            counts = np.empty(len(part), dtype=np.int32)
            n = self.lib.tf_pk_generate_batch(
                self._handle,
                features + first * frames * 128 * 4,
                stream,
                len(part),
                frames,
                part.ctypes.data,
                tokens[0].ctypes.data,
                tokens[1].ctypes.data,
                capacity,
                counts.ctypes.data,
            )
            if not 1 <= n <= capacity:
                raise RuntimeError(f"Parakeet generation failed: {self.lib.tf_pk_last_error()!r}")
            rows += [
                ([8192, *ids[:count].tolist()], [0, *durations[:count].tolist()])
                for ids, durations, count in zip(*tokens, counts, strict=True)
            ]
        return rows

    @native_call
    def transcribe_pcm(
        self,
        audio_f32: np.ndarray,
        *,
        dec_quant: str | None = None,
        use_graph: bool | None = None,
        mel_mode: int | None = None,
    ) -> tuple[list[AlignedToken], float, float]:
        qm = {"fp16": 0, "q8": 1, "bf12": 2}[dec_quant] if dec_quant is not None else self.dec_qmode
        ug = (1 if use_graph else 0) if use_graph is not None else self.use_graph
        mm = self.mel_mode if mel_mode is None else mel_mode
        n = parakeet_transcribe_call(self, audio_f32, qm, mm, ug)
        vocab, durs, tr = self.vocabulary, self.durations, self.time_ratio
        toks = [
            AlignedToken(
                int(self._otok[i]),
                int(self._ofrm[i]) * tr,
                durs[int(self._odur[i])] * tr,
                float(self._oconf[i]),
                vocab[int(self._otok[i])] if int(self._otok[i]) < len(vocab) else "",
            )
            for i in range(n)
        ]
        return toks, self._ms_enc.value, self._ms_dec.value

    def transcribe(
        self,
        audio: str | pathlib.Path | np.ndarray,
        *,
        chunk_duration: float | None = None,
        overlap_duration: float = 15.0,
        dec_quant: str | None = None,
        use_graph: bool | None = None,
        mel_mode: int | None = None,
    ) -> ParakeetResult:
        return transcribe_chunked_cuda(
            self,
            audio,
            lambda a, sr: _load_audio_16k(a, sr=sr),
            chunk_duration=chunk_duration,
            overlap_duration=overlap_duration,
            dec_quant=dec_quant,
            use_graph=use_graph,
            mel_mode=mel_mode,
        )

    @native_call
    def debug_encode(
        self, audio_f32: np.ndarray, *, max_layer: int = 24, mel_mode: int = -1
    ) -> tuple[np.ndarray, np.ndarray]:
        a = np.ascontiguousarray(audio_f32, dtype=np.float32)
        eff_mm = int(self.config.get("mel_mode", 0)) if mel_mode < 0 else mel_mode
        t_mel = max(1, len(a) // 160) if eff_mm == 0 else max(1, (len(a) + 512 - 400 + 160) // 160)
        t3 = (((t_mel - 1) // 2 + 1 - 1) // 2 + 1 - 1) // 2 + 1
        mel_out = np.empty((t_mel, 128), dtype=np.float32)
        enc_out = np.empty((t3, 1024), dtype=np.float32)
        out_tm, out_te = ctypes.c_int(0), ctypes.c_int(0)
        f32p = ctypes.POINTER(ctypes.c_float)
        self.lib.tf_pk_debug_encode(
            self._handle,
            a.ctypes.data_as(f32p),
            len(a),
            int(max_layer),
            int(mel_mode),
            mel_out.ctypes.data_as(f32p),
            ctypes.byref(out_tm),
            enc_out.ctypes.data_as(f32p),
            ctypes.byref(out_te),
        )
        if err := self.lib.tf_pk_last_error():
            raise RuntimeError(f"tf_pk_debug_encode failed: {err.decode()}")
        return mel_out[: out_tm.value], enc_out[: out_te.value]

    @native_call
    def set_bank(self, window: np.ndarray, matrix: np.ndarray) -> None:
        """Set the filter bank for ``extract``: FP32, a window of 400 samples and weights of [128, 257]."""
        if self.lib.tf_pk_set_bank(self._handle, window.ctypes.data, matrix.ctypes.data) != 0:
            raise RuntimeError(f"Parakeet filter bank failed: {self.lib.tf_pk_last_error()!r}")

    @native_call
    def extract(self, waves: Sequence[np.ndarray], frames: int, out: int) -> bool:
        """Write the features of FP32 waves to ``out``, FP32 [waves, frames, 128]."""
        at = (ctypes.c_void_p * len(waves))(*(wave.__array_interface__["data"][0] for wave in waves))
        sizes = (ctypes.c_int * len(waves))(*(wave.size for wave in waves))
        done = self.lib.tf_pk_extract(self._handle, at, sizes, len(waves), frames, out)
        if done < 0:
            text = f"Parakeet features failed: {self.lib.tf_pk_last_error()!r}"
            raise _dropin.torch_module().cuda.OutOfMemoryError(text) if "no memory" in text else RuntimeError(text)
        return bool(done)

    @native_close
    def close(self) -> None:
        if getattr(self, "_handle", None):
            self.lib.tf_pk_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


_patches = _dropin.ModelPatches("parakeet")


def _setup_generation(
    model: Any, ref: Any, args: tuple[Any, ...], options: dict[str, Any], record: dict[str, Any]
) -> Any:
    _dropin.load_options(args, options, *_dropin.HF_LOAD_OPTIONS)
    path = _dropin.snapshot_path(ref, model, options).resolve()
    return _parakeet_generation.attach(model, path, record, BareCudaParakeet)


def install() -> bool:
    """Accelerate default ParakeetForTDT generation, and its feature extractor once an engine is open."""
    targets = [("transformers", "ParakeetForTDT", "from_pretrained", _patches.loader(_setup_generation))]
    if _dropin.upstream_version("transformers") == _parakeet_generation.TRANSFORMERS:
        targets.append(("transformers", "ParakeetFeatureExtractor", "__call__", _parakeet_input.processor))
    return _patches.install(*targets)


def uninstall() -> None:
    _patches.uninstall()
