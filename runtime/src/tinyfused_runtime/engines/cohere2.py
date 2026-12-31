# SPDX-License-Identifier: MIT
"""Shared Cohere Transcribe 2.0 Nano tokenizer, audio chunking, and ctypes helpers."""

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import json
import pathlib
import subprocess
import time
from collections.abc import Callable
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import bind_signatures, decode_last_error

_NO_SPACE_LANGS = {"ja", "zh"}

_VP, _CP, _CI = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int
_F32P, _I32P, _F64P = (
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_double),
)

_CUDA_SIGNATURES = {
    "create": ([_CP, _CP, _CP, _CI], _VP),
    "destroy": ([_VP], None),
    "last_error": ([], _CP),
    "device_name": ([_VP], _CP),
    "cubin_path": ([_VP], _CP),
    "audit_kernels": ([_VP, _CP, _CI], _CI),
    "bf12_stats": ([_VP, _I32P, ctypes.POINTER(ctypes.c_size_t)], _CI),
    "transcribe": ([_VP, _F32P, _CI, _I32P, _CI, _CI, _CI, _CI, _I32P, _CI, _F64P, _F64P], _CI),
    "transcribe_features": ([_VP, _F32P, _CI, _I32P, _CI, _CI, _CI, _CI, _I32P, _CI, _F64P, _F64P], _CI),
    "debug_stages": ([_VP, _F32P, _CI, _I32P, _CI, _CI, _CI, _F32P, _I32P, _F32P, _I32P, _F32P], None),
}

_METAL_SIGNATURES = {
    "create": ([_CP, _CP, _CP], _VP),
    "destroy": ([_VP], None),
    "last_error": ([], _CP),
    "device_name": ([_VP], _CP),
    "transcribe": ([_VP, _F32P, _CI, _I32P, _CI, _CI, _CI, _CI, _CI, _I32P, _CI, _F64P, _F64P], _CI),
    "transcribe_features": ([_VP, _F32P, _CI, _I32P, _CI, _CI, _CI, _CI, _CI, _I32P, _CI, _F64P, _F64P], _CI),
}


def bind_cohere2_lib(lib: Any, *, cuda: bool) -> Any:
    """Bind ``tf_c2_*`` ctypes signatures on ``lib``."""
    return bind_signatures(
        lib, "tf_c2", _CUDA_SIGNATURES if cuda else _METAL_SIGNATURES
    )


class StandaloneTokenizer:
    """Zero-PyTorch/zero-transformers BPE decoder + prompt builder from tokenizer.json."""

    def __init__(self, model_dir: pathlib.Path):
        tok_path = model_dir / "tokenizer.json"
        raw = json.loads(tok_path.read_text(encoding="utf-8"))
        self.vocab: dict[str, int] = dict(raw["model"]["vocab"])
        self.special_ids: set[int] = set()
        for at in raw.get("added_tokens", []):
            self.vocab[at["content"]] = int(at["id"])
            if at.get("special", False):
                self.special_ids.add(int(at["id"]))
        self.id_to_tok: dict[int, str] = {v: k for k, v in self.vocab.items()}
        self._fast = None
        try:
            from tokenizers import Tokenizer  # type: ignore[import-not-found]

            self._fast = Tokenizer.from_file(str(tok_path))
        except Exception:
            self._fast = None

    def token_to_id(self, tok: str) -> int:
        if tok not in self.vocab:
            raise ValueError(f"Unknown token: {tok!r}")
        return self.vocab[tok]

    def build_prompt_ids(
        self,
        language: str | None = "en",
        transcript_mode: str = "verbatim",
        pnc: bool = True,
        itn: bool | None = None,
        timestamps: bool | None = None,
    ) -> list[int]:
        toks = [
            "▁",
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|pnc|>" if pnc else "<|nopnc|>",
            f"<|{transcript_mode}|>",
            f"<|{language}|>" if language else "<|unklang|>",
        ]
        if itn is not None:
            toks.append("<|itn|>" if itn else "<|noitn|>")
        if timestamps is not None:
            toks.append("<|timestamp|>" if timestamps else "<|notimestamp|>")
        return [self.token_to_id(t) for t in toks]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        if self._fast is not None:
            return str(
                self._fast.decode(ids, skip_special_tokens=skip_special_tokens).strip()
            )
        out_bytes = bytearray()
        for tid in ids:
            if skip_special_tokens and tid in self.special_ids:
                continue
            piece = self.id_to_tok.get(tid, "")
            if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
                out_bytes.append(int(piece[3:5], 16))
            else:
                out_bytes.extend(piece.replace("▁", " ").encode("utf-8"))
        return out_bytes.decode("utf-8", errors="replace").strip()


def load_audio_16k(
    audio_or_path: str | pathlib.Path | np.ndarray, sr: int = 16000
) -> np.ndarray:
    if isinstance(audio_or_path, np.ndarray):
        a = np.asarray(audio_or_path, dtype=np.float32)
        if a.ndim > 1:
            a = a.mean(axis=-1)
        return np.ascontiguousarray(a, dtype=np.float32)
    path = pathlib.Path(audio_or_path)
    if path.suffix.lower() == ".f32":
        return np.ascontiguousarray(np.fromfile(str(path), dtype=np.float32))
    if path.suffix.lower() in (".wav", ".flac", ".ogg"):
        try:
            import soundfile as sf  # type: ignore[import-not-found]

            info = sf.info(str(path))
            if info.samplerate == sr:
                data, _ = sf.read(str(path), dtype="float32", always_2d=False)
                if data.ndim > 1:
                    data = data.mean(axis=-1)
                return np.ascontiguousarray(data, dtype=np.float32)
        except (ImportError, OSError, RuntimeError, ValueError):
            pass
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-threads",
        "0",
        "-i",
        str(path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-",
    ]
    out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
    return np.ascontiguousarray(np.frombuffer(out, dtype=np.float32))


def _quietest_split(
    waveform: np.ndarray,
    search_start: int,
    search_end: int,
    min_energy_window_samples: int,
) -> int:
    seg = waveform[search_start:search_end]
    if seg.shape[0] <= min_energy_window_samples:
        return (search_start + search_end) // 2
    upper = seg.shape[0] - min_energy_window_samples
    min_e = float("inf")
    quietest = search_start
    for i in range(0, upper, min_energy_window_samples):
        w = seg[i : i + min_energy_window_samples]
        e = float(np.sqrt(np.mean(w * w)))
        if e < min_e:
            min_e = e
            quietest = search_start + i
    return quietest


def split_audio_chunks_energy_np(
    waveform: np.ndarray,
    sr: int = 16000,
    max_audio_clip_s: float = 35.0,
    overlap_chunk_second: float = 5.0,
    min_energy_window_samples: int = 1600,
) -> list[np.ndarray]:
    fast_path_threshold_s = max(0.0, max_audio_clip_s - overlap_chunk_second)
    if waveform.shape[0] / sr <= fast_path_threshold_s:
        return [waveform]
    chunk_size = max(1, int(round(max_audio_clip_s * sr)))
    boundary_context_size = max(1, int(round(overlap_chunk_second * sr)))
    total_samples = waveform.shape[0]
    if total_samples <= chunk_size:
        return [waveform]

    chunks: list[np.ndarray] = []
    idx = 0
    while idx < total_samples:
        if idx + chunk_size >= total_samples:
            chunks.append(waveform[idx:total_samples])
            break
        search_start = max(idx, idx + chunk_size - boundary_context_size)
        search_end = min(idx + chunk_size, total_samples)
        split_point = _quietest_split(
            waveform, search_start, search_end, min_energy_window_samples
        )
        split_point = max(idx + 1, min(split_point, total_samples))
        if split_point > idx:
            chunks.append(waveform[idx:split_point])
        idx = split_point
    return chunks


@dataclasses.dataclass
class TranscriptionResult:
    text: str
    token_ids: list[int]
    chunk_texts: list[str]
    ms_enc: float
    ms_dec: float
    ms_total: float
    tokens_per_sec: float


def prepare_cohere2_tfw(
    engine: Any,
    model_dir: pathlib.Path,
    *,
    tfw_path: pathlib.Path | None,
    enc_quant: str,
    pack_weights_fn: Callable[..., Any],
    default_cache_dir_fn: Callable[[str], pathlib.Path],
) -> pathlib.Path:
    if tfw_path is None:
        key = hashlib.sha256(f"{model_dir.resolve()}:{enc_quant}".encode()).hexdigest()[
            :12
        ]
        tfw_path = default_cache_dir_fn("cohere2") / f"c2_{key}_{enc_quant}.tfw"
    pack_weights_fn(model_dir, tfw_path, enc_quant=enc_quant)
    engine.tfw_path = tfw_path
    meta = json.loads(pathlib.Path(str(tfw_path) + ".json").read_text(encoding="utf-8"))
    engine.config = meta["config"]
    engine.eos_token_id = int(engine.config["eos_token_id"])
    return tfw_path


def init_cohere2_buffers(engine: Any) -> None:
    if not engine._handle:
        err = decode_last_error(engine.lib, "tf_c2_last_error", "unknown")
        raise RuntimeError(f"tf_c2_create failed: {err}")
    engine.device_name = engine.lib.tf_c2_device_name(engine._handle).decode()
    engine._otok = (ctypes.c_int * engine.MAX_OUT)()
    engine._ms_enc = ctypes.c_double(0.0)
    engine._ms_dec = ctypes.c_double(0.0)


def check_cohere2_n(engine: Any, n: int, fn_name: str) -> tuple[list[int], float, float]:
    if n < 0:
        err = decode_last_error(engine.lib, "tf_c2_last_error", "unknown")
        raise RuntimeError(f"{fn_name} failed: {err}")
    return (
        [int(engine._otok[i]) for i in range(n)],
        engine._ms_enc.value,
        engine._ms_dec.value,
    )


def load_processor_audio_config(
    wrapper: Any, model_dir: pathlib.Path
) -> None:
    wrapper.tokenizer = StandaloneTokenizer(model_dir)
    proc_cfg_path = model_dir / "processor_config.json"
    fe = (
        json.loads(proc_cfg_path.read_text(encoding="utf-8")).get(
            "feature_extractor", {}
        )
        if proc_cfg_path.exists()
        else {}
    )
    wrapper.sample_rate = int(fe.get("sampling_rate", 16000))
    wrapper.max_audio_clip_s = float(fe.get("max_audio_clip_s", 35.0))
    wrapper.overlap_chunk_second = float(fe.get("overlap_chunk_second", 5.0))


def run_cohere2_transcribe(
    wrapper: Any,
    transcribe_chunk_fn: Callable[[np.ndarray, list[int]], tuple[list[int], float, float]],
    count_accelerated_fn: Callable[[dict[str, Any]], None],
    audio: str | pathlib.Path | np.ndarray,
    *,
    language: str | None = "en",
    transcript_mode: str = "verbatim",
    pnc: bool = True,
    itn: bool | None = None,
    timestamps: bool | None = None,
    prompt_ids: list[int] | None = None,
    chunk: bool = True,
    record_last_timings: bool = False,
) -> TranscriptionResult:
    t0 = time.perf_counter()
    wav = load_audio_16k(audio, sr=wrapper.sample_rate)
    if prompt_ids is None:
        prompt_ids = wrapper.tokenizer.build_prompt_ids(
            language=language,
            transcript_mode=transcript_mode,
            pnc=pnc,
            itn=itn,
            timestamps=timestamps,
        )
    chunks = (
        split_audio_chunks_energy_np(
            wav,
            sr=wrapper.sample_rate,
            max_audio_clip_s=wrapper.max_audio_clip_s,
            overlap_chunk_second=wrapper.overlap_chunk_second,
        )
        if chunk
        else [wav]
    )
    all_ids: list[int] = []
    chunk_texts: list[str] = []
    tot_enc = 0.0
    tot_dec = 0.0
    for ch in chunks:
        ids, me, md = transcribe_chunk_fn(ch, prompt_ids)
        tot_enc += me
        tot_dec += md
        all_ids.extend(ids)
        txt = wrapper.tokenizer.decode(ids, skip_special_tokens=True)
        if txt:
            chunk_texts.append(txt)

    sep = "" if (language in _NO_SPACE_LANGS) else " "
    full_text = sep.join(chunk_texts).strip()
    ms_tot = (time.perf_counter() - t0) * 1000.0
    tok_s = (len(all_ids) / (tot_dec / 1000.0)) if tot_dec > 0 else 0.0
    count_accelerated_fn(wrapper.tinyfused)
    if record_last_timings:
        wrapper.tinyfused["last_ms_enc"] = tot_enc
        wrapper.tinyfused["last_ms_dec"] = tot_dec
        wrapper.tinyfused["last_tok_s"] = tok_s
    return TranscriptionResult(
        text=full_text,
        token_ids=all_ids,
        chunk_texts=chunk_texts,
        ms_enc=tot_enc,
        ms_dec=tot_dec,
        ms_total=ms_tot,
        tokens_per_sec=tok_s,
    )


def cohere2_transcribe_features_core(
    engine: Any,
    mel_f32: np.ndarray,
    prefix_ids: list[int],
    max_new_tokens: int,
    extra_mode_args: tuple[Any, ...],
    op_name: str,
) -> tuple[list[int], float, float]:
    m = np.ascontiguousarray(mel_f32, dtype=np.float32)
    if not (m.ndim == 2 and m.shape[1] == 128):
        raise ValueError(f"Expected [T, 128], got {m.shape}")
    pref = (ctypes.c_int * len(prefix_ids))(*prefix_ids)
    n = engine.lib.tf_c2_transcribe_features(
        engine._handle,
        m.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        m.shape[0],
        pref,
        len(prefix_ids),
        int(max_new_tokens),
        engine.dec_qmode,
        *extra_mode_args,
        engine._otok,
        engine.MAX_OUT,
        ctypes.byref(engine._ms_enc),
        ctypes.byref(engine._ms_dec),
    )
    return check_cohere2_n(engine, n, op_name)
