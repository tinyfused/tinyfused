# SPDX-License-Identifier: MIT
"""Shared Parakeet TDT ctypes bindings, chunking, overlap merge, and drop-in helpers."""

from __future__ import annotations

import ctypes
import dataclasses
import json
import pathlib
import time
from collections.abc import Callable
from typing import Any, Optional

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import CTypesABI

PARAKEET_COMMON_ABI = CTypesABI(
    "tf_pk",
    {
        "destroy": (["v"], None),
        "last_error": ([], "s"),
        "device_name": (["v"], "s"),
        "transcribe": (
            ["v", "f*", "i", "i", "i", "i", "i*", "i*", "i*", "f*", "i", "d*", "d*"],
            "i",
        ),
    },
)

PARAKEET_CUDA_ABI = CTypesABI(
    "tf_pk",
    {
        "create": (["s", "s", "s", "i"], "v"),
        "cubin_path": (["v"], "s"),
        "audit_kernels": (["v", "s", "i"], "i"),
        "bf12_stats": (["v", "i*", ctypes.POINTER(ctypes.c_size_t)], "i"),
        "generate_features": (["v", "f*", "i", "i*", "i*", "i"], "i"),
        "generate_batch": (["v", "z", "z", "i", "i", "v", "v", "v", "i", "v"], "i"),
        "has_room": (["v", "i"], "i"),
        "set_bank": (["v", "v", "v"], "i"),
        "extract": (["v", "v", "v", "i", "i", "v"], "i"),
        "debug_encode": (["v", "f*", "i", "i", "i", "f*", "i*", "f*", "i*"], None),
    },
)

PARAKEET_METAL_ABI = CTypesABI(
    "tf_pk",
    {
        "create": (["s", "s", "s"], "v"),
        "last_decoder_precision": (["v"], "s"),
    },
)


def bind_parakeet_lib(lib: Any, *, cuda: bool) -> Any:
    """Bind ``tf_pk_*`` ctypes signatures for CUDA or Metal Parakeet."""
    PARAKEET_COMMON_ABI.bind(lib)
    return (PARAKEET_CUDA_ABI if cuda else PARAKEET_METAL_ABI).bind(lib)


def init_parakeet_buffers(engine: Any, max_out: int) -> None:
    engine._otok = (ctypes.c_int * max_out)()
    engine._ofrm = (ctypes.c_int * max_out)()
    engine._odur = (ctypes.c_int * max_out)()
    engine._oconf = (ctypes.c_float * max_out)()
    engine._ms_enc = ctypes.c_double(0.0)
    engine._ms_dec = ctypes.c_double(0.0)


@dataclasses.dataclass
class AlignedToken:
    id: int
    start: float
    duration: float
    confidence: float
    text: str

    @property
    def end(self) -> float:
        return self.start + self.duration


@dataclasses.dataclass
class ParakeetResult:
    text: str
    tokens: list[AlignedToken]
    ms_enc: float
    ms_dec: float
    ms_total: float


def decode_sp_pieces(ids: list[int], vocab: list[str]) -> str:
    out = bytearray()
    for tid in ids:
        if 0 <= tid < len(vocab):
            piece = vocab[tid]
            if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
                out.append(int(piece[3:5], 16))
            else:
                out.extend(piece.replace("▁", " ").encode("utf-8"))
    return out.decode("utf-8", errors="replace").strip()


def longest_common_contiguous(a: list[int], b: list[int]) -> tuple[int, int, int]:
    best_len = best_ai = best_bi = 0
    for i in range(len(a)):
        for j in range(len(b)):
            k = 0
            while i + k < len(a) and j + k < len(b) and a[i + k] == b[j + k]:
                k += 1
            if k > best_len:
                best_len, best_ai, best_bi = k, i, j
    return best_len, best_ai, best_bi


def midpoint_merge(
    prev: list[AlignedToken], cur: list[AlignedToken], mid: float
) -> list[AlignedToken]:
    return [t for t in prev if t.start < mid] + [t for t in cur if t.start >= mid]


def merge_overlap_tokens(
    prev: list[AlignedToken], cur: list[AlignedToken], overlap_s: float
) -> list[AlignedToken]:
    """Longest-common-contiguous overlap merger (matching parakeet-mlx chunked merge)."""
    if not prev:
        return list(cur)
    if not cur:
        return list(prev)
    cutoff = cur[0].start
    mid = cutoff + overlap_s * 0.5
    prev_tail = [i for i, t in enumerate(prev) if t.start >= cutoff - 2.0]
    cur_head = [i for i, t in enumerate(cur) if t.start <= cutoff + overlap_s + 2.0]
    if not prev_tail or not cur_head:
        return midpoint_merge(prev, cur, mid)
    a = [prev[i].id for i in prev_tail]
    b = [cur[i].id for i in cur_head]
    best_len, best_ai, best_bi = longest_common_contiguous(a, b)
    if best_len >= 2:
        split_a = prev_tail[best_ai + best_len // 2]
        split_b = cur_head[best_bi + best_len // 2]
        return prev[:split_a] + cur[split_b:]
    return midpoint_merge(prev, cur, mid)


def validate_chunk_params(
    sr: int,
    min_samples: int,
    chunk_duration: float,
    overlap_duration: float,
) -> tuple[int, int]:
    if isinstance(chunk_duration, bool) or not (
        chunk_duration > 0 and chunk_duration != float("inf")
    ):
        raise ValueError(f"chunk_duration must be > 0, got {chunk_duration!r}")
    if isinstance(overlap_duration, bool) or not (0 <= overlap_duration < chunk_duration):
        raise ValueError(
            "overlap_duration must satisfy 0 <= overlap_duration < chunk_duration, "
            f"got overlap_duration={overlap_duration!r}, chunk_duration={chunk_duration!r}"
        )
    chunk_samples = int(chunk_duration * sr)
    overlap_samples = int(overlap_duration * sr)
    step_samples = chunk_samples - overlap_samples
    if chunk_samples < min_samples or step_samples <= 0:
        raise ValueError(
            f"chunking step must be positive and chunk_samples >= {min_samples} "
            f"(chunk_samples={chunk_samples}, overlap_samples={overlap_samples})"
        )
    return chunk_samples, step_samples


def transcribe_chunked_cuda(
    engine: Any,
    audio: str | pathlib.Path | np.ndarray,
    load_audio_fn: Callable[..., np.ndarray],
    *,
    chunk_duration: float | None,
    overlap_duration: float,
    dec_quant: str | None,
    use_graph: bool | None,
    mel_mode: int | None,
) -> ParakeetResult:
    t0 = time.perf_counter()
    chunk_samples = step_samples = 0
    if chunk_duration is not None:
        chunk_samples, step_samples = validate_chunk_params(
            engine.sample_rate, 1, chunk_duration, overlap_duration
        )
    wav = load_audio_fn(audio, sr=engine.sample_rate)
    if chunk_duration is None or (len(wav) / engine.sample_rate) <= chunk_duration:
        toks, me, md = engine.transcribe_pcm(
            wav, dec_quant=dec_quant, use_graph=use_graph, mel_mode=mel_mode
        )
        txt = decode_sp_pieces([t.id for t in toks], engine.vocabulary)
        return ParakeetResult(txt, toks, me, md, (time.perf_counter() - t0) * 1000.0)
    if chunk_samples < 160:
        raise ValueError(f"chunk_duration yields chunk_samples={chunk_samples} < 160")
    all_toks: list[AlignedToken] = []
    tot_enc = tot_dec = 0.0
    for start in range(0, len(wav), step_samples):
        end = min(start + chunk_samples, len(wav))
        if end - start < 160:
            break
        toks, me, md = engine.transcribe_pcm(
            wav[start:end], dec_quant=dec_quant, use_graph=use_graph, mel_mode=mel_mode
        )
        tot_enc += me
        tot_dec += md
        off_s = start / engine.sample_rate
        for tk in toks:
            tk.start += off_s
        all_toks = merge_overlap_tokens(all_toks, toks, overlap_duration)
        if end >= len(wav):
            break
    txt = decode_sp_pieces([t.id for t in all_toks], engine.vocabulary)
    return ParakeetResult(txt, all_toks, tot_enc, tot_dec, (time.perf_counter() - t0) * 1000.0)


def config_is_compatible(cfg: dict[str, Any]) -> tuple[bool, str | None]:
    if cfg.get("target") != "nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel":
        return False, f"unsupported target {cfg.get('target')}"
    durs = cfg.get("model_defaults", {}).get("tdt_durations")
    if durs != [0, 1, 2, 3, 4]:
        return False, f"unsupported tdt_durations {durs}"
    decoding = cfg.get("decoding", {})
    if (
        decoding.get("model_type") != "tdt"
        or decoding.get("durations") != durs
        or (decoding.get("greedy") or {}).get("max_symbols") != 10
    ):
        return False, "unsupported decoder settings"
    pre = cfg.get("preprocessor", {})
    expected = {
        "sample_rate": 16000,
        "normalize": "per_feature",
        "features": 128,
        "n_fft": 512,
        "window": "hann",
        "window_stride": 0.01,
        "window_size": 0.025,
        "pad_to": 0,
    }
    if any(pre.get(key) != value for key, value in expected.items()):
        return False, "unsupported preprocessor settings"
    enc = cfg.get("encoder", {})
    if enc.get("n_layers") != 24 or enc.get("d_model") != 1024 or enc.get("n_heads") != 8:
        return False, "unsupported encoder shape"
    if (
        enc.get("subsampling_factor") != 8
        or enc.get("conv_kernel_size") != 9
        or enc.get("self_attention_model") != "rel_pos"
    ):
        return False, "unsupported subsampling/conv/attention type"
    if enc.get("use_bias", False) or enc.get("xscaling", False):
        return False, "unsupported encoder use_bias/xscaling"
    vocab = cfg.get("joint", {}).get("vocabulary", [])
    if len(vocab) != 8192:
        return False, f"unsupported vocab size {len(vocab)}"
    return True, None


def resolve_parakeet_model_dir(
    hf_id_or_path: str | pathlib.Path,
    cache_dir: Any = None,
    *,
    cached_only: bool = False,
) -> pathlib.Path | None:
    p = pathlib.Path(hf_id_or_path)
    if p.is_dir() and (p / "model.safetensors").exists() and (p / "config.json").exists():
        return p
    from huggingface_hub import hf_hub_download, snapshot_download  # type: ignore[import-not-found]

    for local_only in (True, False):
        try:
            cfg = hf_hub_download(
                str(hf_id_or_path), "config.json", cache_dir=cache_dir, local_files_only=local_only
            )
            hf_hub_download(
                str(hf_id_or_path), "model.safetensors", cache_dir=cache_dir, local_files_only=local_only
            )
            return pathlib.Path(cfg).parent
        except Exception:
            if local_only and cached_only:
                return None
    try:
        return pathlib.Path(
            snapshot_download(str(hf_id_or_path), local_files_only=True, cache_dir=cache_dir)
        )
    except Exception:
        return None


def load_audio_fast(path: pathlib.Path, sr: int) -> np.ndarray:
    """Bit-exact fast path for 16-bit mono WAV/FLAC at target sample rate; ffmpeg fallback otherwise."""
    if path.suffix.lower() in (".wav", ".flac"):
        try:
            import soundfile as sf  # type: ignore[import-not-found]

            info = sf.info(str(path))
            if info.samplerate == sr and info.channels == 1 and info.subtype == "PCM_16":
                data, _ = sf.read(str(path), dtype="float32", always_2d=False)
                return np.ascontiguousarray(data, dtype=np.float32)
        except (ImportError, OSError, RuntimeError, ValueError):
            pass
    from parakeet_mlx.audio import load_audio  # type: ignore[import-not-found]

    return np.asarray(load_audio(path, sr), dtype=np.float32)


def transcribe_tdt_chunks(
    model: Any,
    audio_np: np.ndarray,
    sr: int,
    min_samples: int,
    chunk_duration: float,
    overlap_duration: float,
    chunk_callback: Optional[Callable[..., Any]],
    *,
    is_active_fn: Callable[[Any], bool],
    count_accelerated_fn: Callable[[dict[str, Any]], Any],
    activation: Any = None,
) -> Optional[list[Any]]:
    from parakeet_mlx.alignment import (  # type: ignore[import-not-found]
        merge_longest_common_subsequence,
        merge_longest_contiguous,
    )

    if chunk_callback is not None:
        return None
    chunk_samples, step_samples = validate_chunk_params(
        sr, min_samples, chunk_duration, overlap_duration
    )
    all_tokens: list[Any] = []
    counted = False
    for start in range(0, len(audio_np), step_samples):
        end = min(start + chunk_samples, len(audio_np))
        if not counted and activation is not None and not is_active_fn(activation):
            return None
        if end - start < min_samples:
            break
        if not counted:
            count_accelerated_fn(model.tinyfused)
            counted = True
        toks, _, _ = model._tf_bm.transcribe_pcm(audio_np[start:end], time_ratio=model.time_ratio)
        offset_s = start / sr
        for tk in toks:
            tk.start += offset_s
            tk.end = tk.start + tk.duration
        if all_tokens:
            try:
                all_tokens = merge_longest_contiguous(
                    all_tokens, toks, overlap_duration=overlap_duration
                )
            except RuntimeError:
                all_tokens = merge_longest_common_subsequence(
                    all_tokens, toks, overlap_duration=overlap_duration
                )
        else:
            all_tokens = toks
    return all_tokens


def delegate_tdt_transcribe(
    model: Any,
    activation: Any,
    path: pathlib.Path | str,
    dtype: Any,
    decoding_config: Any,
    chunk_duration: Optional[float],
    overlap_duration: float,
    chunk_callback: Optional[Callable[..., Any]],
    *,
    is_active_fn: Callable[[Any], bool],
    note_delegation_fn: Callable[..., Any],
) -> Any:
    live = is_active_fn(activation)
    if not live:
        reason = "inactive"
    elif chunk_callback is not None:
        reason = "chunk_callback"
    else:
        reason = "non-greedy decoding"
    note_delegation_fn(model.tinyfused, reason, warn=live, engine="parakeet")
    kw: dict[str, Any] = {
        "decoding_config": decoding_config,
        "chunk_duration": chunk_duration,
        "overlap_duration": overlap_duration,
        "chunk_callback": chunk_callback,
    }
    if dtype is not None:
        kw["dtype"] = dtype
    return model._ensure_mlx().transcribe(path, **kw)


def build_tdt_model(
    orig_from_pretrained: Any,
    cfg: dict[str, Any],
    bm: Any,
    status: dict[str, Any],
    hf_id_or_path: str | pathlib.Path,
    orig_kwargs: dict[str, Any],
    activation: Any,
    *,
    is_active_fn: Callable[[Any], bool],
    load_audio_fn: Callable[[pathlib.Path, int], np.ndarray],
    count_accelerated_fn: Callable[[dict[str, Any]], Any],
    note_delegation_fn: Callable[..., Any],
) -> Any:
    from dacite import from_dict  # type: ignore[import-not-found]
    from parakeet_mlx.alignment import sentences_to_result, tokens_to_sentences  # type: ignore[import-not-found]
    from parakeet_mlx.parakeet import (  # type: ignore[import-not-found]
        DecodingConfig,
        Greedy,
        ParakeetTDT,
        ParakeetTDTArgs,
    )

    class _BareMetalParakeetTDT(ParakeetTDT):  # type: ignore[misc]
        """Zero-MLX-RAM drop-in ParakeetTDT subclass with lazy MLX fallback."""

        def __init__(self) -> None:
            dict.__init__(self)
            object.__setattr__(self, "_no_grad", set())
            object.__setattr__(self, "_training", False)
            parsed = from_dict(ParakeetTDTArgs, cfg)
            object.__setattr__(self, "preprocessor_config", parsed.preprocessor)
            object.__setattr__(self, "encoder_config", parsed.encoder)
            object.__setattr__(self, "vocabulary", parsed.joint.vocabulary)
            object.__setattr__(self, "durations", list(bm.durations))
            max_sym = int((cfg.get("decoding", {}).get("greedy") or {}).get("max_symbols", 10))
            object.__setattr__(self, "max_symbols", max_sym)
            object.__setattr__(self, "tinyfused", status)
            object.__setattr__(self, "_tf_bm", bm)
            object.__setattr__(self, "_tf_hf_id", hf_id_or_path)
            object.__setattr__(self, "_tf_orig_kwargs", orig_kwargs)
            object.__setattr__(self, "_tf_mlx_fallback", None)

        def _ensure_mlx(self) -> Any:
            fb = self._tf_mlx_fallback
            if fb is None:
                fb = orig_from_pretrained(self._tf_hf_id, **self._tf_orig_kwargs)
                object.__setattr__(self, "_tf_mlx_fallback", fb)
            return fb

        def __getattr__(self, name: str) -> Any:
            if name.startswith("_tf_"):
                raise AttributeError(name)
            return self[name] if name in self else getattr(self._ensure_mlx(), name)

        def decode(self, *args: Any, **kwargs: Any) -> Any:
            return self._ensure_mlx().decode(*args, **kwargs)

        def generate(self, *args: Any, **kwargs: Any) -> Any:
            return self._ensure_mlx().generate(*args, **kwargs)

        def transcribe_stream(self, *args: Any, **kwargs: Any) -> Any:
            return self._ensure_mlx().transcribe_stream(*args, **kwargs)

        def _delegate(
            self,
            path: pathlib.Path | str,
            dtype: Any,
            decoding_config: Any,
            chunk_duration: Optional[float],
            overlap_duration: float,
            chunk_callback: Optional[Callable[..., Any]],
        ) -> Any:
            return delegate_tdt_transcribe(
                self,
                activation,
                path,
                dtype,
                decoding_config,
                chunk_duration,
                overlap_duration,
                chunk_callback,
                is_active_fn=is_active_fn,
                note_delegation_fn=note_delegation_fn,
            )

        def transcribe(
            self,
            path: pathlib.Path | str,
            *,
            dtype: Any = None,
            decoding_config: Any = DecodingConfig(),
            chunk_duration: Optional[float] = None,
            overlap_duration: float = 15.0,
            chunk_callback: Optional[Callable[..., Any]] = None,
        ) -> Any:
            if (
                not is_active_fn(activation)
                or not isinstance(decoding_config.decoding, Greedy)
                or chunk_callback is not None
            ):
                return self._delegate(
                    path, dtype, decoding_config, chunk_duration, overlap_duration, chunk_callback
                )
            sr = self.preprocessor_config.sample_rate
            min_samples = self.preprocessor_config.hop_length
            if chunk_duration is not None:
                validate_chunk_params(sr, min_samples, chunk_duration, overlap_duration)
            audio_np = load_audio_fn(pathlib.Path(path), sr)
            if len(audio_np) < min_samples:
                raise ValueError(
                    f"Audio must contain at least {min_samples} decoded samples; got {len(audio_np)} from {path}"
                )
            if chunk_duration is None or (len(audio_np) / sr) <= chunk_duration:
                if not is_active_fn(activation):
                    return self._delegate(
                        path, dtype, decoding_config, chunk_duration, overlap_duration, chunk_callback
                    )
                count_accelerated_fn(self.tinyfused)
                toks, _, _ = self._tf_bm.transcribe_pcm(audio_np, time_ratio=self.time_ratio)
            else:
                toks_opt = transcribe_tdt_chunks(
                    self,
                    audio_np,
                    sr,
                    min_samples,
                    chunk_duration,
                    overlap_duration,
                    chunk_callback,
                    is_active_fn=is_active_fn,
                    count_accelerated_fn=count_accelerated_fn,
                    activation=activation,
                )
                if toks_opt is None:
                    return self._delegate(
                        path, dtype, decoding_config, chunk_duration, overlap_duration, chunk_callback
                    )
                toks = toks_opt
            return sentences_to_result(tokens_to_sentences(toks, decoding_config.sentence))

    return _BareMetalParakeetTDT()


def try_init_parakeet_metal(
    handle_cls: type[Any],
    hf_id_or_path: str | pathlib.Path,
    cache_dir: Any,
    *,
    enc_quant: str,
    dec_quant: str,
    profile: str,
    lazy_mlx: bool,
    resolve_dir_fn: Callable[..., pathlib.Path | None] = resolve_parakeet_model_dir,
    config_compat_fn: Callable[[dict[str, Any]], tuple[bool, str | None]] = config_is_compatible,
) -> tuple[dict[str, Any] | None, Any, str | None]:
    try:
        mdir = resolve_dir_fn(hf_id_or_path, cache_dir=cache_dir, cached_only=not lazy_mlx)
        if mdir is None:
            return None, None, "could not locate local safetensors directory"
        cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
        ok, reason = config_compat_fn(cfg)
        if not ok:
            return None, None, reason
        bm = handle_cls(mdir, enc_quant=enc_quant, dec_quant=dec_quant, profile=profile)
        return cfg, bm, None
    except Exception as exc:
        return None, None, f"bare-metal init failed: {exc}"


def parakeet_transcribe_call(
    eng: Any, audio_f32: np.ndarray, qmode: int, arg4: int, arg5: int
) -> int:
    """Invoke ``tf_pk_transcribe`` into ``eng`` scratch buffers and return token count."""
    a = np.ascontiguousarray(audio_f32, dtype=np.float32)
    n = int(
        eng.lib.tf_pk_transcribe(
            eng._handle,
            a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(a),
            qmode,
            arg4,
            arg5,
            eng._otok,
            eng._ofrm,
            eng._odur,
            eng._oconf,
            eng.MAX_OUT,
            ctypes.byref(eng._ms_enc),
            ctypes.byref(eng._ms_dec),
        )
    )
    if n < 0:
        err = eng.lib.tf_pk_last_error()
        raise RuntimeError(f"tf_pk_transcribe failed: {err.decode() if err else 'unknown'}")
    return n

