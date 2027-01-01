# SPDX-License-Identifier: MIT
"""openai-whisper front end shared by the Metal and CUDA whisper engines.

The engine class supplies ``_core`` (mel, encode, language detection, beam decode),
``_load_audio``, the quant and scheduling codes and ``_get_stock()``.
"""

from __future__ import annotations

import zlib
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Protocol,
    NoReturn,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
)

if TYPE_CHECKING:
    import numpy as np  # type: ignore[import-not-found]


from ._dropin_shared import MISTAKE
from ._speech import SpeechBackend


class WhisperCore(Protocol):
    """Operations required for one locked transcription, independent of the suite."""

    @property
    def _lock(self) -> AbstractContextManager[Any]: ...
    @property
    def vocab(self) -> int: ...
    def compute_mel(
        self, audio: np.ndarray, /, *, pad_mode: int
    ) -> tuple[int, float]: ...
    def encode(
        self, mel: np.ndarray | None, seek: int, size: int, lpc: int, xkv: int, /
    ) -> float: ...
    def detect_language(
        self, sot: int, ids: Sequence[int], dec: int, logits: int, xkv: int, /
    ) -> np.ndarray: ...
    def decode(
        self,
        prompt: Sequence[int],
        sot: int,
        no_speech: int,
        mask: np.ndarray,
        beam: int,
        patience: float,
        length_penalty: float,
        budget: int,
        eot: int,
        no_ts: int,
        ts_begin: int,
        blank: int,
        timestamps: bool,
        suppress_blank: bool,
        max_initial: int,
        decoder: int,
        logits: int,
        xkv: int,
        steps: int,
        /,
        *,
        openai_candidates: int,
    ) -> tuple[list[int], float, float, float, float]: ...


class WhisperBackend(SpeechBackend, Protocol):
    """The owning suite supplies activation, errors and call accounting."""

    def accelerator_failed(
        self, record: dict[str, Any], exc: Exception, where: str, /
    ) -> NoReturn: ...
    def count_accelerated(self, record: dict[str, Any], /) -> None: ...


# Decode options the native loop runs exactly at temperature 0. ``best_of`` only
# applies to the sampling retries, which run in the original model; ``fp16=True`` is
# the precision the native engine runs.
NATIVE_DECODE_OPTIONS = frozenset(
    {
        "language",
        "task",
        "beam_size",
        "best_of",
        "patience",
        "length_penalty",
        "fp16",
        "without_timestamps",
        "suppress_blank",
        "suppress_tokens",
        "max_initial_timestamp",
    }
)

SAMPLED = "temperature fallback: windows that fail the thresholds at 0 are sampled by the original model"


def compression_ratio(text: str) -> float:
    """Return openai-whisper's gzip compression ratio of ``text``."""
    raw = text.encode("utf-8")
    return len(raw) / len(zlib.compress(raw)) if raw else 0.0


def temperatures(temperature: Any) -> Tuple[float, ...]:
    """Return the temperature schedule openai-whisper walks for one window."""
    if isinstance(temperature, (int, float)):
        return (float(temperature),)
    return tuple(float(t) for t in temperature)


def max_candidates(beam: int, patience: Optional[float]) -> int:
    """``BeamSearchDecoder.max_candidates``: Python rounds halves to the even number."""
    return round(beam * (patience or 1.0))


def _unsupported_beam(decode_options: Dict[str, Any]) -> str:
    beam, patience = decode_options.get("beam_size"), decode_options.get("patience")
    if beam is not None and not 1 <= beam <= 8:
        return f"beam_size={beam}"
    # One beam runs as greedy search, which is the same only for one candidate.
    most = 16 if (beam or 1) > 1 else 1
    if patience is not None and (
        beam is None or not 1 <= max_candidates(beam, patience) <= most
    ):
        return f"patience={patience}"
    extra = sorted(decode_options.keys() - NATIVE_DECODE_OPTIONS)
    return f"decode options {extra}" if extra else ""


def unsupported(options: Dict[str, Any], decode_options: Dict[str, Any]) -> str:
    """Return why the native loop cannot run this ``transcribe`` call, or ``""``."""
    if not isinstance(options["temperature"], (int, float, list, tuple)):
        return f"temperature={options['temperature']!r}"
    schedule = temperatures(options["temperature"])
    checks = (
        (not schedule or schedule[0] != 0, f"temperature={options['temperature']}"),
        (bool(options["word_timestamps"]), "word_timestamps=True"),
        (
            options["hallucination_silence_threshold"] is not None,
            "hallucination_silence_threshold",
        ),
        (bool(options["carry_initial_prompt"]), "carry_initial_prompt=True"),
        (options["clip_timestamps"] != "0", "clip_timestamps"),
        (
            decode_options.get("fp16", True) is False,
            "fp16=False (the native engine runs fp16)",
        ),
        (
            # The kernels divide by length**penalty; openai-whisper's explicit
            # penalty is ((5 + length) / 6)**penalty. None means plain length.
            decode_options.get("length_penalty") is not None,
            "length_penalty",
        ),
        (
            # A text can then be empty, and the original divides by its length.
            not decode_options.get("suppress_blank", True),
            "suppress_blank=False",
        ),
    )
    for failed, reason in checks:
        if failed:
            return reason
    return _unsupported_beam(decode_options)


def needs_fallback(
    result: Dict[str, float], thresholds: Dict[str, Optional[float]]
) -> bool:
    """openai-whisper's rule for retrying a window at the next temperature."""
    crt = thresholds["compression_ratio_threshold"]
    lpt = thresholds["logprob_threshold"]
    nst = thresholds["no_speech_threshold"]
    retry = (crt is not None and result["compression_ratio"] > crt) or (
        lpt is not None and result["avg_logprob"] < lpt
    )
    silence = (
        nst is not None
        and result["no_speech_prob"] > nst
        and lpt is not None
        and result["avg_logprob"] < lpt
    )
    return retry and not silence


def route_module_transcribe(model_class: type[Any]) -> Callable[[Any], Any]:
    """Build the ``whisper.transcribe`` replacement the CLI and helpers call.

    ``whisper.transcribe(model, audio, ...)`` is the function the ``whisper`` command
    line calls; it is also ``Whisper.transcribe``. Models from the drop-in take their
    own ``transcribe``; every other model keeps the original.
    """

    def factory(original: Callable[..., Any]) -> Callable[..., Any]:
        def transcribe(model: Any, audio: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(model, model_class):
                return model.transcribe(audio, *args, **kwargs)
            return original(model, audio, *args, **kwargs)

        return transcribe

    return factory


def transcribe(
    self: Any,
    audio: Any,
    *,
    verbose: Optional[bool] = None,
    temperature: Any = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    compression_ratio_threshold: Optional[float] = 2.4,
    logprob_threshold: Optional[float] = -1.0,
    no_speech_threshold: Optional[float] = 0.6,
    condition_on_previous_text: bool = True,
    initial_prompt: Optional[str] = None,
    carry_initial_prompt: bool = False,
    word_timestamps: bool = False,
    prepend_punctuations: str = "\"'“¿([{-",
    append_punctuations: str = "\"'.。,，!！?？:：”)]}、",
    clip_timestamps: Any = "0",
    hallucination_silence_threshold: Optional[float] = None,
    **decode_options: Any,
) -> Dict[str, Any]:
    """``whisper.model.Whisper.transcribe`` on the native engine."""
    options = dict(
        verbose=verbose,
        temperature=temperature,
        compression_ratio_threshold=compression_ratio_threshold,
        logprob_threshold=logprob_threshold,
        no_speech_threshold=no_speech_threshold,
        condition_on_previous_text=condition_on_previous_text,
        initial_prompt=initial_prompt,
        carry_initial_prompt=carry_initial_prompt,
        word_timestamps=word_timestamps,
        prepend_punctuations=prepend_punctuations,
        append_punctuations=append_punctuations,
        clip_timestamps=clip_timestamps,
        hallucination_silence_threshold=hallucination_silence_threshold,
    )
    revoked = self._activation is not None and not (
        self._activation.active
        and self._dispatch._eligible(("whisper", "openai-whisper"), "whisper")
    )
    try:
        reason = "inactive" if revoked else unsupported(options, decode_options)
        if not reason and self._changed():
            reason = "model changed after loading"
    except Exception as failure:  # the original says what is wrong with the options, if anything is
        reason = f"{MISTAKE} ({type(failure).__name__}: {failure})"
    if reason:
        self._dispatch.note_delegation(
            self.tinyfused, reason, warn=reason != "inactive"
        )
        result: Dict[str, Any] = self._get_stock().transcribe(
            audio, **options, **decode_options
        )
        return result

    def attempt() -> Dict[str, Any]:
        output: Dict[str, Any] = _NativeTranscription(self, options, decode_options).run(audio)
        self._dispatch.count_accelerated(self.tinyfused)
        return output

    answer: Dict[str, Any] = self._dispatch.or_original(
        self.tinyfused, attempt, lambda: self._get_stock().transcribe(audio, **options, **decode_options)
    )
    return answer


class _NativeTranscription:
    """One ``transcribe`` call on the native core, window by window."""

    def __init__(
        self, model: Any, options: Dict[str, Any], decode_options: Dict[str, Any]
    ) -> None:
        self.model = model
        self.core: WhisperCore = model._core
        self.options = options
        self.decode_options = decode_options
        self.thresholds = {
            key: options[key]
            for key in (
                "compression_ratio_threshold",
                "logprob_threshold",
                "no_speech_threshold",
            )
        }
        self.schedule = temperatures(options["temperature"])
        self.verbose = options["verbose"]
        self.audio: Optional[np.ndarray] = None
        self.stock_mel: Any = None

    @contextmanager
    def _native(self, operation: str) -> Iterator[None]:
        """Classify native failures while preserving upstream argument errors."""
        try:
            yield
        except Exception as error:
            self.model._dispatch.accelerator_failed(
                self.model.tinyfused, error, "whisper " + operation
            )

    def _encode(self, seek: int, size: int) -> None:
        model = self.model
        with self._native("encode"):
            model.tinyfused["total_ms_enc"] += self.core.encode(
                None, seek, size, model._lpc, model._xq
            )

    def run(self, audio: Any) -> Dict[str, Any]:
        import numpy as np
        from whisper.tokenizer import get_tokenizer  # type: ignore[import-not-found]

        model, record = self.model, self.model.tinyfused
        if isinstance(audio, (str, Path, np.ndarray)):
            self.audio = model._load_audio(audio)
        else:  # a torch tensor
            self.audio = np.ascontiguousarray(
                audio.detach().cpu().numpy(), dtype=np.float32
            )
        language = self.decode_options.get("language")
        with self.core._lock:
            with self._native("compute_mel"):
                n_frames, ms_mel = self.core.compute_mel(self.audio, pad_mode=0)
                content_frames = n_frames - 3000
                record["total_ms_mel"] += ms_mel
            first_encoded = False
            if language is None:
                language, first_encoded = self._detect_language(content_frames)
                # A sampled retry then does not detect it again from its own window.
                self.decode_options = {**self.decode_options, "language": language}
            tokenizer = get_tokenizer(
                model.is_multilingual,
                num_languages=model.num_languages,
                language=language,
                task=self.decode_options.get("task", "transcribe"),
            )
            result = self._windows(tokenizer, content_frames, first_encoded)
        return {**result, "language": language}

    def _detect_language(self, content_frames: int) -> Tuple[str, bool]:
        import numpy as np
        from whisper.tokenizer import get_tokenizer

        model = self.model
        if not model.is_multilingual:
            return "en", False
        if self.verbose:
            print(
                "Detecting language using up to the first 30 seconds. "
                "Use `--language` to specify the language"
            )
        tok = get_tokenizer(True, num_languages=model.num_languages)
        self._encode(0, min(3000, content_frames))
        codes = list(tok.all_language_codes)
        with self._native("detect_language"):
            probs = self.core.detect_language(
                tok.sot, list(tok.all_language_tokens), model._dq, model._lq, model._xq
            )
            if np.shape(probs) != (len(codes),) or not np.isfinite(probs).all():
                raise ValueError("Invalid Whisper language probabilities")
            language = codes[int(np.argmax(probs))]
        if self.verbose is not None:
            from whisper.tokenizer import LANGUAGES

            print(f"Detected language: {LANGUAGES[language].title()}")
        return language, True

    @staticmethod
    def _suppress_ids(suppress: Any, tokenizer: Any) -> list[int]:
        if isinstance(suppress, str):
            ids = [int(t) for t in suppress.split(",") if t.strip()]
        else:
            ids = [int(t) for t in suppress]
        if -1 in ids:
            ids = [t for t in ids if t >= 0] + list(tokenizer.non_speech_tokens)
        ids += [
            tokenizer.transcribe,
            tokenizer.translate,
            tokenizer.sot,
            tokenizer.sot_prev,
            tokenizer.sot_lm,
        ]
        if tokenizer.no_speech is not None:
            ids.append(tokenizer.no_speech)
        return ids

    def _suppress_mask(self, tokenizer: Any) -> np.ndarray:
        import numpy as np

        suppress = self.decode_options.get("suppress_tokens", "-1")
        mask = np.zeros(self.core.vocab, dtype=np.uint8)
        if not suppress:  # the original then adds no filter at all
            return mask
        for sid in self._suppress_ids(suppress, tokenizer):
            if 0 <= sid < self.core.vocab:
                mask[sid] = 1
        return mask

    def _native_decode(
        self, tokenizer: Any, prompt_tokens: Sequence[int], mask: np.ndarray
    ) -> Dict[str, Any]:
        model, opts = self.model, self.decode_options
        without_ts = bool(opts.get("without_timestamps", False))
        prompt: List[int] = []
        if prompt_tokens:
            prompt = [tokenizer.sot_prev] + list(
                prompt_tokens[-(model.dims.n_text_ctx // 2 - 1) :]
            )
        sot_idx = len(prompt)
        prompt += list(
            tokenizer.sot_sequence_including_notimestamps
            if without_ts
            else tokenizer.sot_sequence
        )
        max_initial = opts.get("max_initial_timestamp", 1.0)
        beam = int(opts.get("beam_size") or 1)
        arguments = (
            prompt,
            sot_idx,
            tokenizer.no_speech if tokenizer.no_speech is not None else -1,
            mask,
            beam,
            float(opts.get("patience") or 1.0),
            1.0,  # length**1: openai-whisper's default (length_penalty=None)
            # The last step may read the last position: its token is never read back.
            min(model.dims.n_text_ctx // 2, model.dims.n_text_ctx - len(prompt) + 1),
            tokenizer.eot,
            tokenizer.no_timestamps if tokenizer.no_timestamps is not None else -1,
            tokenizer.timestamp_begin,
            tokenizer.encode(" ")[0],
            not without_ts,
            True,  # suppress_blank: other calls stay with the original
            # None and 0 both mean no limit.
            int(round(max_initial / 0.02)) if max_initial else -1,
            model._dq,
            model._lq,
            model._xq,
            model._spb,
        )
        # By name: the CUDA core has another argument before it.
        candidates = max_candidates(beam, opts.get("patience"))
        with self._native("decode"):
            tokens, cum_lp, _, no_speech, ms_dec = self.core.decode(
                *arguments, openai_candidates=candidates
            )
            tokens = list(tokens)
            model.tinyfused["total_ms_dec"] += ms_dec
        return {
            "tokens": tokens,
            "avg_logprob": cum_lp / (len(tokens) + 1),
            "no_speech_prob": no_speech,
            "compression_ratio": compression_ratio(tokenizer.decode(tokens).strip()),
            "temperature": 0.0,
        }

    def _sampled_decode(
        self, seek: int, size: int, prompt_tokens: Sequence[int]
    ) -> Dict[str, Any]:
        """Retry one window at the schedule's nonzero temperatures, as openai-whisper.

        Sampling has no native kernel, so these windows run in the original model.
        """
        import torch  # type: ignore[import-not-found]
        from whisper.audio import (  # type: ignore[import-not-found]
            N_FRAMES,
            N_SAMPLES,
            log_mel_spectrogram,
            pad_or_trim,
        )
        from whisper.decoding import DecodingOptions  # type: ignore[import-not-found]

        stock = self.model._get_stock()
        record = self.model.tinyfused
        record["sampled_windows"] = record.get("sampled_windows", 0) + 1
        self.model._dispatch.count_original(
            record
        )  # this window is decoded by the stock model
        seen = record.setdefault("fallback_reasons", {})
        if SAMPLED not in seen:
            self.model._dispatch.warn_load_fallback(
                "whisper", "unsupported upstream call", SAMPLED
            )
        seen[SAMPLED] = seen.get(SAMPLED, 0) + 1
        if self.stock_mel is None:
            self.stock_mel = log_mel_spectrogram(
                self.audio, stock.dims.n_mels, padding=N_SAMPLES
            )
        fp16 = self.decode_options.get("fp16", True) and str(stock.device) != "cpu"
        segment = (
            pad_or_trim(self.stock_mel[:, seek : seek + size], N_FRAMES)
            .to(stock.device)
            .to(torch.float16 if fp16 else torch.float32)
        )
        kwargs = {
            k: v
            for k, v in self.decode_options.items()
            if k not in ("beam_size", "patience")
        }
        kwargs.update(fp16=fp16, prompt=list(prompt_tokens))
        result: Dict[str, Any] = {}
        for t in self.schedule[1:]:
            decoded = stock.decode(segment, DecodingOptions(**kwargs, temperature=t))
            result = {
                "tokens": list(decoded.tokens),
                "avg_logprob": decoded.avg_logprob,
                "no_speech_prob": decoded.no_speech_prob,
                "compression_ratio": decoded.compression_ratio,
                "temperature": t,
            }
            if not needs_fallback(result, self.thresholds):
                break
        return result

    def _decode_window(
        self,
        tokenizer: Any,
        seek: int,
        size: int,
        prompt_tokens: Sequence[int],
        mask: np.ndarray,
    ) -> Dict[str, Any]:
        result = self._native_decode(tokenizer, prompt_tokens, mask)
        if len(self.schedule) > 1 and needs_fallback(result, self.thresholds):
            result = self._sampled_decode(seek, size, prompt_tokens)
        return result

    def _skip_silence(self, result: Dict[str, Any]) -> bool:
        nst = self.thresholds["no_speech_threshold"]
        lpt = self.thresholds["logprob_threshold"]
        if nst is None or result["no_speech_prob"] <= nst:
            return False
        return lpt is None or result["avg_logprob"] <= lpt

    def _windows(
        self, tokenizer: Any, content_frames: int, first_encoded: bool
    ) -> Dict[str, Any]:
        mask = self._suppress_mask(tokenizer)
        initial = self.options["initial_prompt"]
        all_tokens: List[int] = (
            tokenizer.encode(" " + initial.strip()) if initial is not None else []
        )
        n_initial = len(all_tokens)
        all_segments: List[Dict[str, Any]] = []
        prompt_reset_since = 0
        seek = 0
        while seek < content_frames:
            size = min(3000, content_frames - seek)
            if not (seek == 0 and first_encoded):
                self._encode(seek, size)
            first_encoded = False
            result = self._decode_window(
                tokenizer, seek, size, all_tokens[prompt_reset_since:], mask
            )
            if self._skip_silence(result):
                seek += size
                continue
            segments, advance = _split_segments(tokenizer, result, seek, size)
            self._print(segments)
            _append_segments(segments, all_segments, all_tokens)
            seek += advance
            # The original does not feed the text of a hot window to the next one.
            hot = result["temperature"] > 0.5
            if hot or not self.options["condition_on_previous_text"]:
                prompt_reset_since = len(all_tokens)
        return {
            "text": tokenizer.decode(all_tokens[n_initial:]),
            "segments": all_segments,
        }

    def _print(self, segments: List[Dict[str, Any]]) -> None:
        if not self.verbose:
            return
        from whisper.utils import format_timestamp, make_safe  # type: ignore[import-not-found]

        for s in segments:
            start, end = format_timestamp(s["start"]), format_timestamp(s["end"])
            print(make_safe(f"[{start} --> {end}] {s['text']}"))


def _append_segments(
    segments: List[Dict[str, Any]],
    all_segments: List[Dict[str, Any]],
    all_tokens: List[int],
) -> None:
    """Assign transcript-wide IDs and carry only nonempty segments into the prompt."""
    for segment in segments:
        if segment["start"] == segment["end"] or not segment["text"].strip():
            segment.update(text="", tokens=[], words=[])
        all_segments.append({"id": len(all_segments), **segment})
        all_tokens.extend(segment["tokens"])


def _make_segment(
    tokenizer: Any,
    result: Dict[str, Any],
    seek: int,
    start: float,
    end: float,
    toks: Sequence[int],
) -> Dict[str, Any]:
    eot = tokenizer.eot
    return {
        "seek": seek,
        "start": start,
        "end": end,
        "text": tokenizer.decode([t for t in toks if t < eot]),
        "tokens": list(toks),
        "temperature": result["temperature"],
        "avg_logprob": result["avg_logprob"],
        "compression_ratio": result["compression_ratio"],
        "no_speech_prob": result["no_speech_prob"],
    }


def _split_segments(
    tokenizer: Any, result: Dict[str, Any], seek: int, size: int
) -> Tuple[List[Dict[str, Any]], int]:
    """Cut one decoded window into timestamped segments; return them and the advance."""
    tokens: List[int] = result["tokens"]
    ts_begin = tokenizer.timestamp_begin
    offset = seek * 160 / 16000.0
    cuts = _timestamp_cuts(tokens, ts_begin)
    if cuts:
        segments, last = [], 0
        for cut in cuts:
            part = tokens[last:cut]
            segments.append(
                _make_segment(
                    tokenizer,
                    result,
                    seek,
                    offset + (part[0] - ts_begin) * 0.02,
                    offset + (part[-1] - ts_begin) * 0.02,
                    part,
                )
            )
            last = cut
        advance = size if last == len(tokens) else (tokens[last - 1] - ts_begin) * 2
        return segments, advance
    duration = size * 0.01
    stamps = [t for t in tokens if t >= ts_begin]
    if stamps and stamps[-1] != ts_begin:
        duration = (stamps[-1] - ts_begin) * 0.02
    return [_make_segment(tokenizer, result, seek, offset, offset + duration, tokens)], size


def _timestamp_cuts(tokens: Sequence[int], start: int) -> list[int]:
    """Split at adjacent timestamps and keep a final closed segment."""
    stamps = [token >= start for token in tokens]
    cuts = [i for i in range(1, len(stamps)) if stamps[i - 1] and stamps[i]]
    if cuts and stamps[-2:] == [False, True]:
        cuts.append(len(tokens))
    return cuts
