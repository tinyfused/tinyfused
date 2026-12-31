# SPDX-License-Identifier: MIT
"""Shared ZONOS3 Mini ctypes bindings, sampling, and synthesis logic for CUDA and Metal."""

from __future__ import annotations

import ctypes
import hashlib
import math
from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import bind_signatures, decode_last_error, native_call

SAMPLE_RATE = 44100
FRAME_RATE = 15
SAMPLES_PER_FRAME = 2940
CODEBOOKS = 10
CODEBOOK_SIZE = 4096
EOA = 4096
AUDIO_PAD = 4097
AUDIO_VOCAB = 4098
TEXT_PAD = 8196
MAX_CONTEXT = 32768
MAX_FRAMES = 1024

_PTR, _INT, _REAL = ctypes.c_void_p, ctypes.c_int, ctypes.c_double

_COMMON_SIGNATURES = {
    "create": ([ctypes.c_char_p, ctypes.c_char_p, _INT], _PTR),
    "destroy": ([_PTR], None),
    "last_error": ([], ctypes.c_char_p),
    "reset": ([_PTR], _INT),
    "forward": ([_PTR, _PTR, _INT, _PTR, _INT, _PTR, _INT, _PTR, _INT, _PTR, _PTR], _INT),
    "decode": ([_PTR, _PTR, _INT, _PTR], _INT),
}

_CUDA_SIGNATURES = {
    "generate": (
        [
            _PTR, _PTR, _PTR, _INT, _INT, _INT, _INT, _INT,
            _REAL, _INT, _REAL, _REAL, _REAL, _INT, _INT, _PTR, _PTR,
        ],
        _INT,
    ),
}

_METAL_SIGNATURES = {
    "decoder_create": ([ctypes.c_char_p, ctypes.c_char_p], _PTR),
    "decode_kernels": ([_PTR], _INT),
}


def bind_zonos3_lib(lib: Any, *, cuda: bool) -> Any:
    """Bind ``tf_zonos3_*`` ctypes signatures on ``lib``."""
    extra = _CUDA_SIGNATURES if cuda else _METAL_SIGNATURES
    return bind_signatures(lib, "tf_zonos3", {**_COMMON_SIGNATURES, **extra})


def load_zonos3_lib(
    path: Path | None,
    *,
    cuda: bool,
    lib_file: str,
    env_var: str,
    pkg_file: str,
    loader: Callable[[str], Any],
    load_library: Callable[[str], Any],
) -> Any:
    """Locate, load, and bind the ZONOS3 native library for CUDA or Metal."""
    import os

    if path is not None:
        lib = loader(str(path))
    else:
        try:
            lib = load_library("zonos3")
        except KeyError:
            locations = [Path(pkg_file).resolve().parents[1] / "_libs"]
            override = os.environ.get(env_var)
            if override:
                locations.insert(0, Path(override))
            resolved = next(
                (p / lib_file for p in locations if (p / lib_file).is_file()), None
            )
            if resolved is None:
                raise FileNotFoundError(
                    f"Build {lib_file} and set {env_var} or pass lib_path"
                ) from None
            lib = loader(str(resolved))
    return bind_zonos3_lib(lib, cuda=cuda)


def address(data: Any) -> int | None:
    return None if data is None else int(data.ctypes.data)


def checked_array(value: Any, dtype: str, shape: tuple[int, ...], label: str) -> Any:
    data = np.asarray(value)
    if data.shape != shape or data.dtype.kind not in (
        "iu" if dtype == "<i4" else "fiu"
    ):
        raise ValueError(f"Invalid {label} shape or dtype, expected {shape}")
    if dtype == "<i4" and (np.any(data < 0) or np.any(data > np.iinfo(np.int32).max)):
        raise ValueError(f"{label} is outside the int32 range")
    data = np.ascontiguousarray(data, dtype=dtype)
    if not np.isfinite(data).all():
        raise ValueError(f"{label} must be finite")
    return data


def checked_frames(value: Any) -> Any:
    data = np.asarray(value)
    if (
        data.ndim != 2
        or data.shape[1] != CODEBOOKS
        or not 1 <= data.shape[0] <= MAX_FRAMES
    ):
        raise ValueError(f"Expected [frames, {CODEBOOKS}] with 1 to {MAX_FRAMES} frames")
    data = checked_array(data, "<i4", tuple(data.shape), "audio codes")
    if np.any(data >= CODEBOOK_SIZE):
        raise ValueError("Audio code is outside the vocabulary")
    return data


def pad_rows(count: int) -> Any:
    rows = np.full((count, CODEBOOKS + 1), AUDIO_PAD, dtype=np.int32)
    rows[:, CODEBOOKS] = TEXT_PAD
    return rows


def delay_codes(codes: Any, *, flush: bool) -> Any:
    rows = pad_rows(len(codes) + (CODEBOOKS - 1 if flush else 0))
    for cb in range(CODEBOOKS):
        length = min(len(codes), len(rows) - cb)
        if length > 0:
            rows[cb : cb + length, cb] = codes[:length, cb]
    return rows


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0.75
    top_k: int = 80
    min_p: float = 0.0
    top_p: float = 0.69
    repetition_penalty: float = 2.4
    repetition_window: int = 96
    repetition_codebooks: int = 6
    greedy: bool = False
    seed: int = 0

    def _validate_ranges(self) -> None:
        if (
            not math.isfinite(self.temperature)
            or self.temperature < 0
            or not 0 <= self.min_p <= 1
            or not 0 < self.top_p <= 1
        ):
            raise ValueError("Invalid temperature or min-p")
        if type(self.top_k) is not int or not 0 <= self.top_k <= AUDIO_VOCAB:
            raise ValueError("Invalid top-k")
        if not math.isfinite(self.repetition_penalty) or self.repetition_penalty < 1:
            raise ValueError("Invalid repetition penalty")

    def __post_init__(self) -> None:
        self._validate_ranges()
        if type(self.repetition_window) is not int or self.repetition_window < 0:
            raise ValueError("Invalid repetition window")
        if (
            type(self.repetition_codebooks) is not int
            or not 0 <= self.repetition_codebooks <= CODEBOOKS
        ):
            raise ValueError("Invalid repetition codebook count")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("Expected a non-negative seed")


def sample_token(
    logits: Any, options: Sampling, seed: Any, permit_eoa: bool, history: Any = None
) -> int:
    scores = logits[: CODEBOOK_SIZE + int(permit_eoa)].astype(np.float64)
    if history is not None and options.repetition_penalty > 1:
        tokens = np.unique(history[history < CODEBOOK_SIZE])
        played = scores[tokens]
        scores[tokens] = np.where(
            played > 0,
            played / options.repetition_penalty,
            played * options.repetition_penalty,
        )
    if options.greedy or options.temperature == 0:
        return int(np.argmax(scores))
    scores = (scores - scores.max()) / options.temperature
    if 0 < options.top_k < len(scores):
        kth = np.partition(scores, -options.top_k)[-options.top_k]
        scores[scores < kth] = -math.inf
    probability = np.exp(scores)
    if options.top_p < 1:
        order = np.argsort(-probability, kind="stable")
        sorted_prob = probability[order]
        preceding_mass = np.cumsum(sorted_prob) - sorted_prob
        probability[order[preceding_mass > options.top_p * sorted_prob.sum()]] = 0
    if options.min_p:
        probability[probability < options.min_p * probability.max()] = 0
    return int(seed.choice(len(scores), p=probability / probability.sum()))


@dataclass(frozen=True)
class Synthesis:
    audio: Any
    codes: Any
    sample_rate: int = SAMPLE_RATE


def zonos3_error(self: Any) -> str:
    return decode_last_error(
        self._lib, "tf_zonos3_last_error", "ZONOS3 native call failed"
    )


@native_call
def zonos3_decode(self: Any, codes: Any) -> Any:
    """Decode complete, undelayed codec frames to mono float32 audio."""
    frames = checked_frames(codes)
    out = np.empty(len(frames) * SAMPLES_PER_FRAME, dtype=np.float32)
    if self._lib.tf_zonos3_decode(
        self._handle, address(frames), len(frames), address(out)
    ):
        raise RuntimeError(self._error())
    return out


def zonos3_tensor_bytes(self: Any, name: str) -> bytes:
    entry = self._tensors[name]
    with self._weights.open("rb") as file:
        file.seek(entry["offset"])
        data = file.read(entry["nbytes"])
    if len(data) != entry["nbytes"]:
        raise ValueError(f"Truncated ZONOS3 tensor {name}")
    return data


def zonos3_tensor(self: Any, name: str, dtype: str) -> Any:
    return np.frombuffer(self._tensor_bytes(name), dtype=dtype).reshape(
        self._tensors[name]["shape"]
    )


def zonos3_text_ids(self: Any, text: str) -> list[int]:
    if self._tokenizer is None:
        try:
            from tokenizers import Tokenizer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("Install tokenizers to encode ZONOS3 text") from exc
        self._tokenizer = Tokenizer.from_str(
            self._tensor_bytes("tokenizer.json").decode("utf-8")
        )
    payload: list[int] = self._tokenizer.encode(text, add_special_tokens=False).ids
    if any(not 0 <= value < 8192 for value in payload):
        raise ValueError("Unexpected SuperBPE token")
    return [2, *(4 + value for value in payload), 3]


def _apply_steering_control(
    engine: Any,
    name: str,
    strength: float,
    source: int,
    idx: int,
    speaker: Any,
    raw: Any,
    delta: Any,
) -> None:
    vector = engine._tensor(f"steer.dir.{idx}", "<f4")
    if source == -1:
        if speaker is None:
            raise ValueError(f"Steering control {name!r} requires a speaker embedding")
        raw += strength * vector
    elif 0 <= source < 23:
        delta[source] += strength * vector
    else:
        raise ValueError(f"Invalid steering bank source {source}")


def zonos3_controls(
    self: Any, speaker: Any, controls: Mapping[str, float] | None
) -> tuple[Any, Any]:
    if not controls:
        return speaker, None
    directions: dict[str, int] = self._config.get("steering", {})
    indices = {name: index for index, name in enumerate(directions)}
    delta = np.zeros((23, 1024), dtype=np.float32)
    raw = np.zeros(192, dtype=np.float32)
    for name, strength in sorted(controls.items()):
        if name not in directions or not math.isfinite(strength):
            raise ValueError(f"Unknown or invalid steering control {name!r}")
        _apply_steering_control(
            self, name, strength, directions[name], indices[name], speaker, raw, delta
        )
    if np.any(raw):
        moved = speaker + raw
        speaker = moved * (
            np.linalg.norm(speaker) / max(float(np.linalg.norm(moved)), 1e-8)
        )
    return speaker, delta


@native_call
def zonos3_reset(self: Any) -> None:
    if self._lib.tf_zonos3_reset(self._handle):
        raise RuntimeError(self._error())


def _validate_forward_arrays(
    rows: Any,
    speaker: Any,
    speaker_row: int,
    buckets: Sequence[int] | None,
    condition_row: int,
    deltas: Any,
) -> tuple[Any, Any, Any, Any]:
    arr = np.asarray(rows)
    if arr.ndim != 2 or arr.shape[1] != CODEBOOKS + 1 or not 1 <= len(arr) <= MAX_CONTEXT:
        raise ValueError("Expected [rows, 11] input ids")
    if not -1 <= speaker_row < len(arr) or not -1 <= condition_row < len(arr):
        raise ValueError("Conditioning row is outside the input")
    ids = checked_array(arr, "<i4", tuple(arr.shape), "input ids")
    embedding = None if speaker is None else checked_array(speaker, "<f4", (192,), "speaker")
    condition = None if buckets is None else checked_array(buckets, "<i4", (3,), "condition buckets")
    delta = None if deltas is None else checked_array(deltas, "<f4", (23, 1024), "steering deltas")
    return ids, embedding, condition, delta


@native_call
def zonos3_forward(
    self: Any,
    rows: Any,
    *,
    speaker: Any = None,
    speaker_row: int = -1,
    buckets: Sequence[int] | None = None,
    condition_row: int = -1,
    deltas: Any = None,
    graph: bool = True,
) -> tuple[Any, Any]:
    """Return the last row's softcapped logits and all ten MoE route pairs."""
    ids, embedding, condition, delta = _validate_forward_arrays(
        rows, speaker, speaker_row, buckets, condition_row, deltas
    )
    out = np.empty((CODEBOOKS, AUDIO_VOCAB), dtype=np.float32)
    routes = np.empty((10, 2), dtype=np.int32)
    if self._lib.tf_zonos3_forward(
        self._handle,
        address(ids),
        len(ids),
        address(embedding),
        speaker_row,
        address(condition),
        condition_row,
        address(delta),
        graph,
        address(out),
        address(routes),
    ):
        raise RuntimeError(self._error())
    return out, routes


def zonos3_prompt(
    self: Any, text: str, embedding: Any, reference: Any, silence: Any
) -> tuple[Any, int, int]:
    blocks = []
    speaker_row = -1
    if embedding is not None:
        speaker_row = 0
        blocks.append(pad_rows(1))
    if reference is not None:
        blocks.append(delay_codes(reference, flush=True))
    condition_row = sum(len(block) for block in blocks)
    tokens = self._text_ids(text)
    text_rows = pad_rows(len(tokens))
    text_rows[:, CODEBOOKS] = tokens
    blocks.extend((pad_rows(3), text_rows, delay_codes(silence, flush=False)))
    return np.concatenate(blocks), speaker_row, condition_row


def zonos3_sample_on_host(
    self: Any,
    stream: Any,
    logits: Any,
    first: int,
    end: int,
    min_frames: int,
    sampling: Sampling,
    random: Any,
    delta: Any,
    *,
    forward_graph: bool = False,
) -> int:
    """Fill the stream from row ``first`` on and return the first frame past the audio."""
    for row in range(first, len(stream)):
        for cb in range(min(row + 1, CODEBOOKS)):
            frame = row - cb
            if frame < end:
                history = None
                if cb < sampling.repetition_codebooks:
                    start = max(first, row - sampling.repetition_window)
                    history = stream[start:row, cb]
                code = sample_token(
                    logits[cb], sampling, random, frame >= first + min_frames, history
                )
                stream[row, cb] = code
                if code == EOA:
                    end = min(end, frame)
        if row >= end + CODEBOOKS - 2 or row + 1 == len(stream):
            break
        next_row = pad_rows(1)
        next_row[0, :CODEBOOKS] = stream[row]
        logits, _ = self.forward(next_row, deltas=delta, graph=forward_graph)
    return end


def _compute_condition_buckets(
    config: Mapping[str, Any],
    loudness: float | None,
    fmax: float | None,
    speaking_rate: float | None,
) -> list[int]:
    buckets: list[int] = []
    for name, val in zip(
        ("loudness", "fmax", "speaking_rate"),
        (loudness, fmax, speaking_rate),
        strict=True,
    ):
        edges: list[float] = config[f"condition.edges.{name}"]
        if val is not None and not math.isfinite(val):
            raise ValueError(f"{name} must be finite")
        buckets.append(len(edges) + 1 if val is None else bisect_right(edges, val))
    return buckets


def _run_gpu_generate(
    engine: Any,
    stream: Any,
    delta: Any,
    first: int,
    min_frames: int,
    end: int,
    sampling: Sampling,
    random: Any,
) -> int:
    draws = random.random((len(stream) - first, CODEBOOKS))
    last = ctypes.c_int(end)
    if engine._lib.tf_zonos3_generate(
        engine._handle,
        address(draws),
        address(delta),
        first,
        first + min_frames,
        end,
        len(stream),
        sampling.greedy or sampling.temperature == 0,
        sampling.temperature or 1.0,
        sampling.top_k,
        sampling.top_p,
        sampling.min_p,
        sampling.repetition_penalty,
        sampling.repetition_window,
        sampling.repetition_codebooks,
        address(stream),
        ctypes.byref(last),
    ):
        raise RuntimeError(engine._error())
    return last.value


def _validate_synth_budget(text: str, max_frames: int, min_frames: int) -> None:
    if not text.strip():
        raise ValueError("ZONOS3 requires nonempty text")
    bad = (
        type(max_frames) is not int
        or type(min_frames) is not int
        or not 0 <= min_frames <= max_frames <= MAX_FRAMES
        or max_frames == 0
    )
    if bad:
        raise ValueError("Invalid synthesis frame budget")


def _prepare_synthesis_prompt(
    engine: Any,
    text: str,
    speaker: Any,
    reference_codes: Any,
    use_preset: bool,
    loudness: float | None,
    fmax: float | None,
    speaking_rate: float | None,
    steering: Mapping[str, float] | None,
    max_frames: int,
    min_frames: int,
) -> tuple[Any, Any, int, list[int], int, Any, Any]:
    _validate_synth_budget(text, max_frames, min_frames)
    if (
        use_preset
        and speaker is None
        and reference_codes is None
        and "preset.embedding" in engine._tensors
    ):
        speaker = engine._tensor("preset.embedding", "<f4")
        reference_codes = engine._tensor("preset.codes", "<i4")
    embedding = None if speaker is None else checked_array(speaker, "<f4", (192,), "speaker")
    embedding, delta = engine._controls(embedding, steering)
    reference = None if reference_codes is None else checked_frames(reference_codes)
    buckets = _compute_condition_buckets(engine._config, loudness, fmax, speaking_rate)
    silence = np.broadcast_to(
        np.array(engine._config["silence_frame"], dtype=np.int32), (3, CODEBOOKS)
    )
    rows, speaker_row, condition_row = engine._prompt(text, embedding, reference, silence)
    if len(rows) + max_frames + (CODEBOOKS - 1) > MAX_CONTEXT:
        raise ValueError("Prompt and generation exceed the ZONOS3 context")
    return rows, embedding, speaker_row, buckets, condition_row, delta, silence


def make_zonos3_methods(
    *,
    has_gpu_generate: bool,
    model_id: str,
    default_voice: str,
    pack_weights_fn: Callable[..., Any],
    default_cache_dir_fn: Callable[[str], Path],
) -> dict[str, Any]:
    @classmethod
    def from_pretrained(
        cls: type[Any],
        model: str | Path = model_id,
        *,
        weights: Path | None = None,
        voice: str | None = default_voice,
        steering: bool = True,
        lib_path: Path | None = None,
        shader: Path | None = None,
        device: int = 0,
    ) -> Any:
        arguments = repr((str(model), voice, steering)).encode("utf-8")
        bundle = hashlib.sha256(arguments).hexdigest()[:20]
        destination = weights or default_cache_dir_fn("zonos3") / f"{bundle}.tfw"
        pack_weights_fn(model, destination, voice=voice, steering=steering)
        return cls(destination, lib_path=lib_path, shader=shader, device=device)

    @native_call
    def synthesize(
        self: Any,
        text: str,
        *,
        speaker: Any = None,
        reference_codes: Any = None,
        use_preset: bool = True,
        loudness: float | None = None,
        fmax: float | None = None,
        speaking_rate: float | None = None,
        steering: Mapping[str, float] | None = None,
        sampling: Sampling = Sampling(),
        max_frames: int = 256,
        min_frames: int = 1,
        graph: bool = True,
    ) -> Synthesis:
        """Generate and decode up to ``max_frames`` undelayed frames from a text request."""
        rows, embedding, speaker_row, buckets, condition_row, delta, silence = (
            _prepare_synthesis_prompt(
                self,
                text,
                speaker,
                reference_codes,
                use_preset,
                loudness,
                fmax,
                speaking_rate,
                steering,
                max_frames,
                min_frames,
            )
        )
        delay = CODEBOOKS - 1
        self.reset()
        logits, _ = self.forward(
            rows,
            speaker=embedding,
            speaker_row=speaker_row,
            buckets=buckets,
            condition_row=condition_row,
            deltas=delta,
            graph=False,
        )
        random = np.random.default_rng(sampling.seed)
        stream = np.full(
            (len(silence) + max_frames + delay, CODEBOOKS), AUDIO_PAD, dtype=np.int32
        )
        stream[: len(silence)] = delay_codes(silence, flush=False)[:, :CODEBOOKS]
        end = len(silence) + max_frames
        if has_gpu_generate and graph:
            end = _run_gpu_generate(
                self, stream, delta, len(silence), min_frames, end, sampling, random
            )
        else:
            end = self._sample_on_host(
                stream,
                logits,
                len(silence),
                end,
                min_frames,
                sampling,
                random,
                delta,
                forward_graph=False if has_gpu_generate else graph,
            )
        frames = np.stack(
            [stream[cb : end + cb, cb] for cb in range(CODEBOOKS)], axis=1
        )
        generated = frames[len(silence) :]
        if not len(generated):
            return Synthesis(np.empty(0, dtype=np.float32), generated)
        # Prime the centered synthesis windows with the delayed silence frames.
        prefix = min(len(silence), MAX_FRAMES - len(generated))
        audio = self.decode(frames[len(silence) - prefix :])
        return Synthesis(audio[prefix * SAMPLES_PER_FRAME :], generated)

    return {
        "from_pretrained": from_pretrained,
        "_tensor_bytes": zonos3_tensor_bytes,
        "_tensor": zonos3_tensor,
        "_text_ids": zonos3_text_ids,
        "_controls": zonos3_controls,
        "reset": zonos3_reset,
        "forward": zonos3_forward,
        "_prompt": zonos3_prompt,
        "_sample_on_host": zonos3_sample_on_host,
        "synthesize": synthesize,
    }


ZONOS3_DECODER_METHODS = {
    "_error": zonos3_error,
    "decode": zonos3_decode,
}
