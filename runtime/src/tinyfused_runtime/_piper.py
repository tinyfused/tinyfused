# SPDX-License-Identifier: MIT
"""Keep Piper's public voice and session in charge of the API contract."""

from __future__ import annotations

import math
from threading import RLock
from typing import Any, Callable


def _valid_scale(config: Any, synthesis: Any, name: str) -> bool:
    value = None if synthesis is None else getattr(synthesis, name, False)
    if value is None:
        value = getattr(config, name)
    if type(value) not in (int, float) or not math.isfinite(value):
        return False
    low = 0 if name != "length_scale" else None
    return (0 < value <= 2) if low is None else (0 <= value <= 2)


def _supported(config: Any, synthesis: Any, ids: Any, vocab_size: int) -> bool:
    if config.num_speakers != 1 or type(ids) is not list or not ids:
        return False
    if not all(type(i) is int and 0 <= i < vocab_size for i in ids):
        return False
    scales = ("length_scale", "noise_scale", "noise_w_scale")
    if not all(_valid_scale(config, synthesis, name) for name in scales):
        return False
    return synthesis is None or hasattr(synthesis, "speaker_id")


def bind_voice(
    voice: Any, native: Any, count_original: Callable[..., None]
) -> Callable[..., Any]:
    """Route only standard single-output voices with the original session."""
    original = voice.phoneme_ids_to_audio
    session, config = voice.session, voice.config
    run = getattr(session, "run", None)
    meta = native.tinyfused
    native.config = config
    native.session = session
    lifecycle = RLock()
    closed = False

    def close() -> None:
        nonlocal closed
        with lifecycle:
            if closed:
                return
            closed = True
            meta["accelerated"] = False
            native.close()

    def synthesize(
        phoneme_ids: list[int], syn_config: Any = None, include_alignments: bool = False
    ) -> Any:
        # Keep admission and dispatch together. Never hold the lock in stock code.
        with lifecycle:
            if (
                voice.session is session
                and voice.config is config
                and getattr(session, "run", None) == run
                and type(include_alignments) is bool
                and _supported(config, syn_config, phoneme_ids, meta["vocab_size"])
                and not closed
            ):
                audio = native.phoneme_ids_to_audio(phoneme_ids, syn_config)
                # A single ONNX output carries no durations.
                return (audio, None) if include_alignments else audio

        count_original(meta)
        return original(phoneme_ids, syn_config, include_alignments)

    voice.tinyfused = meta
    meta["lazy_ort"] = False
    voice.close = close
    return synthesize
