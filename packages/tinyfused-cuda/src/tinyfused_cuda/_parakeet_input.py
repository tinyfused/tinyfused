# SPDX-License-Identifier: MIT
"""The features of ``ParakeetFeatureExtractor`` in Transformers on the card of an open engine.

For a batch of clips they take longer on the processor than the network takes on the card. The caller gets tensors on the
processor in FP32, as from the original. Every reason to leave a call to the original is known before the card gets any of its
waves, also that a value in them is not finite. A failure after that is an error of the call.
"""

from __future__ import annotations

import importlib
import os
import threading
import zlib
from collections.abc import Callable
from functools import wraps
from typing import Any
from weakref import WeakKeyDictionary

from . import _dropin as hooks

# The open engines, each with the settings that were compared with the original, and with a lock, because the filter bank
# of another extractor may take the place of the one in the engine.
_engines: WeakKeyDictionary[Any, tuple[dict[Any, Any], Any]] = WeakKeyDictionary()
_process = 0  # that opened them: one forked from it, such as a data loader, cannot use their card
_record = hooks.new_record("parakeet")  # counts the calls of all extractors

_FIXED = {"feature_size": 128, "sampling_rate": 16000, "hop_length": 160, "n_fft": 512, "win_length": 400}
_FIXED |= {"preemphasis": 0.97, "padding_value": 0.0, "padding_side": "right"}
_RATE, _HOP, _WINDOW, _BINS = 16000, 160, 400, 257
_MOST_CLIPS = 64
_MOST_FRAMES = 3000  # of a clip. The hook of ``generate`` takes more, with features from the original
_TOLERANCE = 1e-3  # of the normalised values, whose deviation is 1
_LOUDEST, _HEAVIEST = 1e12, 1e3  # samples and weights up to here keep every sum of the features inside FP32


def attach(engine: Any) -> None:
    global _process
    _process = os.getpid()
    _engines[engine] = {}, threading.Lock()


def _waves(np: Any, extractor: Any, speech: Any, options: dict[str, Any]) -> Any:
    """Return the waves of a call in FP32, if it asks for nothing but the features of whole clips, or None."""
    # The processor of the model adds the last two, and the original does not read them.
    if (
        type(extractor).__name__ != "ParakeetFeatureExtractor"
        or not type(extractor).__module__.startswith("transformers.")
        or options.keys() - {"return_attention_mask", "subsampling_factor"} != {"sampling_rate", "return_tensors"}
        or options["return_tensors"] != "pt"
        or options["sampling_rate"] != _RATE
        or any(getattr(extractor, name, None) != value for name, value in _FIXED.items())
    ):
        return None
    rows = [speech] if type(speech) is np.ndarray and speech.ndim == 1 else speech
    if type(rows) not in (np.ndarray, list, tuple) or not 0 < len(rows) <= _MOST_CLIPS:
        return None
    for row in rows:
        if (
            type(row) is not np.ndarray
            or row.ndim != 1
            or row.dtype not in (np.float32, np.float64)
            or not _WINDOW <= row.size < _MOST_FRAMES * _HOP
            or not (row.min() >= -_LOUDEST and row.max() <= _LOUDEST)  # also a value that is not finite
        ):
            return None
    return [np.ascontiguousarray(row, dtype=np.float32) for row in rows]


def _settings(np: Any, extractor: Any) -> tuple[Any, tuple[Any, ...]] | None:
    """The filter bank, and a key for all that the original reads besides the values that are fixed here.

    None for an extractor with methods of its own. The registry has the keys for as long as an engine is open, so a key
    must not hold the extractor.
    """
    cls, own, steps = type(extractor), vars(extractor), []
    for name in ("_torch_extract_fbank_features", "pad"):
        step = getattr(cls, name)
        mine = own.get(name, step)  # it may be the method of the class, bound to this extractor
        if mine is not step and not (getattr(mine, "__func__", None) is step and mine.__self__ is extractor):
            return None
        steps.append(step)
    try:
        bank = np.ascontiguousarray(extractor.mel_filters.numpy())
    except (AttributeError, RuntimeError, TypeError):  # not a plain tensor on the processor
        return None
    return bank, (bank.shape, bank.dtype.str, zlib.crc32(bank), *steps)


def _run(torch: Any, engine: Any, rows: Any) -> Any:
    lengths = [row.size // _HOP for row in rows]
    frames = max(lengths) + 1
    values = torch.empty((len(rows), frames, 128), dtype=torch.float32, device="cpu")
    mask = torch.arange(frames, device="cpu")[None, :] < torch.tensor(lengths, device="cpu")[:, None]
    if not engine.extract(rows, frames, values.data_ptr()):
        raise RuntimeError("the features of finite waves are not finite")
    return {"input_features": values, "attention_mask": mask}


def _example(np: Any, extractor: Any, bank: Any, original: Any) -> Any:
    """Two waves and the features that the original has for them, or None if the card cannot take this filter bank."""
    if not (bank.shape == (128, _BINS) and bank.min() >= 0 and bank.max() <= _HEAVIEST):
        return None
    at = np.arange(24000, dtype=np.float32) / _RATE
    noise = np.random.default_rng(0).standard_normal(24000).astype(np.float32)
    rows = [0.1 * noise, (np.float32(0.2) * np.sin(2000 * at**2) + np.float32(0.01) * noise)[:16100]]
    try:
        return rows, original(extractor, rows, sampling_rate=_RATE, return_tensors="pt")
    except Exception:  # noqa: BLE001 - the caller gets it from the original, for their own waves
        return None


def _agrees(torch: Any, expected: Any, found: Any) -> bool:
    """Whether the card gives the features of the original."""
    return (
        list(expected) == list(found)
        and all(expected[name].dtype == x.dtype and expected[name].shape == x.shape for name, x in found.items())
        and torch.equal(expected["attention_mask"], found["attention_mask"])
        and float((expected["input_features"] - found["input_features"]).abs().max()) <= _TOLERANCE
    )


def _prepare(np: Any, torch: Any, engine: Any, known: dict[Any, Any], settings: Any, bank: Any, example: Any) -> bool:
    """Give the engine this filter bank. With an example, find out once whether the card answers like the original."""
    known["now"] = None
    engine.set_bank(torch.hann_window(_WINDOW, periodic=False).numpy(), np.ascontiguousarray(bank, dtype=np.float32))
    if example is not None:
        rows, expected = example
        known[settings] = _agrees(torch, expected, _run(torch, engine, rows))
    known["now"] = settings
    return bool(known[settings])


def _compute(np: Any, torch: Any, engine: Any, known: dict[Any, Any], settings: Any, bank: Any, example: Any, rows: Any) -> Any:
    """The features from the card, or None where the original has to compute them."""
    try:
        if known.get("now") != settings and not _prepare(np, torch, engine, known, settings, bank, example):
            return None
        return _run(torch, engine, rows)
    except torch.cuda.OutOfMemoryError:  # the engine asks for its room before it starts, and the next call may find some
        return None
    except Exception as exc:  # noqa: BLE001 - the card has begun, so the caller gets it
        hooks.accelerator_failed(_record, exc, "parakeet features")


def _extract(np: Any, torch: Any, extractor: Any, rows: Any, original: Any, finish: Any) -> Any:
    """Return the features from the card, or None if the original has to compute them."""
    if os.getpid() != _process or torch.get_default_dtype() != torch.float32 or torch.empty(0).device.type != "cpu":
        return None
    engine, entry = next((x for x in reversed(list(_engines.items())) if x[0]._handle), (None, ({}, None)))
    found = None if engine is None else _settings(np, extractor)
    if found is None:
        return None
    (known, lock), (bank, settings) = entry, found
    with lock:
        example = None
        if settings not in known:
            example = _example(np, extractor, bank, original)
            if example is None:
                known[settings] = False
        if known.get(settings) is False:
            return None
        with engine._call_lock:  # nobody closes the engine in between
            values = _compute(np, torch, engine, known, settings, bank, example, rows) if engine._handle else None
        if values is None:
            return None
        return hooks.run_accelerated(_record, "parakeet features", lambda: finish(data=values, tensor_type="pt"))


def processor(original: Callable[..., Any]) -> Any:
    """Return a replacement for ``ParakeetFeatureExtractor.__call__``."""
    np = importlib.import_module("numpy")
    torch = importlib.import_module("torch")
    features = importlib.import_module("transformers.feature_extraction_utils").BatchFeature

    @wraps(original)
    def extract(self: Any, raw_speech: Any, *args: Any, **options: Any) -> Any:
        rows = None if args or not _engines else _waves(np, self, raw_speech, options)
        result = None if rows is None else _extract(np, torch, self, rows, original, features)
        if result is None:
            hooks.count_original(_record)  # without a warning: the first call comes before any engine is open
            return original(self, raw_speech, *args, **options)
        return result

    return extract
