# SPDX-License-Identifier: MIT
"""The filter bank of Hugging Face ``ASTFeatureExtractor`` on the card of an attached model.

On the processor it takes as long as the network. The caller still gets a tensor in FP32 on the processor. The engine
keeps the same values on its card, so that an FP16 model is computed from them instead of from their rounded copies.
"""

from __future__ import annotations

import contextlib
import importlib
import os
import sys
import threading
import zlib
from collections.abc import Callable
from functools import wraps
from typing import Any
from weakref import WeakKeyDictionary, ref

# The engines: their model, whether its kernels are in use, the settings that were compared with the original, and
# a lock, because the filter bank of another extractor may take the place of the one in the engine.
_attached: WeakKeyDictionary[Any, Any] = WeakKeyDictionary()
_process = 0  # that attached them: one forked from it, such as a data loader, cannot use their card

_RATE = 16000
_FRAME = 400
_MOST_CLIPS = 64
_TOLERANCE = 2e-3  # of the normalised values, whose range is about -1.3 to 1.3


def attach(native: Any, model: Any, in_use: Callable[[Any], Any]) -> None:
    global _process
    _process = os.getpid()
    _attached[native] = ref(model), in_use, {}, threading.Lock()


def used(native: Any) -> None:
    """Let the extractor work for the model that was called last."""
    if len(_attached) > 1 and list(_attached)[-1] is not native:
        entry = _attached.pop(native, None)
        if entry is not None:
            _attached[native] = entry


def _plain_rows(np: Any, extractor: Any, speech: Any, options: dict[str, Any]) -> Any:
    """Return the waves of a call in FP32, if it asks for nothing but the filter bank of whole frames, or None."""
    own = vars(extractor)
    if (
        type(extractor).__name__ != "ASTFeatureExtractor"
        or not type(extractor).__module__.startswith("transformers.")
        or "_extract_fbank_features" in own
        or "normalize" in own
        or options.keys() != {"sampling_rate", "return_tensors"}
        or options["return_tensors"] != "pt"
        or options["sampling_rate"] != extractor.sampling_rate
        or extractor.sampling_rate != _RATE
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
            or row.size < _FRAME
            or not np.isfinite(row).all()
        ):
            return None
    return [np.ascontiguousarray(row, dtype=np.float32) for row in rows]


def _settings(np: Any, extractor: Any) -> tuple[Any, ...]:
    """Everything that the original reads for the filter bank."""
    cls, own = type(extractor), vars(extractor)
    tables = []
    if not sys.modules[cls.__module__].is_speech_available():
        tables = [zlib.crc32(np.ascontiguousarray(x)) for x in (extractor.window, extractor.mel_filters)]
    steps = [own.get(name) or getattr(cls, name) for name in ("_extract_fbank_features", "normalize")]
    scale = (extractor.mean, extractor.std) if extractor.do_normalize else ()
    return extractor.num_mel_bins, extractor.max_length, *scale, *tables, *steps


def _set_bank(np: Any, torch: Any, native: Any, extractor: Any) -> None:
    library = sys.modules[type(extractor).__module__]
    if library.is_speech_available():  # Kaldi's filter bank from torchaudio
        window = torch.hann_window(_FRAME, periodic=False, device="cpu").numpy()
        bands = library.ta_kaldi.get_mel_banks(extractor.num_mel_bins, 512, float(_RATE), 20.0, 0.0, 100.0, -500.0, 1.0)[0]
        matrix = torch.nn.functional.pad(bands, (0, 1)).numpy()
    else:
        window, matrix = extractor.window, extractor.mel_filters.T
    if np.shape(window) != (_FRAME,) or np.shape(matrix) != (extractor.num_mel_bins, 257):
        raise ValueError("unknown filter bank")
    mean, divisor = (extractor.mean, extractor.std * 2) if extractor.do_normalize else (0.0, 1.0)
    native.set_bank(
        np.ascontiguousarray(window, dtype=np.float32),
        np.ascontiguousarray(matrix, dtype=np.float32),
        int(extractor.max_length),
        float(mean),
        float(divisor),
    )


def _run(torch: Any, native: Any, extractor: Any, rows: Any, stream: int) -> Any:
    if getattr(native, "_handle", True) is None:  # closed since the last call
        return None
    values = torch.empty((len(rows), extractor.max_length, extractor.num_mel_bins), dtype=torch.float32, device="cpu")
    return values if native.extract(rows, values.data_ptr(), stream) else None


def _agrees(np: Any, torch: Any, native: Any, extractor: Any, original: Any, stream: int) -> bool:
    """Whether the card gives the values of the original, which depend on the library that it found."""
    at = np.arange(24000, dtype=np.float32) / _RATE
    noise = np.random.default_rng(0).standard_normal(24000).astype(np.float32)
    rows = [0.1 * noise, np.float32(0.2) * np.sin(2000 * at**2) + np.float32(0.01) * noise + np.float32(0.05)]
    expected = original(extractor, rows, sampling_rate=_RATE, return_tensors="pt")
    found = _run(torch, native, extractor, rows, stream)
    if found is None or list(expected) != ["input_values"]:
        return False
    values = expected["input_values"]
    return (
        values.dtype == found.dtype
        and values.shape == found.shape
        and float((values - found).abs().max()) <= _TOLERANCE
    )


def _ready(np: Any, torch: Any, native: Any, extractor: Any, known: dict[Any, Any], settings: Any, original: Any, stream: int) -> bool:
    """Give the engine the filter bank of these settings, and find out once whether the card answers like the original."""
    if known.get("now") == settings:
        return True
    try:
        known["now"] = None
        _set_bank(np, torch, native, extractor)
        if settings not in known:
            known[settings] = _agrees(np, torch, native, extractor, original, stream)
        if known[settings]:
            known["now"] = settings
        return bool(known[settings])
    except torch.cuda.OutOfMemoryError:  # says nothing about these settings
        return False
    except (RuntimeError, ValueError, AttributeError):  # also an engine that another thread has closed
        known[settings] = False
        return False


def _extract(np: Any, torch: Any, extractor: Any, rows: Any, original: Any) -> Any:
    """Return the values of the original from the card, or None if the original has to compute them."""
    if os.getpid() != _process:
        return None
    native, (its_model, in_use, known, lock) = list(_attached.items())[-1]
    model = its_model()
    if model is None or in_use(model) is None:
        return None
    device = next(model.parameters()).device
    if device.type != "cuda":
        return None
    settings = _settings(np, extractor)
    if known.get(settings) is False:
        return None
    stream = int(torch.cuda.current_stream(device).cuda_stream)
    with lock:
        ready = _ready(np, torch, native, extractor, known, settings, original, stream)
        return _run(torch, native, extractor, rows, stream) if ready else None


def processor(original: Callable[..., Any]) -> Any:
    """Return a replacement for ``ASTFeatureExtractor.__call__``."""
    np = importlib.import_module("numpy")
    torch = importlib.import_module("torch")
    features = importlib.import_module("transformers.feature_extraction_utils").BatchFeature

    @wraps(original)
    def extract(self: Any, raw_speech: Any, *args: Any, **options: Any) -> Any:
        rows = None if args or not _attached else _plain_rows(np, self, raw_speech, options)
        values = None
        if rows is not None:
            # The last engine went away meanwhile, or the card has no room. The engine asks for that before it starts.
            with contextlib.suppress(IndexError, torch.cuda.OutOfMemoryError):
                values = _extract(np, torch, self, rows, original)
        if values is None:
            return original(self, raw_speech, *args, **options)
        return features({"input_values": values})

    return extract
