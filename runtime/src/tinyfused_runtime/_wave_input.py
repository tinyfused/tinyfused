# SPDX-License-Identifier: MIT
"""The wave normalisation of Hugging Face ``Wav2Vec2FeatureExtractor`` in three compiled loops, with the same bits.

For a few seconds of audio the original takes a tenth of the time of the whole call. The values also go to the card in
FP32, because callers round them to FP16 for the model, and that is the largest error of an FP16 model.
"""

from __future__ import annotations

import contextlib
import importlib
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, wraps
from typing import Any
from weakref import WeakKeyDictionary, ref

# The engines that can read FP32 values beside an FP16 input: the first weight of the model, and the compiled loops.
_attached: WeakKeyDictionary[Any, Any] = WeakKeyDictionary()
_process = 0  # that attached them: one forked from it, such as a data loader, cannot use their card

_again: _Again | None = None  # the last call whose pass an engine started

_KEPT_BYTES = 64 << 20  # an engine keeps the values of one call on its card, not more than this
_SAMPLES_FOR_THREADS = 1 << 20  # below, starting the threads takes longer than they save


@lru_cache(maxsize=1)
def _threads(process: int) -> ThreadPoolExecutor:  # a forked process does not get the threads
    return ThreadPoolExecutor(min(4, os.cpu_count() or 1), "tinyfused-waves")


def _forget() -> None:
    global _again
    _again = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget)


def attach(native: Any, weight: Any) -> None:
    global _process
    _process = os.getpid()
    _forget()
    loops = getattr(native, "normalise", None)
    np = importlib.import_module("numpy")
    if loops is not None and not _agrees(np, loops):
        pieces = getattr(native, "sum_pieces", None)
        if pieces is not None:
            pieces(np.getbufsize())
        if pieces is None or not _agrees(np, loops):
            loops = None
    _attached[native] = weight, loops


def kept(native: Any, torch: Any) -> Any:
    """Return the FP32 values of the last call of the extractor; on a card, if work on them is in order with the stream."""
    stream, values = getattr(native, "full_input", None) or (None, None)
    if values is None or values.device.type == "cpu":
        return values
    return values if stream == torch.cuda.current_stream(values.device) else None


_PLAIN_OPTION_KEYS = frozenset(
    {"sampling_rate", "return_tensors", "padding", "return_attention_mask"}
)


def _plain_options_ok(extractor: Any, options: dict[str, Any]) -> bool:
    if (
        type(extractor).__name__ != "Wav2Vec2FeatureExtractor"
        or not options.keys() <= _PLAIN_OPTION_KEYS
    ):
        return False
    if (
        options.get("return_tensors") != "pt"
        or options.get("sampling_rate") != extractor.sampling_rate
    ):
        return False
    return (
        isinstance(options.get("padding", False), bool)
        and options.get("return_attention_mask", extractor.return_attention_mask) is False
        and isinstance(extractor.do_normalize, bool)
        and extractor.feature_size == 1
    )


def _plain_rows(np: Any, extractor: Any, speech: Any, options: dict[str, Any]) -> Any:
    """The waves of a call, if it asks for nothing but waves of one length in one tensor, normalised or not, or None."""
    if not _plain_options_ok(extractor, options):
        return None
    rows = [speech] if type(speech) is np.ndarray and speech.ndim == 1 else speech
    if type(rows) not in (np.ndarray, list, tuple) or len(rows) == 0:
        return None
    first = rows[0]
    if type(first) is not np.ndarray or first.size == 0:
        return None
    expected_size = first.size
    for row in rows:
        if type(row) is not np.ndarray or row.ndim != 1 or row.dtype.char not in "fd" or not row.dtype.isnative:
            return None
        if row.size != expected_size:
            return None
    return rows


def _address(array: Any) -> int:
    return array.__array_interface__["data"][0]


def _normalise(np: Any, row: Any, to: Any, copy: Any, compiled: Any = None) -> None:
    """``(x - x.mean()) / np.sqrt(x.var() + 1e-7)`` in the steps of NumPy, which would form ``x - x.mean()`` twice."""
    if row.dtype != np.float32 or (compiled is not None and not row.flags.c_contiguous):
        row = row.astype(np.float32, order="C")
    if compiled is not None and compiled(_address(row), row.size, _address(to), 0 if copy is None else _address(copy)):
        return
    np.subtract(row, row.mean(), out=to)
    variance = np.float32(np.add.reduce(np.multiply(to, to)) / np.intp(row.size))
    np.divide(to, np.sqrt(variance + 1e-7), out=to)
    if copy is not None:
        copy[...] = to


def _agrees(np: Any, compiled: Any) -> bool:
    """Whether the compiled loops round as this NumPy does. Both depend on the compiler and the processor."""
    wave = np.sin(np.arange(1, 48002, dtype=np.float32) ** 2, dtype=np.float32) * np.float32(0.3) + np.float32(0.01)
    # NumPy may sum an array that is longer than its buffer, of 8192 values, in another order.
    for size in (1, 7, 8, 9, 127, 128, 129, 136, 255, 1000, 5001, 8192, 8193, 16000, 24583, 48001):
        expected, found, copy = (np.empty(size, np.float32) for _ in range(3))
        _normalise(np, wave[:size], expected, None)
        if not compiled(_address(wave), size, _address(found), _address(copy)):
            return False
        if not expected.tobytes() == found.tobytes() == copy.tobytes():
            return False
    return True


def _begin(native: Any, rows: Any, stream: Any, **options: Any) -> Any:
    """Have the engine begin its pass on these waves, see its `start_waves`. Returns the scale of each, or None."""
    if any(row.dtype.char != "f" or not row.flags.c_contiguous for row in rows):
        return None
    try:
        scales = native.start_waves([_address(row) for row in rows], rows[0].size, stream, **options)
    except RuntimeError:  # another thread has closed the engine
        return None
    if scales is not None:
        native.full_input = None  # the engine has the values
    return scales


class _Again:
    """A call whose pass an engine has started.

    The card waits while the host looks at a call, and that took longer than the arithmetic of the host. A call that
    differs from the last one in nothing but its samples needs no look at the rest.
    """

    def __init__(self, torch: Any, np: Any, extractor: Any, options: dict[str, Any], rows: Any, native: Any, stream: Any) -> None:
        self.extractor, self.settings, self.options = ref(extractor), self._settings(extractor), dict(options)
        self.count, self.shape, self.array, self.dtype = len(rows), rows[0].shape, np.ndarray, np.dtype(np.float32)
        self.native, self.weight, self.half = ref(native), ref(_attached[native][0]), torch.float16
        self.index, self.stream = stream.device.index, stream
        self.how = {} if extractor.do_normalize else {"normalise": False}
        # The public call makes a new stream object each time.
        self.current = getattr(torch._C, "_cuda_getCurrentStream", None) or (lambda index: torch.cuda.current_stream(index))
        self.at = self.current(self.index)

    @staticmethod
    def _settings(extractor: Any) -> tuple[Any, ...]:
        return extractor.sampling_rate, extractor.do_normalize, extractor.feature_size, extractor.return_attention_mask

    def _same_options(self, options: dict[str, Any]) -> bool:
        if len(options) != len(self.options):
            return False
        for name, value in options.items():
            known = self.options.get(name, self)
            if value is not known and (type(value) is not type(known) or value != known):
                return False
        return True

    def _same_rows(self, speech: Any) -> Any:
        rows = [speech] if type(speech) is self.array else speech
        if type(rows) not in (list, tuple) or len(rows) != self.count:
            return None
        for row in rows:
            if type(row) is not self.array or row.dtype is not self.dtype or row.shape != self.shape:
                return None
        return rows

    def begin(self, extractor: Any, speech: Any, options: dict[str, Any]) -> Any:
        """The engine, the waves and their scales, which are None if it did not begin a pass. None for another kind of call."""
        native, weight = self.native(), self.weight()
        if (
            self.extractor() is not extractor
            or native is None
            or weight is None
            or weight.dtype is not self.half
            or weight.device.type != "cuda"
            or weight.device.index != self.index
        ):
            return None
        if not self._same_options(options):
            return None
        rows = self._same_rows(speech)
        if rows is None or self.current(self.index) != self.at:
            return None
        if any(a is not b for a, b in zip(self._settings(extractor), self.settings)):
            return None
        return native, rows, _begin(native, rows, self.stream, **self.how)


def _remember(torch: Any, np: Any, call: tuple[Any, dict[str, Any]], rows: Any, native: Any, stream: Any) -> None:
    global _again
    _again = _Again(torch, np, *call, rows, native, stream)


def _scaled(torch: Any, native: Any, rows: Any, scales: Any) -> Any:
    size = rows[0].size
    values = torch.empty((len(rows), size), dtype=torch.float32, device="cpu")  # the card works while this memory is filled
    for i, (row, (mean, divisor)) in enumerate(zip(rows, scales)):
        native.scale(_address(row), size, mean, divisor, values.data_ptr() + i * size * 4)
    return values


def _keep(engines: list[Any], stream: Any, on_card: Any) -> None:
    for native in engines:
        native.full_input = stream, on_card
        with contextlib.suppress(RuntimeError):  # another thread may have closed it
            native.start(on_card, stream)


def _halves(torch: Any, count: int, attached: list[Any]) -> list[tuple[Any, str]]:
    """The engines of FP16 models, which can use the FP32 values of `count` samples, and their kind of device."""
    if count * 4 > _KEPT_BYTES or os.getpid() != _process:
        return []
    return [
        (n, w.device.type)
        for n, (w, _) in attached
        if w.dtype == torch.float16 and (w.device.type != "cuda" or w.device.index == 0)
    ]


def _extract(torch: Any, np: Any, rows: Any, call: tuple[Any, dict[str, Any]], asked: bool) -> Any:
    shape = len(rows), rows[0].size
    count = shape[0] * shape[1]
    attached = list(_attached.items())
    compiled = next((loops for _, (_, loops) in attached), None)
    halves = _halves(torch, count, attached)
    engines = [n for n, kind in halves if kind == "cuda"]
    if engines:  # all of them are on one card, see supports_device
        device = _attached[engines[0]][0].device
        stream = torch.cuda.current_stream(device.index)  # quicker than with the device itself
        if len(engines) == 1 and compiled is not None and not asked:
            scales = _begin(engines[0], rows, stream)
            if scales is not None:
                values = _scaled(torch, engines[0], rows, scales)
                _remember(torch, np, call, rows, engines[0], stream)
                return values
    values = torch.empty(shape, dtype=torch.float32, device="cpu")
    # The allocator of pinned memory keeps this buffer until the copy to the card is done.
    staging = torch.empty(shape, dtype=torch.float32, device="cpu", pin_memory=True) if engines else None
    out, copies = values.numpy(), staging.numpy() if engines else [None] * shape[0]
    if count < _SAMPLES_FOR_THREADS or shape[0] == 1:
        for i in range(shape[0]):
            _normalise(np, rows[i], out[i], copies[i], compiled)
    else:
        list(_threads(os.getpid()).map(lambda i: _normalise(np, rows[i], out[i], copies[i], compiled), range(shape[0])))
    if engines:
        _keep(engines, stream, staging.to(device, non_blocking=True))
    for native, kind in halves:
        if kind == "mps":  # the engine reads the host, and compares the values before it uses them
            native.full_input = None, values
    return values


def _hand_on(torch: Any, np: Any, rows: Any, call: tuple[Any, dict[str, Any]], asked: bool, original: Callable[[], Any]) -> Any:
    """The result of an extractor that does not normalise. Runs original first so upstream failures never start native work."""
    features = original()
    engines = [n for n, kind in _halves(torch, len(rows) * rows[0].size, list(_attached.items())) if kind == "cuda"]
    if not engines:
        return features
    device = _attached[engines[0]][0].device
    stream = torch.cuda.current_stream(device.index)  # quicker than with the device itself
    started = len(engines) == 1 and not asked and _begin(engines[0], rows, stream, normalise=False) is not None
    if started:
        _remember(torch, np, call, rows, engines[0], stream)
    else:
        _keep(engines, stream, features["input_values"].pin_memory().to(device, non_blocking=True))
    return features


def processor(original: Callable[..., Any]) -> Any:
    """A replacement for ``Wav2Vec2FeatureExtractor.__call__``."""
    np = importlib.import_module("numpy")
    torch = importlib.import_module("torch")
    features = importlib.import_module("transformers.feature_extraction_utils").BatchFeature

    @wraps(original)
    def extract(self: Any, raw_speech: Any, *args: Any, **options: Any) -> Any:
        again = None if args or _again is None else _again.begin(self, raw_speech, options)
        if again is not None and again[2] is not None:
            # The original took the last call, and this one differs from it in nothing but the samples.
            return features({"input_values": _scaled(torch, *again)}) if self.do_normalize else original(self, raw_speech, **options)
        if again is not None:
            rows = again[1]
        else:
            rows = None if args or not _attached else _plain_rows(np, self, raw_speech, options)
        if rows is None:
            return original(self, raw_speech, *args, **options)
        asked = again is not None  # and the engine did not begin
        if not self.do_normalize:
            return _hand_on(torch, np, rows, (self, options), asked, lambda: original(self, raw_speech, **options))
        return features({"input_values": _extract(torch, np, rows, (self, options), asked)})

    return extract
