# SPDX-License-Identifier: MIT
"""Sound files for the pipelines of Transformers.

A pipeline that gets the name or the bytes of a file starts the program ``ffmpeg`` for it. The start of that program takes
longer than most networks of these pipelines.

``ffmpeg`` has nothing to do for a WAV file with one channel of 16 bits at the rate of the network, except to divide by
32768. Such files are read here. The files of a list that do need it are read ahead, several at a time, by the same
function of the library.

Whatever cannot be read here reaches the original as it came, so the errors are the original's too.

``decode_audio`` of faster-whisper reads files itself, but collects the garbage of the whole process after each of them.
"""

from __future__ import annotations

import gc
import os
import struct
import sys
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from functools import cache, partial, wraps
from shutil import which
from types import FunctionType
from typing import Any
from weakref import ref

import numpy as np  # type: ignore[import-not-found]

# Chunks of a WAV file that say nothing about its samples.
_NOTES = frozenset(
    {b"LIST", b"fact", b"bext", b"JUNK", b"junk", b"FLLR", b"PEAK", b"cue ", b"smpl", b"inst", b"acid", b"iXML", b"id3 "}
)
_UNKNOWN = 0xFFFFFFFF  # the size that a program writes who cannot go back to the start of the file
_AHEAD = 8  # files of a list
_AHEAD_BYTES = 32 << 20  # and their size together: a long file is large in memory
_COMPLETE = 10.0  # seconds from one collection of all garbage to the next


def samples(data: bytes, rate: int) -> Any:
    """Return the samples of a WAV file with one channel of 16 bits at this rate, None for any other file."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    form, at = struct.pack("<HHIIHH", 1, 1, rate, 2 * rate, 2, 16), 12
    is_plain = False
    while at + 8 <= len(data):
        name, size = struct.unpack_from("<4sI", data, at)
        at += 8
        if name == b"data":
            end = len(data) if size == _UNKNOWN else at + size
            # ffmpeg has rules of its own for other sizes, and it goes on with a second chunk of samples.
            if not is_plain or not at < end <= len(data) or (end - at) % 2 or data.find(b"data", end) >= 0:
                return None
            found = np.frombuffer(data, "<i2", (end - at) // 2, at).astype(np.float32)
            found *= np.float32(1 / 32768)
            return found
        if name == b"fmt " and not is_plain and size in (16, 18) and data[at : at + 16] == form:
            is_plain = True
        elif name not in _NOTES:
            return None
        at += size + size % 2
    return None


def _is_file(sound: Any) -> bool:
    return isinstance(sound, bytes) or (isinstance(sound, str) and not sound.startswith(("http://", "https://")))


def _decoder(step: Callable[..., Any]) -> Any:
    """Return the function that starts ``ffmpeg`` for this step of a pipeline, None if somebody replaced it or it cannot."""
    decode = getattr(sys.modules.get(step.__module__), "ffmpeg_read", None)
    usual = getattr(decode, "__module__", "").startswith("transformers.pipelines.")
    return decode if usual and which("ffmpeg") else None


def _read(sound: Any, rate: int, decode: Any = None) -> Any:
    """Return the samples of a file, or what the original has to go on with."""
    if isinstance(sound, str):
        with open(sound, "rb") as file:
            sound = file.read()
    found = samples(sound, rate) if type(rate) is int else None
    if found is not None or decode is None:
        return sound if found is None else found
    try:
        return decode(sound, rate)
    except Exception:  # noqa: BLE001 - whatever it is, the original meets it at this file and says it in its own words
        return sound


def preprocess(original: Callable[..., Any]) -> Callable[..., Any]:
    """``preprocess`` of a pipeline: one sound."""

    @wraps(original)
    def run(self: Any, *args: Any, **kwargs: Any) -> Any:
        if args and _is_file(args[0]) and _decoder(original) is not None:
            try:
                args = (_read(args[0], self.feature_extractor.sampling_rate), *args[1:])
            except (OSError, ValueError, AttributeError):
                pass  # no such file, or a pipeline without a feature extractor: the original says it
        return original(self, *args, **kwargs)

    return run


@cache
def _readers(_process: int) -> ThreadPoolExecutor:  # one pool per process: threads do not survive a fork
    return ThreadPoolExecutor(min(_AHEAD, os.cpu_count() or 1), thread_name_prefix="tinyfused-sound")


class _Reader:
    """Queued jobs retain one input and its route, never the iterator or other files."""

    def __init__(self, read: Callable[[Any], Any], accepts: Callable[[], bool] | None) -> None:
        self._read = read
        self._accepts = accepts
        self._stopped = False

    def active(self) -> bool:
        if not self._stopped and self._accepts is not None:
            try:
                if not self._accepts():
                    self._stopped = True
            except Exception:  # noqa: BLE001 - a lost route must leave the file to the pipeline
                self._stopped = True
        return not self._stopped

    def __call__(self, file: Any) -> Any:
        # A queued job may outlive the activation that submitted it.
        return self._read(file) if self.active() else file


class _Ahead:
    """The files of a list as the original walks through them, each with its samples if they could be read."""

    def __init__(self, files: list[Any], read: Callable[[Any], Any], accepts: Callable[[], bool] | None = None) -> None:
        self._files, self._reader = files, _Reader(read, accepts)
        self._begun: dict[int, Future[Any]] = {}

    def _discard(self) -> None:
        for future in self._begun.values():
            future.cancel()
        self._begun.clear()

    def __len__(self) -> int:
        return len(self._files)

    def __iter__(self) -> Iterator[Any]:
        return map(self.__getitem__, range(len(self._files)))

    def __getitem__(self, index: int) -> Any:
        # A completed prefetch still belongs to the old route. Once it stops,
        # later items of this iterator must reach the pipeline as original inputs.
        if not self._reader.active():
            self._discard()
            return self._files[index]
        prefetched = index in self._begun
        self._schedule(index)
        if prefetched and not self._reader.active():
            self._discard()
            return self._files[index]
        current = self._begun.pop(index, None)
        if current is None:
            return self._files[index]
        try:
            return current.result()
        except (OSError, ValueError):  # no such file: the original says it
            return self._files[index]

    def _schedule(self, index: int) -> None:
        room = _AHEAD_BYTES
        for i in range(index, min(index + _AHEAD, len(self._files))):
            room -= self._size(i)
            if not self._reader.active():
                break
            if i not in self._begun and (room >= 0 or i == index):
                self._begun[i] = _readers(os.getpid()).submit(self._reader, self._files[i])

    def _size(self, index: int) -> int:
        file = self._files[index]
        try:
            return len(file) if isinstance(file, bytes) else os.stat(file).st_size
        except (OSError, ValueError):
            return 0


def _owner_check(pipeline: Any, original: Callable[..., Any]) -> Callable[[], bool] | None:
    """Match the route that selected this wrapper, including stacked engines."""
    route = getattr(pipeline, "get_iterator", None)
    method = getattr(route, "__func__", route)
    seen = set()
    while type(method) is FunctionType and method not in seen:
        seen.add(method)
        previous = vars(method).get("__wrapped__")
        if previous is original:
            check = vars(method).get("accepts")
            return check if callable(check) else None
        method = previous
    return None


def _reader_guard(pipeline: Any, original: Callable[..., Any], rate: int) -> Callable[[], bool] | None:
    from ._release_trial import watched

    accepts = _owner_check(pipeline, original)
    if accepts is None:
        return None
    try:
        owner = ref(pipeline)
        model = ref(getattr(pipeline, "model", None))
    except TypeError:
        # Without a weak reference we cannot identify the original object safely.
        return None

    def active() -> bool:
        current, expected = owner(), model()
        return (
            current is not None
            and not watched()
            and _owner_check(current, original) is accepts
            and accepts()
            and expected is not None
            and getattr(current, "model", None) is expected
            and current.feature_extractor.sampling_rate == rate
        )

    return active


def get_iterator(original: Callable[..., Any]) -> Callable[..., Any]:
    """``get_iterator`` of a pipeline: a list of sounds."""

    @wraps(original)
    def run(self: Any, inputs: Any, num_workers: Any, *args: Any, **kwargs: Any) -> Any:
        if type(inputs) is list and len(inputs) > 1 and not num_workers and all(map(_is_file, inputs)):
            decode, rate = _decoder(self.preprocess), getattr(self.feature_extractor, "sampling_rate", None)
            accepts = _reader_guard(self, original, rate)
            if decode is not None and rate is not None and accepts is not None:
                inputs = _Ahead(inputs, partial(_read, rate=rate, decode=decode), accepts)
        return original(self, inputs, num_workers, *args, **kwargs)

    return run


class _Collector:
    """The module ``gc`` for a function that asks for a collection after every file.

    A collection looks at every object of the process, which takes 0.2 s where Transformers is loaded. What the function
    itself leaves behind is young, and a collection of young objects takes less than a millisecond. The older ones get
    their turn from time to time, so nothing stays that the original would have freed.
    """

    def __init__(self) -> None:
        self._complete: float | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(gc, name)

    def collect(self, generation: int = 2) -> int:
        now = time.monotonic()
        if self._complete is None:
            self._complete = now
        if now - self._complete < _COMPLETE:
            return gc.collect(min(generation, 1))
        found = gc.collect(generation)
        self._complete = time.monotonic()
        return found


def _plain(name: Any, sampling_rate: Any = 16000) -> Any:
    """Return the samples of a file that can be read here, None for any other."""
    if type(name) is not str or type(sampling_rate) is not int or ":" in name or not os.path.isfile(name):  # PyAV also opens addresses
        return None
    try:
        with open(name, "rb") as file:
            if file.read(4) != b"RIFF":
                return None
            file.seek(0)
            return samples(file.read(), sampling_rate)
    except OSError:
        return None


def decode_audio(active: Callable[[], bool], original: Any) -> Callable[..., Any]:
    """``decode_audio`` of faster-whisper."""
    collector = _Collector()

    @wraps(original)
    def run(*args: Any, **kwargs: Any) -> Any:
        if not active():
            return original(*args, **kwargs)
        if len(args) == 1 and kwargs.keys() <= {"sampling_rate"} and (found := _plain(*args, **kwargs)) is not None:
            collector.collect()
            return found
        # The same code, which finds the collector under the name of the module.
        names = {**original.__globals__, "gc": collector}
        same = FunctionType(original.__code__, names, original.__name__, original.__defaults__, original.__closure__)
        same.__kwdefaults__ = original.__kwdefaults__
        return same(*args, **kwargs)

    return run


def targets(*pipelines: str) -> tuple[tuple[str, str, str, Callable[..., Any]], ...]:
    """Return what ``ModelPatches.install`` has to wrap for an engine with models for these pipelines."""
    return (
        *(("transformers", name, "preprocess", preprocess) for name in pipelines),
        *(("transformers", name, "get_iterator", get_iterator) for name in pipelines),
    )
