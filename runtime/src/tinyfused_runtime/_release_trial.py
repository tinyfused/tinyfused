# SPDX-License-Identifier: MIT
"""Accelerate releases of an upstream library that nobody has tested.

An update of an upstream must not turn tinyfused off in silence, and it must not
change an answer. On a release that nobody has tested, each accelerated method of
each model first proves itself: the engine and the original both run, the caller
gets the answer of the original, and the two are compared. The numbers have to be
within the limits of ``TINYFUSED_VERIFY``, and scores have to choose the same. After
``CALLS`` equal answers the method runs alone, and a call more than twice as large as
all of these is compared too. After one miss or one error of the engine the original
stays, with a warning. What cannot run twice always gets the original.

A pass holds for one object and one installation of the engine, as long as the weights stay as they were.
A trial compares one call at a time. What comes meanwhile gets the original, so no pass overtakes an open comparison.
What the trial compares is the best choice of each row of scores, not the order below it.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextvars import ContextVar
from math import prod
from threading import RLock
from typing import Any
from weakref import ref

from . import _verify
from ._native_hooks import (
    FRAMEWORK_PINS,
    distribution_version,
    tested_releases,
)

CALLS = 3
ALSO_BETWEEN = ("transformers", "sentence-transformers")


def newer(distribution: str, found: str | None, versions: Iterable[str]) -> bool:
    """Whether ``found`` is an untested release that a hook tested on ``versions`` may try.

    That is one that came after them. For the libraries in ``ALSO_BETWEEN`` it is also one
    after the oldest of them or of the newest's major version, because pip picks an earlier
    release where the newest needs a newer Python. The hook has to know the newest tested
    release of the distribution. One made for an old release only stays with it.
    """
    versions = tuple(versions)
    if found is None or found in versions:
        return False
    try:  # Transformers brings it. Without it a version has no order, and the original runs.
        from packaging.version import InvalidVersion, Version
    except ImportError:
        return False
    try:
        key = Version(Version(found).public)
    except InvalidVersion:
        return False
    known = {
        *tested_releases().get(distribution, ()),
        *(v for name, pins in FRAMEWORK_PINS.values() if name == distribution for v in pins),
    }
    tested = sorted(map(Version, versions))
    if tested[-1] != max(map(Version, known or versions)):
        return False
    return key > tested[-1] or (distribution in ALSO_BETWEEN and (key > tested[0] or key.major == tested[-1].major))


def usable(distribution: str, *versions: str) -> bool:
    """Whether the installed release is a tested one, or a newer one that has a trial."""
    found = distribution_version(distribution)
    return found in versions or newer(distribution, found, versions)


# The methods that move the random generators of the program or keep their answer in the object, by engine or library and name.
ONCE = {
    ("chronos2", "predict"),
    ("chronos2", "predict_quantiles"),
    ("clap", "get_audio_embedding_from_data"),
    ("clap", "get_audio_embedding_from_filelist"),
    ("htdemucs", "apply_model"),
    ("kitten_tts", "_run"),
    ("kokoro", "forward"),
    ("kokoro", "forward_with_tokens"),
    ("llm_tts", "generate"),
    ("loudkit", "flow_inference"),
    ("loudkit", "hift_inference"),
    ("loudkit", "inference"),
    ("phonon_tts", "generate"),
    ("piper", "phoneme_ids_to_audio"),
    ("qwen_tts", "generate"),
    ("qwen_tts", "generate_voice_clone"),
    ("super_res", "process"),
}


# Engines that leave other numbers than the original at the padding of a batch. All others have to match there too.
OTHER_PADDING = {"deberta-v2"}


def padding(owner: Any, kwargs: Mapping[str, Any]) -> Any:
    """Return the attention mask of a call if the comparison has to leave the padding out."""
    model_type = getattr(getattr(owner, "config", None), "model_type", None)
    return kwargs.get("attention_mask") if isinstance(model_type, str) and model_type in OTHER_PADDING else None


def _once_only(value: Any) -> bool:
    """Whether a second run would find this argument changed by the first one, or call it again."""
    if isinstance(value, Mapping):
        return any(map(_once_only, value.values()))
    if isinstance(value, (list, tuple)):
        return any(map(_once_only, value))
    name = type(value).__name__
    calls_back = callable(value) and not isinstance(value, type) and not hasattr(value, "parameters")
    return isinstance(value, Iterator) or "Cache" in name or "Streamer" in name or hasattr(value, "read") or calls_back


def size(value: Any) -> int:
    """Return how many numbers and characters an argument holds."""
    if isinstance(value, Mapping):
        return size(list(value.values()))
    if isinstance(value, (list, tuple)):
        return sum(map(size, value))
    if isinstance(value, (str, bytes)):
        return len(value)
    shape = getattr(value, "shape", getattr(value, "size", ()))  # a photo of PIL has only a size
    return prod(shape) if isinstance(shape, tuple) else 1


def _random_state() -> list[bytes]:
    """Return the state of every random generator of PyTorch that this process shares."""
    torch = sys.modules.get("torch")
    if torch is None or not hasattr(torch, "get_rng_state"):
        return []
    states = [torch.get_rng_state()]
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        states += torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        states.append(torch.mps.get_rng_state())
    return [state.numpy().tobytes() for state in states]


class Trial:
    """The first calls of one accelerated method on an untested release."""

    def __init__(self, release: str, name: str, chooses: bool = True) -> None:
        self.release, self.name, self._chooses = release, name, chooses
        self._lock = RLock()
        self._equal = self.unclear = self._largest = 0
        self._comparing = False
        self.refused: str | None = None

    @property
    def passed(self) -> bool:
        return self.refused is None and self._equal >= CALLS

    def covers(self, size: int) -> bool:
        """Whether the engine runs a call of this size alone."""
        return self.passed and size <= 2 * self._largest

    def refuse(self, why: str) -> None:
        self.refused = f"{self.release} was not tested, and {self.name} {why}"

    def run(
        self,
        engine: Callable[[], Any],
        original: Callable[[], Any],
        went_native: Callable[[], bool],
        precision: Callable[[], str | None],
        meanwhile: Callable[[], Any] | None = None,
        size: int = 0,
        mask: Any = None,
    ) -> Any:
        """Compare one call, or answer it with ``meanwhile`` if another one is compared or the trial is over."""
        with self._lock:
            free = not self._comparing and self.refused is None and not self.covers(size)
            if free:
                self._comparing = True
        if not free:
            return (meanwhile or original)()
        try:
            return self._compare(engine, original, went_native, precision, size, mask)
        finally:
            with self._lock:
                self._comparing = False

    def _compare(
        self,
        engine: Callable[[], Any],
        original: Callable[[], Any],
        went_native: Callable[[], bool],
        precision: Callable[[], str | None],
        size: int,
        mask: Any,
    ) -> Any:
        """Return the answer of the original, except where the engine left the call to it.

        The random generators belong to the whole process, so nothing here puts them back. If they moved while
        the engine ran, by the engine or by another thread, the two answers are not compared.
        """
        before, failure, got = _random_state(), None, None
        active = [True]
        inside = INSIDE.set(active)
        try:
            got = engine()
        except Exception as error:  # noqa: BLE001 - the original decides whether the call was wrong
            failure = f"failed with {type(error).__name__}: {error}"
        finally:
            active.clear()  # a task that the engine started has a copy of the context
            INSIDE.reset(inside)
        if failure is None and not went_native():
            return got
        moved = _random_state() != before
        expected = original()  # raises for a call that is wrong for both
        if failure is None and moved:
            with self._lock:
                self.unclear += 1
            if self.unclear < CALLS:
                return expected
            failure = "ran while random numbers were drawn, so its answers cannot be compared"
        elif failure is None:
            metrics = _verify.compare(got, expected, unnamed_scores=self._chooses, mask=mask)
            judged = _verify.verdict(metrics, _verify.threshold(precision=precision()))
            decided = metrics["decision_match"] is not False and not metrics["unknown"]
            if judged == "ok" and decided:
                with self._lock:
                    self._equal += 1
                    self._largest = max(self._largest, size)
                return expected
            failure = f"is {judged} (relative error {metrics['rel_err']}, cosine {metrics['cosine']})"
            if not decided:
                failure = f"chooses another class or rank (relative error {metrics['rel_err']})"
        self.refuse(failure)
        return expected


# Set while the engine of a trial runs: what it calls belongs to the same comparison.
INSIDE: ContextVar[list[bool] | None] = ContextVar("tinyfused_release_trial", default=None)

# The upstream modules that a backend runs on an untested release, with the name of the release.
RELEASES: dict[tuple[str, str], str] = {}

# Every module that was ever in RELEASES. One that is only here lost its engines, maybe while a call was on its way.
UNTESTED: set[tuple[str, str]] = set()


class _Subject:
    """The trials of one object, with the parameters it had when they began.

    A parameter can lead back to the object, through a hook for example, so this holds weak references only. They
    point to the modules, because PyTorch refuses to swap a tensor that has a weak reference.
    """

    def __init__(self, owner: Any) -> None:
        number = id(owner)
        self.owner = ref(owner, lambda _: _SUBJECTS.pop(number, None))
        self.trials: dict[tuple[Any, ...], Trial] = {}
        modules = getattr(owner, "modules", None)
        try:
            self._modules = [ref(one) for one in modules()] if callable(modules) else []
            self._stamp = self._now()
        except (AttributeError, TypeError):  # not a network of PyTorch, or its constructor still runs
            self._modules, self._stamp = [], []

    def _now(self) -> list[tuple[int, int]]:
        """Return the identity and the number of writes of each parameter. A write through ``.data`` is not counted."""
        return [
            (id(value), 0 if value.is_inference() else value._version)
            for one in self._modules
            if (module := one()) is not None
            for value in module._parameters.values()
            if value is not None
        ]

    def changed(self) -> bool:
        return self._now() != self._stamp


_SUBJECTS: dict[int, _Subject] = {}
_LOCK = RLock()


def admit(backend: str, upstream: str, distribution: str, found: str | None, versions: Iterable[str]) -> bool:
    """Let an upstream module run on a newer release, under trial."""
    if not newer(distribution, found, versions):
        return False
    UNTESTED.add((backend, upstream))
    RELEASES[backend, upstream] = f"{distribution} {found}"
    return True


def keep(backend: str, upstreams: Iterable[str]) -> None:
    """Drop the releases that no installed engine of this backend uses any more, with their trials."""
    used = set(upstreams)
    with _LOCK:
        gone = {key for key in list(RELEASES) if key[0] == backend and key[1] not in used}
        for key in gone:
            RELEASES.pop(key, None)
        for subject in list(_SUBJECTS.values()):
            subject.trials = {key: one for key, one in subject.trials.items() if key[:2] not in gone}


def forget() -> None:
    """Drop what this process knows about the trials."""
    with _LOCK:
        RELEASES.clear()
        UNTESTED.clear()
        _SUBJECTS.clear()


def _subject(original: Any, args: tuple[Any, ...]) -> Any:
    """Return what a pass is good for: the network, or else the object of the method, or else this one route."""
    owner = getattr(original, "__self__", None)
    if owner is None and args and hasattr(type(args[0]), getattr(original, "__name__", "")):
        owner = args[0]
    torch = sys.modules.get("torch")
    for one in (owner, getattr(owner, "model", None)):
        if torch is not None and isinstance(one, torch.nn.Module):
            return one
    return original if owner is None else owner


def _chooses(kind: str, method: str) -> bool:
    """Whether an array without a name can hold scores.

    A network without a head and an encoder return features, but ``CrossEncoder.predict`` returns scores.
    """
    return method == "predict" or not kind.endswith(("Model", "Encoder", "Transformer")) and not re.search("encod|embed|feature|extract", method)


def trial(
    backend: str,
    block: str,
    upstream: str,
    original: Any,
    args: tuple[Any, ...],
    precision: str = "",
    installation: Any = None,
) -> Trial | None:
    """Return the trial of one method of one model, or None if the engines were uninstalled in the meantime.

    ``installation`` is the activation of the engine. Each installation makes its own, so it never finds an older pass.
    """
    subject = _subject(original, args)
    kind = subject if isinstance(subject, type) else type(subject)
    method = getattr(original, "__name__", "call")
    engine = None if installation is None else ref(installation)
    name = method if subject is original else f"{kind.__qualname__}.{method}"
    with _LOCK:
        release = RELEASES.get((backend, upstream))
        if release is None:
            return None
        key = (backend, upstream, engine, block, release, f"{kind.__module__}.{kind.__qualname__}", method, precision)
        known = _SUBJECTS.get(id(subject))
        if known is None or known.owner() is not subject or known.changed():
            try:
                known = _SUBJECTS[id(subject)] = _Subject(subject)
            except TypeError:
                one = Trial(release, name)
                one.refuse("belongs to an object that no weak reference can follow")
                return one
        if key not in known.trials:
            known.trials[key] = Trial(release, name, _chooses(kind.__name__, method))
        return known.trials[key]


def replayable(args: tuple[Any, ...], kwargs: Mapping[str, Any], owners: tuple[str, ...] = (), method: Any = None) -> bool:
    """Whether a call can run twice, once in the engine and once in the original."""
    name = getattr(method, "__name__", "")
    return not (any((one, name) in ONCE for one in owners) or _once_only(args) or _once_only(kwargs))


def without_owner(args: tuple[Any, ...], method: Any) -> tuple[Any, ...]:
    """Leave out the object of a method that is replaced on its class. A pipeline can be called, but the call does not use it up."""
    return args[1:] if args and hasattr(type(args[0]), getattr(method, "__name__", "")) else args


def watched(upstream: str = "transformers") -> bool:
    """Whether shortcuts around the methods of ``upstream`` that get compared stay off.

    They replace steps of the library itself, which no trial compares, so an untested release never uses them.
    """
    return any(name == upstream for _, name in list(RELEASES)) or _verify.SHADOW.enabled()


__all__ = ["CALLS", "INSIDE", "RELEASES", "UNTESTED", "Trial", "admit", "forget", "keep", "newer", "padding", "replayable", "size", "trial", "usable", "watched", "without_owner"]
