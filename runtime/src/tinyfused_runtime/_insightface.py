# SPDX-License-Identifier: MIT
"""Attach the Buffalo L plan only to a freshly loaded SDK recognition model."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from tinyfused_runtime._native_hooks import distribution_version


def _single_feed(feed: Any) -> bool:
    return type(feed) is dict and len(feed) == 1 and "input.1" in feed


def _crop(feed: Any) -> Any:
    if not _single_feed(feed):
        return None
    x = feed["input.1"]
    if (
        type(x) is not np.ndarray
        or x.dtype != np.float32
        or x.shape != (1, 3, 112, 112)
    ):
        return None
    if not np.isfinite(x).all() or x.min() < -1 or x.max() > 1:
        return None
    return x


def _raw_names(names: Any) -> bool:
    return (
        type(names) is list
        and len(names) == 1
        and type(names[0]) is str
        and names[0] == "683"
    )


class RecognitionHook:
    """Keep SDK preprocessing and validate the session before attaching an engine."""

    def __init__(
        self,
        hooks: Any,
        factory: Callable[[Callable[[], bytes]], Any],
        provider: str,
        refusal: Callable[[Any], str | None],
        distribution: str,
        version: str,
    ) -> None:
        self._hooks = hooks
        self._patches = hooks.ModelPatches("insightface")
        self._open = factory
        self._provider = provider
        self._refusal = refusal
        self._distribution = distribution
        self._version = version

    @staticmethod
    def _stamp(path: Path) -> tuple[int, ...] | None:
        try:
            stat = path.stat()
        except OSError:
            return None
        if stat.st_size != 174383860:
            return None
        return stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns

    def _route(
        self, session: Any, native: Any, record: dict[str, Any]
    ) -> Callable[..., Any]:
        original = session.run
        identity = session._sess

        @wraps(original)
        def run(output_names: Any, input_feed: Any, run_options: Any = None) -> Any:
            if session._sess is not identity or run_options is not None:
                return self._hooks.delegate(
                    record,
                    original,
                    "changed session or run options",
                    output_names,
                    input_feed,
                    run_options,
                )
            if not _raw_names(output_names):
                return self._hooks.delegate(
                    record, original, "output selection", output_names, input_feed
                )
            blob = _crop(input_feed)
            if blob is None:
                return self._hooks.delegate(
                    record,
                    original,
                    "unsupported recognition input",
                    output_names,
                    input_feed,
                )
            return self._hooks.run_accelerated(
                record, "ArcFace Buffalo L", native.run, blob
            )

        return run

    def _attach(self, model: Any, path: Path, stamp: tuple[int, ...]) -> None:
        from insightface.model_zoo.arcface_onnx import ArcFaceONNX  # type: ignore[import-not-found]
        from insightface.model_zoo.model_zoo import PickableInferenceSession  # type: ignore[import-not-found]

        if (
            type(model) is not ArcFaceONNX
            or type(model.session) is not PickableInferenceSession
        ):
            return
        session = model.session
        if self._provider not in session.get_providers():
            return
        if Path(session.model_path) != path or self._stamp(path) != stamp:
            return

        def read_checkpoint() -> bytes:
            snapshot = path.read_bytes()
            if self._stamp(path) != stamp:
                raise ValueError("ArcFace model changed while loading")
            return snapshot

        def setup(record: dict[str, Any]) -> Any:
            installed = distribution_version(self._distribution)
            if installed != self._version:
                raise ValueError(
                    f"the engine needs {self._distribution} {self._version}, "
                    f"not {installed}"
                )
            if reason := self._refusal(session):
                raise ValueError(reason)
            native = self._open(read_checkpoint)
            record["precision"] = "fp32"
            return native, {"session.run": self._route(session, native, record)}

        self._patches.load(model, setup, str(path))

    def _get_model(self, original: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(original)
        def load(name: Any, **kwargs: Any) -> Any:
            if (
                kwargs.keys() - {"providers", "provider_options"}
                or not isinstance(name, (str, Path))
                or not str(name).endswith(".onnx")
            ):
                # not a gate: no SDK model has been loaded or attached yet.
                return original(name, **kwargs)
            path = Path(name)
            stamp = self._stamp(path)
            model = original(name, **kwargs)
            if stamp is not None:
                self._attach(model, path, stamp)
            return model

        return load

    def install(self) -> bool:
        """Preserve InsightFace preprocessing and the caller's ONNX provider options."""
        return bool(
            self._patches.install(
                ("insightface.model_zoo.model_zoo", "", "get_model", self._get_model)
            )
        )

    def uninstall(self) -> None:
        """Restore both the loader and every attached ORT session."""
        self._patches.uninstall()
