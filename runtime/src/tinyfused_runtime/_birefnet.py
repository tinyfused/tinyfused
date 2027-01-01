# SPDX-License-Identifier: MIT
"""Fixed-shape BiRefNet input, checkpoint and rembg session contracts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


def signature(source: Path, precision: str, version: str) -> str:
    """Bind the pack to its packer and to the graph with the embedded weights."""
    digest = hashlib.sha256(f"{version}:{precision}:".encode())
    with source.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def reusable(output: Path, manifest: Path, sig: str, precision: str) -> bool:
    try:
        meta = json.loads(manifest.read_bytes())
        return (
            isinstance(meta, dict)
            and meta.get("sig") == sig
            and meta.get("precision") == precision
            and output.stat().st_size == meta.get("total_bytes")
        )
    except (OSError, ValueError):
        return False


_INPUT_SHAPE = (1, 3, 1024, 1024)


def native_input(image: NDArray[Any]) -> NDArray[np.float32]:
    """Check the shape before passing a raw pointer without a buffer length."""
    if np.shape(image) != _INPUT_SHAPE:
        raise ValueError(f"expected BiRefNet input shape {_INPUT_SHAPE}")
    return np.ascontiguousarray(image, dtype=np.float32)


class _Input:
    name = "input_image"

    @property
    def shape(self) -> list[int]:
        return list(_INPUT_SHAPE)

    type = "tensor(float)"


class _Output:
    name = "output_image"

    @property
    def shape(self) -> list[int]:
        return [1, 1, 1024, 1024]

    type = "tensor(float)"


def _valid_outputs(outputs: Any) -> bool:
    return outputs is None or (
        isinstance(outputs, list) and (not outputs or outputs == [_Output.name])
    )


def _supported(outputs: Any, feed: Any, options: Any) -> bool:
    if (
        options is not None
        or not isinstance(feed, dict)
        or feed.keys() != {_Input.name}
        or not _valid_outputs(outputs)
    ):
        return False
    image = feed[_Input.name]
    return (
        isinstance(image, np.ndarray)
        and image.dtype == np.float32
        and image.shape == _INPUT_SHAPE
    )


class InnerSession:
    """Route the single native tensor signature and let ORT validate other calls."""

    backend: Any
    provider: str

    def __init__(
        self,
        engine: Any,
        activation: Any,
        stock: Callable[[], Any],
        record: dict[str, Any],
    ) -> None:
        self.engine = engine
        self.record = record
        self._activation = activation
        self.stock = stock

    def active(self) -> bool:
        return bool(
            self._activation.active
            and self.backend._eligible(("birefnet", "rembg"), "rembg", warn=False)
        )

    def get_inputs(self) -> list[Any]:
        return [_Input()] if self.active() else self.stock().inner_session.get_inputs()

    def get_outputs(self) -> list[Any]:
        return (
            [_Output()] if self.active() else self.stock().inner_session.get_outputs()
        )

    def get_providers(self) -> list[str]:
        if self.active():
            return [self.provider]
        return list(self.stock().inner_session.get_providers())

    def run(self, output_names: Any, input_feed: Any, run_options: Any = None) -> Any:
        args = (output_names, input_feed, run_options)
        if not self.active():
            return self.stock().inner_session.run(*args)
        backend = self.backend
        if not _supported(*args):
            return backend.delegate(
                self.record,
                self.stock().inner_session.run,
                "unsupported ORT call",
                *args,
            )
        return backend.or_original(
            self.record,
            lambda: [
                backend.run_accelerated(
                    self.record,
                    "rembg birefnet session run",
                    self.engine.forward_nchw,
                    input_feed[_Input.name],
                )
            ],
            lambda: self.stock().inner_session.run(*args),
        )
