# SPDX-License-Identifier: MIT OR Apache-2.0
"""Shared checks at audio SDK boundaries."""

from __future__ import annotations

from collections.abc import Callable
from inspect import Signature
from typing import Any
from weakref import finalize


def bind(
    signature: Signature, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> dict[str, Any] | None:
    """Leave bad calls to the SDK so only its own error reaches the caller."""
    try:
        return signature.bind(*args, **kwargs).arguments
    except TypeError:
        return None


def _placement(device: Any, target: str) -> bool:
    if isinstance(device, str):
        return device in ("cpu", "cpu:0", target, target + ":0")
    kind = getattr(device, "type", None)
    return kind == "cpu" or (kind == target and device.index in (None, 0))


def supports_device(torch: Any, target: str, *devices: Any) -> bool:
    """Fixed-device engines select GPU zero even when the SDK works on CPU."""
    if not all(_placement(d, target) for d in devices if d is not None):
        return False
    if target != "cuda" or (cuda := getattr(torch, "cuda", None)) is None:
        return True
    try:
        return bool(cuda.current_device() == 0)
    except (AssertionError, RuntimeError):
        return False


def _close(cuda: Any, index: int, close: Callable[[], None]) -> None:
    with cuda.device(index):
        close()


class _CudaEngine:
    """Keep the raw handle alive until its last user releases it on any thread."""

    def __init__(self, cuda: Any, index: int, engine: Any) -> None:
        self._engine = engine
        # Native destructors call cudaSetDevice. The callback holds the raw
        # engine, never this wrapper, and runs once across explicit close and GC.
        self.close = finalize(self, _close, cuda, index, engine.close)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._engine, name)


def load(
    torch: Any, target: str, create: Callable[..., Any], *args: Any, index: int = 0
) -> Any:
    """Guard CUDA construction and destruction, including failed loads."""
    if target != "cuda" or (cuda := getattr(torch, "cuda", None)) is None:
        return create(*args)
    if cuda.current_device() != index:
        raise ValueError("unsupported CUDA device")
    with cuda.device(index):
        return _CudaEngine(cuda, index, create(*args))
