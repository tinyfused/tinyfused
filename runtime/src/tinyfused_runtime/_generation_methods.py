# SPDX-License-Identifier: MIT
"""Preserve upstream Transformers methods and user instrumentation."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import suppress
from functools import wraps
from inspect import getattr_static
from pathlib import Path
from threading import Lock
from typing import Any


def sdk_method(cls: type, name: str) -> bool:
    """Check that wrappers belong to the SDK and its framework decorators."""
    # wraps() copies __module__. Check the implementing module of each wrapper.
    method = getattr(cls, name, None)
    seen: set[int] = set()
    while method is not None:
        source = getattr(method, "__globals__", {}).get("__name__", "")
        if id(method) in seen or source not in {
            cls.__module__,
            "transformers.generation.utils",
            "torch.utils._contextlib",
            "transformers.utils.generic",
            "transformers.utils.deprecation",
        }:
            return False
        seen.add(id(method))
        method = getattr(method, "__wrapped__", None)
    return True


def bind_class_method(model: Any, name: str) -> Any:
    """Bypass an instance route while honoring the class descriptor protocol."""
    cls = type(model)
    raw = getattr_static(cls, name)
    bind = getattr(type(raw), "__get__", None)
    return bind(raw, model, cls) if bind is not None else raw


def preserve_methods(
    hooks: Any, model: Any, record: dict[str, Any], run: Callable[..., Any]
) -> Callable[..., Any]:
    """Honor class instrumentation installed after a checkpoint was loaded."""
    cls = type(model)
    generate = getattr_static(cls, "generate", None)
    forward = getattr_static(cls, "forward", None)

    @wraps(run)
    def invoke(*args: Any, **kwargs: Any) -> Any:
        current = type(model)
        if (
            current is not cls
            or getattr_static(current, "generate", None) is not generate
            or getattr_static(current, "forward", None) is not forward
        ):
            original = bind_class_method(model, "generate")
            return hooks.delegate(
                record, original, "modified model class", *args, **kwargs
            )
        return run(*args, **kwargs)

    return invoke


def monolith_qualified(
    hooks: Any, directory: Path, checkpoint: Mapping[str, str]
) -> bool:
    """Require the verified single-file release with no shard index."""
    return not (directory / "model.safetensors.index.json").exists() and all(
        hooks.content_digest(directory / name) == digest
        for name, digest in checkpoint.items()
    )


class LazyHandle:
    """Thread-safe lazy opener for a native engine bound to a checkpoint directory."""

    _close_cuda = False

    def __init__(self, hooks: Any, engine: Any, directory: Path) -> None:
        self.hooks = hooks
        self.engine = engine
        self.directory = directory
        self.lock = Lock()
        self.native: Any = None

    @property
    def loaded(self) -> bool:
        return self.native is not None

    def get(self) -> Any:
        with self.lock:
            if not self.loaded:
                self.native = self._open()
            return self.native

    def _open(self) -> Any:
        raise NotImplementedError

    def __del__(self) -> None:
        if self._close_cuda and self.native is not None and self.hooks._BACKEND == "cuda":
            with suppress(Exception), self.hooks.torch_module().cuda.device(0):
                self.native.close()
