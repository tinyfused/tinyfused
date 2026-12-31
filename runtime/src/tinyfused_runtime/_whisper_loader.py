# SPDX-License-Identifier: MIT
"""OpenAI Whisper checkpoint selection and packed weight identity."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from time import time_ns
from typing import Any

from ._checkpoint import file_digest
from ._models import Reason
from ._torch_state import supports_device


def _pack_inputs(source: Path) -> tuple[Path, ...]:
    """Follow both packers' CT2, MLX and Hugging Face format priority."""
    if not source.is_dir():
        return (source,)
    if (source / "model.bin").is_file():
        return (source / "model.bin",)
    weights = source / "weights.npz"
    if not weights.is_file():
        weights = source / "model.safetensors"
    return weights, source / "config.json"


def _file_digest(path: Path) -> bytes:
    st = path.stat()
    # A same-size edit with restored mtime may share the previous ctime
    # on coarse filesystems. Never memoize during that two-second window.
    if time_ns() - st.st_ctime_ns <= 2_000_000_000:
        return file_digest(path)
    # Only the in-process memo expires on chmod or remount. The on-disk
    # pack identity is content-based, so unchanged weights reuse the pack.
    identity = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    return _read_digest(path, identity)


@lru_cache(maxsize=32)
def _read_digest(path: Path, _identity: tuple[int, ...]) -> bytes:
    return file_digest(path)


def cache_path(
    source: Path, cache_dir: Path, include_q4: bool = False, *, version: str
) -> Path:
    """Reuse unchanged packs across mounts, but none of another input or packer."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    source = source.expanduser()
    key = hashlib.sha256(f"{version}|q4={int(include_q4)}".encode())
    for item in _pack_inputs(source):
        key.update(item.name.encode())
        key.update(_file_digest(item))
    digest = key.hexdigest()[:32]
    tag = source.stem if source.is_file() else source.name
    if source.is_dir() and source.parent.name == "snapshots":
        tag = source.parent.parent.name
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in tag)[:48]
    return cache_dir / f"{safe}_{digest}.tfw"


def _checkpoint(sdk: Any, name: str, root: Any) -> Path | None:
    models = getattr(sdk, "_MODELS", {})
    if name not in models:
        return Path(name) if os.path.isfile(name) else None
    if root is None:
        cache = os.getenv("XDG_CACHE_HOME", os.path.expanduser("~/.cache"))
        root = os.path.join(cache, "whisper")
    return Path(sdk._download(models[name], root, False))


def factory(
    sdk: Any,
    target: str,
    model: Callable[..., Any],
    *,
    activation: Any,
    eligible: Callable[..., bool],
    config: Callable[[], dict[str, Any]],
    fallback: Callable[..., str],
) -> Callable[[Any], Any]:
    """Route eligible loads while retaining the original loader for each model."""

    def wrap(original: Any) -> Any:
        def load_model(
            name: str,
            device: Any = None,
            download_root: Any = None,
            in_memory: bool = False,
        ) -> Any:
            options = {
                "device": device,
                "download_root": download_root,
                "in_memory": in_memory,
            }
            if not activation.active or not eligible(
                ("whisper", "openai-whisper"), "whisper"
            ):
                return original(name, **options)
            if in_memory is not False or not supports_device(device, target):
                fallback("openai-whisper", Reason.UNSUPPORTED_ARGUMENTS)
                return original(name, **options)
            try:
                path = _checkpoint(sdk, name, download_root)
                if path is not None:
                    return model(
                        name,
                        path,
                        options,
                        config(),
                        original_loader=original,
                        activation=activation,
                    )
            except Exception as exc:  # noqa: BLE001 - Loading is the last safe point for SDK fallback.
                fallback("openai-whisper", Reason.BACKEND_ERROR, exc)
            else:
                fallback("openai-whisper", Reason.UNSUPPORTED_ARGUMENTS)
            return original(name, **options)

        return load_model

    return wrap
