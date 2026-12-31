# SPDX-License-Identifier: MIT
"""Shared ``.tfw`` weight-cache helpers: atomic writes, manifest checks, torch-free reads.

This module is byte-identical to ``native/common/python/tfw.py`` in both
``tinyfused-metal`` and ``tinyfused-cuda``; both test suites assert it.

- :func:`atomic_output` / :func:`atomic_write_text` publish a file with
  ``mkstemp`` + ``fsync`` + ``os.replace``, so readers never see a torn file
  and concurrent packers never truncate each other.
- :func:`check_tfw_manifest` / :func:`validate_tfw` apply the same bounds rules
  as the native loaders before a path reaches C.
- :func:`source_signature` fingerprints the source files a cache was packed
  from, so a changed checkpoint is never served from a stale cache.
- :class:`TorchZip` reads PyTorch zip checkpoints without importing torch,
  with a strict ``find_class`` allowlist and bounds-checked strided views.
"""

from __future__ import annotations

import collections
import contextlib
import hashlib
import io
import json
import os
import pickle
import tempfile
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

import numpy as np  # type: ignore[import-not-found]

TFW_PAGE_ALIGN = 16384
TFW_TENSOR_ALIGN = 256
TFW_VEC_ALIGN = 16


def align_up(size: int, alignment: int) -> int:
    """Round ``size`` up to the next multiple of power-of-two ``alignment``."""
    return (size + alignment - 1) & ~(alignment - 1)


def default_cache_dir(engine: str | None = None) -> Path:
    """Return the persistent directory used for cached ``.tfw`` weight blobs."""
    override = os.environ.get("TINYFUSED_CACHE_DIR")
    if override:
        base = Path(override).expanduser()
    else:
        xdg = os.environ.get("XDG_CACHE_HOME")
        base = (
            (Path(xdg).expanduser() if xdg else Path.home() / ".cache")
            / "tinyfused"
            / "tfw"
        )
    target = base / engine if engine else base
    target.mkdir(parents=True, exist_ok=True)
    return target


def tfw_sidecar_path(tfw_path: str | os.PathLike[str]) -> Path:
    """Return the ``<model>.tfw.json`` sidecar path corresponding to ``tfw_path``."""
    return Path(f"{Path(tfw_path)}.json")


# ---------------------------------------------------------------------------
# Atomic publication
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def atomic_output(
    path: str | os.PathLike[str], *, invalidates: Iterable[str | os.PathLike[str]] = ()
) -> Iterator[IO[bytes]]:
    """Write ``path`` through a private temp file and publish it atomically.

    The temp file is created with ``mkstemp`` next to ``path`` (unique per
    writer), flushed and ``fsync``-ed, then moved over ``path`` with
    ``os.replace``. Each path in ``invalidates`` (for example the sidecar that
    describes the old file) is removed just before the move, so no reader can
    pair the new file with stale metadata. On error the temp file is removed
    and ``path`` is untouched.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        for stale in invalidates:
            Path(stale).unlink(missing_ok=True)
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def atomic_tfw_output(
    path: str | os.PathLike[str],
) -> contextlib.AbstractContextManager[IO[bytes]]:
    """:func:`atomic_output` for a ``.tfw`` blob; its old ``.tfw.json`` sidecar is retired first."""
    return atomic_output(path, invalidates=[tfw_sidecar_path(path)])


def atomic_write_text(path: str | os.PathLike[str], text: str) -> Path:
    """Publish ``text`` (UTF-8) at ``path`` atomically; return the path."""
    with atomic_output(path) as handle:
        handle.write(text.encode("utf-8"))
    return Path(path)


def source_signature(*paths: str | os.PathLike[str], version: str) -> str:
    """Fingerprint source files by name, size and mtime (not content: files are multi-GB).

    ``version`` contains the ``PACK_VERSION`` of the packer that reads the files.
    """
    digest = hashlib.sha256(f"tfw-src-v{version}".encode())
    for raw in sorted(str(p) for p in paths):
        st = Path(raw).stat()
        digest.update(f"|{Path(raw).name}:{st.st_size}:{st.st_mtime_ns}".encode())
    return digest.hexdigest()[:32]


def cache_is_fresh(
    meta_path: str | os.PathLike[str], signature: str, *outputs: str | os.PathLike[str]
) -> bool:
    """Return whether every output exists and ``meta_path`` records ``signature``."""
    if not all(Path(p).exists() for p in (meta_path, *outputs)):
        return False
    try:
        meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(meta, dict) and meta.get("source_signature") == signature


# ---------------------------------------------------------------------------
# Manifest validation (mirrors native validate_tfw_manifest)
# ---------------------------------------------------------------------------
def _byte_count(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, int) and value >= 0:
        return value
    return None


def _entry_span(entry: Any) -> tuple[int | None, int | None]:
    if isinstance(entry, dict):
        nbytes = _byte_count(entry["nbytes"]) if "nbytes" in entry else 0
        return _byte_count(entry.get("offset")), nbytes
    return _byte_count(entry), 0


def _check_table(table: Any, name: str, file_size: int) -> None:
    if not isinstance(table, dict):
        raise ValueError(f".tfw.json '{name}' must be a JSON object")
    for key, entry in table.items():
        offset, nbytes = _entry_span(entry)
        if offset is None or nbytes is None:
            raise ValueError(
                f".tfw.json {name}['{key}'] must be a non-negative integer offset (or {{offset, nbytes}})"
            )
        if offset >= file_size or nbytes > file_size - offset:
            raise ValueError(
                f".tfw.json {name}['{key}'] out of bounds: offset {offset} + nbytes {nbytes} "
                f"> file size {file_size}"
            )


def check_tfw_manifest(meta: Any, file_size: int) -> None:
    """Raise ``ValueError`` unless every manifest entry lies inside a ``file_size``-byte blob."""
    if not isinstance(meta, dict):
        raise ValueError("Invalid .tfw.json manifest (not a JSON object)")
    if "total_bytes" in meta:
        total = _byte_count(meta["total_bytes"])
        if total is None:
            raise ValueError(".tfw.json total_bytes must be a non-negative integer")
        if total > file_size:
            raise ValueError(
                f".tfw.json total_bytes {total} exceeds .tfw file size {file_size} "
                "(truncated or mismatched weights)"
            )
    tables = [name for name in ("offsets", "tensors") if name in meta]
    if not tables:
        raise ValueError(".tfw.json has no 'offsets' or 'tensors' table")
    for name in tables:
        _check_table(meta[name], name, file_size)


def validate_tfw(tfw_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Check ``tfw_path`` and its sidecar before handing the path to native code.

    Returns
    -------
    dict[str, Any]
        The parsed sidecar.

    Raises
    ------
    FileNotFoundError
        If the ``.tfw`` binary or ``.tfw.json`` sidecar is missing.
    ValueError
        If the binary is empty or the sidecar is malformed or out of bounds.
    """
    bin_path = Path(tfw_path)
    meta_path = tfw_sidecar_path(bin_path)
    if not bin_path.is_file():
        raise FileNotFoundError(f"Missing .tfw weight file: {bin_path}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing .tfw.json sidecar: {meta_path}")
    size = bin_path.stat().st_size
    if size <= 0:
        raise ValueError(f"Empty .tfw weight file: {bin_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    check_tfw_manifest(meta, size)
    return dict(meta)


class TfwWriter:
    """Atomic 16 KB page-aligned ``.tfw`` + ``.tfw.json`` binary writer."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self._out = atomic_output(self.path, invalidates=[tfw_sidecar_path(self.path)])
        self._fp = self._out.__enter__()
        self.offset = 0
        self.offsets: dict[str, int] = {}

    def _pad(self, alignment: int) -> None:
        rem = self.offset % alignment
        if rem:
            pad = alignment - rem
            self._fp.write(b"\x00" * pad)
            self.offset += pad

    def write_tensor(
        self, name: str, array: np.ndarray, *, alignment: int = TFW_TENSOR_ALIGN
    ) -> int:
        """Write contiguous tensor bytes aligned to ``alignment`` and return its byte offset."""
        self._pad(alignment)
        pos = self.offset
        raw = np.ascontiguousarray(array).tobytes()
        self._fp.write(raw)
        self.offset += len(raw)
        self.offsets[name] = pos
        return pos

    def finish(self, metadata: dict[str, Any] | None = None) -> Path:
        """Pad to 16 KB, publish ``.tfw``, then publish ``.tfw.json``."""
        self._pad(TFW_PAGE_ALIGN)
        self._out.__exit__(None, None, None)
        payload = dict(metadata or {})
        payload.setdefault("offsets", self.offsets)
        payload["total_bytes"] = self.offset
        atomic_write_text(tfw_sidecar_path(self.path), json.dumps(payload, indent=2))
        return self.path


# ---------------------------------------------------------------------------
# Torch-free PyTorch zip checkpoint reader
# ---------------------------------------------------------------------------
TORCH_STORAGE_DTYPES: dict[str, np.dtype[Any]] = {
    "FloatStorage": np.dtype("<f4"),
    "HalfStorage": np.dtype("<f2"),
    "BFloat16Storage": np.dtype("<u2"),  # widened to float32 by TorchZip.array
    "DoubleStorage": np.dtype("<f8"),
    "LongStorage": np.dtype("<i8"),
    "IntStorage": np.dtype("<i4"),
    "ShortStorage": np.dtype("<i2"),
    "CharStorage": np.dtype("i1"),
    "ByteStorage": np.dtype("u1"),
    "BoolStorage": np.dtype("?"),
}


@dataclass(frozen=True)
class TorchStorage:
    """One storage blob named in a checkpoint (``data/<key>``)."""

    key: str
    dtype_name: str
    numel: int


@dataclass(frozen=True)
class TorchTensor:
    """A tensor's view of a storage, as recorded in the pickle (unvalidated)."""

    storage: TorchStorage
    offset: Any
    shape: tuple[Any, ...]
    stride: tuple[Any, ...]


def _rebuild_tensor(
    storage: Any, offset: Any, size: Any, stride: Any, *_: Any
) -> TorchTensor:
    if not isinstance(storage, TorchStorage):
        raise pickle.UnpicklingError("tensor rebuild without a storage reference")
    try:
        return TorchTensor(storage, offset, tuple(size), tuple(stride))
    except TypeError as exc:
        raise pickle.UnpicklingError(f"Malformed tensor geometry: {exc}") from None


def _rebuild_parameter(data: Any, *_: Any) -> Any:
    return data


_ALLOWED_GLOBALS: dict[tuple[str, str], Any] = {
    ("collections", "OrderedDict"): collections.OrderedDict,
    ("torch._utils", "_rebuild_tensor_v2"): _rebuild_tensor,
    ("torch._utils", "_rebuild_tensor"): _rebuild_tensor,
    ("torch._utils", "_rebuild_parameter"): _rebuild_parameter,
    **{("torch", name): name for name in TORCH_STORAGE_DTYPES},
}


class _SafeUnpickler(pickle.Unpickler):
    """Resolve only the allowlisted globals; refuse everything else."""

    def find_class(self, module: str, name: str) -> Any:
        try:
            return _ALLOWED_GLOBALS[(module, name)]
        except KeyError:
            raise pickle.UnpicklingError(
                f"Refusing global {module}.{name} in a torch-free checkpoint"
            ) from None

    def persistent_load(self, pid: Any) -> Any:
        if not (isinstance(pid, tuple) and len(pid) == 5 and pid[0] == "storage"):
            raise pickle.UnpicklingError(f"Unsupported persistent_id: {pid!r}")
        _, dtype_name, key, _location, numel = pid
        if dtype_name not in TORCH_STORAGE_DTYPES or _byte_count(numel) is None:
            raise pickle.UnpicklingError(f"Invalid storage reference: {pid!r}")
        return TorchStorage(str(key), dtype_name, int(numel))


def _ints(values: tuple[Any, ...]) -> bool:
    return all(_byte_count(v) is not None and not isinstance(v, float) for v in values)


def checked_strided_view(
    flat: np.ndarray, offset: Any, shape: tuple[Any, ...], stride: tuple[Any, ...]
) -> np.ndarray:
    """Return the read-only strided view a checkpoint describes, or raise.

    Every index is checked in element units before ``as_strided`` sees it:
    ``offset``, every dimension and every stride must be non-negative
    integers, and the last element addressed,
    ``offset + sum((d - 1) * s)``, must lie inside ``flat``.

    Raises
    ------
    pickle.UnpicklingError
        If the view would read outside ``flat`` or the geometry is malformed.
    """
    if len(shape) != len(stride) or not _ints((offset, *shape, *stride)):
        raise pickle.UnpicklingError(
            f"Malformed tensor geometry: offset={offset!r} shape={shape!r} stride={stride!r}"
        )
    if any(dim == 0 for dim in shape):
        return np.empty(shape, dtype=flat.dtype)
    last = offset + sum((dim - 1) * step for dim, step in zip(shape, stride))
    if last >= flat.size:
        raise pickle.UnpicklingError(
            f"Tensor view out of bounds: last element {last} >= storage size {flat.size}"
        )
    item = flat.dtype.itemsize
    return np.lib.stride_tricks.as_strided(
        flat[offset:],
        shape=shape,
        strides=tuple(step * item for step in stride),
        writeable=False,
    )


class TorchZip:
    """Read a PyTorch zip checkpoint (``.pth`` / ``.pt`` / ``.bin``) without importing torch.

    Use :meth:`load` for the pickled structure (tensors appear as
    :class:`TorchTensor`) and :meth:`array` to materialize one tensor.
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self._zip = zipfile.ZipFile(path, "r")
        pkl = next((n for n in self._zip.namelist() if n.endswith("data.pkl")), None)
        if pkl is None:
            self._zip.close()
            raise ValueError(f"No data.pkl inside {path}; not a PyTorch zip checkpoint")
        self._pkl = pkl
        self._prefix = pkl[: -len("data.pkl")]

    def __enter__(self) -> TorchZip:
        """Return ``self`` for use as a context manager."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the underlying zip archive on context exit."""
        self.close()

    def close(self) -> None:
        """Close the underlying zip file."""
        self._zip.close()

    def load(self) -> Any:
        """Unpickle the checkpoint structure through the strict allowlist."""
        return _SafeUnpickler(io.BytesIO(self._zip.read(self._pkl))).load()

    def _storage(self, storage: TorchStorage) -> np.ndarray:
        dtype = TORCH_STORAGE_DTYPES[storage.dtype_name]
        raw = self._zip.read(f"{self._prefix}data/{storage.key}")
        if len(raw) < storage.numel * dtype.itemsize:
            raise pickle.UnpicklingError(
                f"Storage {storage.key} holds {len(raw)} bytes, fewer than numel {storage.numel}"
            )
        return np.frombuffer(raw, dtype=dtype, count=storage.numel)

    def array(self, tensor: TorchTensor) -> np.ndarray:
        """Materialize ``tensor`` as a contiguous array (BF16 widened to float32)."""
        flat = self._storage(tensor.storage)
        out = np.ascontiguousarray(
            checked_strided_view(flat, tensor.offset, tensor.shape, tensor.stride)
        )
        if tensor.storage.dtype_name == "BFloat16Storage":
            out = (out.astype(np.uint32) << 16).view(np.float32)
        return out


def _materialize(obj: Any, reader: TorchZip) -> Any:
    if isinstance(obj, TorchTensor):
        return reader.array(obj)
    if isinstance(obj, dict):
        return type(obj)((k, _materialize(v, reader)) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return type(obj)(_materialize(v, reader) for v in obj)
    return obj


def load_torch_zip(path: str | os.PathLike[str]) -> Any:
    """Load a PyTorch zip checkpoint with every tensor materialized as a numpy array."""
    with TorchZip(path) as reader:
        return _materialize(reader.load(), reader)
