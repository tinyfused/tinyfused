# SPDX-License-Identifier: MIT
"""Shared declarative ctypes ABI binder, library loader, and handle lifecycle helpers."""

from __future__ import annotations

import ctypes
import json
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar

from .._native import native_call as native_call
from .._native import native_close as native_close

T = TypeVar("T")

_TYPE_CODES: dict[str | None, Any] = {
    None: None,
    "v": ctypes.c_void_p,
    "s": ctypes.c_char_p,
    "b": ctypes.c_bool,
    "i": ctypes.c_int,
    "i32": ctypes.c_int32,
    "i64": ctypes.c_int64,
    "u32": ctypes.c_uint32,
    "u64": ctypes.c_uint64,
    "z": ctypes.c_size_t,
    "f": ctypes.c_float,
    "d": ctypes.c_double,
    "u8": ctypes.c_uint8,
    "v*": ctypes.POINTER(ctypes.c_void_p),
    "i*": ctypes.POINTER(ctypes.c_int),
    "i32*": ctypes.POINTER(ctypes.c_int32),
    "i64*": ctypes.POINTER(ctypes.c_int64),
    "u8*": ctypes.POINTER(ctypes.c_uint8),
    "f*": ctypes.POINTER(ctypes.c_float),
    "d*": ctypes.POINTER(ctypes.c_double),
}


def _resolve_ctype(spec: Any) -> Any:
    if spec is None or isinstance(spec, str):
        return _TYPE_CODES[spec]
    return spec


class CTypesABI:
    """Declarative table-driven ctypes ABI specification for a native engine library.

    Each entry in ``required`` or ``optional`` maps a suffix (appended to ``prefix``)
    to ``(argtypes, restype)`` where each type may be a short code (``"v"``, ``"s"``,
    ``"i"``, ``"i32"``, ``"u64"``, ``"f"``, ``"d"``, ``"f*"``, ``"d*"``, ``"i*"``,
    ``"i32*"``, ``"u8*"``, ``None``) or any ctypes type/pointer/structure.
    """

    __slots__ = ("optional", "prefix", "required")

    def __init__(
        self,
        prefix: str,
        required: Mapping[str, tuple[Sequence[Any], Any]],
        optional: Mapping[str, tuple[Sequence[Any], Any]] = (),  # type: ignore[assignment]
    ) -> None:
        self.prefix = prefix
        self.required = {
            name: (tuple(_resolve_ctype(a) for a in args), _resolve_ctype(res))
            for name, (args, res) in required.items()
        }
        self.optional = {
            name: (tuple(_resolve_ctype(a) for a in args), _resolve_ctype(res))
            for name, (args, res) in dict(optional).items()
        }

    def bind(self, lib: Any) -> Any:
        """Assign ``argtypes`` and ``restype`` for all required and present optional symbols."""
        for name, (argtypes, restype) in self.required.items():
            fn = getattr(lib, f"{self.prefix}_{name}")
            fn.argtypes = list(argtypes)
            fn.restype = restype
        for name, (argtypes, restype) in self.optional.items():
            fn = getattr(lib, f"{self.prefix}_{name}", None)
            if fn is not None:
                fn.argtypes = list(argtypes)
                fn.restype = restype
        return lib


def resolve_lib_path(
    lib_name: str,
    env_var: str | None,
    pkg_file: str | os.PathLike[str],
    lib_path: str | os.PathLike[str] | None = None,
    *,
    strict_env: bool = False,
) -> Path:
    """Resolve an explicit library path, env-dir override, or bundled ``_libs`` file."""
    if lib_path is not None:
        return Path(lib_path)
    if env_var:
        root = os.getenv(env_var)
        if root:
            candidate = Path(root) / lib_name
            if strict_env or candidate.is_file():
                return candidate
    return Path(pkg_file).resolve().parents[1] / "_libs" / lib_name


def load_bundled_lib(
    lib_name: str,
    env_var: str | None,
    pkg_file: str | os.PathLike[str],
    loader: Callable[[str], Any],
    abi: CTypesABI | Callable[[Any], Any],
    lib_path: str | os.PathLike[str] | None = None,
    *,
    strict_env: bool = False,
) -> Any:
    """Resolve a bundled or env-overridden native library, load it, and bind its ABI."""
    path = resolve_lib_path(
        lib_name, env_var, pkg_file, lib_path, strict_env=strict_env
    )
    lib = loader(os.fspath(path))
    return abi.bind(lib) if isinstance(abi, CTypesABI) else abi(lib)


def _find_fallback_lib(
    lib_name: str,
    env_var: str,
    backend_label: str,
    pkg_file: str | os.PathLike[str],
) -> Path:
    candidates: list[Path] = []
    env_dir = os.environ.get(env_var)
    if env_dir:
        candidates.append(Path(env_dir) / lib_name)
    candidates.append(Path(pkg_file).resolve().parents[1] / "_libs" / lib_name)
    resolved = next((p for p in candidates if p.is_file()), None)
    if resolved is None:
        raise FileNotFoundError(
            f"Native {backend_label} library {lib_name!r} not found. "
            f"Build it or set {env_var}."
        ) from None
    return resolved


def load_cached_lib(
    lib_path: Path | None,
    *,
    engine: str,
    lib_name: str,
    env_var: str,
    backend_label: str,
    pkg_file: str | os.PathLike[str],
    loader: Callable[[str], Any],
    load_library: Callable[[str], Any],
    configure: Callable[[Any], Any],
    cache: dict[str, Any],
    lock: Any,
) -> Any:
    """Load, configure, and cache a native library with KeyError fallback to env/_libs."""
    key = str(lib_path) if lib_path is not None else os.environ.get(env_var, "")
    with lock:
        cached = cache.get(key)
        if cached is not None:
            return cached
        if lib_path is not None:
            lib = loader(str(lib_path))
        else:
            try:
                lib = load_library(engine)
            except KeyError:
                lib = loader(
                    str(_find_fallback_lib(lib_name, env_var, backend_label, pkg_file))
                )
        configure(lib)
        cache[key] = lib
        return lib


def make_bundled_loader(
    abi: CTypesABI, *, has_env: bool = True, strict_env: bool = False
) -> Callable[..., Any]:
    """Build a ``load_*_lib(lib_path, *, lib_name, ..., pkg_file, loader)`` helper."""
    if not has_env:
        def _load_no_env(
            lib_path: str | Path | None,
            *,
            lib_name: str,
            pkg_file: str | os.PathLike[str],
            loader: Callable[[str], Any],
        ) -> Any:
            return load_bundled_lib(lib_name, None, pkg_file, loader, abi, lib_path)

        return _load_no_env

    def _load(
        lib_path: str | Path | None,
        *,
        lib_name: str,
        pkg_file: str | os.PathLike[str],
        loader: Callable[[str], Any],
        env_var: str | None = None,
        lib_env: str | None = None,
    ) -> Any:
        return load_bundled_lib(
            lib_name,
            env_var or lib_env,
            pkg_file,
            loader,
            abi,
            lib_path,
            strict_env=strict_env,
        )

    return _load


def make_cached_loader(engine: str) -> Callable[..., Any]:
    """Build a cached ``load_*_lib(lib_path, *, ..., load_library, configure, cache, lock)``."""

    def _load(
        lib_path: Path | None,
        *,
        env_var: str,
        backend_label: str,
        pkg_file: str | os.PathLike[str],
        loader: Callable[[str], Any],
        load_library: Callable[[str], Any],
        configure: Callable[[Any], Any],
        cache: dict[str, Any],
        lock: Any,
        lib_name: str | None = None,
        lib_file: str | None = None,
    ) -> Any:
        name = lib_name if lib_name is not None else (lib_file or "")
        return load_cached_lib(
            lib_path,
            engine=engine,
            lib_name=name,
            env_var=env_var,
            backend_label=backend_label,
            pkg_file=pkg_file,
            loader=loader,
            load_library=load_library,
            configure=configure,
            cache=cache,
            lock=lock,
        )

    return _load


def load_bound_lib(
    load_library: Callable[..., Any],
    bound_libs: Any,
    engine: str,
    abi: CTypesABI | Callable[[Any], Any],
    lib_path: str | os.PathLike[str] | None = None,
) -> Any:
    """Load via backend ``load_library`` and bind ``abi`` once per library handle."""
    lib = load_library(engine, Path(lib_path) if lib_path is not None else None)
    if lib not in bound_libs:
        if isinstance(abi, CTypesABI):
            abi.bind(lib)
        else:
            abi(lib)
        if isinstance(bound_libs, set):
            bound_libs.add(lib)
        else:
            bound_libs[lib] = True
    return lib


def bind_signatures(
    lib: Any,
    prefix: str,
    signatures: Mapping[str, tuple[Sequence[Any], Any]],
) -> Any:
    """Assign ``argtypes`` and ``restype`` for ``{prefix}_{name}`` symbols on ``lib``."""
    return CTypesABI(prefix, signatures).bind(lib)


def bind_once(lib: Any, bound_cache: Any, binder: Callable[[Any], None]) -> Any:
    """Bind ctypes signatures on ``lib`` at most once per handle identity."""
    if lib not in bound_cache:
        binder(lib)
        bound_cache[lib] = True
    return lib


def decode_last_error(
    lib: Any,
    fn_name: str,
    fallback: str = "unknown error",
) -> str:
    """Read and decode a C ``*_last_error`` message with UTF-8 replacement."""
    raw = getattr(lib, fn_name)()
    return raw.decode("utf-8", errors="replace") if raw else fallback


def load_tfw_meta(
    engine: Any,
    tfw_path: str | os.PathLike[str],
    *,
    int_fields: Mapping[str, tuple[str, int | None]] = (),  # type: ignore[assignment]
) -> Path:
    """Load sidecar ``<tfw_path>.json`` metadata and populate integer config attrs."""
    path = Path(tfw_path)
    engine.tfw_path = path
    engine._meta = json.loads(Path(f"{path}.json").read_text(encoding="utf-8"))
    cfg = engine._meta["config"]
    engine.config = cfg
    for attr, (key, default) in dict(int_fields).items():
        val = cfg[key] if default is None else cfg.get(key, default)
        setattr(engine, attr, int(val))
    engine.last_ms = 0.0
    return path


def check_native_handle(
    handle: Any,
    lib: Any,
    err_fn: str,
    create_label: str,
    fallback: str = "unknown",
) -> Any:
    """Verify a native create handle is non-null or raise ``RuntimeError``."""
    if not handle:
        err = decode_last_error(lib, err_fn, fallback)
        raise RuntimeError(f"{create_label} failed: {err}")
    return handle


def check_native_rc(
    rc: int,
    lib: Any,
    err_fn: str,
    op_label: str,
    *,
    nonzero: bool = True,
) -> None:
    """Raise ``RuntimeError`` when a C status code indicates failure."""
    failed = (rc != 0) if nonzero else (rc < 0)
    if failed:
        err = decode_last_error(lib, err_fn, str(rc))
        raise RuntimeError(f"{op_label} failed: {err}")


def make_raise_native(
    err_fn: str,
    fallback: str = "native GPU call failed",
    *,
    lib_attr: str = "_lib",
) -> Callable[[Any], None]:
    """Create a ``_raise_native(self)`` helper that decodes ``err_fn`` and raises."""

    def _raise_native(self: Any) -> None:
        raise RuntimeError(decode_last_error(getattr(self, lib_attr), err_fn, fallback))

    return _raise_native


def make_from_pretrained(
    pack_fn: Callable[..., Path],
    default_cache_dir: Callable[[str], Path],
    engine: str,
    *,
    default_model: str | None = None,
) -> Any:
    """Create a standard ``from_pretrained(cls, model_id_or_dir, cache_dir=None, **kw)``."""

    @classmethod
    def from_pretrained(
        cls: type[Any],
        model_id_or_dir: str | Path = default_model,  # type: ignore[assignment]
        cache_dir: str | Path | None = None,
        **kwargs: Any,
    ) -> Any:
        if model_id_or_dir is None:
            raise TypeError("from_pretrained() missing required argument: 'model_id_or_dir'")
        slug = str(model_id_or_dir).strip("/").replace("/", "__")
        cdir = Path(cache_dir) if cache_dir is not None else default_cache_dir(engine)
        tfw_path = pack_fn(model_id_or_dir, cdir / f"{slug}.tfw")
        return cls(tfw_path, **kwargs)

    return from_pretrained


def make_close(
    destroy_fn_name: str,
    *,
    handle_attr: str = "_handle",
    lib_attr: str = "_lib",
) -> Callable[[Any], None]:
    """Create an idempotent, lock-guarded ``close(self)`` method."""

    @native_close
    def close(self: Any) -> None:
        handle = getattr(self, handle_attr, None)
        if handle:
            setattr(self, handle_attr, None)
            lib = getattr(self, lib_attr, None)
            if lib is not None:
                getattr(lib, destroy_fn_name)(handle)

    return close


def enter_self(self: T) -> T:
    """Context-manager ``__enter__`` returning ``self``."""
    return self


def exit_close(self: Any, *_: object) -> None:
    """Context-manager ``__exit__`` closing the engine handle."""
    self.close()


def del_close(self: Any) -> None:
    """Finalizer ``__del__`` closing the engine handle."""
    self.close()


def attach_methods(
    methods: Mapping[str, Any],
    *,
    destroy_fn: str | None = None,
    handle_attr: str = "_handle",
    lib_attr: str = "_lib",
    context_manager: bool = True,
    finalizer: bool = True,
) -> Callable[[type[T]], type[T]]:
    """Attach shared engine methods and standard lifecycle hooks to a ``NativeCalls`` class."""

    def decorate(cls: type[T]) -> type[T]:
        if destroy_fn is not None:
            setattr(
                cls,
                "close",
                make_close(destroy_fn, handle_attr=handle_attr, lib_attr=lib_attr),
            )
        if context_manager:
            setattr(cls, "__enter__", enter_self)
            setattr(cls, "__exit__", exit_close)
        if finalizer:
            setattr(cls, "__del__", del_close)
        for name, fn in methods.items():
            setattr(cls, name, fn)
        return cls

    return decorate
