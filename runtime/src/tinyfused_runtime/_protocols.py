# SPDX-License-Identifier: MIT
"""Structural protocols decoupling shared runtime hooks from backend suites.

Pure-stdlib module (no ``ctypes``, ``dataclasses``, ``numpy``, or ``torch``) so
importing it adds negligible cold-start cost and obeys the Clean Architecture
Dependency Rule: shared runtime helpers depend only on narrow abstractions, not
concrete CUDA or Metal package modules.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping, Sequence
from contextvars import ContextVar
from pathlib import Path
from types import ModuleType
from typing import Any, NoReturn, Protocol


class NativeHandle(Protocol):
    """Lifecycle contract for an owned native engine handle."""

    def close(self) -> None: ...


class PackerEntry(Protocol):
    """Callable entrypoint for packing weights into a native ``.tfw`` artifact."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...


class HookTarget(Protocol):
    """Metadata describing how one engine attaches to upstream packages."""

    upstreams: tuple[str, ...]
    block_ids: tuple[str, ...]
    unsupported: str

    def upstream_for(self, module: str) -> str: ...


class _DelegationHooks(Protocol):
    """Shared telemetry and call-time failure contract across hook modules."""

    def note_delegation(
        self,
        record: dict[str, Any],
        reason: str,
        *,
        warn: bool = ...,
        engine: str | None = ...,
    ) -> None: ...

    def count_accelerated(self, record: dict[str, Any]) -> None: ...

    def accelerator_failed(
        self, record: dict[str, Any], exc: BaseException, where: str
    ) -> NoReturn: ...


class _CallDispatchHooks(_DelegationHooks, Protocol):
    """Single-decision dispatch contract shared by ``_dropin`` surfaces."""

    _BACKEND: str

    def delegate(
        self,
        record: dict[str, Any],
        original: Callable[..., Any],
        reason: str,
        *args: Any,
        **kwargs: Any,
    ) -> Any: ...

    def run_accelerated(
        self,
        record: dict[str, Any],
        where: str,
        fn: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any: ...

    def count_original(self, record: dict[str, Any]) -> None: ...


class DropInHooks(_CallDispatchHooks, Protocol):
    """Narrow runtime hook surface consumed by shared model adapters."""

    def torch_module(self) -> Any: ...

    def load_options(
        self,
        args: tuple[Any, ...],
        options: dict[str, Any],
        *allowed: str,
    ) -> None: ...

    def return_model_output(
        self, config: Any, bound: Mapping[str, Any]
    ) -> bool: ...

    def config_flag(
        self, bound: Mapping[str, Any], config: Any, name: str
    ) -> bool: ...


class BackendModule(_CallDispatchHooks, Protocol):
    """Per-backend ``_dropin`` module surface passed into ``_dropin_shared``."""

    __package__: str | None
    _AUTO_UPSTREAM: ContextVar[str | None]
    _AUTO_EXPORT: ContextVar[tuple[str, str] | None]

    def _present(self, module: str) -> bool: ...

    def _tested_upstream(self, module: str) -> bool: ...

    def _untested_upstream(self, module: str) -> str: ...

    def _optional_module(self, name: str) -> ModuleType | None: ...

    def _optional_export(self, module: ModuleType, name: str) -> Any: ...

    def _prepare_module(self, name: str) -> ModuleType: ...

    def _target_export(self, module: ModuleType | None, name: str) -> Any: ...

    def _auto_background(self) -> bool: ...

    def _requested(self, name: str, request: Any) -> Any: ...

    def _write_cached_pack(
        self, output: Path, pack: Callable[[Path], Any]
    ) -> Path: ...

    def disabled(self, block_ids: Sequence[str]) -> bool: ...


class SuiteModule(Protocol):
    """Per-backend ``_suite`` module surface passed into ``_suite_shared``."""

    _PKG_DIR: Path
    _LIB_CACHE: MutableMapping[str, Any]
    _CACHED_DEVICE_NAME: str | None
    ENGINES: tuple[str, ...]
    ENGINE_SPECS: Mapping[str, Any]

    def _repo_native_dir(self) -> Path | None: ...

    def _env_shader_candidates(
        self, filename: str, engine: str | None
    ) -> list[Path]: ...

    def _native_shader_candidates(
        self, native: Path, filename: str, engine: str | None
    ) -> list[Path]: ...

    def library_path(self, name: str) -> Path: ...

    def load_library(self, name: str, lib_path: Path | None = None) -> Any: ...


class PiperHookModule(Protocol):
    """Per-backend ``_piper_hook`` module surface passed into ``_piper_hook_shared``."""

    PACK_VERSION: str
    _CONFIG: dict[str, Any]
    _PATCH: Any
    _ACTIVATION: Any
    _BLOCKS: tuple[str, ...]

    def default_cache_dir(self, engine: str) -> Path: ...

    def source_signature(self, *paths: Path, version: str) -> str: ...

    def _cache_dir(self) -> Path: ...

    def count_original(self, record: dict[str, Any]) -> None: ...


class Cohere2HookModule(_DelegationHooks, Protocol):
    """Per-backend ``_cohere2_hook`` module surface passed into ``_cohere2_hook_shared``."""

    _AUTO: Any
    _PATCH: Any
    _ACTIVATION: Any
    _dropin: Any
    _cohere2: Any
