# SPDX-License-Identifier: MIT
"""Services shared by speech adapters. Each suite retains its own state."""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Any, Callable, NoReturn, Protocol


class SpeechBackend(Protocol):
    def _eligible(self, ids: tuple[str, ...], upstream: str, /) -> bool: ...
    def count_original(self, record: dict[str, Any], /) -> None: ...
    def warn_load_fallback(
        self, block: str, reason: Exception | str, detail: str = "", /
    ) -> str: ...
    def note_delegation(
        self,
        record: dict[str, Any],
        reason: str,
        /,
        *,
        warn: bool = True,
        engine: str | None = None,
    ) -> None: ...


class SpeechHooks(SpeechBackend, Protocol):
    """The suite owns activation and verification, never the other suite's handles."""

    def Activation(self) -> Any: ...
    def InPlacePatch(
        self, owner: Any, name: str, factory: Callable[..., Any], /, *, deferred: bool
    ) -> Any: ...
    def _optional_module(self, name: str, /) -> Any: ...
    def _target_export(self, module: Any, name: str, /) -> Any: ...
    def ordinary_owner(self, owner: Any, /) -> bool: ...
    def _route(
        self,
        original: Callable[..., Any],
        native: Callable[..., Any],
        ids: tuple[str, ...],
        upstream: str,
        activation: Any,
        /,
    ) -> Any: ...
    def _InstanceRoute(
        self, owner: Any, attribute: str, routed: Callable[..., Any], /
    ) -> Any: ...
    def commit_install(self, engine: str, /) -> AbstractContextManager[bool]: ...
    def publish_patches(
        self, owned: list[Any], planned: tuple[Any, ...], /
    ) -> None: ...
    def restore_patches(self, owned: list[Any], /) -> None: ...
    def run_accelerated(
        self, record: dict[str, Any], where: str, call: Callable[..., Any], /
    ) -> Any: ...
    def accelerator_failed(
        self, record: dict[str, Any], exc: BaseException, where: str, /
    ) -> NoReturn: ...
    def torch_module(self) -> Any: ...
