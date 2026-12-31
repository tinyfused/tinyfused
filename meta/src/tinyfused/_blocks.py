# SPDX-License-Identifier: MIT
"""The entry-point contract shared by status and automatic activation."""

from __future__ import annotations

from importlib import metadata
from operator import attrgetter
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from tinyfused_runtime import PatchResult, Status


class _Block(Protocol):
    original_import: str

    def patch(self) -> PatchResult: ...

    def status(self) -> Status: ...


def _entry_points() -> list[metadata.EntryPoint]:
    entries = sorted(
        metadata.entry_points(group="tinyfused.blocks"), key=attrgetter("name")
    )
    seen: set[str] = set()
    for entry in entries:
        if entry.name in seen:
            raise ValueError(f"Multiple tinyfused blocks register {entry.name!r}")
        seen.add(entry.name)
    return entries
