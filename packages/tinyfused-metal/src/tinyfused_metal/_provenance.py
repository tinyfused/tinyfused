# SPDX-License-Identifier: MIT
"""Detect a dev-checkout native library older than the sources compiled into it.

This module is byte-identical in ``tinyfused-metal`` and ``tinyfused-cuda``;
both test suites assert it. In a repository checkout the libraries under
``_libs/`` are untracked build outputs, so editing ``native/`` without
rebuilding would silently load the old binary. Staleness is decided the way
``make`` decides it: a library is stale when a source it is built from has a
newer modification time. An installed wheel has no ``native/`` tree and is
never checked.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from pathlib import Path

# Compiled into each library. Shaders (.metal, .cuh) are compiled at run time
# from the source tree, so editing one never makes a library stale.
COMPILED_SUFFIXES = frozenset({".h", ".hpp", ".c", ".cc", ".cpp", ".mm"})


def engine_sources(native: Path, backend: str, engine: str) -> list[Path]:
    """Return the compiled sources of one engine library: common, core, engine."""
    roots = (
        native / "common",
        native / f"tf_{backend}_core",
        native / backend / "engines" / engine,
    )
    return sorted(
        path
        for root in roots
        if root.is_dir()
        for path in root.rglob("*")
        if path.suffix in COMPILED_SUFFIXES
    )


def newer_sources(lib: Path, sources: Iterable[Path]) -> list[Path]:
    """Return the sources modified after ``lib`` was built."""
    built = lib.stat().st_mtime
    return [path for path in sources if path.stat().st_mtime > built]


def warn_if_stale(lib: Path, native: Path | None, backend: str, engine: str) -> None:
    """Warn when a checkout library predates one of its compiled sources."""
    if native is None:
        return
    stale = newer_sources(lib, engine_sources(native, backend, engine))
    if stale:
        warnings.warn(
            f"{lib.name} is older than {len(stale)} native source file(s), "
            f"e.g. {stale[0]}; rebuild with "
            f"`bash native/{backend}/build_all.sh --only {engine}`",
            RuntimeWarning,
            stacklevel=3,
        )
