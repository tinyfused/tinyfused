# SPDX-License-Identifier: MIT
"""Diagnose this host for tinyfused: ``tinyfused.doctor()`` and ``python -m tinyfused.doctor``.

The report covers the platform, the native suite and its GPU, installed
original libraries and tinyfused packages, the quant mode, and every target
with its status (``active``, ``standalone``, ``experimental``, ``unsupported``
or ``skipped``) and an exact reason. Collecting it never imports an original
library and never patches; a bad setting is reported, not raised.

This module is itself callable, so ``tinyfused.doctor()`` works whether or not
``tinyfused.doctor`` was imported as a submodule first.

Examples
--------
>>> import tinyfused
>>> report = tinyfused.doctor()
>>> report["quant"]["mode"] in {"auto", "fp16", "q8", "bf12", "q4"}
True
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from types import ModuleType
from typing import Any

from tinyfused_runtime._doctor import build_report, collect, render_text

from . import _suites
from ._blocks import _entry_points


def _blocks() -> list[dict[str, Any]]:
    try:
        entries = _entry_points()
    except Exception as error:
        return [{"id": "entry points", "snapshot": None, "error": type(error).__name__}]
    found: list[dict[str, Any]] = []
    for entry in entries:
        try:
            snapshot = entry.load().status()
            fields = {
                "version": snapshot.version,
                "original_version": snapshot.original_version,
                "tested": snapshot.tested,
                "active": snapshot.active,
                "reason": str(snapshot.reason),
            }
            found.append({"id": entry.name, "snapshot": fields, "error": None})
        except Exception as error:
            found.append(
                {"id": entry.name, "snapshot": None, "error": type(error).__name__}
            )
    return found


def doctor(environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Return the diagnostics report for this host as a JSON-ready dict.

    Parameters
    ----------
    environ : Mapping[str, str] or None, optional
        Environment to read; None reads ``os.environ``.

    Returns
    -------
    dict[str, Any]
        Keys ``schema``, ``platform``, ``backend``, ``upstream``,
        ``packages``, ``quant``, ``activation``, ``targets`` and ``errors``.
    """
    facts = collect(
        host=_suites._host(),
        suite=_suites._suite_for_host(),
        blocks=_blocks(),
        environ=environ,
    )
    return build_report(facts)


def main(argv: Sequence[str] | None = None) -> int:
    """Print the report as text, or as JSON with ``--json``; exit 0.

    Parameters
    ----------
    argv : Sequence[str] or None, optional
        Command-line arguments; None reads ``sys.argv``.

    Returns
    -------
    int
        Exit status 0.
    """
    parser = argparse.ArgumentParser(
        prog="python -m tinyfused.doctor",
        description="Diagnose this host for tinyfused.",
    )
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    arguments = parser.parse_args(argv)
    report = doctor()
    if arguments.json:
        print(json.dumps(report, indent=2))
    else:
        sys.stdout.write(render_text(report))
    return 0


class _CallableModule(ModuleType):
    def __call__(self, environ: Mapping[str, str] | None = None) -> dict[str, Any]:
        return doctor(environ)


sys.modules[__name__].__class__ = _CallableModule

if __name__ == "__main__":
    raise SystemExit(main())
