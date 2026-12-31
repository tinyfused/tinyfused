# SPDX-License-Identifier: MIT
"""Command line: ``python -m tinyfused status | doctor [--json] | run (-m module | script) [args...]``.

``run`` imports ``tinyfused.auto`` and then runs the program as ``python -m
module`` or ``python script`` would, so an unmodified program uses the
installed blocks. Setting ``TINYFUSED_AUTO=1`` does the same for every Python
process through the ``tinyfused-auto.pth`` hook.
"""

import argparse
import os
import runpy
import sys
from collections.abc import Sequence

from tinyfused_runtime import Status

from . import status


_HEADER = (
    "Block",
    "Version",
    "Original",
    "Tested",
    "Active",
    "Backend",
    "Reason",
    "Calls",
)


def _row(name: str, snapshot: Status) -> tuple[str, ...]:
    calls = ", ".join(
        f"{backend}={count}" for backend, count in sorted(snapshot.calls.items())
    )
    return (
        name,
        snapshot.version,
        snapshot.original_version or "-",
        "yes" if snapshot.tested else "no",
        "yes" if snapshot.active else "no",
        snapshot.backend or "-",
        snapshot.reason.value,
        calls or "-",
    )


_RUN_USAGE = "usage: python -m tinyfused run (-m module | script) [args ...]"


def _run(argv: Sequence[str]) -> int:
    """Import ``tinyfused.auto``, then run a module or script as its ``__main__``."""
    if list(argv) in (["-h"], ["--help"]):
        print(_RUN_USAGE)
        return 0
    if argv[:1] == ["-m"] and len(argv) >= 2:
        module, args = argv[1], list(argv[2:])
    elif argv and not argv[0].startswith("-"):
        module, args = None, list(argv[1:])
    else:
        print(_RUN_USAGE, file=sys.stderr)
        return 2

    import tinyfused.auto  # noqa: F401  (activates installed blocks)

    if module is not None:
        sys.argv = [module, *args]  # run_module replaces argv[0] with the file path
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    else:
        script = argv[0]
        sys.argv = [script, *args]
        sys.path[0] = os.path.dirname(os.path.abspath(script))
        runpy.run_path(script, run_name="__main__")
    return 0


def _status() -> int:
    snapshots = status()
    if not snapshots:
        print(
            "No separately installed tinyfused blocks. "
            "Run `python -m tinyfused doctor` to see the native suite."
        )
        return 0

    rows = [_HEADER, *(_row(name, snapshot) for name, snapshot in snapshots.items())]
    widths = [max(map(len, column)) for column in zip(*rows)]
    for row in rows:
        print(
            "  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip()
        )
    return 0


def _main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["run"]:
        # Parsed by hand: everything after the target belongs to the program.
        return _run(argv[1:])

    parser = argparse.ArgumentParser(
        prog="python -m tinyfused", description="Inspect and activate tinyfused blocks."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "status", help="show block versions, activation, and call counts"
    )
    doctor = commands.add_parser("doctor", help="diagnose this host for tinyfused")
    doctor.add_argument("--json", action="store_true", help="print the report as JSON")
    commands.add_parser(
        "run",
        help="import tinyfused.auto, then run a module or script",
        usage=_RUN_USAGE.removeprefix("usage: "),
    )
    arguments = parser.parse_args(argv)

    if arguments.command == "doctor":
        from .doctor import main as doctor_main

        return doctor_main(["--json"] if arguments.json else [])
    return _status()


if __name__ == "__main__":
    raise SystemExit(_main())
