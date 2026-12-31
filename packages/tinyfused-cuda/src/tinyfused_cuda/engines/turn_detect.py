# SPDX-License-Identifier: MIT
"""Native end-of-utterance inference for a packed, fixed input shape."""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from typing import Any

from tinyfused_runtime._smart_turn import SmartTurnHook
from tinyfused_runtime.engines import turn_detect as _shared
from tinyfused_runtime.engines._ctypes_wrapper import del_close, enter_self, exit_close
from tinyfused_runtime.engines.turn_detect import (
    C_PREFIX,
    _Api,
    _Dispatch,
    _Source,
    _Step,
)

from .. import _dropin
from .._native import NativeCalls
from .._suite import cdll
from ..packers.turn_detect import (
    FORMAT,
    OPS,
    align,
    pack_turn_detect_weights,
    signature,
)
from ..tfw import validate_tfw


def _load(engine: str, path: str | os.PathLike[str] | None) -> _Api:
    return _shared.load_plan_api(
        engine, path, backend="cuda", pkg_file=__file__, loader=cdll
    )


def _dispatch(
    op: str,
    count: int,
    params: Sequence[int],
    refs: Iterable[tuple[int, bool]],
    dest: int,
) -> _Dispatch:
    return _shared.make_dispatch(OPS, op, count, params, refs, dest)


def _read_plan(
    path: str | os.PathLike[str], engine: str
) -> tuple[dict[str, Any], list[_Dispatch], int, int]:
    return _shared.read_plan(
        path,
        engine,
        validate_tfw=validate_tfw,
        packer_format=FORMAT,
        ops=OPS,
        signature=signature,
    )


class _Engine(NativeCalls):
    engine = "turn_detect"
    _lib: _Api
    _handle: Any
    _ops = OPS
    _align = staticmethod(align)
    _signature = staticmethod(signature)
    _format = FORMAT
    _validate_tfw = staticmethod(validate_tfw)

    def _open(
        self,
        path: str | os.PathLike[str] | None,
        steps: Sequence[_Dispatch],
        arena: int,
        input_count: int,
        output_count: int,
        offset: int,
        lib_path: str | os.PathLike[str] | None,
        device: int,
        precision: str,
    ) -> Any:
        if precision not in ("mixed", "f32"):
            raise ValueError("precision must be mixed or f32")
        self._lib = _load(self.engine, lib_path)
        self.output_count = output_count
        self.input_count = input_count
        if path is not None:
            validate_tfw(path)  # The file may have changed since the plan was read.
        args = (_Dispatch * len(steps))(*steps)
        handle = self._lib.tf_plan_create(
            os.fsencode(path) if path is not None else None,
            args,
            len(steps),
            arena,
            input_count * 4,
            output_count * 4,
            offset,
            device,
            int(precision == "mixed"),
        )
        if not handle:
            raise RuntimeError(self._lib.tf_plan_last_error().decode())
        return handle

    _forward = _shared.engine_forward
    close = _shared.engine_close
    __enter__ = enter_self
    __exit__ = exit_close
    __del__ = del_close


class Operation(_Engine):
    """Execute a single unweighted operator on a GPU with reusable scratch."""

    __init__ = _shared.operation_init
    __call__ = _shared.operation_call


class TurnDetector(_Engine):
    """Score one preprocessed audio window or one tokenized conversation."""

    __init__ = _shared.turn_detector_init
    smart_turn_active = _shared.smart_turn_active
    forward = _shared.turn_detector_forward
    forward_device = _shared.turn_detector_forward_device
    score_waveform = _shared.turn_detector_score_waveform
    __call__ = _shared.turn_detector_call


_smart_turn = SmartTurnHook(_dropin, pack_turn_detect_weights, TurnDetector)


def install() -> bool:
    """Attach the verified Pipecat v2 loader."""
    return _smart_turn.install()


def uninstall() -> None:
    _smart_turn.uninstall()


__all__ = [
    "C_PREFIX",
    "Operation",
    "TurnDetector",
    "_Api",
    "_Dispatch",
    "_Source",
    "_Step",
    "install",
    "uninstall",
]
