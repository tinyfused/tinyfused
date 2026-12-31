# SPDX-License-Identifier: MIT
"""Run VGGT's rotary embedding in one kernel and leave the rest of the model alone.

The kernel repeats the FP32 arithmetic of the original bit for bit, for any weights and
any number and size of pictures. The original normalizes queries and keys in FP32 also
under autocast, so the call of the project's README reaches it.
"""

from __future__ import annotations

import sys
from contextvars import ContextVar
from functools import wraps
from importlib.util import find_spec
from pathlib import Path
from typing import Any, NamedTuple

from ._generation_methods import bind_class_method, sdk_method
from ._torch_state import no_gradients, supports_device

_MODULE = "vggt.models.vggt"
# facebookresearch/vggt a288dd0f14786c93483e45524328726ab7b1b4ce
_ROPE = "vggt.layers.rope"
_ROPE_SOURCE = "c56b073724f4d56cc531e381835a2c3dc348f192aefd9e855e3e59ab3c7d6641"
_HEADS, _WIDTH = 16, 64
# The kernels count the values of a tensor with 32 bits.
_VALUES = 2**31
_CHANGED = "the rotary embedding was changed"


def _target(torch: Any, backend: str) -> str | None:
    if backend == "cuda":
        return "cuda" if torch.cuda.is_available() and find_spec("triton") else None
    if torch.backends.mps.is_available() and callable(
        getattr(torch.mps, "compile_shader", None)
    ):
        return "mps"
    return None


def _sdk_callable(cls: type, name: str) -> bool:
    return callable(getattr(cls, name, None)) and sdk_method(cls, name)


def _unchanged(rope: Any) -> bool:
    return _sdk_callable(type(rope), "forward") and all(
        name not in vars(rope) and _sdk_callable(type(rope), name)
        for name in (
            "_compute_frequency_components",
            "_apply_1d_rope",
            "_rotate_features",
        )
    )


def _buffer(torch: Any, x: Any, device: Any) -> bool:
    return (
        type(x) is torch.Tensor
        and x.device == device
        and x.dtype == torch.float32
        and x.layout == torch.strided
        and not x.is_neg()
        and not x.is_nested
    )


def _valid_positions(torch: Any, pos: Any, x: Any) -> bool:
    return bool(
        type(pos) is torch.Tensor
        and pos.shape == (x.shape[0], x.shape[2], 2)
        and pos.device == x.device
        and pos.dtype == torch.int64
        and pos.is_contiguous()
    )


def _pair(torch: Any, x: Any, pos: Any, target: str) -> bool:
    """Accept queries or keys of [pictures, heads, tokens, width] and their positions."""
    return (
        type(x) is torch.Tensor
        and supports_device(x.device, target)
        and _buffer(torch, x, x.device)
        and x.ndim == 4
        and x.shape[1::2] == (_HEADS, _WIDTH)
        and 0 < x.numel() < _VALUES
        and _valid_positions(torch, pos, x)
    )


def _writes(tensor: Any) -> int | None:
    # PyTorch does not count the writes to tensors made in inference mode.
    return None if tensor.is_inference() else tensor._version


class _Seen(NamedTuple):
    """A tensor and the number of writes to it. Holding it keeps its address taken."""

    tensor: Any
    writes: int | None

    def unchanged(self, other: Any) -> bool:
        return (
            self.writes is not None
            and self.writes == _writes(other)
            and self.tensor.data_ptr() == other.data_ptr()
        )


def _seen(tensor: Any) -> _Seen:
    return _Seen(tensor, _writes(tensor))


class _Tables(NamedTuple):
    """Sines and cosines gathered by position, and all that they were gathered from."""

    positions: _Seen
    length: int
    frequencies: tuple[_Seen, _Seen]
    gathered: tuple[Any, Any]


def _valid_frequencies(
    torch: Any, device: Any, length: int, freqs: tuple[Any, Any]
) -> bool:
    return all(
        _buffer(torch, t, device) and t.shape == (length, _WIDTH // 2) for t in freqs
    )


def _frequencies_unchanged(
    known: _Tables | None, freqs: tuple[Any, Any]
) -> bool:
    return known is not None and all(
        seen.unchanged(t) for seen, t in zip(known.frequencies, freqs, strict=True)
    )


class _Pass:
    """Hold the tables of one pass of the aggregator, and what became of its rotations.

    All 48 layers rotate by the same positions. Asking for the largest one waits for the
    device, and the original does it for each of the 96 rotations.
    """

    def __init__(self) -> None:
        self.tables: dict[Any, _Tables] = {}
        self.rotated = False
        self.refusal = ""

    def gather(self, torch: Any, rope: Any, x: Any, pos: Any) -> tuple[Any, Any] | None:
        if self.refusal:
            return None
        known = self.tables.get(pos.shape)
        if known is not None and not known.positions.unchanged(pos):
            known = None
        length = known.length if known else int(pos.max()) + 1
        # The original keeps these in a dictionary that anybody can change.
        freqs = rope._compute_frequency_components(
            _WIDTH // 2, length, x.device, x.dtype
        )
        if not _valid_frequencies(torch, x.device, length, freqs):
            self.refusal = "the table of frequencies has an unusual form"
            return None
        if _frequencies_unchanged(known, freqs):
            return known.gathered
        gathered = tuple(
            torch.nn.functional.embedding(pos, t).flatten(2).contiguous() for t in freqs
        )
        self.tables[pos.shape] = _Tables(
            _seen(pos), length, (_seen(freqs[0]), _seen(freqs[1])), gathered
        )
        return gathered


def _refusal(torch: Any, rope: Any, x: Any, pos: Any, target: str) -> str:
    """Say why the original must rotate this tensor, or return an empty string."""
    if torch.compiler.is_compiling() or not no_gradients():
        return "the call needs gradients, tracing or compilation"
    if not _pair(torch, x, pos, target):
        return f"queries and keys are not FP32 of {_HEADS} x {_WIDTH} on {target}:0"
    return "" if _unchanged(rope) else _CHANGED


def _routes(
    hooks: Any, kernel: Any, record: Any, model: Any, target: str
) -> dict[str, Any]:
    torch = hooks.torch_module()
    aggregator, rope = model.aggregator, model.aggregator.rope
    active: ContextVar[_Pass | None] = ContextVar("vggt_pass", default=None)

    @wraps(aggregator.forward)
    def forward(*args: Any, **kwargs: Any) -> Any:
        run = _Pass()
        token = active.set(run)
        try:
            result = bind_class_method(aggregator, "forward")(*args, **kwargs)
        finally:
            active.reset(token)
        if run.rotated and not run.refusal:
            hooks.count_accelerated(record)
        else:
            hooks.note_delegation(record, run.refusal or _CHANGED)
        return result

    @wraps(rope.forward)
    def rotation(tokens: Any, positions: Any) -> Any:
        run = active.get() or _Pass()
        run.refusal = _refusal(torch, rope, tokens, positions, target) or run.refusal
        gathered = run.gather(torch, rope, tokens, positions)
        if gathered is None:
            return bind_class_method(rope, "forward")(tokens, positions)
        run.rotated = True
        try:
            return kernel.rotate(tokens, *gathered)
        except torch.cuda.OutOfMemoryError:
            raise  # Programs catch it and try again with fewer pictures.
        except Exception as exc:
            hooks.accelerator_failed(record, exc, "VGGT RoPE")
            raise

    return {"aggregator.forward": forward, "aggregator.rope.forward": rotation}


def _attach(hooks: Any, kernel: Any, model: Any, record: Any) -> Any:
    target = _target(hooks.torch_module(), hooks._BACKEND)
    source = Path(sys.modules[_ROPE].__file__ or "")
    if not target or hooks.content_digest(source) != _ROPE_SOURCE:
        raise ValueError("unqualified VGGT device or source")
    if "forward" in vars(model.aggregator) or "forward" in vars(model.aggregator.rope):
        raise ValueError("VGGT instance forward already replaced")
    record.update(rope_precision="fp32", variant="vggt_rope")
    return kernel, _routes(hooks, kernel, record, model, target)


def install(hooks: Any, patches: Any, kernel: Any) -> bool:
    """Attach to each model when it is built, whatever loads its weights afterwards."""

    def factory(original: Any) -> Any:
        @wraps(original)
        def construct(self: Any, *args: Any, **kwargs: Any) -> None:
            original(self, *args, **kwargs)
            if type(self) is vars(sys.modules[_MODULE])["VGGT"]:
                patches.load(self, lambda record: _attach(hooks, kernel, self, record))

        return construct

    return bool(patches.install((_MODULE, "VGGT", "__init__", factory)))
