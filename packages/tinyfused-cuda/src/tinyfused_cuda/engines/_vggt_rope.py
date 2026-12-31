# SPDX-License-Identifier: MIT
"""FP32 VGGT rotary embedding on the current CUDA stream."""

from functools import cache
from importlib import import_module
from typing import Any


@cache
def _kernel() -> Any:
    triton = import_module("triton")
    tl = import_module("triton.language")

    def vggt_rotate(x, c, s, out, width):
        # type: (Any, Any, Any, Any, Any) -> None
        i = tl.program_id(0) * 256 + tl.arange(0, 256)
        t = i // (16 * width) * width + i % width
        other = tl.load(x + (i ^ 16))
        rotated = tl.where((i & 16) == 0, -other, other)
        tl.store(out + i, tl.load(x + i) * tl.load(c + t) + rotated * tl.load(s + t))

    return triton.jit(vggt_rotate)


def rotate(tokens: Any, cos: Any, sin: Any) -> Any:
    """Rotate two 32-channel axes without contracting PyTorch's FP32 operations."""
    x = tokens.contiguous()
    out = x.new_empty(x.shape)
    _kernel()[(x.numel() // 256,)](
        x, cos, sin, out, x.shape[2] * 64, enable_fp_fusion=False
    )
    return out
