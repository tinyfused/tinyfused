# SPDX-License-Identifier: MIT
"""RF-DETR backbone layer scale and residual addition for FP32 CUDA graphs."""

from functools import cache
from importlib import import_module
from typing import Any


@cache
def _kernel() -> Any:
    triton = import_module("triton")
    tl = import_module("triton.language")

    def add(residual, x, scale, out):
        # type: (Any, Any, Any, Any) -> None
        # One warp per row, three aligned groups of four floats per lane.
        row = tl.program_id(0) * 384
        for group in tl.static_range(3):
            col = group * 128 + tl.arange(0, 128)
            i = row + col
            product = tl.load(x + i) * tl.load(scale + col)
            tl.store(out + i, product + tl.load(residual + i))

    return triton.jit(add)


def add_scaled(residual: Any, x: Any, scale: Any) -> Any:
    """Return x * scale + residual with PyTorch's two FP32 roundings."""
    torch = import_module("torch")
    if x.shape not in ((4, 145, 384), (1, 580, 384)) or residual.shape != x.shape:
        raise ValueError("expected matching RF-DETR backbone tensors")
    if scale.shape != (384,):
        raise ValueError("expected one scale per backbone channel")
    for tensor in (x, residual, scale):
        if not tensor.is_cuda or tensor.device != x.device:
            raise ValueError("expected tensors on the same CUDA device")
        if tensor.dtype != torch.float32 or not tensor.is_contiguous():
            raise ValueError("expected contiguous FP32 tensors")

    with torch.cuda.device(x.device):
        out = torch.empty_like(x)
        _kernel()[(580,)](residual, x, scale, out, num_warps=1, enable_fp_fusion=False)
    return out
