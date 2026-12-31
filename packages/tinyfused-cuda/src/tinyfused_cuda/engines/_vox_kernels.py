# SPDX-License-Identifier: MIT
"""Stateless FP32 CUDA operations for offline VoxCPM2 AudioVAE decoding."""

from __future__ import annotations

import ctypes
import os
import sys
from functools import cache
from typing import Any

from tinyfused_runtime._vox_audio import LAYERS

from .._suite import load_library, shader_path

TF32 = (
    "TF32 is on; set torch.backends.cudnn.allow_tf32 = False and "
    "torch.backends.cuda.matmul.allow_tf32 = False"
)
_SNAKE, _DEPTH, _OVERLAP = range(3)


@cache
def library() -> Any:
    """Return the native launcher, or a string that says why it cannot load.

    The handle lives as long as the process: unloading its module could race
    work that is still queued on the caller's stream.
    """
    try:
        lib = load_library("voxcpm2")
        shader = shader_path("tf_voxcpm2_audio_cuda.cuh", "voxcpm2")
        create, launch = lib.tf_voxcpm2_audio_create, lib.tf_voxcpm2_audio_run
        create.argtypes = [ctypes.c_char_p, ctypes.c_int]
        create.restype = ctypes.c_void_p
        launch.argtypes = [
            ctypes.c_void_p,
            *[ctypes.c_int] * 4,
            *[ctypes.c_size_t] * 5,
        ]
        launch.restype = ctypes.c_int
        lib.tf_voxcpm2_last_error.restype = ctypes.c_char_p
        handle = create(os.fsencode(shader), 0)
        if not handle:
            raise RuntimeError(lib.tf_voxcpm2_last_error().decode())
    except (AttributeError, OSError, RuntimeError) as error:
        return f"kernels unavailable: {error}"

    def run(*args: int) -> None:
        if launch(handle, *args):
            raise RuntimeError(lib.tf_voxcpm2_last_error().decode())

    return run


def served() -> frozenset[str] | str:
    """Name the SDK layers these kernels reproduce now, or say why there are none.

    PyTorch's default lets cuDNN round convolution inputs to TF32. On a GPU with
    TF32, a last-bit difference in a native layer can change that rounding in the
    next SDK layer and grow beyond the accepted error. The SDK then keeps the whole
    decode. Older GPUs ignore the setting, but only the owners below were measured.
    """
    torch = sys.modules["torch"]
    if torch.cuda.is_current_stream_capturing():
        return "a CUDA graph is being captured"
    launcher = library()
    if isinstance(launcher, str):
        return launcher
    if torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32:
        tf32 = torch.cuda.get_device_capability(0) >= (8, 0)
        return TF32 if tf32 else LAYERS - {"CausalTransposeConv1d"}
    return LAYERS


def _launch(op: int, step: int, x: Any, weight: Any, bias: Any, shape: Any) -> Any:
    """Run one kernel into a new tensor of ``shape``.

    The inputs arrive as tensors, because these arguments keep them alive until the
    work is queued. WeightNorm replaces ``layer.weight`` on every forward, so another
    thread that shares the model can drop the weight this call is about to read.
    """
    torch = sys.modules["torch"]
    y = x.new_empty(shape)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    pointers = [0 if t is None else t.data_ptr() for t in (x, weight, bias, y)]
    # served() has already loaded the library for this decode.
    library()(op, *y.shape[1:], step, *pointers, stream)
    return y


def snake(layer: Any, x: Any) -> Any:
    return _launch(_SNAKE, 1, x.contiguous(), layer.alpha, None, x.shape)


def depth(layer: Any, x: Any) -> Any:
    step = layer.dilation[0]
    return _launch(_DEPTH, step, x.contiguous(), layer.weight, layer.bias, x.shape)


def transpose(layer: Any, x: Any) -> Any:
    # Each input frame contributes to two adjacent hops. Project the live
    # weight-normalized kernel once, then add overlap and trim the final hop.
    stride = layer.stride[0]
    rows = (x[0].T @ layer.weight.flatten(1)).contiguous()
    shape = (1, layer.bias.numel(), x.size(2) * stride)
    return _launch(_OVERLAP, stride, rows, None, layer.bias, shape)
