# SPDX-License-Identifier: MIT
"""Reproduce the three KModel 0.9.4 excitation draws after duration prediction."""

from __future__ import annotations

import ctypes as C
from typing import Any, Callable

Draw = C.CFUNCTYPE(C.c_int, C.c_int, C.POINTER(C.c_void_p), C.POINTER(C.c_void_p))


def draw_cuda(samples: int) -> tuple[Any, Any]:
    import torch

    # Kokoro's CUDA engine owns device zero. SineGen draws into transposed
    # storage. Changing its strides changes which sample gets each value.
    device = "cuda:0"
    if torch.get_default_dtype() != torch.float32:
        raise ValueError("Kokoro excitation requires default float32")
    phase = torch.rand(1, 9, device=device)
    phase[:, 0] = 0
    template = torch.empty((1, 9, samples), device=device).transpose(1, 2)
    noise = torch.randn_like(template).contiguous()
    # SourceModuleHnNSF also draws a discarded unvoiced channel.
    torch.randn_like(torch.empty((1, samples, 1), device=device))
    # The native stream copies both tensors into its own stable graph inputs.
    torch.cuda.current_stream(device).synchronize()
    return phase, noise


class Excitation:
    """Own CUDA tensors until the synchronous native call has returned."""

    def __init__(self, draw: Callable[[int], tuple[Any, Any]], limit: int):
        self._draw = draw
        self._limit = limit
        self._samples = 0
        self._storage: tuple[Any, Any] | None = None
        self._failure: BaseException | None = None

    def callback(self) -> Any:
        return Draw(self._supply)

    def _supply(self, samples: int, phase: Any, noise: Any) -> int:
        try:
            if self._storage is not None or self._failure is not None:
                raise RuntimeError("duplicate Kokoro draw")
            if not 0 < samples <= self._limit:
                raise ValueError("invalid Kokoro draw length")
            self._storage = self._draw(samples)
            phase[0], noise[0] = (tensor.data_ptr() for tensor in self._storage)
            self._samples = samples
            return samples * 9
        except BaseException as exc:
            # ctypes cannot propagate exceptions across the C stack.
            self._failure = exc
            return -1

    def check(self, samples: int) -> None:
        if self._failure is not None:
            raise self._failure
        if samples >= 0 and (not samples or self._samples != samples):
            raise RuntimeError("Kokoro draw length differs from audio length")
