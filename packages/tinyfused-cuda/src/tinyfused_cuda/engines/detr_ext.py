# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper for Bare-CUDA DETR Family Engine (RT-DETR v2, Table Transformer, Grounding DINO)."""

from __future__ import annotations

import ctypes
import pathlib
from typing import Any

from tinyfused_runtime.engines._ctypes_wrapper import attach_methods, load_bound_lib
from tinyfused_runtime.engines.detr_ext import (
    DETR_EXT_METHODS,
    DetrTensor as _Tensor,
    DetrTensors as _Tensors,
    bind_detr_ext_lib,
    check_detr_ext_create,
    init_detr_ext_meta,
)

from tinyfused_cuda import load_library
from tinyfused_cuda._native import NativeCalls, native_call
from tinyfused_cuda.tfw import validate_tfw

# The handles themselves: the id of a freed handle can come back on a new one.
_BOUND_LIBS: set[ctypes.CDLL] = set()


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    return load_bound_lib(
        load_library, _BOUND_LIBS, "detr_ext", lambda lib: bind_detr_ext_lib(lib, cuda=True), lib_path
    )


@attach_methods(DETR_EXT_METHODS, destroy_fn="tf_detr_ext_destroy", context_manager=False)
class BareCudaDetrExt(NativeCalls):
    """Unified Bare-CUDA RT-DETR v2 / Table Transformer / Grounding DINO decoder engine."""

    def __init__(
        self, tfw_path: str | pathlib.Path, lib_path: str | pathlib.Path | None = None
    ) -> None:
        path = init_detr_ext_meta(self, tfw_path)
        self._lib = _load_lib(lib_path)
        validate_tfw(path)
        self._handle = check_detr_ext_create(
            self._lib, self._lib.tf_detr_ext_create(None, str(path).encode())
        )

    @native_call
    def decode_device(
        self,
        queries: Any,
        memory: Any,
        ref_pts: Any = None,
        text_feat: Any = None,
        level_shapes: list[tuple[int, int]] | None = None,
    ) -> tuple[Any, Any]:
        """:meth:`decode` for CUDA tensors, in FP16 or FP32 each, without a copy to the host."""
        import torch  # type: ignore[import-not-found]

        def ready(name: str, t: Any) -> Any:
            if t is None:
                return None
            if (
                not isinstance(t, torch.Tensor)
                or not t.is_cuda
                or t.dtype not in (torch.float16, torch.float32)
            ):
                raise ValueError(f"{name} must be a CUDA tensor in float16 or float32")
            return t.contiguous()

        q, m, rp, tx = (
            ready(n, t)
            for n, t in (
                ("queries", queries),
                ("memory", memory),
                ("ref_pts", ref_pts),
                ("text_feat", text_feat),
            )
        )
        if q is None or m is None:
            raise ValueError("queries and memory are required")
        B, Q, S_mem, S_txt, hw = self._check_shapes(q, m, rp, tx, level_shapes)
        cls = torch.empty((B, Q, self.num_classes), dtype=q.dtype, device=q.device)
        box = torch.empty((B, Q, 4), dtype=q.dtype, device=q.device)
        tensors = _Tensors(
            *(
                _Tensor(0, 0)
                if t is None
                else _Tensor(t.data_ptr(), int(t.dtype == torch.float16))
                for t in (q, m, rp, tx, cls, box)
            )
        )
        rc = self._lib.tf_detr_ext_forward_ptr(
            self._handle,
            ctypes.byref(tensors),
            B,
            Q,
            S_mem,
            S_txt,
            hw.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(torch.cuda.current_stream(q.device).cuda_stream),
        )
        if rc != 0:
            err = self._lib.tf_detr_ext_last_error()
            raise RuntimeError(
                f"tf_detr_ext_forward_ptr failed: {err.decode() if err else rc}"
            )
        return cls, box
