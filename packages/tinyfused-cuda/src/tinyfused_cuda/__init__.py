# SPDX-License-Identifier: MIT
"""Unified Bare-CUDA NVIDIA GPU inference suite (zero PyTorch/ONNX Runtime/TensorRT)."""

from __future__ import annotations

from tinyfused_runtime._suite_init import (
    COMMON_EXPORTS,
    COMMON_PUBLIC,
    ENGINES as ENGINES,
    lazy_getattr,
)

# Each symbol loads its implementation module on first access so importing
# tinyfused_cuda imports zero ctypes, dataclasses, or numpy at top level.
TYPE_CHECKING = False
if TYPE_CHECKING:
    from tinyfused_cuda._dropin import CATEGORIES, Hook
    from tinyfused_cuda._suite import (
        ENGINE_SPECS,
        EngineSpec,
        available_engines,
        device_info,
        install,
        library_path,
        load_library,
        shader_path,
        status,
        uninstall,
    )
    from tinyfused_cuda.throughput import (
        CudaEnginePool,
        TokenBudgetBatch,
        encode_text_throughput,
        encode_vision_rgb_u8_pool,
        pack_token_budget,
    )

__version__: str

_CUDA_EXPORTS: dict[str, str] = {
    "CudaEnginePool": ".throughput",
    "TokenBudgetBatch": ".throughput",
    "encode_text_throughput": ".throughput",
    "encode_vision_rgb_u8_pool": ".throughput",
    "pack_token_budget": ".throughput",
}
_EXPORTS: dict[str, str] = {**COMMON_EXPORTS, **_CUDA_EXPORTS}
__all__ = sorted((*COMMON_PUBLIC, *_CUDA_EXPORTS))


def __getattr__(name: str) -> object:
    return lazy_getattr(__name__, globals(), _EXPORTS, name)


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
