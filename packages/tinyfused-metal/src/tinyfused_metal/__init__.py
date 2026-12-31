# SPDX-License-Identifier: MIT
"""Unified bare-Metal Apple Silicon inference suite (zero PyTorch/MLX/ONNX Runtime)."""

from __future__ import annotations

from tinyfused_runtime._suite_init import (
    COMMON_EXPORTS as _EXPORTS,
    COMMON_PUBLIC,
    ENGINES as ENGINES,
    lazy_getattr,
)

# Each symbol loads its implementation module on first access so importing
# tinyfused_metal imports zero ctypes, dataclasses, or numpy at top level.
TYPE_CHECKING = False
if TYPE_CHECKING:
    from tinyfused_metal._dropin import CATEGORIES, Hook
    from tinyfused_metal._suite import (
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

__version__: str
__all__ = list(COMMON_PUBLIC)


def __getattr__(name: str) -> object:
    return lazy_getattr(__name__, globals(), _EXPORTS, name)


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
