# SPDX-License-Identifier: MIT
"""Zero-PyTorch Bare-CUDA runner for ``ts_forecaster`` (Chronos-Bolt & PatchTST)."""

from __future__ import annotations

import ctypes
import pathlib
import threading
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from numpy.typing import NDArray  # type: ignore[import-not-found]
from tinyfused_runtime._vision import PackedModel
from tinyfused_runtime.engines import ts_forecaster as _shared
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods

from tinyfused_cuda._native import NativeCalls
from tinyfused_cuda.tfw import default_cache_dir, validate_tfw

from .. import _dropin
from .._dropin import ModelPatches, as_array, load_options
from .._suite import load_library, require_capability

__all__ = [
    "BareCudaTSForecaster",
    "resolve_library_path",
    "resolve_shader_path",
]

_LIB_LOCK = threading.Lock()
_LIB_CACHE: dict[pathlib.Path, ctypes.CDLL] = {}


def resolve_library_path(lib_path: str | pathlib.Path | None = None) -> pathlib.Path:
    """Locate ``libtf_ts_forecaster_cuda.so`` from explicit path, env, wheel, or repo."""
    return _shared.resolve_cuda_library_path(lib_path, origin_file=__file__)


def resolve_shader_path(shader_path: str | pathlib.Path | None = None) -> pathlib.Path | None:
    """Locate ``tf_ts_forecaster_cuda.cuh`` if available on disk."""
    return _shared.resolve_cuda_shader_path(shader_path, origin_file=__file__)


def _bind_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    return _shared.bind_tsf_cuda_lib(lib)


def _load_lib(lib_path: str | pathlib.Path | None = None) -> ctypes.CDLL:
    resolved = resolve_library_path(lib_path).resolve()
    with _LIB_LOCK:
        if resolved not in _LIB_CACHE:
            _LIB_CACHE[resolved] = _bind_lib(load_library("ts_forecaster", resolved))
        return _LIB_CACHE[resolved]


@attach_methods(
    _shared.make_tsf_cuda_methods("tinyfused_cuda.packers.ts_forecaster", default_cache_dir),
    destroy_fn="tf_tsf_destroy",
)
class BareCudaTSForecaster(NativeCalls):
    """Zero-PyTorch Bare-CUDA time-series forecaster (Chronos-Bolt & PatchTST)."""

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        *,
        use_cuda_graph: bool = True,
        device_id: int = 0,
        lib_path: str | pathlib.Path | None = None,
        shader_path: str | pathlib.Path | None = None,
    ) -> None:
        self.tfw_path = pathlib.Path(tfw_path)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.device_id = int(device_id)
        self._handle: Any = None
        self._meta: dict[str, Any] = validate_tfw(self.tfw_path)
        self.config: dict[str, Any] = dict(self._meta.get("config", {}))
        self.model_id: str = str(self._meta.get("model_id", ""))
        self.quantiles: list[float] = [float(q) for q in self.config.get("quantiles", [])]
        self._lib = _load_lib(lib_path)
        resolved_shader = resolve_shader_path(shader_path)
        cuh_bytes = str(resolved_shader).encode("utf-8") if resolved_shader else None
        self._handle = self._lib.tf_tsf_create(
            cuh_bytes, str(self.tfw_path).encode("utf-8"), self.device_id
        )
        _shared.init_tsf_cuda_info(self)


_patches = ModelPatches("ts_forecaster")
_BOLT_ARGUMENTS = _shared.BOLT_ARGUMENTS
_bolt_request = _shared.bolt_request
_bolt_settings = _shared.bolt_settings


def _bolt_padded(series: list[Any], limit: int) -> NDArray[np.float32] | None:
    return _shared.bolt_padded(series, limit, as_array)


def _bolt_values(torch: Any, inputs: Any, native: BareCudaTSForecaster) -> Any:
    return _shared.bolt_values(torch, inputs, as_array, native.context_length)


def _bolt_predict(model: Any, native: BareCudaTSForecaster, record: dict[str, Any]) -> Any:
    return _shared.make_bolt_predict(
        _dropin, model, native, record, pad_ragged=True, packed_model_cls=PackedModel
    )


def _forecaster_setup(family: str, cache_dir: str | pathlib.Path | None) -> Any:
    return _shared.make_forecaster_setup(
        _dropin,
        BareCudaTSForecaster,
        family,
        cache_dir,
        mask_arg="observed_mask",
        pad_ragged=True,
        require_cap=require_capability,
        load_options_fn=lambda *a, **kw: load_options(*a, **kw),
        packed_model_fn=lambda: PackedModel,
    )


def install(*, cache_dir: str | pathlib.Path | None = None) -> bool:
    """Accelerate Chronos-Bolt and PatchTST forecasts."""
    return _shared.install_ts_forecaster(_patches, _forecaster_setup, cache_dir=cache_dir)


def uninstall() -> None:
    """Restore upstream time-series loaders and models."""
    _patches.uninstall()
