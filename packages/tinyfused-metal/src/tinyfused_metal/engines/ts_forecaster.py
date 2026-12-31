# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper for tinyfused bare-Metal ``ts_forecaster`` engine."""

from __future__ import annotations

import ctypes
import pathlib
import threading
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime._vision import PackedModel
from tinyfused_runtime.engines import ts_forecaster as _shared
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods, load_cached_lib

from tinyfused_metal import load_library, shader_path
from tinyfused_metal._native import NativeCalls
from tinyfused_metal.tfw import default_cache_dir, tfw_sidecar_path, validate_tfw

from .. import _dropin
from .._dropin import ModelPatches, as_array, load_options

_LIB_LOCK = threading.Lock()
_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_TsForecasterInfo = _shared.TsForecasterInfo


def _configure_lib(lib: ctypes.CDLL) -> None:
    _shared.bind_tsf_metal_lib(lib, _TsForecasterInfo)


def _load_lib(lib_path: pathlib.Path | None = None) -> ctypes.CDLL:
    return load_cached_lib(
        lib_path,
        engine="ts_forecaster",
        lib_name="libtf_ts_forecaster_metal.dylib",
        env_var="TINYFUSED_METAL_LIB_DIR",
        backend_label="Metal",
        pkg_file=__file__,
        loader=ctypes.CDLL,
        load_library=load_library,
        configure=_configure_lib,
        cache=_LIB_CACHE,
        lock=_LIB_LOCK,
    )


@attach_methods(
    _shared.make_tsf_metal_methods("tinyfused_metal.packers.ts_forecaster", default_cache_dir),
    destroy_fn="tf_tsf_destroy",
)
class BareMetalTsForecaster(NativeCalls):
    """Unified bare-Metal Apple Silicon engine for Chronos-Bolt and PatchTST."""

    pass_positions = 100  # what a pass costs besides its rows, in positions of one row

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        layers_per_commit: int = 0,
        lib_path: str | pathlib.Path | None = None,
    ) -> None:
        self.tfw_path = pathlib.Path(tfw_path)
        self.layers_per_commit = int(layers_per_commit)
        self._handle: int | None = None
        self._lib = _load_lib(pathlib.Path(lib_path) if lib_path is not None else None)
        validate_tfw(self.tfw_path)
        _shared.init_tsf_metal_info(self, tfw_sidecar_path(self.tfw_path))
        msl_file = str(shader_path("tf_ts_forecaster.metal", "ts_forecaster")).encode("utf-8")
        self._handle = self._lib.tf_tsf_create(msl_file, str(self.tfw_path).encode("utf-8"))
        _shared.finish_tsf_metal_info(self)


_patches = ModelPatches("ts_forecaster")
_BOLT_ARGUMENTS = _shared.BOLT_ARGUMENTS
_bolt_request = _shared.bolt_request
_bolt_settings = _shared.bolt_settings
_bolt_forecast = _shared.bolt_forecast


def _bolt_rows(series: list[Any], limit: int) -> list[np.ndarray] | None:
    return _shared.bolt_rows(series, limit, as_array)


def _bolt_values(torch: Any, inputs: Any, native: BareMetalTsForecaster) -> Any:
    return _shared.bolt_values(torch, inputs, as_array, native.context_length, ragged_rows=True)


def _bolt_predict(model: Any, native: BareMetalTsForecaster, record: dict[str, Any]) -> Any:
    return _shared.make_bolt_predict(
        _dropin, model, native, record, ragged_rows=True, packed_model_cls=PackedModel
    )


def _forecaster_setup(family: str, cache_dir: str | pathlib.Path | None) -> Any:
    return _shared.make_forecaster_setup(
        _dropin,
        BareMetalTsForecaster,
        family,
        cache_dir,
        mask_arg="mask",
        ragged_rows=True,
        load_options_fn=lambda *a, **kw: load_options(*a, **kw),
        packed_model_fn=lambda: PackedModel,
    )


def install(*, cache_dir: str | pathlib.Path | None = None) -> bool:
    """Accelerate Chronos-Bolt and PatchTST forecasts."""
    return _shared.install_ts_forecaster(_patches, _forecaster_setup, cache_dir=cache_dir)


def uninstall() -> None:
    """Restore upstream time-series loaders and models."""
    _patches.uninstall()
