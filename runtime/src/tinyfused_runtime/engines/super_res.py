# SPDX-License-Identifier: MIT
"""Shared RGB super-resolution (SPAN and RRDBNet) engine and drop-in logic."""

from __future__ import annotations

import ctypes as C
import os
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime._spandrel import LiveNetwork, plain_rrdb

from ._ctypes_wrapper import (
    CTypesABI,
    load_bundled_lib,
    make_raise_native,
    native_call,
)

_ABI = CTypesABI(
    "tf_super_res",
    {
        "create": (("s", "s", "i"), "v"),
        "destroy": (("v",), None),
        "last_error": ((), "s"),
        "upscale": (("v", "v", "i", "i", "i", "i", "v"), "i"),
    },
)
_ABI_PLAN = CTypesABI(
    "tf_super_res",
    _ABI.required,
    {"upscale_plan": (("v", "v", "i", "i", "i", "i", "v", "i*"), "i")},
)


def load_super_res_lib(
    lib_path: str | Path | None,
    *,
    lib_name: str,
    env_var: str,
    pkg_file: str | os.PathLike[str],
    loader: Callable[[str], C.CDLL],
    bind_plan: bool = False,
) -> C.CDLL:
    return load_bundled_lib(
        lib_name, env_var, pkg_file, loader, _ABI_PLAN if bind_plan else _ABI, lib_path
    )


def parse_super_res_meta(meta: dict[str, Any], packer_format: str) -> tuple[str, int]:
    if meta.get("format") != packer_format:
        raise ValueError("Expected tfw_super_res weights")
    if meta.get("arch") not in ("span", "rrdbnet"):
        raise ValueError("Expected SPAN or RRDBNet weight architecture")
    scale = meta.get("scale")
    if type(scale) is not int or scale not in (2, 4):
        raise ValueError("Expected 2x or 4x super_res weights")
    return meta["arch"], scale


_raise_native = make_raise_native(
    "tf_super_res_last_error", "super_res GPU call failed"
)


@native_call
def _execute(
    self: Any,
    rgb: np.ndarray,
    output: np.ndarray,
    dtype: int,
    paced: bool,
    *,
    sr80: bool = False,
) -> bool:
    args = (
        self._handle,
        rgb.ctypes.data,
        *rgb.shape[:2],
        dtype,
        int(bool(paced)),
        output.ctypes.data,
    )
    used = C.c_int()
    if sr80 and hasattr(self._lib, "tf_super_res_upscale_plan"):
        status = self._lib.tf_super_res_upscale_plan(*args, C.byref(used))
    else:
        status = self._lib.tf_super_res_upscale(*args)
    if status:
        self._raise_native()
    return bool(used.value)


def _check_rgb_dtype_and_range(rgb: np.ndarray, raw_output: bool) -> bool:
    if rgb.dtype not in (np.uint8, np.float32):
        raise TypeError("Expected uint8 or float32 RGB")
    is_float = rgb.dtype == np.float32
    if is_float and (not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1):
        raise ValueError("Float32 RGB values must be finite and in [0, 1]")
    if raw_output and not is_float:
        raise TypeError("Raw output requires float32 RGB")
    return is_float


def _validate_upscale_image(image: Any, raw_output: bool) -> tuple[np.ndarray, bool]:
    rgb = np.asarray(image)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) == 0:
        raise ValueError("Expected a nonempty [H, W, 3] RGB image")
    is_float = _check_rgb_dtype_and_range(rgb, raw_output)
    return np.require(rgb, requirements=("C", "A")), is_float


@native_call
def upscale(
    self: Any, image: Any, *, interactive: bool | None = None, raw_output: bool = False
) -> np.ndarray:
    """Upscale [H, W, 3] RGB, preserving dtype."""
    rgb, is_float = _validate_upscale_image(image, raw_output)
    h, w, _ = rgb.shape
    scale = self.scale
    if h * w * scale**2 * 3 > 2**31 - 1:
        raise ValueError("super_res image is too large")
    output = np.empty((h * scale, w * scale, 3), dtype=rgb.dtype)
    paced = self.interactive if interactive is None else interactive
    self._execute(rgb, output, 2 if raw_output else int(is_float), bool(paced))
    return output


@native_call
def _anime(self: Any, data: np.ndarray) -> tuple[np.ndarray, str]:
    rgb = np.require(data, dtype=np.float32, requirements=("C", "A"))
    if rgb.shape != (256, 256, 3) or self.scale != 4:
        raise ValueError("SR80 expects a 256-square RGB tile at 4x")
    output = np.empty((1024, 1024, 3), dtype=np.float32)
    used = self._execute(rgb, output, 2, False, sr80=True)
    return output, "sr80" if used else "super_res"


CUDA_METHODS: dict[str, Any] = {
    "_raise_native": _raise_native,
    "_execute": _execute,
    "upscale": upscale,
}
METAL_METHODS: dict[str, Any] = {
    **CUDA_METHODS,
    "_anime": _anime,
}


def load_realesrgan(
    model: Any, *, dropin: Any, pack_fn: Callable[..., Path], engine_cls: type[Any]
) -> Any:
    network = model.model
    if not plain_rrdb(dropin.torch_module(), network):
        raise ValueError("expected a Real-ESRGAN RRDBNet checkpoint")
    with TemporaryDirectory() as temp:
        weights = pack_fn(
            {name: dropin.as_array(x) for name, x in network.state_dict().items()},
            Path(temp) / "model.tfw",
            arch="rrdbnet",
            scale=model.scale,
        )
        return engine_cls(weights)


def attach_realesrgan(
    model: Any, *, dropin: Any, loader: Callable[[Any], Any]
) -> tuple[Any, LiveNetwork]:
    native = loader(model)
    return native, LiveNetwork(dropin.torch_module(), model.model, dropin._BACKEND)


def supported_image(dropin: Any, torch: Any, model: Any, image: Any) -> bool:
    return (
        dropin.model_input_matches(torch, model, image)
        and image.dtype in (torch.float32, torch.float16)
        and image.ndim == 4
        and image.shape[:2] == (1, 3)
        and all(image.shape)
    )


def make_process(
    dropin: Any,
    patches: Any,
    attach_fn: Callable[[Any], tuple[Any, LiveNetwork]],
    supported_fn: Callable[[Any, Any, Any], bool],
) -> Callable[[Callable[..., Any]], Any]:
    def _process(original: Callable[..., Any]) -> Any:
        @wraps(original)
        def process(self: Any) -> Any:
            state = patches.load(self, lambda record: (attach_fn(self), {}))
            if state is None:
                return original(self)  # not a gate: load failed and already warned
            image = getattr(self, "img", None)
            torch = dropin.torch_module()
            if image is None or not supported_fn(torch, self.model, image):
                return dropin.delegate(
                    state.record, original, "image tensor or model", self
                )
            native, live = state.native
            if not live.matches(torch, self.model, image):
                return dropin.delegate(state.record, original, live.reason, self)
            rgb = np.asarray(dropin.as_array(image.float()))[0].transpose(1, 2, 0)
            if not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
                return dropin.delegate(
                    state.record, original, "pixel values outside [0, 1]", self
                )

            def infer() -> None:
                result = native.upscale(rgb, raw_output=True)
                self.output = torch.as_tensor(
                    np.ascontiguousarray(result.transpose(2, 0, 1)[None]),
                    dtype=image.dtype,
                    device=image.device,
                )

            return dropin.run_accelerated(state.record, "super_res process", infer)

        return process

    return _process


def make_super_res_from_pretrained(pack_fn: Any) -> Any:
    @classmethod
    def from_pretrained(
        cls: type[Any],
        checkpoint: str | Path,
        *,
        tfw_path: str | Path,
        pack_options: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Pack a local checkpoint, then open the resulting weights."""
        return cls(pack_fn(checkpoint, tfw_path, **(pack_options or {})), **kwargs)

    return from_pretrained
