# SPDX-License-Identifier: MIT
"""Shared BiRefNet-general ctypes bindings, image helpers, and rembg drop-in controller."""

from __future__ import annotations

import ctypes
import importlib
import os
import pathlib
import threading
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any, Optional

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import bind_signatures

SUPPORTED_SESSIONS = ("birefnet-general",)

_VP, _CP, _CI, _F64P = (
    ctypes.c_void_p,
    ctypes.c_char_p,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
)

_CUDA_SIGNATURES = {
    "create": ([_CP, _CP, _CP, _CI], _VP),
    "destroy": ([_VP], None),
    "last_error": ([], _CP),
    "device_info": ([_VP], _CP),
    "last_gpu_ms": ([_VP], ctypes.c_double),
    "has_cuda_graph": ([_VP], _CI),
    "forward_nchw": ([_VP, _VP, _VP, _F64P], _CI),
    "run_u8_to_mask_u8": ([_VP, _VP, _VP, _F64P], _CI),
}

_METAL_SIGNATURES = {
    "has_bf16": ([], _CI),
    "create": ([_CP, _CP], _VP),
    "destroy": ([_VP], None),
    "last_error": ([], _CP),
    "device_info": ([_VP], _CP),
    "forward_nchw": ([_VP, _VP, _VP, _CI, _F64P, _F64P, _F64P], _CI),
    "run_u8_to_mask_u8": ([_VP, _VP, _VP, _CI, _F64P], _CI),
}


def bind_birefnet_lib(lib: Any, *, cuda: bool) -> Any:
    """Bind ``tf_bf_*`` ctypes signatures on ``lib``."""
    return bind_signatures(
        lib, "tf_bf", _CUDA_SIGNATURES if cuda else _METAL_SIGNATURES
    )


def resolve_cache_dir(
    cache_dir: Optional[str],
    settings: Mapping[str, Any],
    default_cache_dir_fn: Callable[[str], pathlib.Path],
) -> pathlib.Path:
    if cache_dir:
        return pathlib.Path(cache_dir)
    if cache := settings.get("cache_dir"):
        return pathlib.Path(cache)
    return default_cache_dir_fn("birefnet")


def ensure_birefnet_tfw(
    onnx_path: Optional[str],
    precision: str,
    cache_dir: Optional[str],
    settings: Mapping[str, Any],
    default_cache_dir_fn: Callable[[str], pathlib.Path],
    packer_module: str,
) -> pathlib.Path:
    packer = importlib.import_module(packer_module)
    cdir = resolve_cache_dir(cache_dir, settings, default_cache_dir_fn)
    tfw = cdir / f"birefnet_{precision}_{packer.PACK_VERSION}.tfw"
    idx = pathlib.Path(str(tfw) + ".json")
    # Without the source only the name can tell which packer wrote the pack.
    if onnx_path is None and tfw.is_file() and idx.is_file():
        return tfw
    if not onnx_path or not os.path.exists(onnx_path):
        raise FileNotFoundError(
            f"Missing BiRefNet ONNX source {onnx_path!r} for {tfw}"
        )
    return packer.pack_birefnet_weights(onnx_path, tfw, precision=precision)


def pil_to_rgb_u8_1024(img: Any) -> np.ndarray:
    from PIL import Image  # type: ignore[import-not-found]

    im1024 = img.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)
    return np.ascontiguousarray(np.asarray(im1024, dtype=np.uint8))


def mask_u8_to_pil(mask_arr: np.ndarray, size: tuple[int, int]) -> Any:
    from PIL import Image  # type: ignore[import-not-found]

    return Image.fromarray(mask_arr, mode="L").resize(size, Image.Resampling.LANCZOS)


def composite_rgba(img: Any, mask: Any) -> Any:
    from PIL import Image  # type: ignore[import-not-found]

    empty = Image.new("RGBA", img.size, 0)
    return Image.composite(img.convert("RGBA"), empty, mask)


def safe_del_close(self: Any) -> None:
    try:
        self.close()
    except Exception:
        pass


class BiRefNetRembgHook:
    """Shared rembg ``BiRefNetSessionGeneral`` drop-in controller for CUDA and Metal."""

    def __init__(
        self,
        *,
        dropin: Any,
        inner_cls: type[Any],
        label: str,
        format_backend: Callable[[Any], str],
        engine_factory: Callable[..., Any],
        platform_reason: Callable[[], Optional[str]],
        make_predict: Callable[[Any], Any],
    ) -> None:
        self._dropin = dropin
        self._inner_cls = inner_cls
        self._label = label
        self._format_backend = format_backend
        self._engine_factory = engine_factory
        self._platform_reason = platform_reason
        self._make_predict = make_predict
        self.patches: list[Any] = []
        self.activation = dropin.Activation()
        self.patch_lock = threading.Lock()
        self.settings: dict[str, Any] = {}

    def _prepare_hook(self, owner: Any, name: str, factory: Any) -> Any:
        d = self._dropin
        if d.InPlacePatch.supports(owner, name):
            return d.InPlacePatch(owner, name, factory, deferred=True)
        return d.prepare_attr_patch(owner, name, factory(getattr(owner, name)))

    def _patched_init(
        self, original: Any, predict: Any, owner: Any, activation: Any
    ) -> Any:
        d = self._dropin

        def init(
            session: Any, model_name: Any, sess_opts: Any, *args: Any, **kwargs: Any
        ) -> None:
            reason: str | None
            if type(session) is not owner:
                reason = "unsupported session class"
            elif not activation.active or not d._eligible(
                ("birefnet", "rembg"), "rembg", warn=False
            ):
                reason = "upstream hook is disabled or the version is untested"
            elif isinstance(kwargs.get("providers"), list):
                reason = "providers= given"
            else:
                reason = self._platform_reason()
            if reason is None:
                try:
                    onnx_path = str(owner.download_models(*args, **kwargs))
                    with self.patch_lock:
                        engine = self._engine_factory(
                            onnx_path=onnx_path, **self.settings
                        )
                except Exception as exc:
                    reason = f"{self._label} build failed: {type(exc).__name__}: {exc}"[
                        :300
                    ]
                    d.warn_load_fallback("birefnet", reason)
                else:

                    def load_stock() -> Any:
                        stock = object.__new__(owner)
                        original(stock, model_name, sess_opts, *args, **kwargs)
                        return stock

                    session.model_name = model_name
                    session._tinyfused_engine = engine
                    session.tinyfused = d.new_record("birefnet")
                    session.inner_session = self._inner_cls(
                        engine, activation, d.lazy_stock(load_stock), session.tinyfused
                    )
                    session.predict = partial(predict, session)
                    session._tinyfused_backend = self._format_backend(engine)
                    return
            session._tinyfused_engine = None
            original(session, model_name, sess_opts, *args, **kwargs)
            session._tinyfused_backend = "original: " + reason

        return init

    def _plan_patches(self, owner: Any, activation: Any) -> list[Any]:
        if self.patches:
            return []
        predict = None

        def make_predict(original: Any) -> Any:
            nonlocal predict
            predict = self._make_predict(original)
            return predict

        prediction_patch = self._prepare_hook(owner, "predict", make_predict)
        init_patch = self._prepare_hook(
            owner,
            "__init__",
            lambda original: self._patched_init(original, predict, owner, activation),
        )
        return [init_patch, prediction_patch]

    def enable(self, settings: dict[str, Any]) -> bool:
        d = self._dropin
        owner = d._target_export(
            d._prepare_module("rembg.sessions.birefnet_general"),
            "BiRefNetSessionGeneral",
        )
        if owner is None or not all(
            d.ordinary_attribute(owner, name) for name in ("__init__", "predict")
        ):
            return False
        activation = self.activation
        planned = self._plan_patches(owner, activation)
        with d.commit_install("birefnet") as allowed:
            if not allowed or activation is not self.activation:
                return False
            d.retain_displaced(self.settings)
            self.settings = settings
            if not self.patches:
                try:
                    d.publish_patches(self.patches, planned)
                except Exception:
                    activation.invalidate()
                    self.activation = d.Activation()
                    raise
            return bool(self.patches)

    def disable(self) -> None:
        self.activation.invalidate()
        self.activation = self._dropin.Activation()
        self._dropin.restore_patches(self.patches)

    def active_backend(self, session: Any) -> str:
        inner = getattr(session, "inner_session", None)
        if isinstance(inner, self._inner_cls) and not inner.active():
            return "original: not enabled"
        return str(
            getattr(
                session, "_tinyfused_backend", "original: session class not handled"
            )
        )
