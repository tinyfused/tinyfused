# SPDX-License-Identifier: MIT
"""Shared SAM ViT-B model and predictor logic."""

from __future__ import annotations

import ctypes
import hashlib
import os
import pathlib
import sys
from collections.abc import Callable
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import bind_signatures, native_call

_P = ctypes.c_void_p
_I = ctypes.c_int
_DP = ctypes.POINTER(ctypes.c_double)

_PREDICT_ARGS = [_P, _P, _P, _I, _P, _I, _P, _I, _I, _I, _P, _P, _P, _DP]


def bind_sam_lib(lib: ctypes.CDLL, *, is_cuda: bool) -> ctypes.CDLL:
    sigs: dict[str, tuple[list[Any], Any]] = {
        "destroy": ([_P], None),
        "last_error": ([], ctypes.c_char_p),
        "get_image_embedding": ([_P, _P], _I),
        "predict": (_PREDICT_ARGS, _I),
    }
    if is_cuda:
        sigs.update(
            {
                "create": ([ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, _I], _P),
                "device_info": ([_P], ctypes.c_char_p),
                "last_enc_gpu_ms": ([_P], ctypes.c_double),
                "has_cuda_graph": ([_P], _I),
                "set_image_u8": ([_P, _P, _I, _I, _I, _DP], _I),
                "set_image_chw_f32": ([_P, _P, _I, _I, _I, _I, _DP], _I),
            }
        )
    else:
        sigs.update(
            {
                "create": ([ctypes.c_char_p, ctypes.c_char_p], _P),
                "set_image_u8": ([_P, _P, _I, _I, _I, _I, _DP], _I),
                "set_image_chw_f32": ([_P, _P, _I, _I, _I, _I, _I, _DP], _I),
            }
        )
    return bind_signatures(lib, "tf_sam", sigs)


def resolve_sam_tfw_path(
    checkpoint: str | os.PathLike[str],
    cache_dir: pathlib.Path | None,
    *,
    default_cache_dir: Callable[[str], pathlib.Path],
    pack_fn: Callable[[pathlib.Path, pathlib.Path], pathlib.Path],
) -> pathlib.Path:
    """Resolve or automatically pack a `.pth` (or pass through an existing `.tfw`) with zero torch import."""
    p = pathlib.Path(checkpoint)
    if p.suffix == ".tfw" and p.exists():
        return p
    cdir = pathlib.Path(cache_dir) if cache_dir is not None else default_cache_dir("sam")
    st = p.stat()
    tag = hashlib.sha256(
        f"{p.name}:{st.st_size}:{st.st_mtime_ns}".encode()
    ).hexdigest()[:12]
    tfw = cdir / f"sam_{p.stem}_{tag}.tfw"
    return pack_fn(p, tfw)


class ResizeTransform:
    """Zero-PyTorch replica of `segment_anything.utils.transforms.ResizeLongestSide`."""

    def __init__(self, target_length: int = 1024) -> None:
        self.target_length = target_length

    @staticmethod
    def get_preprocess_shape(
        oldh: int, oldw: int, long_side_length: int
    ) -> tuple[int, int]:
        scale = long_side_length * 1.0 / max(oldh, oldw)
        newh, neww = oldh * scale, oldw * scale
        return (int(newh + 0.5), int(neww + 0.5))

    def apply_coords(
        self, coords: np.ndarray, original_size: tuple[int, int]
    ) -> np.ndarray:
        old_h, old_w = original_size
        new_h, new_w = self.get_preprocess_shape(old_h, old_w, self.target_length)
        out = np.array(coords, dtype=np.float64, copy=True)
        out[..., 0] *= new_w / float(old_w)
        out[..., 1] *= new_h / float(old_h)
        return out

    def apply_boxes(
        self, boxes: np.ndarray, original_size: tuple[int, int]
    ) -> np.ndarray:
        b = self.apply_coords(np.asarray(boxes).reshape(-1, 2, 2), original_size)
        return b.reshape(-1, 4)


class _DummyImageEncoder:
    img_size: int = 1024


def sam_to(self: Any, device: Any = None, *args: Any, **kwargs: Any) -> Any:
    if device is not None:
        self._device_str = str(device)
    return self


def sam_eval(self: Any) -> Any:
    return self


@property
def sam_device(self: Any) -> str:
    return self._device_str


MODEL_METHODS: dict[str, Any] = {
    "to": sam_to,
    "eval": sam_eval,
    "device": sam_device,
}


def predictor_init(self: Any, sam_model: Any) -> None:
    self.model = sam_model
    self.transform = ResizeTransform(sam_model.image_encoder.img_size)
    self.reset_image()


def predictor_reset_image(self: Any) -> None:
    self.is_image_set = False
    self.features = None
    self.original_size = None
    self.input_size = None


@native_call
def predictor_set_image(self: Any, image: np.ndarray, image_format: str = "RGB") -> None:
    if image_format not in ("RGB", "BGR"):
        raise ValueError(
            f"image_format must be in ['RGB', 'BGR'], got {image_format!r}"
        )
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 image, got shape {image.shape}")
    arr = np.ascontiguousarray(image, dtype=np.uint8)
    oh, ow = int(arr.shape[0]), int(arr.shape[1])
    is_bgr = 1 if image_format == "BGR" else 0
    ms = ctypes.c_double(0.0)
    self.model._image_owner = None
    extra = (int(self.model.lpc),) if hasattr(self.model, "lpc") else ()
    rc = self.model._lib.tf_sam_set_image_u8(
        self.model._handle, arr.ctypes.data, oh, ow, is_bgr, *extra, ctypes.byref(ms)
    )
    if rc != 0:
        raise RuntimeError(
            f"tf_sam_set_image_u8 failed: {self.model._lib.tf_sam_last_error().decode()}"
        )
    self.original_size = (oh, ow)
    self.input_size = self.transform.get_preprocess_shape(oh, ow, 1024)
    self.is_image_set = True
    self.model._image_owner = self
    self.features = None
    self.model.tinyfused["calls"]["set_image"] += 1
    self.model.tinyfused["last_set_image_ms"] = ms.value
    if not extra and hasattr(self.model._lib, "tf_sam_last_enc_gpu_ms"):
        self.model.tinyfused["last_enc_gpu_ms"] = (
            self.model._lib.tf_sam_last_enc_gpu_ms(self.model._handle)
        )


@native_call
def predictor_set_torch_image(
    self: Any, transformed_image: Any, original_image_size: tuple[int, int]
) -> None:
    arr = (
        transformed_image.detach().cpu().numpy()
        if hasattr(transformed_image, "detach")
        else np.asarray(transformed_image)
    )
    if arr.ndim == 4:
        arr = arr[0]
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    ih, iw = int(arr.shape[1]), int(arr.shape[2])
    oh, ow = int(original_image_size[0]), int(original_image_size[1])
    ms = ctypes.c_double(0.0)
    self.model._image_owner = None
    extra = (int(self.model.lpc),) if hasattr(self.model, "lpc") else ()
    rc = self.model._lib.tf_sam_set_image_chw_f32(
        self.model._handle,
        arr.ctypes.data,
        ih,
        iw,
        oh,
        ow,
        *extra,
        ctypes.byref(ms),
    )
    if rc != 0:
        raise RuntimeError(
            f"tf_sam_set_image_chw_f32 failed: {self.model._lib.tf_sam_last_error().decode()}"
        )
    self.original_size = (oh, ow)
    self.input_size = (ih, iw)
    self.is_image_set = True
    self.model._image_owner = self
    self.features = None
    self.model.tinyfused["calls"]["set_image"] += 1
    self.model.tinyfused["last_set_image_ms"] = ms.value
    if not extra and hasattr(self.model._lib, "tf_sam_last_enc_gpu_ms"):
        self.model.tinyfused["last_enc_gpu_ms"] = (
            self.model._lib.tf_sam_last_enc_gpu_ms(self.model._handle)
        )


def _require_own_image(self: Any) -> None:
    if self.model._image_owner is not self:
        raise RuntimeError(
            "Another predictor set an image on this SAM model since this "
            "predictor's set_image(); call set_image() again. The bare engine "
            "keeps one image per model: create one model per concurrent image."
        )


@native_call
def predictor_get_image_embedding(self: Any, as_torch: bool = False) -> Any:
    if not self.is_image_set:
        raise RuntimeError("An image must be set with .set_image(...) first.")
    self._require_own_image()
    emb = np.empty((1, 256, 64, 64), dtype=np.float32)
    rc = self.model._lib.tf_sam_get_image_embedding(
        self.model._handle, emb.ctypes.data
    )
    if rc != 0:
        raise RuntimeError(
            f"tf_sam_get_image_embedding failed: {self.model._lib.tf_sam_last_error().decode()}"
        )
    if as_torch or ("torch" in sys.modules and not self.model.lazy_torch):
        import torch  # type: ignore[import-not-found]

        return torch.from_numpy(emb)
    return emb


def _opt_f32_buf(arr: np.ndarray | None, shape: tuple[int, ...]) -> tuple[np.ndarray | None, Any, int]:
    if arr is None:
        return None, None, 0
    buf = np.ascontiguousarray(arr, dtype=np.float32).reshape(shape)
    return buf, buf.ctypes.data, 1


def _pack_sam_points(
    point_coords: np.ndarray | None, point_labels: np.ndarray | None
) -> tuple[np.ndarray | None, np.ndarray | None, Any, Any, int]:
    if point_coords is None:
        return None, None, None, None, 0
    if point_labels is None:
        raise ValueError("point_labels must be supplied if point_coords is supplied.")
    pts_arr = np.ascontiguousarray(point_coords, dtype=np.float32).reshape(-1, 2)
    lbl_arr = np.ascontiguousarray(point_labels, dtype=np.int32).reshape(-1)
    n_pts = int(pts_arr.shape[0])
    if lbl_arr.size != n_pts:
        raise ValueError(f"point_labels has {lbl_arr.size} entries for {n_pts} points")
    return pts_arr, lbl_arr, pts_arr.ctypes.data, lbl_arr.ctypes.data, n_pts


@native_call
def predictor_predict(
    self: Any,
    point_coords: np.ndarray | None = None,
    point_labels: np.ndarray | None = None,
    box: np.ndarray | None = None,
    mask_input: np.ndarray | None = None,
    multimask_output: bool = True,
    return_logits: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not self.is_image_set or self.original_size is None:
        raise RuntimeError(
            "An image must be set with .set_image(...) before mask prediction."
        )
    self._require_own_image()
    _pts, _lbl, pts_ptr, lbl_ptr, n_pts = _pack_sam_points(point_coords, point_labels)
    _box, box_ptr, has_box = _opt_f32_buf(box, (4,))
    _mi, mask_ptr, has_mask = _opt_f32_buf(mask_input, (256, 256))

    c_out = 3 if multimask_output else 1
    oh, ow = self.original_size
    out_masks = np.empty(
        (c_out, oh, ow), dtype=np.float32 if return_logits else np.bool_
    )
    out_iou = np.empty((c_out,), dtype=np.float32)
    out_lr = np.empty((c_out, 256, 256), dtype=np.float32)

    ms = ctypes.c_double(0.0)
    rc = self.model._lib.tf_sam_predict(
        self.model._handle,
        pts_ptr,
        lbl_ptr,
        n_pts,
        box_ptr,
        has_box,
        mask_ptr,
        has_mask,
        int(multimask_output),
        int(return_logits),
        out_masks.ctypes.data,
        out_iou.ctypes.data,
        out_lr.ctypes.data,
        ctypes.byref(ms),
    )
    if rc != 0:
        raise RuntimeError(
            f"tf_sam_predict failed: {self.model._lib.tf_sam_last_error().decode()}"
        )
    self.model.tinyfused["calls"]["predict"] += 1
    self.model.tinyfused["last_predict_ms"] = ms.value
    return out_masks, out_iou, out_lr


PREDICTOR_METHODS: dict[str, Any] = {
    "__init__": predictor_init,
    "reset_image": predictor_reset_image,
    "set_image": predictor_set_image,
    "set_torch_image": predictor_set_torch_image,
    "_require_own_image": _require_own_image,
    "get_image_embedding": predictor_get_image_embedding,
    "predict": predictor_predict,
}
