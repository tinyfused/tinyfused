# SPDX-License-Identifier: MIT
"""The people that ViTPose looks at, cut out of their photo on the card, and the key points of its heatmaps.

The image processor of Transformers warps every person with SciPy, in FP64 and rounded to bytes. Its post-processing blurs whole
heatmaps and then reads seven values of each. The kernels compute the same crops and the same seven values with the operations of
SciPy in their order, so the numbers have the same bits, and the code of the processor does the rest. Before either is used, a few
examples go through both and have to agree. Everything else stays on the original: other settings, other kinds of images, forked
workers, processes without an attached model on a card.
"""

from __future__ import annotations

import ctypes
import importlib
import struct
import sys
from collections.abc import Callable
from functools import wraps
from typing import Any, NamedTuple

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime import _photo_plan

from . import _photo
from ._dropin import torch_module
from ._native import native_call

_PEOPLE = struct.Struct("=5Qq8i")  # tfphoto::People in tf_photo.h
_PEAKS = struct.Struct("=4Q4i")  # tfphoto::Peaks
_PEAK = np.dtype([("best", "<f4"), ("at", "<i4"), ("around", "<f4", (7,)), ("nan", "<i4")])  # tfphoto::Peak
_PROCESSORS = tuple(f"VitPoseImageProcessor{kind}" for kind in ("", "Fast", "Pil"))
_LARGEST_RADIUS = 16
_FLAT = 1 << 24  # the original counts the places of all maps in FP32
_plans: dict[Any, _Plan | None] = {}
_peaks_agree: dict[Any, bool] = {}


class _Plan(NamedTuple):
    """How one processor with its present settings makes pixels of the people in a photo."""

    part: Any  # the module of the processor, whose functions place the people
    size: tuple[int, int]
    factor: float
    on_card: bool  # the processor returns the pixels on the card
    table: Any


def attach(model: Any, native: Any, record: dict[str, Any]) -> None:
    """Let the image processors of ViTPose use the engine of this model."""
    engine = native.plan(0) if getattr(native, "batched", False) else None
    param = next(model.parameters(), None) if hasattr(model, "parameters") else None
    lib = getattr(engine, "_lib", None)
    if param is None or getattr(lib, "tf_vit_people", None) is None:
        return
    for name, more in (("tf_vit_people", [ctypes.c_int]), ("tf_vit_peaks", [])):
        call = getattr(lib, name)
        call.argtypes, call.restype = [ctypes.c_void_p, ctypes.c_void_p, *more], ctypes.c_int
    record["images"] = {"card": 0, "original": 0}  # people
    record["points"] = {"card": 0, "original": 0}  # people too
    _photo._cards[model] = _photo._Card(engine, None, param, record, "vitpose")


def detach() -> None:
    _photo.detach("vitpose")
    _plans.clear()
    _peaks_agree.clear()


def _card() -> Any:
    return _photo._card("vitpose")


@native_call
def _run(native: Any, name: str, *call: Any) -> bool:
    """False where the engine has started nothing: a photo that is too large, or no memory for all of them."""
    rc = getattr(native._lib, name)(native._handle, *call)
    if rc < 0:
        err = native._lib.tf_vit_last_error()
        text = err.decode() if err else "unknown"
        if "no memory" not in text:
            raise ValueError(f"{name} failed: {text}")
    return bool(rc == 0)


def _module(processor: Any) -> Any:
    """The module of a processor of Transformers, None for a class of somebody else."""
    kind = type(processor)
    if kind.__name__ not in _PROCESSORS or not kind.__module__.startswith("transformers.models.vitpose."):
        return None
    return sys.modules.get(kind.__module__)


def _settings(processor: Any, device: Any, card: Any) -> tuple[Any, ...] | None:
    """The settings that decide about the pixels, None where the kernels cannot follow them."""
    mean, std = processor.image_mean, processor.image_std
    shortest, size = _photo_plan.size_of(processor.size) or (1, (0, 0))
    if (
        not (processor.do_affine_transform and processor.do_rescale and processor.do_normalize)
        or shortest
        or min(size) < 2
        or max(size) > _photo_plan.LARGEST
        or not isinstance(mean, (list, tuple))
        or not isinstance(std, (list, tuple))
        or not len(mean) == len(std) == 3
        or (device is not None and not _photo_plan.by_torch(processor))
        or any(name in vars(processor) for name in ("affine_transform", "preprocess", "rescale", "normalize", "_preprocess"))
    ):
        return None
    where = torch_module().device(device or getattr(processor, "device", None) or "cpu")
    if where.type != "cpu" and not _photo._is_at(where, card.param.device):
        return None
    return type(processor), where.type, size, float(processor.normalize_factor), processor.rescale_factor, tuple(mean), tuple(std)


def _plan(processor: Any, card: Any, device: Any) -> _Plan | None:
    """The plan of this processor, None where the original keeps the call."""
    part = _module(processor)
    try:
        key = None if part is None else _settings(processor, device, card)
        hash(key)
    except (AttributeError, TypeError, ValueError):  # settings of another form
        return None
    if key is None:
        return None
    if key not in _plans:
        plan = None
        try:
            table = _photo_plan.table(processor, _photo_plan.TORCH if _photo_plan.by_torch(processor) else _photo_plan.PILLOW)
            tried = _Plan(part, key[2], key[3], key[1] == "cuda", table)
            if _crops_agree(tried, processor, card, {} if device is None else {"device": device}):
                plan = tried
        except Exception:  # noqa: BLE001 - whatever this version does differently, the original does it
            plan = None
        if len(_plans) >= 64:
            _plans.clear()
        _plans[key] = plan
    return _plans[key]


def _crops_agree(plan: _Plan, processor: Any, card: Any, options: dict[str, Any]) -> bool:
    """Compare people in a photo of noise and in two of stripes with the original, bit for bit.

    A step of an eighth of a pixel over stripes puts many values halfway between two bytes. There the order of the products decides.
    """
    noise = np.random.Generator(np.random.PCG64(0))  # leaves the generators of the caller alone
    h, w = plan.size
    wide, high = (w - 1) / 8 / 1.25, (h - 1) / 8 / 1.25  # the box around a person grows by a quarter
    photos = [
        noise.integers(0, 256, (211, 307, 3), dtype=np.uint8),
        np.broadcast_to(noise.integers(0, 256, (1, 200, 3), dtype=np.uint8), (190, 200, 3)),
        np.broadcast_to(noise.integers(0, 256, (190, 1, 3), dtype=np.uint8), (190, 200, 3)),
    ]
    boxes = [
        [[30.0, 20.0, 80.5, 120.0], [-40.0, 150.0, 90.0, 100.0], [250.25, -30.0, 100.0, 60.0], [100.0, 90.0, 3.0, 5.0], [-300.0, -500.0, 1500.0, 1400.0]],
        [[100 + 1 / 16 - wide / 2, 90.0, wide, wide * h / w / 2]],
        [[90.0, 100 + 1 / 16 - high / 2, high * w / h / 2, high]],
    ]
    image = importlib.import_module("PIL.Image").fromarray
    images = [image(np.ascontiguousarray(photo)) for photo in photos]
    with _photo._original():
        want = processor.preprocess(images, boxes=boxes, return_tensors="pt", **options)["pixel_values"]
    have = _crops(plan, images, boxes, card)
    return have is not None and have.shape == want.shape and have.dtype == want.dtype and bool(torch_module().equal(have.to(want.device), want))


def _place(plan: _Plan, box: Any) -> tuple[float, float, float, float] | None:
    """Step and shift of the rows and of the columns that the original gives to SciPy for one person."""
    part, (h, w) = plan.part, plan.size
    center, scale = part.box_to_center_and_scale(box, image_width=w, image_height=h, normalize_factor=plan.factor)
    there = part.get_warp_matrix(0, center * 2.0, np.array((w, h)) - 1.0, scale * 200.0)
    (a, b, c), (d, e, f), last = part.inv(np.vstack([there, [0, 0, 1]])).tolist()
    return None if b or d or last != [0.0, 0.0, 1.0] else (e, f, a, c)


def _bytes_of(image: Any) -> tuple[Any, int, int, int, int, int] | None:
    """What keeps the bytes of an RGB image alive, their address, the bytes of a pixel and of a row, width and height."""
    if isinstance(image, _photo_plan.part("PIL.Image", "Image")):
        if image.mode != "RGB" or not _photo_plan.SMALLEST <= min(image.size) <= max(image.size) <= _photo_plan.LARGEST:
            return None
        width, height = image.size
        return *_photo_plan.bytes_of(image), width, height
    if type(image) is not np.ndarray or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        return None
    height, width = image.shape[:2]
    if not _photo_plan.SMALLEST <= min(width, height) <= max(width, height) <= _photo_plan.LARGEST:
        return None
    if image.strides[1:] != (3, 1) or image.strides[0] < 3 * width:  # turned or flipped, which PyTorch may refuse
        return None
    return image, image.ctypes.data, 3, image.strides[0], width, height


def _bytes_of_all(images: list[Any]) -> list[tuple[Any, int, int, int, int, int]] | None:
    """Read every image, or return None if the original has to read one of them."""
    read = [found for image in images if (found := _bytes_of(image)) is not None]
    return read if len(read) == len(images) else None


def _crops(plan: _Plan, images: list[Any], boxes: Any, card: Any) -> Any:
    """``[people, 3, height, width]`` on the card, None where the original has to do it."""
    torch = torch_module()
    try:
        with np.errstate(all="ignore"):
            places = [np.array([_place(plan, box) for box in here], dtype=np.float64).reshape(-1, 4) for here in boxes]
    except Exception:  # noqa: BLE001 - boxes that the original refuses, or that turn
        return None
    people, (h, w) = sum(map(len, places)), plan.size
    if not people or not all(np.isfinite(place).all() for place in places):
        return None
    # Spec N1: validate ALL images before allocating or launching any native work.
    raw = _bytes_of_all(images)
    if raw is None:
        return None
    try:
        out = torch.empty((people, 3, h, w), device=card.param.device, dtype=torch.float32)
        at, stream, calls = out.data_ptr(), torch.cuda.current_stream(out.device).cuda_stream, []
        for (_, address, pixel, stride, width, height), place in zip(raw, places, strict=True):
            if len(place):
                table = plan.table.ctypes.data
                calls.append(_PEOPLE.pack(address, table, place.ctypes.data, at, stream, stride, width, height, pixel, len(place), w, h, 0, 0))
                at += len(place) * 3 * h * w * 4
        if not _run(card.native, "tf_vit_people", b"".join(calls), len(calls)):  # the bytes of the photos are copied by then
            raise RuntimeError("tf_vit_people has no room for the photos")
        return out
    except ValueError as exc:  # of the engine, whose work has begun
        card.record["images"]["last_error"] = str(exc)
        raise
    except RuntimeError as exc:  # no memory, or an engine that another thread has closed
        card.record["images"]["last_error"] = str(exc)
        return None


def _flat(images: Any) -> list[Any] | None:
    """The images of a call as a flat list, None for anything but one image or a list of them."""
    kinds = (_photo_plan.part("PIL.Image", "Image"), np.ndarray)
    if isinstance(images, kinds):
        return [images]
    flat = list(images) if isinstance(images, (list, tuple)) else []
    return flat if flat and all(isinstance(image, kinds) for image in flat) else None


def preprocess(original: Callable[..., Any]) -> Callable[..., Any]:
    """``preprocess`` of an image processor of ViTPose."""

    @wraps(original)
    def run(self: Any, images: Any, *args: Any, **kwargs: Any) -> Any:
        card = _card()
        if card is None:
            return original(self, images, *args, **kwargs)
        wanted = {key: value for key, value in kwargs.items() if value is not None}
        boxes: Any = wanted.pop("boxes", None) if not args else args[0] if len(args) == 1 and "boxes" not in wanted else None
        pixels = plan = None
        flat = _flat(images) if isinstance(boxes, (list, tuple, np.ndarray)) else None
        if (
            flat is not None
            and len(flat) == len(boxes)
            and wanted.keys() - {"device"} == {"return_tensors"}
            and wanted["return_tensors"] == "pt"
        ):
            plan = _plan(self, card, wanted.get("device"))
            if plan is not None:
                pixels = _crops(plan, flat, boxes, card)
        if plan is None or pixels is None:
            with _photo._original():
                result = original(self, images, *args, **kwargs)
            card.record["images"]["original"] += len(result["pixel_values"]) if "pixel_values" in result else 0
            return result
        card.record["images"]["card"] += len(pixels)
        if plan.on_card:  # the original returns them on the card too
            return _photo._batch_feature()({"pixel_values": pixels})
        return _photo._features({"pixel_values": None}, pixels)

    return run


class _Maps:
    """Heatmaps that stay on the card while the original asks for them in host memory."""

    def __init__(self, maps: Any) -> None:
        self.maps, self.shape = maps, maps.shape

    def cpu(self) -> _Maps:
        return self

    def numpy(self) -> _Maps:
        return self


class _Outputs(NamedTuple):
    heatmaps: _Maps


class _Processor:
    """Stands in for the processor while its post-processing runs, and finds the key points from what the card computed."""

    def __init__(self, processor: Any, part: Any, card: Any) -> None:
        self._processor, self._part, self._card = processor, part, card

    def __getattr__(self, name: str) -> Any:
        return getattr(self._processor, name)

    def keypoints_from_heatmaps(self, heatmaps: Any, center: Any, scale: Any, kernel: int = 11) -> Any:
        maps, part, card = heatmaps.maps, self._part, self._card
        found = _points(part, maps, kernel, card) if _points_agree(part, kernel, card) else None
        card.record["points"]["original" if found is None else "card"] += len(maps)
        if found is None:
            return self._processor.keypoints_from_heatmaps(maps.cpu().numpy(), center, scale, kernel=kernel)
        points, scores = found
        size = [*maps.shape[2:]]
        for i in range(len(points)):
            points[i] = part.transform_preds(points[i], center=center[i], scale=scale[i], output_size=size)
        return points, scores


def _points_agree(part: Any, kernel: Any, card: Any) -> bool:
    """Whether this version finds the same points for a few maps, bit for bit. Asked once for each size of the blur."""
    if type(kernel) is not int or not 0 <= (kernel - 1) // 2 <= _LARGEST_RADIUS:
        return False
    key = part.__name__, kernel
    if key not in _peaks_agree:
        _peaks_agree[key] = False
        try:
            noise = np.random.Generator(np.random.PCG64(1))
            y, x = np.mgrid[:32, :24]
            across, down = noise.uniform(-1, 25, (2, 6, 1, 1)), noise.uniform(-1, 33, (2, 6, 1, 1))
            maps = np.exp(((x - across) ** 2 + (y - down) ** 2) / -8) * 0.9 + noise.normal(0, 0.004, (2, 6, 32, 24))
            maps[0, 0] = maps[0, 3] = maps[1, 0] = -np.abs(maps[0, 3])  # nothing above zero
            maps = maps.astype(np.float32)
            points, scores = part.get_keypoint_predictions(maps)
            points = part.post_dark_unbiased_data_processing(points, maps, kernel=kernel)
            found = _points(part, torch_module().from_numpy(maps).to(card.param.device), kernel, card)
            _peaks_agree[key] = (
                found is not None
                and all(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes() for a, b in zip(found, (points, scores), strict=True))
            )
        except Exception:  # noqa: BLE001 - whatever this version does differently, the original does it
            _peaks_agree[key] = False
    return _peaks_agree[key]


def _weights(part: Any, radius: int) -> Any:
    """The weights of the blur from the middle on, read off a single one in a line of zeros."""
    line = np.zeros(4 * radius + 1)
    line[2 * radius] = 1.0
    return np.ascontiguousarray(part.gaussian_filter(line, sigma=0.8, radius=(radius,), axes=(0,))[2 * radius : 3 * radius + 1])


def _points(part: Any, maps: Any, kernel: int, card: Any) -> tuple[Any, Any] | None:
    """What ``post_dark_unbiased_data_processing`` and ``get_keypoint_predictions`` return, None where they have to do it."""
    torch = torch_module()
    people, joints, h, w = maps.shape
    if not maps.numel() or people * joints * (h + 2) * (w + 2) >= _FLAT or max(h, w) > _photo_plan.LARGEST:
        return None
    radius = (kernel - 1) // 2
    weights = _weights(part, radius)
    started = False
    try:
        maps = maps.to(card.param.device).contiguous()
        if np.isnan(maps.max().item()):  # the original answers, and nothing of ours has started
            return None
        out = torch.empty(people * joints * _PEAK.itemsize, dtype=torch.uint8, device=maps.device)
        stream = torch.cuda.current_stream(maps.device).cuda_stream
        started = True
        if not _run(card.native, "tf_vit_peaks", _PEAKS.pack(maps.data_ptr(), weights.ctypes.data, out.data_ptr(), stream, people * joints, h, w, radius)):
            started = False
            raise RuntimeError("tf_vit_peaks has no room for the heatmaps")
        found = out.cpu().numpy().view(_PEAK)
    except (torch.cuda.OutOfMemoryError, RuntimeError, ValueError) as exc:
        card.record["points"]["last_error"] = str(exc)
        if started:
            raise
        return None
    if found["nan"].any():
        card.record["points"]["last_error"] = "non-finite peak"
        raise RuntimeError("non-finite peak")

    # From here on the operations of the original, in its order and with its types.
    scores = np.ascontiguousarray(found["best"]).reshape(people, joints, 1)
    points = np.tile(found["at"].reshape(people, joints, 1), (1, 1, 2)).astype(np.float32)
    points[:, :, 0] = points[:, :, 0] % w
    points[:, :, 1] = points[:, :, 1] // w
    points = np.where(np.tile(scores, (1, 1, 2)) > 0.0, points, -1)
    around = np.log(np.clip(np.ascontiguousarray(found["around"]), 0.001, 50))
    i_, ix1, iy1, ix1y1, ix1_y1_, ix1_, iy1_ = (around[:, k : k + 1] for k in range(7))
    dx = 0.5 * (ix1 - ix1_)
    dy = 0.5 * (iy1 - iy1_)
    derivative = np.concatenate([dx, dy], axis=1).reshape(people, joints, 2, 1)
    dxx = ix1 - 2 * i_ + ix1_
    dyy = iy1 - 2 * i_ + iy1_
    dxy = 0.5 * (ix1y1 - ix1 - iy1 + i_ + i_ - ix1_ - iy1_ + ix1_y1_)
    hessian = np.concatenate([dxx, dxy, dxy, dyy], axis=1).reshape(people, joints, 2, 2)
    hessian = np.linalg.inv(hessian + np.finfo(np.float32).eps * np.eye(2))
    points -= np.einsum("ijmn,ijnk->ijmk", hessian, derivative).squeeze()
    return points, scores


def post_process(original: Callable[..., Any]) -> Callable[..., Any]:
    """``post_process_pose_estimation`` of an image processor of ViTPose."""

    @wraps(original)
    def run(self: Any, outputs: Any, *args: Any, **kwargs: Any) -> Any:
        card = _card()
        maps: Any = getattr(outputs, "heatmaps", None) if card is not None else None
        part = _module(self) if maps is not None else None
        torch = torch_module() if part is not None else None
        if (
            torch is None
            or type(maps) is not torch.Tensor
            or maps.dtype is not torch.float32  # SciPy refuses FP16
            or maps.ndim != 4
            or maps.requires_grad
            or maps.layout is not torch.strided
            or maps.device not in (card.param.device, torch.device("cpu"))
            or "keypoints_from_heatmaps" in vars(self)
        ):
            return original(self, outputs, *args, **kwargs)
        return original(_Processor(self, part, card), _Outputs(_Maps(maps)), *args, **kwargs)

    return run


def targets() -> tuple[tuple[str, str, str, Callable[..., Any]], ...]:
    """What ``ModelPatches.install`` has to wrap next to the loader of the model."""
    return tuple(
        ("transformers", name, method, wrapper)
        for name in _PROCESSORS
        for method, wrapper in (("preprocess", preprocess), ("post_process_pose_estimation", post_process))
    )
