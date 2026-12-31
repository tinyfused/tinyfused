# SPDX-License-Identifier: MIT
"""What the image processors of Transformers and timm do with an image, in numbers that kernels can follow.

A processor resizes the bytes of an image, crops it and maps every byte to a number. ``Plan`` says how, for a processor with the settings
that it has at the moment. The kernels resize with the integers of the library that the processor uses, and take the numbers from a table
of what the processor itself makes of the bytes 0 to 255, so the pixels have the same bits. Before a plan is used, a few images go
through the kernels and the processor and have to agree. For everything else there is no plan, and the original does it.
"""

from __future__ import annotations

import ctypes
import enum
import importlib
import struct
import sys
import sysconfig
import weakref
from collections.abc import Callable
from contextlib import nullcontext
from copy import deepcopy
from functools import cache
from types import MethodType
from typing import Any, NamedTuple, cast

import numpy as np  # type: ignore[import-not-found]

CALL = struct.Struct("=4Qq14i")  # tfphoto::Call in tf_photo_axis.h
# The plain names use Pillow in Transformers 4 and PyTorch in Transformers 5. The one of BiT serves DINOv2 and does the same as CLIP's.
# The one of ConvNeXt serves ResNet too, the one of ViT serves Swin.
PROCESSORS = tuple(f"{model}ImageProcessor{kind}" for model in ("CLIP", "ViT", "Bit", "ConvNext", "Segformer", "DPT") for kind in ("", "Fast", "Pil"))
TIMM = "TimmWrapperImageProcessor"  # the transforms of timm: Pillow resizes, torchvision crops
SMALLEST, LARGEST = 16, 1 << 14  # a height of 3 would look like a channel axis
PILLOW, TORCH, TORCH_CARD = range(3)  # who resizes: Pillow, PyTorch on the host with integers, PyTorch on the card
BITS = {PILLOW: 22, TORCH: 0, TORCH_CARD: 22}
# What the class of a processor does with an image. A plan belongs to these functions.
_METHODS = ("__call__", "preprocess", "_preprocess", "resize", "center_crop", "rescale", "normalize", "rescale_and_normalize")
# All that `settings` reads of a processor.
_READ = (
    *("do_resize", "do_rescale", "do_normalize", "do_pad", "do_center_crop", "input_data_format", "resample", "rescale_factor"),
    *("image_mean", "image_std", "size", "crop_size", "crop_pct", "keep_aspect_ratio", "ensure_multiple_of", "device"),
    *_METHODS,
)


@cache
def torch_module() -> Any:
    """Load PyTorch only when it is needed."""
    return importlib.import_module("torch")


@cache
def part(module: str, name: str) -> Any:
    """Look up something of another package when it is needed, and once."""
    return getattr(importlib.import_module(module), name)


def count(calls: bytes) -> int:
    """Return how many photos these calls are."""
    return len(calls) // CALL.size


class _Array(ctypes.Structure):
    """``ArrowArray`` of the Arrow C data interface."""


_Array._fields_ = [
    *((name, ctypes.c_int64) for name in ("length", "null_count", "offset", "n_buffers", "n_children")),
    ("buffers", ctypes.POINTER(ctypes.c_void_p)),
    ("children", ctypes.POINTER(ctypes.POINTER(_Array))),
    ("dictionary", ctypes.c_void_p),
    ("release", ctypes.c_void_p),
    ("private_data", ctypes.c_void_p),
]
_capsule = ctypes.PYFUNCTYPE(ctypes.c_void_p, ctypes.py_object, ctypes.c_char_p)(("PyCapsule_GetPointer", ctypes.pythonapi))


def bytes_of(image: Any) -> tuple[Any, int, int, int]:
    """Return what keeps the bytes of an RGB image alive, their address, the bytes of a pixel and of a row."""
    width, height = image.size
    try:
        capsules = image.__arrow_c_array__()  # the memory of the image itself
        array = _Array.from_address(_capsule(capsules[1], b"arrow_array"))
        if array.length == width * height and array.n_children == 1 and not array.offset:
            pixels = array.children[0].contents
            if pixels.length == 4 * array.length and pixels.n_buffers == 2 and not pixels.offset:
                return capsules, int(pixels.buffers[1]), 4, 4 * width
    except (AttributeError, ValueError):  # an older Pillow, or a large image in several blocks
        pass
    rows = np.asarray(image)
    if rows.shape != (height, width, 3) or rows.dtype != np.uint8 or not rows.flags.c_contiguous:
        raise ValueError("an RGB image without RGB bytes")
    return rows, rows.ctypes.data, 3, 3 * width


class Plan(NamedTuple):
    """How one processor with its present settings turns bytes into pixels."""

    by: int
    shortest: int  # the length of the shorter side, or 0 where `size` is the size itself
    size: tuple[int, int]
    crop: tuple[int, int] | None
    grid: tuple[bool, int] | None  # the processor of DPT: keep the proportions, and make both sides a multiple of this
    filter: int
    turns: bool  # this Pillow starts with the columns where an image loses much more height than width
    rounds: bool  # the crop of torchvision, which takes half a pixel to the even side
    table: Any
    at: int  # the address of the table

    @property
    def fixed(self) -> tuple[int, int] | None:
        """Height and width of the pixels, None where they depend on the image."""
        return self.crop or (None if self.shortest or self.grid else self.size)

    def before(self, extra: int) -> int:
        """Return how many of the pixels that the crop drops lie before it."""
        return round(extra / 2) if self.rounds else extra // 2

    def shape(self, width: int, height: int) -> tuple[int, int] | None:
        """Return height and width after the resize, None where the crop would pad."""
        size = self.size
        if self.grid:
            keep, multiple = self.grid
            down, across = size[0] / height, size[1] / width
            if keep:
                down = across = across if abs(1 - across) < abs(1 - down) else down
            size = (round(down * height / multiple) * multiple, round(across * width / multiple) * multiple)
            if min(size) < 1:
                return None
        elif self.shortest:
            long = int(self.shortest * max(width, height) / min(width, height))
            size = (long, self.shortest) if width <= height else (self.shortest, long)
        if self.crop is not None and (self.crop[0] > size[0] or self.crop[1] > size[1]):
            return None
        return size


plans: dict[Any, Plan | None] = {}
_last: weakref.WeakKeyDictionary[Any, _Last] = weakref.WeakKeyDictionary()


def forget() -> None:
    """Forget what was found out about the processors."""
    plans.clear()
    _last.clear()


def size_of(value: Any) -> tuple[int, tuple[int, int]] | None:
    """``(shortest edge, (0, 0))`` or ``(0, (height, width))`` of a size as the processors keep it."""
    items = {k: v for k, v in dict(value).items() if v is not None}
    if items.keys() == {"shortest_edge"}:
        return int(items["shortest_edge"]), (0, 0)
    if items.keys() == {"height", "width"}:
        return 0, (int(items["height"]), int(items["width"]))
    return None


def by_torch(processor: Any) -> bool:
    """Whether PyTorch resizes the images, and not Pillow."""
    return hasattr(processor, "rescale_and_normalize")


def _frame(processor: Any, name: str) -> tuple[Any, tuple[int, int], tuple[bool, int] | None] | None:
    """Size, crop and grid of a processor, None where a plan has no words for them."""
    size = size_of(processor.size)
    crop = size_of(processor.crop_size) if getattr(processor, "do_center_crop", None) else (0, (0, 0))
    if size is None or crop is None or crop[0]:
        return None
    if name.startswith("DPT"):
        if size[0] or crop[1] != (0, 0):
            return None
        return size, crop[1], (bool(processor.keep_aspect_ratio), int(processor.ensure_multiple_of or 1))
    if name.startswith("ConvNext"):  # it cuts a part out of a larger image by itself, but takes one from 384 on as a whole
        edge = size[0]
        if crop[1] != (0, 0) or not edge:
            return None
        return ((int(edge / processor.crop_pct), (0, 0)), (edge, edge), None) if edge < 384 else ((0, (edge, edge)), (0, 0), None)
    return size, crop[1], None


def _timm_settings(processor: Any) -> tuple[Any, ...] | None:
    """Return the same for the transforms that ``timm.data.create_transform`` makes for inference: resize, crop, tensor, normalize."""
    steps = processor.val_transforms.transforms
    if [type(step).__name__ for step in steps] != ["Resize", "CenterCrop", "MaybeToTensor", "Normalize"]:
        return None
    resize, crop, _, normalize = steps
    pillow = {"bilinear": 2, "bicubic": 3}.get(getattr(resize.interpolation, "value", ""))
    if pillow is None or resize.max_size is not None:
        return None
    size = (int(resize.size), (0, 0)) if isinstance(resize.size, int) else (int(resize.size[0]), (0, 0)) if len(resize.size) == 1 else (0, tuple(resize.size))
    high, wide = (crop.size, crop.size) if isinstance(crop.size, int) else crop.size
    mean, std = (tuple(torch_module().as_tensor(v).tolist()) for v in (normalize.mean, normalize.std))
    return (TIMM, "", size, (int(high), int(wide)), None, pillow, 1 / 255, mean, std) if len(mean) == len(std) == 3 else None


def _has_own_methods(processor: Any) -> bool:
    """Whether somebody gave this object something in place of a method of its class."""
    kind = type(processor)
    return any(callable(getattr(kind, name, None)) for name in vars(processor))


def written_in(function: Any) -> str:
    """The package that this function was written in. Giving it another name or wrapping it does not change that."""
    return str(getattr(function, "__globals__", {}).get("__name__", "")).partition(".")[0]


def _is_known(function: Any) -> bool:
    """Whether Transformers wrote this function, and we what is wrapped around it, if anything."""
    while function is not None:
        if written_in(function) not in ("transformers", "tinyfused_runtime", "tinyfused_cuda", "tinyfused_metal"):
            return False
        function = getattr(function, "__wrapped__", None)
    return True


def _noted(value: Any) -> Any:
    """What stands for this value in the notes. They keep no function of somebody else alive, nor what it holds."""
    if callable(value) and not _is_known(value):
        try:
            return weakref.WeakMethod(value) if isinstance(value, MethodType) else weakref.ref(value)
        except TypeError:  # nothing can refer to it that way
            pass
    return value


def settings(processor: Any, device: Any = None) -> tuple[Any, ...] | None:
    """Return the settings that decide about the pixels, None where the kernels cannot follow them.

    ``device`` is the one that the call names. Without it the processor uses its own, which is the host by default.
    """
    name = type(processor).__name__
    if not type(processor).__module__.startswith("transformers.models.") or _has_own_methods(processor):
        return None
    if name == TIMM and device is None:
        return _timm_settings(processor)
    if name not in PROCESSORS:
        return None

    def get(key: str) -> Any:
        return getattr(processor, key, None)

    mean, std = get("image_mean"), get("image_std")
    if (
        not (get("do_resize") and get("do_rescale") and get("do_normalize"))
        or get("do_pad")
        or get("input_data_format") is not None
        or get("resample") not in (2, 3)
        or not isinstance(mean, (list, tuple))
        or not isinstance(std, (list, tuple))
        or not len(mean) == len(std) == 3
        or get("size") is None
    ):
        return None
    frame = _frame(processor, name)
    if frame is None:
        return None
    if device is not None and not by_torch(processor):
        return None
    where = str(device or get("device") or "cpu") if by_torch(processor) else ""
    methods = tuple(_noted(getattr(type(processor), key, None)) for key in _METHODS)
    return name, where, *frame, int(processor.resample), processor.rescale_factor, tuple(mean), tuple(std), methods


def table(processor: Any, by: int) -> Any:
    """Let the processor compute what it makes of every byte in each channel."""
    levels = np.tile(np.arange(256, dtype=np.uint8), 3).reshape(3, 256, 1)
    if type(processor).__name__ == TIMM:
        values = levels[:, :, 0].T.reshape(256, 1, 3)  # an image of one column
        for step in processor.val_transforms.transforms[2:]:
            values = step(values)
        values = values[:, :, 0].numpy()
    elif by == TORCH_CARD:  # there the bytes themselves, since PyTorch goes on with them
        values = levels[:, :, 0].astype(np.float32)
    elif by == PILLOW:
        first = "channels_first"
        scaled = processor.rescale(image=levels, scale=processor.rescale_factor, input_data_format=first)
        values = processor.normalize(image=scaled, mean=processor.image_mean, std=processor.image_std, input_data_format=first)[:, :, 0]
    else:
        values = normalized(processor, torch_module().from_numpy(levels))[:, :, 0].numpy()
    if values.dtype != np.float32 or values.shape != (3, 256):
        raise ValueError("pixels of another type")
    return np.ascontiguousarray(values)


def normalized(processor: Any, pixels: Any) -> Any:
    mean, std = tuple(processor.image_mean), tuple(processor.image_std)
    return processor.rescale_and_normalize(pixels, True, processor.rescale_factor, True, mean, std)


def is_plain(value: Any) -> bool:
    """Whether a copy of this is equal to it for as long as nobody writes into it, and never after that."""
    if type(value) is dict:
        return all(type(key) is str and is_plain(item) for key, item in value.items())
    if type(value) in (list, tuple):
        return all(map(is_plain, value))
    return value is None or type(value) in (bool, int, float, str) or isinstance(value, enum.Enum)


def _is_size(value: Any) -> bool:
    """Whether this is a size as Transformers 5 keeps it, an object with a field for every edge."""
    return type(value).__name__ == "SizeDict" and type(value).__module__ == "transformers.image_utils"


class _Last(NamedTuple):
    """The plan that a processor got last, and what it rests on."""

    kind: type
    own: dict[str, Any]  # a copy of the attributes of the processor, without its sizes
    sizes: list[str]  # the names of those. An object of theirs, held here, could hold the processor
    edges: list[dict[str, Any]]  # a copy of the fields of each. The comparison of two such objects takes long
    shared: tuple[str, ...]  # the settings that the processor itself does not have
    inherited: list[Any]  # and what its class has for them. A weak reference equals no function, so the settings are read again there
    plan: Plan


def keep_plan(processor: Any, key: tuple[Any, ...], plan: Plan) -> None:
    """Note what this plan rests on. The transforms of timm are objects, and a comparison would not see what somebody writes into them."""
    own, kind = dict(vars(processor)), type(processor)
    try:
        sizes = {name: own.pop(name) for name in list(own) if _is_size(own[name])}
        edges = [vars(size) for size in sizes.values()]
        shared = tuple(name for name in _READ if name not in own and name not in sizes)
        inherited = [_noted(getattr(kind, name, None)) for name in shared]
        if not is_plain([own, edges]) or not all(is_plain(x) or callable(x) for x in inherited):
            return
        noted = _Last(kind, deepcopy(own), list(sizes), deepcopy(edges), shared, deepcopy(inherited), plan)
        if settings(processor) == key:  # else another thread wrote after the key was read, and the copy belongs to another plan
            _last[processor] = noted
    except (AttributeError, RuntimeError, TypeError, ValueError):  # another thread writes at this moment
        pass


def same_plan(processor: Any) -> Plan | None:
    """Return the last plan of this processor, None unless every setting is what it was then."""
    try:
        last = _last.get(processor)
        if last is None:
            return None
        own = dict(vars(processor))
        sizes = [own.pop(name, None) for name in last.sizes]
        if (
            type(processor) is last.kind
            and own == last.own
            and all(map(_is_size, sizes))
            and list(map(vars, sizes)) == last.edges
            and [getattr(last.kind, name, None) for name in last.shared] == last.inherited
        ):
            return last.plan
    except (RuntimeError, TypeError, ValueError):  # an array or a tensor in place of a number has no single truth value
        pass
    return None


def find_plan(
    processor: Any,
    pixels: Callable[[Plan, Any], Any],
    *,
    device: Any = None,
    cards: tuple[str, ...] = (),
    original: Callable[[], Any] = nullcontext,
) -> tuple[Any, Plan | None]:
    """Return the settings of this processor, and the plan that goes with them.

    ``pixels`` makes those of one image with the kernels, or returns None where they cannot. ``cards`` are the names of the device on which
    the kernels can follow a processor that lets PyTorch resize on the card. Inside ``original`` the processor does all by itself.
    """
    try:
        key = settings(processor, device)
        hash(key)
    except (AttributeError, RuntimeError, TypeError, ValueError):  # settings of another form
        return None, None
    if key is None or key in plans:
        return key, plans.get(key)
    where, (shortest, size), crop, grid, resample = key[1:6]
    by = PILLOW if not where else TORCH if where == "cpu" else TORCH_CARD
    plan = None
    if by != TORCH_CARD or where in cards:
        try:
            values = table(processor, by)
            for other in (False, True):  # which Pillow, or whose crop
                turns, rounds = (not other, key[0] == TIMM) if by == PILLOW else (False, other)
                tried = Plan(by, shortest, size, crop if crop != (0, 0) else None, grid, resample, turns, rounds, values, values.ctypes.data)
                if _agrees(tried, processor, pixels, original, {} if device is None else {"device": device}):
                    plan = tried
                    break
        except Exception:  # noqa: BLE001 - whatever this version does differently, the original does it
            plan = None
    if len(plans) >= 64:
        plans.clear()
    plans[key] = plan
    return key, plan


def _agrees(plan: Plan, processor: Any, pixels: Callable[[Plan, Any], Any], original: Callable[[], Any], options: dict[str, Any]) -> bool:
    """Compare a wide, a high and two small images of noise with the original, bit for bit."""
    torch = torch_module()
    images = importlib.import_module("PIL.Image")
    compared = 0
    noise = np.random.Generator(np.random.PCG64(0))  # leaves the generators of the caller alone
    for height, width in ((311, 467), (1201, 257), (229, 241), (97, 61)):
        image = images.fromarray(noise.integers(0, 256, (height, width, 3), dtype=np.uint8))
        with original():
            want = processor(image, return_tensors="pt", **options)["pixel_values"]
        have = pixels(plan, image)
        if have is None:  # a crop that would pad, or bits that are not certain
            continue
        if have.shape != want.shape or not torch.equal(have.cpu(), want.cpu()):
            return False
        compared += 1
    return compared > 0


def shapes_of(plan: Plan, images: list[Any]) -> list[tuple[int, int]] | None:
    """Return height and width of every image after the resize, None where the kernels cannot make one batch of the images."""
    kind = part("PIL.Image", "Image")
    shapes = []
    for image in images:
        if not isinstance(image, kind) or image.mode != "RGB" or not SMALLEST <= min(image.size) <= max(image.size) <= LARGEST:
            return None
        shape = plan.shape(*image.size)
        if shape is None:
            return None
        shapes.append(shape)
    return None if not plan.crop and len(set(shapes)) > 1 else shapes


def pack(plan: Plan, images: list[Any], shapes: list[tuple[int, int]], out: Any, *, half: int, stream: int = 0) -> tuple[bytes, list[Any]]:
    """Return the calls of the kernels for these images, and what keeps the bytes of the images alive until the calls are done.

    ``out`` is the tensor ``[images, 3, height, width]`` that gets the pixels. ``half`` is ``tfphoto::Call::out_f16``.
    """
    out_h, out_w = out.shape[2:]
    at, step = out.data_ptr(), 3 * out_h * out_w * out.element_size()
    values, bits = plan.at, BITS[plan.by]
    calls, owners = [], []
    for image, (new_h, new_w) in zip(images, shapes, strict=True):
        owner, address, pixel, stride = bytes_of(image)
        w, h = image.size
        turned = plan.turns and h > new_h and h - new_h > 2 * (w - new_w)
        left, top = plan.before(new_w - out_w), plan.before(new_h - out_h)
        owners.append(owner)
        calls.append(CALL.pack(address, values, at, stream, stride, w, h, pixel, new_w, new_h, left, top, out_w, out_h, plan.filter, bits, turned, half, 0))
        at += step
    return b"".join(calls), owners


def as_images(images: Any, convert: bool) -> list[Any] | None:
    """Return the images of a call as a flat list, None for anything but one image or a list of them."""
    kind = part("PIL.Image", "Image")
    flat = [images] if isinstance(images, kind) else list(images) if isinstance(images, (list, tuple)) else []
    if not flat or not all(isinstance(image, kind) for image in flat):
        return None
    return [image.convert("RGB") if convert and image.mode != "RGB" else image for image in flat]


def loaded(image: Any, timeout: Any) -> Any:
    """Return what ``load_image`` of Transformers returns."""
    upright = isinstance(image, part("PIL.Image", "Image")) and image.mode == "RGB"
    if not upright or image.getexif().get(0x0112, 1) != 1:
        image = part("transformers.image_utils", "load_image")(image, timeout=timeout)  # else it would only copy the image
    return image


def opens_quietly(images: list[Any]) -> bool:
    """Whether ``loaded`` runs only code of Pillow for these images. Other code may change what somebody asked about before."""
    kind = part("PIL.Image", "Image")
    usual = getattr(kind.getexif, "__globals__", {}).get("__name__") == kind.__module__
    return usual and all(type(image) is kind and "getexif" not in vars(image) for image in images)


def first_parameter(module: Any) -> Any:
    """Return what ``next(module.parameters(), None)`` does, without a list of all layers for it."""
    for param in module._parameters.values():
        if param is not None:
            return param
    for child in module._modules.values():
        param = None if child is None else first_parameter(child)
        if param is not None:
            return param
    return None


def dtype_of(pipe: Any) -> Any:
    """``pipe.dtype``, which Transformers takes from the first parameter with a floating type."""
    model = pipe.model
    if getattr(type(model), "dtype", None) is part("transformers.modeling_utils", "PreTrainedModel").dtype:
        param = first_parameter(model)
        if param is not None and param.is_floating_point():
            return param.dtype
    return pipe.dtype


_OF_PYTHON = ("PyList_New", "PyList_SetItem", "Py_IncRef", "Py_DecRef")


class _Interpreter(ctypes.Structure):
    """tfphoto::Interpreter in tf_lists.h."""

    _fields_ = [*((name, ctypes.c_void_p) for name in _OF_PYTHON), ("items", ctypes.c_int64), ("counted", ctypes.c_int64)]


def _has_plain_objects() -> bool:
    """Whether objects have the layout of CPython: the count of their references, their type, and what is their own."""
    return sys.implementation.name == "cpython" and not sysconfig.get_config_var("Py_GIL_DISABLED")


def _items_of_a_list() -> int:
    """How many bytes behind the start of a list the address of its items is, 0 where it is not where CPython has it."""
    things = [object(), object(), object()]
    count, kind, size, items, _room = (ctypes.c_size_t * 5).from_address(id(things)) if _has_plain_objects() else (0,) * 5
    if size != len(things) or kind != id(list) or not items:
        return 0
    return 24 if [*(ctypes.c_size_t * 3).from_address(items)] == [id(thing) for thing in things] else 0


def _immortality() -> Callable[[int], Any] | None:
    """What makes the object at an address immortal (PEP 683). None where the interpreter does not know that, as before Python 3.12."""
    if sys.version_info < (3, 12) or not _has_plain_objects():
        return None
    for name in ("PyUnstable_SetImmortal", "_Py_SetImmortalUntracked"):  # from Python 3.15 on, and in 3.14
        function = getattr(ctypes.PyDLL(None), name, None)
        if function is not None:
            function.argtypes, function.restype = [ctypes.c_void_p], ctypes.c_int if name.startswith("PyUnstable") else None
            return cast(Callable[[int], Any], function)
    return lambda address: setattr(ctypes.c_uint32.from_address(address), "value", 0xFFFFFFFF)


def _never_counted(floats: Any) -> bool:
    """Make the objects of this array immortal, so that nobody writes to them for a reference. False where references still count."""
    make = _immortality()
    if make is None:
        return False
    for address in (ctypes.c_size_t * len(floats)).from_address(floats.ctypes.data):
        make(address)
    one = floats[len(floats) // 2]
    before = sys.getrefcount(one)
    many = [one] * 100
    during = sys.getrefcount(one)
    del many
    return before == during == sys.getrefcount(one)


class HalvesToLists:
    """``values.tolist()`` of a contiguous FP16 array with at least one dimension.

    ``makes`` is the function of the library that makes the lists (``tfphoto::list_of``), and ``writes`` one that writes the numbers into
    lists that exist already (``tfphoto::rows_of``).
    """

    def __init__(self, library: Any, makes: str, writes: str | None = None) -> None:
        keeps = ctypes.PyDLL(makes, handle=library._handle)  # the lock of the interpreter, during a call
        self._make = getattr(keeps, makes)
        self._make.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        self._make.restype = ctypes.py_object
        # Every FP16 number as a Python float. A list that points at these is made sooner than one with floats of its own.
        with np.errstate(invalid="ignore"):  # some of them are no numbers
            self._floats = np.arange(1 << 16, dtype=np.uint16).view(np.float16).astype(np.float64).astype(object)
        functions = (ctypes.cast(getattr(ctypes.pythonapi, name), ctypes.c_void_p).value for name in _OF_PYTHON)
        self._python = _Interpreter(*functions, _items_of_a_list(), not _never_counted(self._floats))
        self._write = getattr(keeps, writes) if writes and self._python.items and not self._python.counted else None
        if self._write is not None:
            self._write.argtypes = [*self._make.argtypes, ctypes.py_object]
            self._write.restype = ctypes.c_int

    def __call__(self, values: np.ndarray) -> Any:
        return self._make(*self._of(values))

    def _of(self, values: np.ndarray) -> tuple[Any, ...]:
        shape = (ctypes.c_int64 * values.ndim)(*values.shape)
        return ctypes.byref(self._python), self._floats.ctypes.data, values.ctypes.data, shape, values.ndim

    def ahead(self, shape: tuple[int, ...]) -> Any:
        """Lists of this shape for ``write``, None where it cannot write into any.

        Most of what large lists cost is their new memory, which can be had before the numbers are there.
        """
        if self._write is None:
            return None
        zero = self._floats[0]

        def nested(size: int, *inner: int) -> list[Any]:
            return [nested(*inner) for _ in range(size)] if inner else [zero] * size

        return nested(*shape)

    def write(self, lists: Any, values: np.ndarray) -> Any:
        """The same as a call, in ``lists`` that ``ahead`` made for the shape of the array and that nobody else has seen."""
        return lists if self._write is not None and self._write(*self._of(values), lists) else self(values)


def best_labels(logits: Any, names: Any, top_k: int) -> list[Any] | None:
    """Return the best labels of every row by softmax, without a dict for each of the others. None where a score is not a number."""
    scores = part("transformers.pipelines.image_classification", "softmax")(logits.to(torch_module().float32).numpy())
    last, best = max(scores.shape[1] - top_k, 0), []
    for row in scores:
        ordered = row.copy()
        ordered.partition(last)
        edge = ordered[last]
        if edge != edge:  # a sum that is not a number leaves none in its row
            return None
        found = (row >= edge).nonzero()[0]  # more than top_k where scores are equal
        # Equal scores keep their order, as in the original.
        ranked = sorted(zip(row[found].tolist(), found.tolist(), strict=True), key=lambda x: -x[0])[:top_k]
        best.append([{"label": names[k], "score": score} for score, k in ranked])
    return best
