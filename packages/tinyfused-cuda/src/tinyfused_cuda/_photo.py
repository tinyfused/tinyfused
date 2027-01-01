# SPDX-License-Identifier: MIT
"""The image processors of Transformers on the card of an attached model, and the pipelines that call them.

The kernels make the pixels of a processor with the same bits, as ``tinyfused_runtime._photo_plan`` describes it.
"""

from __future__ import annotations

import os
import struct
import sys
import threading
import weakref
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext, suppress
from functools import cache, partial, wraps
from itertools import islice
from typing import Any, NamedTuple

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime import _photo_shared as _shared
from tinyfused_runtime import _release_trial
from tinyfused_runtime._dropin_shared import none_if_full
from tinyfused_runtime._photo_files import AHEAD, ahead, load_all
from tinyfused_runtime._photo_plan import (
    LARGEST,
    PROCESSORS,
    TIMM,
    TORCH_CARD,
    Plan,
    as_images,
    dtype_of,
    loaded,
    normalized,
    opens_quietly,
    pack,
    part,
    shapes_of,
)

from . import _dropin
from ._dropin import (
    _InstanceRoute,
    accelerator_failed,
    count_accelerated,
    disabled,
)

_SCORES = struct.Struct("=4Q8i")  # tfphoto::Scores
_MASKS = struct.Struct("=3Q2q")  # tfphoto::Masks

torch_module = cache(_dropin.torch_module)
_inner = _shared.inner_model


def _batch_feature() -> Any:
    return part("transformers.feature_extraction_utils", "BatchFeature")


class _Card(NamedTuple):
    """An attached model whose engine can take photos."""

    native: Any
    clip: Any
    param: Any
    record: dict[str, Any]
    engine: str = "vit"
    start: Callable[[Any, Any], None] | None = None


_cards: weakref.WeakKeyDictionary[Any, _Card] = weakref.WeakKeyDictionary()
_state = threading.local()


def attach(model: Any, native: Any, param: Any, record: dict[str, Any], start: Any = None) -> None:
    """Let the image processors use the engine of this model."""
    if getattr(native, "has_photo", False) and param is not None:
        record["images"] = {"card": 0, "original": 0}
        _cards[model] = _Card(native, native._clip, param, record, start=start)


def attach_other(engine: str) -> Callable[..., None]:
    """What an engine without photos of its own calls with every model that it got."""

    def attached(model: Any, record: dict[str, Any], ahead: Any = None) -> None:
        param = next(model.parameters(), None)
        if param is not None:
            record["images"] = {"card": 0, "original": 0}
            _cards[model] = _Card(
                _Shared(), None, param, record, engine, None if ahead is None else ahead.start
            )

    return attached


class _Shared:
    """Shared photo-kernel handle opened lazily on first use."""

    _lock = threading.Lock()
    _native: Any = None
    _failed = False
    has_photo = True

    @property
    def _handle(self) -> Any:
        cls = _Shared
        with cls._lock:
            if cls._native is None and not cls._failed:
                try:
                    cls._native = part("tinyfused_cuda.engines.vit", "Photos")()
                except (ImportError, OSError, RuntimeError):
                    cls._failed = True
        return None if cls._native is None else cls._native._handle

    def photo(self, calls: bytes) -> bool:
        native = self._native
        return native is not None and bool(native.photo(calls))

    def classes(self, call: bytes) -> bool:
        native = self._native
        if native is None:
            return False
        native.classes(call)
        return True

    def masks(self, calls: bytes, count: int) -> bool:
        native = self._native
        if native is None:
            return False
        native.masks(calls, count)
        return True

    @staticmethod
    def close() -> None:
        with _Shared._lock:
            native, _Shared._native, _Shared._failed = _Shared._native, None, False
        if native is not None:
            native.close()


def detach(engine: str) -> None:
    """Forget the models of this engine, and what was found out about the processors."""
    _shared.detach_engine(_cards, engine, "engine")
    _kept.clear()
    if all(card.engine == "vit" for card in _cards.values()):
        _Shared.close()


@contextmanager
def _original() -> Iterator[None]:
    """Keep the calls of this thread on the original."""
    before, _state.original = getattr(_state, "original", False), True
    try:
        yield
    finally:
        _state.original = before


def _here() -> bool:
    if not _cards or getattr(_state, "original", False) or _release_trial.watched():
        return False
    torch = torch_module()
    return not (
        torch.cuda._is_in_bad_fork()
        or torch.utils.data.get_worker_info() is not None
        or torch.compiler.is_compiling()
    )


def _usable(model: Any, card: _Card) -> bool:
    return bool(_shared.usable_record(model, card.record, card.engine, disabled) and card.param.is_cuda and card.param.device.index == 0 and card.native._handle)


def _card(engine: str | None = None) -> _Card | None:
    if not _here():
        return None
    return next(
        (card for model, card in list(_cards.items()) if engine in (None, card.engine) and _usable(model, card)),
        None,
    )


def _plan(processor: Any, card: _Card, device: Any = None) -> Plan | None:
    return _shared.cached_plan(
        processor,
        lambda tried, image: _pixels(tried, processor, [image], card, torch_module().float32),
        device=device,
        cards=("cuda", "cuda:0"),
        original=_original,
    )


def _pixels(
    plan: Plan, processor: Any, images: list[Any], card: _Card, dtype: Any, room: Any = None
) -> Any:
    torch = torch_module()
    shapes = shapes_of(plan, images)
    if shapes is None:
        return None
    try:
        load_all(images)
        if plan.by == TORCH_CARD:
            return _resized_by_torch(plan, processor, images, shapes, card, dtype)
        out = _room(len(images), plan.crop or shapes[0], card, dtype) if room is None else room
        return out.to(dtype) if _fill(plan, [(images, shapes, out)], card) else None
    except (torch.cuda.OutOfMemoryError, ValueError) as exc:
        card.record["images"]["last_error"] = str(exc)
        return None


def _room(images: int, size: tuple[int, int], card: _Card, dtype: Any) -> Any:
    torch = torch_module()
    return torch.empty(
        (images, 3, *size),
        device=card.param.device,
        dtype=torch.float16 if dtype is torch.float16 else torch.float32,
    )


def _fill(
    plan: Plan, parts: list[tuple[list[Any], list[tuple[int, int]], Any]], card: _Card
) -> bool:
    torch = torch_module()
    stream = part("tinyfused_cuda.engines.text_enc", "_raw_cuda_stream")(torch, parts[0][2].device)
    packed = [
        pack(plan, images, shapes, out, half=out.dtype is torch.float16, stream=stream)
        for images, shapes, out in parts
    ]
    return bool(card.native.photo(b"".join(calls for calls, _owners in packed)))


def _resized_by_torch(
    plan: Plan, processor: Any, images: list[Any], shapes: list[tuple[int, int]], card: _Card, dtype: Any
) -> Any:
    torch = torch_module()
    groups: dict[tuple[int, int], list[int]] = {}
    for at, image in enumerate(images):
        groups.setdefault((image.height, image.width), []).append(at)
    raw = [
        torch.empty((len(members), 3, *size), device=card.param.device, dtype=torch.float32)
        for size, members in groups.items()
    ]
    if not _fill(
        plan,
        [([images[i] for i in members], [size] * len(members), x) for (size, members), x in zip(groups.items(), raw, strict=True)],
        card,
    ):
        return None
    done: list[Any] = [None] * len(images)
    try:
        for members in groups.values():
            x = _as_torch_resizes(plan, processor, raw.pop(0), shapes[members[0]])
            for row, i in enumerate(members):
                done[i] = x[row]
        return (x if len(groups) == 1 else torch.stack(done)).to(dtype)
    except Exception as exc:
        accelerator_failed(card.record, exc, "photos")


def _as_torch_resizes(plan: Plan, processor: Any, x: Any, size: tuple[int, int]) -> Any:
    if size != tuple(x.shape[2:]):
        mode = "bicubic" if plan.filter == 3 else "bilinear"
        x = torch_module().nn.functional.interpolate(
            x, size=list(size), mode=mode, align_corners=False, antialias=True
        )
        x = (x.clamp_(min=0, max=255) if mode == "bicubic" else x).round_()
    if plan.crop:
        top = plan.before(size[0] - plan.crop[0])
        left = plan.before(size[1] - plan.crop[1])
        x = x[..., top : top + plan.crop[0], left : left + plan.crop[1]]
    return normalized(processor, x)


def _count(card: _Card, kind: str, images: int) -> None:
    card.record["images"][kind] += images


_LAZY: Any = None
_waiting: weakref.WeakValueDictionary[int, Any] = weakref.WeakValueDictionary()
_MOST_WAITING = 256 << 20


class _OnCard:
    """A ``BatchFeature`` whose pixels stay on the card until ``.to(...)`` or ``.data``."""

    def __init__(self, data: dict[str, Any], pixels: Any) -> None:
        rest = {key: value for key, value in data.items() if key != "pixel_values"}
        self.__dict__.update(_batch_feature()().__dict__)
        self.__dict__.pop("data", None)
        self.__dict__["_photo"] = (rest, list(data), pixels, torch_module().cuda.current_stream(pixels.device))
        _waiting[id(self)] = self

    def _settle(self, *args: Any, **kwargs: Any) -> Any:
        plain = _batch_feature()
        rest, order, pixels, stream = self.__dict__.pop("_photo")
        _waiting.pop(id(self), None)
        self.__class__ = plain
        if args or kwargs:
            if stream != torch_module().cuda.current_stream(pixels.device):
                stream.synchronize()
            rest = plain(rest).to(*args, **kwargs).data
            pixels = pixels.to(*args, **kwargs)
        else:
            pixels = pixels.cpu()
        self.__dict__["data"] = {key: pixels if key == "pixel_values" else rest[key] for key in order}
        return self

    @property
    def data(self) -> Any:
        return self._settle().data

    @data.setter
    def data(self, value: Any) -> None:
        self._settle().data = value

    def to(self, *args: Any, **kwargs: Any) -> Any:
        torch = torch_module()
        device = kwargs.get("device", args[0] if args and not isinstance(args[0], torch.dtype) else None)
        if device is None and (args or kwargs):
            rest, order, pixels, stream = self.__dict__["_photo"]
            rest = _batch_feature()(rest).to(*args, **kwargs).data
            self.__dict__["_photo"] = (rest, order, pixels.to(*args, **kwargs), stream)
            return self
        if isinstance(device, int) or (isinstance(device, (str, torch.device)) and torch.device(device).type == "cuda"):
            return self._settle(*args, **kwargs)
        return self._settle().to(*args, **kwargs)

    def __copy__(self) -> Any:
        return self._settle().__copy__()

    def __reduce_ex__(self, protocol: Any) -> Any:
        return self._settle().__reduce_ex__(protocol)


def _lazy_features() -> Any:
    global _LAZY
    if _LAZY is None:
        parts = {key: value for key, value in vars(_OnCard).items() if key not in ("__dict__", "__weakref__")}
        _LAZY = type("OnCard", (_batch_feature(),), parts)
        if hasattr(os, "register_at_fork"):
            os.register_at_fork(before=_settle_all)
    return _LAZY


def _settle_all() -> None:
    for features in list(_waiting.values()):
        features._settle()


def _features(data: dict[str, Any], pixels: Any) -> Any:
    features = _lazy_features()(data, pixels)
    waiting = [item.__dict__["_photo"][2] for item in list(_waiting.values())]
    if sum(x.numel() * x.element_size() for x in waiting) > _MOST_WAITING:
        features._settle()
    return features


def _wanted_preprocess_kwargs(processor: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    default = ("data_format", "channels_first")
    wanted = {key: value for key, value in kwargs.items() if value is not None and (key, value) != default}
    if type(processor).__name__ == TIMM:
        wanted.setdefault("return_tensors", "pt")
    return wanted


def _try_preprocess_pixels(
    processor: Any, images: Any, card: _Card, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[Plan | None, Any]:
    wanted = _wanted_preprocess_kwargs(processor, kwargs)
    if args or wanted.keys() - {"device"} != {"return_tensors"} or wanted["return_tensors"] != "pt":
        return None, None
    plan = _plan(processor, card, wanted.get("device"))
    flat = None if plan is None else as_images(images, bool(getattr(processor, "do_convert_rgb", False)))
    if plan is None or flat is None:
        return plan, None
    return plan, _pixels(plan, processor, flat, card, torch_module().float32)


def preprocess(original: Callable[..., Any]) -> Callable[..., Any]:
    """``preprocess`` of an image processor."""

    @wraps(original)
    def run(self: Any, images: Any, *args: Any, **kwargs: Any) -> Any:
        card = _card()
        if card is None:
            return original(self, images, *args, **kwargs)
        plan, pixels = _try_preprocess_pixels(self, images, card, args, kwargs)
        if plan is None or pixels is None:
            _count(card, "original", len(images) if isinstance(images, (list, tuple)) else 1)
            with _original():
                return original(self, images, *args, **kwargs)
        _count(card, "card", len(pixels))
        if plan.by == TORCH_CARD:
            return _batch_feature()({"pixel_values": pixels})
        box = getattr(_state, "box", None)
        if box is not None and not box:
            box.extend((torch_module().empty(0), pixels))
            return _batch_feature()({"pixel_values": box[0]})
        return _features({"pixel_values": None}, pixels)

    return run


def processor_call(original: Callable[..., Any]) -> Callable[..., Any]:
    """The call of a processor of images and texts: its result keeps the pixels on the card too."""

    @wraps(original)
    def run(self: Any, *args: Any, **kwargs: Any) -> Any:
        if _card() is None or getattr(_state, "box", None) is not None:
            return original(self, *args, **kwargs)
        box: list[Any] = []
        _state.box = box
        try:
            result = original(self, *args, **kwargs)
        finally:
            _state.box = None
        if not box:
            return result
        if type(result) is _batch_feature() and result.data.get("pixel_values") is box[0]:
            return _features(result.data, box[1])
        with _original():
            return original(self, *args, **kwargs)

    return run


class _Texts:
    """The tokens of the labels of one pipeline call, made when they are needed and once."""

    def __init__(self, tokenizer: Any, labels: Any, template: str) -> None:
        self.tokenizer, self.labels, self.template = tokenizer, labels, template
        self._tokens: Any = None

    def strings(self) -> list[str]:
        return [self.template.format(x) for x in self.labels]

    def tokens(self) -> Any:
        if self._tokens is None:
            self._tokens = self.tokenizer(self.strings(), return_tensors="pt", padding=True)
        return self._tokens


class _Call:
    """What a pipeline does with one call, with the pixels on the card all the way."""

    _only_pixels = False
    _sized = False

    @classmethod
    def _accepts(cls, pipe: Any, model: Any, card: _Card, preprocess_params: Any) -> bool:
        del pipe, model, card, preprocess_params
        return True

    def __init__(self, pipe: Any, card: _Card, plan: Plan, dtype: Any) -> None:
        self._pipe, self._card, self._plan = pipe, card, plan
        try:
            self._model_ref: Any = weakref.ref(pipe.model)
        except TypeError:
            model = pipe.model
            self._model_ref = lambda _m=model: _m
        self._dtype = dtype
        self._made = False
        self._early = False
        self._fresh = False
        self._after: dict[str, Any] | None = None

    def _now(self, params: dict[str, Any]) -> _Call | None:
        fresh, self._fresh = self._fresh, False
        return self if fresh else _call_of(self._pipe, params)

    @staticmethod
    def _can_begin(model: Any, inner: Any) -> bool:
        if (
            not _shared.is_active_route(inner, "forward", _InstanceRoute)
            or model._forward_pre_hooks
            or inner._forward_pre_hooks
            or torch_module().nn.modules.module._global_forward_pre_hooks
        ):
            return False
        if model is inner:
            return True
        return not (
            "forward" in vars(model)
            or model.config.output_hidden_states
            or model.config.output_attentions
        )

    def _begin(self, pixels: Any) -> None:
        start, model = self._card.start, self._pipe.model
        if start is None:
            return
        inner = _inner(model)
        if not self._can_begin(model, inner):
            return
        with self._placement(), self._pipe.get_inference_context()():
            start(inner, pixels)

    def _is_the_same(self) -> bool:
        now = _call_of(self._pipe, {})
        return type(now) is type(self) and now._card is self._card and now._plan is self._plan and now._dtype is self._dtype

    def _live(self) -> bool:
        model = self._model_ref()
        return _here() and model is not None and self._pipe.model is model and _usable(_inner(model), self._card)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._pipe, name)

    def _placement(self) -> Any:
        return (
            nullcontext()
            if torch_module().cuda.current_device() == self._card.param.device.index
            else self._pipe.device_placement()
        )

    def _init_room(self, count: int) -> Any:
        if self._plan.fixed is None or self._plan.by == TORCH_CARD:
            return None
        with suppress(torch_module().cuda.OutOfMemoryError):
            return _room(count, self._plan.fixed, self._card, self._dtype)
        return None

    def _fill_room_chunk(
        self, given_slice: list[Any], some: list[Any], opened: list[Any], room: Any, at: int
    ) -> tuple[list[Any], Any]:
        if room is None:
            return opened, None
        if _pixels(self._plan, self._pipe.image_processor, opened, self._card, room.dtype, room[at : at + len(some)]) is None:
            return opened, None
        if not self._sized:
            opened = [
                file if type(file) is str and file is not image else done
                for file, image, done in zip(given_slice, some, opened, strict=False)
            ]
        return opened, room

    def _open(self, given: list[Any], coming: Iterator[Any], timeout: Any) -> tuple[list[Any], Any]:
        images, quiet, room = list[Any](), True, self._init_room(len(given))
        while (at := len(images)) < len(given):
            step = len(given) - at if room is None else min(AHEAD, len(given) - at)
            some = list(islice(coming, step))
            quiet = opens_quietly(given[at : at + len(some)]) and quiet
            load_all(some)
            opened = [loaded(image, timeout) for image in some]
            opened, room = self._fill_room_chunk(given[at:], some, opened, room, at)
            images += opened
        self._fresh = same = quiet or self._is_the_same()
        if room is not None or not same:
            return images, room.to(self._dtype) if same else None
        return images, _pixels(self._plan, self._pipe.image_processor, images, self._card, self._dtype)

    @staticmethod
    def _assemble_batch(items: list[Any], pixels: Any, collate: Callable[[list[Any]], Any] | None) -> Any:
        if pixels is None:
            return items[0] if collate is None else collate(items)
        if collate is None:
            items[0]["pixel_values"] = pixels
            return items[0]
        return {key: pixels if key == "pixel_values" else [item[key] for item in items] for key in items[0]}

    def batch(
        self, given: list[Any], coming: Iterator[Any], params: Any, collate: Callable[[list[Any]], Any] | None
    ) -> Any:
        short = self._only_pixels and params.keys() <= {"timeout"}
        if short and collate is None:
            return {"pixel_values": self._single(self, next(coming), params.get("timeout"))}
        images, pixels = self._open(given, coming, params.get("timeout"))
        if self._early and pixels is not None:
            self._begin(pixels)
        if short and pixels is not None:
            _count(self._card, "card", len(images))
            return {"pixel_values": pixels}
        self._made = pixels is not None
        try:
            items = [self.preprocess(image, **params) for image in images]
        finally:
            self._made = False
        if pixels is not None:
            _count(self._card, "card", len(images))
        return self._assemble_batch(items, pixels, collate)

    def results(self, outputs: Any, size: int, params: Any) -> Iterator[Any]:
        yield from _shared.iter_pipeline_outputs(outputs, size, self.postprocess, params)

    def _photo(self, image: Any, timeout: Any, early: bool = False) -> Any:
        if self._made:
            return None
        pipe, card, quiet = self._pipe, self._card, opens_quietly([image])
        image = loaded(image, timeout)
        same = quiet or self._is_the_same()
        make = partial(_pixels, self._plan, pipe.image_processor, [image], card, self._dtype)
        pixels = none_if_full(make) if same else None
        _count(card, "original" if pixels is None else "card", 1)
        if pixels is None:
            with _original():
                pixels = pipe.image_processor(images=[image], return_tensors="pt").to(
                    self._dtype if same else pipe.dtype
                )["pixel_values"]
            pixels = pixels.to(pipe.device)
        if early and same:
            none_if_full(partial(self._begin, pixels))  # the model is asked again, and then has the original
        return pixels

    def _single(self, live: _Call, image: Any, timeout: Any) -> Any:
        return live._photo(image, timeout, self._early)

    def _preprocess_pixels_only(self, image: Any, timeout: Any = None) -> Any:
        if not self._made:
            live = self._now({} if timeout is None else {"timeout": timeout})
            if live is None:
                return (
                    self._pipe.preprocess(image)
                    if timeout is None
                    else self._pipe.preprocess(image, timeout=timeout)
                )
            return _batch_feature()({"pixel_values": self._single(live, image, timeout)})
        return _batch_feature()({"pixel_values": None})


class _Classification(_Call):
    _only_pixels = True
    _labels: Any = None

    def preprocess(self, image: Any, timeout: Any = None) -> Any:
        return self._preprocess_pixels_only(image, timeout)

    def forward(self, model_inputs: Any, **params: Any) -> Any:
        if not self._live():
            return self._pipe.forward(model_inputs, **params)
        pipe = self._pipe
        with self._placement(), pipe.get_inference_context()():
            if type(model_inputs) is not dict:
                model_inputs = pipe._ensure_tensor_on_device(model_inputs, device=pipe.device)
            outputs = pipe._forward(model_inputs, **params)
            self._labels = _shared.single_label_names(pipe.model.config)
            return {"logits": outputs["logits"].cpu()}

    def _best(self, logits: Any, function_to_apply: Any = None, top_k: Any = 5) -> list[Any] | None:
        return _shared.best_classification_rows(
            logits, self._labels, top_k, function_to_apply=function_to_apply
        )

    def postprocess(self, model_outputs: Any, **params: Any) -> Any:
        if not self._live():
            return self._pipe.postprocess(model_outputs, **params)
        best = self._best(model_outputs["logits"], **params)
        return self._pipe.postprocess(model_outputs, **params) if best is None or len(best) != 1 else best[0]

    def results(self, outputs: Any, size: int, params: Any) -> Iterator[Any]:
        best = self._best(outputs["logits"], **params)
        return super().results(outputs, size, params) if best is None else iter(best)


_MANY, _MOST = 1 << 16, 1 << 23


class _Features(_Call):
    _only_pixels = True
    _ready: Any = None

    @classmethod
    def _accepts(cls, pipe: Any, model: Any, card: _Card, preprocess_params: Any) -> bool:
        del pipe, model, card
        return bool(preprocess_params.keys() <= {"timeout"})

    def preprocess(self, image: Any, timeout: Any = None) -> Any:
        return self._preprocess_pixels_only(image, timeout)

    def _maybe_prepare_lists(self, torch: Any, outputs: Any) -> None:
        after = self._after
        rows: Any = None if after is None or after.get("pool") or after.get("return_tensors") else outputs[0]
        if type(rows) is torch.Tensor and rows.dtype is torch.float16 and rows.ndim == 3 and _MANY <= rows.numel() <= _MOST:
            self._ready = self._lists().ahead((len(rows), 1, *rows.shape[1:]))

    def forward(self, model_inputs: Any, **params: Any) -> Any:
        if not self._live():
            return self._pipe.forward(model_inputs, **params)
        pipe, torch = self._pipe, torch_module()
        with self._placement(), pipe.get_inference_context()():
            if type(model_inputs) is not dict:
                model_inputs = pipe._ensure_tensor_on_device(model_inputs, device=pipe.device)
            outputs = pipe._forward(model_inputs, **params)
            self._maybe_prepare_lists(torch, outputs)
            return pipe._ensure_tensor_on_device(outputs, device=torch.device("cpu"))

    @staticmethod
    def _lists() -> Any:
        return part("tinyfused_cuda.engines.vit", "halves_to_lists")()

    def _filled(self, rows: Any) -> Any:
        ready, self._ready = self._ready, None
        torch = torch_module()
        if ready is None or type(rows) is not torch.Tensor or rows.device.type != "cpu" or rows.dtype is not torch.float16 or not len(rows):
            return None
        return self._lists().write(ready, rows.detach()[:, None].contiguous().numpy())

    @staticmethod
    def _is_fast_fp16_rows(torch: Any, rows: Any) -> bool:
        return bool(
            type(rows) is torch.Tensor
            and rows.device.type == "cpu"
            and rows.dtype is torch.float16
            and rows.numel() >= 1 << 14
        )

    def postprocess(self, model_outputs: Any, pool: Any = None, return_tensors: Any = False) -> Any:
        if not self._live():
            return self._pipe.postprocess(model_outputs, pool=pool, return_tensors=return_tensors)
        torch = torch_module()
        rows: Any = None if pool or return_tensors else model_outputs[0]
        if not self._is_fast_fp16_rows(torch, rows):
            return self._pipe.postprocess(model_outputs, pool=pool, return_tensors=return_tensors)
        filled = self._filled(rows) if len(rows) == 1 else None
        return self._lists()(rows.detach().contiguous().numpy()) if filled is None else filled[0]

    def results(self, outputs: Any, size: int, params: Any) -> Iterator[Any]:
        filled = self._filled(outputs[0]) if size > 1 and self._live() else None
        return super().results(outputs, size, params) if filled is None else iter(filled)


class _Kept:
    """Host memory pool for segmentation masks."""

    _LIMIT = 64 << 20

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._all: list[Any] = []
        self._works = sys.implementation.name == "cpython" and getattr(sys, "_is_gil_enabled", lambda: True)()

    def take(self, size: int) -> Any:
        with self._lock:
            for at in range(len(self._all)):
                if size <= self._all[at].size <= 2 * size and sys.getrefcount(self._all[at]) == 2:
                    self._all.append(self._all.pop(at))
                    return self._all[-1][:size]
            new = np.empty(size, dtype=np.uint8)
            if self._works and 1 << 16 <= size <= self._LIMIT // 4:
                self._all.append(new)
                while sum(x.size for x in self._all) > self._LIMIT:
                    del self._all[0]
            return new[:]

    def clear(self) -> None:
        with self._lock:
            self._all.clear()


_kept = _Kept()


class _Segmentation(_Call):
    """Classes of pixels kept on the card until class indices are copied to host."""

    _sized = True

    @classmethod
    def _accepts(cls, pipe: Any, model: Any, card: _Card, preprocess_params: Any) -> bool:
        return (
            type(model).__name__ == "SegformerForSemanticSegmentation"
            and type(pipe.image_processor).__name__ in PROCESSORS
            and preprocess_params.keys() <= {"timeout", "subtask"}
            and preprocess_params.get("subtask") in (None, "semantic")
            and "post_process_semantic_segmentation" not in vars(pipe.image_processor)
            and not model._forward_hooks
            and hasattr(card.native, "classes")
        )

    def preprocess(self, image: Any, subtask: Any = None, timeout: Any = None) -> Any:
        params = {k: v for k, v in (("subtask", subtask), ("timeout", timeout)) if v is not None}
        if not self._made:
            live = self._now(params)
            if live is None:
                return self._pipe.preprocess(image, **params)
            image = loaded(image, timeout)
            return _batch_feature()(
                {"pixel_values": self._single(live, image, None), "target_size": [(image.height, image.width)]}
            )
        image = loaded(image, timeout)
        return _batch_feature()({"pixel_values": None, "target_size": [(image.height, image.width)]})

    def forward(self, model_inputs: Any, **params: Any) -> Any:
        if not self._live():
            return self._pipe.forward(model_inputs, **params)
        pipe, torch = self._pipe, torch_module()
        with self._placement(), pipe.get_inference_context()():
            outputs = pipe._forward(pipe._ensure_tensor_on_device(model_inputs, device=pipe.device), **params)
            sizes = [size[0] if isinstance(size, list) else size for size in outputs["target_size"]]
            found = self._classes(outputs["logits"], sizes)
            if found is None:
                return pipe._ensure_tensor_on_device(outputs, device=torch.device("cpu"))
            host = [torch.empty(x.shape, dtype=torch.uint8, device="cpu", pin_memory=True) for x in found]
            for here, there in zip(host, found, strict=True):
                here.copy_(there, non_blocking=True)
            torch.cuda.current_stream(pipe.device).synchronize()
            return {"found": [x.numpy() for x in host], "target_size": outputs["target_size"]}

    def _classes(self, logits: Any, sizes: list[tuple[int, int]]) -> list[Any] | None:
        torch = torch_module()
        if (
            logits.ndim != 4
            or logits.dtype not in (torch.float16, torch.float32)
            or not 1 <= logits.shape[1] <= 256
            or len(logits) != len(sizes)
        ):
            return None
        _, classes, h, w = logits.shape
        if max(h, w, *(max(size) for size in sizes)) > LARGEST:
            return None
        logits, wide, half = logits.contiguous(), (classes + 3) & ~3, logits.dtype is torch.float16
        stream = torch.cuda.current_stream(logits.device).cuda_stream
        step = classes * h * w * logits.element_size()
        done = []
        try:
            turned = torch.empty(h * w * wide, dtype=logits.dtype, device=logits.device)
            for i, (out_h, out_w) in enumerate(sizes):
                out = torch.empty(256 + out_h * out_w, dtype=torch.uint8, device=logits.device)
                at = logits.data_ptr() + i * step
                if not self._card.native.classes(
                    _SCORES.pack(at, turned.data_ptr(), out.data_ptr(), stream, classes, wide, h, w, out_h, out_w, half, 0)
                ):
                    return None
                done.append(out)
        except (torch.cuda.OutOfMemoryError, ValueError) as exc:
            self._card.record["images"]["last_error"] = str(exc)
            return None
        return done

    def postprocess(self, model_outputs: Any, **params: Any) -> Any:
        if "found" not in model_outputs:
            return self._pipe.postprocess(model_outputs, **params)
        return self._masks(model_outputs["found"], model_outputs["target_size"])[0]

    def results(self, outputs: Any, size: int, params: Any) -> Iterator[Any]:
        if "found" not in outputs or size == 1:
            return super().results(outputs, size, params)
        return iter(self._masks(outputs["found"], [at[0] for at in outputs["target_size"]]))

    def _masks(self, found: list[Any], sizes: list[tuple[int, int]]) -> list[Any]:
        names = self._pipe.model.config.id2label
        calls, done = [], []
        for item, (height, width) in zip(found, sizes, strict=True):
            labels, area = np.flatnonzero(item[:256]).astype(np.uint8), height * width
            masks = _kept.take(len(labels) * area).reshape(len(labels), area)
            calls.append(_MASKS.pack(item.ctypes.data + 256, labels.ctypes.data, masks.ctypes.data, area, len(labels)))
            done.append((labels, masks, (width, height)))
        if not self._card.native.masks(b"".join(calls), len(calls)):
            for item, (labels, masks, _) in zip(found, done, strict=True):
                np.multiply(item[256:] == labels[:, None], 255, out=masks, dtype=np.uint8)
        return [_shared.build_segment_dicts(names, labels, masks, size) for labels, masks, size in done]


_STAGED = 32 << 20


def _to_host(results: list[Any], stream: Any) -> list[Any]:
    empty, waiting, held, done = torch_module().empty, deque(), 0, []

    def take() -> int:
        here, there = waiting.popleft()
        there.synchronize()
        done.append(here.clone())
        return int(here.nbytes)

    for result in results:
        while waiting and held + result.nbytes > _STAGED:
            held -= take()
        here = empty(result.shape, dtype=result.dtype, pin_memory=True)
        here.copy_(result, non_blocking=True)
        waiting.append((here, stream.record_event()))
        held += result.nbytes
    while waiting:
        take()
    return done


class _Depth(_Call):
    """Depth of pixels enlarged and quantized on the card."""

    _sized = True

    @classmethod
    def _accepts(cls, pipe: Any, model: Any, card: _Card, preprocess_params: Any) -> bool:
        del card
        return (
            type(model).__name__ == "DepthAnythingForDepthEstimation"
            and type(pipe.image_processor).__name__ in PROCESSORS
            and preprocess_params.keys() <= {"timeout"}
            and "post_process_depth_estimation" not in vars(pipe.image_processor)
        )

    def preprocess(self, image: Any, timeout: Any = None) -> Any:
        params = {} if timeout is None else {"timeout": timeout}
        if not self._made:
            live = self._now(params)
            if live is None:
                return self._pipe.preprocess(image, **params)
            image = loaded(image, timeout)
            return _batch_feature()({"pixel_values": self._single(live, image, None), "target_size": image.size[::-1]})
        image = loaded(image, timeout)
        return _batch_feature()({"pixel_values": None, "target_size": image.size[::-1]})

    def forward(self, model_inputs: Any, **params: Any) -> Any:
        if not self._live():
            return self._pipe.forward(model_inputs, **params)
        pipe, torch = self._pipe, torch_module()
        with self._placement(), pipe.get_inference_context()():
            outputs = pipe._forward(pipe._ensure_tensor_on_device(model_inputs, device=pipe.device), **params)
            maps, sizes = outputs["predicted_depth"], outputs["target_size"]
            sizes = [sizes] if isinstance(sizes, tuple) else sizes
            if maps.ndim != 3 or maps.dtype not in (torch.float16, torch.float32) or len(maps) != len(sizes):
                return pipe._ensure_tensor_on_device(outputs, device=torch.device("cpu"))
            done = []
            for depth, size in zip(maps, sizes, strict=True):
                large = torch.nn.functional.interpolate(
                    depth[None, None].float(), size=size, mode="bicubic", align_corners=False
                ).squeeze().to(maps.dtype)
                low, high = large.aminmax()
                done += large, ((large - low) / (high - low) * 255).to(torch.uint8)
            done = _to_host(done, torch.cuda.current_stream(pipe.device))
            return {"depth": list(zip(done[::2], done[1::2], strict=True))}

    def postprocess(self, model_outputs: Any, **params: Any) -> Any:
        if "depth" not in model_outputs:
            return self._pipe.postprocess(model_outputs, **params)
        found = model_outputs["depth"]
        large, grey = found[0] if isinstance(found, list) else found
        return {"predicted_depth": large, "depth": part("PIL.Image", "fromarray")(grey.numpy())}


class _ZeroShot(_Call):
    @classmethod
    def _accepts(cls, pipe: Any, model: Any, card: _Card, preprocess_params: Any) -> bool:
        return (
            card.clip is not None
            and pipe.tokenizer is not None
            and preprocess_params.keys() <= {"candidate_labels", "hypothesis_template", "timeout"}
            and type(vars(model).get("forward")) is _InstanceRoute
            and not model._forward_hooks
            and not model._forward_pre_hooks
        )

    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self._dtype = torch_module().float32

    def preprocess(
        self, image: Any, candidate_labels: Any = None,
        hypothesis_template: str = "This is a photo of {}.", timeout: Any = None,
    ) -> Any:
        params: dict[str, Any] = {}
        if candidate_labels is not None:
            params["candidate_labels"] = candidate_labels
        if hypothesis_template != "This is a photo of {}.":
            params["hypothesis_template"] = hypothesis_template
        if timeout is not None:
            params["timeout"] = timeout
        pixels = None
        if not self._made:
            live = self._now(params)
            if live is None:
                return self._pipe.preprocess(image, **params)
            pixels = live._photo(image, timeout)
        snap = (
            (candidate_labels,)
            if isinstance(candidate_labels, str)
            else (tuple(candidate_labels) if candidate_labels is not None else ())
        )
        texts = _Texts(self._pipe.tokenizer, snap, hypothesis_template)
        return _batch_feature()({"pixel_values": pixels, "candidate_labels": candidate_labels, "text_inputs": [texts]})

    def forward(self, model_inputs: Any, **params: Any) -> Any:
        pipe = self._pipe
        labels, pixels, raw_texts = (model_inputs[key] for key in ("candidate_labels", "pixel_values", "text_inputs"))
        first = raw_texts[0] if isinstance(raw_texts, (list, tuple)) and raw_texts else None
        if isinstance(first, (list, tuple)) and first:
            first = first[0]
        if not isinstance(first, _Texts):
            return pipe.forward(model_inputs, **params)
        texts = first
        if not self._live():
            inputs = {"pixel_values": pixels.to(pipe.dtype), "candidate_labels": labels, "text_inputs": [texts.tokens()]}
            return pipe.forward(inputs, **params)
        with self._placement(), pipe.get_inference_context()():
            logits = None if params else self._logits(pixels, texts)
        if logits is None:
            inputs = {"pixel_values": pixels.to(pipe.dtype), "candidate_labels": labels, "text_inputs": [texts.tokens()]}
            return pipe.forward(inputs, **params)
        return {"candidate_labels": labels, "logits": logits.cpu()}

    def _sure(self, strings: list[str]) -> bool:
        tokenizer, room = self._pipe.tokenizer, self._card.clip.positions - 2
        return (
            type(tokenizer).__name__ in ("CLIPTokenizerFast", "CLIPTokenizer")
            and type(tokenizer).__module__.startswith("transformers.models.")
            and tokenizer.is_fast
            and tokenizer.padding_side == "right"
            and tokenizer.model_input_names == ["input_ids", "attention_mask"]
            and all(text.isascii() and len(text) <= room for text in strings)
        )

    @staticmethod
    def _valid_ids(torch: Any, clip: Any, ids: Any) -> bool:
        return (
            type(ids) is torch.Tensor
            and ids.ndim == 2
            and ids.dtype in (torch.int32, torch.int64)
            and 0 < ids.shape[1] <= clip.positions
            and 0 < ids.shape[0] <= 512
            and not (getattr(ids, "is_neg", None) and ids.is_neg())
        )

    @staticmethod
    def _mask_cpu_valid(mask: Any) -> bool:
        if not (hasattr(mask, "ne") and getattr(getattr(mask, "device", None), "type", None) == "cpu"):
            return True
        nz = mask.ne(0)
        return not (
            (mask.ne(0) & mask.ne(1)).any().item()
            or (nz.ndim == 2 and nz.shape[1] > 1 and (~nz[:, :-1] & nz[:, 1:]).any().item())
            or (nz.ndim == 2 and not nz.any(dim=1).all().item())
        )

    @classmethod
    def _valid_mask(cls, torch: Any, clip: Any, ids: Any, mask: Any) -> bool:
        if (
            type(mask) is not torch.Tensor
            or mask.shape != ids.shape
            or mask.dtype not in clip.codes
            or (getattr(mask, "is_neg", None) and mask.is_neg())
        ):
            return False
        return cls._mask_cpu_valid(mask)

    def _tokens(self, texts: _Texts) -> tuple[Any, Any] | None:
        torch, clip = torch_module(), self._card.clip
        tokens = dict(texts.tokens())
        if tokens.keys() != {"input_ids", "attention_mask"}:
            return None
        ids, mask = tokens["input_ids"], tokens["attention_mask"]
        if not self._valid_ids(torch, clip, ids) or not self._valid_mask(torch, clip, ids, mask):
            return None
        return ids, mask

    def _run_text_tokens(
        self, torch: Any, clip: Any, pixels: Any, strings: list[str],
        kept: Any, same: bool, begun: Any, tokens: tuple[Any, Any], wide: Any,
    ) -> tuple[Any, Any, bool]:
        ids, mask = tokens
        if same and torch.equal(ids, kept[1]) and torch.equal(mask, kept[2]):
            begun = begun or clip(pixels, normalize=True, exact=True, dtype=wide, check_text=True, count=False)
            return begun, kept[3], True
        device = self._card.param.device
        out = clip(None if begun else pixels, ids.to(device), mask.to(device), normalize=True, exact=True, dtype=wide, count=False)
        if out is None:
            return begun, None, False
        text = out[3]
        clip.kept_texts = (strings, ids.clone(), mask.clone(), text)
        return begun or out, text, True

    def _maybe_begin_pixels(
        self, clip: Any, pixels: Any, strings: list[str], same: bool, wide: Any
    ) -> tuple[bool, Any]:
        if not (same and self._sure(strings)):
            return True, None
        begun = clip(pixels, normalize=True, exact=True, dtype=wide, check_text=True, count=False)
        return begun is not None, begun

    def _logits_blocked(self, torch: Any, pixels: Any) -> bool:
        return bool(
            torch.is_autocast_enabled()
            or (getattr(pixels, "is_neg", None) and pixels.is_neg())
        )

    def _logits(self, pixels: Any, texts: _Texts) -> Any:
        torch = torch_module()
        if self._logits_blocked(torch, pixels):
            return None
        clip, wide, strings = self._card.clip, torch.float32, texts.strings()
        kept = clip.kept_texts
        same = kept is not None and kept[0] == strings
        proceed, begun = self._maybe_begin_pixels(clip, pixels, strings, same, wide)
        if not proceed:
            return None
        tokens = self._tokens(texts)
        text, ok = None, False
        if tokens is not None:
            begun, text, ok = self._run_text_tokens(torch, clip, pixels, strings, kept, same, begun, tokens, wide)
        if not ok and begun is not None:
            accelerator_failed(self._card.record, RuntimeError("the tokenizer changed during the call"), "vit clip")
        if not ok or begun is None:
            return None
        count_accelerated(self._card.record)
        return (text @ begun[0].t() * self._pipe.model.logit_scale.to(wide).exp()).t()


_TASKS = {
    "ZeroShotImageClassificationPipeline": _ZeroShot,
    "ImageClassificationPipeline": _Classification,
    "ImageFeatureExtractionPipeline": _Features,
    "ImageSegmentationPipeline": _Segmentation,
    "DepthEstimationPipeline": _Depth,
}


def _is_at(device: Any, place: Any) -> bool:
    if device == place:
        return True
    index = torch_module().cuda.current_device() if device.type == "cuda" and device.index is None else device.index
    return (device.type, index) == (place.type, place.index)


_OWN_PIPE_METHODS = ("preprocess", "forward", "_forward", "postprocess", "_ensure_tensor_on_device")


def _eligible_card(pipe: Any) -> tuple[Any, _Card] | None:
    if not _here() or type(pipe).__name__ not in _TASKS or not type(pipe).__module__.startswith("transformers.pipelines."):
        return None
    model = pipe.model
    inner = _inner(model)
    card = _cards.get(inner)
    if (
        card is None
        or not _usable(inner, card)
        or getattr(pipe, "framework", "pt") != "pt"
        or not _is_at(pipe.device, card.param.device)
        or any(name in vars(pipe) for name in _OWN_PIPE_METHODS)
    ):
        return None
    return model, card


def _call_of(pipe: Any, preprocess_params: Any) -> _Call | None:
    found = _eligible_card(pipe)
    if found is None:
        return None
    model, card = found
    task = _TASKS[type(pipe).__name__]
    if not task._accepts(pipe, model, card, preprocess_params):
        return None
    dtype = dtype_of(pipe)
    if not dtype.is_floating_point:
        return None
    plan = _plan(pipe.image_processor, card)
    return None if plan is None else task(pipe, card, plan, dtype)


class _Batches:
    """What the iterators of a pipeline make of a list of images."""

    def __init__(self, call: _Call, images: list[Any], size: int, original: Callable[..., Any], *params: Any) -> None:
        self._call, self._images, self._size, self._original, self._params = call, images, size, original, params

    def _collate(self, items: list[Any]) -> Any:
        return _shared.collate_batch(self._call._pipe, items)

    def __len__(self) -> int:
        return -(-len(self._images) // self._size)

    def _fallback_rest(self, pipe: Any, at: int, seeded: bool) -> Iterator[Any]:
        before, forward, after = self._params
        if not seeded or not (hasattr(pipe, "forward") and hasattr(pipe, "postprocess")):
            yield from self._original(pipe, self._images[at:], 0, self._size, before, forward, after)
            return
        for rem in range(at, len(self._images), self._size):
            yield from _shared.run_original_batch(
                pipe, self._images[rem : rem + self._size], self._size, self._params
            )

    def __iter__(self) -> Iterator[Any]:
        torch, pipe = torch_module(), self._call._pipe
        before, forward, after = self._params
        seeded, coming = False, ahead(self._images)
        for at in range(0, len(self._images), self._size):
            live = _call_of(pipe, before)
            if live is None:
                yield from self._fallback_rest(pipe, at, seeded)
                return
            if not seeded:
                _shared.seed_dataloader_rng(torch)
                seeded = True
            live._early, live._after = not forward, after
            outputs = none_if_full(partial(self._outputs, live, self._images[at : at + self._size], coming))
            if outputs is None:
                yield from self._fallback_rest(pipe, at, seeded)
                return
            yield from live.results(outputs, self._size, after)

    def _outputs(self, live: _Call, images: list[Any], coming: Any) -> Any:
        before, forward, _ = self._params
        return live.forward(live.batch(images, coming, before, None if self._size == 1 else self._collate), **forward)


def run_single(original: Callable[..., Any]) -> Callable[..., Any]:
    """``run_single`` of a pipeline: one image."""

    @wraps(original)
    def run(self: Any, inputs: Any, preprocess_params: Any, forward_params: Any, postprocess_params: Any) -> Any:
        call = _call_of(self, preprocess_params)
        if call is not None:
            call._early, call._fresh, call._after = not forward_params, True, postprocess_params
        return original(self if call is None else call, inputs, preprocess_params, forward_params, postprocess_params)

    return run


def _is_batchable_list(inputs: Any, batch_size: Any) -> bool:
    return type(inputs) is list and bool(inputs) and type(batch_size) is int and batch_size > 0


def get_iterator(original: Callable[..., Any]) -> Callable[..., Any]:
    """``get_iterator`` of a pipeline: a list, a dataset or a generator of images."""

    @wraps(original)
    def run(
        self: Any, inputs: Any, num_workers: int, batch_size: int,
        preprocess_params: Any, forward_params: Any, postprocess_params: Any,
    ) -> Any:
        call = None if num_workers else _call_of(self, preprocess_params)
        if call is not None and _is_batchable_list(inputs, batch_size):
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            return _Batches(call, inputs, batch_size, original, preprocess_params, forward_params, postprocess_params)
        if call is not None:
            call._early = batch_size == 1 and not forward_params
        return original(
            self if call is None else call, inputs, num_workers, batch_size,
            preprocess_params, forward_params, postprocess_params,
        )

    return run


def targets(*models: str) -> tuple[tuple[str, str, str, Callable[..., Any]], ...]:
    """What ``ModelPatches.install`` has to wrap for an engine whose models have the image processors of ``models``."""
    return (
        *(("transformers", f"{model}ImageProcessor{kind}", "preprocess", preprocess) for model in models for kind in ("", "Fast", "Pil")),
        *([("transformers", "CLIPProcessor", "__call__", processor_call)] if "CLIP" in models else []),
        *_shared.pipeline_targets(_TASKS, run_single, get_iterator),
    )
