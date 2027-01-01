# SPDX-License-Identifier: MIT
"""The way of a photo through a pipeline of Transformers, without the GPU of PyTorch.

Pixels stay in host memory where host-thread kernels write them with the bits of the
processor (``tinyfused_runtime._photo_plan``), the Metal engine reads them there, and
results are produced directly from its output.
"""

from __future__ import annotations

import ctypes
import math
import os
import sys
from collections.abc import Callable, Iterator, Sized
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache, partial, wraps
from itertools import islice
from typing import Any, NamedTuple
from weakref import WeakKeyDictionary

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime import _photo_shared as _shared
from tinyfused_runtime import _release_trial
from tinyfused_runtime._dropin_shared import none_if_full
from tinyfused_runtime._photo_files import ahead, load_all
from tinyfused_runtime._photo_plan import (
    PROCESSORS,
    HalvesToLists,
    Plan,
    dtype_of,
    loaded,
    opens_quietly,
    pack,
    part,
    shapes_of,
    torch_module,
    written_in,
)

from ._dropin import _InstanceRoute, disabled


class _Engine(NamedTuple):
    """An attached model whose engine reads pixels from host memory."""

    name: str
    record: dict[str, Any]
    lib: Any
    ahead: Any
    param: Any
    wide: bool
    texts: Any
    shapes: dict[Any, tuple[int, ...]]


_engines: WeakKeyDictionary[Any, _Engine] = WeakKeyDictionary()
_process = os.getpid()
_OPEN = 1 << 24
_MANY, _MOST = 1 << 18, 1 << 23
_WORK = ctypes.CFUNCTYPE(None)
_inner = _shared.inner_model


@cache
def _bound(lib: Any) -> Any:
    """Every library of an engine has the kernels of the core."""
    lib.tf_metal_core_photos.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.tf_metal_core_photos.restype = ctypes.c_int
    lib.tf_metal_core_while_waiting.argtypes = [_WORK]
    lib.tf_metal_core_while_waiting.restype = None
    lib.tf_metal_core_read.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p]
    lib.tf_metal_core_read.restype = ctypes.c_int
    return lib


def attach_to(engine: str, library: Callable[[], Any], *, wide: bool = False, texts: Any = None) -> Callable[..., None]:
    """Return what an engine calls with every model that it got."""

    def attached(model: Any, record: dict[str, Any], ahead: Any) -> None:
        parameters = getattr(model, "parameters", None)
        param = None if parameters is None else next(parameters(), None)
        if param is not None:
            record["images"] = {"kernels": 0, "original": 0}
            _engines[model] = _Engine(engine, record, _bound(library()), ahead, param, wide, texts, {})

    return attached


def detach(engine: str) -> None:
    """Forget the models of this engine, and what was found out about the processors."""
    _shared.detach_engine(_engines, engine, "name")


def _here() -> bool:
    torch = torch_module()
    return bool(_engines) and os.getpid() == _process and torch.utils.data.get_worker_info() is None and not torch.compiler.is_compiling()


def _usable(model: Any, engine: _Engine) -> bool:
    return _shared.usable_record(model, engine.record, engine.name, disabled)


def _write(plan: Plan, images: list[Any], engine: _Engine, out: Any, half: int) -> bool:
    shapes = shapes_of(plan, images)
    if shapes is None:
        return False
    error = ctypes.create_string_buffer(256)
    try:
        calls, _owners = pack(plan, images, shapes, out, half=half)
        state = engine.lib.tf_metal_core_photos(calls, len(images), error, len(error))
    except ValueError as exc:
        state, error.value = -1, str(exc).encode()[:255]
    if state < 0:
        engine.record["images"]["last_error"] = error.value.decode(errors="replace")
    return bool(state == 0)


def _one(plan: Plan, image: Any, engine: _Engine) -> Any:
    torch = torch_module()
    out = None if plan.fixed is None else torch.empty((1, 3, *plan.fixed), dtype=torch.float32, device="cpu")
    return out if out is not None and _write(plan, [image], engine, out, 0) else None


def _plan(processor: Any, engine: _Engine) -> Plan | None:
    return _shared.cached_plan(processor, lambda tried, image: _one(tried, image, engine))


class _Task:
    """What a pipeline does with images, for one that nobody changed."""

    before = frozenset({"timeout"})
    exact = False

    def __init__(self, pipe: Any, params: tuple[dict[str, Any], ...], engine: _Engine, plan: Plan, size: tuple[int, int], dtype: Any) -> None:
        self.pipe, self.params, self.model = pipe, params, _inner(pipe.model)
        self.engine, self.plan, self.size, self.dtype = engine, plan, size, dtype

    @staticmethod
    def takes(pipe: Any, before: dict[str, Any], after: dict[str, Any]) -> bool:
        return True

    @staticmethod
    def calls(model: Any) -> bool:
        return _is_called_plainly(model)

    def answers(self, items: list[Any]) -> list[Any] | None:
        before, _, after = self.params
        ahead_runner, record = self.engine.ahead, self.engine.record["images"]
        form = (len(items), 3, *self.size), self.dtype, self.engine.param.device
        quiet = opens_quietly(items)
        with self.pipe.get_inference_context()():
            made = self._pixels(items, before.get("timeout"), form[0]) if ahead_runner.allows(self.model, *form) else None
            output = self._answer(made[0], *form[1:]) if made is not None and (quiet or self._is_the_same()) else None
        if made is None or output is None:
            record["original"] += len(items)
            return None
        record["kernels"] += len(items)
        return self.results(output, made[1], after)

    def _answer(self, pixels: Any, dtype: Any, device: Any) -> Any:
        return self.engine.ahead.answer(self.model, pixels, dtype, device)

    def _is_the_same(self) -> bool:
        now = _task_of(self.pipe, *self.params)
        return type(now) is type(self) and now.engine is self.engine and now.plan is self.plan and now.dtype is self.dtype

    def _flush_chunk(
        self,
        items: list[Any],
        given: list[Any],
        first: int,
        end: int,
        out: Any,
        half: int,
        is_last: bool,
    ) -> bool:
        if not _write(self.plan, items[first:end], self.engine, out[first:], half):
            return False
        if not is_last:
            items[first:end] = [
                opened if _is_address(src) else src
                for opened, src in zip(items[first:end], given[first:end], strict=True)
            ]
        return True

    def _pixels(self, items: list[Any], timeout: Any, shape: tuple[int, ...]) -> tuple[Any, list[tuple[int, int]]] | None:
        torch, wide = torch_module(), self.engine.wide
        half = 0 if self.dtype is torch.float32 or self.exact else 2 if wide else 1
        out = torch.empty(shape, dtype=torch.float16 if half == 1 else torch.float32, device="cpu")
        sizes: list[tuple[int, int]] = []
        first, given = 0, items[:]
        load_all(given)
        for i, item in enumerate(ahead(given)):
            items[i] = loaded(item, timeout)
            sizes.append(items[i].size[::-1])
            is_last = len(sizes) == len(items)
            if is_last or sum(h * w for h, w in sizes[first:]) >= _OPEN:
                if not self._flush_chunk(items, given, first, i + 1, out, half, is_last):
                    return None
                first = i + 1
        return out, sizes

    def results(self, output: Any, sizes: list[tuple[int, int]], after: dict[str, Any]) -> list[Any]:
        raise NotImplementedError


def _output(kind: str, logits: Any) -> Any:
    return part("transformers.modeling_outputs", kind)(logits=logits)


class _Classification(_Task):
    def results(self, output: Any, sizes: list[tuple[int, int]], after: dict[str, Any]) -> list[Any]:
        if after.keys() <= {"top_k"}:
            names = _shared.single_label_names(self.pipe.model.config)
            best = _shared.best_classification_rows(output, names, after.get("top_k", 5))
            if best is not None:
                return best
        return [self.pipe.postprocess(_output("ImageClassifierOutput", row[None]), **after) for row in output]


@cache
def _nested(lib: Any) -> HalvesToLists:
    return HalvesToLists(lib, "tf_metal_core_list", "tf_metal_core_write_lists")


@contextmanager
def _while_waiting(lib: Any, work: Callable[[], None]) -> Iterator[None]:
    raised: list[BaseException] = []

    def safely() -> None:
        try:
            work()
        except BaseException as error:
            raised.append(error)

    call = _WORK(safely)
    lib.tf_metal_core_while_waiting(call)
    try:
        yield
    finally:
        lib.tf_metal_core_while_waiting(_WORK())
    if raised:
        raise raised[0]


class _Features(_Task):
    _ready: Any = None

    @staticmethod
    def takes(pipe: Any, before: dict[str, Any], after: dict[str, Any]) -> bool:
        return not after.get("pool") and after.keys() <= {"pool", "return_tensors"}

    def results(self, output: Any, sizes: list[tuple[int, int]], after: dict[str, Any]) -> list[Any]:
        rows = [output[i : i + 1] for i in range(len(output))]
        if after.get("return_tensors"):
            return rows
        if output.dtype is not torch_module().float16:
            return [row.tolist() for row in rows]
        nested, ready, self._ready = _nested(self.engine.lib), self._ready, None
        if ready is not None:
            written: list[Any] = nested.write(ready, output[:, None].contiguous().numpy())
            return written
        return [nested(row.contiguous().numpy()) for row in rows]

    def _answer(self, pixels: Any, dtype: Any, device: Any) -> Any:
        shapes, form = self.engine.shapes, (*pixels.shape[1:], dtype)
        shape = len(pixels), 1, *shapes.get(form, (0,))
        if not _MANY <= math.prod(shape) <= _MOST or dtype is not torch_module().float16 or self.params[2].get("return_tensors"):
            output = super()._answer(pixels, dtype, device)
        else:

            def work() -> None:
                self._ready = _nested(self.engine.lib).ahead(shape)

            with _while_waiting(self.engine.lib, work):
                output = super()._answer(pixels, dtype, device)
        if output is not None:
            if len(shapes) > 99:
                shapes.clear()
            shapes[form] = tuple(output.shape[1:])
        return output


class _Segmentation(_Task):
    before = frozenset({"timeout", "subtask"})

    @staticmethod
    def takes(pipe: Any, before: dict[str, Any], after: dict[str, Any]) -> bool:
        return _finds_classes(pipe, after) and before.get("subtask") in (None, "semantic")

    def results(self, output: Any, sizes: list[tuple[int, int]], after: dict[str, Any]) -> list[Any]:
        rows = [_output("SemanticSegmenterOutput", output[i : i + 1]) for i in range(len(output))]
        for row, size in zip(rows, sizes, strict=True):
            row["target_size"] = [size]
        return [self.pipe.postprocess(row, **after) for row in rows]


def _number(lib: Any, one: Any) -> float:
    torch = torch_module()
    kind = {torch.float32: np.float32, torch.float16: np.float16}.get(one.dtype)
    if kind is not None and one.device.type == "mps":
        here = np.empty(1, kind)
        torch.mps.synchronize()
        if lib.tf_metal_core_read(one.untyped_storage().data_ptr(), one.storage_offset() * one.element_size(), here.nbytes, here.ctypes.data):
            return float(here[0])
    return float(one.item())


class _ZeroShot(_Task):
    before = frozenset({"timeout", "candidate_labels", "hypothesis_template"})
    exact = True

    @staticmethod
    def takes(pipe: Any, before: dict[str, Any], after: dict[str, Any]) -> bool:
        labels, template = before.get("candidate_labels"), before.get("hypothesis_template", "")
        return (
            _engines[pipe.model].texts is not None
            and not after
            and isinstance(labels, (list, tuple))
            and len(labels) > 0
            and all(type(x) is str for x in (template, *labels))
            and pipe.tokenizer is not None
        )

    @staticmethod
    def calls(model: Any) -> bool:
        return _only_compares(model)

    def _answer(self, pixels: Any, dtype: Any, device: Any) -> Any:
        before, encoder = self.params[0], self.engine.texts
        template = before.get("hypothesis_template", "This is a photo of {}.")
        tokens = self.pipe.tokenizer([template.format(x) for x in before["candidate_labels"]], return_tensors="pt", padding=True)
        texts = encoder.ask(self.model, tokens)
        if texts is None:
            return None

        def compare(images: Any) -> Any:
            alike = images / images.norm(dim=-1, keepdim=True) @ encoder.features(self.model, texts).T
            return alike * math.exp(_number(self.engine.lib, self.model.logit_scale))

        return self.engine.ahead.answer(self.model, pixels, dtype, device, compare)

    def results(self, output: Any, sizes: list[tuple[int, int]], after: dict[str, Any]) -> list[Any]:
        labels = self.params[0]["candidate_labels"]
        return [self.pipe.postprocess({"candidate_labels": labels, "logits": row[None]}) for row in output]


_TASKS = {
    "ZeroShotImageClassificationPipeline": _ZeroShot,
    "ImageClassificationPipeline": _Classification,
    "ImageFeatureExtractionPipeline": _Features,
    "ImageSegmentationPipeline": _Segmentation,
}
_STEPS = ("preprocess", "forward", "_forward", "postprocess", "_ensure_tensor_on_device", "get_inference_context")


def _is_changed(pipe: Any) -> bool:
    kind, own = type(pipe), vars(pipe)
    if written_in(getattr(sys.modules.get(kind.__module__), "load_image", None)) != "transformers":
        return True
    return any(name in own or written_in(getattr(kind, name, None)) not in ("transformers", "tinyfused_metal", "tinyfused_runtime") for name in _STEPS)


def _has_company(model: Any) -> bool:
    own = vars(model)
    return bool(model._forward_hooks or model._forward_pre_hooks or "_call_impl" in own or getattr(model, "_compiled_call_impl", None) is not None)


def _only_calls(wrapper: Any) -> bool:
    config = wrapper.config
    return bool("forward" not in vars(wrapper) and written_in(type(wrapper).forward) == "transformers" and config.return_dict and not config.output_hidden_states and not config.output_attentions)


def _is_ours(model: Any, method: str) -> bool:
    return _shared.is_active_route(model, method, _InstanceRoute)


def _is_called_plainly(model: Any) -> bool:
    inner = _inner(model)
    if not _is_ours(inner, "forward") or _has_company(inner):
        return False
    return inner is model or (not _has_company(model) and _only_calls(model))


def _only_compares(model: Any) -> bool:
    return bool(
        "forward" not in vars(model)
        and written_in(type(model).forward) == "transformers"
        and model.config.return_dict
        and _is_ours(model, "get_image_features")
        and _is_ours(model, "get_text_features")
        and not _has_company(model)
        and model.logit_scale.numel() == 1
    )


def _eligible_engine(pipe: Any, forward: dict[str, Any]) -> tuple[type[_Task], _Engine] | None:
    kind = _TASKS.get(type(pipe).__name__)
    if kind is None or forward or not type(pipe).__module__.startswith("transformers.pipelines."):
        return None
    if not _here() or _release_trial.watched():
        return None
    model = _inner(pipe.model)
    engine = _engines.get(model)
    if engine is None or not _usable(model, engine) or not pipe.device.type == engine.param.device.type == "mps":
        return None
    return kind, engine


def _task_of(pipe: Any, before: dict[str, Any], forward: dict[str, Any], after: dict[str, Any]) -> _Task | None:
    found = _eligible_engine(pipe, forward)
    if found is None:
        return None
    kind, engine = found
    if _is_changed(pipe) or not kind.calls(pipe.model) or not before.keys() <= kind.before or not kind.takes(pipe, before, after):
        return None
    dtype, torch = dtype_of(pipe), torch_module()
    plan = _plan(pipe.image_processor, engine) if dtype in (torch.float16, torch.float32) else None
    return None if plan is None or plan.fixed is None else kind(pipe, (before, forward, after), engine, plan, plan.fixed, dtype)


def _is_address(value: Any) -> bool:
    return isinstance(value, str) and value.startswith(("http://", "https://"))


def _is_image(value: Any) -> bool:
    return isinstance(value, (str, part("PIL.Image", "Image")))


class _Results:
    """What a pipeline makes of a list, a dataset or a generator of images."""

    def __init__(self, pipe: Any, inputs: Any, size: int, *params: dict[str, Any]) -> None:
        self._pipe, self._inputs, self._size, self._params = pipe, inputs, size, params

    def __len__(self) -> int:
        return -(-len(self._inputs) // self._size)

    def __iter__(self) -> Iterator[Any]:
        _shared.seed_dataloader_rng(torch_module())
        inputs, sized = self._inputs, isinstance(self._inputs, Sized)
        rest = map(inputs.__getitem__, range(len(inputs))) if sized else iter(inputs)
        if type(inputs) is list and self._size == 1:
            rest = ahead(inputs)
        while taken := list(islice(rest, self._size)):
            yield from self._batch(taken)

    def _batch(self, taken: list[Any]) -> Any:
        task = _task_of(self._pipe, *self._params) if all(map(_is_image, taken)) else None
        found = None if task is None else none_if_full(partial(task.answers, taken))
        return self._original(taken) if found is None else found

    def _original(self, taken: list[Any]) -> Iterator[Any]:
        yield from _shared.run_original_batch(self._pipe, taken, self._size, self._params)


_refused: ContextVar[Any] = ContextVar("tinyfused_photo_refused", default=None)


def run_single(original: Callable[..., Any]) -> Callable[..., Any]:
    """``run_single`` of a pipeline: one image."""

    @wraps(original)
    def run(self: Any, inputs: Any, preprocess_params: Any, forward_params: Any, postprocess_params: Any) -> Any:
        params, items = (preprocess_params, forward_params, postprocess_params), [inputs]
        task = _task_of(self, *params) if _refused.get() is not self and _is_image(inputs) else None
        found = None if task is None else none_if_full(partial(task.answers, items))
        if found is not None:
            return found[0]
        token = _refused.set(self)
        try:
            return original(self, items[0], *params)
        finally:
            _refused.reset(token)

    return run


def get_iterator(original: Callable[..., Any]) -> Callable[..., Any]:
    """``get_iterator`` of a pipeline: many images."""

    @wraps(original)
    def run(self: Any, inputs: Any, num_workers: int, batch_size: int, preprocess_params: Any, forward_params: Any, postprocess_params: Any) -> Any:
        params = preprocess_params, forward_params, postprocess_params
        if num_workers or type(batch_size) is not int or batch_size < 1 or _task_of(self, *params) is None:
            return original(self, inputs, num_workers, batch_size, *params)
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        return _Results(self, inputs, batch_size, *params)

    return run


_OPTIONS = frozenset({"subtask", "threshold", "mask_threshold", "overlap_mask_area_threshold"})
_OTHER_KINDS = ("post_process_panoptic_segmentation", "post_process_instance_segmentation")
_LARGEST = 1 << 14
_SMALL = 128


def _classes(lib: Any, scores: Any, height: int, width: int) -> np.ndarray | None:
    _, classes, h, w = scores.shape
    found = np.empty(256 + height * width, dtype=np.uint8)
    at = found.ctypes.data
    return None if lib.tf_segment_classes(scores.data_ptr(), classes, h, w, height, width, at, at + 256) else found


@cache
def agrees(lib: Any) -> bool:
    torch = torch_module()
    noise = torch.randn((1, 16, 61, 47), generator=torch.Generator("cpu").manual_seed(0), device="cpu")
    scores = (3 + 0.01 * noise).to(torch.float16)
    wanted = torch.nn.functional.interpolate(scores, size=(700, 900), mode="bilinear", align_corners=False)[0].argmax(0)
    found = _classes(lib, scores, 700, 900)
    return found is not None and np.array_equal(found[256:], wanted.numpy().ravel())


def _valid_seg_processor(processor: Any) -> bool:
    kind = type(processor)
    usual = getattr(kind, "post_process_semantic_segmentation", None)
    return (
        kind.__name__ in PROCESSORS
        and kind.__module__.startswith("transformers.models.segformer.")
        and written_in(usual) == "transformers"
        and "post_process_semantic_segmentation" not in vars(processor)
        and not any(hasattr(processor, name) for name in _OTHER_KINDS)
    )


def _finds_classes(pipe: Any, params: dict[str, Any]) -> bool:
    engine = _engines.get(pipe.model)
    return (
        engine is not None
        and os.getpid() == _process
        and _usable(pipe.model, engine)
        and params.keys() <= _OPTIONS
        and params.get("subtask") in (None, "semantic")
        and _valid_seg_processor(pipe.image_processor)
    )


def _valid_scores_tensor(torch: Any, logits: Any, sizes: Any) -> bool:
    return bool(
        type(logits) is torch.Tensor
        and logits.device.type == "cpu"
        and logits.dtype is torch.float16
        and logits.ndim == 4
        and len(logits) == 1
        and len(sizes) == 1
        and logits.is_contiguous()
    )


def _scores_of(outputs: Any) -> tuple[Any, int, int] | None:
    torch = torch_module()
    logits, sizes = outputs.get("logits"), outputs.get("target_size")
    if not _valid_scores_tensor(torch, logits, sizes):
        return None
    height, width = (int(x) for x in sizes[0])
    _, classes, h, w = logits.shape
    if not 1 <= classes <= 256 or h * w == 1 or max(h, w, height, width) > _LARGEST or height + width <= _SMALL:
        return None
    return logits, height, width


def _pictures(lib: Any, names: Any, scores: Any, height: int, width: int) -> list[dict[str, Any]] | None:
    found = _classes(lib, scores, height, width)
    if found is None:
        return None
    labels = np.flatnonzero(found[:256]).astype(np.uint8)
    masks = np.empty((len(labels), height * width), dtype=np.uint8)
    lib.tf_segment_masks(found.ctypes.data + 256, labels.ctypes.data, masks.ctypes.data, height * width, len(labels))
    return _shared.build_segment_dicts(names, labels, masks, (width, height))


def postprocess(original: Callable[..., Any]) -> Callable[..., Any]:
    """``ImageSegmentationPipeline.postprocess``."""

    @wraps(original)
    def run(pipe: Any, model_outputs: Any, *args: Any, **params: Any) -> Any:
        if not args and _finds_classes(pipe, params):
            form, lib = _scores_of(model_outputs), _engines[pipe.model].lib
            if form is not None and agrees(lib):
                pictures = _pictures(lib, pipe.model.config.id2label, *form)
                if pictures is not None:
                    return pictures
        return original(pipe, model_outputs, *args, **params)

    return run


def targets(*pipelines: str) -> tuple[tuple[str, str, str, Callable[..., Any]], ...]:
    """What ``ModelPatches.install`` has to wrap for an engine with models for these pipelines."""
    return (
        *([("transformers", "ImageSegmentationPipeline", "postprocess", postprocess)] if "ImageSegmentationPipeline" in pipelines else []),
        *_shared.pipeline_targets(pipelines, run_single, get_iterator),
    )
