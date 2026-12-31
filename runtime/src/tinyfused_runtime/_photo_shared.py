# SPDX-License-Identifier: MIT
"""Shared photo pipeline, plan lookup, collation, and output helpers for Metal and CUDA."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

from tinyfused_runtime._photo_plan import (
    Plan,
    best_labels,
    find_plan,
    forget,
    keep_plan,
    part,
    same_plan,
)


def inner_model(model: Any) -> Any:
    """The model that an engine may have got: timm inside its wrapper, or the model itself."""
    return (
        model._modules.get("timm_model", model)
        if type(model).__name__ == "TimmWrapperForImageClassification"
        else model
    )


def usable_record(
    model: Any,
    record: dict[str, Any],
    engine: str,
    disabled_fn: Callable[[tuple[str, ...]], bool],
) -> bool:
    """Whether ``model`` still carries ``record``, is active, and is not disabled."""
    return bool(
        vars(model).get("tinyfused") is record
        and record.get("active")
        and not disabled_fn((engine,))
    )


def detach_engine(registry: Any, engine: str, attr: str) -> None:
    """Remove all models belonging to ``engine`` from ``registry`` and forget cached plans."""
    for model, entry in list(registry.items()):
        if getattr(entry, attr) == engine:
            del registry[model]
    forget()


def cached_plan(
    processor: Any,
    make_pixels: Callable[[Plan, Any], Any],
    *,
    device: Any = None,
    cards: tuple[str, ...] = (),
    original: Any = None,
) -> Plan | None:
    """Look up or probe the photo plan for ``processor`` and cache default-device hits."""
    plan = same_plan(processor) if device is None else None
    if plan is None:
        kwargs: dict[str, Any] = (
            {"device": device, "cards": cards, "original": original}
            if device is not None or cards or original is not None
            else {}
        )
        key, plan = find_plan(processor, make_pixels, **kwargs)
        if plan is not None and device is None:
            keep_plan(processor, key, plan)
    return plan


def collate_batch(pipe: Any, items: list[Any]) -> Any:
    """Collate preprocessed pipeline items with Transformers' ``pad_collate_fn``."""
    other = pipe.feature_extractor if pipe.feature_extractor is not None else pipe.image_processor
    return part("transformers.pipelines.base", "pad_collate_fn")(pipe.tokenizer, other)(items)


def iter_pipeline_outputs(
    outputs: Any, size: int, postprocess: Callable[..., Any], after: dict[str, Any]
) -> Iterator[Any]:
    """Iterate batched pipeline outputs via ``PipelineIterator`` and postprocess each."""
    iterator_cls = part("transformers.pipelines.pt_utils", "PipelineIterator")
    for item in iterator_cls([outputs], lambda x: x, {}, loader_batch_size=size):
        yield postprocess(item, **after)


def seed_dataloader_rng(torch: Any) -> None:
    """Consume the single CPU RNG draw that PyTorch's DataLoader consumes."""
    torch.empty((), dtype=torch.int64, device="cpu").random_()


def single_label_names(config: Any) -> Any:
    """Return ``config.id2label`` if single-label classification with >1 classes, else None."""
    names = config.id2label
    if (
        config.problem_type in (None, "single_label_classification")
        and names is not None
        and len(names) > 1
    ):
        return names
    return None


def best_classification_rows(
    logits: Any, names: Any, top_k: Any, *, function_to_apply: Any = None
) -> list[Any] | None:
    """Fast top-k label selection when options and shapes match single-label classification."""
    if (
        function_to_apply is not None
        or type(top_k) is not int
        or top_k < 1
        or names is None
        or logits.ndim != 2
        or logits.shape[1] != len(names)
    ):
        return None
    return best_labels(logits, names, top_k)


def build_segment_dicts(
    names: Any, labels: Any, masks: Any, size: tuple[int, int]
) -> list[dict[str, Any]]:
    """Build Transformers semantic-segmentation result dicts from uint8 masks."""
    frombuffer = part("PIL.Image", "frombuffer")
    return [
        {"score": None, "label": names[k], "mask": frombuffer("L", size, mask, "raw", "L", 0, 1)}
        for k, mask in zip(labels.tolist(), masks, strict=True)
    ]


def is_active_route(model: Any, method: str, route_cls: type[Any]) -> bool:
    """Whether ``model`` has an active ``_InstanceRoute`` installed on ``method``."""
    route = vars(model).get(method)
    accepts = getattr(route, "accepts", None)
    return type(route) is route_cls and accepts is not None and bool(accepts())


def run_original_batch(
    pipe: Any, taken: list[Any], size: int, params: tuple[dict[str, Any], ...]
) -> Iterator[Any]:
    """Run Transformers' original preprocess/forward/postprocess on one batch."""
    before, forward, after = params
    items = [pipe.preprocess(item, **before) for item in taken]
    if size == 1:
        yield pipe.postprocess(pipe.forward(items[0], **forward), **after)
        return
    outputs = pipe.forward(collate_batch(pipe, items), **forward)
    yield from iter_pipeline_outputs(outputs, size, pipe.postprocess, after)


def pipeline_targets(
    pipelines: Any,
    run_single: Callable[..., Any],
    get_iterator: Callable[..., Any],
) -> tuple[tuple[str, str, str, Callable[..., Any]], ...]:
    """Build ``ModelPatches.install`` targets for ``run_single`` and ``get_iterator``."""
    return (
        *(("transformers", name, "run_single", run_single) for name in pipelines),
        *(("transformers", name, "get_iterator", get_iterator) for name in pipelines),
    )
