# SPDX-License-Identifier: MIT
"""Lists of texts for ``pipeline("text-classification")`` and ``pipeline("token-classification")`` of Transformers.

The original cuts one text at a time into tokens. Without a ``batch_size`` its network also gets one text at a time, and the
host then works longer on a text than the GPU.

Here the texts of a group are cut together and go to the network together, also where the call names no size. The kernels
leave out the padding, so a text has the same answer in a group as alone, apart from rounding. The pipeline itself makes
each answer from the scores of its text. A list that the kernels would not get goes to the original.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Iterator
from functools import wraps
from itertools import chain
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from . import _release_trial
from ._photo_plan import written_in

_CLASSES, _TOKENS = "TextClassificationPipeline", "TokenClassificationPipeline"
_STEPS = ("preprocess", "forward", "_forward", "postprocess", "_ensure_tensor_on_device")
_OURS = ("transformers", "tinyfused_runtime", "tinyfused_cuda", "tinyfused_metal")
_FILL = {"attention_mask": 0, "token_type_ids": 0, "special_tokens_mask": 1}
GROUP, ROOM = 32, 4096  # texts and tokens that go to the network at once where the call names no size, as in ``encode``


def _is_known(function: Any) -> bool:
    """Whether Transformers wrote this function, and we what is wrapped around it, if anything."""
    while function is not None:
        if written_in(function) not in _OURS:
            return False
        function = getattr(function, "__wrapped__", None)
    return True


def _longest(model: Any) -> int:
    """Return how many tokens a text can have in a call of the text engine now, 0 where the engine gets no call."""
    engine = getattr(vars(model).get("_tinyfused_text_enc"), "native", None)
    accepts = getattr(vars(model).get("forward"), "accepts", None)
    if engine is None or accepts is None or not accepts() or model._forward_hooks or model._forward_pre_hooks:
        return 0
    return int(engine.max_seq_len)


def _has_usual_tokenizer(tokenizer: Any) -> bool:
    return bool(
        getattr(tokenizer, "is_fast", False)
        and type(tokenizer).__module__.startswith("transformers.")
        and not vars(tokenizer).keys() & {"__call__", "_encode_plus", "_batch_encode_plus"}
        and tokenizer.padding_side == "right"
        and tokenizer.pad_token_id is not None
        and _FILL.keys() | {"input_ids"} >= set(tokenizer.model_input_names)
    )


def _options(pipe: Any, given: dict[str, Any]) -> dict[str, Any] | None:
    """Return what the pipeline gives its tokenizer besides a text, None for a call that needs more than that."""
    if type(pipe).__name__ == _TOKENS:
        if any(value is not None and value is not False for value in given.values()):
            return None
        return {"truncation": pipe.tokenizer.model_max_length > 0, "return_special_tokens_mask": True, "return_offsets_mapping": True}
    # Padding to the longest of one text is no padding.
    if not given.keys() <= {"truncation", "max_length", "padding"} or given.get("padding") not in (None, False, True, "longest"):
        return None
    return {name: value for name, value in given.items() if name != "padding"}


def is_usual(pipe: Any, *steps: str) -> bool:
    """Whether nobody changed this pipeline and the text engine gets the calls of its model. ``steps`` are methods that not all have."""
    kind, steps = type(pipe), (*_STEPS, *steps)
    return (
        not _release_trial.watched()  # it compares every call of the model with the original
        and kind.__module__.startswith("transformers.pipelines.")
        and getattr(pipe, "framework", "pt") == "pt"
        and not vars(pipe).keys() & set(steps)
        and all(_is_known(getattr(kind, name)) for name in steps)
        and _has_usual_tokenizer(pipe.tokenizer)
        and _longest(pipe.model) > 0
    )


def _plan(pipe: Any, before: dict[str, Any], forward: dict[str, Any]) -> dict[str, Any] | None:
    """Return the options for the tokenizer if the texts can go to the network together, None if the original has to work."""
    return _options(pipe, before) if not forward and is_usual(pipe) else None


def token_ids(pipe: Any, rows: list[Any], options: dict[str, Any]) -> tuple[Any, list[int]] | None:
    """Return what the tokenizer makes of texts or pairs, and how many tokens each has. None where one of them needs the original."""
    made = pipe.tokenizer(rows, **options)
    lengths = [len(ids) for ids in made["input_ids"]]
    if not min(lengths) or max(lengths) > min(pipe.tokenizer.model_max_length, _longest(pipe.model)):
        return None
    return made, lengths


def parts(lengths: list[int], room: float, most: float = math.inf) -> Iterator[slice]:
    """Cut a group so that no part has more than ``room`` tokens or ``most`` rows. A part has one row at least."""
    start = tokens = 0
    for i, length in enumerate(lengths):
        if i > start and (tokens + length > room or i - start >= most):
            yield slice(start, i)
            start, tokens = i, 0
        tokens += length
    yield slice(start, len(lengths))


def padded(pipe: Any, made: Any, lengths: list[int], at: slice) -> dict[str, Any]:
    """Return the tensors for some rows of what the tokenizer made."""
    import torch

    lengths = lengths[at]
    real = np.arange(max(lengths)) < np.array(lengths)[:, None]
    fill, batch = {**_FILL, "input_ids": pipe.tokenizer.pad_token_id}, {}
    for name in made.keys() & fill.keys():
        block = np.full(real.shape, fill[name], np.int64)
        block[real] = np.fromiter(chain.from_iterable(made[name][at]), np.int64, sum(lengths))
        batch[name] = torch.from_numpy(block)
    return batch


def _group(pipe: Any, texts: list[str], options: dict[str, Any], after: dict[str, Any], room: float) -> list[Any] | None:
    """Return the answers for some texts, None where one of them needs the original. That is known before the network runs."""
    if (found := token_ids(pipe, texts, options)) is None:
        return None
    (made, lengths), answers = found, list[Any]()
    for at in parts(lengths, room):
        batch, special = padded(pipe, made, lengths, at), None
        if type(pipe).__name__ == _TOKENS:
            special = batch.pop("special_tokens_mask")
            batch = {**batch, "special_tokens_mask": None, "sentence": None, "is_last": True}
        scores = pipe.forward(batch)["logits"]
        for row, i in enumerate(range(at.start, at.stop)):
            if special is None:
                answers.append(pipe.postprocess({"logits": scores[row : row + 1]}, **after))
                continue
            one = {"logits": scores[row : row + 1, : lengths[i]], "special_tokens_mask": special[row : row + 1, : lengths[i]]}
            one |= {"sentence": texts[i], "is_last": True, **{name: made[name][i : i + 1] for name in ("input_ids", "offset_mapping")}}
            answers.append(pipe.postprocess([one], **after))
    return answers


def in_groups(original: Any, pipe: Any, inputs: list[Any], size: int, answer: Callable[[list[Any]], list[Any] | None], *rest: Any) -> Any:
    """Yield the answers for a list. ``answer`` returns those of a group, None where the original has to work."""
    import torch

    torch.empty((), dtype=torch.int64).random_()  # the data loader draws a number, and those after it should stay the same
    for start in range(0, len(inputs), size):
        group = inputs[start : start + size]
        found = answer(group)
        if found is None:
            state = torch.get_rng_state()
            found = list(original(pipe, group, *rest))
            torch.set_rng_state(state)
        yield from found


def get_iterator(original: Callable[..., Any]) -> Callable[..., Any]:
    """``get_iterator`` of a pipeline: a list of texts."""

    @wraps(original)
    def run(self: Any, inputs: Any, num_workers: int, batch_size: int, before: Any, forward: Any, after: Any) -> Any:
        def answer(texts: list[str]) -> list[Any] | None:
            options = _plan(self, before, forward)
            return None if options is None else _group(self, texts, options, after, ROOM if batch_size == 1 else math.inf)

        plain = type(inputs) is list and len(inputs) > 1 and not num_workers and all(type(x) is str for x in inputs)
        if not plain or type(batch_size) is not int or batch_size < 1 or _plan(self, before, forward) is None:
            return original(self, inputs, num_workers, batch_size, before, forward, after)
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # as the original does
        size = batch_size if batch_size > 1 else GROUP
        return in_groups(original, self, inputs, size, answer, num_workers, batch_size, before, forward, after)

    return run


def targets() -> tuple[tuple[str, str, str, Callable[..., Any]], ...]:
    """Return what ``ModelPatches.install`` has to wrap."""
    return tuple(("transformers", name, "get_iterator", get_iterator) for name in (_CLASSES, _TOKENS))
