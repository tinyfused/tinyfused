# SPDX-License-Identifier: MIT
"""Labels of ``pipeline("zero-shot-classification")`` of Transformers.

The network reads a text once with every label. The original gives it these pairs one after another, so ten labels take ten
calls of the network and of everything around it. Here the pairs of a text go to the network together, and with a list of
texts those of several texts. The pipeline itself makes each answer from the scores of its pairs. A call that the kernels
would not get goes to the original.
"""

from __future__ import annotations

import inspect
import math
import os
from collections.abc import Callable
from functools import wraps
from typing import Any

from ._text_lists import ROOM, in_groups, is_usual, padded, parts, token_ids

_NAME = "ZeroShotClassificationPipeline"
_ROWS = 128  # pairs that go to the network at once where the call names no size


def _pairs(pipe: Any, texts: list[str], before: dict[str, Any], forward: dict[str, Any]) -> list[Any] | None:
    """Return these texts with the sentence of every label, None if the original has to work."""
    labels = before.get("candidate_labels")
    parser: Any = getattr(pipe, "_args_parser", None)
    if (
        forward
        or type(labels) is not list
        or not all(type(label) is str for label in labels)
        or not before.keys() <= {"candidate_labels", "hypothesis_template"}
        or not is_usual(pipe, "_parse_and_tokenize")
        or type(parser).__module__ != "transformers.pipelines.zero_shot_classification"
    ):
        return None
    template = before.get("hypothesis_template", inspect.signature(type(pipe).preprocess).parameters["hypothesis_template"].default)
    try:
        return [pair for text in texts for pair in parser(text, labels, template)[0]]
    except Exception:  # noqa: BLE001 - such as a template without a place for the label. The original says it
        return None


def _group(pipe: Any, texts: list[str], pairs: list[Any], labels: list[str], after: dict[str, Any], limits: tuple[float, float]) -> Any:
    """Return the answers for some texts, None where one of their pairs needs the original. That is known before the network runs."""
    import torch

    try:
        found = token_ids(pipe, pairs, {"add_special_tokens": True, "truncation": "only_first"})
    except Exception:  # noqa: BLE001 - the sentence of a label is too long by itself. The original does not cut the pair then
        return None
    if found is None:
        return None
    made, lengths = found
    rest = {"candidate_label": None, "sequence": None, "is_last": True}
    scores = torch.cat([pipe.forward({**padded(pipe, made, lengths, at), **rest})["logits"] for at in parts(lengths, *limits)])
    last, answers = len(labels) - 1, []
    for text, own in zip(texts, scores.split(len(labels)), strict=True):
        rows = [
            {"candidate_label": label, "sequence": text, "is_last": i == last, "logits": own[i : i + 1]} for i, label in enumerate(labels)
        ]
        answers.append(pipe.postprocess(rows, **after))
    return answers


def get_iterator(original: Callable[..., Any]) -> Callable[..., Any]:
    """``get_iterator`` of the pipeline: a text or a list of texts."""

    @wraps(original)
    def run(self: Any, inputs: Any, num_workers: int, batch_size: int, before: Any, forward: Any, after: Any) -> Any:
        def answer(texts: list[str]) -> list[Any] | None:
            pairs = _pairs(self, texts, before, forward)
            return None if pairs is None else _group(self, texts, pairs, before["candidate_labels"], after, limits)

        plain = type(inputs) is list and inputs and not num_workers and all(type(x) is str for x in inputs)
        if not plain or type(batch_size) is not int or batch_size < 1 or _pairs(self, inputs, before, forward) is None:
            return original(self, inputs, num_workers, batch_size, before, forward, after)
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # as the original does
        limits = (ROOM, _ROWS) if batch_size == 1 else (math.inf, batch_size)
        size = max(1, int(limits[1]) // len(before["candidate_labels"]))
        return in_groups(original, self, inputs, size, answer, num_workers, batch_size, before, forward, after)

    return run


def targets() -> tuple[tuple[str, str, str, Callable[..., Any]], ...]:
    """Return what ``ModelPatches.install`` has to wrap."""
    return (("transformers", _NAME, "get_iterator", get_iterator),)
