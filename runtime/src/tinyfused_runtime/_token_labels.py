# SPDX-License-Identifier: MIT
"""``pipeline("token-classification")`` of Transformers without the work for tokens that its answer leaves out.

The original looks up the word, the place in the text and the label of every token, one token at a time in Python. Then it
drops those with the label "O", which are most tokens of a text. For a list of texts this takes longer than the network.

The original skips special tokens before it looks up anything. Here the tokens that it would drop for certain are marked
like these. The answer is made by the original from the others.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import wraps
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._photo_plan import written_in

_PIPELINE = "TokenClassificationPipeline"
_STEPS = ("gather_pre_entities", "aggregate", "group_entities", "group_sub_entities", "get_tag")
_CLEAR = 0.01  # the label with the best score by this much is also the one with the best probability after all rounding


def _dropped(names: Sequence[str], ignored: Sequence[str], groups: bool) -> Any:
    """Return which labels a token can have so that it is not in the answer, None if there are none or only such."""
    if groups:
        # Neighbours whose labels differ only in "B-" and "I-" are one group, which has the label of its first token.
        ignored = [name for name in ignored if [x.split("-", 1)[-1] for x in names].count(name) == names.count(name) == 1]
    found = np.array([name in ignored for name in names])
    return found if found.any() and not found.all() else None


def _marked(output: dict[str, Any], dropped: Any, groups: bool) -> dict[str, Any]:
    """Return this output of the network with the tokens marked as special that the answer leaves out."""
    import torch

    scores, special = output["logits"][0].float().numpy(), output["special_tokens_mask"]
    drop = scores[:, dropped].max(1) - scores[:, ~dropped].max(1) > _CLEAR
    drop &= special[0].numpy() == 0
    if groups:  # the first one of each run stays, so that what is on both sides of it does not become one group
        drop[1:] &= drop[:-1].copy()
        drop[:1] = False
    return {**output, "special_tokens_mask": special | torch.from_numpy(drop)[None].to(special.dtype)}


def postprocess(original: Callable[..., Any]) -> Callable[..., Any]:
    """``postprocess`` of the pipeline: the parts of one text."""

    @wraps(original)
    def run(self: Any, all_outputs: Any, *args: Any, **params: Any) -> Any:
        strategy = params.get("aggregation_strategy", "none")
        kind = getattr(strategy, "value", strategy)
        ignored = params.get("ignore_labels")
        ignored = ["O"] if ignored is None else ignored
        if not args and kind in ("none", "simple") and type(ignored) is type(all_outputs) is list and _is_unchanged(self):
            names = _names(self.model.config)
            dropped = _dropped(names, ignored, kind == "simple") if names else None
            if dropped is not None and all(_is_usual(output, len(names)) for output in all_outputs):
                all_outputs = [_marked(output, dropped, kind == "simple") for output in all_outputs]
        return original(self, all_outputs, *args, **params)

    return run


def _is_unchanged(pipe: Any) -> bool:
    """Whether the steps that make the answer are those of the library."""
    return not vars(pipe).keys() & set(_STEPS) and all(written_in(getattr(type(pipe), x, None)) == "transformers" for x in _STEPS)


def _names(config: Any) -> list[str]:
    """Return the names of the labels in their order, or nothing for a config that has them in another form."""
    labels = getattr(config, "id2label", None)
    names: list[Any] = [labels.get(i) for i in range(len(labels))] if type(labels) is dict else []
    return names if all(type(name) is str for name in names) else []


def _is_usual(output: Any, labels: int) -> bool:
    """Whether these are the scores and the marks of one text on the host."""
    import torch

    if type(output) is not dict or not {"logits", "special_tokens_mask"} <= output.keys():
        return False
    scores, special = output["logits"], output["special_tokens_mask"]
    return bool(
        type(scores) is type(special) is torch.Tensor
        and scores.device.type == special.device.type == "cpu"
        and scores.is_floating_point()
        and special.dtype is torch.int64
        and scores.ndim == 3
        and scores.shape == (1, special.shape[-1], labels)
        and special.shape == scores.shape[:2]
    )


def targets() -> tuple[tuple[str, str, str, Callable[..., Any]], ...]:
    """Return what ``ModelPatches.install`` has to wrap."""
    return (("transformers", _PIPELINE, "postprocess", postprocess),)
