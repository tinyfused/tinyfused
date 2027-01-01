# SPDX-License-Identifier: MIT
"""``pipeline("fill-mask")`` of Transformers with scores for the masked words only.

The original computes a score for every word of the vocabulary at every position, copies all of them to the host, and then
reads the rows of the masked positions. Here the head runs for those rows, and the device picks the best words.

For a model in FP16 the original also rounds the scores to FP16. Near 20 these are 1/64 apart, which alone moves a
probability by up to 0.8%. Here such scores only choose the candidates. The scores of the candidates are then computed in
FP32 from the same weights.

A batch is as long as its longest text, so a list of texts is mostly padding. Kernels that can leave it out do so, and give
the hidden states of the texts one after another. So the texts of a list also go to them together where the call names no
batch size, for which the original runs its network once for each text.

The host has work too: it cuts the texts into tokens and writes five sentences for each mask. Here it calls the tokenizers
library directly, and while the device computes, it writes what stands on both sides of the mask once for all sentences.

Everything else runs the pipeline of Transformers, whose call of the model still reaches the kernels.
"""

from __future__ import annotations

import os
import weakref
from collections.abc import Callable, Iterator
from functools import partial, wraps
from itertools import pairwise
from typing import Any, NamedTuple

import numpy as np  # type: ignore[import-not-found]

from . import _release_trial
from ._dropin_shared import none_if_full
from ._text_lists import GROUP

_PIPELINE = "FillMaskPipeline"
_INPUTS = ("input_ids", "attention_mask", "token_type_ids")
_OVERRIDES = (
    "preprocess",
    "forward",
    "_forward",
    "postprocess",
    "_ensure_tensor_on_device",
    "ensure_exactly_one_mask_token",
    "get_masked_index",
)
# This many words by the rounded scores get exact ones. The best ones asked for are at most half of them.
_NEAR = 64


class Head(NamedTuple):
    """The layers between the hidden states and the scores."""

    dense: Any
    activation: Callable[[Any], Any]
    norm: Any
    decoder: Any
    # Kept for NamedTuple field compatibility; small weights are read live in FP32.
    wide: list[Any]

    def scores(self, hidden: Any) -> Any:
        """Compute what the model does from the hidden states of all positions."""
        return self.decoder(self.norm(self.activation(self.dense(hidden))))

    def small_weights(self) -> tuple[Any, Any, Any, Any]:
        """Return weight and bias of the dense layer and of the LayerNorm in FP32."""
        # Convert live on every call so in-place `.data` mutations (which leave
        # `_version` and `data_ptr` unchanged) can never serve stale FP32 copies.
        return (
            self.dense.weight.detach().float(),
            self.dense.bias.detach().float(),
            self.norm.weight.detach().float(),
            self.norm.bias.detach().float(),
        )


def _roberta(model: Any) -> Head:
    import torch

    head = model.lm_head
    return Head(head.dense, torch.nn.functional.gelu, head.layer_norm, head.decoder, [])


def _bert(model: Any) -> Head:
    layer = model.cls.predictions.transform
    return Head(layer.dense, layer.transform_act_fn, layer.LayerNorm, model.cls.predictions.decoder, [])


def _distilbert(model: Any) -> Head:
    return Head(model.vocab_transform, model.activation, model.vocab_layer_norm, model.vocab_projector, [])


def _albert(model: Any) -> Head:
    head = model.predictions
    return Head(head.dense, head.activation, head.LayerNorm, head.decoder, [])


_HEADS = {
    "BertForMaskedLM": _bert,
    "RobertaForMaskedLM": _roberta,
    "XLMRobertaForMaskedLM": _roberta,
    "DistilBertForMaskedLM": _distilbert,
    "AlbertForMaskedLM": _albert,
}


def head_of(model: Any) -> Head:
    """Return the head of a model with one of the classes above, or raise where its layers are of another kind."""
    import torch

    head = _HEADS[type(model).__name__](model)
    kinds = (torch.nn.Linear, torch.nn.LayerNorm, torch.nn.Linear)
    layers = (head.dense, head.norm, head.decoder)
    if any(type(layer) is not kind for layer, kind in zip(layers, kinds, strict=True)):
        raise ValueError("the head has other layers")
    if head.dense.bias is None or head.norm.weight is None or head.norm.bias is None:
        raise ValueError("the head has a layer without weights")
    return head


def best_words(head: Head, rows: Any, top_k: int, targets: Any = None) -> tuple[Any, Any]:
    """Return the probabilities and numbers of the ``top_k`` best words for each row of hidden states in FP32."""
    import torch

    calls = torch.nn.functional
    decoder = head.decoder
    dense, dense_bias, scale, shift = head.small_weights()
    hidden = head.activation(calls.linear(rows, dense, dense_bias))
    hidden = calls.layer_norm(hidden, head.norm.normalized_shape, scale, shift, head.norm.eps)
    weight, bias = decoder.weight, decoder.bias
    scores = calls.linear(hidden.to(weight.dtype), weight, bias).float()
    near = None
    if weight.dtype is not torch.float32:
        near = scores.topk(min(_NEAR, scores.shape[1])).indices
        if targets is not None:
            near = torch.cat([near, targets.expand(len(rows), -1)], 1)
        exact = torch.bmm(weight[near].float(), hidden[:, :, None])[:, :, 0]
        if bias is not None:
            exact += bias[near].float()
        scores.scatter_(1, near, exact)
    total = scores.logsumexp(1, keepdim=True)
    if targets is not None:
        best, order = scores.index_select(1, targets).topk(top_k)
        words = targets[order]
    elif near is not None:
        best, order = exact.topk(top_k)
        words = near.gather(1, order)
    else:
        best, words = scores.topk(top_k)
    return (best - total).exp(), words


class Route(NamedTuple):
    """How a call reaches the kernels of one model."""

    # Takes ids, types and mask on the device of the model, and what to do with the hidden states of the shape [batch,
    # length, width] in FP32. Returns what that gives, or None where the kernels do not take this call. Types and mask may
    # be None.
    run: Callable[..., Any]
    head: Head
    parameter: Any
    # Tells whether the call of the model still reaches the kernels: nothing replaced it, and nobody turned them off.
    here: Callable[[], bool]
    # The kernels read from the memory of the host and write there, so ``run`` gets NumPy arrays. It also takes ``rows``, the
    # numbers of the masked tokens in the batch without its padding, and gives one array with the hidden states of these.
    on_host: bool = False
    # ``run`` also takes ``may_join``. With it the hidden states of a batch with padding can have the shape [tokens, width]:
    # one text after another, without the padding.
    may_join: bool = False


def _route_of(model: Any) -> Route | None:
    """Return the route that the engine of this model holds.

    The engine is an attribute of the model that a copy does not get and that ``uninstall()`` takes away.
    """
    attachment = getattr(model, "__dict__", {}).get("_tinyfused_text_enc")
    return getattr(getattr(attachment, "native", None), "fill_mask", None)


class _Strings:
    """The strings of one tokenizer, which it makes token by token.

    So a sentence is what stands before the masked word, the word, and what stands after it. This holds for the decoders
    of these models, apart from the first token, which loses a leading space, and characters whose bytes are in several
    tokens. Both go to the tokenizer itself.
    """

    _DECODERS = ("WordPiece", "ByteLevel", "Metaspace")

    def __init__(self, tokenizer: Any) -> None:
        self._made_for = self._settings(tokenizer)
        self._decode = tokenizer._tokenizer.decode
        # Replacing library.model can remap IDs without changing the backend or decoder.
        self._piece = tokenizer._tokenizer.id_to_token
        self._alone: dict[int, tuple[str | None, str]] = {}
        self._inside: dict[tuple[int, bool], tuple[str | None, str]] = {}
        self._anchor: int | None = None
        self._anchor_piece: str | None = None
        self._anchor_text = ""
        for token in range(4096):
            text = self._decode([token], skip_special_tokens=True)
            if len(text) == 1 and text.isascii() and text.isalpha():
                self._anchor, self._anchor_text = token, text
                self._anchor_piece = self._piece(token)
                break

    @staticmethod
    def _settings(tokenizer: Any) -> tuple[Any, ...]:
        # Not the size of the whole vocabulary: the library builds the vocabulary to count it, which takes milliseconds.
        # The added tokens can hold a word of the vocabulary that was made special later, which a sentence leaves out.
        added = tuple((i, x.content, x.special) for i, x in tokenizer._tokenizer.get_added_tokens_decoder().items())
        library = tokenizer._tokenizer
        return id(library), tokenizer.clean_up_tokenization_spaces, tokenizer.pad_token_id, added, library.decoder.__getstate__()

    def _anchor_changed(self) -> bool:
        return self._anchor is not None and self._piece(self._anchor) != self._anchor_piece

    @classmethod
    def of(cls, tokenizer: Any) -> _Strings | None:
        """Return the strings of this tokenizer, or None where it makes them in another way."""
        library = getattr(tokenizer, "_tokenizer", None)
        if (
            library is None
            or not callable(getattr(library, "id_to_token", None))
            or not type(tokenizer).__module__.startswith("transformers.")
            or type(library.decoder).__name__ not in cls._DECODERS
            or {"decode", "_decode"} & vars(tokenizer).keys()
        ):
            return None
        kept = _strings.get(tokenizer)
        if kept is None or kept._made_for != cls._settings(tokenizer) or kept._anchor_changed():
            kept = _strings[tokenizer] = cls(tokenizer)
        return kept

    def sides(self, ids: Any, place: int, single: bool) -> tuple[str, str] | None:
        """Return what stands before and after a place, or None where the tokenizer has to write the sentence."""
        _, cleans, pad, *_ = self._made_for
        if cleans or self._anchor is None:  # cleaning looks across the tokens, and not in the same way in every version
            return None
        before, after = ([token for token in part.tolist() if token != pad] for part in (ids[:place], ids[place + 1 :]))
        left = self._decode(before, skip_special_tokens=single)
        both = self._decode(before + after, skip_special_tokens=single)
        if not left or not both.startswith(left) or "\ufffd" in both:
            return None
        return left, both[len(left) :]

    def inside(self, word: int, single: bool) -> str | None:
        """Return a word as it stands after another one, or None where its bytes are not whole characters."""
        if word == self._made_for[2]:
            return ""
        key, piece = (word, single), self._piece(word)
        cached = self._inside.get(key)
        if cached is not None and cached[0] == piece:
            return cached[1]
        # A deferred result can outlive the anchor used to build its strings.
        if self._anchor is None or self._anchor_changed():
            return None
        text = self._decode([self._anchor, word], skip_special_tokens=single).removeprefix(self._anchor_text)
        if "\ufffd" in text:
            return None
        self._inside[key] = piece, text
        return text

    def alone(self, word: int, tokenizer: Any) -> str:
        """Return a word on its own."""
        piece = self._piece(word)
        cached = self._alone.get(word)
        if cached is None or cached[0] != piece:
            cached = self._alone[word] = (piece, tokenizer.decode([word]))
        return cached[1]


_strings: weakref.WeakKeyDictionary[Any, _Strings] = weakref.WeakKeyDictionary()


class _Words(NamedTuple):
    """The best words for one text."""

    ids: Any
    places: list[int]
    scores: list[list[float]]
    words: list[list[int]]
    # For each place what stands before and after it, where that is known.
    sides: list[tuple[str, str] | None]


class _Call:
    """What a pipeline does with one call. Stands in for the pipeline.

    An iterator works after the call that made it has returned, so each batch looks at the state of that moment.
    """

    def __init__(self, pipe: Any, route: Route, top_k: int, targets: Any, *, later: bool = False) -> None:
        self._pipe, self._route, self._top_k, self._targets, self._later = pipe, route, top_k, targets, later
        self._strings = _Strings.of(pipe.tokenizer)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._pipe, name)

    def forward(self, model_inputs: Any, **params: Any) -> Any:
        import torch

        found = None
        if not params and {"input_ids"} <= model_inputs.keys() <= set(_INPUTS):
            given = {name: model_inputs[name] for name in _INPUTS if model_inputs.get(name) is not None}
            shape = given["input_ids"].shape
            if all(
                type(x) is torch.Tensor and x.dtype is torch.int64 and x.device.type == "cpu" and x.shape == shape
                for x in given.values()
            ):
                self._strings = _Strings.of(self._pipe.tokenizer)
                found = none_if_full(partial(self._words, {name: x.numpy() for name, x in given.items()}))
        return self._pipe.forward(model_inputs, **params) if found is None else {"words": found}

    def answers(self, texts: list[str]) -> list[Any] | None:
        """Return the results for one batch of texts, or None where the original has to give them."""
        given = self._tokens(texts)
        found = None if given is None else self._words(given)
        return None if found is None else [self._sentences(one) for one in found]

    def _tokens(self, texts: list[str]) -> dict[str, Any] | None:
        """Return what the tokenizer gives for these texts, padded on the right as the pipeline does."""
        tokenizer = self._pipe.tokenizer
        library = tokenizer._tokenizer if self._strings is not None else None
        if (
            library is None
            or library.truncation is not None
            or library.padding is not None
            or library.encode_special_tokens
            or getattr(tokenizer, "split_special_tokens", False)
            or not set(tokenizer.model_input_names) <= set(_INPUTS)
            or tokenizer.padding_side != "right"
            or tokenizer.pad_token_id in (None, tokenizer.mask_token_id)
            or {"__call__", "_batch_encode_plus", "_encode_plus"} & vars(tokenizer).keys()
        ):
            return None
        rows = getattr(library, "encode_batch_fast", library.encode_batch)(texts)
        lengths = [len(row) for row in rows]
        length = max(lengths)
        if not min(lengths) or length > tokenizer.model_max_length:
            return None
        ids = np.full((len(rows), length), tokenizer.pad_token_id, np.int64)
        given = {"input_ids": ids}
        if "attention_mask" in tokenizer.model_input_names:
            given["attention_mask"] = (np.arange(length) < np.array(lengths)[:, None]).astype(np.int64)
        types = np.zeros_like(ids) if "token_type_ids" in tokenizer.model_input_names else None
        for i, (row, end) in enumerate(zip(rows, lengths, strict=True)):
            ids[i, :end] = row.ids
            if types is not None:
                types[i, :end] = row.type_ids
        if types is not None:
            given["token_type_ids"] = types
        return given if bool((ids == tokenizer.mask_token_id).any(1).all()) else None

    def _on_device(self, given: dict[str, Any], places: Any) -> tuple[dict[str, Any], Callable[[Any], Any], Any]:
        """Return the inputs of the kernels, what takes the rows of the masks from their result, and the targets.

        The first row of ``places`` says where the masks are in the batch, the last one where they are without its padding.
        Kernels in the memory of the host give no other rows.
        """
        import torch

        device, targets = self._route.parameter.device, self._targets
        if self._route.on_host:
            chosen = None if targets is None else torch.from_numpy(targets).to(device, torch.int64)
            return given, lambda hidden: torch.from_numpy(hidden).to(device), chosen
        # One copy to the device for everything that the call needs there.
        shape = given["input_ids"].shape
        cells, count = len(given) * shape[0] * shape[1], places.size
        parts = [*(part.reshape(-1) for part in (*given.values(), places)), *([] if targets is None else [targets])]
        there = torch.from_numpy(np.concatenate(parts, dtype=np.int64)).to(device)
        views = dict(zip(given, there[:cells].view(len(given), *shape), strict=True))
        rows, chosen = there[cells : cells + count].view(places.shape), there[cells + count :]

        def take(hidden: Any) -> Any:
            return hidden.reshape(-1, hidden.shape[-1])[rows[0 if hidden.ndim == 3 else -1]]

        return views, take, None if targets is None else chosen

    def _runner(self, given: dict[str, Any], text: Any, place: Any) -> tuple[Callable[..., Any] | None, Any]:
        """Return what runs the kernels, or None where they do not take the call, and ``places`` for ``_on_device``.

        Kernels leave out the padding where they can, unless a mask lies in it.
        """
        route, (batch, length), mask = self._route, given["input_ids"].shape, given.get("attention_mask")
        lengths = np.full(batch, length) if mask is None else mask.sum(1)
        padded, joined = text * length + place, (lengths.cumsum() - lengths)[text] + place
        inside = bool((place < lengths[text]).all())
        if route.on_host:
            return (partial(route.run, rows=joined) if inside else None), padded[None]
        if route.may_join and batch > 1 and mask is not None and inside:
            return partial(route.run, may_join=True), np.stack([padded, joined])
        return route.run, padded[None]

    def _words(self, given: dict[str, Any]) -> list[_Words] | None:
        """Return the best words for a batch, or None where the kernels do not take it."""
        import torch

        pipe, route, strings = self._pipe, self._route, self._strings
        if torch.is_autocast_enabled(route.parameter.device.type) or not _ready(pipe, route):
            return None
        if self._later and _release_trial.watched():  # the call of the model compares each batch with the original
            return None
        host = given["input_ids"]
        text, place = np.nonzero(host == pipe.tokenizer.mask_token_id)
        if "attention_mask" in given and given["attention_mask"].all():
            given = {name: part for name, part in given.items() if name != "attention_mask"}
        starts = np.searchsorted(text, np.arange(len(host) + 1)).tolist()
        places = [place[a:b].tolist() for a, b in pairwise(starts)]
        run, at = self._runner(given, text, place)
        if run is None:
            return None
        sides: list[list[Any]] = []

        def finish(hidden: Any) -> Any:
            scores, words = best_words(route.head, take(hidden), self._top_k, chosen)
            best = torch.cat([scores.view(torch.int32), words.int()])
            for row, found in zip(host, places, strict=True):  # the device is still busy
                sides.append([None if strings is None else strings.sides(row, x, len(found) == 1) for x in found])
            return best.cpu()

        with pipe.device_placement(), pipe.get_inference_context()():
            views, take, chosen = self._on_device(given, at)
            ids, mask, types = (views.get(name) for name in _INPUTS)
            back = run(ids, types, mask, finish)
        if back is None:
            return None
        scores, words = back[: len(text)].view(torch.float32).tolist(), back[len(text) :].tolist()
        return [
            _Words(row, found, scores[a:b], words[a:b], around)
            for row, found, (a, b), around in zip(host, places, pairwise(starts), sides, strict=True)
        ]

    def postprocess(self, model_outputs: Any, top_k: Any = 5, target_ids: Any = None) -> Any:
        found = model_outputs.get("words")
        if found is None:
            return self._pipe.postprocess(model_outputs, top_k=top_k, target_ids=target_ids)
        return self._sentences(found[0] if type(found) is list else found)  # a batch of one is not taken apart

    def _sentences(self, found: _Words) -> Any:
        tokenizer, known = self._pipe.tokenizer, self._strings
        single = len(found.places) == 1
        rows = []
        for place, scores, words, around in zip(found.places, found.scores, found.words, found.sides, strict=True):
            row = []
            for score, word in zip(scores, words, strict=True):
                inside = None if around is None else known.inside(word, single)
                if inside is None:
                    tokens = found.ids.copy()
                    tokens[place] = word
                    sequence = tokenizer.decode(tokens[tokens != tokenizer.pad_token_id], skip_special_tokens=single)
                else:
                    sequence = around[0] + inside + around[1]
                alone = tokenizer.decode([word]) if known is None else known.alone(word, tokenizer)
                row.append({"score": score, "token": word, "token_str": alone, "sequence": sequence})
            rows.append(row)
        return rows[0] if single else rows


def _is_at(device: Any, place: Any) -> bool:
    import torch

    index = torch.cuda.current_device() if device.type == "cuda" and device.index is None else device.index
    return device.type == place.type and (device.type != "cuda" or index == place.index)


def _ready(pipe: Any, route: Route) -> bool:
    """Tell whether this pipeline works as Transformers wrote it, with the model of this route."""
    return (
        _route_of(pipe.model) is route
        and pipe.tokenizer is not None
        and getattr(pipe, "framework", "pt") == "pt"
        and not any(name in vars(pipe) for name in _OVERRIDES)
        and route.parameter.dtype in _float_types()
        and _is_at(pipe.device, route.parameter.device)
        and route.here()
    )


def _call_of(pipe: Any, params: Any, *, later: bool = False) -> _Call | None:
    """Return the stand-in for this pipeline, or None where the original does the call."""
    route = _route_of(pipe.model)
    if route is None or type(pipe).__name__ != _PIPELINE or not type(pipe).__module__.startswith("transformers.pipelines."):
        return None
    top_k, targets = params.get("top_k", 5), params.get("target_ids")
    if targets is not None:
        if not isinstance(targets, np.ndarray) or targets.ndim != 1 or not 0 < len(targets) <= _NEAR:
            return None
        if type(top_k) is int:
            top_k = min(top_k, len(targets))
    vocabulary = route.head.decoder.weight.shape[0]
    if (
        not params.keys() <= {"top_k", "target_ids"}
        or type(top_k) is not int
        or not 0 < top_k <= min(_NEAR // 2, vocabulary)
        or (targets is not None and not (0 <= targets.min() and targets.max() < vocabulary))
        or not _ready(pipe, route)
    ):
        return None
    return _Call(pipe, route, top_k, targets, later=later)


def _float_types() -> tuple[Any, Any]:
    import torch

    return torch.float16, torch.float32


def run_single(original: Callable[..., Any]) -> Callable[..., Any]:
    """``run_single`` of a pipeline: one text."""

    @wraps(original)
    def run(self: Any, inputs: Any, preprocess_params: Any, forward_params: Any, postprocess_params: Any) -> Any:
        call = _call_of(self, postprocess_params)
        if call is not None and type(inputs) is str and not preprocess_params and not forward_params:
            found = call.answers([inputs])
            if found is not None:
                return found[0]
        return original(self if call is None else call, inputs, preprocess_params, forward_params, postprocess_params)

    return run


def _asked(call: _Call, texts: list[str]) -> tuple[_Call, Any]:
    return call, call.answers(texts)


def get_iterator(original: Callable[..., Any]) -> Callable[..., Any]:
    """``get_iterator`` of a pipeline: a list, a dataset or a generator of texts."""

    @wraps(original)
    def run(
        self: Any, inputs: Any, num_workers: int, batch_size: int, preprocess_params: Any, forward_params: Any, postprocess_params: Any
    ) -> Iterator[Any]:
        def ask(me: Any, part: Any) -> Any:
            return original(me, part, num_workers, batch_size, preprocess_params, forward_params, postprocess_params)

        def batches() -> Iterator[Any]:
            size = GROUP if batch_size == 1 else batch_size
            for start in range(0, len(inputs), size):
                part = inputs[start : start + size]
                call = _call_of(self, postprocess_params, later=True)
                # Without memory the pipeline itself goes on: the stand-in would ask the kernels again.
                call, found = (None, None) if call is None else none_if_full(partial(_asked, call, part)) or (None, None)
                yield from ask(self if call is None else call, part) if found is None else found

        call = _call_of(self, postprocess_params, later=True)
        plain = type(inputs) is list and not num_workers and not preprocess_params and not forward_params
        if call is None or not plain or type(batch_size) is not int or batch_size < 1 or any(type(x) is not str for x in inputs):
            return ask(self if call is None else call, inputs)
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # as the original does
        return batches()

    return run


def targets() -> tuple[tuple[str, str, str, Callable[..., Any]], ...]:
    """Return what ``ModelPatches.install`` has to wrap."""
    return (
        ("transformers", _PIPELINE, "run_single", run_single),
        ("transformers", _PIPELINE, "get_iterator", get_iterator),
    )
