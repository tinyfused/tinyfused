# SPDX-License-Identifier: MIT
"""One sentence-transformers adapter shared by the CUDA and Metal suites."""

from __future__ import annotations

import inspect
import logging
import os
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from functools import partial, wraps
from itertools import chain
from pathlib import Path
from typing import Any, Generic, Protocol
from weakref import WeakKeyDictionary

from ._embeddings import E, EmbeddingVariant, embed
from ._text_modules import LiveModules
from ._torch_state import score_refusal


class _Patches(Protocol):
    """Per-suite attachment storage and hook ownership."""

    def state(self, model: Any, /) -> Any: ...
    def load(
        self, model: Any, setup: Callable[[dict[str, Any]], Any], detail: str, /
    ) -> Any: ...
    def install(self, *targets: Any, **options: Any) -> bool: ...


class _Backend(Protocol):
    """Operations supplied by each suite's drop-in module."""

    _BACKEND: str

    def torch_module(self) -> Any: ...
    def loads_a_part(self) -> AbstractContextManager[None]: ...
    def model_dtype(self, model: Any, /) -> Any: ...
    def model_device(self, model: Any, /) -> Any: ...
    def device_autocast_enabled(self, torch: Any, device: Any, /) -> bool: ...
    def load_options(
        self, args: tuple[Any, ...], kwargs: Mapping[str, Any], /, *allowed: str
    ) -> None: ...
    def pretrained_reference(
        self, ref: Any, model: Any, options: Mapping[str, Any], /
    ) -> str | Path: ...
    def snapshot_path(
        self, ref: Any, model: Any, options: Mapping[str, Any], /
    ) -> Path: ...
    def delegate(
        self,
        record: dict[str, Any],
        original: Callable[..., Any],
        reason: str,
        /,
        *args: Any,
        **kwargs: Any,
    ) -> Any: ...
    def run_accelerated(
        self, record: dict[str, Any], where: str, call: Callable[..., Any], /
    ) -> Any: ...


@dataclass(frozen=True, slots=True)
class TextAdapter(Generic[E]):
    """Bind the upstream contract to one suite without process-wide registration."""

    patches: _Patches
    backend: _Backend
    load: Callable[..., E]
    token_head: int
    variants: tuple[EmbeddingVariant[E], ...]
    live: WeakKeyDictionary[Any, LiveModules] = field(default_factory=WeakKeyDictionary)

    def install(self, cache_dir: str | Path | None) -> bool:
        """Attach the methods supported by the installed original."""
        return self.patches.install(
            (
                "sentence_transformers",
                "SentenceTransformer",
                "__init__",
                _text_init(self, False, cache_dir),
            ),
            (
                "sentence_transformers",
                "SentenceTransformer",
                "encode",
                lambda fn: _encode(self, fn),
            ),
            (
                "sentence_transformers",
                "CrossEncoder",
                "__init__",
                _text_init(self, True, cache_dir),
            ),
            (
                "sentence_transformers",
                "CrossEncoder",
                "predict",
                lambda fn: _rerank(self, fn),
            ),
            cache_dir=cache_dir,
        )


def _live_reason(
    adapter: TextAdapter[E], model: Any, texts: Iterable[str], prompted: bool = False
) -> str | None:
    """Return why the live model computes something else than its encoder, or None."""
    live = adapter.live.get(model)
    if live is None:
        return "a copy of the loaded model"
    return live.reason(model, texts, prompted)


class _Pass:
    """One pass on the card and the comparison that says whether its result may be used.

    The comparison reads nothing that the pass writes. So it runs while the card computes, where the program would
    only wait. A result that it refuses is dropped, and so is an error of the pass.
    """

    def __init__(self, run: Callable[[Callable[[], None]], Any], compare: Callable[[], Any]) -> None:
        self._compare = compare
        self._verdicts: list[tuple[Any, BaseException | None]] = []
        self._values: Any = None
        self._error: Exception | None = None
        try:
            self._values = run(self._judge)
        except Exception as error:
            self._error = error

    def _judge(self) -> None:
        try:
            self._verdicts.append((self._compare(), None))
        except BaseException as error:  # a callback of the library must not raise
            self._verdicts.append((None, error))

    def verdict(self) -> Any:
        """Return what ``compare`` returned. It also runs if the pass failed before it got to it."""
        if not self._verdicts:
            self._judge()
        found, error = self._verdicts[0]
        if error is not None:
            raise error
        return found

    def values(self) -> Any:
        """Return the result of the pass or raise its error."""
        if self._error is not None:
            raise self._error
        return self._values


def _runs_first(adapter: TextAdapter[E], model: Any, native: Any, items: Any, batch: int | None) -> bool:
    """Whether to start the pass before the comparison: one batch for a model that was as packed at its last call."""
    live = adapter.live.get(model)
    return bool(
        items
        and batch is not None
        and len(items) <= batch
        and live
        and getattr(live, "settled", False)
        and getattr(native, "runs_meanwhile", False)
    )


def _evaluate(model: Any) -> None:
    """Leave the model in evaluation mode, as the original does.

    ``eval`` visits every layer, which takes longer than the comparison before it.
    That one has found the network in evaluation mode, so only the first call after
    loading or after ``train`` has flags to change, on the modules around it.
    """
    if getattr(model, "training", True):
        model.eval()


def _load_options(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Add the cache folder of the original under the name that Transformers uses."""
    folder = kwargs.get("cache_folder")
    if folder is None:
        folder = os.getenv("SENTENCE_TRANSFORMERS_HOME")
    return {**kwargs, "cache_dir": folder}


# A model is given these when it is made, and every call reads them from the model again.
_READ_PER_CALL = (
    "prompts",
    "default_prompt_name",
    "similarity_fn_name",
    "truncate_dim",
    "activation_fn",
)
# These entries of ``model_kwargs`` say how the weights are stored, placed and multiplied. A call reads the dtype and
# the device from the loaded model, and all kinds of attention have one result.
_PLACEMENT = (
    "dtype",
    "torch_dtype",
    "device_map",
    "low_cpu_mem_usage",
    "attn_implementation",
)


# Older names of the arguments of CrossEncoder and of the calls. The library takes them, too, and renames them itself.
_OLD_LOADING_NAMES = {
    "model_name": "model_name_or_path",
    "automodel_args": "model_kwargs",
    "default_activation_function": "activation_fn",
}
_OLD_CALL_NAMES = {"sentences": "inputs", "activation_fct": "activation_fn"}


def _renamed(
    signature: inspect.Signature, kwargs: Mapping[str, Any], old: Mapping[str, str]
) -> dict[str, Any]:
    """Give the arguments the names of the installed library, except beside the new name itself."""
    names = signature.parameters

    def current(name: str) -> str:
        new = old.get(name, name)
        return new if name not in names and new in names and new not in kwargs else name

    return {current(name): value for name, value in kwargs.items()}


def _checked_options(
    backend: _Backend, signature: inspect.Signature, kwargs: Mapping[str, Any]
) -> dict[str, Any]:
    """Leave out what makes the same model as no option at all.

    That is a default given by name, also None under an older name of the library, and
    ``model_kwargs`` without an entry that can change what the model computes. Such an
    entry raises the error of ``load_options`` with its name.
    """
    backend.load_options((), kwargs.get("model_kwargs") or {}, *_PLACEMENT)
    return {
        name: value
        for name, value in kwargs.items()
        if name != "model_kwargs"
        and not _is_default(signature, name, value)
        and (value is not None or name in signature.parameters)
    }


def _loaded_name(model: Any, name: Any) -> Any:
    """Return the repository behind a short name such as ``all-MiniLM-L6-v2``.

    The library puts its organization in front of it, and the loaded model tells the
    name that it was found by.
    """
    if not isinstance(name, str) or "/" in name or os.path.isdir(name):
        return name
    loaded = getattr(getattr(model, "config", None), "_name_or_path", None)
    whole = isinstance(loaded, str) and loaded.endswith(f"/{name}")
    return loaded if whole else name


def _text_init(
    adapter: TextAdapter[E], reranker: bool, cache_dir: str | Path | None
) -> Any:
    def factory(original: Callable[..., Any]) -> Any:
        signature = inspect.signature(original)

        @wraps(original)
        def init(self: Any, *args: Any, **kwargs: Any) -> None:
            with adapter.backend.loads_a_part():
                original(self, *args, **kwargs)
            kwargs = _renamed(signature, kwargs, _OLD_LOADING_NAMES)
            named = kwargs.pop("model_name_or_path", None)
            model_name_or_path = args[0] if args else named

            def setup(record: dict[str, Any]) -> Any:
                adapter.backend.load_options(
                    args[1:],
                    _checked_options(adapter.backend, signature, kwargs),
                    *_READ_PER_CALL,
                    "num_labels",  # the checkpoint's own number, which is compared below
                    "device",
                    "trust_remote_code",
                    "cache_folder",
                    "max_length",
                    "local_files_only",
                    "revision",
                    "token",
                )
                if not isinstance(model_name_or_path, (str, Path)):
                    raise ValueError("expected a model ID or local checkpoint")
                if reranker and (refusal := score_refusal(adapter.backend._BACKEND, getattr(self, "model", None))):
                    raise ValueError(refusal)
                options = _load_options(kwargs)
                ref = adapter.backend.pretrained_reference(
                    _loaded_name(self, model_name_or_path), self, options
                )
                native = adapter.load(ref, cache_dir=cache_dir)
                if (
                    native.tokenizer is None
                    or native.pool_mode == adapter.token_head
                    or bool(native.num_labels) != reranker
                    or kwargs.get("num_labels") not in (None, native.num_labels)
                ):
                    raise ValueError(
                        "checkpoint does not have the requested tokenizer and head"
                    )
                folder = adapter.backend.snapshot_path(ref, self, options)
                adapter.live[self] = LiveModules(self, native, reranker, folder, adapter.backend._BACKEND)
                return native, {}

            adapter.patches.load(self, setup, str(model_name_or_path))

        return init

    return factory


def _bind_text_call(
    signature: inspect.Signature,
    model: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    if len(args) == 1 and not kwargs:  # the usual call has nothing to sort out
        return args[0], {}
    try:
        kwargs = _renamed(signature, kwargs, _OLD_CALL_NAMES)
        bound = signature.bind(model, *args, **kwargs)
    except TypeError:
        return None, {}
    parameters = iter(signature.parameters.values())
    next(parameters)  # self
    input_parameter = next(parameters, None)
    if input_parameter is None:
        return None, {}
    options = dict(bound.arguments)
    options.pop(next(iter(signature.parameters)), None)
    inputs = options.pop(input_parameter.name, None)
    for parameter in parameters:
        if parameter.kind == inspect.Parameter.VAR_KEYWORD:
            options.update(options.pop(parameter.name, {}))
    return inputs, options


_TEXT_FORMAT_OPTIONS = {"convert_to_tensor", "convert_to_numpy"}
_TEXT_CALL_OPTIONS = _TEXT_FORMAT_OPTIONS | {"batch_size", "show_progress_bar"}


def _text_batch(options: dict[str, Any], *allowed: str) -> int | None:
    batch = options.get("batch_size", 32)
    if (
        options.keys() - (_TEXT_CALL_OPTIONS | set(allowed))
        or type(batch) is not int
        or batch < 1
    ):
        return None
    return batch


def _shows_progress(options: Mapping[str, Any], logger_name: str) -> bool:
    """Whether the library shows a bar: as the call says, else for a logger that is set to INFO or DEBUG."""
    asked = options.get("show_progress_bar")
    if asked is not None:
        return bool(asked)
    level = logging.getLogger(logger_name).getEffectiveLevel()
    return level in (logging.INFO, logging.DEBUG)


@contextmanager
def _progress(
    shown: bool, count: int, batch: int
) -> Iterator[Callable[[], object] | None]:
    """Show the bar of the library. It gets a function to call after every batch, or None without a bar."""
    if not shown:
        yield None
        return
    from tqdm.autonotebook import tqdm  # type: ignore[import-untyped]

    with tqdm(total=-(-count // batch), desc="Batches") as bar:
        yield bar.update


def _listed(inputs: Any) -> Any:
    """Return the list that the library makes of several inputs, for its other kinds of them.

    These are a tuple, an array of NumPy and a text column of a dataset. The library
    takes everything else, such as a Series of pandas, for one input.
    """
    if isinstance(inputs, tuple):
        return list(inputs)
    kind = getattr(getattr(inputs, "dtype", None), "kind", None)
    if kind in ("U", "O") and type(inputs).__module__ == "numpy":
        return inputs.tolist() if inputs.ndim == 1 else None
    column = getattr(sys.modules.get("datasets"), "Column", None)
    if column is not None and isinstance(inputs, column):
        text = getattr(inputs.features, "dtype", None) in ("string", "large_string")
        return list(inputs[:]) if text else None  # other columns can hold photos or sound
    return inputs


def _with_prompt(prompt: Any, items: list[str] | None) -> list[str] | None:
    """Put the prompt in front of every text, as the library does."""
    if prompt and isinstance(prompt, str) and items is not None:
        return [prompt + text for text in items]
    return items


def _sentences(inputs: Any) -> list[str] | None:
    if isinstance(inputs, str):
        return [inputs]
    inputs = _listed(inputs)
    if (
        isinstance(inputs, list)
        and inputs
        and all(isinstance(item, str) for item in inputs)
    ):
        return inputs
    return None


def _is_pair(items: Any) -> bool:
    return (
        isinstance(items, (list, tuple))
        and len(items) == 2
        and all(isinstance(item, str) for item in items)
    )


def _sentence_pairs(inputs: Any) -> tuple[list[tuple[str, str]], bool] | None:
    if _is_pair(inputs):
        return [(inputs[0], inputs[1])], True
    if isinstance(inputs, (list, tuple)) and inputs and all(map(_is_pair, inputs)):
        return [(row[0], row[1]) for row in inputs], False
    return None


def _text_output(
    torch: Any,
    values: Any,
    model: Any,
    options: dict[str, Any],
    single: bool,
    *,
    dtype: Any = None,
    reranked: bool,
) -> Any:
    """Return FP32 values in the form and the precision that the library gives.

    Tensors of embeddings have the ``dtype`` of the model. So do their arrays, but
    NumPy has no bfloat16 and gets FP32 instead. Scores are FP32 in every form.
    """
    as_tensor = options.get("convert_to_tensor", False)
    as_numpy = options.get("convert_to_numpy", True)
    if not reranked and (as_tensor or not as_numpy):
        values = torch.as_tensor(values, device=getattr(model, "device", None))
        values = values if dtype == torch.float32 else values.to(dtype)
    elif not reranked and dtype == torch.float16:
        values = values.astype("float16")
    if not as_tensor:
        if not as_numpy:
            values = list(values)
        elif reranked:
            values = values.detach().cpu().numpy()
    return values[0] if single else values


def _placed(adapter: TextAdapter[E], model: Any) -> Any:
    """Return what tells the dtype and the device of the model."""
    # The model looks through its layers for its first parameter, which the comparison before a call has kept.
    first = getattr(adapter.live.get(model), "parameter", None)
    return model if first is None else first


def _text_precision_supported(adapter: TextAdapter[E], torch: Any, model: Any) -> bool:
    placed = _placed(adapter, model)
    dtype = adapter.backend.model_dtype(placed)
    return (
        dtype in (torch.float32, torch.float16) or bool(dtype == torch.bfloat16)
    ) and not adapter.backend.device_autocast_enabled(
        torch, adapter.backend.model_device(placed)
    )


def _resolved_prompt(model: Any, options: Mapping[str, Any]) -> Any:
    resolve = getattr(model, "_resolve_prompt", None)
    prompt, name = options.get("prompt"), options.get("prompt_name")
    if prompt is not None:
        # An explicit prompt wins upstream too. A name beside it is only logged there,
        # which the original does by itself and _encode asks for.
        return prompt
    if callable(resolve):
        return resolve(prompt, name)
    name = name if name is not None else getattr(model, "default_prompt_name", None)
    return (getattr(model, "prompts", None) or {}).get(name) if name else None


# encode()/predict() options whose value, given here, cannot change the output.
_NEUTRAL_ENCODE = {
    "output_value": ("sentence_embedding",),
    "precision": ("float32", None),
    "pool": (None,),
    "chunk_size": (None,),
    "truncate_dim": (None,),
}


def _is_default(signature: inspect.Signature, name: str, value: Any) -> bool:
    parameter = signature.parameters.get(name)
    if parameter is None or name in _TEXT_CALL_OPTIONS:
        return False
    default = parameter.default
    return default is not inspect.Parameter.empty and (
        value is default or (type(value) is type(default) and value == default)
    )


def _drop_neutral_options(
    model: Any, signature: inspect.Signature, options: dict[str, Any]
) -> tuple[dict[str, Any], Any]:
    """Split off options that leave the native embeddings or scores unchanged.

    Returns the remaining options and the prompt that goes in front of every text.
    """
    kept = {
        name: value
        for name, value in options.items()
        if not _is_default(signature, name, value)
        and not _is_neutral(model, name, value)
    }
    return kept, _resolved_prompt(model, options)


def _holds_model(model: Any, value: Any) -> bool:
    """Whether a device as a caller writes it, such as ``"cuda"`` or 0, is the one of the model."""
    device = getattr(model, "device", None)
    if value is None or str(value) == str(device):
        return True
    import torch  # type: ignore[import-not-found]

    try:
        return bool(torch.empty(0, device=value).device == device)  # as the library finds out
    except (AssertionError, RuntimeError, TypeError):
        return False  # it has its own error for such a device


def _is_neutral(model: Any, name: str, value: Any) -> bool:
    if name == "device":
        return _holds_model(model, value)
    if name == "task":
        # Only a Router reads it, and the comparison before every call refuses one.
        return value in (None, "query", "document")
    if name in ("prompt", "prompt_name"):
        return True  # checked together after prompt resolution
    return value in _NEUTRAL_ENCODE.get(name, ())


_ENCODE_OPTIONS = ("normalize_embeddings", "truncate_dim")


def _encode_gate(
    adapter: TextAdapter[E],
    torch: Any,
    model: Any,
    options: dict[str, Any],
    prompt: Any,
    batch: int | None,
    items: list[str] | None,
) -> tuple[list[str], int] | str:
    """Return the covered ``(items, batch)``, or the first reason the call is not."""
    if prompt and not isinstance(prompt, str):
        return "a prompt that is not a string"
    if batch is None:
        rejected = sorted(options.keys() - _TEXT_CALL_OPTIONS - set(_ENCODE_OPTIONS))
        return f"encode options {rejected or ['batch_size']}"
    if items is None:
        return "input is not a string or several strings"
    if not _text_precision_supported(adapter, torch, model):
        return "model precision"
    return items, batch


def _encode(adapter: TextAdapter[E], original: Callable[..., Any]) -> Any:
    signature = inspect.signature(original)

    @wraps(original)
    def encode(self: Any, *args: Any, **kwargs: Any) -> Any:
        state = adapter.patches.state(self)
        if state is None:
            return original(self, *args, **kwargs)
        inputs, given = _bind_text_call(signature, self, args, kwargs)
        options, prompt = _drop_neutral_options(self, signature, given)
        batch = _text_batch(options, *_ENCODE_OPTIONS)
        progress = _shows_progress(
            options, "sentence_transformers.sentence_transformer.model"
        )
        items = _with_prompt(prompt, _sentences(inputs))
        torch = adapter.backend.torch_module()
        truncate = options.get("truncate_dim")

        def compare() -> tuple[list[str], int] | str:
            return _live_reason(adapter, self, items or (), bool(prompt)) or _encode_gate(
                adapter, torch, self, options, prompt, batch, items
            )

        def embeddings(rows: list[str], size: int, meanwhile: Callable[[], None] | None = None) -> Any:
            with _progress(progress, len(rows), size) as done:
                return embed(
                    adapter.variants,
                    state.native,
                    rows,
                    batch_size=size,
                    max_length=getattr(self, "max_seq_length", None),
                    normalize=bool(options.get("normalize_embeddings", False)),
                    truncate_dim=getattr(self, "truncate_dim", None)
                    if truncate is None
                    else truncate,
                    meanwhile=meanwhile,
                    done=done,
                )

        covered = compare()
        if isinstance(covered, str):
            return adapter.backend.delegate(
                state.record, original, covered, self, *args, **kwargs
            )

        if given.get("prompt") is not None and given.get("prompt_name") is not None:
            self._resolve_prompt(given["prompt"], given["prompt_name"])  # logs that it takes the prompt

        def infer() -> Any:
            output = embeddings(*covered)
            return _text_output(
                torch,
                output,
                self,
                options,
                isinstance(inputs, str),
                dtype=adapter.backend.model_dtype(_placed(adapter, self)),
                reranked=False,
            )

        _evaluate(self)
        with torch.inference_mode():
            return adapter.backend.run_accelerated(
                state.record, "text_enc encode", infer
            )

    return encode


def _activation(model: Any, options: Mapping[str, Any]) -> Any:
    """Return the function on top of the logits: that of the call, else that of the model."""
    called = options.get("activation_fn")
    return getattr(model, "activation_fn", None) if called is None else called


def _can_rerank(model: Any, options: dict[str, Any], torch: Any) -> bool:
    activation = _activation(model, options)
    return (
        getattr(model, "default_prompt_name", None) is None
        and not getattr(model, "prompts", None)
        and options.get("activation_fct") is None
        and (
            activation is None
            or type(activation) in (torch.nn.Identity, torch.nn.Sigmoid)
        )
    )


def _rerank_values(torch: Any, model: Any, scores: Any, options: dict[str, Any]) -> Any:
    # Scores that leave as numpy stay where they are: two copies take longer than the activation.
    numpy = options.get("convert_to_numpy", True)
    stays = numpy and not options.get("convert_to_tensor", False)
    device = "cpu" if stays else getattr(model, "device", None)
    values = torch.as_tensor(scores, device=device)
    activation = _activation(model, options)
    if activation is not None:
        values = activation(values)
    if options.get("apply_softmax") and values.ndim == 2:
        values = values.softmax(dim=-1)
    return values


_RERANK_OPTIONS = ("apply_softmax", "activation_fn", "activation_fct")


def _rerank_gate(
    adapter: TextAdapter[E],
    torch: Any,
    model: Any,
    batch: int | None,
    pairs: tuple[list[tuple[str, str]], bool] | None,
    prompt: Any,
    options: dict[str, Any],
) -> tuple[int, list[tuple[str, str]], bool] | str:
    if batch is None:
        rejected = sorted(options.keys() - _TEXT_CALL_OPTIONS - set(_RERANK_OPTIONS))
        return (
            f"predict options {rejected}"
            if rejected
            else "predict batch size"
        )
    if prompt:
        return "a non-empty prompt"
    if pairs is None:
        return "input is not a list of text pairs"
    if reason := _live_reason(adapter, model, chain.from_iterable(pairs[0])):
        return reason
    if not _text_precision_supported(adapter, torch, model):
        return "model precision"
    if not _can_rerank(model, options, torch):
        return "prompt or activation function"
    return batch, pairs[0], pairs[1]


def _rerank(adapter: TextAdapter[E], original: Callable[..., Any]) -> Any:
    signature = inspect.signature(original)

    @wraps(original)
    def predict(self: Any, *args: Any, **kwargs: Any) -> Any:
        state = adapter.patches.state(self)
        if state is None:
            return original(self, *args, **kwargs)
        inputs, options = _bind_text_call(signature, self, args, kwargs)
        options, prompt = _drop_neutral_options(self, signature, options)
        batch = _text_batch(options, *_RERANK_OPTIONS)
        progress = _shows_progress(options, "sentence_transformers.cross_encoder.model")
        pairs = _sentence_pairs(inputs)
        torch = adapter.backend.torch_module()
        compare = partial(_rerank_gate, adapter, torch, self, batch, pairs, prompt, options)
        limit = getattr(self, "max_length", None)
        covered = compare()
        if isinstance(covered, str):
            return adapter.backend.delegate(
                state.record, original, covered, self, *args, **kwargs
            )
        batch, items, single = covered

        def scored() -> Any:
            import numpy as np  # type: ignore[import-not-found]

            groups = [items[start : start + batch] for start in range(0, len(items), batch)]
            stream = getattr(state.native, "rerank_batches", None)
            results = (
                stream(groups, max_length=limit)
                if stream is not None
                else (state.native.rerank(group, max_length=limit) for group in groups)
            )
            scores = []
            with _progress(progress, len(items), batch) as done:
                for values in results:
                    scores.append(values)
                    if done is not None:
                        done()
            return np.concatenate(scores)

        def infer() -> Any:
            scores = scored()
            values = _rerank_values(torch, self, scores, options)
            return _text_output(torch, values, self, options, single, reranked=True)

        with torch.inference_mode():
            _evaluate(self)
            return adapter.backend.run_accelerated(
                state.record, "text_enc predict", infer
            )

    return predict
