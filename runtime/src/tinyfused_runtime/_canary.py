# SPDX-License-Identifier: MIT
"""Canary 1B v2 speech recognition from Transformers' processor and speech pipeline."""

from __future__ import annotations

import sys
from copy import deepcopy
from functools import partial, wraps
from inspect import getattr_static
from pathlib import Path
from typing import Any, NamedTuple

from ._florence2 import supports_search
from ._generation_methods import (
    LazyHandle,
    monolith_qualified,
    preserve_methods,
    sdk_method,
)
from ._native_hooks import CANARY_MODEL_MODULE
from ._release_trial import newer
from ._torch_state import FingerprintState, plain_layer, supports_device

# nvidia/canary-1b-v2 at d455706339a6b32e1aa40f82c713a482a0c938e2.
CHECKPOINT = {
    "config.json": "e6818410f7dd0a460a4f09324d5fb4ec76b64410416e1ce172e06658335b2aa2",
    "generation_config.json": "e7c62fe7fbc09a036f7a2be62f02491c71720a5557c7d761f18262ed54191cb4",
    "processor_config.json": "07936c62f5d52898d05fc0c78b632121413cebc35e194432c7230196f3638e4a",
    "tokenizer.json": "286dd42a7b27e15332195df556c2df6d383bb4c4869774b055e1666a72e6bc64",
    "model.safetensors": "4f6d381f6a939b95e9f8516212148b701e9b3805d26462c4c3e9e34f3d89b6f8",
}
_START, _PAD, _EOS, _VOCAB = 7, 2, 3, 16384
_OPTIONS = {
    "input_features",
    "attention_mask",
    "decoder_input_ids",
    "max_new_tokens",
    "num_beams",
    "do_sample",
    "early_stopping",
    "length_penalty",
    "no_repeat_ngram_size",
}
MAX_NEW_TOKENS = 256  # what the speech pipeline asks for, and the longest compared
MAX_PROMPT = 64  # rows of the native decoder's prefill
MAX_FRAMES = 4096  # 40.96 s, the native encoder's buffers
_CLASS = "CanaryForConditionalGeneration"


def qualified(hooks: Any, directory: Path) -> bool:
    # The packer prefers a shard index over the verified monolith.
    return monolith_qualified(hooks, directory, CHECKPOINT)


class _Handle(LazyHandle):
    """Open at most one encoder after the model reaches its target device."""

    def _open(self) -> Any:
        if not qualified(self.hooks, self.directory):
            raise ValueError("unqualified Canary checkpoint")
        native = self.engine.from_pretrained(
            self.directory, enc_quant="fp16", dec_quant="fp16"
        )
        if not native.supports_features:
            native.close()
            raise ValueError("Canary library has no feature encoder")
        return native


def _settings(model: Any) -> tuple[Any, ...] | None:
    """Snapshot behavior that is absent from state_dict."""
    result = [
        getattr_static(model, name, None)
        for name in ("prepare_inputs_for_generation", "get_encoder", "get_decoder")
    ]
    for _, layer in model.named_modules():
        if getattr(layer, "_state_dict_pre_hooks", None) or getattr(
            layer, "_state_dict_hooks", None
        ):
            return None
        result.append(
            (
                getattr_static(layer, "forward", None),
                getattr(layer, "scaling", None),
                getattr(layer, "eps", None),
            )
        )
    return tuple(result)


class Search(NamedTuple):
    """How stock would choose the tokens of a request."""

    limit: int
    beams: int = 1
    ngram: int = 0
    length_penalty: float = 1.0
    early_stopping: bool | str = True


def _beam_search(
    values: dict[str, Any], limit: int, beams: int, ngram: int, rules: tuple[Any, ...]
) -> Search | str:
    if beams == 1:  # greedy search uses neither the penalty nor the end rule
        return Search(limit, 1, ngram)
    early, penalty = values["early_stopping"], values["length_penalty"]
    if type(early) not in (bool, str) or early not in rules:
        return f"early_stopping={early!r}"
    if not supports_search(0, penalty):
        return f"length_penalty={penalty!r} (native -1 to 4)"
    return Search(limit, beams, ngram, float(penalty), early)


def read_search(options: dict[str, Any], rules: tuple[Any, ...]) -> Search | str:
    """Return the search that a call asks for, or why stock has to run it.

    The generation config is the checkpoint's, so an option that is missing or None has
    the default of Transformers.
    """
    unknown = sorted(options.keys() - _OPTIONS)
    if unknown:
        return f"generate options {unknown}"
    limit = options.get("max_new_tokens")
    if type(limit) is not int or not 1 <= limit <= MAX_NEW_TOKENS:
        return f"max_new_tokens={limit!r} (native 1 to {MAX_NEW_TOKENS})"
    values: dict[str, Any] = {
        "num_beams": 1,
        "do_sample": False,
        "early_stopping": False,
        "length_penalty": 1.0,
        "no_repeat_ngram_size": 0,
    }
    values |= {k: options[k] for k in values if options.get(k) is not None}
    beams, ngram = values["num_beams"], values["no_repeat_ngram_size"]
    if values["do_sample"] is not False:
        return "do_sample"
    if type(beams) is not int or not 1 <= beams <= 8:
        return f"num_beams={beams!r} (native 1 to 8)"
    if not supports_search(ngram, 1.0):
        return f"no_repeat_ngram_size={ngram!r}"
    return _beam_search(values, limit, beams, ngram, rules)


def check_tokens(tokens: list[int], limit: int) -> None:
    """Reject partial results, extra tokens after EOS and invalid native IDs."""
    if not (0 < len(tokens) <= limit and (len(tokens) == limit or tokens[-1] == _EOS)):
        raise RuntimeError("invalid Canary hypothesis length")
    if _EOS in tokens[:-1] or any(not 0 <= t < _VOCAB for t in tokens):
        raise RuntimeError("invalid Canary hypothesis token")


def _original(model: Any, _ref: Any) -> bool:
    module = sys.modules.get(CANARY_MODEL_MODULE)
    found = getattr(sys.modules.get("transformers"), "__version__", None)
    return (
        module is not None
        and (found == "5.27.0" or newer("transformers", found, ("5.27.0",)))
        and type(model) is vars(module).get(_CLASS)
        and all(
            name not in vars(model) and sdk_method(type(model), name)
            for name in ("generate", "forward", "prepare_inputs_for_generation")
        )
    )


def _valid_features(torch: Any, features: Any) -> bool:
    return bool(
        features.dtype == torch.float32
        and features.ndim == 3
        and features.shape[2] == 128
        and 0 not in features.shape
    )


def _strided_on_device(torch: Any, device: Any, tensors: tuple[Any, ...]) -> bool:
    return all(
        type(item) is torch.Tensor
        and item.layout == torch.strided
        and item.device == device
        for item in tensors
    )


def _reject_inputs(torch: Any, device: Any, request: dict[str, Any]) -> str | None:
    """Return why the native engine cannot take these tensors, or None."""
    features: Any = request.get("input_features")
    prompt: Any = request.get("decoder_input_ids")
    mask: Any = request.get("attention_mask")
    tensors = (features, mask) if prompt is None else (features, mask, prompt)
    if not _strided_on_device(torch, device, tensors):
        return "input tensors"
    if not _valid_features(torch, features):
        return "input features"
    if features.shape[1] > MAX_FRAMES + 1:
        return f"audio longer than {MAX_FRAMES} frames"
    if prompt is not None and not _prompt(torch, prompt, len(features)):
        return "decoder prompt"
    if not _mask(torch, mask, features) or not torch.isfinite(features).all():
        return "attention mask or nonfinite features"
    return None


def _prompt(torch: Any, prompt: Any, rows: int) -> bool:
    # Stock puts the start token before a prompt without it.
    return bool(
        prompt.dtype == torch.long
        and prompt.ndim == 2
        and prompt.shape[0] == rows
        and 1 <= prompt.shape[1] <= MAX_PROMPT
        and (prompt[:, 0] == _START).all()
        and ((prompt >= 0) & (prompt < _VOCAB)).all()
        and ((prompt != _PAD) & (prompt != _EOS)).all()
    )


def _mask(torch: Any, mask: Any, features: Any) -> bool:
    # ParakeetFeatureExtractor pads with zeros after each recording, and with at least
    # one frame after the longest.
    if (
        mask.dtype not in (torch.long, torch.bool, torch.int32)
        or mask.shape != features.shape[:2]
        or not ((mask == 0) | (mask == 1)).all()
    ):
        return False
    lengths = mask.sum(1)
    prefix = torch.arange(mask.shape[1], device=mask.device) < lengths[:, None]
    return bool(
        (mask.bool() == prefix).all()
        and lengths.min() >= 1
        and lengths.max() == mask.shape[1] - 1
        and not features[~prefix].any()
    )


def _decode(torch: Any, native: Any, request: dict[str, Any], search: Search) -> Any:
    features = request["input_features"]
    lengths = request["attention_mask"].sum(1).tolist()
    prompt = request.get("decoder_input_ids")
    prompts = [[_START]] * len(lengths) if prompt is None else prompt.tolist()
    options: dict[str, Any] = {}
    if search.beams > 1:
        options = {
            "beam_size": search.beams,
            "length_penalty": search.length_penalty,
            "early_stopping": search.early_stopping,
        }
    if search.ngram:
        options["no_repeat_ngram"] = search.ngram
    rows = []
    for row, start, frames in zip(features, prompts, lengths):
        values = row[:frames].detach().cpu().contiguous().numpy()
        # A second encode on this handle replaces the cross-attention cache.
        with native._call_lock:
            native.encode_features(values)
            tokens = native.decode(
                start, max_new_tokens=search.limit, dec_quant="fp16", **options
            ).tokens
        check_tokens(tokens, search.limit)
        rows.append(start + tokens)
    longest = max(map(len, rows))
    padded = [row + [_PAD] * (longest - len(row)) for row in rows]
    return torch.tensor(padded, dtype=torch.long, device=features.device)


class _GenerationGuard:
    """Compare each request to the model that owns the packed weights."""

    def __init__(
        self, torch: Any, model: Any, directory: Path, settings: tuple[Any, ...]
    ) -> None:
        self.torch = torch
        self.model = model
        self.config = deepcopy(model.config)
        self.settings = settings
        self.generation = type(model.generation_config).from_pretrained(
            directory, local_files_only=True
        )
        self.state = FingerprintState(
            torch,
            model,
            dtype=(torch.float32, torch.int64),
            include_buffers=True,
        )

    def reject(
        self, hooks: Any, target: str, args: tuple[Any, ...], request: dict[str, Any]
    ) -> str | None:
        if args:
            return "positional inputs"
        if self.generation != self.model.generation_config:
            return "generation_config settings"
        if not self._unchanged():
            return "model settings changed"
        device = self.model.device
        if not supports_device(device, target):
            return "model device"
        reason = _reject_inputs(self.torch, device, request)
        if reason:
            return reason
        if hooks.autocast_enabled(
            self.torch, request["input_features"]
        ) or not self.state.matches(self.torch, self.model, device):
            return "model state or context changed"
        return None

    def _unchanged(self) -> bool:
        return bool(
            self.config == self.model.config
            and plain_layer(self.model)
            and self.settings == _settings(self.model)
        )


def _attach(
    hooks: Any,
    engine: Any,
    model: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    record: dict[str, Any],
) -> Any:
    hooks.load_options(args, options, *hooks.HF_LOAD_OPTIONS)
    torch = hooks.torch_module()
    target = "cuda" if hooks._BACKEND == "cuda" else "mps"
    if not supports_device(None, target) or not plain_layer(model):
        raise ValueError("Canary requires the default GPU and an unmodified SDK model")
    directory = hooks.snapshot_path(ref, model, {**options, "local_files_only": True})
    settings = _settings(model)
    if settings is None or not qualified(hooks, directory):
        raise ValueError("unqualified Canary checkpoint")
    guard = _GenerationGuard(torch, model, directory, settings)
    original = model.generate
    native = _Handle(hooks, engine, directory)
    rules = getattr(engine, "early_stopping_values", ())
    record["effective_precision"] = "fp16"

    @wraps(original)
    def generate(*args: Any, **kwargs: Any) -> Any:
        search = read_search(kwargs, rules)
        if isinstance(search, str):
            return hooks.delegate(record, original, search, *args, **kwargs)
        reason = guard.reject(hooks, target, args, kwargs)
        if reason:
            return hooks.delegate(record, original, reason, *args, **kwargs)
        try:
            handle = native.get()
        except (OSError, RuntimeError, ValueError, ImportError) as error:
            return hooks.delegate(
                record, original, f"Canary unavailable: {error}", **kwargs
            )
        return hooks.run_accelerated(
            record, "canary generate", _decode, torch, handle, kwargs, search
        )

    return native, {"generate": preserve_methods(hooks, model, record, generate)}


def install(hooks: Any, patches: Any, engine: Any) -> bool:
    setup = partial(_attach, hooks, engine)
    loader = patches.loader(setup, matches=_original)
    return bool(patches.install(("transformers", _CLASS, "from_pretrained", loader)))
