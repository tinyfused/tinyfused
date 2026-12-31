# SPDX-License-Identifier: MIT
"""GLiNER 0.2.21 entity predictions. Direct forwards always return SDK outputs."""

from __future__ import annotations

import json
from collections.abc import Callable
from copy import deepcopy
from functools import partial, wraps
from importlib import import_module
from inspect import Signature, signature
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from ._native_hooks import distribution_version
from ._torch_state import Float32FingerprintState, supports_device

MODEL_ID = "urchade/gliner_small-v2.1"
REVISION = "4e091416cf7c3481db542c2a3d26156916f3a47f"
ENCODER_REVISION = "a36c739020e01763fe789b4b85e2df55d6180012"
CHECKPOINT = {
    "gliner_config.json": "eb963bd7182a1eaed4d170a87348ab62de6fc4eb30cfa7130c80846fee43d0ac",
    "pytorch_model.bin": "1d4e83e4e4ae4ae0a4fbc81a32ee6de480fb341650d73e808088bb2800312de4",
}


def _source(ref: Any, options: dict[str, Any]) -> Path:
    if ref == MODEL_ID and not Path(ref).exists():
        # Resolve only the cache populated by the original SDK loader.
        hub = import_module("huggingface_hub")
        path = hub.try_to_load_from_cache(
            ref,
            "gliner_config.json",
            cache_dir=options.get("cache_dir"),
            revision=options.get("revision"),
        )
        if not isinstance(path, str) or Path(path).parent.name != REVISION:
            raise ValueError("unverified GLiNER Hub snapshot")
        return Path(path).parent
    return Path(ref)


def _check_encoder(model: Any) -> None:
    torch_version = (distribution_version("torch") or "").split("+")[0]
    if distribution_version("transformers") != "4.57.6" or torch_version != "2.8.0":
        raise ValueError("untested GLiNER encoder SDK")
    if type(model) is not import_module("gliner").GLiNER or model.onnx_model:
        raise ValueError("expected a PyTorch GLiNER model")
    encoder = model.model.token_rep_layer.bert_layer.model
    if (
        type(encoder) is not import_module("transformers").DebertaV2Model
        or encoder.config._commit_hash != ENCODER_REVISION
    ):
        raise ValueError("expected the pinned GLiNER small DeBERTa encoder")


def _checkpoint(hooks: Any, model: Any, ref: Any, options: dict[str, Any]) -> None:
    _check_encoder(model)
    source = _source(ref, options)
    if (source / "tokenizer_config.json").exists():
        raise ValueError("local GLiNER tokenizer override")
    if (source / "model.safetensors").exists() or any(
        hooks.content_digest(source / name) != digest
        for name, digest in CHECKPOINT.items()
    ):
        raise ValueError("unverified GLiNER small v2.1 checkpoint")


def _pack(
    pack: Callable[..., Any], config: str, state: dict[str, Any], out: Path
) -> None:
    # Feed the loaded weights and encoder config to the existing packer. This
    # also avoids resolving the encoder a second time against a moving Hub ref.
    with TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp)
        (path / "gliner_config.json").write_text(config, encoding="utf-8")
        import_module("safetensors.numpy").save_file(state, path / "model.safetensors")
        pack(path, out, fp32=True)


class _Batch(NamedTuple):
    ids: NDArray[np.int64]
    starts: NDArray[np.int32]
    prompts: NDArray[np.int32]
    attention: NDArray[np.int64]


def _canonical_spans(
    data: dict[str, Any], lengths: NDArray[np.int64], width: int
) -> bool:
    """Native scoring fixes the candidate endpoints; custom grids need the SDK."""
    mask = data["span_mask"]
    indices = data["span_idx"]
    start, offset = np.divmod(np.arange(int(lengths.max()) * width), width)
    end = start + offset
    valid = end < lengths[:, None]
    if (
        mask.dtype != np.bool_
        or indices.dtype != np.int64
        or not np.array_equal(mask, valid)
        or indices.shape != (*valid.shape, 2)
    ):
        return False
    expected = np.column_stack((start, end))
    return bool(
        np.array_equal(indices[valid], np.broadcast_to(expected, indices.shape)[valid])
    )


def _word_layout(
    words: NDArray[np.int64],
    indices: NDArray[np.intp],
    markers: NDArray[np.intp],
    mask: NDArray[np.int64],
    count: int,
) -> bool:
    return bool(
        np.array_equal(words[indices], np.arange(1, count + 1))
        and mask[indices].all()
        and mask[markers].all()
    )


def _valid_grid(
    ids: NDArray[Any], mask: NDArray[Any], words: NDArray[Any], lengths: NDArray[Any]
) -> bool:
    return bool(
        ids.ndim == 2
        and ids.size
        and mask.shape == words.shape == ids.shape
        and lengths.shape == (len(ids), 1)
        and all(a.dtype == np.int64 for a in (ids, mask, words, lengths))
        and np.isin(mask, (0, 1)).all()
    )


# Both engines take 2,048 tokens, but on longer rows the CUDA one was slower than the SDK.
_MAX_TOKENS = 128
# The engine takes 64 rows. With this many tokens and labels no other size of it is reached.
_MAX_TEXTS = 64


def _valid_ids(ids: NDArray[np.int64], vocab_size: int) -> bool:
    return bool(
        ids.shape[1] <= _MAX_TOKENS and np.all(ids >= 0) and np.all(ids < vocab_size)
    )


_INPUTS = {
    "input_ids",
    "attention_mask",
    "words_mask",
    "text_lengths",
    "span_idx",
    "span_mask",
}


def _neutral_types(data: dict[str, Any]) -> bool:
    if "token_type_ids" not in data:
        return True
    types = data["token_type_ids"]
    ids = data["input_ids"]
    return bool(
        types.dtype == np.int64 and types.shape == ids.shape and not types.any()
    )


def _host_arrays(hooks: Any, data: dict[str, Any]) -> dict[str, NDArray[Any]] | None:
    if data.keys() not in (_INPUTS, _INPUTS | {"token_type_ids"}):
        return None
    try:
        data = {key: hooks.as_array(value) for key, value in data.items()}
    except (TypeError, ValueError, RuntimeError):
        return None
    if not all(isinstance(value, np.ndarray) for value in data.values()):
        return None
    return data


def _row_positions(
    ids: NDArray[Any],
    mask: NDArray[Any],
    words: NDArray[Any],
    lengths: NDArray[Any],
    class_token_index: int,
    classes: int,
) -> tuple[NDArray[np.int32], NDArray[np.int32]] | None:
    starts = np.full((len(lengths), int(lengths.max())), -1, dtype=np.int32)
    prompts = np.zeros((len(lengths), classes), dtype=np.int32)
    for row, count in enumerate(lengths):
        indices = np.flatnonzero(words[row])
        markers = np.flatnonzero(ids[row] == class_token_index)
        if len(markers) != classes or not _word_layout(
            words[row], indices, markers, mask[row], count
        ):
            return None
        starts[row, :count] = indices
        prompts[row] = markers
    return starts, prompts


def _batch(
    hooks: Any, fields: dict[str, Any], config: Any, classes: int
) -> _Batch | None:
    data = _host_arrays(hooks, fields)
    if data is None or not _neutral_types(data):
        return None
    ids = data["input_ids"]
    mask = data["attention_mask"]
    words = data["words_mask"]
    lengths = data["text_lengths"]
    if not _valid_grid(ids, mask, words, lengths) or not _valid_ids(
        ids, config.vocab_size
    ):
        return None
    lengths = lengths.ravel()
    if not np.all((lengths > 0) & (lengths < ids.shape[1])) or not _canonical_spans(
        data, lengths, config.max_width
    ):
        return None
    positions = _row_positions(
        ids, mask, words, lengths, config.class_token_index, classes
    )
    if positions is None:
        return None
    return _Batch(ids, *positions, mask)


def _score(torch: Any, native: Any, batch: _Batch, device: Any) -> Any:
    scores = native.score_spans(
        batch.ids, batch.starts, batch.prompts, attention_mask=batch.attention
    )
    return torch.from_numpy(scores).to(device)


def _strings(values: Any, limit: int) -> bool:
    return (
        type(values) is list
        and 1 <= len(values) <= limit
        and all(type(s) is str and s for s in values)
    )


def _classes(sig: Signature, args: tuple[Any, ...], kwargs: dict[str, Any]) -> int:
    try:
        call = sig.bind(*args, **kwargs)
    except TypeError:
        return 0
    call.apply_defaults()
    values = call.arguments
    texts, labels = values["texts"], values["labels"]
    if (
        not _strings(texts, _MAX_TEXTS)
        or not _strings(labels, 128)
        or type(values["flat_ner"]) is not bool
        or type(values["multi_label"]) is not bool
        or type(values["threshold"]) not in (int, float)
        or not 0 <= values["threshold"] <= 1
    ):
        return 0
    return len(set(labels))


def _supports(device: Any, target: str) -> bool:
    return supports_device(None if device.type == "cpu" else device, target)


def _target(model: Any, backend: str) -> str:
    target = "mps" if backend == "metal" else "cuda"
    if not _supports(model.device, target):
        raise ValueError("unsupported GLiNER device")
    return target


def _check_card(torch: Any, backend: str) -> None:
    """Leave cards before Ampere to the SDK, which was faster on a T4 in all cases."""
    if backend == "cuda" and torch.cuda.get_device_capability(0)[0] < 8:
        raise ValueError("the SDK was faster on a Tesla T4, so cards before Ampere stay with it")


def _inference(hooks: Any, torch: Any, model: Any, target: str) -> bool:
    device = model.device
    return (
        not model.training
        and not hooks.device_autocast_enabled(torch, device)
        and _supports(device, target)
    )


def _original_batch(torch: Any, method: Any) -> bool:
    # The pinned SDK decorates the public method once with torch.no_grad.
    # An additional custom wrapper could inspect or mutate its bound instance.
    code = method.__func__.__code__
    if code is not torch.no_grad()(lambda: None).__code__:
        return False
    wrapped = method.__wrapped__.__code__
    return bool(
        wrapped.co_filename == import_module("gliner.model").__file__
        and wrapped.co_name == "batch_predict_entities"
    )


def _setup(
    hooks: Any,
    engine: Any,
    pack: Callable[..., Any],
    version: str,
    model: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    record: dict[str, Any],
) -> Any:
    hooks.load_options(
        args,
        options,
        "cache_dir",
        "local_files_only",
        "revision",
        "token",
        "map_location",
        "strict",
    )
    _checkpoint(hooks, model, ref, options)
    target = _target(model, record["backend"])
    torch = hooks.torch_module()
    _check_card(torch, record["backend"])
    original = model.batch_predict_entities
    if not _original_batch(torch, original):
        raise ValueError("custom GLiNER batch predictor")
    state = Float32FingerprintState(torch, model)
    config = deepcopy(model.config)
    encoded = json.dumps(config.to_dict(), sort_keys=True)
    path = hooks.cached_state_pack(
        "gliner",
        model.model.state_dict(),
        f"fp32-1:{encoded}",
        partial(_pack, pack, encoded),
        version=version,
    )
    native = engine(path)
    sig = signature(original)
    decode = model.decoder.decode
    prepare = model.prepare_model_inputs
    record.update(precision="fp32", revision=REVISION)

    @wraps(original)
    def predict(*args: Any, **kwargs: Any) -> Any:
        classes = _classes(sig, args, kwargs)
        if not classes:
            return hooks.delegate(
                record, original, "unsupported GLiNER entity arguments", *args, **kwargs
            )
        if (
            not _inference(hooks, torch, model, target)
            or model.decoder.decode != decode
            or model.prepare_model_inputs != prepare
            or model.config != config
            or not state.matches(torch, model, model.device)
        ):
            return hooks.delegate(
                record, original, "changed GLiNER model or context", *args, **kwargs
            )

        def score(**data: Any) -> Any:
            batch = _batch(hooks, data, config, classes)
            if batch is None:
                return hooks.delegate(
                    record, model.model, "unsupported GLiNER token layout", **data
                )
            return (
                hooks.run_accelerated(
                    record,
                    "GLiNER score_spans",
                    _score,
                    torch,
                    native,
                    batch,
                    model.device,
                ),
            )

        # The SDK's batch method reads only scorer result [0]. A per-call
        # receiver keeps its no_grad, preprocessing, decoding and offsets
        # without touching the model or the richer public forward result.
        receiver = SimpleNamespace(
            prepare_model_inputs=model.prepare_model_inputs,
            model=score,
            decoder=model.decoder,
        )
        return original.__func__(receiver, *args, **kwargs)

    return native, {"batch_predict_entities": predict}


def install(
    hooks: Any, patches: Any, engine: Any, pack: Callable[..., Any], *, version: str
) -> bool:
    setup = partial(_setup, hooks, engine, pack, version)
    loader = patches.loader(
        setup, lambda model, _ref: hasattr(type(model), "batch_predict_entities")
    )
    return bool(patches.install(("gliner", "GLiNER", "from_pretrained", loader)))
