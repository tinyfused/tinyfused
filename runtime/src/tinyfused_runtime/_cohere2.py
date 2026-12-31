# SPDX-License-Identifier: MIT
"""Cohere ASR v2 generation shared between native backends."""

from __future__ import annotations

import sys
from collections.abc import Callable
from copy import deepcopy
from functools import partial, wraps
from pathlib import Path
from typing import Any

from ._generation_methods import preserve_methods, sdk_method
from ._native_hooks import COHERE_MODEL_MODULE
from ._torch_state import (
    FingerprintState,
    plain_layer,
    supports_device as supports_device,
)

_VOCAB_SIZE = 16384


def original_model(model: Any, _ref: Any) -> bool:
    """Only attach to the original SDK class and its unmodified methods."""
    module = sys.modules.get(COHERE_MODEL_MODULE)
    cls = vars(module).get("CohereAsrV2ForConditionalGeneration") if module else None
    return type(model) is cls and all(
        name not in vars(model) and sdk_method(cls, name)
        for name in ("generate", "forward")
    )


def qualified_snapshot(hooks: Any, directory: Path) -> bool:
    """Match both the Nano checkpoint and its tied decoder configuration."""
    return bool(
        hooks.content_digest(directory / "config.json")
        == "257e3681520efc671c34dc065cb04efdb93cb0688ace7654ea2662e5ee506d95"
        and hooks.content_digest(directory / "model.safetensors")
        == "4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14"
    )


_ENCODER_DIMS = {
    "hidden_size": 768,
    "num_hidden_layers": 24,
    "num_attention_heads": 8,
    "intermediate_size": 2304,
    "num_mel_bins": 128,
    "subsampling_factor": 8,
    "conv_kernel_size": 9,
}
_DECODER_DIMS = {
    "hidden_size": 1024,
    "num_hidden_layers": 4,
    "num_attention_heads": 8,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "intermediate_size": 3072,
    "vocab_size": _VOCAB_SIZE,
}


def config_is_compatible(cfg: dict[str, Any]) -> tuple[bool, str | None]:
    """Require the Nano architecture compiled into the encoder and decoder."""
    if cfg.get("model_type") != "cohere_asr_v2":
        return False, f"unsupported model_type {cfg.get('model_type')}"
    ec = cfg.get("encoder_config", {})
    if any(ec.get(key) != value for key, value in _ENCODER_DIMS.items()):
        return False, "unsupported encoder dimensions"
    dc = cfg.get("decoder_config", {})
    if any(dc.get(key) != value for key, value in _DECODER_DIMS.items()):
        return False, "unsupported decoder dimensions"
    return True, None


def decode_batch(
    native: Any,
    features: Any,
    mask: Any,
    prompts: Any,
    pad_id: int,
    eos_id: int,
    max_new: int,
) -> tuple[list[list[int]], float, float, int]:
    """Decode each batch row natively; return sequences and encoder/decoder ms."""
    seqs: list[list[int]] = []
    tot_enc = tot_dec = 0.0
    tot_toks = 0
    for b in range(features.shape[0]):
        valid_t = int(mask[b].sum()) if mask is not None else features.shape[1]
        pref = [int(x) for x in prompts[b].tolist() if int(x) != pad_id]
        gen_ids, me, md = native.transcribe_features(
            features[b, :valid_t], pref, max_new_tokens=max_new
        )
        if any(not 0 <= t < _VOCAB_SIZE for t in gen_ids):
            raise RuntimeError("invalid decoder token from Cohere ASR")
        tot_enc += me
        tot_dec += md
        # Engines omit the stop token. A full budget has no room for EOS.
        generated = gen_ids[:max_new]
        tot_toks += len(generated)
        if len(generated) < max_new:
            generated.append(eos_id)
        seqs.append(prompts[b].tolist() + generated)
    return seqs, tot_enc, tot_dec, tot_toks


def valid_mask(torch: Any, features: Any, mask: Any) -> bool:
    """Only prefix masks can be represented by one valid length per clip."""
    if mask is None:
        return True
    if (
        not isinstance(mask, torch.Tensor)
        or mask.layout != torch.strided
        or mask.device != features.device
        or mask.shape != features.shape[:2]
        or mask.dtype not in (torch.bool, torch.long, torch.int32)
    ):
        return False
    lengths = mask.sum(dim=1, keepdim=True)
    expected = torch.arange(features.shape[1], device=mask.device) < lengths
    return bool((lengths > 0).all() and torch.equal(mask, expected.to(mask.dtype)))


def valid_prompt(config: Any, prompts: Any) -> bool:
    """Leave BOS insertion and all padded prompts to Transformers."""
    if len(prompts.shape) != 2 or not (0 < prompts.shape[1] <= 512):
        return False
    return all(
        row[0] == config.decoder_start_token_id
        and all(t != config.pad_token_id and 0 <= t < config.vocab_size for t in row)
        for row in prompts.tolist()
    )


def _dense_tensor(torch: Any, value: Any) -> bool:
    return (
        isinstance(value, torch.Tensor)
        and value.layout == torch.strided
        and value.device.type != "meta"
    )


# CUDA cannot launch the encoder's second layer for more frames of one clip. The processor cuts a recording into 35 s clips.
MAX_FRAMES = 32764


def _valid_features(torch: Any, features: Any) -> bool:
    return (
        _dense_tensor(torch, features)
        and features.ndim == 3
        and features.shape[2] == 128
        and all(features.shape)
        and features.shape[1] <= MAX_FRAMES
        and features.dtype in (torch.float16, torch.float32, torch.bfloat16)
        and bool(torch.isfinite(features).all())
    )


def valid_inputs(
    torch: Any, config: Any, features: Any, prompts: Any, mask: Any
) -> bool:
    """Check every clip before dispatching the first row of either SDK adapter."""
    if not _valid_features(torch, features):
        return False
    return (
        _dense_tensor(torch, prompts)
        and prompts.device == features.device
        and prompts.ndim == 2
        and prompts.dtype == torch.long
        and prompts.shape[0] == features.shape[0]
        and valid_prompt(config, prompts)
        and valid_mask(torch, features, mask)
    )


def token_budget(config: Any, options: dict[str, Any], prefix: int) -> int | None:
    """Reject invalid or oversized requests before opening the native decoder."""
    length = options.get("max_new_tokens", getattr(config, "max_new_tokens", None))
    if length is None:
        total = options.get("max_length", config.max_length)
        if type(total) is not int:
            return None
        length = total - prefix
    if type(length) is not int or length < 1 or length + prefix > 4096:
        return None
    return length


def _decode(
    torch: Any,
    native: Any,
    config: Any,
    features: Any,
    mask: Any,
    prompts: Any,
    limit: int,
) -> Any:
    sequences, _, _, _ = decode_batch(
        native,
        features.detach().cpu().to(dtype=torch.float32).contiguous().numpy(),
        None if mask is None else mask.detach().cpu().numpy(),
        prompts.detach().cpu().numpy(),
        config.pad_token_id,
        config.eos_token_id,
        limit,
    )
    width = max(map(len, sequences))
    rows = [seq + [config.pad_token_id] * (width - len(seq)) for seq in sequences]
    return torch.tensor(rows, device=prompts.device, dtype=torch.long)


def setup(
    hooks: Any,
    supported_generation: Callable[..., bool],
    open_handle: Callable[[Path], Any],
) -> Callable[..., Any]:
    """Route eligible requests on the actual Transformers model."""
    return partial(_attach, hooks, supported_generation, open_handle)


def _checkpoint(
    hooks: Any, model: Any, ref: Any, options: dict[str, Any]
) -> tuple[Path, str]:
    supported, reason = config_is_compatible(model.config.to_dict())
    if not supported or not plain_layer(model):
        raise ValueError(reason or "customized Cohere ASR model")
    directory = hooks.snapshot_path(ref, model, {**options, "local_files_only": True})
    if not (directory / "model.safetensors").is_file():
        raise ValueError("expected an unsharded local Cohere ASR snapshot")
    if not qualified_snapshot(hooks, directory):
        raise ValueError("unqualified Cohere Nano checkpoint")
    target = "cuda" if hooks._BACKEND == "cuda" else "mps"
    if not supports_device(None, target):
        raise ValueError("Cohere requires the default GPU")
    return directory, target


def _unchanged(torch: Any, model: Any, config: Any, state: FingerprintState) -> bool:
    return (
        plain_layer(model)
        and config == model.config
        and state.matches(torch, model, model.device)
    )


def _attach(
    hooks: Any,
    supported_generation: Callable[..., bool],
    open_handle: Callable[[Path], Any],
    model: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    record: dict[str, Any],
) -> Any:
    hooks.load_options(args, options, *hooks.HF_LOAD_OPTIONS, "attn_implementation")
    torch = hooks.torch_module()
    config = deepcopy(model.config)
    directory, target = _checkpoint(hooks, model, ref, options)
    state = FingerprintState(
        torch,
        model,
        dtype=(torch.bfloat16, torch.float32, torch.float16),
        include_buffers=True,
    )
    original = model.generate
    native = open_handle(directory)

    @wraps(original)
    def generate(
        input_features: Any = None, attention_mask: Any = None, **kwargs: Any
    ) -> Any:
        def stock(reason: str) -> Any:
            return hooks.delegate(
                record, original, reason, input_features, attention_mask, **kwargs
            )

        prompts: Any = kwargs.get("decoder_input_ids")
        if not supported_generation(config, model.generation_config, kwargs):
            return stock("generation options")
        if not valid_inputs(torch, config, input_features, prompts, attention_mask):
            return stock("features, decoder prompt or mask")
        if not (
            input_features.device == model.device
            and input_features.dtype == model.dtype
        ):
            return stock("input device or dtype")
        limit = token_budget(model.generation_config, kwargs, prompts.shape[1])
        if limit is None:
            return stock("token budget")
        if not (
            supports_device(model.device, target)
            and not hooks.autocast_enabled(torch, input_features)
            and _unchanged(torch, model, config, state)
        ):
            return stock("model state or context changed")
        return hooks.run_accelerated(
            record,
            "cohere2 generate",
            _decode,
            torch,
            native,
            config,
            input_features,
            attention_mask,
            prompts,
            limit,
        )

    return native, {"generate": preserve_methods(hooks, model, record, generate)}
