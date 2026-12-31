# SPDX-License-Identifier: MIT
"""Deterministic, single-speaker Gradium Phonon generation for Transformers 5.27."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from copy import deepcopy
from functools import partial, wraps
from inspect import getattr_static
from pathlib import Path
from typing import Any, NamedTuple

from ._generation_methods import LazyHandle, preserve_methods, sdk_method
from ._hook_pipeline import run_hook_call
from ._native_hooks import PHONON_MODEL_MODULE
from ._torch_state import FingerprintState, plain_layer, supports_device

_REVISION = "0a1604157a6c659480e779361a61f809451d0d49"
_CLASS = "GradiumPhononTTSForConditionalGeneration"
CHECKPOINT = {
    "config.json": "b5d0f88353638370d94035b7d73d7d6577c0554d78f8d7ecfd40490aae39ae85",
    "processor_config.json": "1ba08d75f0aba95fb494e8264e65e6b3e6b0b50981e1d49f183cb70eed58cfee",
    "generation_config.json": "ffb086e8f531b10a43bfd17a56069f90b649171a55aae98b5e9a28c8411cffc0",
    "tokenizer.5.0.0.json": "28161547feed30fa70e9ce6da0b791835db9c9720683d87f17e0327f01687cc5",
    "default-voice.safetensors": "dc537478eaadc1a5257fcda2e3501ab81e14c111a5d95a5838f350db2afd0f1a",
    "model.safetensors": "8a04cf833cfe69b67c2ec968b2d31244655b9accc84ade9c0ebcc176f2074607",
}
_TENSORS = (
    "input_ids",
    "attention_mask",
    "audio_prompt_latents",
    "audio_prompt_latents_mask",
    "frames_after_eos",
)
_KEYS = frozenset((*_TENSORS, "do_sample", "return_dict_in_generate"))
_METHODS = (
    "forward",
    "generate",
    "prepare_inputs_for_generation",
    "_sample",
    "_prepare_generation_config",
    "_get_stopping_criteria",
    "_get_logits_processor",
    "denormalize_latents",
    "sample_latent",
    "_placeholder_token_ids",
)


def _target(hooks: Any) -> str:
    return "cuda" if hooks._BACKEND == "cuda" else "mps"


def qualified(hooks: Any, directory: Path) -> bool:
    """Verify every file used to create the flow model and default voice."""
    if (directory / "model.safetensors.index.json").exists():
        return False
    return all(
        hooks.content_digest(directory / name) == digest
        for name, digest in CHECKPOINT.items()
    )


def supported(options: dict[str, Any]) -> bool:
    # The structured result includes the SDK's live KV cache.
    return (
        options.keys() == _KEYS
        and options["do_sample"] is False
        and options["return_dict_in_generate"] is False
    )


def budget(count: int) -> int:
    return math.ceil((count / 3 + 2) * 12.5)


def text_tokens(ids: list[int]) -> list[int] | None:
    if ids[:125] != [5] * 125 or ids[-1] != 4:
        return None
    text = ids[125:-1]
    # 125 voice positions + BOS + text + frame budget fit in 1024 positions
    # at 168 tokens (1019 positions), but not 169 (1025 positions).
    if not text or len(text) > 168:
        return None
    if any(t in (3, 4, 5, 6) or not 0 <= t < 4001 for t in text):
        return None
    return text


class _Prompt(NamedTuple):
    tokens: list[int]
    tail: int
    voice: Any


def _tensor(torch: Any, value: Any, device: Any, dtype: Any) -> bool:
    return bool(
        type(value) is torch.Tensor
        and value.device == device
        and value.dtype == dtype
        and value.layout == torch.strided
        and not value.is_neg()
    )


def _mask(mask: Any, shape: Any) -> bool:
    return bool(mask.shape == shape and (mask == 1).all())


def _layout(ids: Any, mask: Any, voice: Any, voice_mask: Any, tail: Any) -> bool:
    return bool(
        ids.ndim == 2
        and ids.shape[0] == 1
        and ids.shape[1] <= 1024
        and voice.shape == (1, 125, 512)
        and tail.shape == (1,)
        and _mask(mask, ids.shape)
        and _mask(voice_mask, voice.shape[:2])
    )


def _prompt(
    torch: Any, device: Any, expected: Any, options: dict[str, Any]
) -> _Prompt | None:
    for name in _TENSORS:
        dtype = torch.float32 if name == "audio_prompt_latents" else torch.long
        if not _tensor(torch, options[name], device, dtype):
            return None
    if not _layout(*(options[k] for k in _TENSORS)):
        return None
    tokens = text_tokens(options["input_ids"][0].tolist())
    tail = options["frames_after_eos"].item()
    if tokens is None or tail not in (1, 3):
        return None
    voice = options["audio_prompt_latents"][0].detach().cpu().contiguous()
    if not torch.equal(voice, expected):
        return None
    return _Prompt(tokens, tail, voice)


def _frames(native: Any, noise: Callable[[], Any], limit: int, tail: int) -> list[Any]:
    import numpy as np

    frames = []
    stop = None
    for _ in range(limit):
        result = native.step(noise(), decode_audio=False)
        z = result.latent
        if z.shape != (32,) or z.dtype != np.float32 or not np.isfinite(z).all():
            raise RuntimeError("invalid Phonon latent")
        if not math.isfinite(result.eos_logit):
            raise RuntimeError("invalid Phonon EOS score")
        frames.append(z)
        if stop is None and result.eos_logit > 4.0:
            stop = len(frames) + tail
        if len(frames) == stop:
            break
    return frames


def _generate(torch: Any, model: Any, native: Any, prompt: _Prompt) -> list[Any]:
    import numpy as np

    device = model.device

    def noise() -> Any:
        # Even with do_sample=False, PocketTTS draws once per frame before
        # multiplying by zero. Keep the same device RNG advancement.
        draw = torch.randn(1, 32, device=device, dtype=torch.float32)
        return (draw[0] * 0.0).cpu().numpy()

    with torch.no_grad(), native._call_lock:
        native.prefill(prompt.tokens, voice=prompt.voice.numpy())
        frames = _frames(native, noise, budget(len(prompt.tokens)), prompt.tail)
        normalized = torch.as_tensor(np.stack(frames), device=device).unsqueeze(0)
        return [model.denormalize_latents(normalized)[0]]


class _Handle(LazyHandle):
    _close_cuda = True

    def _open(self) -> Any:
        if self.hooks._BACKEND == "cuda" and not supports_device(None, "cuda"):
            raise ValueError("Phonon requires CUDA device zero")
        if not qualified(self.hooks, self.directory):
            raise ValueError("Phonon snapshot changed before first use")
        return self.engine.from_pretrained(self.directory, precision="fp16")


def _method(cls: type, name: str) -> bool:
    # generate and _sample are inherited from the PocketTTS mixin.
    owner = next((base for base in cls.__mro__ if name in vars(base)), None)
    return owner is not None and callable(vars(owner)[name]) and sdk_method(owner, name)


def _original(model: Any, _ref: Any) -> bool:
    module = sys.modules.get(PHONON_MODEL_MODULE)
    return (
        module is not None
        and type(model) is vars(module).get(_CLASS)
        and all(
            name not in vars(model) and _method(type(model), name) for name in _METHODS
        )
    )


def _settings(model: Any) -> tuple[Any, ...]:
    fields = (
        "forward",
        "scaling",
        "eps",
        "num_heads",
        "head_dim",
        "attention_scaling",
        "embed_audio_latents",
        "get_condition_embeds",
    )
    layers = []
    for _, layer in model.named_modules():
        if layer._state_dict_pre_hooks or layer._state_dict_hooks:
            raise ValueError("custom state handling")
        layers.append(tuple(getattr_static(layer, key, None) for key in fields))
    # The attachment itself replaces generate. preserve_methods guards its class descriptor.
    return tuple(
        getattr_static(model, k, None) for k in _METHODS if k != "generate"
    ), layers


class _Guard:
    def __init__(self, hooks: Any, model: Any, directory: Path) -> None:
        from safetensors.torch import load_file

        self.torch = hooks.torch_module()
        self.model = model
        self.config = deepcopy(model.config)
        self.settings = _settings(model)
        self.generation = type(model.generation_config).from_pretrained(
            directory, local_files_only=True
        )
        self.target = _target(hooks)
        self.voice = (
            load_file(directory / "default-voice.safetensors")["speaker_wavs"][0]
            .T.float()
            .contiguous()
        )
        self.state = FingerprintState(
            self.torch,
            model,
            dtype=(self.torch.float32, self.torch.int64),
            include_buffers=True,
        )

    def unchanged(self) -> bool:
        return bool(
            plain_layer(self.model)
            and self.config == self.model.config
            and self.generation == self.model.generation_config
            and self.settings == _settings(self.model)
            and self.state.matches(self.torch, self.model, self.model.device)
        )

    def _eager(self, hooks: Any, voice: Any) -> bool:
        # Tracing would bake the prompt IDs and NumPy result into the graph.
        return not (
            self.torch.jit.is_tracing()
            or self.torch.compiler.is_compiling()
            or hooks.autocast_enabled(self.torch, voice)
        )

    def prepare(
        self, hooks: Any, args: tuple[Any, ...], options: dict[str, Any]
    ) -> _Prompt | None:
        if args or not supported(options):
            return None
        try:
            device = self.model.device
            if not supports_device(device, self.target) or not self._eager(
                hooks, options["audio_prompt_latents"]
            ):
                return None
            prompt = _prompt(self.torch, device, self.voice, options)
            if prompt is not None and self.unchanged():
                return prompt
        except (ValueError, TypeError, RuntimeError, AttributeError):
            return None
        return None


def _attach(
    hooks: Any,
    engine: Any,
    model: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    record: dict[str, Any],
) -> Any:
    hooks.load_options(
        args,
        options,
        "dtype",
        "local_files_only",
        "revision",
        "cache_dir",
        "token",
        "device_map",
    )
    torch = hooks.torch_module()
    config = options.get("config")
    # The guard reads the weights where they are. A model split over devices has
    # dispatch hooks, which plain_layer refuses.
    if (
        (config is not None and not hooks._checkpoint_config(config, ref, options))
        or not plain_layer(model)
        or model.device.type not in ("cpu", _target(hooks))
    ):
        raise ValueError("Phonon requires a plain FP32 checkpoint load")
    directory = hooks.snapshot_path(ref, model, {**options, "local_files_only": True})
    if not qualified(hooks, directory):
        raise ValueError("unqualified Phonon 31M English snapshot")
    guard = _Guard(hooks, model, directory)
    original = model.generate
    native = _Handle(hooks, engine, directory)
    record.update(revision=_REVISION, effective_precision="fp16")

    def _prepare(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, Any] | str:
        prompt = guard.prepare(hooks, args, kwargs)
        if prompt is None:
            return "unsupported Phonon request or state"
        try:
            handle = native.get()
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            return str(error)
        return handle, prompt

    @wraps(original)
    def generate(*args: Any, **kwargs: Any) -> Any:
        return run_hook_call(
            hooks,
            record,
            original,
            "Phonon generate",
            lambda: _prepare(args, kwargs),
            lambda prepared: _generate(torch, model, prepared[0], prepared[1]),
            *args,
            **kwargs,
        )

    return native, {"generate": preserve_methods(hooks, model, record, generate)}


def install(hooks: Any, patches: Any, engine: Any) -> bool:
    from ._release_trial import usable

    if not usable("transformers", "5.27.0"):
        return False
    loader = patches.loader(partial(_attach, hooks, engine), matches=_original)
    return bool(patches.install(("transformers", _CLASS, "from_pretrained", loader)))
