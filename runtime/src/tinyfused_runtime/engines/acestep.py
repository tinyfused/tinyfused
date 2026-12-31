# SPDX-License-Identifier: MIT
"""Shared ACE-Step diffusion engine and drop-in hook logic."""

from __future__ import annotations

import ctypes as C
import inspect
import math
import operator
import os
from collections.abc import Callable
from contextlib import suppress
from functools import wraps
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import (
    CTypesABI,
    load_bundled_lib,
    make_close,
    make_raise_native,
    native_call,
)

_MAX_TOKENS = 32768
_MAX_STEPS = 4096
_CHANGED = "the ACE-Step network was changed after loading"

_PTR, _INT, _REAL = C.c_void_p, C.c_int, C.c_float
_SIGNATURES = {
    "create": ([C.c_char_p, C.c_char_p, _INT], _PTR),
    "destroy": ([_PTR], None),
    "last_error": ([], C.c_char_p),
    "denoise_step": (
        [_PTR, _PTR, _INT, _PTR, _INT, _REAL, _PTR, C.c_size_t],
        _INT,
    ),
    "generate": (
        [
            _PTR,
            _PTR,
            _INT,
            _PTR,
            _INT,
            _PTR,
            _INT,
            _PTR,
            _INT,
            _INT,
            _REAL,
            _INT,
            _INT,
            _PTR,
            C.c_size_t,
        ],
        _INT,
    ),
}


def load_acestep_lib(
    lib_name: str,
    env_var: str,
    pkg_file: str | os.PathLike[str],
    loader: Callable[[str], Any],
    lib_path: str | Path | None = None,
) -> Any:
    return load_bundled_lib(
        lib_name, env_var, pkg_file, loader, CTypesABI("tf_acestep", _SIGNATURES), lib_path
    )


def _matrix(value: Any, width: int, label: str, *, patch: int = 1) -> Any:
    x = np.ascontiguousarray(value, dtype=np.float32)
    if (
        x.ndim != 2
        or x.shape[1] != width
        or not 1 <= len(x) <= _MAX_TOKENS * patch
        or len(x) % patch
        or x.size > 2**31 - 1
    ):
        raise ValueError(
            f"{label} must have shape [sequence, {width}] and align to {patch}"
        )
    if not np.isfinite(x).all() or np.max(np.abs(x)) > 65504.0:
        raise ValueError(f"{label} must contain finite FP16-range values")
    return x


def init_acestep_meta(self: Any, meta: dict[str, Any]) -> None:
    c = meta["config"]
    self.latent_channels = c["latent_channels"]
    self.cond_dim = c["cond_dim"]
    self.patch_size = c["patch_size"]
    music = c.get("music_dcae")
    self.mel_bins = 0
    if music:
        scale = 2 ** (len(music["levels"]) - 1)
        self.mel_bins = music["latent_height"] * scale
        self.audio_upsample = self.mel_bins * scale
    else:
        self.audio_upsample = (
            math.prod(stage["stride"] for stage in c["decoder"])
            if c["decoder"]
            else 0
        )


acestep_raise_native = make_raise_native(
    "tf_acestep_last_error", "ACE-Step GPU call failed"
)


acestep_close = make_close("tf_acestep_destroy")


@native_call
def acestep_denoise_step(
    self: Any, latents: Any, timestep: float, encoder_hidden_states: Any
) -> Any:
    """Return one DiT velocity prediction for a normalized timestep in [0, 1]."""
    x = _matrix(latents, self.latent_channels, "latents", patch=self.patch_size)
    cond = _matrix(encoder_hidden_states, self.cond_dim, "conditioning")
    if not 0.0 <= timestep <= 1.0:
        raise ValueError("timestep must lie in [0, 1]")
    out = np.empty_like(x)
    if self._lib.tf_acestep_denoise_step(
        self._handle,
        x.ctypes.data,
        len(x),
        cond.ctypes.data,
        len(cond),
        timestep,
        out.ctypes.data,
        out.size,
    ):
        self._raise_native()
    return out


def _validate_schedule(schedule: Any, steps: int) -> Any:
    if schedule is None:
        return None
    times = np.ascontiguousarray(schedule, dtype=np.float32)
    invalid = (
        times.shape != (steps + 1,)
        or not np.isfinite(times).all()
        or times[0] > 1
        or times[-1] < 0
        or np.any(times[1:] >= times[:-1])
    )
    if invalid:
        raise ValueError("schedule must strictly decrease within [0, 1]")
    return times


def _validate_generate_cfg(num_steps: int, cfg_scale: float, has_uncond: bool) -> int:
    steps = operator.index(num_steps)
    if not 1 <= steps <= _MAX_STEPS or not math.isfinite(cfg_scale):
        raise ValueError("Invalid ACE-Step steps or CFG scale")
    if not has_uncond and cfg_scale != 1.0:
        raise ValueError("Invalid ACE-Step steps or CFG scale")
    return steps


def _prepare_generate_args(
    engine: Any,
    noise: Any,
    encoder_hidden_states: Any,
    unconditional_hidden_states: Any,
    num_steps: int,
    cfg_scale: float,
    schedule: Any,
    decode_audio: bool,
) -> tuple[Any, Any, Any, int, Any, Any]:
    x = _matrix(noise, engine.latent_channels, "noise", patch=engine.patch_size)
    cond = _matrix(encoder_hidden_states, engine.cond_dim, "conditioning")
    uncond = (
        None
        if unconditional_hidden_states is None
        else _matrix(
            unconditional_hidden_states, engine.cond_dim, "unconditional conditioning"
        )
    )
    steps = _validate_generate_cfg(num_steps, cfg_scale, uncond is not None)
    times = _validate_schedule(schedule, steps)
    if decode_audio and (
        not engine.audio_upsample or len(x) * engine.audio_upsample >= 2**30
    ):
        raise ValueError("Missing or oversized ACE-Step stereo decoder")
    out = (
        np.empty((2, len(x) * engine.audio_upsample), np.float32)
        if decode_audio
        else np.empty_like(x)
    )
    return x, cond, uncond, steps, times, out


@native_call
def acestep_generate(
    self: Any,
    noise: Any,
    encoder_hidden_states: Any,
    *,
    unconditional_hidden_states: Any = None,
    num_steps: int = 20,
    cfg_scale: float = 1.0,
    schedule: Any = None,
    decode_audio: bool = False,
    interactive: bool | None = None,
) -> Any:
    """Integrate the flow with Euler steps and optional CFG or stereo decode."""
    x, cond, uncond, steps, times, out = _prepare_generate_args(
        self,
        noise,
        encoder_hidden_states,
        unconditional_hidden_states,
        num_steps,
        cfg_scale,
        schedule,
        decode_audio,
    )
    paced = self.interactive if interactive is None else interactive
    if self._lib.tf_acestep_generate(
        self._handle,
        x.ctypes.data,
        len(x),
        cond.ctypes.data,
        len(cond),
        None if uncond is None else uncond.ctypes.data,
        0 if uncond is None else len(uncond),
        None if times is None else times.ctypes.data,
        0 if times is None else len(times),
        steps,
        cfg_scale,
        int(decode_audio),
        int(paced),
        out.ctypes.data,
        out.size,
    ):
        self._raise_native()
    return out


def _ace_diffusion_hooks(transformer: Any) -> bool:
    # Upstream ERG temporarily changes the attention queries with forward hooks.
    return any(
        getattr(attention.to_q, "_forward_hooks", None)
        for block in getattr(transformer, "transformer_blocks", ())
        for attention in (block.attn, block.cross_attn)
    )


def _ace_latent_ok(latents: Any, native: Any) -> bool:
    if latents.ndim != 4 or not all(latents.shape):
        return False
    _, channels, height, width = latents.shape
    return (
        channels * height == native.latent_channels
        and width % native.patch_size == 0
        and width <= _MAX_TOKENS * native.patch_size
    )


def _ace_shapes(latents: Any, states: Any, times: Any, native: Any) -> bool:
    if not _ace_latent_ok(latents, native) or states.ndim != 3 or not all(states.shape):
        return False
    batch = latents.shape[0]
    state_ok = (
        states.shape[0] == batch
        and states.shape[1] <= _MAX_TOKENS
        and states.shape[2] == native.cond_dim
    )
    return state_ok and times.shape in ((), (1,), (batch,))


def _ace_mask(dropin: Any, torch: Any, mask: Any, shape: Any, device: Any) -> bool:
    return mask is None or (
        dropin.strided_tensor(torch, mask)
        and mask.device == device
        and mask.shape == shape
    )


def _ace_dtypes_ok(torch: Any, latents: Any, states: Any, times: Any) -> bool:
    float_types = (torch.float32, torch.float16, getattr(torch, "bfloat16", None))
    if latents.dtype not in float_types or states.dtype != latents.dtype:
        return False
    return times.dtype in (*float_types, torch.int32, torch.int64)


def _ace_state_lengths(dropin: Any, states: Any, state_mask: Any) -> list[int] | None:
    if state_mask is None:
        return [states.shape[1]] * states.shape[0]
    if not bool(((state_mask == 0) | (state_mask == 1)).all()):
        return None
    mask = np.asarray(dropin.as_array(state_mask == 1))
    lengths = [int(row.sum()) for row in mask]
    if any(n == 0 or not row[:n].all() for n, row in zip(lengths, mask, strict=True)):
        return None
    return lengths


def _ace_masks_ok(
    dropin: Any,
    torch: Any,
    options: dict[str, Any],
    latents: Any,
    states: Any,
    device: Any,
) -> tuple[bool, Any]:
    audio_mask = options.get("attention_mask")
    state_mask = options.get("encoder_hidden_mask")
    audio_ok = _ace_mask(
        dropin, torch, audio_mask, (latents.shape[0], latents.shape[-1]), device
    )
    state_ok = _ace_mask(dropin, torch, state_mask, states.shape[:2], device)
    if not audio_ok or not state_ok:
        return False, None
    if audio_mask is not None and not bool((audio_mask == 1).all()):
        return False, None
    return True, state_mask


def _ace_conditioning(
    dropin: Any, torch: Any, options: dict[str, Any], native: Any, transformer: Any
) -> list[int] | None:
    latents, states, times = (
        options[key] for key in ("hidden_states", "encoder_hidden_states", "timestep")
    )
    if not dropin.model_input_matches(torch, transformer, latents):
        return None
    device = latents.device
    same_dev = all(
        dropin.strided_tensor(torch, t) and t.device == device for t in (states, times)
    )
    if not same_dev or not _ace_shapes(latents, states, times, native):
        return None
    if not _ace_dtypes_ok(torch, latents, states, times):
        return None
    ok, state_mask = _ace_masks_ok(dropin, torch, options, latents, states, device)
    return _ace_state_lengths(dropin, states, state_mask) if ok else None


def _ace_predict(
    dropin: Any,
    native: Any,
    output_cls: Any,
    options: dict[str, Any],
    lengths: list[int],
) -> Any:
    source = options["hidden_states"]
    latents = np.asarray(dropin.as_array(source))
    conditioning = dropin.as_array(options["encoder_hidden_states"])
    times = np.broadcast_to(
        np.asarray(dropin.as_array(options["timestep"])), (len(latents),)
    )
    batch, channels, height, width = latents.shape
    rows = latents.reshape(batch, channels * height, width).transpose(0, 2, 1)
    velocities = np.stack(
        [
            native.denoise_step(row, float(t) / 1000, cond[:n])
            for row, t, cond, n in zip(rows, times, conditioning, lengths, strict=True)
        ]
    )
    output = dropin.tensor_like(
        velocities.transpose(0, 2, 1).reshape(latents.shape), source
    )
    if options.get("return_dict", True):
        return output_cls(sample=output, proj_losses=[])
    return (output, [])


def _make_ace_decode(
    mod: Any,
    dropin: Any,
    transformer: Any,
    loaded: Any,
    native: Any,
    output_cls: Any,
    original: Any,
    record: dict[str, Any],
) -> Callable[..., Any]:
    signature = inspect.signature(original)

    @wraps(original)
    def decode(*args: Any, **kwargs: Any) -> Any:
        if not mod._ACCELERATE_DIT.get():
            return original(*args, **kwargs)  # not a gate: outside a supported call
        if _ace_diffusion_hooks(transformer):
            return dropin.delegate(record, original, "diffusion hooks", *args, **kwargs)
        if not loaded.unchanged(transformer):
            return dropin.delegate(record, original, _CHANGED, *args, **kwargs)
        options = dict(signature.bind(*args, **kwargs).arguments)
        latents = options["hidden_states"]
        torch = dropin.torch_module()
        if not dropin.inference_context(torch, transformer, latents):
            return dropin.delegate(
                record, original, "training, grad or autocast", *args, **kwargs
            )
        lengths = _ace_conditioning(dropin, torch, options, native, transformer)
        unsupported = (
            lengths is None
            or options.get("output_length", 0) != latents.shape[-1]
            or options.get("ssl_hidden_states") is not None
            or options.get("block_controlnet_hidden_states") is not None
        )
        if unsupported:
            return dropin.delegate(
                record, original, "conditioning mask or DiT options", *args, **kwargs
            )
        return dropin.run_accelerated(
            record,
            "acestep.decode",
            _ace_predict,
            dropin,
            native,
            output_cls,
            options,
            lengths,
        )

    return decode


def _ace_setup_impl(
    mod: Any,
    dropin: Any,
    pipeline: Any,
    checkpoint: Any,
    record: dict[str, Any],
) -> Any:
    transformer = pipeline.ace_step_transformer
    loaded = mod._LOADED.get(pipeline)
    if loaded is None:
        raise ValueError("the hook has not seen how the ACE-Step network was loaded")
    if not loaded.unchanged(transformer):
        raise ValueError(_CHANGED)
    from acestep.models.ace_step_transformer import (  # type: ignore[import-not-found]
        Transformer2DModelOutput,
    )

    native = mod._load_ace_step(pipeline, checkpoint)
    decode = _make_ace_decode(
        mod,
        dropin,
        transformer,
        loaded,
        native,
        Transformer2DModelOutput,
        transformer.decode,
        record,
    )
    return native, {"ace_step_transformer.decode": decode}


def _ace_call_supported(pipeline: Any, options: dict[str, Any]) -> bool:
    return (
        options.get("scheduler_type", "euler") == "euler"
        and options.get("task", "text2music") == "text2music"
        and options.get("lora_name_or_path", "none") == "none"
        and not options.get("audio2audio_enable")
        and not getattr(pipeline, "quantized", False)
    )


def make_acestep_hooks(
    mod: Any,
    dropin: Any,
    _loader: Callable[[Any, Any], Any] | None = None,
) -> tuple[
    Callable[[Any, Any, dict[str, Any]], Any],
    Callable[[Callable[..., Any]], Callable[..., Any]],
    Callable[[Callable[..., Any]], Callable[..., Any]],
]:
    del _loader  # Call-time lookup via mod._load_ace_step preserves monkeypatches.

    def _ace_setup(pipeline: Any, checkpoint: Any, record: dict[str, Any]) -> Any:
        return _ace_setup_impl(mod, dropin, pipeline, checkpoint, record)

    def _ace_checkpoint(original: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(original)
        def load(pipeline: Any, *args: Any, **kwargs: Any) -> Any:
            mod._DROPIN.detach(pipeline)
            mod._LOADED.pop(pipeline, None)
            result = original(pipeline, *args, **kwargs)
            with suppress(RuntimeError):  # Quantized weights have no plain memory.
                network = pipeline.ace_step_transformer
                mod._LOADED[pipeline] = mod.PackedModel(dropin.torch_module(), network)
            if mod._ACCELERATE_DIT.get():

                def setup(record: dict[str, Any]) -> Any:
                    options = (
                        inspect.signature(original)
                        .bind(pipeline, *args, **kwargs)
                        .arguments
                    )
                    if options.get("export_quantized_weights") or getattr(
                        pipeline, "torch_compile", False
                    ):
                        raise ValueError("compiled or quantized ACE-Step checkpoint")
                    return _ace_setup(pipeline, options.get("checkpoint_dir"), record)

                mod._DROPIN.load(pipeline, setup)
            return result

        return load

    def _ace_call(original: Callable[..., Any]) -> Callable[..., Any]:
        signature = inspect.signature(original)

        @wraps(original)
        def generate(pipeline: Any, *args: Any, **kwargs: Any) -> Any:
            options = signature.bind(pipeline, *args, **kwargs).arguments
            supported = _ace_call_supported(pipeline, options)
            token = mod._ACCELERATE_DIT.set(supported)
            try:
                if not supported:
                    return dropin.unsupported_call(
                        original,
                        "acestep",
                        "scheduler, task, adapter, or quantization",
                        pipeline,
                        *args,
                        **kwargs,
                    )
                if getattr(pipeline, "loaded", False) and not getattr(
                    pipeline, "torch_compile", False
                ):
                    mod._DROPIN.load(
                        pipeline,
                        lambda record: _ace_setup(
                            pipeline, getattr(pipeline, "checkpoint_dir", None), record
                        ),
                    )
                return original(pipeline, *args, **kwargs)  # not a gate: orchestration
            finally:
                mod._ACCELERATE_DIT.reset(token)

        return generate

    return _ace_setup, _ace_checkpoint, _ace_call


def make_acestep_from_pretrained(pack_fn: Any, model_id: str) -> Any:
    @classmethod
    def from_pretrained(
        cls: type[Any],
        model: str | Path = model_id,
        *,
        tfw_path: str | Path | None = None,
        revision: str | None = None,
        include_music_dcae: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        path = pack_fn(
            model,
            tfw_path,
            revision=revision,
            include_music_dcae=include_music_dcae,
        )
        return cls(path, **kwargs)

    return from_pretrained
