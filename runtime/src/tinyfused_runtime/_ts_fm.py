# SPDX-License-Identifier: MIT
"""Drop-in runtime hook for Granite TinyTimeMixer (TTM-R2) time-series foundation models."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from contextlib import suppress
from dataclasses import fields
from functools import partial, wraps
from typing import Any

from ._torch_state import runs_now, stores_values
from ._vision import PackedModel, setup_packed_method

_TTM_ARGS = (
    "past_values",
    "future_values",
    "past_observed_mask",
    "future_observed_mask",
    "output_hidden_states",
    "return_loss",
    "return_dict",
    "freq_token",
    "static_categorical_values",
    "metadata",
)


# Outputs for so many series (about 10 KB each) may wait for the next call.
_SPARE_SERIES = 256

_UNSUPPORTED_FLAGS = (
    "self_attn",
    "use_positional_encoding",
    "resolution_prefix_tuning",
    "decoder_raw_residual",
    "enable_forecast_channel_mixing",
)
_UNSUPPORTED_FIELDS = (
    "categorical_vocab_size_list",
    "prediction_channel_indices",
    "prediction_filter_length",
    "masked_context_length",
)


def matches_model(model: Any, _ref: Any = None) -> bool:
    """Return True if ``model`` is a supported ``TinyTimeMixerForPrediction`` instance."""
    if type(model).__name__ != "TinyTimeMixerForPrediction":
        return False
    cfg = getattr(model, "config", None)
    if cfg is None or getattr(cfg, "model_type", None) != "tinytimemixer":
        return False
    if getattr(cfg, "mode", None) != "common_channel":
        return False
    if getattr(cfg, "use_decoder", True) and getattr(cfg, "decoder_mode", None) != "common_channel":
        return False
    if "layer" not in str(getattr(cfg, "norm_mlp", "LayerNorm")).lower() or getattr(cfg, "scaling", "std") != "std":
        return False
    if any(getattr(cfg, f, False) for f in _UNSUPPORTED_FLAGS):
        return False
    if any(getattr(cfg, f, None) is not None for f in _UNSUPPORTED_FIELDS):
        return False
    if getattr(model, "multi_quantile_head_block", None) is not None or getattr(model, "distribution_output", None) is not None:
        return False
    return int(getattr(cfg, "decoder_adaptive_patching_levels", 0)) == 0


def _bind_args(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any] | None:
    if not args and len(kwargs) == 1 and "past_values" in kwargs:  # as nearly every call
        return kwargs
    if len(args) > len(_TTM_ARGS):
        return None
    if set(kwargs) - set(_TTM_ARGS):
        return None
    if any(name in kwargs for name in _TTM_ARGS[: len(args)]):
        return None
    out = dict(zip(_TTM_ARGS, args))
    out.update(kwargs)
    return out


def _check_mask(torch: Any, mask: Any, values: Any) -> str | None:
    if not isinstance(mask, torch.Tensor) or mask.shape != values.shape or mask.device != values.device:
        return "invalid past_observed_mask"
    if mask.layout != torch.strided or not stores_values(mask):
        return "the memory of past_observed_mask does not hold its values"
    if mask.dtype not in (torch.bool, torch.uint8) and not bool(((mask == 0) | (mask == 1)).all()):
        return "non-binary past_observed_mask requires original"
    return None


def _check_tensors(torch: Any, bound: dict[str, Any]) -> str | None:
    pv = bound.get("past_values")
    if not isinstance(pv, torch.Tensor) or pv.ndim != 3:
        return "past_values must be a 3D tensor"
    device, dtype = pv.device, pv.dtype
    if device.type != "cuda":
        return f"unsupported past_values device ({device.type})"
    if device.index != 0:
        return f"the engine runs on cuda:0, past_values are on {device}"
    if dtype == torch.float16:
        return "fp16 TTM-R2 gated to original (S1)"
    if dtype != torch.float32:
        return f"unsupported past_values dtype ({dtype})"
    if pv.layout != torch.strided or not stores_values(pv):
        return "the memory of past_values does not hold their values"
    mask = bound.get("past_observed_mask")
    return None if mask is None else _check_mask(torch, mask, pv)


def _check_call(torch: Any, model: Any, bound: dict[str, Any] | None) -> str | None:
    if torch.compiler.is_compiling() or not runs_now():
        return "a trace or a transform of the call"
    if bound is None:
        return "unsupported forward arguments"
    if model.training or torch.is_grad_enabled():
        return "training mode or autograd enabled"
    if len(bound) > 1:
        for key in ("future_values", "future_observed_mask", "freq_token", "static_categorical_values"):
            if bound.get(key) is not None:
                return f"{key} requires original"
        if bound.get("output_hidden_states"):
            return "output_hidden_states=True requires original"
    return _check_tensors(torch, bound)


def _input_data(torch: Any, past: Any, context: int) -> Any:
    """Return the last ``context`` values, padded with zeros on the left as the original does."""
    missing = context - past.shape[1]
    if missing == 0:
        return past
    if missing < 0:
        return past[:, -context:, :]
    zeros = past.new_zeros(past.shape[0], missing, past.shape[2])
    return torch.cat([zeros, past], dim=1)


def _stream_getter(torch: Any) -> Callable[[], int]:
    """Return what tells the current stream of cuda:0."""
    get_raw = getattr(torch._C, "_cuda_getCurrentRawStream", None)
    if get_raw is not None:
        return partial(get_raw, 0)
    return lambda: int(torch.cuda.current_stream(0).cuda_stream)


class _TtmLauncher:
    """Launch TTM-R2 kernels and reuse preallocated output buffers across matching calls."""

    def __init__(self, torch: Any, model: Any, native: Any) -> None:
        self._torch = torch
        self._model = model
        self._native = native
        self._out_cls = importlib.import_module(
            type(model).__module__
        ).TinyTimeMixerForPredictionOutput
        self._current_stream = _stream_getter(torch)
        cfg = native.config
        self._context = int(cfg["context_length"])
        self._pred_len = int(cfg["prediction_length"])
        self._num_patches = int(cfg["num_patches"])
        self._d_model = int(cfg["d_model"])
        self._dec_d = (
            int(cfg["decoder_d_model"]) if int(cfg["use_decoder"]) else self._d_model
        )
        # ``packed`` hands every call to the original once a value of the config has changed.
        self._light_mode = bool(getattr(model.config, "light_mode", False))
        # Tensors for the outputs of the next call, by all that they depend on. Making them takes
        # as long as all checks together, so it is done while the kernel of a call works. A
        # call takes them out of here, so no two calls give out the same memory.
        self._spare: dict[tuple[Any, ...], tuple[Any, ...]] = {}

    def _empty_outputs(self, past: Any) -> tuple[Any, ...]:
        """Return forecast, encoder and decoder states, mean and deviation, still to be filled."""
        b_sz, _, ch = past.shape
        return (
            past.new_empty((b_sz, self._pred_len, ch)),
            None
            if self._light_mode
            else past.new_empty((b_sz, ch, self._num_patches, self._d_model)),
            None
            if self._light_mode
            else past.new_empty((b_sz, ch, self._num_patches, self._dec_d)),
            past.new_empty((b_sz, 1, ch)),
            past.new_empty((b_sz, 1, ch)),
        )

    def _launch(self, past: Any, mask: Any) -> tuple[Any, ...]:
        """Start the kernel. It fills the returned tensors in the order of the stream."""
        torch = self._torch
        x = past.contiguous()
        b_sz, l_in, ch = x.shape
        observed = None if mask is None else (mask != 0).to(dtype=torch.uint8).contiguous()
        stream = self._current_stream()
        key = (type(x), b_sz, ch, stream, torch.is_inference_mode_enabled())
        tensors = self._spare.pop(key, None) or self._empty_outputs(x)
        pred, enc_out, dec_out, loc, scale = tensors
        self._native.forward_ttm_r2_device(
            x.data_ptr(),
            0 if observed is None else observed.data_ptr(),
            b_sz,
            l_in,
            ch,
            in_is_f16=False,
            pred_ptr=pred.data_ptr(),
            loc_ptr=loc.data_ptr(),
            scale_ptr=scale.data_ptr(),
            enc_ptr=0 if enc_out is None else enc_out.data_ptr(),
            dec_ptr=0 if dec_out is None else dec_out.data_ptr(),
            out_is_f16=False,
            stream_ptr=stream,
        )
        self._spare.clear()
        if b_sz * ch <= _SPARE_SERIES:
            with suppress(torch.cuda.OutOfMemoryError):  # the next call asks again
                self._spare[key] = self._empty_outputs(x)
        return tensors

    def run(self, past: Any, bound: dict[str, Any]) -> Any:
        """Execute one TTM-R2 forward pass and package its output object or tuple."""
        pred, enc_out, dec_out, loc, scale = self._launch(
            past, bound.get("past_observed_mask")
        )
        ret_dict = bound.get("return_dict")
        if ret_dict is None:
            # Earlier releases of the library call it use_return_dict.
            ret_dict = bool(getattr(self._model, "return_dict", getattr(self._model, "use_return_dict", True)))
        if self._light_mode:
            out = self._out_cls(prediction_outputs=pred)
        else:
            out = self._out_cls(
                prediction_outputs=pred,
                backbone_hidden_state=enc_out,
                decoder_hidden_state=dec_out,
                loc=loc,
                scale=scale,
                input_data=_input_data(self._torch, past, self._context),
            )
        # The tuple of the original has a place for every field, also for those that are None.
        return out if ret_dict else tuple(getattr(out, f.name) for f in fields(out))


def _make_forward(
    hooks: Any,
    model: Any,
    native: Any,
    packed: PackedModel,
    record: dict[str, Any],
) -> Any:
    original = model.forward
    torch = hooks.torch_module()
    # ``packed`` tells whether this is still a weight of the model. Asking the model for
    # its first one takes longer than all other checks together.
    weight = next(model.parameters())
    launcher = _TtmLauncher(torch, model, native)

    @wraps(original)
    def forward(*args: Any, **kwargs: Any) -> Any:
        bound = _bind_args(args, kwargs)
        reason = _check_call(torch, model, bound)
        if reason or bound is None:
            return hooks.delegate(record, original, reason or "invalid arguments", *args, **kwargs)
        past = bound["past_values"]
        if weight.device != past.device or weight.dtype != past.dtype:
            return hooks.delegate(record, original, "model device/dtype mismatch", *args, **kwargs)
        # The last reason to decline. The kernel starts in ``launcher.run``.
        if not packed.unchanged(model):
            return hooks.delegate(record, original, "modified ttm model", *args, **kwargs)
        return hooks.run_accelerated(
            record, "ts_fm ttm_r2 forward", partial(launcher.run, past, bound)
        )

    return forward


def setup(
    hooks: Any,
    load_native: Any,
    model: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    record: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    del args
    return setup_packed_method(
        hooks,
        load_native,
        model,
        ref,
        options,
        record,
        matches=matches_model,
        error_message="unsupported TinyTimeMixerForPrediction configuration",
        arch="ttm_r2",
        method_name="forward",
        make_method=_make_forward,
    )
