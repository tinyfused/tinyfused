# SPDX-License-Identifier: MIT
"""PatchTST prediction contract shared by the CUDA and Metal adapters."""

from __future__ import annotations

import importlib
from collections import OrderedDict
from collections.abc import Callable
from contextlib import suppress
from functools import partial, wraps
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._model_watch import pywatch_handle
from ._torch_state import Float32State as _State
from ._torch_state import refused_context, stores_values
from ._vision import PackedModel, run_with_state_check

# Output tensors for the next call are kept ready up to this batch size.
_SPARE_BATCH = 256
# On a Mac PyTorch is faster for fewer series. One takes 3.5 ms here and 1.8 ms there on an M3 Pro,
# 4.7 and 3.7 ms on an M1. Eight take the same time on the M3 Pro, and 8.3 and 14.1 ms on the M1.
_METAL_FROM = 8


def _is_nn_module(torch: Any, model: Any) -> bool:
    nn_mod = getattr(getattr(torch, "nn", None), "Module", None)
    return isinstance(nn_mod, type) and isinstance(model, nn_mod)


def _stream_getter(torch: Any, index: int) -> Callable[[], int]:
    """Return what tells the current stream of a CUDA device."""
    get_raw = getattr(getattr(torch, "_C", None), "_cuda_getCurrentRawStream", None)
    if get_raw is not None:
        return partial(get_raw, index)
    return lambda: int(torch.cuda.current_stream(index).cuda_stream)


def _cuda_stream(torch: Any, device: Any) -> int:
    return int(_stream_getter(torch, device.index or 0)())


def _source(hooks: Any, path: Path) -> tuple[str, ...]:
    files = [
        path / "config.json",
        *sorted(path.glob("*.safetensors")),
        *sorted(path.glob("*.safetensors.index.json")),
    ]
    return tuple(f"{p.name}={hooks.content_digest(p)}" for p in files)


def pack_version(hooks: Any, path: Path, version: str) -> str:
    """Bind the FP32 pack to the same checkpoint contents as the live adapter."""
    return "|".join((version, "patchtst-f32", *_source(hooks, path)))


def _placement(backend: str, device: Any) -> bool:
    if backend == "cuda":
        return bool(device.type == "cuda" and device.index == 0)
    return bool(device.type == "mps")


class _Forecast:
    """Defer native allocation until an eligible call on the target device."""

    def __init__(self, hooks: Any, model: Any, path: Path, load: Any) -> None:
        torch = hooks.torch_module()
        self.context_length = model.config.context_length
        self.num_input_channels = model.config.num_input_channels
        self._packed: PackedModel | None = (
            PackedModel(torch, model) if _is_nn_module(torch, model) else None
        )
        self._pywatch_armed = pywatch_handle() is not None
        self._first_param = next(model.parameters(), None) if self._packed is not None else None
        self.state = None if self._packed is not None else _State(torch, model)
        self._fingerprint = partial(_source, hooks, path)
        self._source = self._fingerprint()
        self._load = load
        self._lock = Lock()
        self.engine: Any = None

    def matches_state(self, torch: Any, model: Any, device: Any) -> bool:
        if self._packed is not None:
            p0 = self._first_param
            if p0 is not None and (p0.dtype != torch.float32 or p0.device != device):
                return False
            return bool(self._packed.unchanged(model))
        state = self.state
        if state is None:
            raise RuntimeError("PatchTST state missing")
        return bool(state.matches(torch, model, device))

    def open(self) -> Any:
        with self._lock:
            if self.engine is None:
                if self._fingerprint() != self._source:
                    raise ValueError("PatchTST checkpoint changed since load")
                engine = self._load()
                if (
                    engine.model_family != "patchtst"
                    or self._fingerprint() != self._source
                ):
                    engine.close()
                    raise ValueError("unexpected PatchTST checkpoint")
                self.engine = engine
                if (
                    self._packed is not None
                    and not self._pywatch_armed
                    and pywatch_handle() is not None
                ):
                    self._packed.watch_again()
                    self._pywatch_armed = True
            return self.engine


def attach(
    hooks: Any,
    model: Any,
    reference: Any,
    options: dict[str, Any],
    record: dict[str, Any],
    loader: Any,
    cache_dir: Any,
    mask_key: str,
) -> Any:
    """Bind the loaded model to the original snapshot without opening a GPU handle."""
    path = hooks.snapshot_path(reference, model, options).resolve()
    load = partial(loader, path, cache_dir=cache_dir, patchtst_fp32=True)
    native = _Forecast(hooks, model, path, load)
    record["precision"] = "fp32"
    return native, {"forward": _make_forward(model, native, record, hooks, mask_key)}


def _own_scaler(model: Any) -> Any:
    """Return the scaler of a model that forecasts single values from all that it gets."""
    inner = getattr(model, "model", None)
    scaler = getattr(inner, "scaler", None)
    if (
        not callable(scaler)
        or getattr(inner, "do_mask_input", False)
        or getattr(model, "distribution_output", None) is not None
    ):
        return None
    return scaler


def _patchtst_scaler(hooks: Any, model: Any, options: dict[str, Any]) -> Any:
    scaler = _own_scaler(model)
    if scaler is None:
        return None
    if not options:
        cfg = model.config
        if getattr(cfg, "output_hidden_states", False) or getattr(cfg, "output_attentions", False):
            return None
        return scaler
    if (
        options.keys()
        - {
            "past_observed_mask",
            "return_dict",
            "output_hidden_states",
            "output_attentions",
        }
        or any(
            hooks.config_flag(options, model.config, name)
            for name in ("output_hidden_states", "output_attentions")
        )
    ):
        return None
    return scaler


def _patchtst_shape(values: Any, native: Any) -> bool:
    return bool(
        values.ndim == 3
        and values.shape[1:] == (native.context_length, native.num_input_channels)
        and values.shape[0] > 0
    )


def _patchtst_mask(hooks: Any, torch: Any, mask: Any, values: Any) -> bool:
    return mask is None or (
        hooks.strided_tensor(torch, mask)
        and mask.device == values.device
        and mask.shape == values.shape
    )


def _patchtst_dtype(
    hooks: Any, torch: Any, model: Any, native: Any, values: Any, mask: Any
) -> Any:
    dtype = hooks.inference_dtype(torch, model, values)
    p0 = getattr(native, "_first_param", None)
    m_dev = p0.device if p0 is not None else hooks.model_device(model)
    if (
        dtype == torch.float32
        and _placement(hooks._BACKEND, values.device)
        and values.device == m_dev
        and _patchtst_shape(values, native)
        and _patchtst_mask(hooks, torch, mask, values)
        and (p0 is None or stores_values(values, *(() if mask is None else (mask,))))
    ):
        return dtype
    return None


def _patchtst_input_error(values: np.ndarray, mask: np.ndarray | None) -> str | None:
    # The standalone engine treats NaNs as missing. Transformers propagates them.
    if not np.isfinite(values).all():
        return "nonfinite past_values"
    if mask is not None and not np.all((mask == 0) | (mask == 1)):
        return "fractional past_observed_mask"
    return None


def _input_arrays(
    hooks: Any, values: Any, observed: Any
) -> tuple[np.ndarray, np.ndarray | None]:
    mask = None if observed is None else np.asarray(hooks.as_array(observed))
    return np.asarray(hooks.as_array(values)), mask


def _patchtst_gpu_error(torch: Any, past_values: Any, observed: Any) -> str | None:
    if not bool(torch.isfinite(past_values.sum()).item()):
        return "nonfinite past_values"
    if observed is not None and not bool(((observed == 0) | (observed == 1)).all().item()):
        return "fractional past_observed_mask"
    return None


def _is_std_scaler(scaler: Any) -> bool:
    name = type(scaler).__name__
    inner = getattr(scaler, "scaler", None) if name == "PatchTSTScaler" else scaler
    return (
        type(inner).__name__ == "PatchTSTStdScaler"
        and getattr(inner, "dim", 1) == 1
        and bool(getattr(inner, "keepdim", True))
    )


def _run_patchtst_cuda(
    torch: Any,
    engine: Any,
    past_values: Any,
    observed: Any,
    scaler: Any,
) -> tuple[Any, Any, Any]:
    pv_c = past_values if past_values.is_contiguous() else past_values.contiguous()
    b_sz, l_ctx, channels = int(pv_c.shape[0]), int(pv_c.shape[1]), int(pv_c.shape[2])
    mask_u8 = None if observed is None else (observed != 0).to(dtype=torch.uint8).contiguous()
    prediction = torch.empty(
        (b_sz, engine.prediction_length, channels), dtype=torch.float32, device=pv_c.device
    )
    use_native_ls = _is_std_scaler(scaler)
    if use_native_ls:
        ls = torch.empty((2, b_sz, 1, channels), dtype=torch.float32, device=pv_c.device)
        loc, scale = ls[0], ls[1]
    else:
        loc, scale = None, None
    engine.forward_patchtst_device(
        past_ptr=int(pv_c.data_ptr()),
        b_sz=b_sz,
        l_ctx=l_ctx,
        channels=channels,
        out_pred_ptr=int(prediction.data_ptr()),
        mask_ptr=int(mask_u8.data_ptr()) if mask_u8 is not None else 0,
        out_loc_ptr=int(loc.data_ptr()) if loc is not None else 0,
        out_scale_ptr=int(scale.data_ptr()) if scale is not None else 0,
        stream_ptr=_cuda_stream(torch, pv_c.device),
    )
    if loc is None or scale is None:
        observed_values = torch.ones_like(past_values) if observed is None else observed
        _, loc, scale = scaler(past_values, observed_values)
    return prediction, loc, scale


def _validate_patchtst_inputs(
    hooks: Any,
    torch: Any,
    native: Any,
    past_values: Any,
    observed: Any,
) -> tuple[bool, Any, Any, str | None]:
    use_gpu = (
        getattr(past_values.device, "type", None) == "cuda"
        and isinstance(past_values, torch.Tensor)
        and native._packed is not None
    )
    if use_gpu:
        return True, None, None, _patchtst_gpu_error(torch, past_values, observed)
    values, mask = _input_arrays(hooks, past_values, observed)
    return False, values, mask, _patchtst_input_error(values, mask)


def _run_patchtst_infer(
    hooks: Any,
    torch: Any,
    model: Any,
    engine: Any,
    past_values: Any,
    observed: Any,
    scaler: Any,
    dtype: Any,
    mask_key: str,
    use_gpu: bool,
    values: Any,
    mask: Any,
    kwargs: dict[str, Any],
    output_type: Any,
) -> Any:
    if use_gpu and getattr(engine, "has_patchtst_device_forward", False):
        prediction, loc, scale = _run_patchtst_cuda(
            torch, engine, past_values, observed, scaler
        )
    elif _is_std_scaler(scaler) and getattr(engine, "has_patchtst_stats", False):
        v_arr, m_arr = (
            _input_arrays(hooks, past_values, observed)
            if values is None
            else (values, mask)
        )
        pred_np, loc_np, scale_np = engine.predict_patchtst_with_stats(v_arr, m_arr)
        packed = np.concatenate((pred_np, loc_np, scale_np), axis=1)
        t_all = torch.as_tensor(packed, device=past_values.device, dtype=dtype)
        h_len = int(pred_np.shape[1])
        prediction = t_all[:, :h_len, :]
        loc = t_all[:, h_len : h_len + 1, :]
        scale = t_all[:, h_len + 1 :, :]
    else:
        v_arr, m_arr = (
            _input_arrays(hooks, past_values, observed)
            if values is None
            else (values, mask)
        )
        observed_values = torch.ones_like(past_values) if observed is None else observed
        _, loc, scale = scaler(past_values, observed_values)
        prediction = torch.as_tensor(
            engine.predict(v_arr, **{mask_key: m_arr}),
            device=past_values.device,
            dtype=dtype,
        )
    if hooks.return_model_output(model.config, kwargs):
        return output_type(prediction_outputs=prediction, loc=loc, scale=scale)
    return prediction, loc, scale


def _output_maker(output_type: Any) -> Callable[..., Any]:
    """Return what makes the output object of a forecast, its mean and its deviation.

    The constructor of Transformers looks through the fields of its class for every value. That
    takes as long as all checks of a call together. The object is a dict that has its values as
    attributes too, so they are set here, unless that would make another object.
    """
    names = ("prediction_outputs", "loc", "scale")

    def construct(*values: Any) -> Any:
        return output_type(**dict(zip(names, values)))

    sample = construct(*names)
    if not isinstance(sample, OrderedDict):
        return construct
    fields = dict(vars(sample))

    def fill(*values: Any) -> Any:
        output = output_type.__new__(output_type)
        attributes = vars(output)
        attributes.update(fields)
        for name, value in zip(names, values):
            attributes[name] = value
            OrderedDict.__setitem__(output, name, value)
        return output

    copy = fill(*names)
    same = vars(copy) == vars(sample) and list(OrderedDict.items(copy)) == list(
        OrderedDict.items(sample)
    )
    return fill if same else construct


def _empty_outputs(past: Any, horizon: int) -> tuple[Any, ...]:
    """Return forecast, mean and deviation, still to be filled, and where they are."""
    batch, channels = past.shape[0], past.shape[2]
    tensors = (
        past.new_empty((batch, horizon, channels)),
        *past.new_empty((2, batch, 1, channels)).unbind(),
    )
    return tensors, tuple(t.data_ptr() for t in tensors)


def _readable(torch: Any, past: Any, weight: Any, shape: tuple[int, int]) -> bool:
    """Tell whether the kernel can read these values as they are."""
    if not isinstance(past, torch.Tensor):
        return False
    size, device = past.shape, past.device
    return (
        size[1:] == shape
        and size[0] > 0
        and past.dtype == torch.float32 == weight.dtype
        and device == weight.device
        and _placement("cuda", device)
        and past.layout == torch.strided
        and past.is_contiguous()
        and stores_values(past)
    )


def _make_direct(
    model: Any,
    native: Any,
    record: dict[str, Any],
    hooks: Any,
    output_type: Any,
) -> Callable[[Any], Any] | None:
    """Return the short path of a usual call: no options, and the engine is open.

    It gives None for a call that is not usual, and then the general path decides. Every such
    reason is known before the forecast starts: first what the host can tell, then what the card
    finds in the values. After the start the call ends here, with its outputs or its error.
    Without a kernel for this model there is no short path.
    """
    weight, packed = native._first_param, native._packed
    # ``packed`` hands every call to the general path once a value of the config has changed.
    # It compares the scaler and its settings too, since they are a layer inside of the model.
    if (
        hooks._BACKEND != "cuda"
        or packed is None
        or _patchtst_scaler(hooks, model, {}) is None
        or not _is_std_scaler(_own_scaler(model))
    ):
        return None
    torch = hooks.torch_module()
    shape = (native.context_length, native.num_input_channels)
    current_stream = _stream_getter(torch, 0)
    make_output = _output_maker(output_type)
    as_object = hooks.return_model_output(model.config, {})
    where = "ts_forecaster forward"

    # Outputs for the next call, by all that they depend on. Making them takes as long as the
    # checks, so it is done while the kernel of a call works. A call takes them out of here, so no
    # two calls give out the same memory.
    spare: dict[tuple[Any, ...], tuple[Any, ...]] = {}

    def same_answer(past: Any) -> bool:
        """Tell whether the original would compute the same from these values."""
        return (
            packed.unchanged(model)
            and getattr(model, "distribution_output", None) is None
            and hooks.inference_context(torch, model, past)
        )

    def forecast(engine: Any, past: Any, place: int, stream: int) -> Any:
        """Start the kernel and return the outputs that it fills."""
        batch, horizon = past.shape[0], engine.prediction_length
        key = (type(past), batch, stream, torch.is_inference_mode_enabled())
        tensors, places = spare.pop(key, None) or _empty_outputs(past, horizon)
        engine.start_patchtst(place, batch, *places, stream)
        spare.clear()
        if batch <= _SPARE_BATCH:
            with suppress(torch.cuda.OutOfMemoryError):  # the next call asks again
                spare[key] = _empty_outputs(past, horizon)
        return make_output(*tensors) if as_object else tensors

    def direct(past: Any) -> Any:
        engine = native.engine
        accepts = getattr(engine, "accepts_patchtst", None)
        if (
            accepts is None
            or torch.compiler.is_compiling()
            or not _readable(torch, past, weight, shape)
            or not same_answer(past)
        ):
            return None
        place, stream = past.data_ptr(), current_stream()
        try:
            # The last reason. The card only reads the values here. Calls of other threads wait
            # their turn in the engine, so a busy engine is no reason to decline.
            accepted = accepts(place, past.shape[0], stream)
        except Exception as exc:  # noqa: BLE001
            hooks.accelerator_failed(record, exc, where)
        if not accepted or not same_answer(past):
            return None
        return run_with_state_check(
            hooks, record, where, lambda: packed.unchanged(model), forecast, engine, past, place, stream
        )

    return direct


def _open_validated(native: _Forecast, state_matches: Callable[[], bool]) -> tuple[Any, str]:
    """Recheck the live model after lazy loading and before the first prediction."""
    try:
        engine = native.open()
    except Exception as exc:  # noqa: BLE001
        return None, f"PatchTST setup failed: {exc}"
    if not state_matches():
        return None, "modified PatchTST model"
    return engine, ""


def _make_forward(
    model: Any,
    native: Any,
    record: dict[str, Any],
    hooks: Any,
    mask_key: str,
) -> Any:
    """Preserve Transformers' public output and scaler while delegating the forecast."""
    original = model.forward
    output_type = importlib.import_module(
        "transformers.models.patchtst.modeling_patchtst"
    ).PatchTSTForPredictionOutput
    direct = _make_direct(model, native, record, hooks, output_type)

    @wraps(original)
    def forward(past_values: Any = None, *args: Any, **kwargs: Any) -> Any:
        if direct is not None and not args and not kwargs:
            answer = direct(past_values)
            if answer is not None:
                return answer
        torch = hooks.torch_module()
        observed = kwargs.get("past_observed_mask")
        dtype = _patchtst_dtype(hooks, torch, model, native, past_values, observed)
        if args or dtype is None:
            return hooks.delegate(
                record,
                original,
                refused_context(model, "past_values dtype, layout or inference context"),
                past_values,
                *args,
                **kwargs,
            )
        few = hooks._BACKEND == "metal" and past_values.shape[0] < _METAL_FROM
        scaler = None if few else _patchtst_scaler(hooks, model, kwargs)
        if scaler is None:
            return hooks.delegate(
                record,
                original,
                f"fewer than {_METAL_FROM} series are faster in the original"
                if few
                else "PatchTST prediction output options",
                past_values,
                *args,
                **kwargs,
            )
        state_matches = partial(native.matches_state, torch, model, past_values.device)
        if not state_matches():
            return hooks.delegate(
                record, original, "modified PatchTST model", past_values, **kwargs
            )
        use_gpu, values, mask, reason = _validate_patchtst_inputs(
            hooks, torch, native, past_values, observed
        )
        if reason:
            return hooks.delegate(record, original, reason, past_values, **kwargs)
        engine, reason = _open_validated(native, state_matches)
        if reason:
            return hooks.delegate(record, original, reason, past_values, **kwargs)
        return run_with_state_check(
            hooks,
            record,
            "ts_forecaster forward",
            state_matches,
            _run_patchtst_infer,
            hooks,
            torch,
            model,
            engine,
            past_values,
            observed,
            scaler,
            dtype,
            mask_key,
            use_gpu,
            values,
            mask,
            kwargs,
            output_type,
        )

    return forward
