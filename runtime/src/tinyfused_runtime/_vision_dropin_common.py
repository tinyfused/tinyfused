# SPDX-License-Identifier: MIT
"""Shared admission, argument-binding, and hook-installation helpers for vision drop-ins."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import wraps
from inspect import Parameter
from pathlib import Path
from typing import Any

from ._torch_state import supports_device
from ._vision import Ahead, PackedModel, run_packed


def is_supported_class(
    model: Any, cls_specs: Mapping[str, tuple[str, bool, str]]
) -> bool:
    """Return whether ``model`` matches a supported class and defining module."""
    cls = type(model)
    entry = cls_specs.get(cls.__name__)
    return entry is not None and cls.__module__ == entry[2]


def bind_pixel_forward_args(
    sig: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    allowed: frozenset[str],
) -> dict[str, Any] | str:
    """Bind positional and keyword forward arguments against ``sig``."""
    if not args and len(kwargs) == 1 and "pixel_values" in kwargs:
        return {"pixel_values": kwargs["pixel_values"]}
    if len(args) == 1 and not kwargs:
        return {"pixel_values": args[0]}
    try:
        bound = sig.bind(*args, **kwargs)
    except TypeError:
        return "forward arguments do not match expected signature"
    bound.apply_defaults()
    arguments: dict[str, Any] = dict(bound.arguments)
    for name, param in sig.parameters.items():
        if param.kind == Parameter.VAR_KEYWORD:
            extra_kw = arguments.pop(name, None)
            if isinstance(extra_kw, Mapping):
                arguments.update(extra_kw)
    extra = set(arguments.keys()) - allowed
    if extra:
        return f"unsupported forward options {sorted(extra)}"
    return arguments


def vision_config_mismatch(
    config: Any,
    packed: Mapping[str, Any],
    model_type: str,
    extra_checks: Callable[[], Mapping[str, tuple[Any, Any]]]
    | Mapping[str, tuple[Any, Any]]
    | None = None,
) -> str | None:
    """Return the first config field where ``config`` diverges from ``packed``."""
    if getattr(config, "model_type", None) != model_type:
        return f"model_type={getattr(config, 'model_type', None)!r}"
    checks: dict[str, tuple[Any, Any]] = {
        "in_c": (int(getattr(config, "num_channels", 3)), int(packed["in_c"])),
        "hidden_act": (
            str(getattr(config, "hidden_act", "")).lower(),
            str(packed.get("hidden_act", "")).lower(),
        ),
        "depths": (
            [int(x) for x in getattr(config, "depths", ())],
            [int(x) for x in packed.get("depths", ())],
        ),
    }
    if mismatch := next((k for k, (live, used) in checks.items() if live != used), None):
        return mismatch
    if extra_checks is not None:
        extra = extra_checks() if callable(extra_checks) else extra_checks
        return next((k for k, (live, used) in extra.items() if live != used), None)
    return None


def vision_option_gate(
    hooks: Any,
    bound: Mapping[str, Any],
    config: Any,
    disallowed: Sequence[tuple[str, str]],
    flags: Sequence[str],
) -> str | None:
    """Return a delegation reason if any disallowed option or output flag is active."""
    for key, reason in disallowed:
        if bound.get(key) is not None:
            return reason
    for flag in flags:
        if hooks.config_flag(bound, config, flag):
            return f"{flag}=True"
    return None


def _resolve_in_channels(in_c: int | Callable[[], Any]) -> int | None:
    try:
        raw = in_c() if callable(in_c) else in_c
        if isinstance(raw, bool):
            return None
        return int(raw)
    except (TypeError, ValueError, OverflowError):
        return None


def _check_pixel_shape(
    pixel_values: Any,
    in_c: int | Callable[[], Any],
    *,
    spatial_check: Callable[[int, int], str | None] | None,
    check_batch_with_ndim: bool,
) -> str | None:
    if pixel_values.ndim != 4 or (
        check_batch_with_ndim and int(pixel_values.shape[0]) <= 0
    ):
        return f"unsupported pixel_values shape {tuple(pixel_values.shape)}"
    expected_c = _resolve_in_channels(in_c)
    if expected_c is None:
        return "invalid config num_channels"
    if int(pixel_values.shape[1]) != expected_c:
        return f"channel count mismatch {int(pixel_values.shape[1])}"
    h, w = int(pixel_values.shape[2]), int(pixel_values.shape[3])
    if spatial_check is not None:
        return spatial_check(h, w)
    if int(pixel_values.shape[0]) <= 0 or h < 16 or w < 16:
        return f"unsupported spatial input shape {tuple(pixel_values.shape)}"
    return None


def vision_fp16_input_gate(
    hooks: Any,
    torch: Any,
    model: Any,
    in_c: int | Callable[[], Any],
    pixel_values: Any,
    *,
    first_param: Any = None,
    device_type: str = "cuda",
    spatial_check: Callable[[int, int], str | None] | None = None,
    check_batch_with_ndim: bool = False,
) -> Any:
    """Validate FP16 device-0 4D ``pixel_values`` and return its dtype or a reason."""
    if pixel_values is None:
        return "pixel_values is None"
    dtype = hooks.inference_dtype(torch, model, pixel_values)
    if dtype is None:
        return "pixel_values dtype, layout, or inference context"
    if dtype != torch.float16:
        return f"forward dtype {dtype} != float16 (D2)"
    dev = first_param.device if first_param is not None else hooks.model_device(model)
    if pixel_values.device != dev or not supports_device(dev, device_type):
        return f"requires {device_type.upper()} device 0 placement"
    shape_err = _check_pixel_shape(
        pixel_values,
        in_c,
        spatial_check=spatial_check,
        check_batch_with_ndim=check_batch_with_ndim,
    )
    return shape_err if shape_err is not None else dtype


def prepare_vision_call(
    hooks: Any,
    config: Any,
    fwd_sig: Any,
    allowed_args: frozenset[str],
    call_args: tuple[Any, ...],
    call_kwargs: Mapping[str, Any],
    *,
    option_gate: Callable[[Any, Mapping[str, Any], Any], str | None],
    input_gate: Callable[[Any], Any],
    extra_gate: Callable[[Any], str | None] | None = None,
) -> tuple[Any, bool] | str:
    """Bind arguments and run option, input, and optional extra gates."""
    bound = bind_pixel_forward_args(fwd_sig, call_args, call_kwargs, allowed_args)
    if isinstance(bound, str):
        return bound
    if err := option_gate(hooks, bound, config):
        return err
    pixel_values = bound.get("pixel_values")
    checked = input_gate(pixel_values)
    if isinstance(checked, str):
        return checked
    if extra_gate is not None and (err := extra_gate(pixel_values)):
        return err
    return pixel_values, hooks.return_model_output(config, bound)


def make_ahead_forward(
    hooks: Any,
    record: dict[str, Any],
    where: str,
    model: Any,
    original: Callable[..., Any],
    ahead: Ahead,
    prepare: Callable[[Any, tuple[Any, ...], Mapping[str, Any]], Any],
    build_run: Callable[[Any], tuple[PackedModel, Callable[[], Any]]],
) -> Callable[..., Any]:
    """Wrap ``original`` with an ``Ahead`` + ``run_packed`` guarded forward route."""

    @wraps(original)
    def forward(*call_args: Any, **call_kwargs: Any) -> Any:
        begun = ahead.begun(call_args, call_kwargs)
        prepared = prepare(model, call_args, call_kwargs) if begun is None else begun
        if isinstance(prepared, str):
            return hooks.delegate(record, original, prepared, *call_args, **call_kwargs)
        packed, run = build_run(prepared)
        return run_packed(
            hooks,
            record,
            where,
            packed,
            model,
            run,
            original,
            call_args,
            call_kwargs,
            begun is not None,
        )

    return forward


def install_hf_loaders(
    patches: Any,
    setup_fn: Callable[..., Any],
    is_supported: Callable[[Any], bool],
    all_classes: Sequence[str],
    *,
    cache_dir: str | Path | None = None,
    extra_targets: Iterable[tuple[str, str, str, Any]] = (),
) -> bool:
    """Register ``from_pretrained`` hooks for ``all_classes`` plus optional extra targets."""
    loader = patches.loader(
        setup_fn,
        matches=lambda model, _ref: is_supported(model),
    )
    targets: list[tuple[str, str, str, Any]] = [
        *(("transformers", cls, "from_pretrained", loader) for cls in all_classes),
        *extra_targets,
    ]
    return bool(patches.install(*targets, cache_dir=cache_dir))
