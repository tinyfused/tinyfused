# SPDX-License-Identifier: MIT
"""Drop-in runtime hook for Hugging Face ResNet and ConvNeXt models."""

from __future__ import annotations

import atexit
import contextlib
import copy
import hashlib
import importlib
import os
import secrets
import shutil
import tempfile
import threading
import weakref
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache, partial, wraps
from inspect import Parameter, signature
from pathlib import Path
from typing import Any

from ._torch_state import fp16_only, plain_layer, refused_context, supports_device
from ._vision import Ahead, PackedModel, run_packed
from ._vision_dropin_common import vision_config_mismatch

_CLS_SPECS: dict[str, tuple[str, bool, str]] = {
    "ResNetForImageClassification": (
        "resnet",
        True,
        "transformers.models.resnet.modeling_resnet",
    ),
    "ConvNextForImageClassification": (
        "convnext",
        True,
        "transformers.models.convnext.modeling_convnext",
    ),
    "ConvNextModel": (
        "convnext",
        False,
        "transformers.models.convnext.modeling_convnext",
    ),
}

_ALL_CLASSES: tuple[str, ...] = (
    "ResNetForImageClassification",
    "ConvNextForImageClassification",
    "ConvNextModel",
    "AutoModelForImageClassification",
    "AutoModel",
)

_CLS_FORWARD_ARGS = frozenset(
    {
        "pixel_values",
        "labels",
        "output_hidden_states",
        "output_attentions",
        "return_dict",
    }
)
_BASE_FORWARD_ARGS = frozenset(
    {"pixel_values", "output_hidden_states", "output_attentions", "return_dict"}
)


@dataclass(frozen=True)
class _CnnSpec:
    cls_name: str
    model_type: str
    is_classifier: bool
    allowed_args: frozenset[str]


def _is_supported_class(model: Any) -> bool:
    cls = type(model)
    entry = _CLS_SPECS.get(cls.__name__)
    return entry is not None and cls.__module__ == entry[2]


def _cnn_spec(model: Any) -> _CnnSpec:
    cls = type(model)
    entry = _CLS_SPECS.get(cls.__name__)
    if entry is None or cls.__module__ != entry[2]:
        raise ValueError(f"unsupported CNN model class {cls.__name__}")
    mtype, is_cls, _ = entry
    allowed = _CLS_FORWARD_ARGS if is_cls else _BASE_FORWARD_ARGS
    return _CnnSpec(cls.__name__, mtype, is_cls, allowed)


def _config_mismatch(
    config: Any, packed: Mapping[str, Any], spec: _CnnSpec
) -> str | None:
    def _extra() -> dict[str, tuple[Any, Any]]:
        extra: dict[str, tuple[Any, Any]] = {
            "hidden_sizes": (
                [int(x) for x in getattr(config, "hidden_sizes", ())],
                [int(x) for x in packed.get("hidden_sizes", ())],
            ),
            "is_classifier": (
                int(spec.is_classifier),
                int(packed.get("is_classifier", -1)),
            ),
        }
        if spec.is_classifier:
            extra["num_labels"] = (
                int(getattr(config, "num_labels", 0)),
                int(packed.get("num_labels", -1)),
            )
        return extra

    return vision_config_mismatch(config, packed, spec.model_type, _extra)


@lru_cache(maxsize=64)
def _sig_single_pixel_defaults_cached(
    sig: Any, allowed: frozenset[str]
) -> dict[str, Any] | None:
    params = list(sig.parameters.values())
    if not params or params[0].name != "pixel_values":
        return None
    if params[0].kind not in (
        Parameter.POSITIONAL_ONLY,
        Parameter.POSITIONAL_OR_KEYWORD,
    ):
        return None
    defaults: dict[str, Any] = {}
    for idx, param in enumerate(params):
        if param.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD):
            return None
        if param.name not in allowed:
            return None
        if idx > 0:
            if param.default is Parameter.empty:
                return None
            defaults[param.name] = param.default
    return defaults


def _sig_single_pixel_defaults(
    sig: Any, allowed: frozenset[str]
) -> dict[str, Any] | None:
    """Return cached defaults dict when 1-arg pixel_values fast path is exact."""
    try:
        return _sig_single_pixel_defaults_cached(sig, allowed)
    except TypeError:
        return None


def _fast_pixel_only(
    sig: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    allowed: frozenset[str],
) -> dict[str, Any] | None:
    if len(args) == 1 and not kwargs:
        pixel_val = args[0]
    elif not args and len(kwargs) == 1 and "pixel_values" in kwargs:
        pixel_val = kwargs["pixel_values"]
    else:
        return None
    defaults = _sig_single_pixel_defaults(sig, allowed)
    if defaults is None:
        return None
    if (
        not args
        and next(iter(sig.parameters.values())).kind == Parameter.POSITIONAL_ONLY
    ):
        return None
    return {"pixel_values": pixel_val, **defaults}


def _bind_forward_args(
    sig: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    allowed: frozenset[str],
) -> dict[str, Any] | str:
    fast = _fast_pixel_only(sig, args, kwargs, allowed)
    if fast is not None:
        return fast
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


def _option_gate(hooks: Any, bound: Mapping[str, Any], config: Any) -> str | None:
    if bound.get("labels") is not None:
        return "classification loss labels require original"
    if bound.get("output_attentions") is not None:
        return "output_attentions requires original"
    if hooks.config_flag(bound, config, "output_hidden_states"):
        return "output_hidden_states=True"
    return None


_RESNET_MAX_BATCH = 64
_RESNET_MAX_PIXELS = 64 * 224 * 224
_CONVNEXT_CUDA_MAX_BATCH = 31
_CONVNEXT_CUDA_MAX_PIXELS = 31 * 224 * 224
_MPS_RESNET50_DELEGATED_SHAPES: dict[tuple[int, int, int], str] = {
    (3, 224, 224): (
        "resnet-50 3x224x224 MPS FP16 delegated "
        "(the original in FP16 is closer to FP32)"
    ),
    (3, 256, 256): (
        "resnet-50 3x256x256 MPS FP16 delegated "
        "(the original in FP16 is closer to FP32)"
    ),
}
_CONFIG_CHANGED_REASON = "CNN config changed after setup"
_STATE_CHANGED_REASON = "layers, config, or weights changed after loading"
_CLOSED_REASON = "native engine closed"
_FORKED_REASON = "native engine unavailable after fork"

_ISOLATED_LOCK = threading.Lock()
_ISOLATED_SEQ = 0
_LIVE_ISOLATED_DIRS: dict[tuple[int, int], Path] = {}
_LIVE_ISOLATED_INSTANCES: weakref.WeakSet[_IsolatedCacheDir] = weakref.WeakSet()
_LIVE_CNN_OWNERS: weakref.WeakSet[Any] = weakref.WeakSet()


def _noop_close() -> None:
    return None


def _neuter_native_in_child(native: Any) -> None:
    """Detach child-inherited parent handles/tempdirs so child GC cannot touch parent resources.

    Note: Direct low-level ``BareMetalCnn`` / ``BareCudaCnn`` calls outside ``_cnn.py``
    remain outside fork support while those backend packages are frozen for v0.1.
    """
    td = getattr(native, "_tempdir", None)
    if td is not None:
        fin = getattr(td, "_finalizer", None)
        if fin is not None and callable(getattr(fin, "detach", None)):
            with contextlib.suppress(Exception):
                fin.detach()
        with contextlib.suppress(Exception):
            native._tempdir = None
    fin = getattr(native, "_finalizer", None)
    if fin is not None and callable(getattr(fin, "detach", None)):
        with contextlib.suppress(Exception):
            fin.detach()
    if hasattr(native, "_handle"):
        with contextlib.suppress(Exception):
            native._handle = None
    if hasattr(native, "_closed"):
        with contextlib.suppress(Exception):
            native._closed = True
    with contextlib.suppress(Exception):
        native.close = _noop_close


def _after_fork_child() -> None:
    global _ISOLATED_LOCK
    _ISOLATED_LOCK = threading.Lock()
    _LIVE_ISOLATED_DIRS.clear()
    for iso in list(_LIVE_ISOLATED_INSTANCES):
        iso._disarm_in_child()
    _LIVE_ISOLATED_INSTANCES.clear()
    for owner in list(_LIVE_CNN_OWNERS):
        owner._disarm_in_child()
    _LIVE_CNN_OWNERS.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_child)


def _cleanup_isolated_entry(
    entry_key: tuple[int, int], path: Path, owner_pid: int
) -> None:
    if os.getpid() != owner_pid:
        return
    with _ISOLATED_LOCK:
        _LIVE_ISOLATED_DIRS.pop(entry_key, None)
    shutil.rmtree(path, ignore_errors=True)


def _cleanup_all_isolated_dirs() -> None:
    pid = os.getpid()
    with _ISOLATED_LOCK:
        mine = [
            (entry_key, path)
            for entry_key, path in list(_LIVE_ISOLATED_DIRS.items())
            if entry_key[0] == pid
        ]
        for entry_key, _ in mine:
            _LIVE_ISOLATED_DIRS.pop(entry_key, None)
    for _, path in mine:
        shutil.rmtree(path, ignore_errors=True)


atexit.register(_cleanup_all_isolated_dirs)


def _hash_param_sample(digest: Any, param: Any) -> None:
    shape = getattr(param, "shape", None)
    if shape is not None:
        digest.update(str(tuple(int(d) for d in shape)).encode())
    dtype = getattr(param, "dtype", None)
    if dtype is not None:
        digest.update(str(dtype).encode())
    dev = getattr(param, "device", None)
    if getattr(dev, "type", None) == "cpu" and hasattr(param, "detach"):
        flat = param.detach().reshape(-1)
        if flat.numel() > 0:
            digest.update(flat[:4].contiguous().numpy().tobytes())
            return
    if hasattr(param, "value"):
        digest.update(repr(param.value).encode("utf-8", errors="replace"))


def _model_content_token(model: Any) -> str:
    digest = hashlib.sha256()
    digest.update(type(model).__name__.encode("utf-8", errors="replace"))
    try:
        params = list(model.named_parameters())
    except Exception:  # noqa: BLE001
        params = []
    for name, param in params[:8]:
        digest.update(str(name).encode("utf-8", errors="replace"))
        with contextlib.suppress(Exception):
            _hash_param_sample(digest, param)
    digest.update(secrets.token_bytes(8))
    return digest.hexdigest()[:12]


class _IsolatedCacheDir:
    """Private per-handle subdirectory under an explicit shared cache_dir (STN-03)."""

    def __init__(self, base_dir: str | Path, model: Any) -> None:
        global _ISOLATED_SEQ
        base = Path(base_dir)
        base.mkdir(parents=True, exist_ok=True)
        pid = os.getpid()
        with _ISOLATED_LOCK:
            _ISOLATED_SEQ += 1
            seq = _ISOLATED_SEQ
        token = _model_content_token(model)
        prefix = f"tf-cnn-p{pid}-h{seq}-{token}-"
        self.path = Path(tempfile.mkdtemp(prefix=prefix, dir=str(base)))
        self._owner_pid = pid
        self._entry_key = (pid, seq)
        with _ISOLATED_LOCK:
            _LIVE_ISOLATED_DIRS[self._entry_key] = self.path
        self._finalizer = weakref.finalize(
            self, _cleanup_isolated_entry, self._entry_key, self.path, pid
        )
        _LIVE_ISOLATED_INSTANCES.add(self)

    def _disarm_in_child(self) -> None:
        self._finalizer.detach()

    def cleanup(self) -> None:
        if os.getpid() != self._owner_pid:
            return
        self._finalizer.detach()
        _cleanup_isolated_entry(self._entry_key, self.path, self._owner_pid)


def _open_isolated_cache_dir(
    cache_dir: str | Path | None, model: Any
) -> _IsolatedCacheDir | None:
    return None if cache_dir is None else _IsolatedCacheDir(cache_dir, model)


def _close_native_and_dir(native: Any, isolated_dir: _IsolatedCacheDir | None) -> None:
    try:
        if native is not None:
            native.close()
    finally:
        if isolated_dir is not None:
            isolated_dir.cleanup()


class _IsolatedNativeHandle:
    """Own an eager native CNN handle together with its optional isolated packed-weight directory."""

    def __init__(
        self, native: Any, isolated_dir: _IsolatedCacheDir | None = None
    ) -> None:
        self._native: Any = native
        self._isolated_dir: _IsolatedCacheDir | None = isolated_dir
        self._lock = threading.Lock()
        self._pid = os.getpid()
        self._closed = False
        _LIVE_CNN_OWNERS.add(self)

    def _disarm_in_child(self) -> None:
        self._lock = threading.Lock()
        self._closed = True
        native = self._native
        isolated = self._isolated_dir
        self._native = None
        self._isolated_dir = None
        if isolated is not None:
            isolated._disarm_in_child()
        if native is not None:
            _neuter_native_in_child(native)

    def close(self) -> None:
        if os.getpid() != self._pid:
            return
        with self._lock:
            if self._closed:
                return
            self._closed = True
            native = self._native
            isolated = self._isolated_dir
            self._native = None
            self._isolated_dir = None
        _close_native_and_dir(native, isolated)

    def __del__(self) -> None:
        self.close()

    def __getattr__(self, name: str) -> Any:
        native = self._native
        if native is None:
            raise AttributeError(name)
        return getattr(native, name)


def _freeze_seq(value: Any) -> Any:
    return tuple(value) if isinstance(value, (list, tuple)) else value


def _cnn_config_snapshot(config: Any) -> tuple[Any, ...]:
    """Capture an immutable snapshot of CNN config fields checked at setup time."""
    return (
        getattr(config, "model_type", None),
        getattr(config, "num_channels", None),
        getattr(config, "embedding_size", None),
        _freeze_seq(getattr(config, "hidden_sizes", None)),
        _freeze_seq(getattr(config, "depths", None)),
        getattr(config, "num_labels", None),
        getattr(config, "layer_type", None),
        getattr(config, "hidden_act", None),
    )


def _config_changed(model: Any, config: Any, snapshot: tuple[Any, ...]) -> bool:
    """Return True if ``model.config`` was replaced or any snapshotted field changed."""
    live = getattr(model, "config", None)
    return live is not config or _cnn_config_snapshot(live) != snapshot


def _is_resnet50_classifier(spec: _CnnSpec, config: Any) -> bool:
    """Return True for the ImageNet ResNet-50 classifier architecture (regardless of local folder name)."""
    if spec.model_type != "resnet" or not spec.is_classifier or config is None:
        return False
    return (
        int(getattr(config, "num_channels", 0)) == 3
        and int(getattr(config, "embedding_size", 0)) == 64
        and [int(x) for x in getattr(config, "hidden_sizes", ())]
        == [256, 512, 1024, 2048]
        and [int(x) for x in getattr(config, "depths", ())] == [3, 4, 6, 3]
        and int(getattr(config, "num_labels", 0)) == 1000
        and str(getattr(config, "layer_type", "")).lower() == "bottleneck"
        and str(getattr(config, "hidden_act", "")).lower() == "relu"
    )


def _s1_reason(
    spec: _CnnSpec,
    pixel_values: Any,
    device_type: str = "cuda",
    *,
    config: Any = None,
) -> str | None:
    """Delegate CNN shapes where the original is faster or closer to FP32."""
    if device_type == "mps" and _is_resnet50_classifier(spec, config):
        spatial = tuple(int(d) for d in pixel_values.shape[1:])
        if reason := _MPS_RESNET50_DELEGATED_SHAPES.get(spatial):
            return reason
    limits = {
        ("resnet", "cuda"): (_RESNET_MAX_BATCH, _RESNET_MAX_PIXELS, "cuDNN"),
        ("resnet", "mps"): (_RESNET_MAX_BATCH, _RESNET_MAX_PIXELS, "cuDNN"),
        ("convnext", "cuda"): (
            _CONVNEXT_CUDA_MAX_BATCH,
            _CONVNEXT_CUDA_MAX_PIXELS,
            "torch.compile",
        ),
    }.get((spec.model_type, device_type))
    if limits is None:
        return None
    max_batch, max_pixels, winner = limits
    batch, _, height, width = (int(d) for d in pixel_values.shape)
    pixels = batch * height * width
    if batch > max_batch or pixels > max_pixels:
        return f"{spec.model_type} batch={batch} pixels={pixels} (S1 {winner} faster)"
    return None


def _resolve_num_channels(config: Any) -> int | None:
    try:
        raw = getattr(config, "num_channels", 3)
        if isinstance(raw, bool):
            return None
        return int(raw)
    except (TypeError, ValueError, OverflowError):
        return None


def _input_gate(
    hooks: Any,
    torch: Any,
    model: Any,
    config: Any,
    pixel_values: Any,
    first_param: Any = None,
    device_type: str = "cuda",
) -> Any:
    if pixel_values is None:
        return "pixel_values is None"
    dtype = hooks.inference_dtype(torch, model, pixel_values)
    if dtype is None:
        return refused_context(
            model, "pixel_values dtype, layout, or inference context"
        )
    if dtype != torch.float16:
        return f"{fp16_only(dtype)} ({dtype} != float16)"
    dev = first_param.device if first_param is not None else hooks.model_device(model)
    if pixel_values.device != dev or not supports_device(dev, device_type):
        return f"requires {device_type.upper()} device 0 placement"
    if pixel_values.ndim != 4:
        return f"unsupported pixel_values shape {tuple(pixel_values.shape)}"
    expected_c = _resolve_num_channels(config)
    if expected_c is None:
        return "invalid config num_channels"
    if int(pixel_values.shape[1]) != expected_c:
        return f"channel count mismatch {int(pixel_values.shape[1])}"
    if (
        int(pixel_values.shape[0]) <= 0
        or int(pixel_values.shape[2]) < 16
        or int(pixel_values.shape[3]) < 16
    ):
        return f"unsupported spatial input shape {tuple(pixel_values.shape)}"
    return dtype


def _run_native(
    run: Callable[[Any], Any],
    model: Any,
    pixel_values: Any,
    spec: _CnnSpec,
    return_dict: bool,
    outputs: Any,
) -> Any:
    out = run(pixel_values)
    if spec.is_classifier:
        if not return_dict:
            return (out,)
        return outputs.ImageClassifierOutputWithNoAttention(
            loss=None, logits=out, hidden_states=None
        )

    if spec.model_type == "convnext":
        pooled = model.layernorm(out.mean(dim=(-2, -1)))
    else:
        pooled = out.mean(dim=(-2, -1), keepdim=True)
    if not return_dict:
        return (out, pooled)
    return outputs.BaseModelOutputWithPoolingAndNoAttention(
        last_hidden_state=out, pooler_output=pooled, hidden_states=None
    )


def _prepare_call(
    hooks: Any,
    torch: Any,
    model: Any,
    config: Any,
    fwd_sig: Any,
    spec: _CnnSpec,
    first_param: Any,
    call_args: tuple[Any, ...],
    call_kwargs: Mapping[str, Any],
    device_type: str = "cuda",
) -> tuple[Any, bool] | str:
    bound = _bind_forward_args(fwd_sig, call_args, call_kwargs, spec.allowed_args)
    if isinstance(bound, str):
        return bound
    if err := _option_gate(hooks, bound, config):
        return err
    pixel_values = bound.get("pixel_values")
    checked = _input_gate(
        hooks, torch, model, config, pixel_values, first_param, device_type
    )
    if isinstance(checked, str):
        return checked
    if err := _s1_reason(spec, pixel_values, device_type, config=config):
        return err
    return pixel_values, hooks.return_model_output(config, bound)


class _LazyHfCnnNative:
    """Defer Metal ResNet-50 packing until the first allowed non-224x224/256x256 call."""

    def __init__(
        self,
        engine_cls: Any,
        cache_dir: str | Path | None,
        config: Any,
        config_snapshot: tuple[Any, ...],
        spec: _CnnSpec,
        packed: PackedModel,
    ) -> None:
        self._engine_cls = engine_cls
        self._cache_dir = cache_dir
        self._config = config
        self._config_snapshot = config_snapshot
        self._spec = spec
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pid = os.getpid()
        self._closed = False
        self._packing = False
        self._isolated_dir: _IsolatedCacheDir | None = None
        self.packed: PackedModel = packed
        self.native: Any = None
        self.ahead: Ahead | None = None
        self.failed_reason: str | None = None
        _LIVE_CNN_OWNERS.add(self)

    def _disarm_in_child(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._packing = False
        self._closed = True
        native = self.native
        isolated = self._isolated_dir
        self.native = None
        self.ahead = None
        self._isolated_dir = None
        if isolated is not None:
            isolated._disarm_in_child()
        if native is not None:
            _neuter_native_in_child(native)

    def _ready_locked(self) -> tuple[PackedModel, Ahead] | str | None:
        if self._closed:
            return _CLOSED_REASON
        if self.failed_reason is not None:
            return self.failed_reason
        if self.native is not None and self.ahead is not None:
            return self.packed, self.ahead
        return None

    def _release_packing(self) -> None:
        with self._cond:
            self._packing = False
            self._cond.notify_all()

    def _prepack_error(self, model: Any) -> str | None:
        if _config_changed(model, self._config, self._config_snapshot):
            return _CONFIG_CHANGED_REASON
        if not self.packed.unchanged(model):
            return _STATE_CHANGED_REASON
        if self._closed:
            return _CLOSED_REASON
        return None

    def _build_native(
        self,
        hooks: Any,
        model: Any,
        record: dict[str, Any],
        where: str,
        gate: Callable[[Any, Any], bool | str],
    ) -> tuple[Any, Ahead, _IsolatedCacheDir | None]:
        isolated: _IsolatedCacheDir | None = None
        native: Any = None
        try:
            isolated = _open_isolated_cache_dir(self._cache_dir, model)
            pack_dir = None if isolated is None else isolated.path
            native = self._engine_cls.from_model(model, cache_dir=pack_dir)
            if _config_changed(model, self._config, self._config_snapshot):
                raise ValueError(_CONFIG_CHANGED_REASON)
            mismatch = _config_mismatch(self._config, native.config, self._spec)
            if mismatch is not None:
                raise ValueError(f"unsupported CNN config: {mismatch}")
            ahead = Ahead(
                hooks, record, where, gate, self.packed, native.forward_nchw_device
            )
        except BaseException:
            _close_native_and_dir(native, isolated)
            raise
        return native, ahead, isolated

    def _publish_native(
        self,
        native: Any,
        ahead: Ahead,
        isolated: _IsolatedCacheDir | None,
        model: Any,
        record: dict[str, Any],
        attached: Callable[..., None] | None,
    ) -> tuple[PackedModel, Ahead] | str:
        discard = False
        try:
            with self._cond:
                try:
                    if self._closed:
                        discard = True
                    else:
                        self.native = native
                        self.ahead = ahead
                        self._isolated_dir = isolated
                        if attached is not None:
                            try:
                                attached(model, record, ahead)
                            except Exception as exc:  # noqa: BLE001
                                self.native = None
                                self.ahead = None
                                self._isolated_dir = None
                                self.failed_reason = str(exc)
                                discard = True
                            except BaseException:
                                self.native = None
                                self.ahead = None
                                self._isolated_dir = None
                                discard = True
                                raise
                    result = self._ready_locked()
                finally:
                    self._packing = False
                    self._cond.notify_all()
        finally:
            if discard:
                _close_native_and_dir(native, isolated)
        return result if result is not None else _CLOSED_REASON

    def ensure(
        self,
        hooks: Any,
        model: Any,
        record: dict[str, Any],
        where: str,
        gate: Callable[[Any, Any], bool | str],
        attached: Callable[..., None] | None,
    ) -> tuple[PackedModel, Ahead] | str:
        if os.getpid() != self._pid:
            return _FORKED_REASON
        with self._cond:
            while self._packing and not self._closed:
                self._cond.wait()
            ready = self._ready_locked()
            if ready is not None:
                return ready
            self._packing = True
        try:
            if err := self._prepack_error(model):
                self._release_packing()
                return err
            native, ahead, isolated = self._build_native(
                hooks, model, record, where, gate
            )
        except Exception as exc:  # noqa: BLE001
            with self._cond:
                self.failed_reason = str(exc)
                self._packing = False
                self._cond.notify_all()
                return _CLOSED_REASON if self._closed else self.failed_reason
        except BaseException:
            self._release_packing()
            raise
        return self._publish_native(native, ahead, isolated, model, record, attached)

    def close(self) -> None:
        if os.getpid() != self._pid:
            return
        with self._cond:
            self._closed = True
            native = self.native
            isolated = self._isolated_dir
            self.native = None
            self.ahead = None
            self._isolated_dir = None
            self._cond.notify_all()
        _close_native_and_dir(native, isolated)

    def __del__(self) -> None:
        self.close()


def _prepare_lazy_mps_call(
    hooks: Any,
    torch: Any,
    config: Any,
    config_snapshot: tuple[Any, ...],
    fwd_sig: Any,
    spec: _CnnSpec,
    first_param: Any,
    model: Any,
    call_args: tuple[Any, ...],
    call_kwargs: Mapping[str, Any],
) -> tuple[Any, bool] | str:
    if _config_changed(model, config, config_snapshot):
        return _CONFIG_CHANGED_REASON
    return _prepare_call(
        hooks,
        torch,
        model,
        config,
        fwd_sig,
        spec,
        first_param,
        call_args,
        call_kwargs,
        "mps",
    )


def _lazy_mps_gate(
    prepare: Callable[
        [Any, tuple[Any, ...], Mapping[str, Any]], tuple[Any, bool] | str
    ],
    model: Any,
    pixels: Any,
) -> bool | str:
    prepared = prepare(model, (), {"pixel_values": pixels})
    return prepared if isinstance(prepared, str) else prepared[1]


def _setup_lazy_mps_resnet50(
    hooks: Any,
    torch: Any,
    engine_cls: Any,
    cache_dir: str | Path | None,
    model: Any,
    config: Any,
    spec: _CnnSpec,
    first_param: Any,
    record: dict[str, Any],
    attached: Callable[..., None] | None,
) -> tuple[_LazyHfCnnNative, dict[str, Any]]:
    outputs = importlib.import_module("transformers.modeling_outputs")
    packed = PackedModel(torch, model)
    config_snapshot = _cnn_config_snapshot(config)
    original = model.forward
    fwd_sig = signature(original)
    record.update(
        arch=spec.model_type,
        model_class=spec.cls_name,
        precision="fp16",
        effective_precision="fp16",
    )
    where = f"cnn {spec.cls_name}.forward"
    holder = _LazyHfCnnNative(
        engine_cls, cache_dir, config, config_snapshot, spec, packed
    )
    prepare = partial(
        _prepare_lazy_mps_call,
        hooks,
        torch,
        config,
        config_snapshot,
        fwd_sig,
        spec,
        first_param,
    )
    gate = partial(_lazy_mps_gate, prepare)

    @wraps(original)
    def forward(*call_args: Any, **call_kwargs: Any) -> Any:
        if _config_changed(model, config, config_snapshot):
            return hooks.delegate(
                record, original, _CONFIG_CHANGED_REASON, *call_args, **call_kwargs
            )
        ahead_now = holder.ahead
        begun = (
            ahead_now.begun(call_args, call_kwargs) if ahead_now is not None else None
        )
        prepared = prepare(model, call_args, call_kwargs) if begun is None else begun
        if isinstance(prepared, str):
            return hooks.delegate(record, original, prepared, *call_args, **call_kwargs)
        if begun is None and not packed.unchanged(model):
            return hooks.delegate(
                record, original, _STATE_CHANGED_REASON, *call_args, **call_kwargs
            )
        ready = holder.ensure(hooks, model, record, where, gate, attached)
        if isinstance(ready, str):
            return hooks.delegate(record, original, ready, *call_args, **call_kwargs)
        packed_ready, ahead = ready
        pixel_values, ret_dict = prepared
        run = partial(
            _run_native, ahead.output, model, pixel_values, spec, ret_dict, outputs
        )
        return run_packed(
            hooks,
            record,
            where,
            packed_ready,
            model,
            run,
            original,
            call_args,
            call_kwargs,
            begun is not None,
        )

    return holder, {"forward": forward}


def _open_eager_native(
    engine_cls: Any,
    cache_dir: str | Path | None,
    source: Any,
    config: Any,
    spec: _CnnSpec,
) -> tuple[Any, _IsolatedCacheDir | None]:
    isolated = _open_isolated_cache_dir(cache_dir, source)
    native: Any = None
    try:
        pack_dir = None if isolated is None else isolated.path
        native = engine_cls.from_model(source, cache_dir=pack_dir)
        mismatch = _config_mismatch(config, native.config, spec)
        if mismatch is not None:
            raise ValueError(f"unsupported CNN config: {mismatch}")
    except BaseException:
        _close_native_and_dir(native, isolated)
        raise
    return native, isolated


def _build_eager_forward(
    hooks: Any,
    torch: Any,
    model: Any,
    config: Any,
    spec: _CnnSpec,
    first_param: Any,
    record: dict[str, Any],
    device_type: str,
    native: Any,
    handle: Any,
    has_isolated: bool,
    owner_pid: int,
    attached: Callable[..., None] | None,
) -> Callable[..., Any]:
    outputs = importlib.import_module("transformers.modeling_outputs")
    packed = PackedModel(torch, model)
    original = model.forward
    fwd_sig = signature(original)
    record.update(
        arch=spec.model_type,
        model_class=spec.cls_name,
        precision="fp16",
        effective_precision="fp16",
    )
    where = f"cnn {spec.cls_name}.forward"

    def prepare(
        live_model: Any, call_args: tuple[Any, ...], call_kwargs: Mapping[str, Any]
    ) -> tuple[Any, bool] | str:
        return _prepare_call(
            hooks,
            torch,
            live_model,
            config,
            fwd_sig,
            spec,
            first_param,
            call_args,
            call_kwargs,
            device_type,
        )

    def gate(live_model: Any, pixels: Any) -> bool | str:
        prepared = prepare(live_model, (), {"pixel_values": pixels})
        return prepared if isinstance(prepared, str) else prepared[1]

    ahead = Ahead(hooks, record, where, gate, packed, native.forward_nchw_device)

    @wraps(original)
    def forward(*call_args: Any, **call_kwargs: Any) -> Any:
        if os.getpid() != owner_pid:
            return hooks.delegate(
                record, original, _FORKED_REASON, *call_args, **call_kwargs
            )
        if has_isolated and handle._closed:
            return hooks.delegate(
                record, original, _CLOSED_REASON, *call_args, **call_kwargs
            )
        begun = ahead.begun(call_args, call_kwargs)
        prepared = prepare(model, call_args, call_kwargs) if begun is None else begun
        if isinstance(prepared, str):
            return hooks.delegate(record, original, prepared, *call_args, **call_kwargs)
        pixel_values, ret_dict = prepared
        run = partial(
            _run_native, ahead.output, model, pixel_values, spec, ret_dict, outputs
        )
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

    if attached is not None:
        attached(model, record, ahead)
    return forward


def _setup(
    hooks: Any,
    engine_cls: Any,
    cache_dir: str | Path | None,
    model: Any,
    _ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    record: dict[str, Any],
    device_type: str = "cuda",
    attached: Callable[..., None] | None = None,
) -> Any:
    hooks.load_options(args, options, *hooks.HF_LOAD_OPTIONS)
    spec = _cnn_spec(model)
    config = getattr(model, "config", None)
    if config is None:
        raise ValueError("model has no config")

    torch = hooks.torch_module()
    first_param = next(model.parameters(), None)
    if device_type == "mps" and _is_resnet50_classifier(spec, config):
        return _setup_lazy_mps_resnet50(
            hooks,
            torch,
            engine_cls,
            cache_dir,
            model,
            config,
            spec,
            first_param,
            record,
            attached,
        )
    # Only the CUDA engine was measured with weights that are not those of the model.
    rounded = (
        device_type == "cuda"
        and first_param is not None
        and first_param.dtype == torch.float16
    )
    hf_cache_dir = options.get("cache_dir")
    source = (
        (
            _unrounded(torch, model, {}, cache_dir=hf_cache_dir)
            if hf_cache_dir is not None
            else _unrounded(torch, model, {})
        )
        if rounded
        else model
    )
    native, isolated = _open_eager_native(engine_cls, cache_dir, source, config, spec)
    handle: Any = _IsolatedNativeHandle(native, isolated)
    owner_pid = os.getpid()

    try:
        forward = _build_eager_forward(
            hooks,
            torch,
            model,
            config,
            spec,
            first_param,
            record,
            device_type,
            native,
            handle,
            True,
            owner_pid,
            attached,
        )
    except BaseException:
        handle.close()
        raise
    return handle, {"forward": forward}


# The largest batch and the most pixels of one image that the engine of each device takes. At 384 x 384 on CUDA one image of eight
# had a larger error than stock FP16. Cards before compute capability 7.5 have no fused blocks.
_TIMM_EFFNET_LIMITS = {
    "cuda": (32, 300 * 300),
    "cuda before 7.5": (1, 300 * 300),
    "mps": (32, 384 * 384),
}


def _timm_s1_reason(pixel_values: Any, device_type: str = "cuda") -> str | None:
    """Spec S1: delegate the shapes of timm EfficientNet where torch.compile(reduce-overhead) wins or stock FP16 is closer."""
    batch, _, height, width = (int(d) for d in pixel_values.shape)
    pixels = height * width
    max_batch, max_pixels = _TIMM_EFFNET_LIMITS[device_type]
    if batch > max_batch or pixels > max_pixels:
        return f"timm efficientnet batch={batch} pixels={pixels} (S1 not faster than torch.compile, or not as close as stock)"
    return None


def _is_supported_timm_class(model: Any) -> bool:
    cls = type(model)
    return (
        cls.__name__ == "EfficientNet" and cls.__module__ == "timm.models.efficientnet"
    )


def _timm_input_gate(
    hooks: Any,
    torch: Any,
    model: Any,
    in_c: int,
    pixel_values: Any,
    device_type: str = "cuda",
) -> Any:
    if pixel_values is None:
        return "pixel_values is None"
    dtype = hooks.inference_dtype(torch, model, pixel_values)
    if dtype is None:
        return refused_context(
            model, "pixel_values dtype, layout, or inference context"
        )
    if dtype != torch.float16:
        return fp16_only(dtype)
    dev = hooks.model_device(model)
    if pixel_values.device != dev or not supports_device(dev, device_type):
        return f"requires {device_type.upper()} device 0 placement"
    if pixel_values.ndim != 4:
        return f"unsupported pixel_values shape {tuple(pixel_values.shape)}"
    if int(pixel_values.shape[1]) != in_c:
        return f"channel count mismatch {int(pixel_values.shape[1])}"
    if (
        int(pixel_values.shape[0]) <= 0
        or int(pixel_values.shape[2]) < 16
        or int(pixel_values.shape[3]) < 16
    ):
        return f"unsupported spatial input shape {tuple(pixel_values.shape)}"
    return dtype


def _tensors(model: Any) -> dict[str, Any]:
    return {
        n: t.detach() for n, t in (*model.named_parameters(), *model.named_buffers())
    }


def _checkpoint(
    torch: Any, model: Any, cache_dir: str | Path | None = None
) -> dict[str, Any]:
    """The weights of `model` from its folder or the local Hugging Face cache. Nothing is downloaded."""
    if timm := getattr(model, "pretrained_cfg", None):
        name, revision = timm["hf_hub_id"], None
    else:
        name, revision = (
            model.config._name_or_path,
            getattr(model.config, "_commit_hash", None),
        )
    for file in ("model.safetensors", "pytorch_model.bin"):
        path = Path(name) / file
        if not Path(name).is_dir():
            hub_kwargs: dict[str, Any] = {"revision": revision}
            if cache_dir is not None:
                hub_kwargs["cache_dir"] = cache_dir
            path = importlib.import_module("huggingface_hub").try_to_load_from_cache(
                name, file, **hub_kwargs
            )
        if not isinstance(path, (str, Path)) or not Path(path).is_file():
            continue
        if file.endswith("safetensors"):
            full = importlib.import_module("safetensors.torch").load_file(path)
        else:
            full = torch.load(path, map_location="cpu", weights_only=True)
        prefix = f"{getattr(model, 'base_model_prefix', '')}."  # a model without its head has shorter names
        return {n.removeprefix(prefix): t for n, t in full.items()} | full
    return {}


def _unrounded(
    torch: Any,
    model: Any,
    first: dict[str, Any],
    *,
    cache_dir: str | Path | None = None,
) -> Any:
    """`model` with the FP32 weights that its FP16 weights were rounded from, or `model` itself when they are not at hand.

    Most of the error of an FP16 EfficientNet comes from ``model.half()``, which rounds the BatchNorm and depthwise weights too. The engine
    keeps those in FP32, and it rounds the filters of a convolution so that their sums stay. `first` has the tensors from the
    creation of the model, and the second source is its checkpoint. Weights count only when all of them round to the present
    ones bit for bit.
    """
    now = _tensors(model)
    for source in (
        lambda: first,
        lambda: _checkpoint(torch, model, cache_dir=cache_dir),
    ):
        try:
            full = source()
            if not all(
                n in full
                and full[n].dtype == torch.float32
                and not full[n].is_meta
                and full[n].shape == t.shape
                and torch.equal(full[n].to(t.device).to(t.dtype), t)
                for n, t in now.items()
                if t.is_floating_point()
            ):
                continue
            memo = {id(v): v for n, v in vars(model).items() if not n.startswith("_")}
            for n, t in model.named_parameters():
                memo[id(t)] = torch.nn.Parameter(full[n], requires_grad=False)
            for n, t in model.named_buffers():
                memo[id(t)] = full.get(n, t)
            return copy.deepcopy(model, memo)
        except Exception:  # noqa: BLE001
            continue  # the present weights do as well as stock
    return model


class _LazyTimmNative:
    """Lazily pack a timm EfficientNet once moved to target device/FP16, closing cleanly on uninstall."""

    def __init__(
        self,
        engine_cls: Any,
        cache_dir: str | Path | None,
        first: dict[str, Any] | None = None,
        ready: Callable[[Any], None] | None = None,
        limits: str = "cuda",
    ) -> None:
        self._engine_cls = engine_cls
        self._cache_dir = cache_dir
        self._first = first
        self._ready = ready
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pid = os.getpid()
        self._closed = False
        self._packing = False
        self._isolated_dir: _IsolatedCacheDir | None = None
        self.limits = limits
        self.native: Any = None
        self.packed: PackedModel | None = None
        self.failed_reason: str | None = None
        _LIVE_CNN_OWNERS.add(self)

    def _disarm_in_child(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._packing = False
        self._closed = True
        native = self.native
        isolated = self._isolated_dir
        self.native = None
        self.packed = None
        self._isolated_dir = None
        if isolated is not None:
            isolated._disarm_in_child()
        if native is not None:
            _neuter_native_in_child(native)

    def _ready_locked(self) -> tuple[Any, PackedModel] | str | None:
        if self._closed:
            return _CLOSED_REASON
        if self.failed_reason is not None:
            return self.failed_reason
        if self.native is not None and self.packed is not None:
            return self.native, self.packed
        return None

    def _release_packing(self) -> None:
        with self._cond:
            self._packing = False
            self._cond.notify_all()

    def _build_native(
        self, torch: Any, model: Any
    ) -> tuple[Any, PackedModel, _IsolatedCacheDir | None]:
        isolated: _IsolatedCacheDir | None = None
        native: Any = None
        try:
            if not all(name == "" or plain_layer(layer) for name, layer in model.named_modules()):
                raise ValueError("a layer runs more than the library")  # the state noted here would hide it
            packed = PackedModel(torch, model)
            source = (
                model if self._first is None else _unrounded(torch, model, self._first)
            )
            isolated = _open_isolated_cache_dir(self._cache_dir, source)
            pack_dir = None if isolated is None else isolated.path
            native = self._engine_cls.from_model(source, cache_dir=pack_dir)
        except BaseException:
            _close_native_and_dir(native, isolated)
            raise
        finally:
            self._first = None if self._first is None else {}
        return native, packed, isolated

    def _publish_native(
        self,
        native: Any,
        packed: PackedModel,
        isolated: _IsolatedCacheDir | None,
        model: Any,
    ) -> tuple[Any, PackedModel] | str:
        discard = False
        try:
            with self._cond:
                try:
                    if self._closed:
                        discard = True
                    else:
                        self.native = native
                        self.packed = packed
                        self._isolated_dir = isolated
                        if self._ready is not None:
                            try:
                                self._ready(model)
                            except Exception as exc:  # noqa: BLE001
                                self.native = None
                                self.packed = None
                                self._isolated_dir = None
                                self.failed_reason = str(exc)
                                discard = True
                            except BaseException:
                                self.native = None
                                self.packed = None
                                self._isolated_dir = None
                                discard = True
                                raise
                    result = self._ready_locked()
                finally:
                    self._packing = False
                    self._cond.notify_all()
        finally:
            if discard:
                _close_native_and_dir(native, isolated)
        return result if result is not None else _CLOSED_REASON

    def ensure(self, torch: Any, model: Any) -> tuple[Any, PackedModel] | str:
        if os.getpid() != self._pid:
            return _FORKED_REASON
        with self._cond:
            while self._packing and not self._closed:
                self._cond.wait()
            ready = self._ready_locked()
            if ready is not None:
                return ready
            self._packing = True
        try:
            native, packed, isolated = self._build_native(torch, model)
        except Exception as exc:  # noqa: BLE001
            with self._cond:
                self.failed_reason = str(exc)
                self._packing = False
                self._cond.notify_all()
                return _CLOSED_REASON if self._closed else self.failed_reason
        except BaseException:
            self._release_packing()
            raise
        return self._publish_native(native, packed, isolated, model)

    def close(self) -> None:
        if os.getpid() != self._pid:
            return
        with self._cond:
            self._closed = True
            native = self.native
            isolated = self._isolated_dir
            self.native = None
            self.packed = None
            self._isolated_dir = None
            self._cond.notify_all()
        _close_native_and_dir(native, isolated)

    def __del__(self) -> None:
        self.close()


def _prepare_timm_call(
    hooks: Any,
    torch: Any,
    model: Any,
    in_c: int,
    holder: _LazyTimmNative,
    call_args: tuple[Any, ...],
    call_kwargs: Mapping[str, Any],
    device_type: str,
) -> tuple[Any, PackedModel] | str:
    if len(call_args) == 1 and not call_kwargs:
        x = call_args[0]
    elif not call_args and len(call_kwargs) == 1 and "x" in call_kwargs:
        x = call_kwargs["x"]
    else:
        return "unsupported timm forward arguments"
    if getattr(model, "grad_checkpointing", False):
        return "grad_checkpointing enabled"
    checked = _timm_input_gate(hooks, torch, model, in_c, x, device_type)
    if isinstance(checked, str):
        return checked
    if err := _timm_s1_reason(x, holder.limits):
        return err
    ready = holder.ensure(torch, model)
    if isinstance(ready, str):
        return ready
    return x, ready[1]


def _setup_timm(
    hooks: Any,
    engine_cls: Any,
    cache_dir: str | Path | None,
    model: Any,
    record: dict[str, Any],
    device_type: str = "cuda",
    attached: Callable[..., None] | None = None,
) -> Any:
    if not _is_supported_timm_class(model):
        raise ValueError(f"unsupported timm CNN class {type(model).__name__}")
    in_c = int(model.conv_stem.in_channels)
    # Only the CUDA engine was measured with weights that are not those of the model.
    first = _tensors(model) if device_type == "cuda" else None
    torch = hooks.torch_module()
    limits = device_type
    if device_type == "cuda" and torch.cuda.get_device_capability(0) < (7, 5):
        limits = "cuda before 7.5"
    where = "cnn EfficientNet.forward"

    def prepare(
        model: Any, call_args: tuple[Any, ...], call_kwargs: Mapping[str, Any]
    ) -> tuple[Any, PackedModel] | str:
        return _prepare_timm_call(
            hooks, torch, model, in_c, holder, call_args, call_kwargs, device_type
        )

    def gate(model: Any, pixels: Any) -> PackedModel | str:
        prepared = prepare(model, (pixels,), {})
        return prepared if isinstance(prepared, str) else prepared[1]

    ahead = Ahead(hooks, record, where, gate)

    def packed_now(
        model: Any,
    ) -> None:  # the model of this function would never be freed: the photos hold ``ahead``, and that the holder
        ahead.run, ahead.packed = holder.native.forward_nchw_device, holder.packed
        # Transformers puts other parameters into a model that it wraps, so the photos wait for the final ones.
        if attached is not None:
            attached(model, record, ahead)

    holder = _LazyTimmNative(engine_cls, cache_dir, first, packed_now, limits)
    original = model.forward
    record.update(
        arch="timm_efficientnet",
        model_class=type(model).__name__,
        precision="fp16",
        effective_precision="fp16",
    )

    @wraps(original)
    def forward(*call_args: Any, **call_kwargs: Any) -> Any:
        begun = ahead.begun(call_args, call_kwargs)
        prepared = prepare(model, call_args, call_kwargs) if begun is None else begun
        if isinstance(prepared, str):
            return hooks.delegate(record, original, prepared, *call_args, **call_kwargs)
        x, packed = prepared
        run = partial(ahead.output, x)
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

    return holder, {"forward": forward}


def _timm_factory(
    patches: Any,
    hooks: Any,
    engine_cls: Any,
    cache_dir: str | Path | None,
    device_type: str,
    attached: Callable[..., None] | None = None,
) -> Any:
    loading = threading.local()

    def factory(original: Any) -> Any:
        @wraps(original)
        def created(*args: Any, **kwargs: Any) -> Any:
            if getattr(loading, "active", False):
                return original(*args, **kwargs)
            loading.active = True
            try:
                model = original(*args, **kwargs)
            finally:
                loading.active = False
            if _is_supported_timm_class(model) and not kwargs.get(
                "features_only", False
            ):
                patches.load(
                    model,
                    lambda record: _setup_timm(
                        hooks,
                        engine_cls,
                        cache_dir,
                        model,
                        record,
                        device_type,
                        attached,
                    ),
                    str(args[0] if args else kwargs.get("model_name", "")),
                )
            return model

        return created

    return factory


def install(
    hooks: Any,
    patches: Any,
    engine_cls: Any,
    *,
    cache_dir: str | Path | None = None,
    device_type: str = "cuda",
    attached: Callable[..., None] | None = None,
    more: Iterable[tuple[str, str, str, Any]] = (),
) -> bool:
    """Patch HF ResNet / ConvNeXt ``from_pretrained`` and timm ``create_model`` loaders."""

    def setup(model: Any, ref: Any, args: Any, options: Any, record: Any) -> Any:
        return _setup(
            hooks,
            engine_cls,
            cache_dir,
            model,
            ref,
            args,
            options,
            record,
            device_type,
            attached,
        )

    loader = patches.loader(
        setup,
        matches=lambda model, _ref: _is_supported_class(model),
    )
    timm_loader = _timm_factory(
        patches, hooks, engine_cls, cache_dir, device_type, attached
    )
    targets: list[tuple[str, str, str, Any]] = [
        *(("transformers", cls, "from_pretrained", loader) for cls in _ALL_CLASSES),
        ("timm.models._factory", "", "create_model", timm_loader),
        *more,
    ]
    return bool(patches.install(*targets, cache_dir=cache_dir))
