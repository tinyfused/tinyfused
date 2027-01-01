# SPDX-License-Identifier: MIT
"""kokoro ``KModel`` drop-in shared by the Metal and CUDA kokoro engines.

The adapter owns the ``KModel.__init__`` patch, model directory and
config checks, and the ``forward`` / ``forward_with_tokens`` routes.

The engine module supplies ``open_handle(model_dir)``, which builds its native handle
(``synthesize_phonemes``, ``synthesize_ids``, ``device_name``), and a backend label.
"""

from __future__ import annotations

import json
import os
import pathlib
from contextvars import ContextVar
from functools import wraps
from typing import Any, Callable, Protocol, TypeVar

from ._model_watch import LoadedWeights
from ._speech import SpeechHooks

# SDK forward invokes the patched token entry on the same instance.
_sdk_forward: ContextVar[Any] = ContextVar("kokoro_sdk_forward", default=None)


class Voice(Protocol):
    """The native handle may replace either forward or fuse the whole synthesizer."""

    @property
    def device_name(self) -> str: ...
    def synthesize_ids(
        self, ids: Any, style: Any, /, *, speed: float
    ) -> tuple[Any, Any, float, float]: ...
    def synthesize_phonemes(
        self, text: str, style: Any, /, *, speed: float
    ) -> tuple[Any, Any, float, float]: ...


def _ensure_espeak_data_path() -> None:
    """Ensure ESPEAK_DATA_PATH fits espeak-ng's 120-char path_home buffer."""
    if os.environ.get("ESPEAK_DATA_PATH"):
        return
    for cand in (
        "/opt/homebrew/share/espeak-ng-data",
        "/usr/local/share/espeak-ng-data",
    ):
        if os.path.isdir(cand):
            os.environ["ESPEAK_DATA_PATH"] = cand
            return
    try:
        import espeakng_loader  # type: ignore[import-not-found]

        dp = espeakng_loader.get_data_path()
        if dp and len(dp) < 110 and os.path.isdir(dp):
            os.environ["ESPEAK_DATA_PATH"] = dp
    except (ImportError, OSError, RuntimeError, ValueError):
        pass


def _resolve_model_dir(
    repo_id: str, config: Any = None, model: Any = None
) -> pathlib.Path:
    """Return the local checkpoint directory; a failed download raises its own error."""
    fname = "kokoro-v1_0.pth"
    if model is not None:
        checkpoint = pathlib.Path(model)
        if checkpoint.name != fname or not checkpoint.is_file():
            raise ValueError("unsupported local Kokoro checkpoint")
        return checkpoint.parent
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    if repo_id != "hexgrad/Kokoro-82M":
        raise ValueError(f"no known Kokoro weights file for {repo_id!r}")
    try:
        cfg_p = hf_hub_download(
            repo_id=repo_id, filename="config.json", local_files_only=True
        )
        hf_hub_download(repo_id=repo_id, filename=fname, local_files_only=True)
        return pathlib.Path(cfg_p).parent
    except (ImportError, OSError, RuntimeError, ValueError):
        pass  # not cached: download below, and let its error say why it failed
    cfg_p = hf_hub_download(repo_id=repo_id, filename="config.json")
    hf_hub_download(repo_id=repo_id, filename=fname)
    return pathlib.Path(cfg_p).parent


def _config_is_compatible(cfg: dict[str, Any]) -> tuple[bool, str | None]:
    groups: list[tuple[Any, dict[str, Any], str]] = [
        (
            cfg,
            dict(hidden_dim=512, style_dim=128, n_layer=3),
            "hidden_dim/style_dim/n_layer",
        ),
        (
            cfg,
            dict(n_token=178, max_dur=50, text_encoder_kernel_size=5),
            "n_token/max_dur/text_encoder_kernel_size",
        ),
        (
            cfg.get("plbert"),
            dict(
                hidden_size=768,
                num_attention_heads=12,
                intermediate_size=2048,
                num_hidden_layers=12,
            ),
            "plbert shape",
        ),
        (
            cfg.get("istftnet"),
            dict(
                upsample_rates=[10, 6],
                upsample_kernel_sizes=[20, 12],
                gen_istft_n_fft=20,
                gen_istft_hop_size=5,
                resblock_kernel_sizes=[3, 7, 11],
                resblock_dilation_sizes=[[1, 3, 5]] * 3,
                upsample_initial_channel=512,
            ),
            "istftnet config",
        ),
    ]
    for actual, expected, label in groups:
        if not isinstance(actual, dict) or any(
            actual.get(key) != value for key, value in expected.items()
        ):
            return False, "unsupported " + label
    return True, None


Handle = TypeVar("Handle")


def open_native(
    open_handle: Callable[[pathlib.Path], Handle],
    repo_id: str | None,
    config: dict[str, Any] | str | None,
    model: str | None,
) -> Handle:
    """Resolve and check the Kokoro-82M checkpoint, then open the native handle."""
    directory = _resolve_model_dir(
        repo_id or "hexgrad/Kokoro-82M", config=config, model=model
    )
    saved = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if not config:
        config = saved
    elif not isinstance(config, dict):
        config = json.loads(pathlib.Path(config).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("expected a Kokoro model config")
    if config != saved:
        # The engine reads the vocabulary and the layers from the saved one.
        raise ValueError("a config other than the checkpoint's config.json")
    ok, reason = _config_is_compatible(config)
    if not ok:
        raise ValueError(reason)
    return open_handle(directory)


def _as_numpy(value: Any) -> Any:
    import numpy as np  # type: ignore[import-not-found]

    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def _tensors(
    torch: Any,
    status: dict[str, Any],
    result: tuple[Any, Any, float, float],
    *,
    tokens: int | None = None,
) -> tuple[Any, Any]:
    audio, durations, front_ms, gen_ms = result
    if audio.ndim != 1 or not audio.size or audio.dtype != "float32":
        raise ValueError("Kokoro requires a float32 audio vector")
    if durations.ndim != 1 or durations.dtype != "int64":
        raise ValueError("Kokoro requires an int64 duration vector")
    if tokens is not None and durations.size != tokens:
        raise ValueError("Kokoro requires one duration per input token")
    pair = torch.from_numpy(audio), torch.from_numpy(durations)
    status["last_ms"] = {
        "front": round(front_ms, 3),
        "gen": round(gen_ms, 3),
        "total": round(front_ms + gen_ms, 3),
    }
    return pair


class _Status(dict[str, Any]):
    """The status of one model. A copy or a pickle of the model gets one of its own."""

    def __reduce__(self) -> tuple[Any, tuple[dict[str, Any]]]:
        kept = {key: self[key] for key in ("backend", "profile", "lazy_torch")}
        reason = "a copy of a model runs the original and does not count its calls"
        return dict, (
            {"accelerated": False, "path": "original", "reason": reason, **kept},
        )


def _stock_method(owner: Any, name: str) -> Any:
    """Return the method to call without the engine.

    A method that is replaced on the class later must run then, so look it up in each call.
    """
    bound = getattr(owner, name)
    if name in vars(owner):
        return bound

    @wraps(bound)
    def stock(*args: Any, **kwargs: Any) -> Any:
        return getattr(type(owner), name)(owner, *args, **kwargs)

    return stock


class KokoroHook:
    """One installation per suite. Every model owns a separate synthesis handle."""

    def __init__(
        self, backend: SpeechHooks, *, required_device: str | None = None
    ) -> None:
        self._required_device = required_device
        self.backend = backend
        self._patches: list[Any] = []
        self._activation = backend.Activation()

    def _device_mismatch(self, model: Any) -> bool:
        device = getattr(model, "device", None)
        return bool(
            self._required_device
            and device is not None
            and str(device) != self._required_device
        )

    def _delegate_reason(
        self,
        model: Any,
        native: Voice,
        style: Any,
        speed: Any,
        ids: Any,
        text: Any = "",
    ) -> str | None:
        check = getattr(native, "first_calls", None)
        if check is not None and check.failed:
            return str(check.failed)
        same = getattr(native, "same_weights", None)
        if same is not None and not same(model):
            return "weights changed after loading"
        if self._device_mismatch(model):
            return "model moved off native device"
        if getattr(model, "training", False):
            return "training mode"
        precision = getattr(native, "supports_precision", None)
        if precision is not None and not precision(model):
            return "unsupported or changed precision"
        supports = getattr(native, "supports_inputs", None)
        if supports is not None and not supports(style, ids, speed):
            return "unsupported speed, style or token tensor"
        speaks = getattr(native, "supports_phonemes", None)
        if speaks is not None and not speaks(text):
            return "more phonemes than the model takes"
        return None

    def _delegate(
        self,
        model: Any,
        native: Voice,
        status: dict[str, Any],
        style: Any,
        speed: Any,
        ids: Any = None,
        text: Any = "",
    ) -> bool:
        reason = self._delegate_reason(model, native, style, speed, ids, text)
        if reason is None:
            return False
        self.backend.note_delegation(status, reason, engine="kokoro")
        return True

    def _compared(
        self,
        native: Voice,
        status: dict[str, Any],
        size: float,
        engine: Callable[[], tuple[Any, Any]],
        original: Callable[[], tuple[Any, Any]],
    ) -> tuple[Any, Any] | None:
        """Return the original's answer if this call has to be compared with it.

        An error of the engine reaches the caller, as in a call without a comparison.
        """
        check = getattr(native, "first_calls", None)
        if check is None or not check.wanted(size):
            return None
        try:
            answer: tuple[Any, Any] = check.run(size, engine, original)
        except Exception as error:
            if check.failed:
                self.backend.accelerator_failed(status, error, "kokoro comparison")
            raise
        if check.failed:
            self.backend.note_delegation(status, check.failed, engine="kokoro")
        else:
            self.backend.count_original(status)
        return answer

    def _counted(self, status: dict[str, Any], stock: Any) -> Any:
        @wraps(stock)
        def original(*args: Any, **kwargs: Any) -> Any:
            self.backend.count_original(status)
            return stock(*args, **kwargs)

        return original

    def _put(self, owner: Any, name: str, route: Any) -> None:
        # A copy or a pickle of the model gets its own original method instead.
        setattr(owner, name, self.backend._InstanceRoute(owner, name, route))

    def _targets(self, model: Any) -> list[tuple[Any, str, Callable[..., Any]]]:
        """List the methods to route: owner, name and the factory of the native call."""
        targets = [
            (model, "forward", self._forward),
            (model, "forward_with_tokens", self._tokens),
        ]
        return [target for target in targets if callable(getattr(*target[:2], None))]

    def _attach(
        self,
        model: Any,
        open_model: Callable[[], Any],
        status: dict[str, Any],
        activation: Any,
    ) -> None:
        backend = self.backend
        model.tinyfused = status
        child = activation.child(status)
        targets: list[tuple[Any, str, Callable[..., Any]]] = []
        try:
            targets = self._targets(model)
            native = open_model()
        except Exception as exc:
            status["reason"] = backend.warn_load_fallback("kokoro", exc)
            # A model without the parts to route still counts its calls.
            for owner, name, _ in targets or KokoroHook._targets(self, model):
                self._put(
                    owner, name, self._counted(status, _stock_method(owner, name))
                )
            return
        if callable(getattr(model, "parameters", None)):
            native.same_weights = LoadedWeights(model).same
        status.update(accelerated=True, path="tinyfused", device=native.device_name)
        if getattr(native, "first_calls", None) is not None:
            status["uncompared_card"] = native.device_name
        for owner, name, route in targets:
            stock = _stock_method(owner, name)
            accelerated = backend._route(
                self._counted(status, stock),
                route(model, stock, native, status),
                ("kokoro",),
                "kokoro",
                child,
            )
            self._put(owner, name, accelerated)

    def _forward(
        self, model: Any, original: Any, native: Voice, status: dict[str, Any]
    ) -> Any:
        backend = self.backend

        def forward(
            phonemes: str, ref_s: Any, speed: float = 1, return_output: bool = False
        ) -> Any:
            def stock(return_output: bool) -> Any:
                scope = _sdk_forward.set(model)
                try:
                    return original(phonemes, ref_s, speed, return_output)
                finally:
                    _sdk_forward.reset(scope)

            def reference() -> tuple[Any, Any]:
                output = stock(True)
                return output.audio, output.pred_dur

            def engine() -> tuple[Any, Any]:
                result = native.synthesize_phonemes(
                    phonemes, _as_numpy(ref_s), speed=float(speed)
                )
                return _tensors(backend.torch_module(), status, result)

            if self._delegate(model, native, status, ref_s, speed, text=phonemes):
                return stock(return_output)
            # Two marks stand around the phonemes, so an empty text is compared as well.
            size = (len(phonemes) + 2) / speed
            pair = self._compared(native, status, size, engine, reference)
            if pair is None:
                pair = backend.run_accelerated(status, "kokoro forward", engine)
            audio, durations = pair
            return (
                model.Output(audio=audio, pred_dur=durations)
                if return_output
                else audio
            )

        return forward

    def _token_error(self, device: Any, input_ids: Any, ref_s: Any) -> str | None:
        if device is not None and (
            getattr(input_ids, "device", None) != device
            or getattr(ref_s, "device", None) != device
        ):
            return "mixed token devices"
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            return "input_ids batch is not 1"
        if not 0 < input_ids.shape[1] <= 512:
            return "the model takes 1 to 512 tokens"
        return None

    def _tokens(
        self, model: Any, original: Any, native: Voice, status: dict[str, Any]
    ) -> Any:
        backend = self.backend

        def forward_with_tokens(input_ids: Any, ref_s: Any, speed: float = 1) -> Any:
            if _sdk_forward.get() is model or self._delegate(
                model, native, status, ref_s, speed, input_ids
            ):
                return original(input_ids, ref_s, speed)
            # KModel.to() can move the parameters after the hook is attached.
            device = getattr(model, "device", None)
            reason = self._token_error(device, input_ids, ref_s)
            if reason is None:
                # Look at them as they came. The engine takes 32 bits of a number.
                ids = _as_numpy(input_ids[0])
                if ids.min() < 0 or ids.max() >= 178:  # n_token of the checkpoint
                    reason = "a token that the model does not have"
            if reason is not None:
                backend.note_delegation(status, reason, engine="kokoro")
                return original(input_ids, ref_s, speed)

            def synthesize() -> Any:
                result = native.synthesize_ids(
                    ids, _as_numpy(ref_s), speed=float(speed)
                )
                audio, durations = _tensors(
                    backend.torch_module(), status, result, tokens=input_ids.shape[1]
                )
                if device is None:
                    return audio, durations
                return audio.to(device), durations.to(device)

            answer = self._compared(
                native,
                status,
                input_ids.shape[1] / speed,
                synthesize,
                lambda: original(input_ids, ref_s, speed),
            )
            if answer is not None:
                return answer
            return backend.run_accelerated(
                status, "kokoro forward_with_tokens", synthesize
            )

        return forward_with_tokens

    def _model_class(self) -> Any:
        module = self.backend._optional_module(
            "kokoro.model"
        ) or self.backend._optional_module("kokoro")
        return self.backend._target_export(module, "KModel")

    def install(
        self,
        open_model: Callable[[str | None, Any, str | None], Any],
        *,
        backend: str,
        profile: str,
    ) -> bool | None:
        """Patch ``KModel.__init__`` so new models route inference to ``open_model``'s handle.

        ``open_model(repo_id, config, model)`` returns the native handle or raises; a
        model whose handle cannot be opened keeps running the stock forward.
        """
        if self._patches:
            return None
        owner = self._model_class()
        if owner is None or not self.backend.ordinary_owner(owner):
            return False

        activation = self._activation

        def make_init(original: Any) -> Any:
            def init(
                model_instance: Any,
                repo_id: str | None = None,
                config: dict[str, Any] | str | None = None,
                model: str | None = None,
                disable_complex: bool = False,
            ) -> None:
                _ensure_espeak_data_path()
                original(
                    model_instance,
                    repo_id,
                    config,
                    model,
                    disable_complex=disable_complex,
                )
                if not activation.active or not self.backend._eligible(
                    ("kokoro",), "kokoro"
                ):
                    return
                status = _Status(
                    accelerated=False,
                    path="original",
                    backend=backend,
                    profile=profile,
                    lazy_torch=False,
                    reason=None,
                    calls={"accelerated": 0, "original": 0},
                    last_ms={"front": 0.0, "gen": 0.0, "total": 0.0},
                )
                self._attach(
                    model_instance,
                    lambda: open_model(repo_id, config, model),
                    status,
                    activation,
                )

            return init

        patch = self.backend.InPlacePatch(owner, "__init__", make_init, deferred=True)
        with self.backend.commit_install("kokoro") as allowed:
            if not allowed or activation is not self._activation:
                return False
            if not self._patches:
                self.backend.publish_patches(self._patches, (patch,))
        return None

    def uninstall(self) -> None:
        """Revoke live routes and restore the original KModel initializer."""
        self._activation.invalidate()
        self._activation = self.backend.Activation()
        self.backend.restore_patches(self._patches)
