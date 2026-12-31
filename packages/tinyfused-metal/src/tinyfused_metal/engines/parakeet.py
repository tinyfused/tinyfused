# SPDX-License-Identifier: MIT
"""One-line drop-in bare-Metal accelerator for parakeet-mlx (Parakeet Ultra & TDT 0.6B v3)."""

from __future__ import annotations

import ctypes
import json
import pathlib
from typing import Any, Callable, Optional

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime.engines.parakeet import (
    bind_parakeet_lib,
    build_tdt_model as _shared_build_tdt_model,
    config_is_compatible as _config_is_compatible,
    init_parakeet_buffers,
    load_audio_fast as _load_audio_fast,
    parakeet_transcribe_call,
    resolve_parakeet_model_dir as _resolve_model_dir,
    transcribe_tdt_chunks as _shared_transcribe_tdt_chunks,
    try_init_parakeet_metal,
    validate_chunk_params as _validate_chunk_params,
)

from tinyfused_metal import load_library, shader_path
from tinyfused_metal._dropin import (
    Activation,
    InPlacePatch,
    _eligible,
    _prepare_module,
    _route,
    commit_install,
    count_accelerated,
    delegate,
    engine_uninstall,
    legacy_install,
    note_delegation,
    ordinary_owner,
    publish_patches,
    restore_patches,
    run_accelerated,
)
from tinyfused_metal._native import NativeCalls, native_call, native_close
from tinyfused_metal.engines._mlx_state import pin_weights, same_tree
from tinyfused_metal.packers.parakeet import checkpoint_signature, pack_parakeet_weights
from tinyfused_metal.tfw import default_cache_dir, validate_tfw

_DIR = pathlib.Path(__file__).resolve().parent
_LIB: ctypes.CDLL | None = None
_PATCHES: list[InPlacePatch] = []
_ACTIVATION = Activation()


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = bind_parakeet_lib(load_library("parakeet"), cuda=False)
    return _LIB


class BareMetalParakeetHandle(NativeCalls):
    """Owns the native bare-Metal Parakeet engine and scratch output buffers."""

    MAX_OUT = 16384

    def __init__(
        self,
        model_dir: pathlib.Path,
        *,
        enc_quant: str = "fp16",
        dec_quant: str = "q8",
        profile: str = "interactive",
    ):
        self.lib = _load_lib()
        self.enc_quant = enc_quant
        self.dec_quant = dec_quant
        self.dec_qmode = {"fp16": 3, "q8": 1, "q4": 2}[dec_quant]
        self.effective_decoder_precision = "unused"
        self.profile = profile
        self.layers_per_commit = 1 if profile == "interactive" else 0

        key = checkpoint_signature(model_dir, enc_quant)[:24]
        tfw_path = default_cache_dir("parakeet") / f"pk_{key}_{enc_quant}.tfw"
        pack_parakeet_weights(model_dir, tfw_path, enc_quant=enc_quant)
        self.tfw_path = tfw_path
        meta = json.loads(pathlib.Path(str(tfw_path) + ".json").read_text(encoding="utf-8"))
        self.vocabulary: list[str] = meta["vocabulary"]
        self.durations: list[int] = meta["config"]["durations"]

        validate_tfw(tfw_path)
        self._handle = self.lib.tf_pk_create(
            str(shader_path("tf_metal_common.metal", "parakeet")).encode(),
            str(shader_path("tf_parakeet.metal", "parakeet")).encode(),
            str(tfw_path).encode(),
        )
        if not self._handle:
            err = self.lib.tf_pk_last_error()
            raise RuntimeError(f"tf_pk_create failed: {err.decode() if err else 'unknown'}")
        self.device_name = self.lib.tf_pk_device_name(self._handle).decode()
        init_parakeet_buffers(self, self.MAX_OUT)

    @native_call
    def transcribe_pcm(
        self, audio_f32: np.ndarray, time_ratio: float = 0.08
    ) -> tuple[list[Any], float, float]:
        from parakeet_mlx.alignment import AlignedToken  # type: ignore[import-not-found]
        from parakeet_mlx.tokenizer import decode as pk_decode  # type: ignore[import-not-found]

        n = parakeet_transcribe_call(self, audio_f32, self.dec_qmode, self.layers_per_commit, 0)
        self.effective_decoder_precision = self.lib.tf_pk_last_decoder_precision(self._handle).decode()
        if self.dec_quant == "fp16" and self.effective_decoder_precision != "fp16":
            raise RuntimeError("Parakeet decoder did not honor fp16")
        vocab, durs = self.vocabulary, self.durations
        tokens = [
            AlignedToken(
                int(self._otok[i]),
                start=int(self._ofrm[i]) * time_ratio,
                duration=durs[int(self._odur[i])] * time_ratio,
                confidence=float(self._oconf[i]),
                text=pk_decode([int(self._otok[i])], vocab),
            )
            for i in range(n)
        ]
        return tokens, self._ms_enc.value, self._ms_dec.value

    @native_close
    def close(self) -> None:
        if getattr(self, "_handle", None):
            self.lib.tf_pk_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


def _parakeet_active(activation: Activation) -> bool:
    return activation.active and _eligible(("parakeet", "parakeet-mlx"), "parakeet_mlx")


def _attach_transcriber(
    model: Any, handle: BareMetalParakeetHandle, status: dict[str, Any], activation: Activation
) -> None:
    """Keep the original MLX model, weights, streaming API and generation methods."""
    from parakeet_mlx.alignment import sentences_to_result, tokens_to_sentences
    from parakeet_mlx.parakeet import DecodingConfig

    original = model.transcribe
    weights = model.parameters()
    unchanged = pin_weights(weights)
    vocabulary, durations, ratio = tuple(model.vocabulary), tuple(model.durations), model.time_ratio
    processor = model.preprocessor_config
    settings = vars(processor).copy()
    generate, decode = getattr(model, "generate", None), getattr(model, "decode", None)
    sentence = DecodingConfig().sentence

    def transcribe_pcm(audio: np.ndarray) -> Any:
        tokens, _, _ = handle.transcribe_pcm(audio, time_ratio=ratio)
        status["effective_decoder_precision"] = handle.effective_decoder_precision
        return sentences_to_result(tokens_to_sentences(tokens, sentence))

    def transcribe(path: Any, *args: Any, **kwargs: Any) -> Any:
        if (
            not args
            and not kwargs
            and isinstance(path, (str, pathlib.Path))
            and model.preprocessor_config is processor
            and same_tree(settings, vars(processor))
            and processor.sample_rate == 16000
            and model.max_symbols == 10
            and model.time_ratio == ratio
            and tuple(model.vocabulary) == vocabulary
            and tuple(model.durations) == durations
            and getattr(model, "generate", None) == generate
            and getattr(model, "decode", None) == decode
            and same_tree(weights, model.parameters())
            and unchanged()
        ):
            audio = _load_audio_fast(pathlib.Path(path), processor.sample_rate)
            if _parakeet_active(activation) and processor.hop_length <= len(audio) <= 120 * processor.sample_rate:
                return run_accelerated(status, "parakeet transcribe", transcribe_pcm, audio)
        return delegate(status, original, "custom Parakeet call, model or audio length", path, *args, **kwargs)

    route = _route(original, transcribe, ("parakeet", "parakeet-mlx"), "parakeet_mlx", activation.child(status))
    object.__setattr__(model, "tinyfused", status)
    object.__setattr__(model, "transcribe", route)


def _transcribe_tdt_chunks(
    model: Any,
    audio_np: np.ndarray,
    sr: int,
    min_samples: int,
    chunk_duration: float,
    overlap_duration: float,
    chunk_callback: Optional[Callable[..., Any]],
    activation: Optional[Activation] = None,
) -> Optional[list[Any]]:
    return _shared_transcribe_tdt_chunks(
        model,
        audio_np,
        sr,
        min_samples,
        chunk_duration,
        overlap_duration,
        chunk_callback,
        is_active_fn=_parakeet_active,
        count_accelerated_fn=count_accelerated,
        activation=activation,
    )


def _build_tdt_model(
    orig_from_pretrained: Any,
    cfg: dict[str, Any],
    bm: BareMetalParakeetHandle,
    status: dict[str, Any],
    hf_id_or_path: str | pathlib.Path,
    orig_kwargs: dict[str, Any],
    activation: Activation,
) -> Any:
    return _shared_build_tdt_model(
        orig_from_pretrained,
        cfg,
        bm,
        status,
        hf_id_or_path,
        orig_kwargs,
        activation,
        is_active_fn=_parakeet_active,
        load_audio_fn=lambda p, sr: _load_audio_fast(p, sr),
        count_accelerated_fn=count_accelerated,
        note_delegation_fn=note_delegation,
    )


def _make_parakeet_from_pretrained(
    orig_from_pretrained: Any,
    *,
    activation: Activation,
    enc_quant: str,
    dec_quant: str,
    profile: str,
    lazy_mlx: bool,
) -> Any:
    def patched_from_pretrained(hf_id_or_path: str | pathlib.Path, **kwargs: Any) -> Any:
        if not _parakeet_active(activation) or kwargs.keys() - {"cache_dir"}:
            return orig_from_pretrained(hf_id_or_path, **kwargs)
        model = None if lazy_mlx else orig_from_pretrained(hf_id_or_path, **kwargs)
        if model is not None:
            from parakeet_mlx.parakeet import ParakeetTDT

            if type(model) is not ParakeetTDT:
                return model
        status: dict[str, Any] = {
            "accelerated": False,
            "path": "original",
            "backend": "bare-metal",
            "profile": profile,
            "enc_quant": enc_quant,
            "dec_quant": dec_quant,
            "lazy_mlx": lazy_mlx,
            "reason": None,
            "calls": {"accelerated": 0, "original": 0},
        }
        cfg, bm, fail_reason = try_init_parakeet_metal(
            BareMetalParakeetHandle,
            hf_id_or_path,
            kwargs.get("cache_dir"),
            enc_quant=enc_quant,
            dec_quant=dec_quant,
            profile=profile,
            lazy_mlx=lazy_mlx,
            resolve_dir_fn=_resolve_model_dir,
            config_compat_fn=_config_is_compatible,
        )
        if bm is None or cfg is None:
            result = model if model is not None else orig_from_pretrained(hf_id_or_path, **kwargs)
            status["reason"] = fail_reason
            object.__setattr__(result, "tinyfused", status)
            return result
        status.update(accelerated=True, path="tinyfused", device=bm.device_name)
        if model is not None:
            _attach_transcriber(model, bm, status, activation)
            return model
        return _build_tdt_model(orig_from_pretrained, cfg, bm, status, hf_id_or_path, kwargs, activation)

    return patched_from_pretrained


@legacy_install("parakeet")
def install(
    *,
    enc_quant: str = "fp16",
    dec_quant: str = "fp16",
    profile: str = "interactive",
    lazy_mlx: bool = False,
) -> bool | None:
    """Install one-line drop-in acceleration on parakeet_mlx.from_pretrained (fail-closed)."""
    parakeet_mlx = _prepare_module("parakeet_mlx")
    pm_utils = _prepare_module("parakeet_mlx.utils")
    if parakeet_mlx is None or pm_utils is None or not ordinary_owner(pm_utils) or not ordinary_owner(parakeet_mlx):
        return False
    if _PATCHES:
        return None
    activation = _ACTIVATION

    def factory(orig_from_pretrained: Any) -> Any:
        return _make_parakeet_from_pretrained(
            orig_from_pretrained,
            activation=activation,
            enc_quant=enc_quant,
            dec_quant=dec_quant,
            profile=profile,
            lazy_mlx=lazy_mlx,
        )

    planned = [InPlacePatch(pm_utils, "from_pretrained", factory, deferred=True)]
    if getattr(parakeet_mlx, "from_pretrained", None) is not getattr(
        pm_utils, "from_pretrained", None
    ) and InPlacePatch.supports(parakeet_mlx, "from_pretrained"):
        planned.append(InPlacePatch(parakeet_mlx, "from_pretrained", factory, deferred=True))
    with commit_install("parakeet") as allowed:
        if not allowed or activation is not _ACTIVATION:
            return False
        if not _PATCHES:
            publish_patches(_PATCHES, planned)
    return None


@engine_uninstall("parakeet")
def uninstall() -> None:
    """Restore parakeet_mlx.from_pretrained in place; idempotent."""
    global _ACTIVATION
    _ACTIVATION.invalidate()
    _ACTIVATION = Activation()
    restore_patches(_PATCHES)
