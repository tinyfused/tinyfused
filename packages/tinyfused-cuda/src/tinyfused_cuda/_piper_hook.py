# SPDX-License-Identifier: MIT
"""piper-tts ``PiperVoice`` drop-in shared by the Metal and CUDA piper engines.

This file is byte-identical in ``tinyfused_metal`` and ``tinyfused_cuda``. Each
backend package keeps its own isolated patch, activation and configuration state
here while delegating shared logic to :mod:`tinyfused_runtime._piper_hook_shared`.
"""

from __future__ import annotations

import pathlib
import sys
from typing import Any, Callable, Union

from tinyfused_runtime import _piper_hook_shared as _shared
from tinyfused_runtime._piper_hook_shared import (
    native_ready as _native_ready,
    settings as _settings,
    upstream as _upstream,
)

from ._dropin import (
    Activation,
    InPlacePatch,
    _eligible,
    _prepare_module,
    _route,
    _target_export,
    accelerator_failed,
    available_tested_upstream,
    commit_install,
    count_accelerated,
    count_original,
    lazy_stock,
    note_delegation,
    ordinary_owner,
    warn_load_fallback,
)
from .packers.piper import PACK_VERSION, pack_piper_weights
from .tfw import default_cache_dir, source_signature

_MOD = sys.modules[__name__]
_PATCH: InPlacePatch | None = None
_ACTIVATION = Activation()
_CONFIG: dict[str, Any] = {
    "profile": "interactive",
    "lpc": None,
    "lazy_ort": True,
    "cache_dir": None,
    "seed": None,
}
_BLOCKS = ("piper", "piper-tts")


def _cache_dir() -> pathlib.Path:
    return _shared.cache_dir(_MOD)


def tfw_cache_path(model_path: pathlib.Path) -> pathlib.Path:
    return _shared.tfw_cache_path(_MOD, model_path)


def _ort_model(path: pathlib.Path, alignments: bool) -> Union[str, bytes]:
    return _shared.ort_model(_MOD, path, alignments)


def _voice_class() -> tuple[Any, Any, Any]:
    PiperConfig, PiperVoice, _SynthesisConfig, default_config, espeak_dir = _upstream()

    class TinyfusedPiperVoice(PiperVoice):  # type: ignore[misc,valid-type]
        session: Any

        def _ensure_ort_session(self) -> Any:
            return _shared.ensure_ort_session(_MOD, self)

        def phoneme_ids_to_audio(
            self,
            phoneme_ids: list[int],
            syn_config: Any = None,
            include_alignments: bool = False,
        ) -> Any:
            if syn_config is None:
                syn_config = default_config
            speaker_id, length_scale, noise_scale, noise_w = _settings(self, syn_config)
            native = getattr(self, "_tf_bm", None)
            meta: dict[str, Any] = getattr(self, "tinyfused", {})
            alignments = not include_alignments or self._tf_include_alignments
            if native is not None and _native_ready(native, meta) and alignments:
                try:
                    audio, samples, timings = native.synthesize_ids(
                        phoneme_ids=phoneme_ids,
                        noise_scale=noise_scale,
                        length_scale=length_scale,
                        noise_w=noise_w,
                        speaker_id=speaker_id,
                        seed=int(meta.get("seed") or 0),
                        lpc=int(meta.get("lpc", 1)),
                        want_durations=include_alignments,
                    )
                except Exception as exc:
                    accelerator_failed(meta, exc, "piper phoneme_ids_to_audio")
                count_accelerated(meta)
                meta["last_timings"] = timings
                return (audio, samples) if include_alignments else audio
            return _shared.fallback_phoneme_ids_to_audio(
                _MOD,
                self,
                meta,
                native,
                super().phoneme_ids_to_audio,
                phoneme_ids,
                syn_config,
                include_alignments,
            )

        def close(self) -> None:
            _shared.close_voice(self)

    return TinyfusedPiperVoice, PiperConfig, espeak_dir


def _options(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _shared.options(_MOD, *args, **kwargs)


def _open(*args: Any, **kwargs: Any) -> Any:
    return _shared.open_native(_MOD, *args, **kwargs)


def load_voice(*args: Any, **kwargs: Any) -> Any:
    return _shared.load_voice(_MOD, *args, **kwargs)


def install(*args: Any, **kwargs: Any) -> bool | None:
    return _shared.install(_MOD, *args, **kwargs)


def _lazy_piper_load(*args: Any, **kwargs: Any) -> Any:
    return _shared.lazy_piper_load(_MOD, *args, **kwargs)


def _eager_piper_load(*args: Any, **kwargs: Any) -> Any:
    return _shared.eager_piper_load(_MOD, *args, **kwargs)


def _load_patch(
    load: Callable[..., Any], upstream: str, activation: Activation
) -> Callable[[Any], Any]:
    return _shared.load_patch(_MOD, load, upstream, activation)


def uninstall() -> None:
    _shared.uninstall(_MOD)
