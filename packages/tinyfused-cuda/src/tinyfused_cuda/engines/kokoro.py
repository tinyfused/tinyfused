# SPDX-License-Identifier: MIT
"""Bare-CUDA accelerator and fail-closed drop-in for Kokoro-82M (`kokoro`)."""

from __future__ import annotations

import ctypes
import hashlib
import pathlib
from typing import Any, Optional

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime import _kokoro
from tinyfused_runtime._cuda_kernel import capable_card
from tinyfused_runtime._verify import FirstCalls
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods, decode_last_error
from tinyfused_runtime.engines.kokoro import (
    MAX_AUDIO_SAMPLES,
    bind_kokoro_lib,
    finish_kokoro_init,
    init_kokoro_meta,
    kokoro_marked,
    load_kokoro_voice,
)

from tinyfused_cuda import _dropin, load_library, shader_path
from tinyfused_cuda._dropin import engine_uninstall, legacy_install
from tinyfused_cuda._native import NativeCalls, native_call
from tinyfused_cuda.packers.kokoro import load_voice_pt_numpy, pack_kokoro_weights
from tinyfused_cuda.tfw import default_cache_dir, validate_tfw

from ._kokoro_rng import Draw, Excitation, draw_cuda

_LIB: ctypes.CDLL | None = None


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = bind_kokoro_lib(load_library("kokoro"), cuda=True, draw_type=Draw)
    return _LIB


def _sdk_compatible(torch: Any, tf32: bool) -> bool:
    return (
        torch.backends.cudnn.enabled
        and not torch.backends.cudnn.benchmark
        and not torch.backends.cudnn.deterministic
        and not torch.are_deterministic_algorithms_enabled()
        and torch.backends.cudnn.allow_tf32 == tf32
        and not torch.backends.cuda.matmul.allow_tf32
        and torch.get_default_dtype() == torch.float32
        and not torch.is_autocast_enabled()
    )


# The registered comparison has passed on these cards, with cuDNN 9.1.0 or 9.10.2.
_COMPARED = "NVIDIA GeForce RTX 3090", "NVIDIA A10G"
# The limits of that comparison, for the first calls on any other card.
_LIMITS = {"min_cosine": 0.9999, "max_rel_err": 0.01}


def _cudnn_name(version: int | None) -> str:
    if version is None:
        return "without cuDNN"
    major = 10000 if version >= 10000 else 1000
    return f"with cuDNN {version // major}.{version // 100 % (major // 100)}.{version % 100}"


def _require_pitch_plans(torch: Any) -> None:
    """Raise unless the GPU can run the kernels and PyTorch has loaded cuDNN 9."""
    cudnn = torch.backends.cudnn.version()
    if not capable_card("kokoro", torch.cuda, 0, *_COMPARED, least=(7, 5)):
        raise RuntimeError(
            "Kokoro on CUDA needs compute capability 7.5 or later, so the original Kokoro runs"
        )
    if cudnn is None or cudnn // 10000 != 9:
        raise RuntimeError(
            f"Kokoro on CUDA needs PyTorch with cuDNN 9; this one is {_cudnn_name(cudnn)}, "
            "so the original Kokoro runs"
        )


def _first_calls(torch: Any) -> FirstCalls | None:
    """Return None on a card and a cuDNN version that have passed the comparison."""
    card, cudnn = torch.cuda.get_device_name(0), torch.backends.cudnn.version()
    return None if card in _COMPARED and cudnn in (90100, 91002) else FirstCalls(_LIMITS)


@attach_methods({}, destroy_fn="tf_kk_destroy", lib_attr="lib", context_manager=False)
class BareCudaKokoroHandle(NativeCalls):
    """Standalone CUDA synthesis or KModel inference with SDK excitation."""

    MAX_AUDIO_SAMPLES = MAX_AUDIO_SAMPLES

    def __init__(
        self,
        model_dir: str | pathlib.Path,
        tfw_path: Optional[str | pathlib.Path] = None,
        *,
        sdk: bool = False,
    ):
        self._sdk = sdk
        self._tf32 = False
        self.first_calls: FirstCalls | None = None
        if sdk:
            torch = _dropin.torch_module()
            _require_pitch_plans(torch)
            self.first_calls = _first_calls(torch)
            self._tf32 = bool(torch.backends.cudnn.allow_tf32)
        self.lib = _load_lib()
        if sdk and not (
            hasattr(self.lib, "tf_kk_create_sdk")
            and hasattr(self.lib, "tf_kk_synthesize_sdk_cuda")
        ):
            raise RuntimeError("installed Kokoro library lacks SDK excitation support")
        self.model_dir = pathlib.Path(model_dir)
        if tfw_path is None:
            key = hashlib.sha256(str(self.model_dir.resolve()).encode()).hexdigest()[:12]
            variant = "sdk" if sdk else "standalone"
            tfw_path = default_cache_dir("kokoro") / f"kokoro_{key}_{variant}_v3.tfw"
        else:
            tfw_path = pathlib.Path(tfw_path)
        pack_kokoro_weights(self.model_dir, tfw_path, sdk=sdk)
        init_kokoro_meta(self, tfw_path)

        validate_tfw(tfw_path)
        create = self.lib.tf_kk_create
        if sdk:
            create = (
                self.lib.tf_kk_create_sdk_tf32
                if self._tf32
                else self.lib.tf_kk_create_sdk
            )
        self._handle = create(
            str(shader_path("tf_cuda_common.cuh", "kokoro")).encode(),
            str(shader_path("tf_cuda_conv1d.cuh", "kokoro")).encode(),
            str(shader_path("tf_kokoro_cuda.cuh", "kokoro")).encode(),
            str(tfw_path).encode(),
        )
        finish_kokoro_init(self)
        self.cubin_path = self.lib.tf_kk_cubin_path(self._handle).decode()

    def supports_inputs(self, style: Any, ids: Any, speed: Any) -> bool:
        torch = _dropin.torch_module()
        return (
            type(speed) in (float, int)
            and 0.1 <= speed <= 10
            and getattr(style, "dtype", None) == torch.float32
            and getattr(style, "shape", None) == (1, 256)
            and (ids is None or getattr(ids, "dtype", None) == torch.int64)
        )

    def _marked(self, phonemes: str) -> list[int]:
        return kokoro_marked(self.vocab, phonemes)

    def supports_phonemes(self, phonemes: Any) -> bool:
        return isinstance(phonemes, str) and (
            len(phonemes) + 2 <= self.context_length
            or len(self._marked(phonemes)) <= self.context_length
        )

    def supports_precision(self, model: Any) -> bool:
        if not self._sdk:
            return True
        torch = _dropin.torch_module()
        device = model.device
        return _sdk_compatible(torch, self._tf32) and all(
            parameter.dtype == torch.float32 and parameter.device == device
            for parameter in model.parameters()
        )

    @native_call
    def synthesize_ids(
        self,
        input_ids: list[int] | np.ndarray,
        ref_s: np.ndarray,
        speed: float = 1.0,
        seed: Optional[int] = None,
        ext_noise: Optional[np.ndarray] = None,
        ext_rand_ini: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        given = np.asarray(input_ids).reshape(-1)
        if not 0 < len(given) <= len(self._out_dur):
            raise ValueError(
                f"expected 1 to {len(self._out_dur)} tokens, not {len(given)}"
            )
        with np.errstate(invalid="ignore"):
            ids = np.ascontiguousarray(given.astype(np.int32))
        if not np.array_equal(ids, given):
            raise ValueError("a token is not a whole number of 32 bits")
        rs = np.ascontiguousarray(ref_s, dtype=np.float32).reshape(256)
        inputs = (
            self._handle,
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            len(ids),
            rs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            float(speed),
        )
        outputs = (
            self._out_audio.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.MAX_AUDIO_SAMPLES,
            self._out_dur.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            ctypes.byref(self._ms_front),
            ctypes.byref(self._ms_gen),
        )
        if self._sdk:
            source = Excitation(draw_cuda, self.MAX_AUDIO_SAMPLES)
            n = self.lib.tf_kk_synthesize_sdk_cuda(*inputs, source.callback(), *outputs)
            source.check(n)
        else:
            n = self._standalone(inputs, outputs, seed, ext_noise, ext_rand_ini)
        if n < 0:
            err = decode_last_error(self.lib, "tf_kk_last_error", "unknown")
            raise RuntimeError(f"tf_kk_synthesize failed ({n}): {err}")
        audio = self._out_audio[:n].copy()
        pred_dur = self._out_dur[: len(ids)].astype(np.int64, copy=True)
        return audio, pred_dur, float(self._ms_front.value), float(self._ms_gen.value)

    def _standalone(
        self,
        inputs: tuple[Any, ...],
        outputs: tuple[Any, ...],
        seed: int | None,
        ext_noise: np.ndarray | None,
        ext_rand_ini: np.ndarray | None,
    ) -> int:
        if seed is None:
            self._seed_counter = (self._seed_counter + 1) & 0xFFFFFFFF
            seed = self._seed_counter
        en = (
            None
            if ext_noise is None
            else np.ascontiguousarray(ext_noise, dtype=np.float32).reshape(-1)
        )
        ri = (
            None
            if ext_rand_ini is None
            else np.ascontiguousarray(ext_rand_ini, dtype=np.float32).reshape(9)
        )
        return int(
            self.lib.tf_kk_synthesize_ex(
                *inputs,
                int(seed),
                None if en is None else en.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                0 if en is None else int(en.size),
                None if ri is None else ri.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                *outputs,
            )
        )

    def synthesize_phonemes(
        self,
        phonemes: str,
        ref_s: np.ndarray,
        speed: float = 1.0,
        seed: Optional[int] = None,
        ext_noise: Optional[np.ndarray] = None,
        ext_rand_ini: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        ids = self._marked(phonemes)
        if len(ids) > self.context_length:
            raise ValueError(
                f"Phoneme sequence too long: {len(ids)} > {self.context_length}"
            )
        return self.synthesize_ids(
            ids,
            ref_s,
            speed=speed,
            seed=seed,
            ext_noise=ext_noise,
            ext_rand_ini=ext_rand_ini,
        )


def _open_model(
    repo_id: str | None, config: dict[str, Any] | str | None, model: str | None
) -> BareCudaKokoroHandle:
    return _kokoro.open_native(
        lambda directory: BareCudaKokoroHandle(directory, sdk=True),
        repo_id,
        config,
        model,
    )


_kokoro_hook = _kokoro.KokoroHook(_dropin, required_device="cuda:0")


@legacy_install("kokoro")
def install(*, profile: str = "interactive", lazy_torch: bool = True) -> bool | None:
    """Accelerate instance inference while retaining the upstream KModel weights."""
    return _kokoro_hook.install(_open_model, backend="bare-cuda", profile=profile)


@engine_uninstall("kokoro")
def uninstall() -> None:
    """Revoke live inference routes and restore the stock KModel initializer."""
    _kokoro_hook.uninstall()


class BareCudaKokoroTTS:
    """Standalone CUDA synthesis without a PyTorch dependency."""

    def __init__(
        self,
        model_dir: str | pathlib.Path,
        tfw_path: Optional[str | pathlib.Path] = None,
    ):
        self.model_dir = pathlib.Path(model_dir)
        self.handle = BareCudaKokoroHandle(self.model_dir, tfw_path=tfw_path)
        self.voices: dict[str, np.ndarray] = {}

    def load_voice(self, voice: str) -> np.ndarray:
        return load_kokoro_voice(self.voices, self.model_dir, voice, load_voice_pt_numpy)

    def synthesize_phonemes(
        self,
        phonemes: str,
        voice: str = "af_heart",
        speed: float = 1.0,
        seed: Optional[int] = None,
        ext_noise: Optional[np.ndarray] = None,
        ext_rand_ini: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        pack = self.load_voice(voice)
        audio, dur, _, _ = self.handle.synthesize_phonemes(
            phonemes,
            pack[len(phonemes) - 1],
            speed=speed,
            seed=seed,
            ext_noise=ext_noise,
            ext_rand_ini=ext_rand_ini,
        )
        return audio, dur

    def close(self) -> None:
        self.handle.close()
