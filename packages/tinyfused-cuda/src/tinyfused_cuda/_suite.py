# SPDX-License-Identifier: MIT
"""Implementation module loaded lazily by :mod:`tinyfused_cuda` (PEP 562)."""

from __future__ import annotations

import contextlib
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tinyfused_runtime import Status
from tinyfused_runtime import _suite_shared as _shared

from tinyfused_cuda._dropin import DropIns, Hook

if TYPE_CHECKING:
    import ctypes

_MOD = sys.modules[__name__]


@dataclass(frozen=True)
class EngineSpec:
    """Metadata describing one Bare-CUDA engine bundled in ``tinyfused-cuda``."""

    name: str
    lib_name: str
    c_prefix: str
    shaders: tuple[str, ...]
    description: str
    hook: Hook | None = None


_SHADERS: dict[str, tuple[str, ...]] = _shared.expand_shaders(
    default_prefix=("tf_cuda_common.cuh",),
    default_suffix="_cuda.cuh",
    empty=("surya_ocr", "kitten_tts", "turn_detect", "vitpose", "insightface"),
    grouped={
        ("tf_cuda_common.cuh", "tf_cuda_conv1d.cuh"): ("kokoro", "piper", "loudkit"),
        ("tf_cuda_common.cuh", "tf_causal_lm_core.cuh"): ("ts_fm", "llm_tts"),
        ("tf_cuda_common.cuh", "tf_cnn_core.cuh"): (
            "cnn",
            "unet_sd",
            "vocoder",
            "sam23",
            "detr_ext",
            "audio_ext",
            "swin_segformer",
            "trellis3d",
        ),
    },
    raw={
        "whisper": (
            "tf_cuda_common.cuh",
            "tf_whisper_cuda.cuh",
            "tf_whisper_dec_cuda.cuh",
        ),
        "florence2": (
            "tf_cuda_common.cuh",
            "tf_florence2_cuda.cuh",
            "tf_transformer_dec_cuda.cuh",
        ),
        "canary": (
            "tf_cuda_common.cuh",
            "tf_canary_cuda.cuh",
            "tf_transformer_dec_cuda.cuh",
        ),
        "voxcpm2": (
            "tf_cuda_common.cuh",
            "tf_voxcpm2_cuda.cuh",
            "tf_voxcpm2_audio_cuda.cuh",
        ),
        **{
            name: (f"tf_{name}.cu",)
            for name in (
                "silero_vad",
                "deepfilternet3",
                "htdemucs",
                "rf_detr",
                "super_res",
                "gliner",
                "seq2seq_mt",
                "tabicl",
                "vggt",
                "acestep",
            )
        },
    },
)

ENGINE_SPECS: dict[str, EngineSpec] = _shared.build_engine_specs(
    EngineSpec,
    backend="cuda",
    lib_field="lib_name",
    lib_suffix="cuda.so",
    hook_cls=Hook,
    shaders=_SHADERS,
)

ENGINES: tuple[str, ...] = tuple(ENGINE_SPECS.keys())

# Least CUDA compute capability (major * 10 + minor) for engines whose kernels
# use instructions that older architectures do not implement (e.g. BF16/MMA).
_LEAST_CAPABILITY: dict[str, int] = {
    "acestep": 70,
    "canary": 75,
    "phonon_tts": 75,
    "pyannote_diar": 75,
    "text_enc": 75,
    "vieneu_tts": 75,
    "chronos2": 75,
    "chronos_bolt": 75,
    "clap": 75,
    "depth_anything": 75,
    "florence2": 75,
    "idefics3_vlm": 75,
    "nemotron_parse": 80,
    "qwen35_vlm": 80,
    "qwen3_asr": 80,
    "vggt": 80,
    "voxcpm2": 80,
}

_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_PKG_DIR = Path(__file__).resolve().parent


def available_engines() -> tuple[str, ...]:
    """Return the canonical names of all registered Bare-CUDA engines."""
    return ENGINES


def _repo_native_dir() -> Path | None:
    return _shared.repo_native_dir(_PKG_DIR, "tf_cuda_core")


def library_path(name: str) -> Path:
    """Resolve the compiled ``.so`` path for ``name``."""
    return _shared.library_path(
        _MOD,
        name,
        label="Bare-CUDA",
        env_var="TINYFUSED_CUDA_LIB_DIR",
        lib_attr="lib_name",
        backend="cuda",
    )


def _env_shader_candidates(filename: str, engine: str | None) -> list[Path]:
    return _shared.env_shader_candidates("TF_CUDA_SHADER_DIR", filename, engine)


def _native_shader_candidates(
    native: Path, filename: str, engine: str | None
) -> list[Path]:
    return _shared.native_shader_candidates(
        native, "cuda", "tf_cuda_core", ENGINES, filename, engine
    )


def _shader_owner(filename: str) -> str | None:
    """Return the engine that a file such as ``tf_whisper_dec_cuda.cuh`` belongs to."""
    stem = filename.removeprefix("tf_").partition(".")[0]
    if stem.endswith("_core"):
        return None
    owners = [name for name in ENGINES if f"{stem}_".startswith(f"{name}_")]
    return max(owners, key=len, default=None)


def shader_path(filename: str, engine: str | None = None) -> Path:
    """Resolve a bundled ``.cuh`` shader file in either an installed wheel or dev checkout."""
    allow_pkg = engine is None or _shader_owner(filename) in (None, engine)
    return _shared.resolve_shader_path(
        _MOD, filename, engine, label="CUDA", allow_pkg_shader=allow_pkg
    )


def _load_torch_cuda_first() -> None:
    """Import an installed torch before the first engine library loads."""
    import importlib.util

    if "torch" in sys.modules or not sys.platform.startswith("linux"):
        return
    if importlib.util.find_spec("torch") is not None:
        import torch  # type: ignore[import-not-found]  # noqa: F401


def cdll(path: str | os.PathLike[str]) -> ctypes.CDLL:
    """Load one engine library with ``ctypes.CDLL``, after an installed torch."""
    import ctypes

    _load_torch_cuda_first()
    return ctypes.CDLL(os.fspath(path))


_PYWATCH_REGISTERED = False


def _fingerprint_calls(pylib: Any) -> tuple[Any, ...]:
    """Return create, check, free, start and finish of the weight hash, or None for what a library lacks."""
    import ctypes

    u64 = ctypes.c_ulonglong
    names = ("create", "check", "free", "start", "finish")
    create, check, free, start, finish = (
        getattr(pylib, f"tf_cuda_core_fp_{name}", None) for name in names
    )
    if create is None or check is None or free is None:
        return (None,) * 5
    create.argtypes = [ctypes.POINTER(u64), ctypes.POINTER(u64), ctypes.c_int, u64]
    create.restype = u64
    check.argtypes, check.restype = [u64, u64], ctypes.c_int
    free.argtypes, free.restype = [u64], None

    def fp_create(ptrs: list[int], nbytes: list[int], stream: int) -> int:
        n = len(ptrs)
        return int(create((u64 * n)(*ptrs), (u64 * n)(*nbytes), n, stream))

    if start is None or finish is None:
        return fp_create, check, free, None, None
    start.argtypes, start.restype = [u64, u64], u64
    finish.argtypes, finish.restype = [u64, u64], ctypes.c_int
    return fp_create, check, free, start, finish


def _try_register_pywatch(resolved: Path) -> None:
    """Register the watcher of the library once per process."""
    global _PYWATCH_REGISTERED
    if _PYWATCH_REGISTERED:
        return
    from tinyfused_runtime._model_watch import register_library

    with contextlib.suppress(OSError, AttributeError):
        _PYWATCH_REGISTERED = register_library(
            str(resolved), "tf_cuda_core", _fingerprint_calls
        )


def load_library(name: str, lib_path: Path | None = None) -> ctypes.CDLL:
    """Load and cache the ``ctypes.CDLL`` handle for Bare-CUDA engine ``name``."""
    if lib_path is None and name in _LIB_CACHE:
        return _LIB_CACHE[name]
    resolved = Path(lib_path) if lib_path is not None else library_path(name)
    if lib_path is None and resolved.parent == _PKG_DIR / "_libs":
        from tinyfused_cuda._provenance import warn_if_stale

        warn_if_stale(resolved, _repo_native_dir(), "cuda", name)
    lib = cdll(resolved)
    _try_register_pywatch(resolved)
    if lib_path is None:
        _LIB_CACHE[name] = lib
    return lib


def require_capability(name: str) -> None:
    """Refuse an engine or model family that no visible GPU can run."""
    least = _LEAST_CAPABILITY.get(name)
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    if least is None or cuda is None or not cuda.is_available():
        return
    (major, minor), card = max(
        (cuda.get_device_capability(i), cuda.get_device_name(i))
        for i in range(cuda.device_count())
    )
    if major * 10 + minor < least:
        raise RuntimeError(
            f"needs a GPU with compute capability {least // 10}.{least % 10} or later, "
            f"{card} has {major}.{minor}"
        )


def device_info() -> dict[str, Any]:
    """Probe the local NVIDIA CUDA GPU via the shared native core ABI."""
    info: dict[str, Any] = {
        "version": _shared.distribution_version("tinyfused-cuda"),
        "available_engines": list(ENGINES),
        "device_name": "",
        "sm_version": 0,
        "has_bf16": False,
        "cuda_ok": False,
        "autotune_enabled": False,
    }
    return _shared.probe_device_info(
        _MOD,
        info,
        "tf_cuda_core",
        {
            "sm_version": ("sm_version", int),
            "has_bf16": ("has_bf16", bool),
            "cuda_ok": ("probe_cuda", bool),
            "autotune_enabled": ("get_autotune", bool),
        },
    )


_DROPINS = DropIns(
    "tinyfused_cuda",
    {name: spec.hook for name, spec in ENGINE_SPECS.items() if spec.hook is not None},
    ENGINES,
)


def install(
    targets: str | Sequence[str] | None = None, **options: Any
) -> dict[str, str]:
    """Install the drop-in Bare-CUDA hooks, failing closed per target."""
    return _DROPINS.install(targets, options)


_CACHED_DEVICE_NAME: str | None = None


def _cached_device_name() -> str | None:
    """Return the CUDA device name if a native library is already loaded (O5 lazy)."""
    return _shared.cached_device_name(_MOD, "tf_cuda_core_device_name")


def status() -> dict[str, Status]:
    """Return live status snapshots for currently installed CUDA hooks."""
    return _shared.suite_status(
        _DROPINS, "tinyfused-cuda", _cached_device_name
    )


def uninstall(targets: str | Sequence[str] | None = None) -> dict[str, str]:
    """Revert the hooks :func:`install` applied; idempotent, never needs the originals."""
    return _DROPINS.uninstall(targets)


def _install_after_import(
    upstream: str,
    targets: Sequence[str],
    generation: int,
    export: tuple[str, str] | None = None,
) -> bool:
    return _DROPINS.install_after_import(upstream, targets, generation, export)
