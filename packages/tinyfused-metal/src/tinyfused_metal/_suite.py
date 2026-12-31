# SPDX-License-Identifier: MIT
"""Implementation module loaded lazily by :mod:`tinyfused_metal` (PEP 562)."""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tinyfused_runtime import Status, _native_hooks
from tinyfused_runtime import _suite_shared as _shared
from tinyfused_runtime._native_hooks import UPSTREAMS, activation

from tinyfused_metal._dropin import DropIns, Hook

if TYPE_CHECKING:
    import ctypes

_MOD = sys.modules[__name__]


@dataclass(frozen=True)
class EngineSpec:
    """Metadata describing one bare-Metal engine bundled in ``tinyfused-metal``."""

    name: str
    dylib_name: str
    c_prefix: str
    shaders: tuple[str, ...]
    description: str
    hook: Hook | None = None


_SHADERS: dict[str, tuple[str, ...]] = _shared.expand_shaders(
    default_prefix=(),
    default_suffix=".metal",
    empty=("surya_ocr", "kitten_tts", "turn_detect", "vitpose", "insightface"),
    grouped={
        ("tf_metal_common.metal",): ("parakeet", "cohere2", "vieneu_tts"),
        ("tf_metal_common.metal", "tf_metal_blocks.metal", "tf_metal_step.metal"): (
            "moonshine",
        ),
        ("tf_metal_common.metal", "tf_metal_conv1d.metal"): (
            "kokoro",
            "piper",
            "loudkit",
        ),
        (
            "tf_metal_common.metal",
            "tf_metal_attn.metal",
            "tf_metal_blocks.metal",
            "tf_metal_query.metal",
        ): (
            "vit",
            "text_enc",
        ),
        ("tf_metal_common.metal", "tf_metal_attn.metal", "tf_metal_blocks.metal"): (
            "idefics3_vlm",
        ),
        ("tf_metal_blocks.metal", "tf_metal_step.metal", "tf_metal_relu.metal"): (
            "chronos2",
        ),
        (
            "tf_metal_attn.metal",
            "tf_metal_blocks.metal",
            "tf_metal_query.metal",
            "tf_metal_step.metal",
            "tf_metal_relu.metal",
        ): ("ts_forecaster",),
        ("tf_metal_attn.metal",): ("wav2vec2",),
        (
            "tf_metal_attn.metal",
            "tf_metal_blocks.metal",
            "tf_metal_step.metal",
            "tf_metal_relu.metal",
        ): ("t5bart",),
        (
            "tf_metal_attn.metal",
            "tf_metal_blocks.metal",
            "tf_metal_step.metal",
            "tf_metal_causal_core.metal",
        ): (
            "asr_ext",
            "llm_tts",
        ),
        ("tf_metal_attn.metal", "tf_metal_causal_core.metal"): ("ts_fm",),
        ("tf_metal_cnn_core.metal", "tf_metal_blocks.metal"): ("cnn", "vocoder"),
        ("tf_metal_cnn_core.metal",): ("sam23",),
        ("tf_metal_attn.metal", "tf_metal_cnn_core.metal"): (
            "unet_sd",
            "detr_ext",
            "audio_ext",
            "trellis3d",
        ),
        ("tf_metal_cnn_core.metal", "tf_metal_attn.metal"): ("swin_segformer",),
    },
    raw={
        name: ("tf_metal_common.metal", f"tf_{name}.metal", "tf_transformer_dec.metal")
        for name in ("whisper", "florence2", "qwen35_vlm", "canary")
    },
)

_DESCRIPTIONS: dict[str, str] = {
    "parakeet": "Parakeet TDT 0.6B / Ultra ASR (Conformer + GPU TDT decoder)",
    "kokoro": "Kokoro-82M TTS (ALBERT + BiLSTM + ISTFTNet vocoder)",
    "cohere2": "Cohere Transcribe 2.0 Nano ASR",
    "piper": "Piper TTS (VITS + HiFi-GAN vocoder)",
    "whisper": "Whisper STT (base/small/medium/turbo/distil-large) + zero-sync beam decoder",
    "moonshine": "Moonshine STT (tiny/base RoPE encoder-decoder)",
    "vit": "Universal ViT + DPT (CLIP vision/text, SigLIP vision/text, ViT cls, DINOv2/DINOv3 2D RoPE + SwiGLU, Depth-Anything)",
    "text_enc": "Universal Text Encoder & Reranker (BERT/RoBERTa/DistilBERT/ELECTRA/ALBERT/NER, bge, mpnet, nomic, gte, arctic, ModernBERT, PLaMo-1B, EmbeddingGemma-2)",
    "turn_detect": "Voice end-of-turn detection (Wav2Vec2 v2, Whisper v3 and LiveKit text plans)",
    "wav2vec2": "Wav2Vec2 (base & large XLSR-53), HuBERT, and WavLM (O(T) gated relative position)",
    "cnn": "General NHWC Bare-Metal CNN graph engine (ResNet, EfficientNetV2, MobileNetV3, ConvNeXt, YOLO, PP-OCR)",
}

_HOOKS: dict[str, Hook | None] = {
    "parakeet": Hook(UPSTREAMS["parakeet"], ("parakeet", "parakeet-mlx")),
    "vit": Hook(UPSTREAMS["vit"], ("vit", "clip", "siglip", "dinov2", "depth-anything")),
    "text_enc": Hook(
        ("sentence_transformers", "transformers"),
        (
            "text_enc",
            "sentence-transformers",
            "embeddings",
            "distilbert",
            "electra",
            "albert",
            "bert",
            "mpnet",
            "roberta",
            "xlm-roberta",
        ),
    ),
    "loudkit": Hook(UPSTREAMS["loudkit"], ("loudkit",)),
    "surya_ocr": Hook.registered(
        "surya_ocr",
        unsupported=(
            activation("surya_ocr", "metal")[1]
            if hasattr(_native_hooks, "BACKEND_STOCK_ONLY")
            else "Surya recognition needs an updated runtime"
        ),
    ),
    "zonos3": Hook.registered("zonos3"),
    "rf_detr": Hook(
        UPSTREAMS["rf_detr"],
        ("rf_detr", "rfdetr"),
        unsupported=activation("rf_detr", "metal")[1],
    ),
    "acestep": Hook(UPSTREAMS["acestep"], ("acestep",)),
    "ts_fm": None,
    "cnn": Hook(UPSTREAMS["cnn"], ("cnn", "resnet", "convnext", "efficientnet", "timm")),
    "unet_sd": None,
}

ENGINE_SPECS: dict[str, EngineSpec] = _shared.build_engine_specs(
    EngineSpec,
    backend="metal",
    lib_field="dylib_name",
    lib_suffix="metal.dylib",
    hook_cls=Hook,
    shaders=_SHADERS,
    descriptions=_DESCRIPTIONS,
    hooks=_HOOKS,
)

ENGINES: tuple[str, ...] = tuple(ENGINE_SPECS.keys())

_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_PKG_DIR = Path(__file__).resolve().parent


def available_engines() -> tuple[str, ...]:
    """Return the canonical names of all registered bare-Metal engines."""
    return ENGINES


def _repo_native_dir() -> Path | None:
    return _shared.repo_native_dir(_PKG_DIR, "tf_metal_core")


def library_path(name: str) -> Path:
    """Resolve the compiled ``.dylib`` path for ``name``."""
    return _shared.library_path(
        _MOD,
        name,
        label="bare-Metal",
        env_var="TINYFUSED_METAL_LIB_DIR",
        lib_attr="dylib_name",
        backend="metal",
    )


def _env_shader_candidates(filename: str, engine: str | None) -> list[Path]:
    return _shared.env_shader_candidates("TF_METAL_SHADER_DIR", filename, engine)


def _native_shader_candidates(
    native: Path, filename: str, engine: str | None
) -> list[Path]:
    return _shared.native_shader_candidates(
        native, "metal", "tf_metal_core", ENGINES, filename, engine
    )


def shader_path(filename: str, engine: str | None = None) -> Path:
    """Resolve a bundled ``.metal`` shader file in either an installed wheel or dev checkout."""
    owner = filename.removeprefix("tf_").removesuffix(".metal")
    allow_pkg = engine in (None, owner) or owner not in ENGINES
    return _shared.resolve_shader_path(
        _MOD, filename, engine, label="Metal", allow_pkg_shader=allow_pkg
    )


_WATCHER_REGISTERED = False


def load_library(name: str, lib_path: Path | None = None) -> ctypes.CDLL:
    """Load and cache the ``ctypes.CDLL`` handle for bare-Metal engine ``name``."""
    import ctypes

    if lib_path is None and name in _LIB_CACHE:
        return _LIB_CACHE[name]
    resolved = Path(lib_path) if lib_path is not None else library_path(name)
    if lib_path is None and resolved.parent == _PKG_DIR / "_libs":
        from tinyfused_metal._provenance import warn_if_stale

        warn_if_stale(resolved, _repo_native_dir(), "metal", name)
    lib = ctypes.CDLL(str(resolved))
    set_archive_dir = getattr(lib, "tf_metal_core_set_archive_dir", None)
    if set_archive_dir is not None:
        from tinyfused_metal.tfw import default_cache_dir

        set_archive_dir.argtypes = [ctypes.c_char_p]
        set_archive_dir.restype = None
        set_archive_dir(str(default_cache_dir("metal_cache").resolve()).encode())
    _register_watcher(resolved)
    if lib_path is None:
        _LIB_CACHE[name] = lib
    return lib


def _register_watcher(resolved: Path) -> None:
    """Let the library tell in microseconds whether a model is still the one it packed."""
    global _WATCHER_REGISTERED
    if _WATCHER_REGISTERED:
        return
    from tinyfused_runtime._model_watch import register_library

    with contextlib.suppress(OSError, AttributeError):
        _WATCHER_REGISTERED = register_library(str(resolved), "tf_metal_core")


def bf12_stats(query: Any, handle: Any) -> dict[str, int]:
    """Packed and offered decoder matrices, and FP16 escapes, of the BF12 pool behind ``fp16``."""
    import ctypes

    out = (ctypes.c_int * 3)()
    query.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    if query(handle, out) != 0:
        raise RuntimeError("The engine has no BF12 pool")
    return dict(zip(("packed", "total", "escapes"), out))


def device_info() -> dict[str, Any]:
    """Probe the local Apple Silicon Metal device via the shared native core ABI."""
    info: dict[str, Any] = {
        "version": _shared.distribution_version("tinyfused-metal"),
        "available_engines": list(ENGINES),
        "device_name": "",
        "has_bf16": False,
        "has_metal4": False,
        "metal_ok": False,
    }
    return _shared.probe_device_info(
        _MOD,
        info,
        "tf_metal_core",
        {
            "has_bf16": ("has_bf16", bool),
            "has_metal4": ("has_metal4", bool),
            "metal_ok": ("probe_metal", bool),
        },
    )


_DROPINS = DropIns(
    "tinyfused_metal",
    {name: spec.hook for name, spec in ENGINE_SPECS.items() if spec.hook is not None},
    ENGINES,
)


def install(
    targets: str | Sequence[str] | None = None, **options: Any
) -> dict[str, str]:
    """Install the drop-in bare-Metal hooks, failing closed per target."""
    return _DROPINS.install(targets, options)


_CACHED_DEVICE_NAME: str | None = None


def _cached_device_name() -> str | None:
    """Return the Metal device name if a native library is already loaded (O5 lazy)."""
    return _shared.cached_device_name(_MOD, "tf_metal_core_device_name")


def status() -> dict[str, Status]:
    """Return live status snapshots for currently installed Metal hooks."""
    return _shared.suite_status(
        _DROPINS, "tinyfused-metal", _cached_device_name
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
