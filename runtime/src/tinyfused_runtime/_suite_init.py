# SPDX-License-Identifier: MIT
"""Zero-dependency lazy package exports shared by ``tinyfused_cuda`` and ``tinyfused_metal``.

Must stay pure stdlib (no ``ctypes``, ``dataclasses``, ``numpy``, ``inspect`` or
``importlib.metadata``) so importing either suite passes cold-import guards.
"""

from __future__ import annotations

ENGINES: tuple[str, ...] = (
    "parakeet",
    "kokoro",
    "cohere2",
    "piper",
    "whisper",
    "moonshine",
    "sam",
    "birefnet",
    "florence2",
    "vit",
    "chronos2",
    "text_enc",
    "loudkit",
    "ts_forecaster",
    "idefics3_vlm",
    "surya_ocr",
    "qwen35_vlm",
    "nemotron_parse",
    "canary",
    "qwen3_asr",
    "clap",
    "pyannote_diar",
    "phonon_tts",
    "vieneu_tts",
    "zonos3",
    "voxcpm2",
    "kitten_tts",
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
    "turn_detect",
    "vitpose",
    "insightface",
    "wav2vec2",
    "t5bart",
    "asr_ext",
    "ts_fm",
    "cnn",
    "unet_sd",
    "llm_tts",
    "vocoder",
    "sam23",
    "detr_ext",
    "audio_ext",
    "swin_segformer",
    "trellis3d",
)

COMMON_EXPORTS: dict[str, str] = {
    "_install_after_import": "._suite",
    "CATEGORIES": "._dropin",
    "ENGINE_SPECS": "._suite",
    "EngineSpec": "._suite",
    "Hook": "._dropin",
    "available_engines": "._suite",
    "device_info": "._suite",
    "install": "._suite",
    "library_path": "._suite",
    "load_library": "._suite",
    "shader_path": "._suite",
    "status": "._suite",
    "uninstall": "._suite",
}

COMMON_PUBLIC: tuple[str, ...] = (
    "CATEGORIES",
    "ENGINES",
    "ENGINE_SPECS",
    "EngineSpec",
    "Hook",
    "__version__",
    "available_engines",
    "device_info",
    "install",
    "library_path",
    "load_library",
    "shader_path",
    "status",
    "uninstall",
)


def lazy_getattr(
    pkg_name: str,
    pkg_globals: dict[str, object],
    exports: dict[str, str],
    name: str,
) -> object:
    if name == "__version__":
        from ._models import distribution_version

        pkg_globals[name] = version = distribution_version(pkg_name.replace("_", "-"))
        return version
    module = exports.get(name)
    if module is None:
        raise AttributeError(f"module {pkg_name!r} has no attribute {name!r}")
    from importlib import import_module

    value: object = getattr(import_module(module, pkg_name), name)
    pkg_globals[name] = value
    return value
