# SPDX-License-Identifier: MIT
"""Shared suite catalog and library/shader/device helpers for CUDA and Metal."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from tinyfused_runtime import Status, distribution_version
from tinyfused_runtime._native_hooks import UPSTREAMS, upstreams_for
from tinyfused_runtime._protocols import SuiteModule

REGISTERED = "registered"

# Canonical 53-engine order shared by tinyfused-cuda and tinyfused-metal:
# (name, c_prefix, default_description, default_hook_spec)
# default_hook_spec is:
#   - None: standalone engine (no hook by default)
#   - REGISTERED: Hook.registered(name)
#   - (use_upstreams_for, block_ids): Hook(upstreams_for(name, backend) if True else UPSTREAMS[name], block_ids)
COMMON_ENGINES: tuple[
    tuple[str, str, str, str | tuple[bool, tuple[str, ...]] | None], ...
] = (
    (
        "parakeet",
        "tf_pk",
        "Parakeet TDT 0.6B v3 & Ultra ASR (FastConformer + O(T) RelPos FA2 + GPU TDT decoder)",
        (True, ("parakeet",)),
    ),
    (
        "kokoro",
        "tf_kk",
        "Kokoro-82M TTS (ALBERT + 32-SM SMEM-pinned BiLSTM + ISTFTNet vocoder)",
        (False, ("kokoro",)),
    ),
    (
        "cohere2",
        "tf_c2",
        "Cohere Transcribe 2.0 Nano ASR (24L RoPE+QKNorm Conformer + 4L GQA decoder)",
        (False, ("cohere2",)),
    ),
    (
        "piper",
        "tf_pp",
        "Piper TTS (VITS + WaveNet normalizing flow + Zero-Im2col HiFi-GAN vocoder)",
        (False, ("piper", "piper-tts")),
    ),
    (
        "whisper",
        "tf_wh",
        "Whisper STT (tiny/base/small/medium/turbo/distil-large-v3) + zero-sync beam decoder",
        (False, ("whisper", "openai-whisper", "faster-whisper")),
    ),
    (
        "moonshine",
        "tf_ms",
        "Moonshine STT (tiny/base raw-waveform RoPE encoder-decoder)",
        (False, ("moonshine",)),
    ),
    (
        "sam",
        "tf_sam",
        "Segment Anything (SAM ViT-B image encoder + mask decoder)",
        (False, ("sam", "segment-anything")),
    ),
    (
        "birefnet",
        "tf_bf",
        "BiRefNet-general background removal (Swin-L + DCNv2 + ASPP)",
        (False, ("birefnet", "rembg")),
    ),
    (
        "florence2",
        "tf_fl",
        "Florence-2-base-ft VLM (DaViT + BART multimodal encoder-decoder)",
        (False, ("florence2", "florence-2")),
    ),
    (
        "vit",
        "tf_vit",
        "Universal ViT + DPT (CLIP/SigLIP vision+text, ViT-cls, DINOv2, DINOv3, Depth-Anything-V2)",
        (True, ("vit", "clip", "open_clip", "siglip", "dinov2", "dinov3", "depth-anything")),
    ),
    (
        "chronos2",
        "tf_chronos2",
        "Chronos-2 time-series foundation model (119M, univariate/multivariate/covariates)",
        (False, ("chronos2", "chronos")),
    ),
    (
        "text_enc",
        "tf_te",
        "Universal Text Encoder & Reranker (bge, mpnet, nomic, gte, arctic, DistilBERT, ELECTRA, ALBERT, BERT, ModernBERT, PLaMo-1B, EmbeddingGemma-2)",
        (True, ("text_enc", "sentence-transformers", "embeddings", "distilbert", "electra", "albert", "bert")),
    ),
    (
        "loudkit",
        "tf_lk",
        "LoudKit & Chatterbox 24 kHz TTS (T3 Llama/MTP + S3Gen Flow + HiFT vocoder)",
        (True, ("loudkit",)),
    ),
    (
        "ts_forecaster",
        "tf_tsf",
        "Time-Series Forecaster (Chronos-Bolt-Small & Granite PatchTST)",
        (False, ("ts_forecaster", "chronos-bolt", "patchtst")),
    ),
    (
        "idefics3_vlm",
        "tf_idefics3_vlm",
        "Idefics3 Document VLM (granite-docling-258M: SigLIP-B + 4x4 shuffle + 30L Llama GQA)",
        (False, ("idefics3_vlm", "idefics3", "granite-docling")),
    ),
    (
        "surya_ocr",
        "tf_surya_ocr",
        "Surya OCR SegFormer text-line detection heatmaps and rec2 line recognition",
        REGISTERED,
    ),
    (
        "qwen35_vlm",
        "tf_q35",
        "Qwen3.5 Hybrid OCR VLM (OvisOCR3, MiniCPM-OCR-1.0, surya-ocr-2.5)",
        REGISTERED,
    ),
    (
        "nemotron_parse",
        "tf_np",
        "Nemotron-Parse-2.0 Document VLM (32L C-RADIO-H Dh=80 + 10L mBART NoPE)",
        REGISTERED,
    ),
    (
        "canary",
        "tf_cn",
        "NVIDIA Canary-1B 25-language ASR & speech translation (32L FastConformer + 8L Dec)",
        REGISTERED,
    ),
    (
        "qwen3_asr",
        "tf_qwen3_asr",
        "Qwen3-ASR (0.6B & 1.7B windowed audio encoder + Qwen3 GQA QK-Norm LM)",
        REGISTERED,
    ),
    (
        "clap",
        "tf_clap",
        "LAION CLAP HTSAT-Fused audio-text contrastive encoder (Swin-T + RoBERTa-base)",
        (True, ("clap",)),
    ),
    (
        "pyannote_diar",
        "tf_pd",
        "Pyannote Speaker Diarization (PyanNet SincNet+BiLSTM + WeSpeaker ResNet34 + AHC)",
        (False, ("pyannote_diar", "pyannote")),
    ),
    (
        "phonon_tts",
        "tf_phonon",
        "Gradium Phonon-31M-EN streaming 24 kHz TTS (6L FlowLM + 1-step LSD + Mimi SEANet)",
        REGISTERED,
    ),
    (
        "vieneu_tts",
        "tf_vieneu_tts",
        "VieNeu Turbo 48 kHz pure-Transformer TTS + MOSS-Audio-Tokenizer-Nano",
        REGISTERED,
    ),
    (
        "zonos3",
        "tf_zonos3",
        "ZONOS3-Mini 43-language 44.1 kHz TTS (GDN + Full AttnRes + 64E Latent-MoE + ZAC)",
        None,
    ),
    (
        "voxcpm2",
        "tf_voxcpm2",
        "VoxCPM2 30-language 48 kHz continuous diffusion-AR TTS + AudioVAE",
        REGISTERED,
    ),
    (
        "kitten_tts",
        "tf_kitten_tts",
        "KittenTTS Apache-2.0 compact 24 kHz TTS (mini / nano / pico)",
        REGISTERED,
    ),
    (
        "silero_vad",
        "tf_silero_vad",
        "Silero VAD v5 streaming & batched 16/8 kHz voice activity detection (MIT)",
        (False, ("silero_vad", "silero-vad")),
    ),
    (
        "deepfilternet3",
        "tf_deepfilternet3",
        "DeepFilterNet3 48 kHz ERB + Order-5 Deep Filtering speech enhancement (MIT/Apache-2.0)",
        (False, ("deepfilternet3", "deepfilternet")),
    ),
    (
        "htdemucs",
        "tf_htdemucs",
        "HTDemucs v4 44.1 kHz Hybrid Transformer 4-stem music source separation (MIT)",
        (False, ("htdemucs", "demucs")),
    ),
    (
        "rf_detr",
        "tf_rf_detr",
        "RF-DETR real-time object detection (windowed DINOv2 + C2f + deformable DETR, Apache-2.0)",
        (True, ("rf_detr", "rfdetr")),
    ),
    (
        "super_res",
        "tf_super_res",
        "Unified image super-resolution (SPAN Apache-2.0 + Real-ESRGAN/RRDBNet BSD-3, 2x/4x)",
        (False, ("super_res", "realesrgan", "span")),
    ),
    (
        "gliner",
        "tf_gliner",
        "GLiNER zero-shot NER (DeBERTa-v3/BERT/RoBERTa uni/bi-encoder + BiLSTM + SpanMarker, Apache-2.0)",
        (False, ("gliner",)),
    ),
    (
        "seq2seq_mt",
        "tf_seq2seq_mt",
        "Seq2Seq neural machine translation (MarianMT/OPUS-MT Apache-2.0 + NLLB-200 FP16/Q8)",
        (False, ("seq2seq_mt", "marian", "nllb")),
    ),
    (
        "tabicl",
        "tf_tabicl",
        "TabICL tabular in-context learning foundation model (ISAB + Row RoPE + ICL, BSD-3)",
        (False, ("tabicl",)),
    ),
    (
        "vggt",
        "tf_vggt",
        "VGGT multi-view 3D reconstruction (DINOv2 + alternating Frame/Global Attn + Camera/DPT heads)",
        REGISTERED,
    ),
    (
        "acestep",
        "tf_acestep",
        "ACE-Step music generation DiT + Flow-Matching CFG ODE + MusicDCAE decoder (MIT/Apache-2.0)",
        (True, ("acestep",)),
    ),
    (
        "turn_detect",
        "tf_td",
        "Voice end-of-turn detection (Smart Turn v2/v3 Whisper-encoder and LiveKit text turn detector plans)",
        (False, ("turn_detect", "smart-turn-v2")),
    ),
    (
        "vitpose",
        "tf_vp",
        "ViTPose / ViTPose++ top-down 2D human pose heatmaps and UDP keypoint decode",
        REGISTERED,
    ),
    (
        "insightface",
        "tf_if",
        "InsightFace SCRFD face detection and ArcFace (MobileFaceNet / iResNet) embeddings",
        (False, ("insightface", "arcface")),
    ),
    (
        "wav2vec2",
        "tf_wav2vec2",
        "Wav2Vec2 (base & large XLSR-53), HuBERT, and WavLM (O(T) gated relative position FA2)",
        (False, ("wav2vec2", "hubert", "wavlm")),
    ),
    (
        "t5bart",
        "tf_t5bart",
        "Config-driven T5 / mT5 / UMT5 (encoder-only & seq2seq, GeGLU) and BART / mBART",
        (False, ("t5bart", "t5", "mt5", "umt5", "bart", "mbart")),
    ),
    (
        "asr_ext",
        "tf_asr_ext",
        "Extended ASR: Parakeet CTC/Unified FastConformer, Cohere 2.0 dynamic, and Voxtral Audio-LLM",
        (False, ("asr_ext", "whisper_hf")),
    ),
    (
        "ts_fm",
        "tf_ts_fm",
        "Time-Series Foundation Models: TimesFM 2.5, Kronos, TTM (TinyTimeMixer), PatchTST-FM",
        (False, ("ts_fm", "ttm", "granite-tsfm")),
    ),
    (
        "cnn",
        "tf_cnn",
        "General NHWC Bare-CUDA CNN graph engine (ResNet, EfficientNetV2, MobileNetV3, ConvNeXt, YOLO, PP-OCR)",
        (True, ("cnn", "resnet", "convnext", "efficientnet", "timm")),
    ),
    (
        "unet_sd",
        "tf_unet_sd",
        "Stable Diffusion UNet (SD 1.5, SDXL + add_emb, ControlNet residual) and VAE Decoder",
        (False, ("unet_sd", "diffusers", "sd", "sdxl")),
    ),
    (
        "llm_tts",
        "tf_llm_tts",
        "LLM-Codec TTS autoregressive multi-codebook engine (Qwen3-TTS, XTTS-v2, OmniVoice)",
        (False, ("llm_tts", "bark", "qwen2_tts")),
    ),
    (
        "vocoder",
        "tf_vocoder",
        "Neural Vocoders: Vocos (ConvNeXt-1D + GPU ISTFT) and BigVGAN (ConvTranspose1d + SnakeBeta MRF)",
        (False, ("vocoder", "vocos")),
    ),
    (
        "sam23",
        "tf_sam23",
        "SAM 2.1 (Hiera multi-scale windowed encoder + 2D-RoPE memory attention) & SAM 3 prompt fusion",
        None,
    ),
    (
        "detr_ext",
        "tf_detr_ext",
        "DETR family: RT-DETR v2, Table Transformer, Grounding DINO (fused multi-scale deformable attention)",
        None,
    ),
    (
        "audio_ext",
        "tf_audio_ext",
        "Extended Audio: ECAPA-TDNN (SE-Res2Net+ASP), AST (Spectrogram ViT), MusicGen (4-codebook KV-cached)",
        (False, ("audio_ext", "ast")),
    ),
    (
        "swin_segformer",
        "tf_swin_segformer",
        "Swin Transformer (shifted-window 2D-RPB MHSA) & SegFormer (SRA + Mix-FFN + All-MLP head)",
        (False, ("swin_segformer", "swin", "segformer")),
    ),
    (
        "trellis3d",
        "tf_trellis3d",
        "3D Generation: TRELLIS / TRELLIS.2 Sparse Structure Flow Transformer (AdaLN-Zero + 3D RoPE) & SF3D",
        None,
    ),
)


def _resolve_hook(
    name: str,
    spec: str | tuple[bool, tuple[str, ...]] | None,
    backend: str,
    hook_cls: Any,
    overrides: Mapping[str, Any],
) -> Any:
    if name in overrides:
        return overrides[name]
    if spec is None:
        return None
    if spec == REGISTERED:
        return hook_cls.registered(name)
    use_backend, block_ids = spec
    upstreams = upstreams_for(name, backend) if use_backend else UPSTREAMS[name]
    return hook_cls(upstreams, block_ids)


def expand_shaders(
    *,
    default_prefix: tuple[str, ...],
    default_suffix: str,
    empty: Sequence[str] = (),
    grouped: Mapping[tuple[str, ...], Sequence[str]] = (),  # type: ignore[assignment]
    raw: Mapping[str, tuple[str, ...]] = (),  # type: ignore[assignment]
) -> dict[str, tuple[str, ...]]:
    """Expand compact grouped shader declarations into per-engine shader tuples."""
    empty_set = set(empty)
    result: dict[str, tuple[str, ...]] = {name: () for name in empty_set}
    for prefix, names in dict(grouped).items():
        for name in names:
            result[name] = (*prefix, f"tf_{name}{default_suffix}")
    result.update(dict(raw))
    for name, *_ in COMMON_ENGINES:
        if name not in result:
            result[name] = (*default_prefix, f"tf_{name}{default_suffix}")
    return result


def build_engine_specs(
    spec_cls: Any,
    *,
    backend: str,
    lib_field: str,
    lib_suffix: str,
    hook_cls: Any,
    shaders: Mapping[str, tuple[str, ...]],
    descriptions: Mapping[str, str] = (),  # type: ignore[assignment]
    hooks: Mapping[str, Any] = (),  # type: ignore[assignment]
) -> dict[str, Any]:
    """Construct the canonical ``ENGINE_SPECS`` table for one backend suite."""
    desc_map = dict(descriptions)
    hook_map = dict(hooks)
    result: dict[str, Any] = {}
    for name, c_prefix, default_desc, default_hook in COMMON_ENGINES:
        result[name] = spec_cls(
            name=name,
            **{lib_field: f"libtf_{name}_{lib_suffix}"},
            c_prefix=c_prefix,
            shaders=shaders.get(name, ()),
            description=desc_map.get(name, default_desc),
            hook=_resolve_hook(name, default_hook, backend, hook_cls, hook_map),
        )
    return result


def repo_native_dir(pkg_dir: Path, core_name: str) -> Path | None:
    """Locate the checkout ``native/`` tree containing ``core_name``."""
    header = f"{core_name}.h"
    for parent in pkg_dir.parents:
        candidate = parent / "native"
        if (candidate / core_name / header).is_file():
            return candidate
    return None


def library_path(
    mod: SuiteModule,
    name: str,
    *,
    label: str,
    env_var: str,
    lib_attr: str,
    backend: str,
) -> Path:
    """Resolve the compiled native shared library path for ``name``."""
    if name not in mod.ENGINE_SPECS:
        raise KeyError(
            f"Unknown {label} engine {name!r}. Valid engines: {', '.join(mod.ENGINES)}"
        )
    lib_name = getattr(mod.ENGINE_SPECS[name], lib_attr)
    candidates: list[Path] = []
    env_dir = os.environ.get(env_var)
    if env_dir:
        candidates.append(Path(env_dir) / lib_name)
    candidates.append(mod._PKG_DIR / "_libs" / lib_name)
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Native {backend.title() if backend == 'metal' else backend.upper()} library {lib_name!r} not found. "
        f"Build it with `./native/{backend}/build_all.sh --only {name}` or install a built wheel."
    )


def env_shader_candidates(
    env_var: str, filename: str, engine: str | None
) -> list[Path]:
    env_dir = os.environ.get(env_var)
    if not env_dir:
        return []
    base = Path(env_dir)
    if engine is not None:
        return [base / engine / filename, base / filename]
    return [base / filename]


def native_shader_candidates(
    native: Path,
    backend: str,
    core_dir: str,
    engines: Sequence[str],
    filename: str,
    engine: str | None,
) -> list[Path]:
    if engine is not None:
        return [
            native / backend / "engines" / engine / filename,
            native / core_dir / filename,
        ]
    return [
        native / core_dir / filename,
        *(native / backend / "engines" / eng_name / filename for eng_name in engines),
    ]


def resolve_shader_path(
    mod: SuiteModule,
    filename: str,
    engine: str | None,
    *,
    label: str,
    allow_pkg_shader: bool,
) -> Path:
    candidates = mod._env_shader_candidates(filename, engine)
    if allow_pkg_shader:
        candidates += [
            mod._PKG_DIR / "_shaders" / filename,
            mod._PKG_DIR / "_libs" / "shaders" / filename,
        ]
    native = mod._repo_native_dir()
    if native is not None:
        candidates.extend(mod._native_shader_candidates(native, filename, engine))
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"{label} shader {filename!r} not found in wheel _shaders/ or repository native/ tree."
    )


def first_loaded_library(mod: SuiteModule) -> Any:
    for eng in mod.ENGINES:
        try:
            return mod.load_library(eng)
        except (FileNotFoundError, OSError):
            continue
    return None


def cached_device_name(mod: SuiteModule, symbol: str) -> str | None:
    """Return the device name if a native library is already loaded (O5 lazy)."""
    if mod._CACHED_DEVICE_NAME is not None:
        return mod._CACHED_DEVICE_NAME
    lib = next(iter(mod._LIB_CACHE.values()), None)
    if lib is None:
        return None
    import ctypes

    try:
        fn = getattr(lib, symbol)
        fn.restype = ctypes.c_char_p
        raw_name = fn()
        name = raw_name.decode("utf-8", errors="replace") if raw_name else None
    except (AttributeError, OSError):
        return None
    if name:
        mod._CACHED_DEVICE_NAME = name
    return name


def probe_device_info(
    mod: SuiteModule,
    info: dict[str, Any],
    core_prefix: str,
    fields: Mapping[str, tuple[str, type]],
) -> dict[str, Any]:
    """Populate ``info`` from the first loadable native library's core ABI."""
    import ctypes

    lib = first_loaded_library(mod)
    if lib is None:
        return info
    name_fn = getattr(lib, f"{core_prefix}_device_name")
    name_fn.restype = ctypes.c_char_p
    raw_name = name_fn()
    info["device_name"] = raw_name.decode("utf-8", errors="replace") if raw_name else ""
    for key, (symbol, conv) in fields.items():
        fn = getattr(lib, f"{core_prefix}_{symbol}")
        fn.restype = ctypes.c_int
        info[key] = conv(fn())
    return info


def suite_status(
    dropins: Any,
    dist_name: str,
    device_name_fn: Callable[[], str | None],
) -> dict[str, Status]:
    return dropins.status(distribution_version(dist_name), device_name_fn)
