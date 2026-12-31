# SPDX-License-Identifier: MIT
"""Native hook metadata shared by the backend suites and import watcher."""

from collections.abc import Iterable
from functools import cache
from importlib import metadata


@cache
def distribution_version(distribution: str) -> str | None:
    """Read installed metadata without importing the distribution.

    A search reads files and blocks ask before every call, so the process
    keeps the answer, also for a distribution that is not installed.
    """
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


SMART_TURN_V2 = "pipecat.audio.turn.smart_turn.local_smart_turn_v2"

AUTO_MODEL_MODULE = "transformers.models.auto.modeling_auto"

VIENEU_MODULE = "vieneu._v3_turbo_engine.inference_v3_turbo"

VOX_AUDIO_MODULE = "voxcpm.modules.audiovae.audio_vae_v2"

ZONOS3_MODULE = "zonos3_mlx.models.codec_decoder"
ACE15_MODULE = "acestep.core.generation.handler.mlx_vae_init"

QWEN35_MODULE = "transformers.models.qwen3_5.modeling_qwen3_5"

# Eager replacements whose original implementation must remain visible to Dynamo.
TORCH_FUNCTIONS = {(QWEN35_MODULE, "torch_recurrent_gated_delta_rule")}
# Streaming restores previously bound methods onto the instances. Retain the
# function identities so that those references follow install and uninstall.
TORCH_METHODS = {
    (VOX_AUDIO_MODULE, "AudioVAE", "decode"),
    (VOX_AUDIO_MODULE, "CausalConv1d", "forward"),
    (VOX_AUDIO_MODULE, "CausalTransposeConv1d", "forward"),
    (VOX_AUDIO_MODULE, "Snake1d", "forward"),
}

UPSTREAMS = {
    "voxcpm2": (VOX_AUDIO_MODULE,),
    "zonos3": (ZONOS3_MODULE,),
    "qwen35_vlm": (QWEN35_MODULE,),
    "vieneu_tts": (VIENEU_MODULE,),
    "turn_detect": (SMART_TURN_V2,),
    "insightface": ("insightface",),
    "parakeet": ("parakeet_mlx",),
    "kokoro": ("kokoro",),
    "qwen3_asr": ("qwen_asr",),
    "surya_ocr": ("surya",),
    "phonon_tts": ("transformers",),
    "canary": ("transformers",),
    "cohere2": ("transformers",),
    "piper": ("piper", "piper_tts"),
    "whisper": ("whisper", "faster_whisper"),
    "moonshine": ("transformers",),
    "sam": ("segment_anything",),
    "birefnet": ("rembg",),
    "florence2": ("transformers",),
    "vit": ("transformers",),
    "chronos2": ("chronos",),
    "text_enc": ("sentence_transformers",),
    "loudkit": ("loudkit",),
    "ts_forecaster": ("chronos", "transformers"),
    "clap": ("laion_clap", "transformers"),
    "pyannote_diar": ("pyannote.audio",),
    "kitten_tts": ("kittenml",),
    "silero_vad": ("silero_vad",),
    "deepfilternet3": ("df",),
    "htdemucs": ("demucs",),
    "rf_detr": ("transformers",),
    "super_res": ("realesrgan", "spandrel"),
    "gliner": ("gliner",),
    "seq2seq_mt": ("transformers",),
    "tabicl": ("tabicl",),
    "vggt": ("vggt.models.vggt",),
    "acestep": (ACE15_MODULE, "acestep"),
    "idefics3_vlm": ("transformers",),
    "vitpose": ("transformers",),
    "nemotron_parse": (AUTO_MODEL_MODULE,),
    "wav2vec2": ("transformers",),
    "t5bart": ("transformers",),
    "cnn": ("transformers", "timm"),
    "unet_sd": ("diffusers",),
    "llm_tts": ("transformers",),
    "swin_segformer": ("transformers",),
    "asr_ext": ("transformers",),
    "audio_ext": ("transformers",),
    "vocoder": ("vocos",),
    "ts_fm": ("tsfm_public",),
}

DINO_MODEL_MODULE = "transformers.models.dinov2.modeling_dinov2"
CLIP_MODEL_MODULE = "transformers.models.clip.modeling_clip"
VITPOSE_MODEL_MODULE = "transformers.models.vitpose.modeling_vitpose"
PARAKEET_MODEL_MODULE = "transformers.models.parakeet.modeling_parakeet"
MOONSHINE_MODEL_MODULE = "transformers.models.moonshine.modeling_moonshine"
PHONON_MODEL_MODULE = (
    "transformers.models.gradium_phonon_tts.modeling_gradium_phonon_tts"
)
CANARY_MODEL_MODULE = "transformers.models.canary.modeling_canary"
COHERE_MODEL_MODULE = "transformers.models.cohere_asr_v2.modeling_cohere_asr_v2"
IDEFICS3_MODEL_MODULE = "transformers.models.idefics3.modeling_idefics3"
FLORENCE_MODEL_MODULE = "transformers.models.florence2.modeling_florence2"
MARIAN_MODEL_MODULE = "transformers.models.marian.modeling_marian"
M2M100_MODEL_MODULE = "transformers.models.m2m_100.modeling_m2m_100"
PATCHTST_MODEL_MODULE = "transformers.models.patchtst.modeling_patchtst"
QWEN_TTS_MODULE = "qwen_tts.inference.qwen3_tts_model"

# A lazy root can expose these classes without caching the class in its
# namespace. Retained class methods must also work from the defining module.
RF_MODEL_MODULE = "transformers.models.rf_detr.modeling_rf_detr"
RETAINED_LOADERS = {
    RF_MODEL_MODULE: "RfDetrForObjectDetection",
    "qwen_asr.inference.qwen3_asr": "Qwen3ASRModel",
    QWEN_TTS_MODULE: "Qwen3TTSModel",
    PHONON_MODEL_MODULE: "GradiumPhononTTSForConditionalGeneration",
    CANARY_MODEL_MODULE: "CanaryForConditionalGeneration",
    COHERE_MODEL_MODULE: "CohereAsrV2ForConditionalGeneration",
    IDEFICS3_MODEL_MODULE: "Idefics3ForConditionalGeneration",
    FLORENCE_MODEL_MODULE: "Florence2ForConditionalGeneration",
    AUTO_MODEL_MODULE: "AutoModelForImageTextToText",
    MARIAN_MODEL_MODULE: "MarianMTModel",
    M2M100_MODEL_MODULE: "M2M100ForConditionalGeneration",
    MOONSHINE_MODEL_MODULE: "MoonshineForConditionalGeneration",
    PARAKEET_MODEL_MODULE: "ParakeetForTDT",
    DINO_MODEL_MODULE: "Dinov2Model",
    CLIP_MODEL_MODULE: "CLIPModel",
    PATCHTST_MODEL_MODULE: "PatchTSTForPrediction",
    VITPOSE_MODEL_MODULE: "VitPoseForPoseEstimation",
}

# Public original modules can also be imported directly, bypassing a root
# package's re-exports. Each leaf uses the same eligibility as its root.
_AUTO_SUBMODULES = {
    "moonshine": (MOONSHINE_MODEL_MODULE,),
    "insightface": ("insightface.model_zoo", "insightface.model_zoo.model_zoo"),
    "kitten_tts": ("kittenml.kittentts2_tiny.model",),
    "silero_vad": ("silero_vad.model", "silero_vad.utils_vad"),
    "parakeet": ("parakeet_mlx.utils",),
    "kokoro": ("kokoro.model", "kokoro.pipeline"),
    "whisper": ("faster_whisper.transcribe",),
    "sam": ("segment_anything.build_sam", "segment_anything.predictor"),
    "birefnet": ("rembg.sessions.birefnet_general",),
    "florence2": (AUTO_MODEL_MODULE, FLORENCE_MODEL_MODULE),
    "vit": (
        AUTO_MODEL_MODULE,
        CLIP_MODEL_MODULE,
        DINO_MODEL_MODULE,
        "transformers.models.siglip.modeling_siglip",
        "transformers.models.vit.modeling_vit",
        "transformers.models.dinov3_vit.modeling_dinov3_vit",
    ),
    "chronos2": ("chronos.chronos2", "chronos.chronos2.pipeline"),
    "text_enc": (
        "sentence_transformers.cross_encoder",
        "sentence_transformers.cross_encoder.model",
        "sentence_transformers.sentence_transformer",
        "sentence_transformers.sentence_transformer.model",
    ),
    "ts_forecaster": (
        "chronos.chronos_bolt",
        PATCHTST_MODEL_MODULE,
    ),
    "clap": (
        "laion_clap.hook",
        AUTO_MODEL_MODULE,
        "transformers.models.clap.modeling_clap",
    ),
    "deepfilternet3": ("df.enhance",),
    "htdemucs": ("demucs.apply",),
    "super_res": ("realesrgan.utils",),
    "rf_detr": (RF_MODEL_MODULE,),
    "seq2seq_mt": (MARIAN_MODEL_MODULE, M2M100_MODEL_MODULE),
    "acestep": ("acestep.pipeline_ace_step",),
    "idefics3_vlm": (IDEFICS3_MODEL_MODULE,),
    "qwen3_asr": ("qwen_asr.inference.qwen3_asr",),
    "surya_ocr": ("surya.recognition",),
    "phonon_tts": (PHONON_MODEL_MODULE,),
    "canary": (CANARY_MODEL_MODULE,),
    "cohere2": (COHERE_MODEL_MODULE,),
    "vitpose": (VITPOSE_MODEL_MODULE,),
    "wav2vec2": (
        AUTO_MODEL_MODULE,
        "transformers.models.wav2vec2.modeling_wav2vec2",
        "transformers.models.hubert.modeling_hubert",
        "transformers.models.wavlm.modeling_wavlm",
    ),
    "t5bart": (
        AUTO_MODEL_MODULE,
        "transformers.models.t5.modeling_t5",
        "transformers.models.mt5.modeling_mt5",
        "transformers.models.umt5.modeling_umt5",
        "transformers.models.bart.modeling_bart",
        "transformers.models.mbart.modeling_mbart",
    ),
    "cnn": (
        AUTO_MODEL_MODULE,
        "transformers.models.resnet.modeling_resnet",
        "transformers.models.convnext.modeling_convnext",
        "timm.models._factory",
    ),
    "unet_sd": ("diffusers.models.unets.unet_2d_condition",),
    "llm_tts": (
        AUTO_MODEL_MODULE,
        "transformers.models.bark.modeling_bark",
        "transformers.models.qwen2.modeling_qwen2",
    ),
    "swin_segformer": (
        AUTO_MODEL_MODULE,
        "transformers.models.swin.modeling_swin",
        "transformers.models.segformer.modeling_segformer",
    ),
    "asr_ext": (
        AUTO_MODEL_MODULE,
        "transformers.models.whisper.modeling_whisper",
    ),
    "audio_ext": (
        AUTO_MODEL_MODULE,
        "transformers.models.audio_spectrogram_transformer.modeling_audio_spectrogram_transformer",
    ),
    "vocoder": ("vocos.pretrained",),
    "ts_fm": (
        "tsfm_public.models.tinytimemixer",
        "tsfm_public.models.tinytimemixer.modeling_tinytimemixer",
    ),
}

# The pipelines with a step that an engine takes over. ``pipeline()`` reads their classes from modules
# of their own, never from the root of Transformers.
_PICTURES = (
    "image_classification",
    "image_feature_extraction",
    "image_segmentation",
    "zero_shot_image_classification",
    "depth_estimation",
)
_PIPELINES = {
    "text_enc": ("text_classification", "token_classification", "fill_mask", "zero_shot_classification"),
    "asr_ext": ("automatic_speech_recognition",),
    "moonshine": ("automatic_speech_recognition",),
    "wav2vec2": ("automatic_speech_recognition", "audio_classification"),
    "audio_ext": ("audio_classification",),
    "clap": ("zero_shot_audio_classification",),
    "vit": _PICTURES,
    "cnn": _PICTURES,
    "swin_segformer": _PICTURES,
}

# The image processors that the CUDA engines take over, by the model that names their modules.
_IMAGE_PROCESSORS = {
    "vit": ("clip", "vit", "bit", "dpt"),
    "cnn": ("convnext", "timm_wrapper"),
    "swin_segformer": ("segformer",),
}


def _pipeline_modules(engine: str, backend: str) -> tuple[str, ...]:
    """Return the modules from which ``pipeline()`` and ``AutoImageProcessor`` read the classes."""
    models = _IMAGE_PROCESSORS.get(engine, ()) if backend == "cuda" else ()
    return (
        *(f"transformers.pipelines.{name}" for name in _PIPELINES.get(engine, ())),
        *(
            f"transformers.models.{model}.image_processing_{name}"
            for model in models
            for name in (model, f"{model}_fast", f"pil_{model}")
        ),
    )


def upstream_scope(module: str, engine: str) -> str:
    """Find the original distribution scope for a watched module.

    The longest name wins. A module can have its own version pin below a
    package that is pinned to another release, as in both ACE-Step versions.
    """
    return max(
        (
            upstream
            for backend in ("cuda", "metal")
            for upstream in upstreams_for(engine, backend)
            if module == upstream or module.startswith(upstream + ".")
        ),
        key=len,
    )


BACKEND_STOCK_ONLY = {
    ("zonos3", "cuda"): "the original decoder runs on MLX",
    ("unet_sd", "metal"): "standalone Metal engine; CUDA drop-in hook only",
    ("ts_fm", "metal"): "standalone Metal engine; CUDA drop-in hook only",
}


CURRENT_STOCK_ONLY: dict[str, str] = {}

# Older backend wheels index this mapping while importing their suites.
STOCK_ONLY = {
    **CURRENT_STOCK_ONLY,
    "vggt": "the stock forward provides all pose refinements and output fields",
}


def upstreams_for(engine: str, backend: str) -> tuple[str, ...]:
    """Parakeet and ACE-Step 1.5 run on MLX, which only the Metal backend has."""
    if engine == "parakeet" and backend == "cuda":
        return ("transformers",)
    if engine == "acestep" and backend == "cuda":
        return ("acestep",)
    if engine == "text_enc":
        return ("sentence_transformers", "transformers")
    if engine == "vit" and backend == "cuda":
        return ("transformers", "open_clip")
    if engine == "loudkit" and backend == "cuda":
        return ("loudkit", "chatterbox")
    if engine == "qwen3_asr" and backend == "cuda" and engine in UPSTREAMS:
        return (*UPSTREAMS[engine], "qwen_tts")
    return UPSTREAMS.get(engine, ())


# Hooks that are installed only by name, because their proof is not complete.
# Emptying the two sets is all it takes to treat them like every other hook.
# ZONOS3 exceeds registered waveform limits on three of ten clips.
EXPLICIT_ONLY = frozenset({"zonos3"})

# The same for a single upstream of an engine that is otherwise automatic.
EXPLICIT_UPSTREAMS: frozenset[str] = frozenset()


def needs_name(engine: str, upstream: str) -> bool:
    """Whether ``engine`` may hook ``upstream`` only if the user names the engine."""
    return engine in EXPLICIT_ONLY or upstream in EXPLICIT_UPSTREAMS


def explicit_reason(engine: str) -> str:
    return (
        f"explicit install only: tinyfused.install({engine!r}); tinyfused.auto, "
        "a bare install and categories leave it alone"
    )


# Exact tested distribution versions. Import names and distribution names
# differ for several hooks, including namespaces and editable installations.
TESTED = {
    VOX_AUDIO_MODULE: ("voxcpm", ("2.0.3",)),
    ZONOS3_MODULE: ("zonos3-mlx", ("0.1.0",)),
    QWEN35_MODULE: ("transformers", ("5.24.1",)),
    VIENEU_MODULE: ("vieneu", ("3.8.7",)),
    "vggt.models.vggt": ("vggt", ("0.0.1",)),
    "gliner": ("gliner", ("0.2.21",)),
    SMART_TURN_V2: ("pipecat-ai", ("1.9.0",)),
    "insightface": ("insightface", ("2.2",)),
    "kittenml": ("kittenml", ("0.9.9",)),
    "silero_vad": ("silero-vad", ("5.1.2",)),
    "parakeet_mlx": ("parakeet-mlx", ("0.8.0",)),
    "kokoro": ("kokoro", ("0.9.4",)),
    "transformers": ("transformers", ("4.49.0", "4.57.6", "5.27.0")),
    AUTO_MODEL_MODULE: ("transformers", ("5.6.1",)),
    "piper": ("piper-tts", ("1.9.0",)),
    "piper_tts": ("piper-tts", ("1.9.0",)),
    "whisper": ("openai-whisper", ("20250625",)),
    "faster_whisper": ("faster-whisper", ("1.2.1",)),
    "segment_anything": ("segment-anything", ("1.0",)),
    "rembg": ("rembg", ("2.0.89", "2.0.90")),
    "chronos": ("chronos-forecasting", ("2.3.2", "3.0.0")),
    "sentence_transformers": ("sentence-transformers", ("6.3.0",)),
    "loudkit": ("loudkit", ("0.1.1",)),
    "chatterbox": ("chatterbox-tts", ("0.1.7",)),
    "laion_clap": ("laion-clap", ("1.1.7",)),
    "pyannote.audio": (
        "pyannote.audio",
        (
            "3.3.2",
            "3.4.0",
            "4.0.0",
            "4.0.1",
            "4.0.2",
            "4.0.3",
            "4.0.4",
            "4.0.5",
            "4.0.7",
            "4.1.0",
            "4.1.1",
            "4.2.0",
        ),
    ),
    "df": ("deepfilternet", ("0.5.6",)),
    "demucs": ("demucs", ("4.0.1",)),
    "realesrgan": ("realesrgan", ("0.3.0",)),
    "spandrel": ("spandrel", ("0.4.1",)),
    "tabicl": ("tabicl", ("2.2.1",)),
    "qwen_asr": ("qwen-asr", ("0.0.6",)),
    "qwen_tts": ("qwen-tts", ("0.1.1",)),
    "surya": ("surya-ocr", ("0.11.0",)),
    "acestep": ("ace-step", ("0.2.0",)),
    ACE15_MODULE: ("ace-step", ("1.5.0",)),
    "diffusers": ("diffusers", ("0.32.2",)),
    "vocos": ("vocos", ("0.1.0",)),
    "tsfm_public": ("granite-tsfm", ("0.3.12",)),
    "timm": ("timm", ("1.0.31", "1.0.32")),
    "open_clip": ("open_clip_torch", ("4.3.0",)),
}

# These also come as a copy without a distribution, as torch.hub loads them. The
# version says nothing about such a copy, so their hook checks the files instead.
CHECKED_BY_CONTENT = frozenset({"silero_vad"})


def tested_releases(modules: Iterable[str] = TESTED) -> dict[str, tuple[str, ...]]:
    """Merge the tested versions of ``modules`` per distribution.

    Two upstreams can share a distribution, as both generations of ACE-Step do.
    """
    releases: dict[str, tuple[str, ...]] = {}
    for module in modules:
        if module in TESTED:
            distribution, versions = TESTED[module]
            known = releases.get(distribution, ())
            releases[distribution] = tuple(dict.fromkeys((*known, *versions)))
    return releases


def backend_hooks(backend: str | None = None) -> list[tuple[str, str]]:
    """List each engine with each upstream it hooks, on one backend or on any."""
    if backend is None:
        return [(engine, u) for engine, found in UPSTREAMS.items() for u in found]
    return [
        (engine, upstream)
        for engine in UPSTREAMS
        if (engine, backend) not in BACKEND_STOCK_ONLY
        for upstream in upstreams_for(engine, backend)
    ]


def tested_modules(backend: str | None = None) -> list[str]:
    """List the modules of ``TESTED``, without those hooked only on another backend."""
    hooked = {upstream for _, upstream in backend_hooks()}
    served = {upstream for _, upstream in backend_hooks(backend)}
    return [module for module in TESTED if module in served or module not in hooked]


def explicit_only(
    distribution: str, version: str | None, hooked: Iterable[tuple[str, str]]
) -> bool:
    """Whether every hook in ``hooked`` that serves this version needs a name."""
    serving = [
        needs_name(engine, upstream)
        for engine, upstream in hooked
        if upstream in TESTED
        and TESTED[upstream][0] == distribution
        and version in TESTED[upstream][1]
    ]
    return bool(serving) and all(serving)


# Conjunctive requirement for an SDK. This release must not enable other
# Transformers hooks that watch the top-level module.
FRAMEWORK_PINS = {
    "voxcpm2": ("torch", ("2.8.0",)),
    "vieneu_tts": ("transformers", ("4.56.0",)),
    "qwen35_vlm": ("torch", ("2.8.0",)),
    "text_enc": ("transformers", ("5.24.1", "5.27.0")),
}

# The pins above that the shared version gate enforces, by the module it asks about.
# The other backends compare the imported module, or log a reason of their own.
UPSTREAM_PINS = {"sentence_transformers": FRAMEWORK_PINS["text_enc"]}

# What the hook of one upstream needs beyond the release in ``TESTED``: versions of
# other distributions, and an Apple chip since the M1. The backend checks the same when
# it loads. ``doctor`` reads it, because an engine can serve another release of the
# same distribution without these limits.
UPSTREAM_LIMITS: dict[str, dict[str, tuple[str, ...]]] = {
    ACE15_MODULE: {"mlx": ("0.30.6",)},
}

RETAINED_SCOPED_LOADERS = {AUTO_MODEL_MODULE: "AutoModel"}


def watched_upstreams(backend: str) -> dict[str, list[str]]:
    """Return each import name and the backend engines it can activate."""
    watches: dict[str, list[str]] = {}
    for engine in UPSTREAMS:
        if (engine, backend) in BACKEND_STOCK_ONLY:
            continue
        if engine in CURRENT_STOCK_ONLY:
            continue
        leaves = _AUTO_SUBMODULES.get(engine, ())
        if engine == "parakeet" and backend == "cuda":
            leaves = (PARAKEET_MODEL_MODULE,)
        elif engine == "text_enc":
            leaves = (
                *leaves,
                AUTO_MODEL_MODULE,
                "transformers.models.distilbert.modeling_distilbert",
                "transformers.models.electra.modeling_electra",
                "transformers.models.albert.modeling_albert",
                "transformers.models.bert.modeling_bert",
                "transformers.models.mpnet.modeling_mpnet",
                "transformers.models.roberta.modeling_roberta",
                "transformers.models.xlm_roberta.modeling_xlm_roberta",
            )
            if backend == "cuda":
                more = ("camembert", "deberta_v2", "gte", "modernbert", "nomic_bert")
                leaves = (*leaves, *(f"transformers.models.{name}.modeling_{name}" for name in more))
        elif engine == "vit" and backend == "cuda":
            leaves = (*leaves, "open_clip.factory", "transformers.models.clip.processing_clip")
        elif engine == "vitpose" and backend == "cuda":  # its processors cut out the people and find their key points
            leaves = (
                *leaves,
                "transformers.models.vitpose.image_processing_vitpose",
                "transformers.models.vitpose.image_processing_pil_vitpose",
            )
        elif engine == "loudkit" and backend == "cuda":
            leaves = (*leaves, "chatterbox.tts")
        elif engine == "qwen3_asr" and backend == "cuda":
            leaves = (*leaves, QWEN_TTS_MODULE)
        for upstream in (*upstreams_for(engine, backend), *leaves, *_pipeline_modules(engine, backend)):
            if needs_name(engine, upstream):
                continue
            watches.setdefault(upstream, []).append(engine)
    return watches


DEFAULT = "default"
STANDALONE = "standalone"
EXPERIMENTAL = "experimental"


def activation(engine: str, backend: str) -> tuple[str, str]:
    """Return how ``tinyfused.auto`` treats one native engine, and why.

    Parameters
    ----------
    engine : str
        Engine name of a backend suite.
    backend : str
        ``metal`` or ``cuda``.

    Returns
    -------
    tuple[str, str]
        ``("default", "")`` when auto activates the engine's hook (exactly
        the engines :func:`watched_upstreams` watches); otherwise
        ``("standalone", why)`` for an engine used through its native library
        API, or ``("experimental", why)`` for a hook that is
        installed only if the user names the engine.

    Examples
    --------
    >>> activation("text_enc", "metal")
    ('default', '')
    >>> activation("gliner", "metal")[0], activation("rf_detr", "metal")[0]
    ('default', 'default')
    """
    if any(engine in engines for engines in watched_upstreams(backend).values()):
        return DEFAULT, ""
    if (engine, backend) in BACKEND_STOCK_ONLY:
        return STANDALONE, BACKEND_STOCK_ONLY[engine, backend]
    if engine in CURRENT_STOCK_ONLY:
        return STANDALONE, CURRENT_STOCK_ONLY[engine]
    if engine in EXPLICIT_ONLY:
        return EXPERIMENTAL, explicit_reason(engine)
    return STANDALONE, "no upstream library to hook; use the native library API"
