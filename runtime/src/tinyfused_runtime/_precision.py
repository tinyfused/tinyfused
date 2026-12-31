# SPDX-License-Identifier: MIT
"""Effective default weight precision of each native engine: the one table doctor() reports.

Read from each engine wrapper's default arguments (``packages/tinyfused-*/src/*/engines``).
Update :data:`DEFAULT_PRECISION` when an engine default changes, and add an
engine to :data:`HONORS_QUANT` once it reads ``TINYFUSED_QUANT``.
"""

LOSSLESS = ("unquantized", "fp16")
"""No additional quantization beyond FP16. FP32 checkpoints can round."""

# backend -> engine -> precision of the default path (``quant`` unset / ``auto``).
# Both text packers convert FP32 embedding and projection weights to FP16.
# Canary uses FP16 through Transformers. The standalone decoder defaults to BF12.
# As with other engines, the static flag describes quantization beyond FP16.
# On CUDA, t5bart computes mT5 and UMT5 in FP32, and the record of such a model says so.
# Engines absent here run the checkpoint's own weights (``unquantized``).
DEFAULT_PRECISION: dict[str, dict[str, str]] = {
    "metal": {
        "text_enc": "fp16",
        "clap": "fp16",
        "sam": "fp16",
        "super_res": "fp16",
        "whisper": "fp16",
        "cohere2": "fp16",
        "qwen3_asr": "fp16",
        "florence2": "fp16",
        "parakeet": "fp16 decoder",
        "canary": "fp16",
        "moonshine": "fp16",
        "nemotron_parse": "fp16",
        "loudkit": "fp16",
        "phonon_tts": "fp16",
        "idefics3_vlm": "fp16",
        "seq2seq_mt": "fp16",
    },
    "cuda": {
        "text_enc": "fp16",
        "clap": "fp16",
        "sam": "fp16",
        "super_res": "fp16",
        "whisper": "fp16",
        "cohere2": "fp16",
        "qwen3_asr": "fp16",
        "florence2": "fp16",
        "parakeet": "fp16 decoder",
        "canary": "fp16",
        "moonshine": "fp16",
        "nemotron_parse": "fp16",
        "loudkit": "fp16",
        "phonon_tts": "fp16",
        "idefics3_vlm": "fp16",
        "seq2seq_mt": "fp16",
        "wav2vec2": "fp16",
        "t5bart": "fp16",
        "cnn": "fp16",
        "unet_sd": "fp16",
        "llm_tts": "fp16",
        "swin_segformer": "fp16",
        "asr_ext": "fp16",
        "audio_ext": "fp16",
    },
}

# backend -> engine -> TINYFUSED_QUANT modes it reads through resolve_weight_quant()
# (the keys of its own table, e.g. WHISPER_QUANT); any other mode makes it raise.
HONORS_QUANT: dict[str, dict[str, frozenset[str]]] = {
    "metal": {
        "whisper": frozenset({"fp16", "q8", "q4"}),
        "cohere2": frozenset({"fp16", "q8", "q4"}),
        "florence2": frozenset({"fp16", "q8"}),
        "moonshine": frozenset({"fp16", "q8", "bf12"}),
    },
    "cuda": {
        "whisper": frozenset({"fp16", "q8", "bf12"}),
        "cohere2": frozenset({"fp16", "q8", "bf12"}),
        "florence2": frozenset({"fp16", "q8"}),
        "moonshine": frozenset({"fp16", "q8", "bf12"}),
        "pyannote_diar": frozenset({"fp16"}),
    },
}


def honors_quant(backend: str) -> list[str]:
    """Return the engines of a backend that read ``TINYFUSED_QUANT``.

    Parameters
    ----------
    backend : str
        ``metal`` or ``cuda``.

    Returns
    -------
    list[str]
        Sorted engine names.
    """
    return sorted(HONORS_QUANT.get(backend, {}))


def effective_precision(
    engine: str, backend: str, quant: str = "auto"
) -> tuple[str, bool]:
    """Return the weight precision an engine runs with, and whether it quantizes beyond FP16.

    Parameters
    ----------
    engine : str
        Native engine name.
    backend : str
        ``metal`` or ``cuda``.
    quant : str, optional
        Parsed ``TINYFUSED_QUANT`` mode (see ``parse_quant``). Applied only to
        engines in :data:`HONORS_QUANT`; ``auto`` keeps the engine default.

    Returns
    -------
    tuple[str, bool]
        Precision description and ``precision_changing`` (False for
        ``unquantized`` and ``fp16``). A mode the engine has no weights for
        reads ``unsupported: no <mode> weights`` (the engine raises on load).

    Examples
    --------
    >>> effective_precision("text_enc", "metal")
    ('fp16', False)
    >>> effective_precision("canary", "cuda")
    ('fp16', False)
    >>> effective_precision("florence2", "metal", "q8")
    ('q8', True)
    """
    modes = HONORS_QUANT.get(backend, {}).get(engine)
    if quant != "auto" and modes is not None:
        if quant not in modes:
            return f"unsupported: no {quant} weights", False
        return quant, quant not in LOSSLESS
    precision = DEFAULT_PRECISION.get(backend, {}).get(engine, "unquantized")
    return precision, precision not in LOSSLESS
