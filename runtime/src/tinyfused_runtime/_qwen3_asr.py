# SPDX-License-Identifier: MIT
"""Qwen3-ASR's SDK owns normalization, tokenization and transcript assembly."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial, wraps
from importlib import import_module
from pathlib import Path
from threading import Lock
from typing import Any

from ._generation_methods import sdk_method
from ._native_hooks import distribution_version
from ._torch_state import FingerprintState, plain_layer, supports_device

# Qwen/Qwen3-ASR-0.6B at 5eb144179a02acc5e5ba31e748d22b0cf3e303b0.
_FILES = {
    "config.json": "76d3ae4601ce939830b2517f4a6cadb86cc51316c3900af6b020b051c21a478c",
    "generation_config.json": "1da527824d81e07118facff437e03f2e24a23311e3bdeb2368973fe77e5f275c",
    "preprocessor_config.json": "45e120a4eda2c20c5d7f2ea9354e63536bf35e27aa573fb7cdf78017b378770d",
    "tokenizer_config.json": "4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c",
    "chat_template.json": "75a8cfca24f00de72d796fbfed6858fc9614ef3dabd8696684cc3bc03a9c58ff",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "model.safetensors": "79d6cbd4c98c7bbffe9db2edac07f56cd6637d0d5944b27f6c2b8353840323ea",
}


def _check_snapshot(hooks: Any, path: Path) -> None:
    if list(path.glob("*.safetensors")) != [path / "model.safetensors"]:
        raise ValueError("expected an unsharded Qwen3-ASR checkpoint")
    for name, digest in _FILES.items():
        if hooks.content_digest(path / name) != digest:
            raise ValueError(f"unqualified Qwen3-ASR {name}")


def _stock_methods(model: Any) -> bool:
    return all(
        name not in vars(module) and sdk_method(type(module), name)
        for module, name in (
            (model, "generate"),
            (model.thinker, "generate"),
            (model.thinker, "forward"),
        )
    )


def _options(sdk: Any) -> bool:
    return (
        type(sdk.max_new_tokens) is int
        and 1 <= sdk.max_new_tokens <= 512
        and type(sdk.max_inference_batch_size) is int
        and sdk.max_inference_batch_size != 0
    )


def _single(contexts: Any, wavs: Any, languages: Any) -> bool:
    if not all(
        type(items) is list and len(items) == 1 for items in (contexts, wavs, languages)
    ):
        return False
    return (
        type(contexts[0]) is str
        and contexts[0] == ""
        and languages[0] == "English"
        and _pcm(wavs[0])
    )


def _pcm(pcm: Any) -> bool:
    np = import_module("numpy")
    return bool(
        type(pcm) is np.ndarray
        and pcm.dtype == np.float32
        and pcm.ndim == 1
        and 16000 <= pcm.size <= 480000
        and pcm.size % 160 == 0
        and np.isfinite(pcm).all()
    )


class _Session:
    def __init__(
        self, hooks: Any, sdk: Any, path: Path, build: Callable[[Path], Any]
    ) -> None:
        torch = hooks.torch_module()
        self.target = "cuda" if hooks._BACKEND == "cuda" else "mps"
        model = sdk.model
        if model.dtype != torch.float16 or not supports_device(
            model.device, self.target
        ):
            raise ValueError("Qwen3-ASR requires FP16 on the default GPU")
        _check_snapshot(hooks, path)
        self.hooks = hooks
        self.path = path
        self.build = build
        self.lock = Lock()
        self.handle: Any = None
        self.error: str | None = None
        self.state = FingerprintState(
            torch, model, dtype=(torch.float16, torch.float32), include_buffers=True
        )
        self.config = model.config.to_dict()
        self.generation = model.thinker.generation_config.to_dict()
        self.processor = sdk.processor
        self.frontend = self.processor.feature_extractor.to_dict()
        self.mel = self.processor.feature_extractor.mel_filters.copy()

    def same_frontend(self, sdk: Any) -> bool:
        # WhisperFeatureExtractor omits its filter bank from to_dict().
        np = import_module("numpy")
        return bool(
            sdk.processor is self.processor
            and self.frontend == sdk.processor.feature_extractor.to_dict()
            and np.array_equal(self.mel, sdk.processor.feature_extractor.mel_filters)
        )

    def matches(self, sdk: Any) -> bool:
        model = sdk.model
        torch = self.hooks.torch_module()
        return bool(
            supports_device(model.device, self.target)
            and not self.hooks.device_autocast_enabled(torch, model.device)
            and plain_layer(model)
            and _stock_methods(model)
            and self.config == model.config.to_dict()
            and self.generation == model.thinker.generation_config.to_dict()
            and self.same_frontend(sdk)
            and self.state.matches(torch, model, model.device)
        )

    def open(self) -> Any:
        with self.lock:
            if self.error:
                return self.error
            if self.handle is None:
                handle = None
                try:
                    _check_snapshot(self.hooks, self.path)
                    handle = self.build(self.path)
                    _check_snapshot(self.hooks, self.path)
                    self.handle = handle
                except (
                    ValueError,
                    RuntimeError,
                    OSError,
                    ImportError,
                    KeyError,
                    TypeError,
                    AttributeError,
                ) as exc:
                    if handle is not None:
                        handle.close()
                    self.error = f"Qwen3-ASR preparation: {exc}"
                    return self.error
            return self.handle


def _attach(
    hooks: Any,
    build: Callable[[Path], Any],
    audio_rows: Callable[[int], int],
    sdk: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    record: dict[str, Any],
) -> Any:
    hooks.load_options(
        args,
        options,
        *hooks.HF_LOAD_OPTIONS,
        "max_new_tokens",
        "max_inference_batch_size",
        "forced_aligner",
        "forced_aligner_kwargs",
    )
    path = hooks.snapshot_path(ref, sdk.model, {**options, "local_files_only": True})
    session = _Session(hooks, sdk, path, build)
    original = sdk._infer_asr_transformers
    record.update(checkpoint=str(path), precision="fp16")

    @wraps(original)
    def infer(contexts: Any, wavs: Any, languages: Any) -> Any:
        def stock(reason: str) -> Any:
            return hooks.delegate(record, original, reason, contexts, wavs, languages)

        if not _options(sdk) or not _single(contexts, wavs, languages):
            return stock("Qwen3-ASR prompt, batch, input or token limit")
        if not session.matches(sdk):
            return stock("Qwen3-ASR state or device changed")
        pcm = wavs[0]
        rows = audio_rows(pcm.size // 160)
        prompt = sdk._build_text_prompt(contexts[0], languages[0])
        text = sdk.processor.replace_multimodal_special_tokens([prompt], iter([rows]))
        ids = sdk.processor.tokenizer(
            text, padding=True, padding_side="left"
        ).input_ids[0]
        if (
            len(ids) + sdk.max_new_tokens > 4096
            or ids.count(sdk.model.config.thinker_config.audio_token_id) != rows
        ):
            return stock("Qwen3-ASR prompt layout")
        native = session.open()
        if isinstance(native, str):
            return stock(native)
        tokens = hooks.run_accelerated(
            record,
            "Qwen3-ASR generate_ids",
            native.generate_ids,
            ids,
            pcm,
            sdk.max_new_tokens,
            quant="fp16",
            use_graph=True,
        )
        return list(
            sdk.processor.batch_decode(
                [tokens.tolist()],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        )

    return session, {"_infer_asr_transformers": infer}


def _matches(sdk: Any, _ref: Any) -> bool:
    sdk_types = import_module("qwen_asr.core.transformers_backend")

    return (
        type(sdk) is import_module("qwen_asr").Qwen3ASRModel
        and type(sdk.model) is sdk_types.Qwen3ASRForConditionalGeneration
        and type(sdk.processor) is sdk_types.Qwen3ASRProcessor
        and sdk.backend == "transformers"
        and sdk_method(type(sdk), "_infer_asr_transformers")
    )


def install(
    patches: Any,
    hooks: Any,
    build: Callable[[Path], Any],
    audio_rows: Callable[[int], int],
) -> bool:
    """Attach the SDK route to future Transformers loads."""
    if distribution_version("transformers") != "4.57.6":
        return False
    setup = partial(_attach, hooks, build, audio_rows)
    loader = patches.loader(setup, matches=_matches)
    return bool(
        patches.install(
            ("qwen_asr", "Qwen3ASRModel", "from_pretrained", loader), required=True
        )
    )
