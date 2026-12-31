# SPDX-License-Identifier: MIT
"""Surya 0.11 REC2 line recognition inside the original OCR predictor."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from functools import wraps
from importlib import import_module
from inspect import Signature, signature
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ._native_hooks import distribution_version
from ._torch_state import FingerprintState, supports_device

MODEL_ID = "vikp/surya_rec2"
REVISION = "6611509b2c3a32c141703ce19adc899d9d0abf41"
FILES = {
    "config.json": "9e0e52a258f7757709cca6ea9f6ae2fa06bf56d05781ef368e1c3e0b2d61a098",
    "preprocessor_config.json": "4eea30d425097bf4e2403ba94f342b52e64d61a268974762a620f682f39c5a32",
    "model.safetensors": "9a75b64cbeaed06820559bcda4e12c1235de62b5bce787d57cf56a9c3a7123d1",
}


def _checkpoint(hooks: Any, ref: str) -> Path:
    if ref == f"{MODEL_ID}@{REVISION}" and not Path(MODEL_ID).exists():
        root = hooks.cached_snapshot(MODEL_ID, revision=REVISION)
        if root is None or root.name != REVISION:
            raise ValueError("unverified Surya Hub revision")
    else:
        root = Path(ref)
    if list(root.glob("*.safetensors")) != [root / "model.safetensors"] or any(
        hooks.content_digest(root / name) != sha for name, sha in FILES.items()
    ):
        raise ValueError("unverified Surya REC2 files")
    return Path(root)


def _ordinary(predictor: Any, sdk: Any) -> bool:
    method = predictor.batch_recognition
    return (
        type(predictor) is sdk.RecognitionPredictor
        and type(predictor.processor) is sdk.SuryaProcessor
        and type(predictor.model)
        is import_module(
            "surya.recognition.model.encoderdecoder"
        ).OCREncoderDecoderModel
        and method.__func__.__code__.co_filename == sdk.__file__
        and method.__func__.__name__ == "batch_recognition"
        and predictor.prepare_input.__func__.__code__.co_filename == sdk.__file__
    )


# The longest prompt whose MPS query layout is verified: a start token and two languages.
MPS_PROMPT = 3


def _mps_reads_flat_queries(
    torch: Any, device: Any, lines: int = 1, tokens: int = 2
) -> bool:
    """Check SDPA on REC2 prompts of several tokens without advancing the RNG."""
    attention = torch.nn.functional.scaled_dot_product_attention
    with torch.inference_mode():
        # Give each (line, token, head) a unique score, even in storage order.
        shape = (lines, tokens, 8)
        scores = torch.linspace(
            -0.75, 0.75, lines * tokens * 8, device=device, dtype=torch.float16
        )
        rows = scores.view(*shape, 1).expand(*shape, 64).contiguous()
        keys = torch.zeros((lines, 8, 128, 64), device=device, dtype=torch.float16)
        keys[:, :, 64:] = 1
        query = rows.transpose(1, 2)
        actual = attention(query, keys, keys, scale=0.125)
        flat = attention(rows.view_as(query), keys, keys, scale=0.125)
        return torch.equal(actual, flat) and not torch.equal(
            actual, attention(query.contiguous(), keys, keys, scale=0.125)
        )


def _prompt_length(langs: Any) -> int:
    """Longest prompt of a call: the start token and one token per language."""
    return 1 + max(0 if tags is None else len(tags) for tags in langs)


def _valid_batch_inputs(images: Any, langs: Any) -> bool:
    return (
        type(images) is list
        and type(langs) is list
        and 0 < len(images) == len(langs)
        and all(tags is None or type(tags) is list for tags in langs)
    )


def _line_batch_size(
    sig: Signature,
    args: tuple[Any, ...],
    options: dict[str, Any],
    default: Callable[[], object],
    longest_prompt: int,
) -> tuple[int, int, int] | None:
    """Return the batch size, the lines of the largest batch and its prompt length."""
    try:
        call = sig.bind(*args, **options)
    except TypeError:
        return None
    call.apply_defaults()
    images, langs, size = call.arguments.values()
    if not _valid_batch_inputs(images, langs):
        return None
    prompt = _prompt_length(langs)
    if prompt > longest_prompt:
        return None
    if size is None:
        size = default()
    if type(size) is int and size > 0:
        return size, min(size, len(images)), prompt
    return None


class _Stage:
    """Expose the SDK stage protocol. The engine owns its own KV storage."""

    def __init__(
        self, call: Any, config: Any, reset: Callable[..., None] | None = None
    ) -> None:
        self.call = call
        self.config = config
        self.reset = reset

    @property
    def model(self) -> _Stage:
        return self

    def _setup_cache(self, *args: Any) -> None:
        """Reset an SDK stage that still runs. The native prefill resets the others."""
        if self.reset is not None:
            self.reset(*args)

    def __call__(self, **options: Any) -> Any:
        return self.call(**options)


class _Line:
    """Only the SDK's private batch loop sees this fused encoder and decoder.

    The engine encodes one line at a time and needs as long for each of them.
    The SDK encodes several lines together in little more than the time of one.
    So several lines keep the SDK's encoders, and the engine decodes them.
    """

    def __init__(self, adapter: _Adapter) -> None:
        self.adapter = adapter
        self.device = adapter.model.device
        self.dtype = adapter.model.dtype
        self.config = adapter.model.config
        self.text_encoder = _Stage(
            self.queries,
            self.config.text_encoder,
            adapter.model.text_encoder.model._setup_cache,
        )
        self.decoder = _Stage(self.decode, self.config.decoder)

    def encoder(self, *, pixel_values: Any) -> Any:
        a = self.adapter
        if len(pixel_values) > 1:
            return a.model.encoder(pixel_values=pixel_values)
        [pixels] = a.hooks.as_array(pixel_values)
        # Native encode_line already includes the learned text queries.
        context = a.torch.from_numpy(a.invoke(a.native.encode_line, pixels))
        return SimpleNamespace(last_hidden_state=context[None])

    def queries(self, *, encoder_hidden_states: Any, **options: Any) -> Any:
        if len(encoder_hidden_states) > 1:
            return self.adapter.model.text_encoder(
                encoder_hidden_states=encoder_hidden_states, **options
            )
        return SimpleNamespace(hidden_states=encoder_hidden_states)

    def decode(
        self,
        *,
        input_ids: Any,
        encoder_hidden_states: Any,
        prefill: bool,
        **kwargs: Any,
    ) -> Any:
        a = self.adapter
        if len(input_ids) > 1:
            return {
                "logits": self.decode_batch(input_ids, encoder_hidden_states, prefill)
            }
        if prefill:
            result = a.invoke(
                a.native.prefill,
                a.hooks.as_array(input_ids[0]),
                encoder_hidden_states[0].numpy(),
            )
        else:
            result = a.invoke(a.native.step, input_ids.item())
        logits = a.torch.as_tensor(result, device=self.device, dtype=self.dtype)
        return {"logits": logits.view(1, 1, -1)}

    def decode_batch(self, input_ids: Any, contexts: Any, prefill: bool) -> Any:
        a = self.adapter
        lines, prompt = input_ids.shape
        out = None
        if a.target == "cuda":
            # Large batches would lose their time in two host copies per step.
            shape = (lines, a.native.config["decoder"]["vocab"])
            out = a.torch.empty(shape, device=self.device, dtype=a.torch.float32)
        address = None if out is None else out.data_ptr()
        # Waits for all earlier Torch work, which may still use the memory of `out`.
        ids = a.hooks.as_array(input_ids)
        if prefill:
            if refusal := a.invoke(a.native.reserve, lines, prompt):
                raise RuntimeError(f"Surya REC2 lost its batch: {refusal}")
            contexts = a.hooks.as_array(contexts)
            result = a.invoke(a.native.prefill_batch, ids, contexts, address)
        else:
            result = a.invoke(a.native.step_batch, ids[:, 0], address)
        logits = a.torch.as_tensor(
            result if out is None else out, device=self.device, dtype=self.dtype
        )
        return logits.view(lines, 1, -1)


class _Adapter:
    def __init__(self, hooks: Any, predictor: Any, record: dict[str, Any]) -> None:
        self.hooks = hooks
        self.record = record
        self.predictor = predictor
        self.model = predictor.model
        self.processor = predictor.processor
        self.torch = hooks.torch_module()
        self.target = "cuda" if record["backend"] == "cuda" else "mps"
        self.sdk = import_module("surya.recognition")
        self.settings = self.sdk.settings
        self.capacity = self.settings.RECOGNITION_MAX_TOKENS
        self.native: Any = None

    def ready(self) -> bool:
        return (
            not self.model.training
            and self.model.dtype == self.torch.float16
            and supports_device(self.model.device, self.target)
            and not self.hooks.device_autocast_enabled(self.torch, self.model.device)
            and not self.settings.RECOGNITION_STATIC_CACHE
            and self.settings.RECOGNITION_MAX_TOKENS == self.capacity
            and 2 <= self.capacity <= 175
        )

    def load(self, checkpoint: Any, engine: Any, pack: Any, *, version: str) -> Any:
        torch_version = (distribution_version("torch") or "").split("+")[0]
        if torch_version != "2.8.0" or distribution_version("transformers") != "4.45.2":
            raise ValueError("unverified Surya SDK dependencies")
        if not self.ready() or not _ordinary(self.predictor, self.sdk):
            raise ValueError("expected an unmodified Surya FP16 GPU predictor")
        layout = {}
        if self.target == "mps":
            if not all(
                _mps_reads_flat_queries(self.torch, self.model.device, lines, tokens)
                for lines in (1, 3)
                for tokens in range(2, MPS_PROMPT + 1)
            ):
                raise ValueError("unverified MPS cross-attention query layout")
            layout["flat_cross_queries"] = True
        source = _checkpoint(
            self.hooks,
            self.settings.RECOGNITION_MODEL_CHECKPOINT
            if checkpoint is None
            else checkpoint,
        )
        self.original = self.predictor.batch_recognition
        self.prepare = self.predictor.prepare_input
        # Surya 0.11 inherits this method. A recognizer override is user code.
        self.batch_size_method = self.sdk.BasePredictor.get_batch_size
        self.sig = signature(self.original)
        self.config = deepcopy(self.model.config)
        t = self.torch
        self.state = FingerprintState(
            t, self.model, dtype=(t.float16, t.float32, t.int64), include_buffers=True
        )
        path = self.hooks.cached_pack(
            "surya_ocr", source, pack, REVISION, version=version
        )
        self.native = engine(
            path, max_sequence=self.capacity, query_residual_from_cross=True, **layout
        )
        self.record.update(precision="fp16", revision=REVISION, stage="recognition")

        @wraps(self.original)
        def predict(*args: Any, **options: Any) -> Any:
            return self.predict(*args, **options)

        return self.native, {"batch_recognition": predict}

    def unchanged(self) -> bool:
        return (
            self.predictor.model is self.model
            and self.predictor.processor is self.processor
            and self.predictor.prepare_input == self.prepare
            and self.model.config == self.config
            and self.ready()
            and self.state.matches(self.torch, self.model, self.model.device)
        )

    def invoke(self, call: Any, *args: Any) -> Any:
        try:
            return call(*args)
        except Exception as exc:
            self.hooks.accelerator_failed(self.record, exc, "Surya REC2 recognition")

    def _default_batch_size(self) -> object:
        getter = self.predictor.get_batch_size
        if (
            getattr(getter, "__self__", None) is not self.predictor
            or getattr(getter, "__func__", None) is not self.batch_size_method
        ):
            return None
        return getter()

    def predict(self, *args: Any, **options: Any) -> Any:
        p = self.predictor

        def delegate(reason: str) -> Any:
            return self.hooks.delegate(
                self.record, self.original, reason, *args, **options
            )

        batch = _line_batch_size(
            self.sig,
            args,
            options,
            self._default_batch_size,
            MPS_PROMPT if self.target == "mps" else self.capacity - 1,
        )
        if batch is None or not self.unchanged():
            return delegate("unsupported Surya batch or model state")
        size, lines, prompt = batch
        receiver = SimpleNamespace(
            model=_Line(self),
            processor=p.processor,
            prepare_input=p.prepare_input,
            get_batch_size=lambda: size,
            disable_tqdm=p.disable_tqdm,
        )
        # A concurrent line may not replace the device cache between steps.
        with self.native._call_lock:
            if lines > 1 and (
                refusal := self.invoke(self.native.reserve, lines, prompt)
            ):
                return delegate(refusal)
            result = self.original.__func__(receiver, *args, **options)
        self.hooks.count_accelerated(self.record)
        return result


def install(hooks: Any, patches: Any, engine: Any, pack: Any, *, version: str) -> bool:
    def factory(original: Any) -> Any:
        @wraps(original)
        def init(self: Any, checkpoint: Any = None, *args: Any, **kwargs: Any) -> None:
            patches.detach(self)
            original(self, checkpoint, *args, **kwargs)

            def setup(record: dict[str, Any]) -> Any:
                adapter = _Adapter(hooks, self, record)
                return adapter.load(checkpoint, engine, pack, version=version)

            patches.load(self, setup)

        return init

    return bool(
        patches.install(
            ("surya.recognition", "RecognitionPredictor", "__init__", factory)
        )
    )
