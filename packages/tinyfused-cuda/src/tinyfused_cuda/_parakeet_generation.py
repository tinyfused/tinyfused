# SPDX-License-Identifier: MIT
"""Transformers TDT v3 generation on the CUDA feature path."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import wraps
from pathlib import Path
from threading import Lock
from typing import Any

from tinyfused_runtime._release_trial import usable
from tinyfused_runtime._torch_state import Float32FingerprintState, plain_layer

from . import _dropin as hooks
from . import _parakeet_input

DECODER_PRECISION = "fp16"
TRANSFORMERS = "5.27.0"

# The CUDA ABI fixes the vocabulary, duration bins and encoder dimensions.
# Limit automatic activation to the checked NVIDIA revision.
_CHECKPOINT = {
    "config.json": "e747b85e1bdfd300c8b8ac63bac8dd5221f8fe9bc275b48d06c735fcd6971b6e",
    "model.safetensors": "3a2026366188c8c68598edbbff92f8d11590a08e0ae2e6775544e7b07d6a5e11",
}
_PAD_TOKEN_ID = 2
_DEFAULTS: dict[str, Any] = {
    "suppress_tokens": [8193, 8194, 8195, 8196, 8197],
    "output_attentions": False,
    "output_hidden_states": False,
    "pad_token_id": _PAD_TOKEN_ID,
    "eos_token_id": 3,
    "decoder_start_token_id": 8192,
    "_from_model_config": True,
}


_OPTIONS = {"inputs", "input_features", "attention_mask", "return_dict_in_generate"}
# Frames of 10 ms. The clips of a batch go through the network together up to 30 s, and one by one up to 5 min 27 s.
_TOGETHER, _ALONE = 3000, 32768


class _Clips(Sequence[Any]):
    """The clips of a feature tensor on the card, without their padding. One that is asked for comes to the processor."""

    def __init__(self, features: Any, lengths: list[int]) -> None:
        self.features = features
        self.lengths = lengths

    def __len__(self) -> int:
        return len(self.lengths)

    def __getitem__(self, index: Any) -> Any:
        return self.features[index, : self.lengths[index]].detach().cpu().numpy()


def _extract_feature_tensor(
    args: tuple[Any, ...], options: dict[str, Any]
) -> Any | None:
    if len(args) > 1 or options.keys() - _OPTIONS:
        return None
    # Transformers returns the same class and tensors for both values.
    if type(options.get("return_dict_in_generate", True)) is not bool:
        return None
    supplied = (
        *args,
        *(options[k] for k in ("inputs", "input_features") if k in options),
    )
    return supplied[0] if len(supplied) == 1 else None


def _valid_feature_layout(torch: Any, x: Any) -> bool:
    return (
        type(x) is torch.Tensor
        and x.layout == torch.strided
        and x.dtype == torch.float32
        and x.ndim == 3
        and bool(x.shape[0])
        and x.shape[2] == 128
        and 1 <= x.shape[1] <= _ALONE
    )


def _valid_feature_device(torch: Any, model: Any, x: Any) -> bool:
    return (
        x.device.type == "cuda"
        and x.device.index == 0
        and x.device == model.device
        and torch.cuda.current_device() == 0
        and not hooks.device_autocast_enabled(torch, x.device)
    )


def _valid_attention_mask(torch: Any, x: Any, mask: Any) -> bool:
    return (
        mask is not None
        and type(mask) is torch.Tensor
        and mask.layout == torch.strided
        and mask.dtype == torch.bool
        and mask.device == x.device
        and mask.shape == x.shape[:2]
    )


def _features(
    torch: Any, model: Any, args: tuple[Any, ...], options: dict[str, Any]
) -> Any:
    """Return each clip without its padding, and the longest output of the batch."""
    x = _extract_feature_tensor(args, options)
    if x is None or not _valid_feature_layout(torch, x) or not _valid_feature_device(torch, model, x):
        return None
    mask = options.get("attention_mask")
    if not _valid_attention_mask(torch, x, mask):
        return None
    frames = mask.sum(-1)
    prefix = torch.arange(x.shape[1], device=x.device) < frames[:, None]
    # The first convolution of the model would read values behind a clip.
    behind = x.masked_fill(mask[..., None], 0).any()
    fits = (mask == prefix).all() & torch.isfinite(x).all() & ~behind
    lengths = (frames * fits).tolist()  # the only wait for the card
    if not all(lengths):
        return None
    return _Clips(x, lengths), 10 * ((x.shape[1] + 7) // 8) - 1


def _room(engine: Any, clips: Any) -> bool:
    """Whether a clip above 30 s has its buffers. A shorter one finds them in every open engine."""
    frames = clips.features.shape[1] if isinstance(clips, _Clips) else 0
    return frames <= _TOGETHER or bool(engine.has_room(frames))


def _transcribe(torch: Any, engine: Any, clips: Any, capacity: int) -> Any:
    """Return the outputs of each clip: its tokens and their durations."""
    if not isinstance(clips, _Clips) or clips.features.shape[1] > _TOGETHER:
        return [engine.generate_features(clip, capacity) for clip in clips]
    x = clips.features.detach().contiguous()
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    return engine.generate_batch(x.data_ptr(), stream, x.shape[1], clips.lengths, capacity)


def _pad(rows: Sequence[list[int]], value: int) -> list[list[int]]:
    longest = max(map(len, rows))
    return [row + [value] * (longest - len(row)) for row in rows]


def _verify_checkpoint(path: Path) -> None:
    for name, expected in _CHECKPOINT.items():
        if hooks.content_digest(path / name) != expected:
            raise ValueError(f"unverified Parakeet checkpoint {name}")


class _Generation:
    """Load one FP16 engine on the first supported GPU call."""

    def __init__(self, model: Any, path: Path, load: Any) -> None:
        _verify_checkpoint(path)
        self.config = model.config.to_dict()
        self.state = Float32FingerprintState(hooks.torch_module(), model)
        self.path = path
        self.load = load
        self.unavailable = ""
        self.lock = Lock()
        self.engine: Any = None

    def matches(
        self, torch: Any, model: Any, started: list[Callable[[], bool]] | None = None
    ) -> bool:
        """Whether the model still has the settings and weights of the checkpoint.

        With ``started``, the card is only comparing the weights at the return, and the
        list has the function that waits for the answer. It must be asked once.
        """
        gen_cfg = getattr(model, "generation_config", None)
        if (
            gen_cfg is None
            or not hasattr(gen_cfg, "to_diff_dict")
            or not plain_layer(model)
            or getattr(model, "max_symbols_per_step", None) != 10
        ):
            return False
        if started is not None:  # before the settings, which the host reads meanwhile
            started.append(self.state.start(torch, model, model.device))
        settings = {name: x for name, x in gen_cfg.to_diff_dict().items() if name != "transformers_version"}
        if model.config.to_dict() != self.config or settings != _DEFAULTS:
            return False
        return started is not None or self.state.matches(torch, model, model.device)

    def open(self) -> Any:
        with self.lock:
            if self.engine is None and not self.unavailable:
                # Only preflight can decline. CUDA creation and inference must raise.
                try:
                    _verify_checkpoint(self.path)
                    self.engine = self.load(
                        self.path, dec_quant=DECODER_PRECISION, enable_bf12=False
                    )
                    _parakeet_input.attach(self.engine)
                except (ImportError, OSError, ValueError, KeyError) as exc:
                    self.unavailable = f"Parakeet preflight failed: {exc}"
                    return None
            return self.engine


def attach(model: Any, path: Path, record: dict[str, Any], load: Any) -> Any:
    if (
        not usable("transformers", TRANSFORMERS)
        or type(model).__name__ != "ParakeetForTDT"
    ):
        raise ValueError("unsupported Transformers TDT version or class")
    from transformers.models.parakeet.generation_parakeet import (
        ParakeetRNNTGenerateOutput,
    )

    native = _Generation(model, path, load)
    original = model.generate
    torch = hooks.torch_module()

    @wraps(original)
    def generate(*args: Any, **kwargs: Any) -> Any:
        started: list[Callable[[], bool]] = []
        request = None
        reason = "unsupported Parakeet input, options or model state"
        try:
            try:
                if not native.unavailable and native.matches(torch, model, started):
                    request = _features(torch, model, args, kwargs)
            finally:  # nothing of the engine runs before the answer, and a call that is declined asks for it too
                unchanged = all([answer() for answer in started])
            engine = native.open() if unchanged and request is not None else None
            if engine is not None and request is not None and not _room(engine, request[0]):
                engine, reason = None, "no memory on the card for a clip of this length"
        except Exception as exc:
            hooks.accelerator_failed(record, exc, "parakeet preparation")
        if engine is None or request is None:
            return hooks.delegate(
                record,
                original,
                native.unavailable or reason,
                *args,
                **kwargs,
            )
        clips, capacity = request

        def run() -> Any:
            ids, durations = zip(*_transcribe(torch, engine, clips, capacity), strict=True)
            # A pad token has no duration. Transformers leaves the model's output
            # for the padded frames there, which no decoder reads.
            place = {"device": model.device, "dtype": torch.long}
            return ParakeetRNNTGenerateOutput(
                sequences=torch.tensor(_pad(ids, _PAD_TOKEN_ID), **place),
                durations=torch.tensor(_pad(durations, 0), **place),
            )

        return hooks.run_accelerated(record, "parakeet generate", run)

    return native, {"generate": generate}
