# SPDX-License-Identifier: MIT
"""Shared Nemotron Parse single-page document inference logic."""

from __future__ import annotations

import ctypes as C
import operator
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import bind_signatures, decode_last_error, make_close, native_call

_ENGINE = "nemotron_parse"
_DEFAULT_PROMPT = (
    "</s><s><predict_bbox><predict_classes><output_markdown><predict_no_text_in_pic>"
)
_FORMATS = {"fp16": 0, "q8": 1, "bf12": 2}

_PTR, _I32 = C.c_void_p, C.c_int
_SIGNATURES: dict[str, tuple[list[Any], Any]] = {
    "create": ([C.c_char_p, C.c_char_p, _I32, _I32], _PTR),
    "destroy": ([_PTR], None),
    "last_error": ([], C.c_char_p),
    "encode": ([_PTR, _PTR, _PTR, _I32], _I32),
    "decode": (
        [_PTR, _PTR, _I32, _I32, C.c_float, _I32, _I32, _I32, _I32, _PTR, _PTR],
        _I32,
    ),
}


def _load_rgb_page(image: Any, image_cls: Any) -> Any:
    if isinstance(image, (str, os.PathLike)):
        with image_cls.open(image) as source:
            return source.convert("RGB")
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError("A page array must be H × W × 3 uint8 RGB")
        return image_cls.fromarray(image)
    return image.convert("RGB")


def preprocess_page(
    image: Any,
    height: int,
    width: int,
    mean: Sequence[float],
    std: Sequence[float],
) -> np.ndarray:
    """Apply the checkpoint's downscale-only, white-center-pad RGB preprocessing."""
    from PIL import Image  # type: ignore[import-not-found]

    rgb = _load_rgb_page(image, Image)
    sw, sh = rgb.size
    if min(sw, sh, width, height) <= 0:
        raise ValueError("Page dimensions must be positive")
    aspect = sw / sh
    dw, dh = sw, sh
    if sh > height:
        dh = height
        dw = max(1, int(dh * aspect))
    if dw > width:
        dw = width
        dh = max(1, int(dw / aspect))
    if (dw, dh) != rgb.size:
        rgb = rgb.resize((dw, dh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    canvas.paste(rgb, ((width - dw) // 2, (height - dh) // 2))
    pixels = np.ascontiguousarray(
        np.asarray(canvas).transpose(2, 0, 1), dtype=np.float32
    )
    pixels /= np.float32(255)
    pixels -= np.asarray(mean, dtype=np.float32)[:, None, None]
    pixels /= np.asarray(std, dtype=np.float32)[:, None, None]
    return pixels


def _pointer(data: np.ndarray | None) -> int | None:
    return int(data.ctypes.data) if data is not None else None


def bind_nemotron_lib(lib: Any) -> Any:
    return bind_signatures(lib, "tf_np", _SIGNATURES)


def init_nemotron_meta(
    self: Any,
    manifest: dict[str, Any],
    *,
    packer_format: str,
    tokenizer_path: str | Path | None,
    max_context: int | None,
    interactive: bool,
) -> None:
    if manifest.get("format") != packer_format:
        raise ValueError("Expected a Nemotron Parse .tfw file")
    cfg = manifest["config"]
    prep = manifest["preprocessor"]
    self.height = int(cfg["height"])
    self.width = int(cfg["width"])
    patch = int(cfg["patch"])
    self.encoder_length = (self.height // patch) * (self.width // patch) // 4 + 1
    self.hidden_size = int(cfg["dim"])
    self.vocab_size = int(cfg["vocab"])
    self.start_token_id = int(cfg["start"])
    self.eos_token_id = int(cfg["eos"])
    self.max_context = (
        operator.index(max_context)
        if max_context is not None
        else int(cfg["max_context"])
    )
    self._fixed_context = max_context is not None
    self._mean = tuple(float(v) for v in prep["image_mean"])
    self._std = tuple(float(v) for v in prep["image_std"])
    self._interactive = interactive
    self._tokenizer = None
    if not 0 < self.max_context <= int(cfg["max_context"]):
        raise ValueError("Decoder context exceeds checkpoint capacity")
    if tokenizer_path is not None:
        from tokenizers import Tokenizer  # type: ignore[import-not-found]

        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self._tokenizer.no_padding()
        self._tokenizer.no_truncation()


def nemotron_error(self: Any) -> str:
    return decode_last_error(
        self._lib, "tf_np_last_error", "Nemotron Parse native call failed"
    )


nemotron_close = make_close("tf_np_destroy")


@native_call
def nemotron_encode_pixels(
    self: Any, pixels: np.ndarray, *, readback: bool = True
) -> np.ndarray | None:
    """Encode a normalized RGB tensor in CHW layout and retain it on the device."""
    if pixels.shape != (3, self.height, self.width):
        raise ValueError(
            f"Expected normalized pixels with shape {(3, self.height, self.width)}"
        )
    source = np.ascontiguousarray(pixels, dtype=np.float32)
    out = (
        np.empty((self.encoder_length, self.hidden_size), dtype=np.float32)
        if readback
        else None
    )
    if self._lib.tf_np_encode(
        self._handle, _pointer(source), _pointer(out), int(self._interactive)
    ):
        raise RuntimeError(self._error())
    return out


@native_call
def nemotron_encode(
    self: Any, image: Any, *, readback: bool = True
) -> np.ndarray | None:
    """Preprocess one RGB page and run the vision tower and neck."""
    pixels = preprocess_page(image, self.height, self.width, self._mean, self._std)
    return self.encode_pixels(pixels, readback=readback)


def nemotron_prefix(self: Any, prefix: Sequence[int] | None) -> np.ndarray:
    ids = (
        [self.start_token_id]
        if prefix is None
        else [operator.index(i) for i in prefix]
    )
    if (
        not ids
        or len(ids) > self.max_context
        or any(i < 0 or i >= self.vocab_size for i in ids)
    ):
        raise ValueError(
            "Decoder prefix is empty, exceeds context capacity, or contains an invalid token"
        )
    return np.asarray(ids, dtype=np.int32)


def nemotron_format(precision: str) -> int:
    try:
        return _FORMATS[precision]
    except KeyError as exc:
        raise ValueError(f"Unsupported decoder precision {precision!r}") from exc


@native_call
def nemotron_first_logits(
    self: Any,
    prefix: Sequence[int] | None = None,
    *,
    precision: str = "fp16",
    graph: bool = False,
) -> np.ndarray:
    """Return the raw logits after consuming the supplied decoder prefix."""
    ids = self._prefix(prefix)
    out = np.empty(self.vocab_size, dtype=np.float32)
    status = self._lib.tf_np_decode(
        self._handle,
        _pointer(ids),
        ids.size,
        1,
        1.0,
        self._format(precision),
        int(self._interactive),
        int(graph),
        0,
        None,
        _pointer(out),
    )
    if status < 0:
        raise RuntimeError(self._error())
    return out


@native_call
def nemotron_decode(
    self: Any,
    prefix: Sequence[int] | None = None,
    *,
    max_new_tokens: int | None = None,
    repetition_penalty: float = 1.1,
    precision: str = "fp16",
    graph: bool = True,
    force_eos: bool = True,
) -> np.ndarray:
    """Greedily decode new tokens from the retained page."""
    ids = self._prefix(prefix)
    limit = (
        self.max_context - ids.size + 1 if self._fixed_context else self.max_context
    )
    count = limit if max_new_tokens is None else operator.index(max_new_tokens)
    if not 1 <= count <= limit:
        raise ValueError("Requested continuation exceeds decoder context capacity")
    out = np.empty(count, dtype=np.int32)
    n = self._lib.tf_np_decode(
        self._handle,
        _pointer(ids),
        ids.size,
        count,
        repetition_penalty,
        self._format(precision),
        int(self._interactive),
        int(graph),
        int(force_eos),
        _pointer(out),
        None,
    )
    if n < 0:
        raise RuntimeError(self._error())
    return out[:n]


@native_call
def nemotron_generate_ids(
    self: Any, image: Any, prefix: Sequence[int] | None = None, **kwargs: Any
) -> np.ndarray:
    self.encode(image, readback=False)
    return self.decode(prefix, **kwargs)


@native_call
def nemotron_generate(
    self: Any, image: Any, prompt: str = _DEFAULT_PROMPT, **kwargs: Any
) -> str:
    """Generate the checkpoint's task markup for a single page."""
    if self._tokenizer is None:
        raise RuntimeError("Generating text requires tokenizer.json")
    prefix = self._tokenizer.encode(prompt, add_special_tokens=False).ids
    if not prefix or prefix[0] != self.start_token_id:
        prefix = [self.start_token_id, *prefix]
    ids = self.generate_ids(image, prefix, **kwargs)
    return str(self._tokenizer.decode(ids.tolist(), skip_special_tokens=False))


def make_nemotron_from_pretrained(resolve_fn: Any, pack_fn: Any) -> Any:
    @classmethod
    def from_pretrained(
        cls: type[Any],
        model: str | Path,
        *,
        weights: str | Path | None = None,
        **kwargs: Any,
    ) -> Any:
        """Resolve the checkpoint, reuse or create its pack, and load the tokenizer."""
        directory = resolve_fn(model)
        kwargs.setdefault("tokenizer_path", directory / "tokenizer.json")
        dest = cls._pack_path(model) if weights is None else weights
        return cls(pack_fn(directory, dest), **kwargs)

    return from_pretrained
