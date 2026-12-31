# SPDX-License-Identifier: MIT
"""Shared Idefics3 document VLM preprocessing, tokenizer, and engine logic."""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import pathlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import bind_signatures, decode_last_error, native_call

ENGINE = "idefics3_vlm"
MAX_IMAGE_SIDE = 4096
QUANTS = {"fp16": 0, "q8": 1, "bf12": 2}
FAKE_IMAGE_TOKEN = "<fake_token_around_image>"
GLOBAL_IMAGE_TOKEN = "<global-img>"
IMAGE_TOKEN = "<image>"

_F = ctypes.POINTER(ctypes.c_float)
_I = ctypes.POINTER(ctypes.c_int)
_D = ctypes.POINTER(ctypes.c_double)
_P = ctypes.c_void_p


@dataclass(frozen=True)
class TileLayout:
    """Tiles of one image: ``rows x cols`` row-major crops followed by one global tile."""

    rows: int
    cols: int

    @property
    def n_tiles(self) -> int:
        return self.rows * self.cols + 1 if self.rows else 1


def _rescale_to_longest(h: int, w: int, longest: int) -> tuple[int, int]:
    aspect = w / h
    if w >= h:
        w = longest
        h = int(w / aspect)
        h += h % 2
    else:
        h = longest
        w = int(h * aspect)
        w += w % 2
    return max(h, 1), max(w, 1)


def _cap_side(h: int, w: int, cap: int) -> tuple[int, int]:
    aspect = w / h
    if w >= h and w > cap:
        w = cap
        h = int(w / aspect)
    elif h > w and h > cap:
        h = cap
        w = int(h * aspect)
    return max(h, 1), max(w, 1)


def _tile_multiple(h: int, w: int, tile: int) -> tuple[int, int]:
    aspect = w / h
    if w >= h:
        w = math.ceil(w / tile) * tile
        h = math.ceil(int(w / aspect) / tile) * tile
    else:
        h = math.ceil(h / tile) * tile
        w = math.ceil(int(h * aspect) / tile) * tile
    return h, w


def resized_sizes(
    h: int, w: int, longest_edge: int, tile: int
) -> tuple[int, int, int, int]:
    """Return ``(h1, w1, h2, w2)``: the longest-edge resize, then the tile-multiple resize."""
    h1, w1 = _cap_side(*_rescale_to_longest(h, w, longest_edge), MAX_IMAGE_SIDE)
    h2, w2 = _tile_multiple(h1, w1, tile)
    return h1, w1, h2, w2


def _to_rgb_image(image: Any) -> Any:
    from PIL import Image  # type: ignore[import-not-found]

    if isinstance(image, Image.Image):
        if image.mode == "RGB":
            return image
        rgba = image.convert("RGBA")
        return Image.alpha_composite(
            Image.new("RGBA", rgba.size, (255, 255, 255)), rgba
        ).convert("RGB")
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError(
            f"Expected a PIL image or uint8 [H, W, 3] array, got {arr.dtype} {arr.shape}"
        )
    return Image.fromarray(arr, mode="RGB")


def _normalize(tiles: list[np.ndarray], pre: dict[str, Any]) -> np.ndarray:
    mean = np.asarray(pre["image_mean"], dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(pre["image_std"], dtype=np.float32).reshape(3, 1, 1)
    out = []
    for t in tiles:
        x = (
            np.moveaxis(t, -1, 0).astype(np.float64) * float(pre["rescale_factor"])
        ).astype(np.float32)
        out.append((x - mean) / std)
    return np.ascontiguousarray(np.stack(out), dtype=np.float32)


def preprocess_image(image: Any, pre: dict[str, Any]) -> tuple[np.ndarray, TileLayout]:
    """Image -> normalized ``pixel_values [n_tiles, 3, tile, tile]`` float32 and its layout."""
    from PIL import Image

    img = _to_rgb_image(image)
    tile = int(pre["tile"])
    resample = Image.Resampling(int(pre["resample"]))
    h1, w1, h2, w2 = resized_sizes(
        img.height, img.width, int(pre["longest_edge"]), tile
    )
    img = img.resize((w1, h1), resample=resample)
    if not pre.get("do_image_splitting", True):
        return _normalize(
            [np.asarray(img.resize((tile, tile), resample=resample))], pre
        ), TileLayout(0, 0)
    img = img.resize((w2, h2), resample=resample)
    if h2 <= tile and w2 <= tile:
        return _normalize([np.asarray(img)], pre), TileLayout(0, 0)
    rows, cols = h2 // tile, w2 // tile
    arr = np.asarray(img)
    tiles = [
        arr[r * tile : (r + 1) * tile, c * tile : (c + 1) * tile]
        for r in range(rows)
        for c in range(cols)
    ]
    tiles.append(np.asarray(img.resize((tile, tile), resample=resample)))
    return _normalize(tiles, pre), TileLayout(rows, cols)


def image_prompt(layout: TileLayout, image_seq_len: int) -> str:
    """Text that replaces one ``<image>`` placeholder (Idefics3 processor layout)."""
    span = IMAGE_TOKEN * image_seq_len
    glob = f"{FAKE_IMAGE_TOKEN}{GLOBAL_IMAGE_TOKEN}{span}{FAKE_IMAGE_TOKEN}"
    if layout.rows == 0:
        return glob
    text = ""
    for r in range(layout.rows):
        for c in range(layout.cols):
            text += f"{FAKE_IMAGE_TOKEN}<row_{r + 1}_col_{c + 1}>{span}"
        text += "\n"
    return text + "\n" + glob


def expand_prompt(prompt: str, layouts: list[TileLayout], image_seq_len: int) -> str:
    """Replace each ``<image>`` placeholder in ``prompt`` with its tile token layout."""
    parts = prompt.split(IMAGE_TOKEN)
    if len(parts) - 1 != len(layouts):
        raise ValueError(
            f"Prompt has {len(parts) - 1} <image> placeholders for {len(layouts)} images"
        )
    out = parts[0]
    for layout, rest in zip(layouts, parts[1:]):
        out += image_prompt(layout, image_seq_len) + rest
    return out


def chat_prompt(user_text: str, n_images: int = 1) -> str:
    """granite-docling chat template for one user turn plus the assistant generation prompt."""
    return (
        f"<|start_of_role|>user<|end_of_role|>{IMAGE_TOKEN * n_images}{user_text}<|end_of_text|>\n"
        "<|start_of_role|>assistant<|end_of_role|>"
    )


class Idefics3Tokenizer:
    """``tokenizer.json`` text codec (no special tokens added; the chat template carries them)."""

    def __init__(self, tokenizer_json: str | pathlib.Path) -> None:
        from tokenizers import Tokenizer  # type: ignore[import-not-found]

        self._tok = Tokenizer.from_file(str(tokenizer_json))

    def encode(self, text: str) -> np.ndarray:
        return np.asarray(
            self._tok.encode(text, add_special_tokens=False).ids, dtype=np.int32
        )

    def decode(self, ids: Any, skip_special_tokens: bool = False) -> str:
        return str(
            self._tok.decode(
                [int(i) for i in ids], skip_special_tokens=skip_special_tokens
            )
        )


def resolve_idefics3_lib(
    lib_path: pathlib.Path | None,
    *,
    dylib_name: str,
    env_var: str,
    backend_label: str,
    pkg_file: str | os.PathLike[str],
    load_library: Callable[..., ctypes.CDLL],
) -> ctypes.CDLL:
    if lib_path is not None:
        return load_library(ENGINE, lib_path=lib_path)
    try:
        return load_library(ENGINE)
    except KeyError:
        candidates = []
        env_dir = os.environ.get(env_var)
        if env_dir:
            candidates.append(pathlib.Path(env_dir) / dylib_name)
        candidates.append(
            pathlib.Path(pkg_file).resolve().parents[1] / "_libs" / dylib_name
        )
        for cand in candidates:
            if cand.is_file():
                return load_library(ENGINE, lib_path=cand)
        raise FileNotFoundError(
            f"Native {backend_label} library {dylib_name!r} not found (set {env_var})."
        ) from None


def bind_idefics3_lib(lib: ctypes.CDLL, *, is_cuda: bool) -> ctypes.CDLL:
    create_chars = 3 if is_cuda else 4
    sigs: dict[str, tuple[list[Any], Any]] = {
        "create": ([ctypes.c_char_p] * create_chars + [ctypes.c_int], _P),
        "destroy": ([_P], None),
        "last_error": ([], ctypes.c_char_p),
        "get_info": ([_P, _I, ctypes.c_int], ctypes.c_int),
        "bf12_stats": ([_P, _I], ctypes.c_int),
        "encode_images": ([_P, _F, ctypes.c_int, _F, _F, ctypes.c_int, _D], ctypes.c_int),
        "clear_images": ([_P], ctypes.c_int),
        "prefill": (
            [_P, _I, ctypes.c_int, ctypes.c_int, _F, _F, ctypes.c_int, _D],
            ctypes.c_int,
        ),
        "step": ([_P, ctypes.c_int, ctypes.c_int, _F], ctypes.c_int),
        "last_logits": ([_P, _F], ctypes.c_int),
        "generate": (
            [
                _P,
                ctypes.c_int,
                ctypes.c_int,
                _I,
                _F,
                ctypes.c_ulonglong,
                _I,
                ctypes.c_int,
                _I,
                _I,
                _D,
            ],
            ctypes.c_int,
        ),
    }
    if is_cuda:
        sigs.update(
            {
                "set_positions": ([_P, _I, ctypes.c_int], ctypes.c_int),
                "batch_begin": ([_P, ctypes.c_int, ctypes.c_int], ctypes.c_int),
                "batch_row": ([_P, ctypes.c_int], ctypes.c_int),
                "batch_generate": (
                    [_P, _I, _I, ctypes.c_int, _I, ctypes.c_int, _I, _D],
                    ctypes.c_int,
                ),
            }
        )
    bind_signatures(lib, "tf_idefics3_vlm", sigs)
    if is_cuda:
        device_encode = getattr(lib, "tf_idefics3_vlm_encode_images_device", None)
        if device_encode is not None:
            device_encode.argtypes = [
                _P,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_size_t,
                _D,
            ]
            device_encode.restype = ctypes.c_int
    return lib


def _fptr(a: np.ndarray | None) -> Any:
    return a.ctypes.data_as(_F) if a is not None else None


def _iptr(a: np.ndarray) -> Any:
    return a.ctypes.data_as(_I)


def _quant_code(quant: str) -> int:
    if quant not in QUANTS:
        raise ValueError(f"quant must be one of {sorted(QUANTS)}, got {quant!r}")
    return QUANTS[quant]


@dataclass(frozen=True)
class SampleConfig:
    """Decode policy; ``do_sample=False`` is greedy (first index on ties)."""

    do_sample: bool = False
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.do_sample and not (
            self.temperature > 0.0 and 0.0 < self.top_p <= 1.0 and self.top_k >= 0
        ):
            raise ValueError(
                "Sampling needs temperature > 0, 0 < top_p <= 1 and top_k >= 0"
            )


def init_idefics3_info(self: Any, tokenizer_json: str | pathlib.Path | None) -> None:
    info = np.zeros(12, np.int32)
    self._lib.tf_idefics3_vlm_get_info(self._handle, _iptr(info), 12)
    self.tile = int(info[2])
    self.dim = int(info[5])
    self.vocab = int(info[10])
    self.max_ctx = int(info[11])
    self.image_seq_len = int(self.config["image_seq_len"])
    self.image_token_id = int(self.config["image_token_id"])
    self.eos_token_id = int(self.config["eos_token_id"])
    self.tokenizer = Idefics3Tokenizer(tokenizer_json) if tokenizer_json else None
    self.last_ms = {}


def _error(self: Any) -> str:
    return decode_last_error(self._lib, "tf_idefics3_vlm_last_error", "unknown")


def _check(self: Any, rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{what} failed: {self._error()}")


@native_call
def encode_images_cuda(
    self: Any, pixel_values: np.ndarray, return_vision: bool = False
) -> dict[str, np.ndarray]:
    """Run vision + connector on ``[n_tiles, 3, tile, tile]``; rows stay on the GPU for prefill."""
    return _encode_images_impl(self, pixel_values, return_vision, 0)


@native_call
def encode_images_metal(
    self: Any,
    pixel_values: np.ndarray,
    return_vision: bool = False,
    interactive: bool = False,
) -> dict[str, np.ndarray]:
    """Run vision + connector on ``[n_tiles, 3, tile, tile]``; rows stay on the GPU for prefill."""
    return _encode_images_impl(self, pixel_values, return_vision, int(interactive))


def _encode_images_impl(
    self: Any, pixel_values: np.ndarray, return_vision: bool, interactive: int
) -> dict[str, np.ndarray]:
    pv = np.ascontiguousarray(pixel_values, dtype=np.float32)
    if pv.ndim != 4 or pv.shape[1:] != (3, self.tile, self.tile):
        raise ValueError(
            f"Expected [n_tiles, 3, {self.tile}, {self.tile}], got {pv.shape}"
        )
    n = pv.shape[0]
    embeds = np.zeros((n * self.image_seq_len, self.dim), np.float32)
    n_patch = (self.tile // int(self.config["vision"]["patch_size"])) ** 2
    vis = (
        np.zeros((n, n_patch, int(self.config["vision"]["hidden_size"])), np.float32)
        if return_vision
        else None
    )
    ms = ctypes.c_double()
    rc = self._lib.tf_idefics3_vlm_encode_images(
        self._handle,
        _fptr(pv),
        n,
        _fptr(vis),
        _fptr(embeds),
        interactive,
        ctypes.byref(ms),
    )
    self._check(rc, "encode_images")
    self.last_ms["vision"] = ms.value
    out = {"image_embeds": embeds}
    if vis is not None:
        out["vision_hidden"] = vis
    return out


@native_call
def clear_images(self: Any) -> None:
    self._check(self._lib.tf_idefics3_vlm_clear_images(self._handle), "clear_images")


@native_call
def prefill_cuda(
    self: Any, input_ids: Any, stop_layer: int = -1, return_hidden: bool = False
) -> dict[str, np.ndarray]:
    """Fill the KV cache with ``input_ids``; returns last-row logits (and residual rows)."""
    return _prefill_impl(self, input_ids, stop_layer, return_hidden, 0)


@native_call
def prefill_metal(
    self: Any,
    input_ids: Any,
    stop_layer: int = -1,
    return_hidden: bool = False,
    interactive: bool = False,
) -> dict[str, np.ndarray]:
    """Fill the KV cache with ``input_ids``; returns last-row logits (and residual rows)."""
    return _prefill_impl(self, input_ids, stop_layer, return_hidden, int(interactive))


def _prefill_impl(
    self: Any, input_ids: Any, stop_layer: int, return_hidden: bool, interactive: int
) -> dict[str, np.ndarray]:
    ids = np.ascontiguousarray(np.asarray(input_ids, dtype=np.int32).ravel())
    if ids.size == 0 or ids.size > self.max_ctx:
        raise ValueError(f"Prompt length {ids.size} must be in [1, {self.max_ctx}]")
    logits = np.zeros(self.vocab, np.float32) if stop_layer < 0 else None
    hidden = np.zeros((ids.size, self.dim), np.float32) if return_hidden else None
    ms = ctypes.c_double()
    rc = self._lib.tf_idefics3_vlm_prefill(
        self._handle,
        _iptr(ids),
        ids.size,
        int(stop_layer),
        _fptr(logits),
        _fptr(hidden),
        interactive,
        ctypes.byref(ms),
    )
    self._check(rc, "prefill")
    self.last_ms["prefill"] = ms.value
    out: dict[str, np.ndarray] = {}
    if logits is not None:
        out["logits"] = logits
    if hidden is not None:
        out["hidden"] = hidden
    return out


@native_call
def step(self: Any, token: int, quant: str = "fp16") -> np.ndarray:
    """Teacher-forced decode step: feed ``token`` at the next position, return its logits."""
    logits = np.zeros(self.vocab, np.float32)
    rc = self._lib.tf_idefics3_vlm_step(
        self._handle, int(token), _quant_code(quant), _fptr(logits)
    )
    self._check(rc, "step")
    return logits


def _make_decode_fn(backend: str) -> Any:
    if backend == "cuda":
        @native_call
        def decode_cuda(
            self: Any,
            max_new_tokens: int,
            quant: str = "fp16",
            sample: SampleConfig | None = None,
            eos_ids: tuple[int, ...] | None = None,
            use_graph: bool = True,
        ) -> np.ndarray:
            return _decode_impl(self, max_new_tokens, quant, sample, eos_ids, 0, int(use_graph))

        return decode_cuda

    @native_call
    def decode_metal(
        self: Any,
        max_new_tokens: int,
        quant: str = "fp16",
        sample: SampleConfig | None = None,
        eos_ids: tuple[int, ...] | None = None,
        steps_per_cb: int = 16,
        interactive: bool = False,
    ) -> np.ndarray:
        return _decode_impl(
            self,
            max_new_tokens,
            quant,
            sample,
            eos_ids,
            int(steps_per_cb),
            int(interactive),
        )

    return decode_metal


decode_cuda = _make_decode_fn("cuda")
decode_metal = _make_decode_fn("metal")


def _decode_impl(
    self: Any,
    max_new_tokens: int,
    quant: str,
    sample: SampleConfig | None,
    eos_ids: tuple[int, ...] | None,
    flag2: int,
    flag3: int,
) -> np.ndarray:
    sc = sample or SampleConfig()
    eos = np.asarray(eos_ids if eos_ids is not None else (self.eos_token_id,), np.int32)
    if eos.size > 4:
        raise ValueError("At most 4 EOS ids are supported")
    cfg = np.asarray([int(sc.do_sample), int(sc.top_k), flag2, flag3], np.int32)
    fp = np.asarray([sc.temperature, sc.top_p], np.float32)
    out = np.zeros(max(int(max_new_tokens), 1), np.int32)
    n = ctypes.c_int()
    ms = ctypes.c_double()
    rc = self._lib.tf_idefics3_vlm_generate(
        self._handle,
        int(max_new_tokens),
        _quant_code(quant),
        _iptr(cfg),
        _fptr(fp),
        ctypes.c_ulonglong(int(sc.seed) & 0xFFFFFFFFFFFFFFFF),
        _iptr(eos),
        int(eos.size),
        _iptr(out),
        ctypes.byref(n),
        ctypes.byref(ms),
    )
    self._check(rc, "generate")
    self.last_ms["decode"] = ms.value
    return out[: n.value].copy()


@native_call
def last_logits(self: Any) -> np.ndarray:
    """Logits of the most recently decoded position (prefill, step or decode)."""
    logits = np.zeros(self.vocab, np.float32)
    self._check(
        self._lib.tf_idefics3_vlm_last_logits(self._handle, _fptr(logits)),
        "last_logits",
    )
    return logits


@native_call
def bf12_stats(self: Any) -> dict[str, int]:
    out = np.zeros(3, np.int32)
    self._check(
        self._lib.tf_idefics3_vlm_bf12_stats(self._handle, _iptr(out)), "bf12_stats"
    )
    return {"packed": int(out[0]), "total": int(out[1]), "escapes": int(out[2])}


def _generate_ids_common(
    self: Any,
    input_ids: Any,
    pixel_values: np.ndarray | None,
    max_new_tokens: int,
    quant: str,
    sample: SampleConfig | None,
    eos_ids: tuple[int, ...] | None,
    extra_enc_prefill: dict[str, Any],
    extra_decode: dict[str, Any],
) -> np.ndarray:
    if pixel_values is not None:
        self.encode_images(pixel_values, **extra_enc_prefill)
    else:
        self.clear_images()
    self.prefill(input_ids, **extra_enc_prefill)
    return self.decode(
        max_new_tokens,
        quant=quant,
        sample=sample,
        eos_ids=eos_ids,
        **extra_decode,
    )


def _make_generate_ids(backend: str) -> Any:
    if backend == "cuda":
        @native_call
        def generate_ids_cuda(
            self: Any,
            input_ids: Any,
            pixel_values: np.ndarray | None,
            max_new_tokens: int = 512,
            quant: str = "fp16",
            sample: SampleConfig | None = None,
            eos_ids: tuple[int, ...] | None = None,
            use_graph: bool = True,
        ) -> np.ndarray:
            return _generate_ids_common(
                self, input_ids, pixel_values, max_new_tokens, quant, sample, eos_ids,
                {}, {"use_graph": use_graph},
            )

        return generate_ids_cuda

    @native_call
    def generate_ids_metal(
        self: Any,
        input_ids: Any,
        pixel_values: np.ndarray | None,
        max_new_tokens: int = 512,
        quant: str = "fp16",
        sample: SampleConfig | None = None,
        eos_ids: tuple[int, ...] | None = None,
        interactive: bool = False,
    ) -> np.ndarray:
        return _generate_ids_common(
            self, input_ids, pixel_values, max_new_tokens, quant, sample, eos_ids,
            {"interactive": interactive}, {"interactive": interactive},
        )

    return generate_ids_metal


generate_ids_cuda = _make_generate_ids("cuda")
generate_ids_metal = _make_generate_ids("metal")


def build_inputs(
    self: Any, images: list[Any], prompt: str
) -> tuple[np.ndarray, np.ndarray | None]:
    """Chat prompt with ``<image>`` placeholders + images -> (input_ids, pixel_values)."""
    if self.tokenizer is None:
        raise RuntimeError(
            "No tokenizer.json was given; pass input_ids to generate_ids instead"
        )
    tiles, layouts = [], []
    for image in images:
        pv, layout = preprocess_image(image, self.preprocessor)
        tiles.append(pv)
        layouts.append(layout)
    ids = self.tokenizer.encode(expand_prompt(prompt, layouts, self.image_seq_len))
    return ids, (np.concatenate(tiles) if tiles else None)


def generate(
    self: Any,
    image: Any,
    user_text: str = "Convert this page to docling.",
    max_new_tokens: int = 4096,
    quant: str = "fp16",
    sample: SampleConfig | None = None,
) -> str:
    """One page image + instruction -> generated text (DocTags for granite-docling)."""
    ids, pv = self.build_inputs([image], chat_prompt(user_text))
    budget = min(int(max_new_tokens), self.max_ctx - int(ids.size))
    if budget <= 0:
        raise ValueError(
            f"Prompt of {ids.size} tokens leaves no room in max_ctx={self.max_ctx}"
        )
    out = self.generate_ids(ids, pv, max_new_tokens=budget, quant=quant, sample=sample)
    if out.size and int(out[-1]) == self.eos_token_id:
        out = out[:-1]
    if self.tokenizer is None:
        raise RuntimeError("No tokenizer available to decode the output")
    return self.tokenizer.decode(out)


COMMON_METHODS: dict[str, Any] = {
    "_error": _error,
    "_check": _check,
    "clear_images": clear_images,
    "step": step,
    "last_logits": last_logits,
    "bf12_stats": bf12_stats,
    "build_inputs": build_inputs,
    "generate": generate,
}
CUDA_METHODS: dict[str, Any] = {
    **COMMON_METHODS,
    "encode_images": encode_images_cuda,
    "prefill": prefill_cuda,
    "decode": decode_cuda,
    "generate_ids": generate_ids_cuda,
}
METAL_METHODS: dict[str, Any] = {
    **COMMON_METHODS,
    "encode_images": encode_images_metal,
    "prefill": prefill_metal,
    "decode": decode_metal,
    "generate_ids": generate_ids_metal,
}


def run_cli_main(engine_cls: type[Any], description: str) -> None:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("image", help="Page image path")
    ap.add_argument("--model", default="ibm-granite/granite-docling-258M")
    ap.add_argument("--prompt", default="Convert this page to docling.")
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--quant", choices=sorted(QUANTS), default="fp16")
    args = ap.parse_args()
    from PIL import Image

    eng = engine_cls.from_pretrained(args.model)
    with Image.open(args.image) as im:
        text = eng.generate(
            im, args.prompt, max_new_tokens=args.max_new_tokens, quant=args.quant
        )
    print(text)
    eng.close()


def make_idefics3_from_pretrained(
    packer_module: str, default_cache_dir_fn: Any
) -> Any:
    @classmethod
    def from_pretrained(
        cls: type[Any],
        model_id_or_dir: str | pathlib.Path,
        cache_dir: str | pathlib.Path | None = None,
        max_ctx: int = 4096,
    ) -> Any:
        import importlib

        packer = importlib.import_module(packer_module)
        model_dir = packer.resolve_model_dir(str(model_id_or_dir))
        slug = str(model_id_or_dir).strip("/").replace("/", "__")
        cdir = pathlib.Path(cache_dir) if cache_dir else default_cache_dir_fn(ENGINE)
        tfw = packer.pack_idefics3_vlm_weights(str(model_id_or_dir), cdir / f"{slug}.tfw")
        tok = model_dir / "tokenizer.json"
        return cls(tfw, max_ctx=max_ctx, tokenizer_json=tok if tok.is_file() else None)

    return from_pretrained
