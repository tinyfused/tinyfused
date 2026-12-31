# SPDX-License-Identifier: MIT
"""Pack a Nemotron Parse checkpoint without importing PyTorch."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import mmap
import re
import struct
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._tfw import (
    TfwWriter,
    cache_is_fresh,
    default_cache_dir,
    tfw_sidecar_path,
)

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "tfw_nemotron_parse"

PACKER_FORMAT = "tfw_nemotron_parse"
_RADIO = "encoder.model_encoder.radio_model."
_VISION = _RADIO + "model."
_MEAN = (0.48145466, 0.4578275, 0.40821073)
_STD = (0.26862954, 0.26130258, 0.27577711)


class _Weights:
    def __init__(self, data: mmap.mmap) -> None:
        self.data = data
        size = struct.unpack_from("<Q", data)[0] if len(data) >= 8 else 0
        self.start = 8 + size
        if not 0 < size <= min(len(data) - 8, 100_000_000):
            raise ValueError("Invalid safetensors header size")
        self.header: dict[str, Any] = json.loads(data[8 : self.start].decode("utf-8"))
        if not isinstance(self.header, dict):
            raise ValueError("Safetensors header must be an object")

    def get(self, name: str, shape: tuple[int, ...], dtype: str = "F32") -> Any:
        entry = self.header[name]
        types = {"F32": "<f4", "F16": "<f2", "BF16": "<u2", "I64": "<i8"}
        kind = entry["dtype"]
        if tuple(entry["shape"]) != shape or kind not in (
            ("I64",) if dtype == "I64" else ("F32", "F16", "BF16")
        ):
            raise ValueError(f"Unexpected checkpoint tensor {name!r}: {entry}")
        np_dtype = np.dtype(types[kind])
        start, end = entry["data_offsets"]
        count = math.prod(shape)
        if (
            not 0 <= start <= end <= len(self.data) - self.start
            or end - start != count * np_dtype.itemsize
        ):
            raise ValueError(f"Invalid safetensors span for {name!r}")
        view = np.frombuffer(
            self.data, dtype=np_dtype, count=count, offset=self.start + start
        )
        if kind == "BF16":
            return (view.astype(np.uint32) << 16).view(np.float32).reshape(shape)
        return view.astype("<i8" if dtype == "I64" else "<f4").reshape(shape)


def _geometry(raw: dict[str, Any], prep: dict[str, Any], w: _Weights) -> dict[str, Any]:
    decoder = raw["decoder"]
    vision = raw["encoder"]
    if (
        raw.get("model_type") != "nemotron_parse"
        or raw.get("tie_word_embeddings") is not True
        or vision.get("processor_normalizes") is not True
        or vision["args"].get("model_norm", False)
        or decoder.get("activation_function") != "gelu"
        or decoder.get("scale_embedding") is not True
    ):
        raise ValueError("Unsupported Nemotron Parse configuration")
    height, width = raw["image_size"]
    size = prep.get("size", {})
    page = size.get("longest_edge", prep.get("final_size", [height, width]))
    if list(page) != [height, width] or prep.get("do_normalize", True) is not True:
        raise ValueError(
            "Image processor geometry or normalization differs from the model"
        )
    patch = vision["patch_size"]
    cls, vd = w.header[_VISION + "patch_generator.cls_token.token"]["shape"]
    f = w.header[_VISION + "blocks.0.mlp.fc1.weight"]["shape"][0]
    dims = {
        "height": height,
        "width": width,
        "patch": patch,
        "cls": cls,
        "vision_dim": vd,
        "vision_ffn": f,
        "vision_layers": sum(
            bool(re.fullmatch(re.escape(_VISION) + r"blocks\.[0-9]+\.norm1\.weight", k))
            for k in w.header
        ),
        "dim": decoder["d_model"],
        "ffn": decoder["decoder_ffn_dim"],
        "layers": decoder["decoder_layers"],
        "heads": decoder["decoder_attention_heads"],
        "vocab": decoder["vocab_size"],
        "max_context": raw["max_sequence_length"],
        "eos": raw["eos_token_id"],
        "start": raw["decoder_start_token_id"],
    }
    if any(
        type(x) is not int or x <= 0
        for k, x in dims.items()
        if k not in ("eos", "start")
    ):
        raise ValueError("Invalid positive integer in model geometry")
    if (
        height % patch
        or width % (4 * patch)
        or vd % 80
        or dims["dim"] != 64 * dims["heads"]
        or dims["ffn"] % 32
        or not 0 <= dims["eos"] < dims["vocab"]
        or not 0 <= dims["start"] < dims["vocab"]
    ):
        raise ValueError("Unsupported model geometry")
    return dims


def _linear(
    w: _Weights,
    source: str,
    dest: str,
    n: int,
    k: int,
    *,
    bias: bool = True,
    q8: bool = False,
) -> Iterator[tuple[str, Any]]:
    matrix = w.get(source + ".weight", (n, k))
    yield dest + ".w", matrix.astype("<f2")
    if bias:
        yield dest + ".b", w.get(source + ".bias", (n,))
    if q8:
        yield from _quantize(dest, matrix)


def _quantize(dest: str, matrix: Any) -> Iterator[tuple[str, Any]]:
    n, k = matrix.shape
    q = np.empty((n, k), dtype=np.int8)
    scales = np.empty((n, k // 32), dtype="<f2")
    for start in range(0, n, 256):
        block = matrix[start : start + 256].reshape(-1, k // 32, 32)
        scale = (np.max(np.abs(block), axis=2) / np.float32(127)).astype("<f2")
        divisor = np.where(scale > 0, scale, np.float16(1)).astype("<f4")
        q[start : start + len(block)] = np.clip(
            np.rint(block / divisor[:, :, None]),
            -127,
            127,
        ).reshape(-1, k)
        scales[start : start + len(block)] = scale
    yield dest + ".q", q
    yield dest + ".s", scales


def _norm(w: _Weights, source: str, dest: str, dim: int) -> Iterator[tuple[str, Any]]:
    yield dest + ".w", w.get(source + ".weight", (dim,))
    yield dest + ".b", w.get(source + ".bias", (dim,))


def _position_grid(pos: Any, source: int, h: int, w: int) -> Any:
    # CPE evaluation resizes to a square using align_corners=True, then
    # takes the upper-left window. For the shipped page the resize is an identity.
    edge = max(h, w)
    if edge == source:
        return pos[:h, :w]
    coords = np.arange(edge, dtype="<f4") * np.float32((source - 1) / max(1, edge - 1))
    low = np.floor(coords).astype(np.intp)
    high = np.minimum(low + 1, source - 1)
    fraction = (coords - low).astype("<f4")
    x = fraction[None, :w, None]
    y = fraction[:h, None, None]
    top = (
        pos[low[:h, None], low[None, :w]] * (1 - x)
        + pos[low[:h, None], high[None, :w]] * x
    )
    bottom = (
        pos[high[:h, None], low[None, :w]] * (1 - x)
        + pos[high[:h, None], high[None, :w]] * x
    )
    return top * (1 - y) + bottom * y


def _tensors(w: _Weights, c: dict[str, Any], summary: Any) -> Iterator[tuple[str, Any]]:
    v, f, d = c["vision_dim"], c["vision_ffn"], c["dim"]
    patch = c["patch"]
    pg = _VISION + "patch_generator."
    yield from _linear(w, pg + "embedder", "patch", v, 3 * patch * patch, bias=False)
    yield "cls", w.get(pg + "cls_token.token", (c["cls"], v))
    edge = math.isqrt(w.header[pg + "pos_embed"]["shape"][1])
    pos = w.get(pg + "pos_embed", (1, edge * edge, v)).reshape(edge, edge, v)
    yield (
        "pos",
        _position_grid(pos, edge, c["height"] // patch, c["width"] // patch).reshape(
            -1, v
        ),
    )
    for i in range(c["vision_layers"]):
        src, dst = f"{_VISION}blocks.{i}.", f"v.{i}."
        yield from _norm(w, src + "norm1", dst + "ln1", v)
        yield from _norm(w, src + "norm2", dst + "ln2", v)
        for key, name, n, k in (
            ("attn.qkv", "qkv", 3 * v, v),
            ("attn.proj", "out", v, v),
            ("mlp.fc1", "up", f, v),
            ("mlp.fc2", "down", v, f),
        ):
            yield from _linear(w, src + key, dst + name, n, k)
    yield (
        "conv1.w",
        w.get("encoder.conv1.weight", (d, v, 1)).reshape(d, v).astype("<f2"),
    )
    yield "conv1.b", w.get("encoder.conv1.bias", (d,))
    yield (
        "conv2.w",
        w.get("encoder.conv2.weight", (d, d, 1, 4))
        .transpose(0, 3, 1, 2)
        .reshape(d, 4 * d)
        .astype("<f2"),
    )
    yield from _linear(w, "encoder.sum_proj", "summary", d, len(summary) * v)
    for i in range(1, 4):
        yield from _norm(w, f"encoder.layer_norm{i}", f"neck{i}", d)
    yield "summary_indices", summary.astype("<i4")
    yield from _linear(
        w, "decoder.embed_tokens", "embed", c["vocab"], d, bias=False, q8=True
    )
    yield from _norm(w, "decoder.layernorm_embedding", "embed_ln", d)
    yield from _norm(w, "decoder.layer_norm", "final_ln", d)
    for i in range(c["layers"]):
        src, dst = f"decoder.layers.{i}.", f"d.{i}."
        for upstream, name in (
            ("self_attn_layer_norm", "ln1"),
            ("encoder_attn_layer_norm", "ln2"),
            ("final_layer_norm", "ln3"),
        ):
            yield from _norm(w, src + upstream, dst + name, d)
        for attention, name, parts in (
            ("self_attn", "qkv", "qkv"),
            ("encoder_attn", "kv", "kv"),
        ):
            prefix = src + attention + "."
            fused = np.concatenate(
                [w.get(prefix + p + "_proj.weight", (d, d)) for p in parts]
            )
            yield dst + name + ".w", fused.astype("<f2")
            yield (
                dst + name + ".b",
                np.concatenate([w.get(prefix + p + "_proj.bias", (d,)) for p in parts]),
            )
            if name == "qkv":
                yield from _quantize(dst + name, fused)
        for upstream, name, n, k in (
            ("self_attn.out_proj", "self_out", d, d),
            ("encoder_attn.q_proj", "cross_q", d, d),
            ("encoder_attn.out_proj", "cross_out", d, d),
            ("fc1", "up", c["ffn"], d),
            ("fc2", "down", d, c["ffn"]),
        ):
            yield from _linear(w, src + upstream, dst + name, n, k, q8=True)


def resolve_model_dir(model: str | Path) -> Path:
    local = Path(model).expanduser()
    if local.is_dir():
        return local
    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
    except ImportError as exc:
        raise FileNotFoundError(
            f"Checkpoint directory {model!r} does not exist"
        ) from exc
    return Path(
        snapshot_download(
            repo_id=str(model),
            allow_patterns=[
                "config.json",
                "model.safetensors",
                "preprocessor_config.json",
                "tokenizer.json",
            ],
        )
    )


def _signature(sources: list[Path]) -> str:
    # Use content instead of inode timestamps so independently downloaded
    # checkpoints produce identical sidecars on both machines.
    digest = hashlib.sha256(PACK_VERSION.encode())
    for source in sources:
        digest.update(source.name.encode("utf-8") + b"\0")
        with source.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def pack_nemotron_parse_weights(
    model: str | Path,
    out_tfw_path: str | Path,
    *,
    force: bool = False,
) -> Path:
    directory = resolve_model_dir(model)
    config, prep, weights = (
        directory / n
        for n in ("config.json", "preprocessor_config.json", "model.safetensors")
    )
    dest = Path(out_tfw_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.with_suffix(dest.suffix + ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sig = _signature([config, prep, weights])
        if not force and cache_is_fresh(tfw_sidecar_path(dest), sig, dest):
            return dest
        processor = json.loads(prep.read_text(encoding="utf-8"))
        raw = json.loads(config.read_text(encoding="utf-8"))
        with (
            weights.open("rb") as stream,
            mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data,
        ):
            w = _Weights(data)
            c = _geometry(raw, processor, w)
            name = _RADIO + "summary_idxs"
            summary = w.get(name, tuple(w.header[name]["shape"]), "I64")
            if (
                summary.ndim != 1
                or not 0 < len(summary) <= c["cls"]
                or np.any(summary < 0)
                or np.any(summary >= c["cls"])
            ):
                raise ValueError("Invalid RADIO summary indices")
            c["summary"] = len(summary)
            mean = processor.get("image_mean", _MEAN)
            std = processor.get("image_std", _STD)
            if (
                len(mean) != 3
                or len(std) != 3
                or not all(math.isfinite(x) for x in (*mean, *std))
                or min(std) <= 0
            ):
                raise ValueError("Invalid image normalization")
            writer = TfwWriter(dest)
            try:
                for key, arr in _tensors(w, c, summary):
                    writer.write_tensor(key, arr)
            except BaseException as exc:
                writer._out.__exit__(type(exc), exc, exc.__traceback__)
                raise
            return writer.finish(
                {
                    "format": PACKER_FORMAT,
                    "config": c,
                    "source_signature": sig,
                    "preprocessor": {"image_mean": list(mean), "image_std": list(std)},
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("-o", "--out", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    dest = args.out or default_cache_dir("nemotron_parse") / (
        args.model.strip("/").replace("/", "__") + ".tfw"
    )
    print(pack_nemotron_parse_weights(args.model, dest, force=args.force))


if __name__ == "__main__":
    main()
