# SPDX-License-Identifier: MIT
"""Pack VieNeu Turbo and MOSS Nano into the shared Metal/CUDA weight layout."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import mmap
import os
import struct
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np  # type: ignore[import-not-found]

from ._common import unique_json_pairs as _unique_pairs
from ._tfw import (
    TfwWriter,
    cache_is_fresh,
    default_cache_dir,
    tfw_sidecar_path,
    validate_tfw,
)

PACKER_FORMAT = "tfw_vieneu_tts"
MODEL_ID = "pnnbao-ump/VieNeu-TTS-" + "v" + str(3) + "-Turbo"
CODEC_ID = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano"
BUNDLE = "gguf/vieneu-" + "v" + str(3) + "-turbo-bf16.gguf"
# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "vieneu-turbo-fp32-codec"

CODEC_STAGES = ((192, 768, 4), (384, 768, 2), (384, 768, 2), (384, 240, 4))
FLOAT_TYPES = {"F32": "<f4", "F16": "<f2", "BF16": "<u2"}
GGUF_TYPES = {0: "F32", 1: "F16", 30: "BF16"}
GGUF_SCALARS = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}
Shape = tuple[int, ...]


@dataclass(frozen=True)
class Tensor:
    shape: Shape
    dtype: str
    offset: int

    @property
    def size(self) -> int:
        return math.prod(self.shape) * (4 if self.dtype == "F32" else 2)


class Checkpoint:
    def __init__(self, path: Path) -> None:
        self.tensors: dict[str, Tensor] = {}
        self.metadata: dict[str, Any] = {}
        with path.open("rb") as file:
            size = os.fstat(file.fileno()).st_size
            if file.read(4) == b"GGUF":
                self._gguf(file, size)
            else:
                file.seek(0)
                self._safetensors(file, size)
            end = 0
            for name, info in sorted(
                self.tensors.items(), key=lambda pair: pair[1].offset
            ):
                if info.offset < end or info.offset + info.size > size:
                    raise ValueError(
                        f"Overlapping or truncated tensor {name!r} in {path}"
                    )
                end = info.offset + info.size
            self._data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)

    def close(self) -> None:
        self._data.close()

    def get(self, name: str) -> Any:
        info = self.tensors[name]
        data = np.frombuffer(
            self._data,
            dtype=FLOAT_TYPES[info.dtype],
            count=math.prod(info.shape),
            offset=info.offset,
        )
        if info.dtype == "BF16":
            return (data.astype("<u4") << 16).view("<f4").reshape(info.shape)
        return data.astype("<f4").reshape(info.shape)

    def _safetensors(self, file: BinaryIO, size: int) -> None:
        length = _number(file, "Q")
        if not 0 < length <= min(size - 8, 64 << 20):
            raise ValueError("Invalid safetensors header length")
        header = _json(_read(file, length))
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(entry, dict):
                raise ValueError(f"Invalid safetensors tensor {name!r}")
            dtype = entry.get("dtype")
            shape = entry.get("shape")
            offsets = entry.get("data_offsets")
            if (
                not isinstance(dtype, str)
                or dtype not in FLOAT_TYPES
                or not isinstance(shape, list)
                or any(type(d) is not int or d <= 0 for d in shape)
                or not isinstance(offsets, list)
                or len(offsets) != 2
                or any(type(o) is not int or o < 0 for o in offsets)
            ):
                raise ValueError(f"Invalid safetensors tensor {name!r}")
            info = Tensor(tuple(shape), dtype, 8 + length + offsets[0])
            if info.size != offsets[1] - offsets[0]:
                raise ValueError(f"Invalid safetensors byte count for {name!r}")
            self.tensors[name] = info

    def _gguf_read_metadata(self, file: BinaryIO, count: int, n_meta: int) -> tuple[list[str] | None, int]:
        for _ in range(n_meta):
            key = _string(file)
            if key in self.metadata:
                raise ValueError(f"Duplicate GGUF metadata key {key!r}")
            self.metadata[key] = _value(file, _number(file, "I"))
            if file.tell() > 64 << 20:
                raise ValueError("Oversized GGUF metadata section")
        aliases = self.metadata.get("audiocpp.tensor_names")
        if aliases is not None and (
            not isinstance(aliases, list)
            or len(aliases) != count
            or any(not isinstance(alias, str) for alias in aliases)
        ):
            raise ValueError("Invalid GGUF tensor aliases")
        alignment = self.metadata.get("general.alignment", 32)
        if type(alignment) is not int or not 1 <= alignment <= 4096 or alignment & (alignment - 1):
            raise ValueError("Invalid GGUF alignment")
        return aliases, alignment

    def _gguf_read_tensors(
        self, file: BinaryIO, count: int, aliases: list[str] | None, alignment: int
    ) -> None:
        for index in range(count):
            key, rank = _string(file), _number(file, "I")
            if not 1 <= rank <= 4:
                raise ValueError(f"Invalid GGUF rank for {key!r}")
            # GGML dimensions list the contiguous axis first. Reversing recovers C-order shape.
            shape = tuple(_number(file, "Q") for _ in range(rank))[::-1]
            dtype = GGUF_TYPES.get(_number(file, "I"))
            offset = _number(file, "Q")
            if aliases is not None:
                name = aliases[index]
                if key != name and key != f"_audiocpp.{index}":
                    raise ValueError(f"Unexpected GGUF alias for {key!r}")
            else:
                name = key
            if name in self.tensors or not all(shape) or dtype is None or offset % alignment:
                raise ValueError(f"Invalid or unsupported GGUF tensor {name!r}")
            self.tensors[name] = Tensor(shape, dtype, offset)

    def _gguf(self, file: BinaryIO, size: int) -> None:
        if _number(file, "I") != 3:
            raise ValueError("Expected little-endian GGUF version 3")
        count, n_meta = _number(file, "Q"), _number(file, "Q")
        if not 0 < count <= 16384 or n_meta > 4096:
            raise ValueError("Invalid GGUF directory size")
        aliases, alignment = self._gguf_read_metadata(file, count, n_meta)
        self._gguf_read_tensors(file, count, aliases, alignment)
        start = (file.tell() + alignment - 1) & -alignment
        if start >= size:
            raise ValueError("Missing GGUF tensor data")
        for name, info in self.tensors.items():
            self.tensors[name] = Tensor(info.shape, info.dtype, start + info.offset)
        ranks = self.metadata.get("audiocpp.tensor_ranks")
        shapes = self.metadata.get("audiocpp.tensor_shapes")
        if ranks is not None and ranks != [len(t.shape) for t in self.tensors.values()]:
            raise ValueError("GGUF rank metadata disagrees with tensor directory")
        if shapes is not None and shapes != [d for t in self.tensors.values() for d in t.shape]:
            raise ValueError("GGUF shape metadata disagrees with tensor directory")

    def config(self, name: str) -> dict[str, Any]:
        names = self.metadata.get("audiocpp.embedded_files.names")
        offsets = self.metadata.get("audiocpp.embedded_files.offsets")
        data = self.metadata.get("audiocpp.embedded_files.data")
        if (
            not isinstance(names, list)
            or not isinstance(offsets, list)
            or not isinstance(data, bytes)
            or len(offsets) != len(names) + 1
            or names.count(name) != 1
        ):
            raise ValueError(f"GGUF missing embedded {name}")
        i = names.index(name)
        start, end = offsets[i : i + 2]
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= len(data)
        ):
            raise ValueError(f"Invalid GGUF embedded file range for {name}")
        return _json(data[start:end])


def _read(file: BinaryIO, size: int) -> bytes:
    data = file.read(size)
    if len(data) != size:
        raise ValueError("Truncated checkpoint header")
    return data


def _number(file: BinaryIO, fmt: str) -> int:
    return int(struct.unpack("<" + fmt, _read(file, struct.calcsize("<" + fmt)))[0])


def _string(file: BinaryIO) -> str:
    length = _number(file, "Q")
    if length > 16 << 20:
        raise ValueError("Oversized GGUF string")
    return _read(file, length).decode("utf-8")


def _value(file: BinaryIO, kind: int) -> Any:
    if kind == 8:
        return _string(file)
    if kind == 9:
        item, count = _number(file, "I"), _number(file, "Q")
        if count > 1 << 20 or item not in (*GGUF_SCALARS, 8):
            raise ValueError("Invalid GGUF metadata array")
        if item == 0:
            return _read(file, count)
        return [_value(file, item) for _ in range(count)]
    fmt = GGUF_SCALARS.get(kind)
    if fmt is None:
        raise ValueError(f"Unsupported GGUF metadata type {kind}")
    fmt = "<" + fmt
    return struct.unpack(fmt, _read(file, struct.calcsize(fmt)))[0]


def _json(data: str | bytes) -> dict[str, Any]:
    if isinstance(data, bytes):
        data = data.decode("utf-8")
    obj = json.loads(data, object_pairs_hook=_unique_pairs)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    return obj


def _config(config: dict[str, Any], codec: dict[str, Any]) -> tuple[int, bool, int]:
    for key, expected in {
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "num_key_value_heads": 4,
        "head_dim": 64,
        "intermediate_size": 3072,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 1024,
        "local_num_attention_heads": 8,
        "local_intermediate_size": 2048,
        "text_vocab_size": 419,
        "audio_vocab_size": 1024,
        "n_vq": 16,
        "audio_pad_token_id": 1024,
        "audio_sample_rate": 48000,
        "speech_generation_start_token_id": 5,
        "speech_generation_end_token_id": 6,
    }.items():
        if config.get(key) != expected:
            raise ValueError(f"Unsupported VieNeu configuration for {key}")
    local_layers = config.get("local_num_hidden_layers")
    speaker = config.get("use_speaker_embedding", False)
    if (
        type(local_layers) is not int
        or local_layers not in (1, 2)
        or type(speaker) is not bool
    ):
        raise ValueError("Unsupported acoustic layer count or speaker configuration")
    if speaker and config.get("speaker_embedding_dim") != 192:
        raise ValueError("Unsupported speaker embedding width")
    channels = codec.get("number_channels")
    if (
        codec.get("quantizer_type") != "rlfq"
        or codec.get("sampling_rate") != 48000
        or codec.get("downsample_rate") != 3840
        or type(channels) is not int
        or channels not in (1, 2)
        or (channels == 2 and codec.get("enable_channel_interleave") is not True)
    ):
        raise ValueError("Unsupported MOSS Nano codec configuration")
    expected_stages: list[dict[str, Any]] = []
    for (width, output, layers), patch, seconds in zip(
        CODEC_STAGES, (4, 2, 2, 2), (10, 8, 6, 4)
    ):
        expected_stages.extend(
            (
                {"module_type": "PatchedPretransform", "patch_size": patch},
                {
                    "module_type": "Transformer",
                    "input_dimension": width,
                    "output_dimension": output,
                    "d_model": 256,
                    "num_heads": 4,
                    "num_layers": layers,
                    "dim_feedforward": 1024,
                    "causal": True,
                    "norm": "layer_norm",
                    "positional_embedding": "rope",
                    "gating": "none",
                    "max_period": 10000,
                    "layer_scale": 0.01,
                    "context_duration": seconds,
                    "conv_layout": True,
                },
            )
        )
    expected_stages.append({"module_type": "PatchedPretransform", "patch_size": 240})
    if codec.get("decoder_kwargs") != expected_stages:
        raise ValueError("Unsupported MOSS Nano decoder stages")
    return local_layers, speaker, channels


class Layout:
    """Tensor names and shapes, including tensors used only for codec encoding."""

    def __init__(self, checkpoint: Checkpoint, prefix: str) -> None:
        self.checkpoint = checkpoint
        self.prefix = prefix
        self.used: set[str] = set()

    def get(self, name: str, *shape: int, read: bool = True) -> Any:
        key = self.prefix + name
        info = self.checkpoint.tensors.get(key)
        if info is None or info.shape != shape:
            got = None if info is None else info.shape
            raise ValueError(f"Tensor {key!r} has shape {got}, expected {shape}")
        self.used.add(key)
        return self.checkpoint.get(key) if read else None

    def check_all(self) -> None:
        remaining = {
            name for name in self.checkpoint.tensors if name.startswith(self.prefix)
        } - self.used
        if remaining:
            raise ValueError(
                f"Unrecognized checkpoint tensors: {', '.join(sorted(remaining))}"
            )


def _language(
    store: Layout, layers: int, speaker: bool
) -> Iterator[tuple[str, Any, bool]]:
    g = store.get
    yield "text", g("text_embeddings.weight", 419, 768), True
    for ch in range(16):
        yield f"audio.{ch}", g(f"audio_embeddings.{ch}.weight", 1024, 768), True
    yield "t.norm", g("semantic_backbone.norm.weight", 768), False
    yield "a.norm", g("acoustic_decoder.norm.weight", 768), False
    yield "a.slots", g("acoustic_decoder.slot_pos_emb.weight", 17, 768), False
    if speaker:
        for output, name, shape in (
            ("w", "0.weight", (768, 192)),
            ("b", "0.bias", (768,)),
            ("n", "1.weight", (768,)),
            ("nb", "1.bias", (768,)),
        ):
            yield f"speaker.{output}", g(f"xvec_proj.{name}", *shape), False
    for i in range(12):
        src, dst = f"semantic_backbone.layers.{i}.", f"t.{i}"
        for output, name, shape in (
            ("n1", "input_layernorm.weight", (768,)),
            ("n2", "post_attention_layernorm.weight", (768,)),
            ("qn", "self_attn.q_norm.weight", (64,)),
            ("kn", "self_attn.k_norm.weight", (64,)),
            ("o", "self_attn.o_proj.weight", (768, 768)),
            ("down", "mlp.down_proj.weight", (768, 3072)),
        ):
            yield f"{dst}.{output}", g(src + name, *shape), len(shape) == 2
        qkv = [
            g(f"{src}self_attn.{q}_proj.weight", rows, 768)
            for q, rows in zip("qkv", (768, 256, 256))
        ]
        gate_up = [g(f"{src}mlp.{n}_proj.weight", 3072, 768) for n in ("gate", "up")]
        yield f"{dst}.qkv", np.concatenate(qkv), True
        yield f"{dst}.ff", np.concatenate(gate_up), True
    for i in range(layers):
        src, dst = f"acoustic_decoder.layers.{i}.", f"a.{i}"
        for output, name, shape in (
            ("n1", "norm1.weight", (768,)),
            ("n2", "norm2.weight", (768,)),
            ("qn", "attn.q_norm.weight", (96,)),
            ("kn", "attn.k_norm.weight", (96,)),
            ("qkv", "attn.qkv.weight", (2304, 768)),
            ("o", "attn.o_proj.weight", (768, 768)),
            ("down", "ff_down.weight", (768, 2048)),
        ):
            yield f"{dst}.{output}", g(src + name, *shape), len(shape) == 2
        yield (
            f"{dst}.ff",
            np.concatenate(
                [g(f"{src}ff_{n}.weight", 2048, 768) for n in ("gate", "up")]
            ),
            True,
        )


def _weight_norm(
    store: Layout, name: str, n: int, k: int, read: bool
) -> tuple[Any, Any]:
    mag = store.get(f"{name}.parametrizations.weight.original0", n, 1, 1, read=read)
    vec = store.get(f"{name}.parametrizations.weight.original1", n, k, 1, read=read)
    bias = store.get(f"{name}.bias", n, read=read)
    if not read:
        return None, None
    vec = vec[:, :, 0]
    directions = vec.astype(np.float64)
    norms = np.sqrt(np.sum(directions * directions, axis=1, keepdims=True))
    if np.any(norms == 0):
        raise ValueError(f"Zero weight-normalization direction in {name}")
    return (directions * (mag[:, :, 0] / norms)).astype("<f4"), bias


def _codec(store: Layout) -> Iterator[tuple[str, Any, bool]]:
    _weight_norm(store, "quantizer.input_proj", 512, 768, False)
    out, bias = _weight_norm(store, "quantizer.output_proj", 768, 512, True)
    yield "c.qweight", out, False
    yield "c.qbias", bias, False
    books, weights, biases = [], [], []
    for i in range(16):
        name = f"quantizer.quantizers.{i}"
        books.append(store.get(f"{name}.codebook.weight", 1024, 8))
        weight, bias = _weight_norm(store, f"{name}.out_proj", 512, 8, True)
        weights.append(weight)
        biases.append(bias)
        _weight_norm(store, f"{name}.in_proj", 8, 512, False)
    yield "c.books", np.stack(books), False
    yield "c.weights", np.stack(weights), False
    yield "c.biases", np.stack(biases), False

    encoder_stages = ((240, 384, 4), (768, 384, 2), (768, 384, 2), (768, 192, 4))
    for tower, stages in (("decoder", CODEC_STAGES), ("encoder", encoder_stages)):
        read = tower == "decoder"
        for stage, (width, output, layers) in enumerate(stages):
            src, dst = f"{tower}.{2 * stage + 1}", f"c.{stage}"
            for short, key, projection_shape in (
                ("in", "input_proj.weight", (256, width)),
                ("out", "output_proj.weight", (output, 256)),
            ):
                data = store.get(f"{src}.{key}", *projection_shape, read=read)
                if read:
                    yield f"{dst}.{short}", data, False
            for i in range(layers):
                for short, key, shape in (
                    ("n1", "norm1.weight", (256,)),
                    ("b1", "norm1.bias", (256,)),
                    ("n2", "norm2.weight", (256,)),
                    ("b2", "norm2.bias", (256,)),
                    ("s1", "layer_scale_1.scale", (256,)),
                    ("s2", "layer_scale_2.scale", (256,)),
                    ("qkv", "self_attn.in_proj.weight", (768, 256)),
                    ("o", "self_attn.out_proj.weight", (256, 256)),
                    ("ff", "ffn.0.weight", (1024, 256)),
                    ("down", "ffn.2.weight", (256, 1024)),
                ):
                    data = store.get(
                        f"{src}.transformer.layers.{i}.{key}", *shape, read=read
                    )
                    if read:
                        yield f"{dst}.{i}.{short}", data, False


def _copies(weight: Any) -> Iterator[tuple[str, Any]]:
    rows, cols = weight.shape
    blocks = weight.astype("<f4").reshape(rows, cols // 32, 32)
    scale = np.maximum(np.max(np.abs(blocks), axis=-1) / 127, 2**-24).astype("<f2")
    quant = np.clip(np.rint(blocks / scale.astype("<f4")[..., None]), -127, 127)
    yield ".q8", quant.astype("i1").reshape(rows, cols)
    yield ".s8", scale

    original = weight.view("<u2")
    rounded = (original + 3 + ((original >> 3) & 1)) & 0xFFF8
    escape = ((original | rounded) & 0x7C00) >= 0x4000
    hi = np.where(escape, 0, ((rounded >> 8) & 0x80) | ((rounded >> 7) & 0x7F))
    lo = np.where(escape, 0, (rounded >> 3) & 15)
    yield ".hi", hi.astype("u1")
    yield ".lo", (lo[:, ::2] | (lo[:, 1::2] << 4)).astype("u1")
    row, col = np.nonzero(escape)
    ptr = np.zeros(rows + 1, dtype="<i4")
    np.cumsum(np.bincount(row, minlength=rows), out=ptr[1:])
    yield ".ep", ptr
    yield ".ec", col.astype("<u2") if col.size else np.zeros(1, dtype="<u2")
    yield ".ev", original[row, col] if col.size else np.zeros(1, dtype="<u2")


def _find_codec(path: Path) -> Path:
    matches = sorted(path.glob("*.safetensors"))
    if len(matches) != 1:
        raise ValueError(f"Expected one codec safetensors shard in {path}")
    return matches[0]


def _download(repo: str, files: list[str]) -> Path:
    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
    except ImportError as exc:
        raise FileNotFoundError(
            f"Local checkpoint missing and huggingface_hub is unavailable for {repo}"
        ) from exc
    return Path(snapshot_download(repo_id=repo, allow_patterns=files))


def pack_vieneu_tts_weights(
    model_id_or_dir: str | Path,
    out_tfw_path: str | Path,
    *,
    codec_dir: str | Path | None = None,
    force: bool = False,
) -> Path:
    """Pack a local GGUF, a HF model ID, or a safetensors directory with a codec."""
    model = Path(model_id_or_dir).expanduser()
    if not model.exists():
        if str(model_id_or_dir) != MODEL_ID:
            raise FileNotFoundError(model)
        model = _download(MODEL_ID, [BUNDLE, "NOTICE"]) / BUNDLE
    if model.is_dir() and codec_dir is None and (model / BUNDLE).is_file():
        model = model / BUNDLE
    if model.suffix == ".gguf" and model.is_file():
        sources = [model]
        repo = model.parent.parent if model.parent.name == "gguf" else model.parent
        notice_path = repo / "NOTICE"
    elif model.is_dir():
        codec = (
            Path(codec_dir).expanduser()
            if codec_dir is not None
            else _download(CODEC_ID, ["config.json", "*.safetensors"])
        )
        sources = [
            model / "model.safetensors",
            model / "config.json",
            _find_codec(codec),
            codec / "config.json",
        ]
        notice_path = model / "NOTICE"
        tokenizer_path = model / "tokenizer.json"
        if tokenizer_path.is_file():
            sources.append(tokenizer_path)
    else:
        raise ValueError(
            "Expected a bundled GGUF file or a safetensors checkpoint directory"
        )
    notice = notice_path.read_text(encoding="utf-8") if notice_path.is_file() else None
    sig = _source_digest(sources, notice)
    out = Path(out_tfw_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Serialize writers for the binary and sidecar, without adding a lock file
    # to the cache. Readers still see only atomically published individual files.
    lock = os.open(out.parent, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not force and cache_is_fresh(tfw_sidecar_path(out), sig, out):
            try:
                meta = validate_tfw(out)
                if meta["total_bytes"] == out.stat().st_size:
                    return out
            except (OSError, KeyError, ValueError):
                pass
        return _pack(sources, out, sig, notice)
    finally:
        os.close(lock)


def _source_digest(sources: list[Path], notice: str | None) -> str:
    # A content signature keeps the sidecar identical across independent downloads.
    digest = hashlib.sha256(PACK_VERSION.encode("utf-8"))
    for source in sources:
        with source.open("rb") as file:
            digest.update(struct.pack("<Q", os.fstat(file.fileno()).st_size))
            for chunk in iter(lambda: file.read(1 << 20), b""):
                digest.update(chunk)
    if notice is not None:
        digest.update(notice.encode("utf-8"))
    return digest.hexdigest()


def _pack(sources: list[Path], out: Path, sig: str, notice: str | None) -> Path:
    with ExitStack() as cleanup:
        primary = Checkpoint(sources[0])
        cleanup.callback(primary.close)
        tokenizer: dict[str, Any] | None
        if len(sources) == 1:
            config = primary.config("config.json")
            codec = primary.config("speech_tokenizer/config.json")
            tokenizer = primary.config("tokenizer.json")
            tts_layout = Layout(primary, "model_weights/")
            codec_layout = Layout(primary, "speech_tokenizer_weights/")
            if any(
                not name.startswith((tts_layout.prefix, codec_layout.prefix))
                for name in primary.tensors
            ):
                raise ValueError("Unexpected tensor namespace in bundled GGUF")
        else:
            config = _json(sources[1].read_text(encoding="utf-8"))
            codec = _json(sources[3].read_text(encoding="utf-8"))
            tokenizer = (
                _json(sources[4].read_text(encoding="utf-8"))
                if len(sources) == 5
                else None
            )
            separate = Checkpoint(sources[2])
            cleanup.callback(separate.close)
            tts_layout = Layout(primary, "")
            codec_layout = Layout(separate, "")
        layers, speaker, channels = _config(config, codec)
        writer = TfwWriter(out)
        spans: dict[str, dict[str, int]] = {}

        def write(name: str, arr: Any) -> None:
            offset = writer.write_tensor(name, arr)
            spans[name] = {"offset": offset, "nbytes": arr.nbytes}

        try:
            for tensors in (
                _language(tts_layout, layers, speaker),
                _codec(codec_layout),
            ):
                for name, values, quantize in tensors:
                    dtype = (
                        "<f2"
                        if values.ndim == 2
                        and not name.startswith("c.")
                        and name != "a.slots"
                        else "<f4"
                    )
                    packed = values.astype(dtype)
                    if not np.isfinite(packed).all():
                        raise ValueError(f"Nonfinite packed tensor {name!r}")
                    write(name, packed)
                    if quantize:
                        for suffix, data in _copies(packed):
                            write(name + suffix, data)
            tts_layout.check_all()
            codec_layout.check_all()
            with localcontext() as decimal_ctx:
                decimal_ctx.prec = 28
                freqs = np.array(
                    [float(Decimal(10000) ** (-Decimal(i) / 32)) for i in range(32)]
                )
            phase = np.arange(32768, dtype=np.float64)[:, None] * freqs[None, :]
            write(
                "rope", np.stack((np.cos(phase), np.sin(phase)), axis=-1).astype("<f4")
            )
        except BaseException as exc:
            writer._out.__exit__(type(exc), exc, exc.__traceback__)
            raise
        return writer.finish(
            {
                "format": PACKER_FORMAT,
                "model_id": MODEL_ID,
                "codec_id": CODEC_ID,
                "license": "Apache-2.0",
                "codec_license": "Apache-2.0",
                "notice": notice,
                "notice_url": f"https://huggingface.co/{MODEL_ID}/blob/main/NOTICE",
                "source_signature": sig,
                "acoustic_layers": layers,
                "speaker": int(speaker),
                "codec_channels": channels,
                "tokenizer_json": json.dumps(tokenizer, ensure_ascii=False)
                if tokenizer is not None
                else None,
                "tensors": spans,
            }
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default=MODEL_ID)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--codec-dir", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    dst = args.out or (default_cache_dir("vieneu_tts") / "vieneu_turbo.tfw")
    print(
        pack_vieneu_tts_weights(
            args.model, dst, codec_dir=args.codec_dir, force=args.force
        )
    )


if __name__ == "__main__":
    main()
