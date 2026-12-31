# SPDX-License-Identifier: MIT
"""Pack Qwen3-ASR checkpoints for both native backends without importing torch."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import mmap
import os
import pathlib
import struct
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime._rotary import stated_theta

from ._common import close_handles, unique_json_pairs
from ._tfw import (
    TfwWriter,
    cache_is_fresh,
    default_cache_dir,
    tfw_sidecar_path,
    validate_tfw,
)

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "tfw_qwen3_asr"

PACKER_FORMAT = "tfw_qwen3_asr"
GROUP = 32
MEL_BINS = 128
CHUNK = 100
WINDOW = 800
DTYPES = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}


@dataclass(frozen=True)
class Qwen3ASRDims:
    audio_dim: int
    audio_layers: int
    audio_heads: int
    audio_ffn: int
    conv_channels: int
    dim: int
    layers: int
    heads: int
    kv_heads: int
    ffn: int
    vocab: int
    max_pos: int
    audio_start_id: int
    audio_end_id: int
    audio_token_id: int
    rms_eps: float
    rope_theta: float
    tie_word_embeddings: bool

    @property
    def q_dim(self) -> int:
        return self.heads * 128

    @property
    def kv_dim(self) -> int:
        return self.kv_heads * 128


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return dict(value)


def _int(config: dict[str, Any], key: str) -> int:
    value = config.get(key)
    if type(value) is not int or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _validate_asr_flags(
    audio: dict[str, Any], text: dict[str, Any], tied: Any
) -> None:
    checks = (
        audio.get("activation_function") == "gelu",
        not audio.get("scale_embedding", False),
        audio.get("num_mel_bins") == MEL_BINS,
        audio.get("n_window") == CHUNK // 2,
        audio.get("n_window_infer") == WINDOW,
        _int(audio, "max_source_positions") >= 13,
        text.get("hidden_act") == "silu",
        text.get("head_dim") == 128,
        not text.get("attention_bias", False),
        not text.get("mlp_bias", False),
        not text.get("use_sliding_window", False),
        isinstance(tied, bool),
    )
    if not all(checks):
        raise ValueError("Unsupported Qwen3-ASR configuration")


def _validate_asr_geometry(dims: Qwen3ASRDims, audio: dict[str, Any]) -> None:
    token_ids = {dims.audio_start_id, dims.audio_end_id, dims.audio_token_id}
    checks = (
        dims.audio_dim == 64 * dims.audio_heads,
        dims.audio_heads <= 32,
        dims.audio_ffn <= 8192 and dims.audio_ffn % 8 == 0,
        dims.conv_channels <= 512 and dims.conv_channels % 8 == 0,
        dims.heads <= 32 and dims.heads % dims.kv_heads == 0,
        dims.heads // dims.kv_heads <= 4,
        dims.dim <= 4096 and dims.dim % GROUP == 0,
        dims.ffn <= 8192 and dims.ffn % GROUP == 0,
        dims.audio_layers <= 64 and dims.layers <= 64,
        dims.max_pos <= 65536 and dims.vocab <= 262144,
        max(token_ids) < dims.vocab and len(token_ids) == 3,
        math.isfinite(dims.rms_eps) and dims.rms_eps > 0,
        math.isfinite(dims.rope_theta) and dims.rope_theta > 1,
        _int(audio, "output_dim") == dims.dim,
    )
    if not all(checks):
        raise ValueError("Unsupported Qwen3-ASR tensor geometry")


def parse_dims(config: dict[str, Any]) -> Qwen3ASRDims:
    """Parse the thinker geometry shared by the two ASR checkpoints."""
    if config.get("model_type") != "qwen3_asr":
        raise ValueError("Expected a Qwen3-ASR checkpoint")
    thinker = _object(config.get("thinker_config"), "thinker_config")
    audio = _object(thinker.get("audio_config"), "audio_config")
    text = _object(thinker.get("text_config"), "text_config")
    _object(text.get("rope_scaling") or {}, "rope_scaling")
    _object(text.get("rope_parameters") or {}, "rope_parameters")
    tied = text.get("tie_word_embeddings")
    _validate_asr_flags(audio, text, tied)
    dims = Qwen3ASRDims(
        audio_dim=_int(audio, "d_model"),
        audio_layers=_int(audio, "encoder_layers"),
        audio_heads=_int(audio, "encoder_attention_heads"),
        audio_ffn=_int(audio, "encoder_ffn_dim"),
        conv_channels=_int(audio, "downsample_hidden_size"),
        dim=_int(text, "hidden_size"),
        layers=_int(text, "num_hidden_layers"),
        heads=_int(text, "num_attention_heads"),
        kv_heads=_int(text, "num_key_value_heads"),
        ffn=_int(text, "intermediate_size"),
        vocab=_int(text, "vocab_size"),
        max_pos=_int(text, "max_position_embeddings"),
        audio_start_id=_int(thinker, "audio_start_token_id"),
        audio_end_id=_int(thinker, "audio_end_token_id"),
        audio_token_id=_int(thinker, "audio_token_id"),
        rms_eps=float(text["rms_norm_eps"]),
        rope_theta=stated_theta(text),
        tie_word_embeddings=tied,
    )
    _validate_asr_geometry(dims, audio)
    return dims


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    return unique_json_pairs(pairs, label="safetensors")


def _open_safetensors_shard(
    path: pathlib.Path,
) -> tuple[dict[str, Any], int, mmap.mmap]:
    with path.open("rb") as fp:
        header = fp.read(8)
        if len(header) != 8:
            raise ValueError(f"Invalid safetensors file {path}")
        (length,) = struct.unpack("<Q", header)
        if not 0 < length <= min(100 * 1024 * 1024, path.stat().st_size - 8):
            raise ValueError(f"Invalid safetensors header size in {path}")
        entries = _object(
            json.loads(
                fp.read(length).decode("utf-8"), object_pairs_hook=_unique_pairs
            ),
            "safetensors header",
        )
        mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
    return entries, 8 + length, mm


def _parse_safetensors_entry(
    key: str,
    value: Any,
    existing: dict[str, Any],
    base: int,
    total_len: int,
) -> tuple[str, tuple[int, ...], int, int]:
    entry = _object(value, key)
    dtype = entry.get("dtype")
    shape = entry.get("shape")
    offsets = entry.get("data_offsets")
    valid = (
        key not in existing
        and isinstance(dtype, str)
        and dtype in DTYPES
        and isinstance(shape, list)
        and all(type(i) is int and i > 0 for i in shape)
        and isinstance(offsets, list)
        and len(offsets) == 2
        and all(type(i) is int for i in offsets)
    )
    if not valid:
        raise ValueError(f"Invalid or duplicate safetensors entry {key!r}")
    start, end = offsets
    if (
        start < 0
        or end - start != math.prod(shape) * np.dtype(DTYPES[dtype]).itemsize
        or base + end > total_len
    ):
        raise ValueError(f"Out-of-bounds safetensors entry {key!r}")
    return dtype, tuple(shape), start, end


def _validate_safetensors_spans(
    spans: list[tuple[int, int]], base: int, total_len: int, path: pathlib.Path
) -> None:
    previous = 0
    for start, end in sorted(spans):
        if start != previous:
            raise ValueError(f"Noncontiguous safetensors payload in {path}")
        previous = end
    if base + previous != total_len:
        raise ValueError(f"Unexpected safetensors payload size in {path}")


class _TensorStore:
    """Bounds-checked, read-only views over one or more safetensors shards."""

    def __init__(self) -> None:
        self.maps: list[mmap.mmap] = []
        self.entries: dict[str, tuple[mmap.mmap, int, str, tuple[int, ...]]] = {}

    def add(self, path: pathlib.Path) -> None:
        entries, base, mm = _open_safetensors_shard(path)
        self.maps.append(mm)
        spans: list[tuple[int, int]] = []
        for key, value in entries.items():
            if key == "__metadata__":
                continue
            dtype, shape, start, end = _parse_safetensors_entry(
                key, value, self.entries, base, len(mm)
            )
            self.entries[key] = (mm, base + start, dtype, shape)
            spans.append((start, end))
        _validate_safetensors_spans(spans, base, len(mm), path)

    def close(self) -> None:
        self.entries.clear()
        close_handles(self.maps)

    def get(self, key: str, shape: tuple[int, ...]) -> Any:
        mm, offset, dtype, actual = self.entries[key]
        if shape != actual:
            raise ValueError(f"{key} has shape {actual}, expected {shape}")
        view = np.ndarray(shape, dtype=DTYPES[dtype], buffer=mm, offset=offset)
        if dtype == "BF16":
            return (view.astype(np.uint32) << 16).view(np.float32)
        return view.astype(np.float32)

    def same(self, first: str, second: str) -> bool:
        left, lo, dtype, shape = self.entries[first]
        right, ro, rdtype, rshape = self.entries[second]
        if (dtype, shape) != (rdtype, rshape):
            return False
        size = math.prod(shape) * np.dtype(DTYPES[dtype]).itemsize
        block = 4 * 1024 * 1024
        return all(
            left[lo + i : lo + min(i + block, size)]
            == right[ro + i : ro + min(i + block, size)]
            for i in range(0, size, block)
        )


def quantize(weights: Any, bits: int) -> tuple[Any, Any]:
    """Symmetric groupwise quantization using the stored FP16 scales."""
    rows, cols = weights.shape
    if cols % GROUP or bits not in (4, 8):
        raise ValueError("Quantization needs 32-column groups and 4 or 8 bits")
    groups = weights.reshape(rows, cols // GROUP, GROUP)
    limit = (1 << (bits - 1)) - 1
    scale = (np.max(np.abs(groups), axis=-1) / limit).astype("<f2")
    divisor = np.where(scale > 0, scale, np.float16(1)).astype(np.float32)
    values = np.clip(np.rint(groups / divisor[..., None]), -limit, limit)
    if bits == 8:
        return values.astype(np.int8).reshape(rows, cols), scale
    nibbles = (values + 8).astype(np.uint8).reshape(rows, cols)
    return nibbles[:, ::2] | (nibbles[:, 1::2] << 4), scale


def _rope(dims: Qwen3ASRDims) -> Any:
    inv = np.power(dims.rope_theta, -np.arange(64, dtype=np.float64) / 64)
    angle = (
        np.arange(dims.max_pos, dtype=np.float32)[:, None] * inv.astype(np.float32)
    ).astype(np.float64)
    return np.stack((np.cos(angle), np.sin(angle)), axis=-1).astype("<f4")


def _position(dim: int) -> Any:
    # Round once from float64 so the SIMD math implementations agree across hosts.
    exponent = -math.log(10000) * np.arange(dim // 2, dtype=np.float64) / (dim // 2 - 1)
    angle = np.arange(13, dtype=np.float64)[:, None] * np.exp(exponent)
    return np.concatenate((np.sin(angle), np.cos(angle)), axis=-1).astype("<f4")


def _frontend() -> Iterator[tuple[str, Any]]:
    """Periodic Hann, Slaney-area-normalized filters and factorized DFT tables."""
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)
    log_step = math.log(6.4) / 27
    mel = np.linspace(0, 15 + math.log(8) / log_step, MEL_BINS + 2)
    hz = np.where(mel < 15, mel * (200 / 3), 1000 * np.exp(log_step * (mel - 15)))
    bins = np.linspace(0, 8000, 201)
    slopes = hz[:, None] - bins[None, :]
    width = np.diff(hz)
    rising = -slopes[:-2] / width[:-1, None]
    falling = slopes[2:] / width[1:, None]
    filterbank = (
        np.maximum(0, np.minimum(rising, falling)) * (2 / (hz[2:] - hz[:-2]))[:, None]
    )
    filterbank[filterbank == 0] = 0.0
    angle = -2 * np.pi * np.outer(np.arange(20), np.arange(20))
    for name, value in (
        ("hann", window),
        ("mel", filterbank),
        ("dft_cos", np.cos(angle / 20)),
        ("dft_sin", np.sin(angle / 20)),
        ("tw_cos", np.cos(angle / 400)),
        ("tw_sin", np.sin(angle / 400)),
    ):
        yield f"f.{name}", value.astype("<f4")


def _audio(store: _TensorStore, d: Qwen3ASRDims) -> Iterator[tuple[str, Any]]:
    prefix = "thinker.audio_tower."
    channels, dim, ffn = d.conv_channels, d.audio_dim, d.audio_ffn

    def linear(
        name: str, source: str, rows: int, cols: int
    ) -> Iterator[tuple[str, Any]]:
        yield (
            name + "_w",
            store.get(prefix + source + ".weight", (rows, cols)).astype("<f2"),
        )
        yield name + "_b", store.get(prefix + source + ".bias", (rows,))

    for index in range(1, 4):
        source = f"{prefix}conv2d{index}"
        cin = 1 if index == 1 else channels
        weight = (
            store.get(source + ".weight", (channels, cin, 3, 3))
            .transpose(0, 2, 3, 1)
            .reshape(channels, cin * 9)
        )
        if index == 1:
            weight = np.pad(weight, ((0, 0), (0, 7)))
        yield f"a.conv{index}_w", weight.astype("<f2")
        yield f"a.conv{index}_b", store.get(source + ".bias", (channels,))
    yield (
        "a.conv_out",
        store.get(prefix + "conv_out.weight", (dim, channels * 16)).astype("<f2"),
    )
    yield "a.pos", _position(dim)
    for layer in range(d.audio_layers):
        src = f"layers.{layer}."
        dst = f"a.{layer}."
        for short, full in (
            ("ln1", "self_attn_layer_norm"),
            ("ln2", "final_layer_norm"),
        ):
            yield dst + short + "_w", store.get(prefix + src + full + ".weight", (dim,))
            yield dst + short + "_b", store.get(prefix + src + full + ".bias", (dim,))
        for suffix, shape in (("weight", (dim, dim)), ("bias", (dim,))):
            qkv = np.concatenate(
                [
                    store.get(f"{prefix}{src}self_attn.{kind}_proj.{suffix}", shape)
                    for kind in "qkv"
                ]
            )
            yield (
                dst + ("qkv_w" if suffix == "weight" else "qkv_b"),
                qkv.astype("<f2" if suffix == "weight" else "<f4"),
            )
        yield from linear(dst + "o", src + "self_attn.out_proj", dim, dim)
        yield from linear(dst + "fc1", src + "fc1", ffn, dim)
        yield from linear(dst + "fc2", src + "fc2", dim, ffn)
    yield "a.ln_w", store.get(prefix + "ln_post.weight", (dim,))
    yield "a.ln_b", store.get(prefix + "ln_post.bias", (dim,))
    yield from linear("a.proj1", "proj1", dim, dim)
    yield from linear("a.proj2", "proj2", d.dim, dim)


def _decode_matrix(name: str, matrix: Any) -> Iterator[tuple[str, Any]]:
    yield name, matrix.astype("<f2")
    for bits in (8, 4):
        q, s = quantize(matrix, bits)
        yield f"{name}.q{bits}", q
        yield f"{name}.s{bits}", s


def _text(
    store: _TensorStore, d: Qwen3ASRDims, shared_head: bool
) -> Iterator[tuple[str, Any]]:
    pre = "thinker.model."
    dim, ffn = d.dim, d.ffn
    shape = (d.vocab, dim)
    if shared_head:
        yield from _decode_matrix(
            "t.embed", store.get(pre + "embed_tokens.weight", shape)
        )
    else:
        yield "t.embed", store.get(pre + "embed_tokens.weight", shape).astype("<f2")
        yield from _decode_matrix("t.head", store.get("thinker.lm_head.weight", shape))
    for layer in range(d.layers):
        src, dst = f"{pre}layers.{layer}.", f"t.{layer}."
        for short, key, size in (
            ("in_norm", "input_layernorm", dim),
            ("post_norm", "post_attention_layernorm", dim),
            ("q_norm", "self_attn.q_norm", 128),
            ("k_norm", "self_attn.k_norm", 128),
        ):
            yield dst + short, store.get(src + key + ".weight", (size,))
        qkv = np.concatenate(
            [
                store.get(f"{src}self_attn.{kind}_proj.weight", (rows, dim))
                for kind, rows in zip("qkv", (d.q_dim, d.kv_dim, d.kv_dim))
            ]
        )
        yield from _decode_matrix(dst + "qkv_w", qkv)
        yield from _decode_matrix(
            dst + "o_w", store.get(src + "self_attn.o_proj.weight", (dim, d.q_dim))
        )
        gu = np.concatenate(
            [
                store.get(f"{src}mlp.{kind}_proj.weight", (ffn, dim))
                for kind in ("gate", "up")
            ]
        )
        yield from _decode_matrix(dst + "gu_w", gu)
        yield from _decode_matrix(
            dst + "down_w", store.get(src + "mlp.down_proj.weight", (dim, ffn))
        )
    yield "t.norm", store.get(pre + "norm.weight", (dim,))
    yield "t.rope", _rope(d)


def _read_json(path: pathlib.Path) -> dict[str, Any]:
    return _object(json.loads(path.read_text(encoding="utf-8")), path.name)


def _generation(model_dir: pathlib.Path, dims: Qwen3ASRDims) -> list[int]:
    frontend = model_dir / "preprocessor_config.json"
    if frontend.is_file():
        cfg = _read_json(frontend)
        for key, value in {
            "sampling_rate": 16000,
            "feature_size": MEL_BINS,
            "n_fft": 400,
            "hop_length": 160,
            "padding_side": "right",
            "padding_value": 0.0,
            "dither": 0.0,
        }.items():
            if cfg.get(key, value) != value:
                raise ValueError(f"Unsupported audio frontend setting {key}")
    path = model_dir / "generation_config.json"
    generation = _read_json(path) if path.is_file() else {}
    eos = generation.get("eos_token_id", [151643, 151645])
    if type(eos) is int:
        eos = [eos]
    if (
        not isinstance(eos, list)
        or not 1 <= len(eos) <= 4
        or any(type(i) is not int or not 0 <= i < dims.vocab for i in eos)
        or len(set(eos)) != len(eos)
    ):
        raise ValueError("Invalid EOS token ids")
    return list(eos)


def resolve_model_dir(model: str | pathlib.Path) -> pathlib.Path:
    local = pathlib.Path(model).expanduser()
    if (local / "config.json").is_file():
        return local
    if isinstance(model, pathlib.Path) or local.is_absolute() or local.exists():
        raise FileNotFoundError(f"Missing checkpoint config.json in {local}")
    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

    return pathlib.Path(
        snapshot_download(
            repo_id=str(model),
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
        )
    )


def _signature(sources: list[pathlib.Path]) -> str:
    """Fingerprint contents so independent downloads produce identical sidecars."""
    digest = hashlib.sha256(PACK_VERSION.encode())
    for source in sources:
        name = source.name.encode("utf-8")
        digest.update(struct.pack("<QQ", len(name), source.stat().st_size))
        digest.update(name)
        with source.open("rb") as fp:
            for block in iter(lambda: fp.read(4 * 1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def _is_qwen3_asr_cache_valid(out: pathlib.Path, sig: str, force: bool) -> bool:
    if force or not cache_is_fresh(tfw_sidecar_path(out), sig, out):
        return False
    try:
        meta = validate_tfw(out)
        return (
            meta.get("format") == PACKER_FORMAT
            and meta.get("total_bytes") == out.stat().st_size
        )
    except (OSError, ValueError):
        return False


def _write_qwen3_asr_tfw(
    out: pathlib.Path,
    store: _TensorStore,
    dims: Qwen3ASRDims,
    eos: list[int],
    sig: str,
) -> pathlib.Path:
    head = "thinker.lm_head.weight"
    embed = "thinker.model.embed_tokens.weight"
    shared = (dims.tie_word_embeddings and head not in store.entries) or (
        head in store.entries and store.same(embed, head)
    )
    writer = TfwWriter(out)
    try:
        for tensors in (_frontend(), _audio(store, dims), _text(store, dims, shared)):
            for name, array in tensors:
                writer.write_tensor(name, array)
        if shared:
            for suffix in ("", ".q8", ".s8", ".q4", ".s4"):
                writer.offsets["t.head" + suffix] = writer.offsets["t.embed" + suffix]
    except BaseException as exc:
        writer._out.__exit__(type(exc), exc, exc.__traceback__)
        raise
    return writer.finish(
        {
            "format": PACKER_FORMAT,
            "arch": "qwen3_asr",
            "config": asdict(dims),
            "eos_token_ids": eos,
            "source_signature": sig,
        }
    )


def pack_qwen3_asr_weights(
    model_id_or_dir: str | pathlib.Path,
    out_tfw_path: str | pathlib.Path,
    *,
    force: bool = False,
) -> pathlib.Path:
    """Stream packed tensors through the shared atomic TFW writer."""
    model = resolve_model_dir(model_id_or_dir)
    out = pathlib.Path(out_tfw_path)
    shards = sorted(model.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No safetensors shards in {model}")
    sources = sorted(
        shards
        + [
            model / name
            for name in (
                "config.json",
                "generation_config.json",
                "preprocessor_config.json",
            )
            if (model / name).is_file()
        ]
    )
    if any(out.resolve() == source.resolve() for source in sources):
        raise ValueError("Output must be separate from checkpoint sources")
    out.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(out.parent, os.O_RDONLY)
    try:
        # Keep the binary and sidecar from different concurrent writers from interleaving.
        fcntl.flock(fd, fcntl.LOCK_EX)
        sig = _signature(sources)
        if _is_qwen3_asr_cache_valid(out, sig, force):
            return out
        dims = parse_dims(_read_json(model / "config.json"))
        eos = _generation(model, dims)
        store = _TensorStore()
        try:
            for shard in shards:
                store.add(shard)
            return _write_qwen3_asr_tfw(out, store, dims, eos, sig)
        finally:
            store.close()
    finally:
        os.close(fd)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_id")
    parser.add_argument("-o", "--out", type=pathlib.Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    slug = args.model_id.rstrip("/").replace("/", "__")
    out = args.out or default_cache_dir("qwen3_asr") / f"{slug}.tfw"
    print(pack_qwen3_asr_weights(args.model_id, out, force=args.force))


if __name__ == "__main__":
    main()
