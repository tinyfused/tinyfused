# SPDX-License-Identifier: MIT
"""Pack the fused CLAP checkpoint into a backend-independent weight file."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import mmap
import pathlib
import re
import struct
from collections.abc import Mapping
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._tfw import (
    TfwWriter,
    cache_is_fresh,
    default_cache_dir,
    tfw_sidecar_path,
)

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "tfw_clap"

MODEL_ID = "laion/clap-htsat-fused"
PACKER_FORMAT = "tfw_clap"
_FILES = (
    "config.json",
    "preprocessor_config.json",
    "model.safetensors",
    "tokenizer.json",
)
_AUDIO = "audio_model.audio_encoder."
_DEPTHS = (2, 2, 6, 2)


class _Checkpoint:
    def __init__(self, data: mmap.mmap) -> None:
        header_size = struct.unpack_from("<Q", data)[0]
        self.start = 8 + header_size
        if not 0 < header_size <= 1024 * 1024 or self.start > len(data):
            raise ValueError("Invalid safetensors header size")
        self.data = data
        header = json.loads(data[8 : self.start].decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError("Expected a safetensors header object")
        header.pop("__metadata__", None)
        self.remaining = header

    def take(self, key: str, shape: tuple[int, ...], dtype: str = "F32") -> Any:
        entry = self.remaining.pop(key, None)
        if not isinstance(entry, dict):
            raise ValueError(f"Missing checkpoint tensor {key}")
        if entry.get("shape") != list(shape) or entry.get("dtype") != dtype:
            raise ValueError(f"Unexpected shape or dtype for {key}")
        lo, hi = entry["data_offsets"]
        item_dtype = np.dtype("<f4" if dtype == "F32" else "<i8")
        count = math.prod(shape)
        if (
            not (0 <= lo <= hi <= len(self.data) - self.start)
            or hi - lo != count * item_dtype.itemsize
        ):
            raise ValueError(f"Invalid safetensors range for {key}")
        return np.frombuffer(
            self.data[self.start + lo : self.start + hi], item_dtype
        ).reshape(shape)


class _ArrayCheckpoint:
    def __init__(self, state: dict[str, Any]) -> None:
        self.remaining = state

    def take(self, key: str, shape: tuple[int, ...], dtype: str = "F32") -> Any:
        value = self.remaining.pop(key, None)
        target_dtype = np.float32 if dtype == "F32" else np.int64
        if value is None or value.shape != shape:
            raise ValueError(f"Missing or incompatible LAION checkpoint tensor {key}")
        return value.astype(target_dtype, copy=False)


class _Pack:
    def __init__(
        self, checkpoint: _Checkpoint | _ArrayCheckpoint, writer: TfwWriter
    ) -> None:
        self.checkpoint = checkpoint
        self.writer = writer
        self.tensors: dict[str, Any] = {}

    def put(self, name: str, value: Any, dtype: str = "<f4") -> None:
        array = np.asarray(value, dtype=dtype)
        if not np.all(np.isfinite(array)):
            raise ValueError(f"Nonfinite packed tensor {name}")
        offset = self.writer.write_tensor(name, array)
        self.tensors[name] = {
            "offset": offset,
            "nbytes": int(array.nbytes),
            "shape": list(array.shape),
            "dtype": array.dtype.name,
        }

    def norm(self, name: str, key: str, d: int) -> None:
        self.put(name + ".w", self.checkpoint.take(key + ".weight", (d,)))
        self.put(name + ".b", self.checkpoint.take(key + ".bias", (d,)))

    def linear(
        self,
        name: str,
        key: str,
        n: int,
        k: int,
        *,
        kernel: tuple[int, ...] = (),
        bias: bool = True,
    ) -> None:
        weights = self.checkpoint.take(key + ".weight", (n, *(kernel or (k,))))
        self.put(name + ".w", weights.reshape(n, k), "<f2")
        if bias:
            self.put(name + ".b", self.checkpoint.take(key + ".bias", (n,)))

    def batchnorm(self, key: str, n: int) -> tuple[Any, Any]:
        take = self.checkpoint.take
        weight = take(key + ".weight", (n,))
        bias = take(key + ".bias", (n,))
        mean = take(key + ".running_mean", (n,))
        var = take(key + ".running_var", (n,))
        take(key + ".num_batches_tracked", (), "I64")
        if np.any(var < 0):
            raise ValueError(f"Negative running variance for {key}")
        scale = weight / np.sqrt(var + np.float32(1e-5))
        return scale, bias - scale * mean

    def aff(self, name: str, conv: str, bn: str, n: int, k: int) -> None:
        w = self.checkpoint.take(conv + ".weight", (n, k, 1, 1)).reshape(n, k)
        b = self.checkpoint.take(conv + ".bias", (n,))
        scale, offset = self.batchnorm(bn, n)
        self.put(name + ".w", w * scale[:, None], "<f2")
        self.put(name + ".b", b * scale + offset)

    def transformer(self, name: str, key: str, d: int, *, audio: bool) -> None:
        qkv = key + ".attention.self"
        for part, shape, dtype in (("weight", (d, d), "<f2"), ("bias", (d,), "<f4")):
            arrays = [
                self.checkpoint.take(f"{qkv}.{p}.{part}", shape)
                for p in ("query", "key", "value")
            ]
            self.put(f"{name}.qkv.{part[0]}", np.concatenate(arrays), dtype)
        self.linear(name + ".out", key + ".attention.output.dense", d, d)
        self.linear(name + ".up", key + ".intermediate.dense", 4 * d, d)
        self.linear(name + ".down", key + ".output.dense", d, 4 * d)
        norm_a = ".layernorm_before" if audio else ".attention.output.LayerNorm"
        norm_f = ".layernorm_after" if audio else ".output.LayerNorm"
        self.norm(name + ".norm_a", key + norm_a, d)
        self.norm(name + ".norm_f", key + norm_f, d)

    def audio(self) -> None:
        scale, offset = self.batchnorm(_AUDIO + "batch_norm", 64)
        self.put("a.bn.w", scale)
        self.put("a.bn.b", offset)
        patch = _AUDIO + "patch_embed."
        self.linear("a.patch", patch + "proj", 96, 16, kernel=(1, 4, 4))
        self.linear("a.crops", patch + "mel_conv2d", 96, 48, kernel=(1, 4, 12))
        self.norm("a.patch_norm", patch + "norm", 96)
        for branch, base in (("local", 0), ("global", 1)):
            path = f"{patch}fusion_model.{branch}_att"
            self.aff(f"a.{branch}_up", f"{path}.{base}", f"{path}.{base + 1}", 24, 96)
            self.aff(
                f"a.{branch}_down", f"{path}.{base + 3}", f"{path}.{base + 4}", 96, 24
            )

        pos = np.arange(64)
        ry, rx = pos // 8, pos % 8
        index = (ry[:, None] - ry[None, :] + 7) * 15 + rx[:, None] - rx[None, :] + 7
        for stage, depth in enumerate(_DEPTHS):
            d = 96 << stage
            heads = d // 24
            prefix = f"{_AUDIO}layers.{stage}"
            for block in range(depth):
                dst = f"a.{stage}.{block}"
                src = f"{prefix}.blocks.{block}"
                self.transformer(dst, src, d, audio=True)
                root = src + ".attention.self.relative_position_"
                saved = self.checkpoint.take(root + "index", (64, 64), "I64")
                if not np.array_equal(saved, index):
                    raise ValueError(f"Unexpected relative-position index in {src}")
                self.put(
                    dst + ".relative",
                    self.checkpoint.take(root + "bias_table", (225, heads)).T,
                )
            if stage < 3:
                self.norm(f"a.{stage}.merge_norm", prefix + ".downsample.norm", 4 * d)
                self.linear(
                    f"a.{stage}.merge",
                    prefix + ".downsample.reduction",
                    2 * d,
                    4 * d,
                    bias=False,
                )
        self.norm("a.final_norm", _AUDIO + "norm", 768)

    def text(self) -> None:
        emb = "text_model.embeddings."
        for name, kind, n in (
            ("word", "word", 50265),
            ("pos", "position", 514),
            ("type", "token_type", 1),
        ):
            self.put(
                "t." + name,
                self.checkpoint.take(emb + kind + "_embeddings.weight", (n, 768)),
                "<f2",
            )
        for key, expected in (
            ("position_ids", np.arange(514)[None]),
            ("token_type_ids", np.zeros((1, 514))),
        ):
            if not np.array_equal(
                self.checkpoint.take(emb + key, (1, 514), "I64"), expected
            ):
                raise ValueError(f"Unexpected text embedding buffer {key}")
        self.norm("t.emb_norm", emb + "LayerNorm", 768)
        for layer in range(12):
            self.transformer(
                f"t.{layer}", f"text_model.encoder.layer.{layer}", 768, audio=False
            )
        self.linear("t.pool", "text_model.pooler.dense", 768, 768)


def _require_fields(raw: dict[str, Any], expected: dict[str, Any]) -> None:
    for key, value in expected.items():
        if raw.get(key) != value:
            raise ValueError(f"Expected {key}={value!r} in the fused CLAP checkpoint")


def _validate_config(model_dir: pathlib.Path) -> None:
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    _require_fields(
        config,
        {"model_type": "clap", "projection_dim": 512, "projection_hidden_act": "relu"},
    )
    _require_fields(
        config["audio_config"],
        {
            "spec_size": 256,
            "num_mel_bins": 64,
            "patch_size": 4,
            "patch_stride": [4, 4],
            "patch_embed_input_channels": 1,
            "patch_embeds_hidden_size": 96,
            "hidden_size": 768,
            "depths": list(_DEPTHS),
            "num_attention_heads": [4, 8, 16, 32],
            "window_size": 8,
            "enable_fusion": True,
            "enable_patch_layer_norm": True,
            "flatten_patch_embeds": True,
            "fusion_type": None,
            "aff_block_r": 4,
            "qkv_bias": True,
            "mlp_ratio": 4,
            "hidden_act": "gelu",
            "layer_norm_eps": 1e-5,
        },
    )
    _require_fields(
        config["text_config"],
        {
            "hidden_size": 768,
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
            "vocab_size": 50265,
            "intermediate_size": 3072,
            "type_vocab_size": 1,
            "max_position_embeddings": 514,
            "pad_token_id": 1,
            "hidden_act": "gelu",
            "layer_norm_eps": 1e-12,
            "position_embedding_type": "absolute",
        },
    )
    pre = json.loads(
        (model_dir / "preprocessor_config.json").read_text(encoding="utf-8")
    )
    _require_fields(
        pre,
        {
            "sampling_rate": 48000,
            "feature_size": 64,
            "fft_window_size": 1024,
            "hop_length": 480,
            "frequency_min": 50,
            "frequency_max": 14000,
            "max_length_s": 10,
            "padding": "repeatpad",
            "truncation": "fusion",
            "top_db": None,
        },
    )


def _signature(model_dir: pathlib.Path) -> str:
    # Content identity is independent of download timestamps and local paths.
    digest = hashlib.sha256(PACK_VERSION.encode())
    for name in _FILES:
        with (model_dir / name).open("rb") as source:
            file_hash = hashlib.sha256()
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                file_hash.update(chunk)
        digest.update(name.encode("utf-8"))
        digest.update(file_hash.digest())
    return digest.hexdigest()


def resolve_model_dir(model_id_or_dir: str | pathlib.Path) -> pathlib.Path:
    directory = pathlib.Path(model_id_or_dir).expanduser()
    if directory.is_dir():
        return directory
    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

    return pathlib.Path(
        snapshot_download(repo_id=str(model_id_or_dir), allow_patterns=list(_FILES))
    )


def pack_clap_weights(
    model_id_or_dir: str | pathlib.Path,
    out_tfw_path: str | pathlib.Path,
    *,
    force: bool = False,
) -> pathlib.Path:
    """Pack the checkpoint atomically, sharing a cache across both backends."""
    directory = resolve_model_dir(model_id_or_dir)
    output = pathlib.Path(out_tfw_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(output.suffix + ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        signature = _signature(directory)
        if not force and cache_is_fresh(tfw_sidecar_path(output), signature, output):
            return output
        _validate_config(directory)
        with (
            (directory / "model.safetensors").open("rb") as source,
            mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as data,
        ):
            return _write_clap_pack(
                output,
                _Checkpoint(data),
                (directory / "tokenizer.json").read_bytes(),
                signature,
            )


def _write_clap_pack(
    output: pathlib.Path,
    checkpoint: _Checkpoint | _ArrayCheckpoint,
    tokenizer: bytes,
    signature: str,
) -> pathlib.Path:
    metadata: dict[str, Any] = {
        "format": PACKER_FORMAT,
        "model_id": MODEL_ID,
        "source_signature": signature,
        "sample_rate": 48000,
        "mel_frames": 1001,
        "embedding_dim": 512,
    }
    writer = TfwWriter(output)
    try:
        pack = _Pack(checkpoint, writer)
        pack.audio()
        pack.text()
        for branch, short in (("audio", "a"), ("text", "t")):
            pack.linear(f"{short}.project_up", f"{branch}_projection.linear1", 512, 768)
            pack.linear(
                f"{short}.project_down", f"{branch}_projection.linear2", 512, 512
            )
            key = f"logit_scale_{short}"
            value = checkpoint.take(key, ())
            pack.put(key, value)
            metadata[key] = float(value)
        if checkpoint.remaining:
            raise ValueError(
                f"Unhandled checkpoint tensor {next(iter(checkpoint.remaining))}"
            )
        pack.put("tokenizer", np.frombuffer(tokenizer, dtype=np.uint8), "u1")
        metadata["tensors"] = pack.tensors
    except BaseException as exc:
        writer._out.__exit__(type(exc), exc, exc.__traceback__)
        raise
    return writer.finish(metadata)


def _laion_state(state: Mapping[str, Any]) -> dict[str, Any]:
    # Translate LAION's fused HTSAT and RoBERTa layout to the shared CLAP layout.
    converted: dict[str, Any] = {}
    audio_names = {
        ".attn.": ".attention.self.",
        ".self.proj.": ".output.dense.",
        ".mlp.fc1.": ".intermediate.dense.",
        ".mlp.fc2.": ".output.dense.",
        ".norm1.": ".layernorm_before.",
        ".norm2.": ".layernorm_after.",
        ".bn0.": ".batch_norm.",
    }
    for key, array in state.items():
        if key.startswith(
            (
                "audio_transform.",
                "text_transform.",
                "audio_branch.tscam_conv.",
                "audio_branch.head.",
            )
        ):
            # These training heads are outside both public embedding paths.
            continue
        if key.startswith("audio_branch."):
            key = _AUDIO + key.removeprefix("audio_branch.")
            if (
                ".spectrogram_extractor." in key
                or ".logmel_extractor." in key
                or key.endswith(".attn_mask")
            ):
                continue
            for old, new in audio_names.items():
                key = key.replace(old, new)
        elif key.startswith("text_branch."):
            key = "text_model." + key.removeprefix("text_branch.")
        key = re.sub(r"^((?:text|audio)_projection)\.0\.", r"\1.linear1.", key)
        key = re.sub(r"^((?:text|audio)_projection)\.2\.", r"\1.linear2.", key)
        if ".qkv." in key:
            for name, value in zip(("query", "key", "value"), np.split(array, 3)):
                converted[key.replace(".qkv.", f".{name}.")] = value
        else:
            converted[key] = array
    converted.setdefault("text_model.embeddings.position_ids", np.arange(514)[None])
    converted.setdefault(
        "text_model.embeddings.token_type_ids", np.zeros((1, 514), dtype=np.int64)
    )
    return converted


def pack_laion_clap_weights(
    state: Mapping[str, Any], output: pathlib.Path, tokenizer: bytes
) -> pathlib.Path:
    """Pack the exact loaded LAION fused HTSAT-tiny and RoBERTa weights."""
    return _write_clap_pack(
        output, _ArrayCheckpoint(_laion_state(state)), tokenizer, output.stem
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default=MODEL_ID)
    parser.add_argument("-o", "--out", type=pathlib.Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    output = args.out or default_cache_dir("clap") / "clap.tfw"
    print(pack_clap_weights(args.model, output, force=args.force))


if __name__ == "__main__":
    main()
