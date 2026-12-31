# SPDX-License-Identifier: MIT
"""Pack ACE-Step v1 transformer weights for either native backend."""

from __future__ import annotations

import fcntl
import json
import mmap
import struct
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._tfw import (
    TfwWriter,
    cache_is_fresh,
    default_cache_dir,
    source_signature,
    tfw_sidecar_path,
    validate_tfw,
)

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "acestep-v1"

MODEL_ID = "ACE-Step/ACE-Step-v1-3.5B"
PACKER_FORMAT = "tfw_acestep"
_TRANSFORMER = "ace_step_transformer"
_DCAE = "music_dcae_f8c8"
_WEIGHTS = "diffusion_pytorch_model.safetensors"


class _Checkpoint:
    """Read float32, float16 and bfloat16 safetensors without a tensor runtime."""

    def __init__(self, data: mmap.mmap) -> None:
        if len(data) < 8:
            raise ValueError("Truncated ACE-Step safetensors file")
        n = struct.unpack_from("<Q", data)[0]
        if not 0 < n <= min(len(data) - 8, 100_000_000):
            raise ValueError("Invalid ACE-Step safetensors header")
        self.header = json.loads(data[8 : 8 + n])
        if not isinstance(self.header, dict):
            raise ValueError("Invalid ACE-Step safetensors tensor table")
        self.start = 8 + n
        self.data = data

    def get(self, name: str, shape: tuple[int, ...]) -> np.ndarray:
        entry = self.header.get(name)
        if not isinstance(entry, dict) or entry.get("shape") != list(shape):
            raise ValueError(f"Missing or incorrectly shaped checkpoint tensor {name}")
        kind = entry.get("dtype")
        dtype = (
            {"F32": "<f4", "F16": "<f2", "BF16": "<u2"}.get(kind)
            if isinstance(kind, str)
            else None
        )
        if dtype is None:
            raise ValueError(f"Unsupported checkpoint dtype for {name}")
        lo, hi = entry["data_offsets"]
        index = self.start + lo
        if not 0 <= lo < hi <= len(self.data) - self.start:
            raise ValueError(f"Invalid checkpoint tensor span for {name}")
        if hi - lo != int(np.prod(shape)) * np.dtype(dtype).itemsize:
            raise ValueError(f"Incorrect checkpoint tensor size for {name}")
        array = np.frombuffer(self.data, dtype, int(np.prod(shape)), index).reshape(
            shape
        )
        if dtype == "<u2":
            return (array.astype(np.uint32) << 16).view(np.float32)
        # Keep the mmap lifetime internal even if conversion or packing raises.
        return array.copy()


def _base_config() -> dict[str, Any]:
    return {
        "latent_channels": 8,
        "patch_size": 2,
        "hidden_size": 64,
        "num_heads": 4,
        "ffn_dim": 96,
        "num_layers": 2,
        "cond_dim": 24,
        "time_dim": 32,
        "patch_hidden": 0,
        "patch_groups": 0,
        "cond_project": 1,
        "linear_attention": 1,
        "qk_norm": 1,
        "cross_rope": 1,
        "rope_layout": 0,
        "ffn_mode": 0,
        "ffn_kernel": 3,
        "norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "time_scale": 1000.0,
        "decoder": [
            {"channels": 12, "kernel": 4, "stride": 2, "silu": 1},
            {"channels": 8, "kernel": 3, "stride": 1, "silu": 1},
            {"channels": 2, "kernel": 4, "stride": 2, "silu": 0},
        ],
    }


def _layout(c: Mapping[str, Any]) -> Iterator[tuple[str, tuple[int, ...], str]]:
    d, f = c["hidden_size"], c["ffn_dim"]
    hd, p = d // c["num_heads"], c["latent_channels"] * c["patch_size"]
    mid = c["patch_hidden"]

    def linear(name: str, n: int, k: int) -> Iterator[tuple[str, tuple[int, ...], str]]:
        yield name + ".w", (n, k), "<f2"
        yield name + ".b", (n,), "<f4"

    yield from linear("patch", mid or d, p)
    if mid:
        yield "patch_norm.w", (mid,), "<f4"
        yield "patch_norm.b", (mid,), "<f4"
        yield from linear("patch_out", d, mid)
    if c["cond_project"]:
        yield from linear("cond", d, c["cond_dim"])
    yield from linear("time_in", d, c["time_dim"])
    yield from linear("time_out", d, d)
    yield from linear("time_mod", 6 * d, d)
    yield "final_mod", (2, d), "<f4"
    yield from linear("final_out", p, d)
    for i in range(c["num_layers"]):
        prefix = f"blocks.{i}."
        for name, n, k in (
            ("qkv", 3 * d, d),
            ("self_out", d, d),
            ("q", d, d),
            ("kv", 2 * d, d),
            ("cross_out", d, d),
            ("up", 2 * f, d),
            ("down", d, f),
        ):
            yield from linear(prefix + name, n, k)
        yield prefix + "mod", (6, d), "<f4"
        if c["qk_norm"]:
            yield prefix + "qk_norm", (2, hd), "<f4"
            yield prefix + "cross_norm", (2, hd), "<f4"
        depth = f * (1 + c["ffn_mode"])
        yield prefix + "depth.w", (depth, c["ffn_kernel"]), "<f2"
        yield prefix + "depth.b", (depth,), "<f4"
    prev = c["latent_channels"]
    for i, stage in enumerate(c["decoder"]):
        n = stage["channels"]
        yield f"decoder.{i}.w", (n, prev, stage["kernel"]), "<f2"
        yield f"decoder.{i}.b", (n,), "<f4"
        prev = n
    if "music_dcae" in c:
        for name, shape, dtype, _, _ in _dcae_entries(c["music_dcae"]):
            yield name, shape, dtype


def _write(
    path: Path,
    config: dict[str, Any],
    license_id: str,
    signature: str,
    tensor: Callable[[str, tuple[int, ...]], np.ndarray],
    *,
    model_id: str,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if cache_is_fresh(tfw_sidecar_path(path), signature, path):
            validate_tfw(path)
            return path
        writer = TfwWriter(path)
        tensors = {}
        try:
            for name, shape, dtype in _layout(config):
                with np.errstate(over="ignore"):
                    array = np.asarray(tensor(name, shape), dtype=dtype, order="C")
                if array.shape != shape or not np.isfinite(array).all():
                    raise ValueError(f"Invalid ACE-Step packed tensor {name}")
                tensors[name] = {
                    "offset": writer.write_tensor(name, array),
                    "nbytes": array.nbytes,
                    "shape": list(shape),
                    "dtype": array.dtype.name,
                }
        except BaseException as exc:
            writer._out.__exit__(type(exc), exc, exc.__traceback__)
            raise
        return writer.finish(
            {
                "format": PACKER_FORMAT,
                "version": 1,
                "license": "MIT",
                "source_license": license_id,
                "model_id": model_id,
                "source_signature": signature,
                "config": config,
                "tensors": tensors,
            }
        )


def pack_synthetic_acestep_weights(
    tfw_path: str | Path,
    *,
    seed: int = 0,
    config: Mapping[str, Any] | None = None,
) -> Path:
    """Write a deterministic small model with both DiT and stereo decoder weights."""
    c = _base_config()
    c.update(config or {})
    rng = np.random.default_rng(seed)

    def tensor(name: str, shape: tuple[int, ...]) -> np.ndarray:
        if name.endswith((".qk_norm", ".cross_norm", "patch_norm.w")):
            return 1.0 + rng.normal(0.0, 0.06, shape)
        if name.endswith(".w"):
            return rng.normal(0.0, 0.40 / np.sqrt(np.prod(shape[1:])), shape)
        return rng.normal(0.0, 0.15 if name.endswith(".mod") else 0.025, shape)

    signature = json.dumps(
        ["synthetic-v1", seed, c], sort_keys=True, separators=(",", ":")
    )
    return _write(Path(tfw_path), c, "MIT", signature, tensor, model_id="synthetic")


def _public_config(c: dict[str, Any]) -> dict[str, Any]:
    if c.get("_class_name") != "ACEStepTransformer2DModel":
        raise ValueError("Expected an ACE-Step v1 transformer configuration")
    h, patch = c["patch_size"]
    if h != c["max_height"] or c["in_channels"] != c["out_channels"]:
        raise ValueError("Unsupported ACE-Step v1 patch geometry")
    d = c["num_attention_heads"] * c["attention_head_dim"]
    if d != c["inner_dim"]:
        raise ValueError("Invalid ACE-Step v1 head geometry")
    return {
        "latent_channels": c["in_channels"] * h,
        "patch_size": patch,
        "hidden_size": d,
        "num_heads": c["num_attention_heads"],
        "ffn_dim": int(d * c["mlp_ratio"]),
        "num_layers": c["num_layers"],
        "cond_dim": d,
        "time_dim": 256,
        "patch_hidden": c["in_channels"] * 256,
        "patch_groups": 32,
        "cond_project": 0,
        "linear_attention": 1,
        "qk_norm": 0,
        "cross_rope": 1,
        "rope_layout": 1,
        "ffn_mode": 1,
        "ffn_kernel": 3,
        "norm_eps": 1e-6,
        "rope_theta": c["rope_theta"],
        "time_scale": 1000.0,
        "decoder": [],
    }


def _public_tensor(
    cp: _Checkpoint,
    c: dict[str, Any],
    height: int,
    name: str,
    shape: tuple[int, ...],
) -> np.ndarray:
    if name == "final_mod":
        return cp.get("final_layer.scale_shift_table", shape)
    name, part = name.rsplit(".", 1)
    suffix = "weight" if part == "w" else "bias"
    if name == "patch" and part == "w":
        n = shape[0]
        patch, source_channels = c["patch_size"], c["latent_channels"] // height
        # Conv2d [out, channel, height, time] to time-major [out, time * channels * height].
        weight = cp.get(
            "proj_in.early_conv_layers.0.weight", (n, source_channels, height, patch)
        )
        return weight.transpose(0, 3, 1, 2).reshape(shape)
    if name == "final_out":
        d = c["hidden_size"]
        patch, channels = c["patch_size"], c["latent_channels"] // height
        array = cp.get("final_layer.linear." + suffix, shape)
        tail = (d,) if part == "w" else ()
        axes = (1, 2, 0, 3) if tail else (1, 2, 0)
        return (
            array.reshape(height, patch, channels, *tail).transpose(axes).reshape(shape)
        )
    fixed = {
        "patch": "proj_in.early_conv_layers.0",
        "patch_norm": "proj_in.early_conv_layers.1",
        "patch_out": "proj_in.early_conv_layers.2",
        "time_in": "timestep_embedder.linear_1",
        "time_out": "timestep_embedder.linear_2",
        "time_mod": "t_block.1",
    }
    if name in fixed:
        geometry = (*shape, 1, 1) if name == "patch_out" and part == "w" else shape
        return cp.get(fixed[name] + "." + suffix, geometry).reshape(shape)
    return _public_block(cp, name, part, suffix, shape)


def _public_block(
    cp: _Checkpoint,
    name: str,
    part: str,
    suffix: str,
    shape: tuple[int, ...],
) -> np.ndarray:
    _, index, *rest = name.split(".")
    block = f"transformer_blocks.{index}."
    layer = rest[0] if rest else part
    if layer == "mod":
        return cp.get(block + "scale_shift_table", shape)
    if layer in {"qkv", "kv"}:
        projection = "attn.to_" if layer == "qkv" else "cross_attn.to_"
        pieces = "qkv" if layer == "qkv" else "kv"
        size = shape[0] // len(pieces)
        dtype = np.float16 if part == "w" else np.float32
        result = np.empty(shape, dtype=dtype)
        for i, letter in enumerate(pieces):
            result[i * size : (i + 1) * size] = cp.get(
                block + projection + letter + "." + suffix,
                (size, *shape[1:]),
            )
        return result
    paths = {
        "self_out": "attn.to_out.0",
        "q": "cross_attn.to_q",
        "cross_out": "cross_attn.to_out.0",
        "up": "ff.inverted_conv.conv",
        "down": "ff.point_conv.conv",
        "depth": "ff.depth_conv.conv",
    }
    if layer == "down" and part == "b":
        return np.zeros(shape, np.float32)
    source_shape = shape
    if part == "w" and layer in {"up", "down"}:
        source_shape = (*shape, 1)
    if part == "w" and layer == "depth":
        source_shape = (shape[0], 1, shape[1])
    array = cp.get(block + paths[layer] + "." + suffix, source_shape).reshape(shape)
    if layer in {"up", "depth"}:
        # Pack gate first. The upstream GLUMBConv stores value first and gate second.
        return np.concatenate((array[shape[0] // 2 :], array[: shape[0] // 2]))
    return array


def _dcae_config(upstream: dict[str, Any], height: int) -> dict[str, Any]:
    if (
        upstream.get("_class_name") != "AutoencoderDC"
        or upstream["in_channels"] != 2
        or upstream["decoder_norm_types"] != "rms_norm"
        or upstream["decoder_act_fns"] != "silu"
        or upstream["upsample_block_type"] != "interpolate"
    ):
        raise ValueError("Unsupported ACE-Step MusicDCAE decoder configuration")
    stages = []
    for channels, kind, layers, scales in zip(
        upstream["decoder_block_out_channels"],
        upstream["decoder_block_types"],
        upstream["decoder_layers_per_block"],
        upstream["decoder_qkv_multiscales"],
        strict=True,
    ):
        if kind not in {"ResBlock", "EfficientViTBlock"} or layers < 1:
            raise ValueError("Unsupported MusicDCAE level")
        stages.append(
            {
                "channels": channels,
                "blocks": layers,
                "efficient": int(kind == "EfficientViTBlock"),
                "scales": scales if kind == "EfficientViTBlock" else [],
            }
        )
    # MusicDCAE's audio wrapper supplies these latent and mel affine transforms.
    return {
        "latent_height": height,
        "latent_channels": upstream["latent_channels"],
        "head_dim": upstream["attention_head_dim"],
        "inverse_scale": 1 / 0.1786,
        "shift": -1.9091,
        "mel_scale": 7.0,
        "mel_bias": -4.0,
        "levels": stages[::-1],
    }


_DcaeEntry = tuple[str, tuple[int, ...], str, tuple[str, ...], tuple[int, ...]]


def _dcae_entries(c: dict[str, Any]) -> Iterator[_DcaeEntry]:
    def linear(
        name: str, source: str, n: int, k: int, kernel: int = 0, bias: bool = True
    ) -> Iterator[_DcaeEntry]:
        shape = (n, k, kernel, kernel) if kernel else (n, k)
        yield (
            name + ".w",
            (n, k * (kernel or 1) ** 2),
            "<f2",
            (source + ".weight",),
            shape,
        )
        keys = (source + ".bias",) if bias else ()
        yield name + ".b", (n,), "<f4", keys, (n,)

    def norm(name: str, source: str, n: int) -> Iterator[_DcaeEntry]:
        yield name + ".w", (n,), "<f4", (source + ".weight",), (n,)
        yield name + ".b", (n,), "<f4", (source + ".bias",), (n,)

    prev, levels = c["latent_channels"], c["levels"]
    hd = c["head_dim"]
    for i, stage in enumerate(levels):
        d = stage["channels"]
        upstream = f"decoder.up_blocks.{len(levels) - 1 - i}."
        prefix = f"music.levels.{i}."
        if i:
            yield from linear(prefix + "up", upstream + "0.conv", d, prev, 3)
        else:
            yield from linear("music.in", "decoder.conv_in", d, prev, 3)
        for j in range(stage["blocks"]):
            p, u = prefix + f"{j}.", upstream + f"{j + (i != 0)}."
            if not stage["efficient"]:
                yield from norm(p + "norm", u + "norm", d)
                yield from linear(p + "first", u + "conv1", d, d, 3)
                yield from linear(p + "second", u + "conv2", d, d, 3, bias=False)
                continue
            yield from norm(p + "norm", u + "conv_out.norm", d)
            yield from norm(p + "attn_norm", u + "attn.norm_out", d)
            keys = tuple(u + f"attn.to_{letter}.weight" for letter in "qkv")
            yield p + "qkv.w", (3 * d, d), "<f2", keys, (d, d)
            yield p + "qkv.b", (3 * d,), "<f4", (), (3 * d,)
            scale_kernels = stage["scales"]
            yield from linear(
                p + "attn",
                u + "attn.to_out",
                d,
                d * (1 + len(scale_kernels)),
                bias=False,
            )
            yield from linear(p + "first", u + "conv_out.conv_inverted", 8 * d, d, 1)
            yield from linear(p + "depth", u + "conv_out.conv_depth", 8 * d, 1, 3)
            yield from linear(
                p + "second", u + "conv_out.conv_point", d, 4 * d, 1, bias=False
            )
            for k, kernel in enumerate(scale_kernels):
                sub = u + f"attn.to_qkv_multiscale.{k}."
                name = p + f"scales.{k}."
                yield (
                    name + "depth",
                    (3 * d, kernel**2),
                    "<f2",
                    (sub + "proj_in.weight",),
                    (3 * d, 1, kernel, kernel),
                )
                yield (
                    name + "point",
                    (3 * d, hd),
                    "<f2",
                    (sub + "proj_out.weight",),
                    (3 * d, hd, 1, 1),
                )
        prev = d
    yield from norm("music.out_norm", "decoder.norm_out", prev)
    yield from linear("music.out", "decoder.conv_out", 2, prev, 3)


def _resolve_acestep_root(
    model_id_or_dir: str | Path,
    revision: str | None,
    include_music_dcae: bool | None,
    decoder_safetensors: str | Path | None,
) -> Path:
    root = Path(model_id_or_dir)
    if not root.is_dir():
        if str(model_id_or_dir) != MODEL_ID:
            raise ValueError(
                "Expected the public ACE-Step v1 model ID or a local checkpoint directory"
            )
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

        patterns = [f"{_TRANSFORMER}/{_WEIGHTS}", f"{_TRANSFORMER}/config.json"]
        if include_music_dcae is not False and decoder_safetensors is None:
            patterns.extend((f"{_DCAE}/{_WEIGHTS}", f"{_DCAE}/config.json"))
        root = Path(
            snapshot_download(
                repo_id=MODEL_ID, revision=revision, allow_patterns=patterns
            )
        )
    if (root / _TRANSFORMER).is_dir():
        root /= _TRANSFORMER
    return root


def _resolve_acestep_decoder(
    dcae_root: Path,
    upstream: dict[str, Any],
    config: dict[str, Any],
    decoder_safetensors: str | Path | None,
    decoder_config: list[dict[str, int]] | None,
    include_music_dcae: bool | None,
) -> tuple[list[Path], bool]:
    if bool(decoder_safetensors) != bool(decoder_config):
        raise ValueError("Provide both decoder_safetensors and decoder_config")
    config["decoder"] = decoder_config or []
    extra = [Path(decoder_safetensors)] if decoder_safetensors is not None else []
    pack_dcae = (
        include_music_dcae
        if include_music_dcae is not None
        else not extra and dcae_root.is_dir()
    )
    if pack_dcae:
        if extra:
            raise ValueError(
                "Choose either MusicDCAE or the lightweight stereo decoder"
            )
        dcae_config = dcae_root / "config.json"
        config["music_dcae"] = _dcae_config(
            json.loads(dcae_config.read_text(encoding="utf-8")),
            upstream["patch_size"][0],
        )
        extra = [dcae_root / _WEIGHTS, dcae_config]
    return extra, pack_dcae


def _decoder_tensor(
    cp: _Checkpoint,
    decoder: _Checkpoint,
    config: dict[str, Any],
    height: int,
    mapping: dict[str, tuple[tuple[str, ...], tuple[int, ...]]],
    name: str,
    shape: tuple[int, ...],
) -> np.ndarray:
    if name in mapping:
        keys, geometry = mapping[name]
        if not keys:
            return np.zeros(shape, np.float32)
        if len(keys) == 1:
            return decoder.get(keys[0], geometry).reshape(shape)
        return np.concatenate([decoder.get(key, geometry) for key in keys])
    if name.startswith("decoder."):
        return decoder.get(name, shape)
    return _public_tensor(cp, config, height, name, shape)


def pack_acestep_weights(
    model_id_or_dir: str | Path = MODEL_ID,
    tfw_path: str | Path | None = None,
    *,
    revision: str | None = None,
    decoder_safetensors: str | Path | None = None,
    decoder_config: list[dict[str, int]] | None = None,
    include_music_dcae: bool | None = None,
    _sig_fn: Any = None,
) -> Path:
    """Pack v1 DiT for pre-encoded speaker, text and lyric conditioning.

    The published MusicDCAE head returns flattened stereo log-mels. Packing
    a local checkpoint with an adjacent music_dcae_f8c8 directory includes that
    head by default. An optional lightweight stereo decoder uses decoder.N.w and
    decoder.N.b keys. Provide [out, in, kernel] tap order for Conv1d at
    unit stride and for transposed convolution at larger strides.
    """
    target = Path(tfw_path or default_cache_dir("acestep") / "acestep.tfw")
    root = _resolve_acestep_root(
        model_id_or_dir, revision, include_music_dcae, decoder_safetensors
    )
    config_path, checkpoint = root / "config.json", root / _WEIGHTS
    upstream = json.loads(config_path.read_text(encoding="utf-8"))
    config = _public_config(upstream)
    extra, pack_dcae = _resolve_acestep_decoder(
        root.parent / _DCAE,
        upstream,
        config,
        decoder_safetensors,
        decoder_config,
        include_music_dcae,
    )
    sig = (
        _sig_fn(config_path, checkpoint, extra, config)
        if _sig_fn is not None
        else source_signature(
            config_path,
            checkpoint,
            *extra,
            version=f"{PACK_VERSION}:" + json.dumps(config, sort_keys=True),
        )
    )
    height = upstream["patch_size"][0]
    with (
        checkpoint.open("rb") as file,
        mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data,
    ):
        cp = _Checkpoint(data)
        if not extra:
            return _write(
                target,
                config,
                "Apache-2.0",
                sig,
                lambda name, shape: _public_tensor(cp, config, height, name, shape),
                model_id=MODEL_ID,
            )
        with (
            extra[0].open("rb") as dec_file,
            mmap.mmap(dec_file.fileno(), 0, access=mmap.ACCESS_READ) as dec_data,
        ):
            decoder = _Checkpoint(dec_data)
            mapping = (
                {
                    name: (keys, geometry)
                    for name, _, _, keys, geometry in _dcae_entries(config["music_dcae"])
                }
                if pack_dcae
                else {}
            )
            return _write(
                target,
                config,
                "Apache-2.0",
                sig,
                lambda name, shape: _decoder_tensor(
                    cp, decoder, config, height, mapping, name, shape
                ),
                model_id=MODEL_ID,
            )
