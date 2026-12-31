# SPDX-License-Identifier: MIT
"""Pack HTDemucs v4 weights for either native backend."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import io
import json
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._tfw import (
    TfwWriter,
    TorchTensor,
    TorchZip,
    _SafeUnpickler,
    atomic_output,
    default_cache_dir,
    source_signature,
    tfw_sidecar_path,
    validate_tfw,
)

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "htdemucs-v1"

MODEL_ID = "htdemucs"
PACKER_FORMAT = "tfw_htdemucs"
SOURCES = ("drums", "bass", "other", "vocals")
SAMPLE_RATE = 44100
_CHECKPOINT = "955717e8-8726e21a.th"
_SHA256 = "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4"
_URL = "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/" + _CHECKPOINT
_DEFAULTS = dict(
    sources=4,
    channels=48,
    growth=2,
    depth=4,
    n_fft=4096,
    hop=1024,
    stride=4,
    kernel_size=8,
    context=1,
    context_enc=0,
    norm_starts=4,
    norm_groups=4,
    dconv_mode=3,
    dconv_depth=2,
    dconv_comp=8,
    t_layers=5,
    t_heads=8,
    bottom_channels=512,
    hidden_channels=2048,
    cross_first=0,
    freq_embedding=1,
    segment_samples=0,
)
_LIMITS = dict(
    sources=(4, 4),
    channels=(1, 512),
    growth=(1, 4),
    depth=(1, 6),
    n_fft=(16, 4096),
    hop=(4, 1024),
    stride=(2, 8),
    kernel_size=(4, 32),
    context=(0, 3),
    context_enc=(0, 3),
    norm_starts=(0, 6),
    norm_groups=(1, 32),
    dconv_mode=(0, 3),
    dconv_depth=(1, 4),
    dconv_comp=(1, 32),
    t_layers=(1, 16),
    t_heads=(1, 64),
    bottom_channels=(4, 1024),
    hidden_channels=(4, 8192),
    cross_first=(0, 1),
    freq_embedding=(0, 1),
    segment_samples=(0, 524288),
)


def _validate_htdemucs_geometry(cfg: dict[str, int]) -> None:
    n, hop, d, h = (cfg[k] for k in ("n_fft", "hop", "bottom_channels", "t_heads"))
    stride, kernel = cfg["stride"], cfg["kernel_size"]
    if n & (n - 1) or hop * 4 != n or d % 4 or d % h or d // h > 128:
        raise ValueError("Invalid HTDemucs FFT or attention geometry")
    if kernel != stride + 2 * (kernel // 4):
        raise ValueError("Invalid HTDemucs convolution geometry")


def _validate_htdemucs_stages(cfg: dict[str, int]) -> None:
    stride, kernel, hop = cfg["stride"], cfg["kernel_size"], cfg["hop"]
    channels, bins = cfg["channels"], cfg["n_fft"] // 2
    for level in range(cfg["depth"]):
        if bins <= kernel:
            if level + 1 != cfg["depth"] or stride ** cfg["depth"] != hop:
                raise ValueError("Unsupported HTDemucs branch merge geometry")
            bins = 1
        else:
            if bins % stride:
                raise ValueError("Frequency bins must be divisible by the stride")
            bins //= stride
        decoded_width = channels // cfg["growth"] if level else 2 * cfg["sources"]
        bad_norm = level >= cfg["norm_starts"] and (
            channels % cfg["norm_groups"] or decoded_width % cfg["norm_groups"]
        )
        if channels > 1024 or (cfg["dconv_mode"] and channels < cfg["dconv_comp"]) or bad_norm:
            raise ValueError("Invalid HTDemucs stage channels")
        channels *= cfg["growth"]


def _config(overrides: Mapping[str, int]) -> dict[str, int]:
    if overrides.keys() - _DEFAULTS.keys():
        raise ValueError("Unknown HTDemucs configuration field")
    cfg = _DEFAULTS | dict(overrides)
    for name, (lo, hi) in _LIMITS.items():
        value = cfg[name]
        if type(value) is not int or not lo <= value <= hi:
            raise ValueError(f"Invalid HTDemucs {name}")
    _validate_htdemucs_geometry(cfg)
    _validate_htdemucs_stages(cfg)
    return cfg


_TensorSpec = tuple[str, str, tuple[int, ...], str]


def _spec_linear(
    name: str,
    key: str,
    out: int,
    inc: int,
    kernel: tuple[int, ...] = (),
    transpose: bool = False,
) -> Iterator[_TensorSpec]:
    shape = (inc, out, *kernel) if transpose else (out, inc, *kernel)
    yield (name + ".w", key + ".weight", shape, "transpose" if transpose else "matrix")
    yield name + ".b", key + ".bias", (out,), "vector"


def _spec_norm(name: str, key: str, channels: int) -> Iterator[_TensorSpec]:
    yield name + ".w", key + ".weight", (channels,), "norm"
    yield name + ".b", key + ".bias", (channels,), "vector"


def _spec_dconv(
    cfg: dict[str, int], name: str, key: str, channels: int
) -> Iterator[_TensorSpec]:
    hidden = channels // cfg["dconv_comp"]
    for i in range(cfg["dconv_depth"]):
        sub = f"{name}.d{i}"
        root = f"{key}.dconv.layers.{i}"
        yield from _spec_linear(sub + ".in", root + ".0", hidden, channels, (3,))
        yield from _spec_norm(sub + ".norm_in", root + ".1", hidden)
        yield from _spec_linear(sub + ".out", root + ".3", 2 * channels, hidden, (1,))
        yield from _spec_norm(sub + ".norm_out", root + ".4", 2 * channels)
        yield sub + ".scale", root + ".6.scale", (channels,), "scale"


def _branch_level_specs(
    cfg: dict[str, int],
    level: int,
    bins: int,
    inc: int,
    channels: int,
    merge: bool,
    branch: str,
    base: str,
    complex_channels: int,
) -> Iterator[_TensorSpec]:
    enc_name, dec_name = f"{branch}.e{level}", f"{branch}.d{level}"
    enc_key = f"{base}encoder.{level}"
    dec_key = f"{base}decoder.{cfg['depth'] - 1 - level}"
    incoming, outgoing = inc or complex_channels, inc or 4 * complex_channels
    kernel = (
        (bins if merge else cfg["kernel_size"], 1)
        if branch == "f"
        else (cfg["kernel_size"],)
    )
    yield from _spec_linear(
        enc_name + ".conv", enc_key + ".conv", channels, incoming, kernel
    )
    if not (merge and branch == "t"):
        if level >= cfg["norm_starts"]:
            yield from _spec_norm(enc_name + ".norm", enc_key + ".norm1", channels)
            yield from _spec_norm(
                enc_name + ".rewrite_norm", enc_key + ".norm2", 2 * channels
            )
            yield from _spec_norm(
                dec_name + ".rewrite_norm", dec_key + ".norm1", 2 * channels
            )
        if cfg["dconv_mode"] & 1:
            yield from _spec_dconv(cfg, enc_name, enc_key, channels)
        if cfg["dconv_mode"] & 2:
            yield from _spec_dconv(cfg, dec_name, dec_key, channels)
        rew_enc = 2 * cfg["context_enc"] + 1
        yield from _spec_linear(
            enc_name + ".rewrite",
            enc_key + ".rewrite",
            2 * channels,
            channels,
            (rew_enc, rew_enc) if branch == "f" else (rew_enc,),
        )
        rew_dec = 2 * cfg["context"] + 1
        yield from _spec_linear(
            dec_name + ".rewrite",
            dec_key + ".rewrite",
            2 * channels,
            channels,
            (rew_dec, rew_dec) if branch == "f" else (rew_dec,),
        )
    if level >= cfg["norm_starts"]:
        yield from _spec_norm(dec_name + ".norm", dec_key + ".norm2", outgoing)
    yield from _spec_linear(
        dec_name + ".conv", dec_key + ".conv_tr", outgoing, channels, kernel, True
    )


def _transformer_branch_specs(
    cfg: dict[str, int], inc: int, branch: str, suffix: str
) -> Iterator[_TensorSpec]:
    d, ff = cfg["bottom_channels"], cfg["hidden_channels"]
    yield from _spec_linear(branch + ".up", "channel_upsampler" + suffix, d, inc, (1,))
    yield from _spec_linear(
        branch + ".down", "channel_downsampler" + suffix, inc, d, (1,)
    )
    yield from _spec_norm(branch + ".pre", "crosstransformer.norm_in" + suffix, d)
    for i in range(cfg["t_layers"]):
        name, key = f"{branch}.tr{i}", f"crosstransformer.layers{suffix}.{i}"
        cross = (i + cfg["cross_first"]) % 2
        attn = key + (".cross_attn" if cross else ".self_attn")
        yield name + ".qkv.w", attn + ".in_proj_weight", (3 * d, d), "matrix"
        yield name + ".qkv.b", attn + ".in_proj_bias", (3 * d,), "vector"
        yield from _spec_linear(name + ".attn", attn + ".out_proj", d, d)
        yield from _spec_norm(name + ".query", key + ".norm1", d)
        if cross:
            yield from _spec_norm(name + ".key", key + ".norm2", d)
        yield from _spec_norm(
            name + ".ff_norm", key + (".norm3" if cross else ".norm2"), d
        )
        yield from _spec_linear(name + ".ff_in", key + ".linear1", ff, d)
        yield from _spec_linear(name + ".ff_out", key + ".linear2", d, ff)
        yield from _spec_norm(name + ".out_norm", key + ".norm_out", d)


def _tensor_specs(cfg: dict[str, int]) -> Iterator[_TensorSpec]:
    """Yield packed name, checkpoint key, checkpoint shape and transform."""
    bins, inc = cfg["n_fft"] // 2, 0
    for level in range(cfg["depth"]):
        channels = cfg["channels"] * cfg["growth"] ** level
        merge = bins <= cfg["kernel_size"]
        for branch, base, complex_channels in (("f", "", 4), ("t", "t", 2)):
            yield from _branch_level_specs(
                cfg, level, bins, inc, channels, merge, branch, base, complex_channels
            )
        bins = 1 if merge else bins // cfg["stride"]
        if level == 0 and cfg["freq_embedding"]:
            yield (
                "freq_embedding",
                "freq_emb.embedding.weight",
                (bins, channels),
                "embedding",
            )
        inc = channels

    for branch, suffix in (("f", ""), ("t", "_t")):
        yield from _transformer_branch_specs(cfg, inc, branch, suffix)


class _UnusedMetric:
    def __init__(self, *_: object) -> None:
        pass

    def __setstate__(self, _: object) -> None:
        pass


class _CheckpointUnpickler(_SafeUnpickler):
    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in (
            ("demucs.htdemucs", "HTDemucs"),
            ("htdemucs", "HTDemucs"),
        ):
            return MODEL_ID
        if (module, name) == ("fractions", "Fraction"):
            return Fraction
        if (module, name) == ("numpy", "dtype"):
            return _UnusedMetric
        if (
            module in ("numpy.core.multiarray", "numpy._core.multiarray")
            and name == "scalar"
        ):
            return lambda *_: None
        if (module, name) == ("_codecs", "encode"):
            return lambda value, _: value.encode("latin1")
        return super().find_class(module, name)


def _load_checkpoint(path: Path) -> tuple[Mapping[str, Any], dict[str, np.ndarray]]:
    with TorchZip(path) as reader:
        # The checkpoint's model class is metadata. Never import or instantiate it.
        state = _CheckpointUnpickler(io.BytesIO(reader._zip.read(reader._pkl))).load()
        if not isinstance(state, dict):
            raise ValueError("Expected an HTDemucs state dictionary")
        if "klass" in state and state["klass"] != MODEL_ID:
            raise ValueError("Expected an HTDemucs checkpoint")
        weights = state.get(
            "state", state.get("state_dict", state.get("model_state_dict", state))
        )
        options = state.get("kwargs", {}) if weights is not state else {}
        if not isinstance(weights, Mapping) or not isinstance(options, Mapping):
            raise ValueError("Invalid HTDemucs checkpoint weights or options")
        arrays = {}
        for key, value in weights.items():
            if not isinstance(key, str) or not isinstance(value, TorchTensor):
                raise ValueError(
                    "Expected tensor entries in the HTDemucs state dictionary"
                )
            normalized = key.removeprefix("module.").removeprefix("model.")
            if normalized in arrays:
                raise ValueError(f"Duplicate HTDemucs checkpoint tensor {normalized}")
            arrays[normalized] = reader.array(value)
        return options, arrays


def _checkpoint_config(options: Mapping[str, Any]) -> dict[str, int]:
    required = dict(
        audio_channels=2,
        samplerate=SAMPLE_RATE,
        cac=True,
        rewrite=True,
        t_emb="sin",
        t_norm_in=True,
        t_norm_in_group=False,
        t_group_norm=False,
        t_norm_first=True,
        t_norm_out=True,
        t_layer_scale=True,
        t_gelu=True,
        t_sparse_self_attn=False,
        t_sparse_cross_attn=False,
        t_auto_sparsity=False,
        channels_time=None,
        t_max_period=10000,
        t_weight_pos_embed=1,
    )
    if any(options.get(k, v) != v for k, v in required.items()) or options.get(
        "multi_freqs"
    ):
        raise ValueError("Unsupported HTDemucs checkpoint options")
    if tuple(options.get("sources", SOURCES)) != SOURCES:
        raise ValueError("Unexpected HTDemucs source order")
    cfg = {
        key: options[key] for key in _DEFAULTS if key in options and key != "sources"
    }
    cfg["n_fft"] = options.get("nfft", _DEFAULTS["n_fft"])
    cfg["hop"] = cfg["n_fft"] // 4
    cfg["cross_first"] = int(options.get("t_cross_first", False))
    cfg["freq_embedding"] = int(bool(options.get("freq_emb", 0.2)))
    cfg["hidden_channels"] = int(
        cfg.get("bottom_channels", 512) * options.get("t_hidden_scale", 4)
    )
    if options.get("use_train_segment", True) and "segment" in options:
        cfg["segment_samples"] = int(options["segment"] * SAMPLE_RATE)
    return cfg


def _pack(
    path: Path,
    cfg: dict[str, int],
    signature: str,
    get_value: Callable[[str, tuple[int, ...], str], np.ndarray],
    freq_scale: float,
    stem_weights: Callable[[str, int, int], np.ndarray],
) -> Path:
    writer = TfwWriter(path)
    tensors = {}
    try:
        for name, key, shape, kind in _tensor_specs(cfg):
            value = np.asarray(get_value(key, shape, kind), dtype=np.float32)
            if value.shape != shape:
                raise ValueError(
                    f"Unexpected HTDemucs checkpoint tensor shape for {key}"
                )
            if kind == "matrix" and (
                name.endswith(".attn.w") or name.endswith(".ff_out.w")
            ):
                layer = 1 if name.endswith(".attn.w") else 2
                value = value * stem_weights(key, layer, shape[0])[:, None]
            if kind == "vector" and (
                name.endswith(".attn.b") or name.endswith(".ff_out.b")
            ):
                layer = 1 if name.endswith(".attn.b") else 2
                value = value * stem_weights(key, layer, shape[0])
            if kind == "matrix":
                value = value.reshape(value.shape[0], -1).astype("<f2")
            elif kind == "transpose":
                # Rows are [kernel position, output channel], columns are input channels.
                value = (
                    np.moveaxis(value, (0, 1), (-1, -2))
                    .reshape(-1, value.shape[0])
                    .astype("<f2")
                )
            else:
                value = value.astype("<f4")
                if kind == "embedding":
                    value = value * np.float32(freq_scale)
            if not np.isfinite(value).all():
                raise ValueError(f"Nonfinite HTDemucs tensor {key}")
            offset = writer.write_tensor(name, value)
            tensors[name] = dict(
                offset=offset,
                nbytes=value.nbytes,
                shape=list(value.shape),
                dtype=value.dtype.name,
            )
    except BaseException as error:
        writer._out.__exit__(type(error), error, error.__traceback__)
        raise
    return writer.finish(
        dict(
            format=PACKER_FORMAT,
            version=1,
            config=cfg,
            sig=signature,
            source_names=list(SOURCES),
            tensors=tensors,
        )
    )


def pack_synthetic_weights(
    tfw_path: str | Path, *, seed: int = 0, **config: int
) -> Path:
    """Write deterministic weights using the same schema as a pretrained model."""
    cfg = _config(config)
    rng = np.random.default_rng(seed)

    def value(key: str, shape: tuple[int, ...], kind: str) -> np.ndarray:
        if kind == "norm":
            return rng.uniform(0.75, 1.25, shape)
        if kind == "scale":
            return rng.uniform(0.15, 0.5, shape)
        scale = (
            0.5 / np.sqrt(np.prod(shape[1:]))
            if kind in ("matrix", "transpose")
            else 0.04
        )
        return rng.normal(0.0, scale, shape)

    def gamma(key: str, layer: int, channels: int) -> np.ndarray:
        return rng.uniform(0.15, 0.5, channels).astype(np.float32)

    return _pack(Path(tfw_path), cfg, f"synthetic:{seed}", value, 1, gamma)


def pack_htdemucs_weights(
    model: str | Path = MODEL_ID,
    tfw_path: str | Path | None = None,
    *,
    config: Mapping[str, int] | None = None,
) -> Path:
    """Pack the released model or a local PyTorch zip checkpoint."""
    cache = default_cache_dir(MODEL_ID)
    path = Path(tfw_path) if tfw_path is not None else cache / "htdemucs.tfw"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        source = Path(model)
        if source.is_dir():
            source = source / _CHECKPOINT
        elif str(model) in (MODEL_ID, "demucs") and not source.exists():
            source = cache / _CHECKPOINT
            cache.mkdir(parents=True, exist_ok=True)
            with source.with_suffix(".lock").open("a+b") as download_lock:
                fcntl.flock(download_lock, fcntl.LOCK_EX)
                if not source.exists():
                    with (
                        urllib.request.urlopen(_URL, timeout=60) as response,
                        atomic_output(source) as output,
                    ):
                        digest = hashlib.sha256()
                        while data := response.read(1024 * 1024):
                            output.write(data)
                            digest.update(data)
                        if digest.hexdigest() != _SHA256:
                            raise ValueError(
                                "Unexpected checksum for the released HTDemucs checkpoint"
                            )
        signature = source_signature(
            source,
            version=f"{PACK_VERSION}:" + json.dumps(dict(config or {}), sort_keys=True),
        )
        if path.is_file() and tfw_sidecar_path(path).is_file():
            try:
                meta = validate_tfw(path)
                if meta.get("format") == PACKER_FORMAT and meta.get("sig") == signature:
                    return path
            except ValueError:
                pass
        options, state = _load_checkpoint(source)
        return pack_htdemucs_state(
            state, path, options, config=config, signature=signature
        )


def pack_htdemucs_state(
    state: Mapping[str, np.ndarray],
    path: Path,
    options: Mapping[str, Any],
    *,
    config: Mapping[str, int] | None = None,
    signature: str = "loaded-state",
) -> Path:
    """Pack the exact weights and constructor options of a loaded HTDemucs."""
    cfg = _config(_checkpoint_config(options) | dict(config or {}))

    def get_value(key: str, shape: tuple[int, ...], kind: str) -> np.ndarray:
        if key not in state:
            raise ValueError(f"Missing HTDemucs checkpoint tensor {key}")
        return state[key]

    def gamma(key: str, layer: int, channels: int) -> np.ndarray:
        root = (
            key.split(".self_attn.")[0].split(".cross_attn.")[0]
            if layer == 1
            else key.rsplit(".", 2)[0]
        )
        scale = get_value(f"{root}.gamma_{layer}.scale", (channels,), "scale")
        if scale.shape != (channels,):
            raise ValueError(f"Invalid transformer LayerScale for {root}")
        return scale.astype(np.float32)

    return _pack(
        path,
        cfg,
        signature,
        get_value,
        options.get("freq_emb", 0.2) * options.get("emb_scale", 10),
        gamma,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    print(pack_htdemucs_weights(args.model, args.out))
