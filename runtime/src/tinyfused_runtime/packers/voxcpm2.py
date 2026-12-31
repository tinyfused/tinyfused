# SPDX-License-Identifier: MIT
"""Pack a VoxCPM2 checkpoint into the shared Metal/CUDA TFW layout."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from .idefics3_vlm import _SafetensorsReader
from ._tfw import (
    TfwWriter,
    TorchTensor,
    TorchZip,
    cache_is_fresh,
    default_cache_dir,
    tfw_sidecar_path,
)

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "tfw_voxcpm2"

FORMAT = "tfw_voxcpm2"
PRECISIONS = ("fp16", "bf12", "q8", "q4")
GROUP = 32
ESTIMATOR = "feat_decoder.estimator."
SOURCES = ("config.json", "model.safetensors", "audiovae.pth")


def _integer(value: Any, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(
            f"Expected an integer in [{minimum}, {maximum}], got {value!r}"
        )
    return int(value)


def _real(value: Any, minimum: float, maximum: float) -> float:
    if type(value) not in (int, float) or not minimum <= value <= maximum:
        raise ValueError(f"Expected a number in [{minimum}, {maximum}], got {value!r}")
    return float(value)


def _validate_voxcpm2_core(
    raw: dict[str, Any],
    lm: dict[str, Any],
    cfm: dict[str, Any],
    vae: dict[str, Any],
) -> None:
    checks = (
        raw["architecture"] == "voxcpm2",
        raw["residual_lm_no_rope"] is True,
        type(lm["use_mup"]) is bool,
        cfm["solver"] == "euler",
        cfm["t_scheduler"] == "log-norm",
        vae.get("depthwise", True) is True,
        not vae.get("use_noise_block", False),
        not vae.get("cond_out_layer", False),
        vae.get("cond_type", "scale_bias") == "scale_bias",
    )
    if not all(checks):
        raise ValueError("Unsupported VoxCPM2 model configuration")


def _stack_config(
    lm: dict[str, Any],
    kv_heads: int,
    dim: Any,
    ffn: Any,
    heads: Any,
    layers: Any,
) -> dict[str, Any]:
    heads = _integer(heads, 1, 32)
    dim = _integer(dim, 32, 4096)
    ffn = _integer(ffn, 32, 16384)
    layers = _integer(layers, 1, 64)
    if heads % kv_heads or dim % GROUP or ffn % GROUP:
        raise ValueError("Unsupported transformer dimensions")
    residual = (
        _real(lm["scale_depth"], 0, 100) / math.sqrt(layers)
        if lm["use_mup"]
        else 1.0
    )
    return {
        "dim": dim,
        "ffn": ffn,
        "heads": heads,
        "layers": layers,
        "residual": residual,
    }


def _validate_voxcpm2_audio(
    raw: dict[str, Any], vae: dict[str, Any], dit: dict[str, Any]
) -> tuple[int, int, int, list[int], int, list[int], bool]:
    patch = _integer(raw["patch_size"], 1, 16)
    feat = _integer(raw["feat_dim"], 32, 128)
    fsq = _integer(raw["scalar_quantization_latent_dim"], 32, 4096)
    rates = [_integer(rate, 2, 8) for rate in vae["decoder_rates"]]
    channels = _integer(vae["decoder_dim"], 32, 2048)
    if (
        vae["latent_dim"] != feat
        or feat % GROUP
        or fsq % GROUP
        or not 1 <= len(rates) <= 6
        or math.prod(rates) > 1920
        or channels % (32 << (len(rates) - 1))
    ):
        raise ValueError("Unsupported AudioVAE or quantization geometry")
    boundaries = [_integer(v, 1, 96000) for v in vae["sr_bin_boundaries"]]
    if not boundaries or boundaries != sorted(set(boundaries)):
        raise ValueError("AudioVAE sample rate boundaries must be strictly increasing")
    mean_mode = dit.get("dit_mean_mode", False)
    if type(mean_mode) is not bool:
        raise ValueError("dit_mean_mode must be boolean")
    return patch, feat, fsq, rates, channels, boundaries, mean_mode


def _config(raw: dict[str, Any]) -> dict[str, Any]:
    lm, enc, dit, vae = (
        raw[key]
        for key in ("lm_config", "encoder_config", "dit_config", "audio_vae_config")
    )
    cfm = dit["cfm_config"]
    _validate_voxcpm2_core(raw, lm, cfm, vae)
    head_dim = _integer(lm["kv_channels"], 128, 128)
    kv_heads = _integer(lm["num_key_value_heads"], 1, 16)

    base = _stack_config(
        lm,
        kv_heads,
        lm["hidden_size"],
        lm["intermediate_size"],
        lm["num_attention_heads"],
        lm["num_hidden_layers"],
    )
    res = _stack_config(
        lm, kv_heads, base["dim"], base["ffn"], base["heads"], raw["residual_lm_num_layers"]
    )
    if any(local["kv_channels"] != head_dim for local in (enc, dit)):
        raise ValueError("Local transformers must use the LM head dimension")
    patch, feat, fsq, rates, channels, boundaries, mean_mode = _validate_voxcpm2_audio(
        raw, vae, dit
    )
    return {
        "base": base,
        "res": res,
        "enc": _stack_config(
            lm, kv_heads, enc["hidden_dim"], enc["ffn_dim"], enc["num_heads"], enc["num_layers"]
        ),
        "dit": _stack_config(
            lm, kv_heads, dit["hidden_dim"], dit["ffn_dim"], dit["num_heads"], dit["num_layers"]
        ),
        "vocab": _integer(lm["vocab_size"], 105, 262144),
        "embed_scale": _real(lm["scale_emb"], 0, 100) if lm["use_mup"] else 1.0,
        "epsilon": _real(lm["rms_norm_eps"], 1e-12, 1.0),
        "kv_heads": kv_heads,
        "max_length": _integer(
            raw["max_length"], 1, min(lm["max_position_embeddings"], 32768)
        ),
        "patch": patch,
        "feat": feat,
        "fsq": fsq,
        "fsq_scale": _real(raw["scalar_quantization_scale"], 1, 1024),
        "cfg": _real(cfm["inference_cfg_rate"], 0, 100),
        "mean_mode": int(mean_mode),
        "channels": channels,
        "rates": rates,
        "sr_bin_boundaries": boundaries,
        "sample_rate": _integer(vae["out_sample_rate"], 1, 96000),
    }


def _rope(raw: dict[str, Any], count: int) -> Any:
    lm = raw["lm_config"]
    scaling = lm["rope_scaling"]
    original = _integer(scaling["original_max_position_embeddings"], 2, 32768)
    length = _integer(lm["max_position_embeddings"], original, 32768)
    if scaling["type"] != "longrope":
        raise ValueError("Expected LongRoPE")
    for key in ("short_factor", "long_factor"):
        if len(scaling[key]) != 64:
            raise ValueError("LongRoPE requires 64 factors per band")
    key = "long_factor" if length > original else "short_factor"
    # Fold in float64 before rounding to the file dtype on each host.
    factors = np.array([_real(v, 1e-6, 1e6) for v in scaling[key]], dtype=np.float64)
    inverse = _real(lm["rope_theta"], 2, 1e8) ** (-np.arange(64, dtype=np.float64) / 64)
    phase = (np.arange(count, dtype=np.float64)[:, None] / factors) * inverse
    scale = math.sqrt(1 + math.log(length / original) / math.log(original))
    return np.stack((np.cos(phase) * scale, np.sin(phase) * scale), axis=-1)


class _Writer:
    def __init__(self, writer: TfwWriter, precision: str) -> None:
        self.writer = writer
        self.precision = precision
        self.escapes: dict[str, int] = {}

    def put(self, name: str, data: Any, dtype: str = "<f4") -> None:
        self.writer.write_tensor(name, np.asarray(data, dtype=dtype))

    def matrix(self, name: str, values: Any, *, compact: bool = True) -> None:
        if not compact or self.precision == "fp16":
            self.put(name, values, "<f2")
            return
        if self.precision == "bf12":
            bits = np.asarray(values, dtype="<f2").view("<u2")
            sign = bits & 0x8000
            mag = bits & 0x7FFF
            rounded = (mag + 3 + ((mag >> 3) & 1)) & 0x7FF8
            escaped = rounded >= 0x4000
            rows, cols = np.nonzero(escaped)
            self.escapes[name] = len(rows)
            codes = np.where(escaped, 0, (sign >> 4) | (rounded >> 3))
            self.put(name, codes >> 4, "u1")
            self.put(
                name + ".low", (codes[:, ::2] & 15) | ((codes[:, 1::2] & 15) << 4), "u1"
            )
            counts = np.bincount(rows, minlength=values.shape[0])
            self.put(name + ".rows", np.r_[0, np.cumsum(counts)], "<u4")
            self.put(name + ".cols", cols if len(cols) else [0], "<u2")
            self.put(name + ".esc", values[rows, cols] if len(cols) else [0], "<f2")
            return
        groups = values.reshape(-1, values.shape[-1] // GROUP, GROUP)
        limit = 127 if self.precision == "q8" else 7
        scales = np.maximum(np.max(np.abs(groups), axis=-1) / limit, 2**-24).astype(
            "<f2"
        )
        quant = np.clip(np.rint(groups / scales[..., None]), -limit, limit).astype("i1")
        quant = quant.reshape(values.shape)
        if self.precision == "q8":
            self.put(name, quant, "i1")
        else:
            codes = quant + 8
            self.put(name, codes[:, ::2] | (codes[:, 1::2] << 4), "u1")
        self.put(name + ".scale", scales, "<f2")


_Get = Callable[[str, tuple[int, ...]], Any]


def _model(out: _Writer, get: _Get, cfg: dict[str, Any]) -> None:
    base, enc, dit = (cfg[key]["dim"] for key in ("base", "enc", "dit"))
    feat, fsq, kv = (cfg[key] for key in ("feat", "fsq", "kv_heads"))
    out.matrix(
        "embed", get("base_lm.embed_tokens.weight", (cfg["vocab"], base)), compact=False
    )
    for name, prefix in (
        ("base", "base_lm"),
        ("res", "residual_lm"),
        ("enc", "feat_encoder.encoder"),
        ("dit", ESTIMATOR + "decoder"),
    ):
        d = cfg[name]
        dim, ffn, q = d["dim"], d["ffn"], d["heads"] * 128
        for layer in range(d["layers"]):
            src = f"{prefix}.layers.{layer}."
            dst = f"{name}.{layer}."
            for target, key in (
                ("norm", "input_layernorm"),
                ("post", "post_attention_layernorm"),
            ):
                out.put(dst + target, get(src + key + ".weight", (dim,)))
            out.matrix(
                dst + "qkv",
                np.concatenate(
                    [
                        get(src + f"self_attn.{proj}_proj.weight", (rows, dim))
                        for proj, rows in (("q", q), ("k", kv * 128), ("v", kv * 128))
                    ]
                ),
            )
            out.matrix(dst + "o", get(src + "self_attn.o_proj.weight", (dim, q)))
            out.matrix(
                dst + "gu",
                np.concatenate(
                    [
                        get(src + f"mlp.{proj}_proj.weight", (ffn, dim))
                        for proj in ("gate", "up")
                    ]
                ),
            )
            out.matrix(dst + "down", get(src + "mlp.down_proj.weight", (dim, ffn)))
        out.put(name + ".norm", get(prefix + ".norm.weight", (dim,)))
    out.put("enc.cls", get("feat_encoder.special_token", (1, 1, 1, enc)))
    for name, source, rows, cols in (
        ("enc.in", "feat_encoder.in_proj", enc, feat),
        ("enc.lm", "enc_to_lm_proj", base, enc),
        ("fsq.in", "fsq_layer.in_proj", fsq, base),
        ("fsq.out", "fsq_layer.out_proj", base, fsq),
        ("stop.in", "stop_proj", base, base),
        ("stop.out", "stop_head", 2, base),
        ("fusion", "fusion_concat_proj", base, base * 2),
        ("dit.base", "lm_to_dit_proj", dit, base),
        ("dit.res", "res_to_dit_proj", dit, base),
        ("dit.in", ESTIMATOR + "in_proj", dit, feat),
        ("dit.cond", ESTIMATOR + "cond_proj", dit, feat),
        ("dit.out", ESTIMATOR + "out_proj", feat, dit),
        ("dit.time.in", ESTIMATOR + "time_mlp.linear_1", dit, dit),
        ("dit.time.out", ESTIMATOR + "time_mlp.linear_2", dit, dit),
        ("dit.delta.in", ESTIMATOR + "delta_time_mlp.linear_1", dit, dit),
        ("dit.delta.out", ESTIMATOR + "delta_time_mlp.linear_2", dit, dit),
    ):
        out.matrix(name, get(source + ".weight", (rows, cols)))
        if name != "stop.out":
            out.put(name + ".b", get(source + ".bias", (rows,)))


def _audio(out: _Writer, get: _Get, cfg: dict[str, Any]) -> None:
    prefix = "decoder.model."
    boundaries = cfg["sr_bin_boundaries"]
    if list(get("decoder.sr_bin_boundaries", (len(boundaries),))) != boundaries:
        raise ValueError("AudioVAE sample rate boundaries disagree with config.json")

    def norm(source: str, shape: tuple[int, int, int]) -> Any:
        weight = np.asarray(get(source + ".weight_v", shape), dtype=np.float64)
        gain = np.asarray(get(source + ".weight_g", (shape[0], 1, 1)), dtype=np.float64)
        denom = np.sqrt(np.sum(weight * weight, axis=(1, 2), keepdims=True))
        return weight * np.divide(
            gain, denom, out=np.zeros_like(gain), where=denom != 0
        )

    def conv(name: str, source: str, shape: tuple[int, int, int]) -> None:
        weight = norm(source, shape)
        if shape[1] == 1:
            out.put(name, weight.reshape(shape[0], shape[2]))
        else:
            out.matrix(
                name, weight.transpose(0, 2, 1).reshape(shape[0], -1), compact=False
            )
        out.put(name + ".b", get(source + ".bias", (shape[0],)))

    def snake(name: str, source: str, channels: int) -> None:
        out.put(name, get(source + ".alpha", (1, channels, 1)))

    channels, feat = cfg["channels"], cfg["feat"]
    conv("audio.in", prefix + "0", (feat, 1, 7))
    conv("audio.proj", prefix + "1", (channels, feat, 1))
    for index, stride in enumerate(cfg["rates"]):
        layer = index + 2
        stage, source = f"audio.{index}.", f"{prefix}{layer}.block."
        condition = f"decoder.sr_cond_model.{layer}."
        for key in ("scale", "bias"):
            out.put(
                stage + key,
                get(condition + key + "_embed.weight", (len(boundaries) + 1, channels)),
            )
        snake(stage + "snake", source + "0", channels)
        up = norm(source + "1", (channels, channels // 2, 2 * stride))
        out.matrix(
            stage + "up", up.transpose(2, 1, 0).reshape(-1, channels), compact=False
        )
        channels //= 2
        out.put(stage + "up.b", get(source + "1.bias", (channels,)))
        for unit in range(3):
            block = f"{source}{unit + 2}.block."
            target = f"{stage}{unit}."
            snake(target + "snake", block + "0", channels)
            conv(target + "depth", block + "1", (channels, 1, 7))
            snake(target + "post", block + "2", channels)
            conv(target + "point", block + "3", (channels, channels, 1))
    last = len(cfg["rates"]) + 2
    snake("audio.snake", prefix + str(last), channels)
    conv("audio.out", prefix + str(last + 1), (1, channels, 7))


def resolve_model_dir(source: str | Path, *, tokenizer: bool = False) -> Path:
    local = Path(source).expanduser()
    if local.is_dir():
        return local
    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

    patterns = [*SOURCES]
    if tokenizer:
        patterns = ["tokenizer.json"]
    return Path(snapshot_download(repo_id=str(source), allow_patterns=patterns))


def _signature(paths: list[Path], precision: str) -> str:
    digest = hashlib.sha256(f"{PACK_VERSION}:{precision}:wide-folding".encode("utf-8"))
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.stat().st_size.to_bytes(8, "little"))
        with path.open("rb") as file:
            while chunk := file.read(4 << 20):
                digest.update(chunk)
    return digest.hexdigest()


def pack_voxcpm2_weights(
    source: str | Path,
    out_tfw_path: str | Path,
    *,
    precision: str = "fp16",
    force: bool = False,
) -> Path:
    """Pack inference weights and the folded decoder, without importing PyTorch."""
    precision = precision.lower()
    if precision not in PRECISIONS:
        raise ValueError(f"Choose a precision from {PRECISIONS}")
    model = resolve_model_dir(source)
    target = Path(out_tfw_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    directory = os.open(target.parent, os.O_RDONLY)
    try:
        # Serializes publication of both files, including packs from either backend.
        fcntl.flock(directory, fcntl.LOCK_EX)
        return _pack(model, target, precision, force)
    finally:
        os.close(directory)


def _pack(model: Path, target: Path, precision: str, force: bool) -> Path:
    paths = [model / name for name in SOURCES]
    sig = _signature(paths, precision)
    if not force and cache_is_fresh(tfw_sidecar_path(target), sig, target):
        return target
    raw = json.loads(paths[0].read_text(encoding="utf-8"))
    cfg = _config(raw)
    store = _SafetensorsReader(paths[1])
    try:
        with TorchZip(paths[2]) as archive:
            root = archive.load()
            audio = root.get("state_dict", root) if isinstance(root, dict) else None
            if not isinstance(audio, dict):
                raise ValueError("Expected an AudioVAE tensor dictionary")
            remaining = set(store.entries)

            def get_model(key: str, shape: tuple[int, ...]) -> Any:
                entry = store.entries.get(key)
                if entry is None or entry["shape"] != list(shape):
                    raise ValueError(f"Expected {key} with shape {shape}")
                remaining.remove(key)
                return store.get_f32(key)

            def get_audio(key: str, shape: tuple[int, ...]) -> Any:
                tensor = audio.get(key)
                if not isinstance(tensor, TorchTensor) or tensor.shape != shape:
                    raise ValueError(f"Expected AudioVAE {key} with shape {shape}")
                return archive.array(tensor).astype(np.float32, copy=False)

            writer = TfwWriter(target)
            try:
                out = _Writer(writer, precision)
                out.put("rope", _rope(raw, cfg["max_length"]))
                _model(out, get_model, cfg)
                if remaining:
                    raise ValueError(f"Unexpected VoxCPM2 tensors: {sorted(remaining)}")
                _audio(out, get_audio, cfg)
            except BaseException as exc:
                writer._out.__exit__(type(exc), exc, exc.__traceback__)
                raise
            return writer.finish(
                {
                    "format": FORMAT,
                    "arch": "voxcpm2",
                    "precision": precision,
                    "config": cfg,
                    "escapes": out.escapes,
                    "source_signature": sig,
                }
            )
    finally:
        store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Hugging Face model ID or checkpoint directory")
    parser.add_argument("-o", "--out", type=Path)
    parser.add_argument("--precision", choices=PRECISIONS, default="fp16")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    slug = args.source.strip("/").replace("/", "__")
    target = args.out or default_cache_dir("voxcpm2") / f"{slug}-{args.precision}.tfw"
    print(
        pack_voxcpm2_weights(
            args.source, target, precision=args.precision, force=args.force
        )
    )


if __name__ == "__main__":
    main()
