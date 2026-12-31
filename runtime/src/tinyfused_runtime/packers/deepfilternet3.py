# SPDX-License-Identifier: MIT OR Apache-2.0
"""Pack DeepFilterNet3 checkpoints for the Metal and CUDA GPU schedule."""

from __future__ import annotations

import argparse
import configparser
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._tfw import TfwWriter, load_torch_zip

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "1"

PACKER_FORMAT = "tfw_deepfilternet3"
DEFAULTS = {
    "sr": 48000,
    "fft": 960,
    "hop": 480,
    "nb_erb": 32,
    "nb_df": 96,
    "df_order": 5,
    "conv_ch": 64,
    "emb_hidden": 256,
    "df_hidden": 256,
    "groups": 8,
    "df_lookahead": 2,
    "conv_lookahead": 2,
    "min_erb_bins": 2,
    "norm_alpha": 0.99,
    "lsnr_min": -15.0,
    "lsnr_max": 35.0,
    "pf_beta": 0.0,
    "conv_in_kt": 3,
    "conv_in_kf": 3,
    "conv_kt": 1,
    "conv_kf": 3,
    "convt_kt": 1,
    "convt_kf": 3,
    "df_pathway_kt": 5,
}


def _round8(size: int) -> int:
    return (size + 7) // 8 * 8


def _norm_alpha(hop: int, sr: int, tau: float) -> float:
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError("DeepFilterNet3 normalization time constant must be positive")
    alpha = math.exp(-hop / sr / tau)
    for digits in range(3, 17):
        rounded = round(alpha, digits)
        if rounded < 1:
            return rounded
    raise ValueError("DeepFilterNet3 normalization decay rounds to one")


def _load_ini_config(path: str | Path, values: dict[str, Any]) -> None:
    ini = configparser.ConfigParser(interpolation=None)
    with Path(path).open(encoding="utf-8") as file:
        ini.read_file(file)
    audio, model = ini["df"], ini["deepfilternet"]
    for key in ("sr", "nb_erb", "nb_df", "df_order", "df_lookahead"):
        values[key] = audio.getint(key, fallback=values[key])
    for key, source in (
        ("fft", "fft_size"),
        ("hop", "hop_size"),
        ("min_erb_bins", "min_nb_erb_freqs"),
    ):
        values[key] = audio.getint(source, fallback=values[key])
    for key, source in (
        ("conv_ch", "conv_ch"),
        ("emb_hidden", "emb_hidden_dim"),
        ("df_hidden", "df_hidden_dim"),
        ("groups", "linear_groups"),
        ("conv_lookahead", "conv_lookahead"),
        ("df_pathway_kt", "df_pathway_kernel_size_t"),
    ):
        values[key] = model.getint(source, fallback=values[key])
    for key, source in (
        ("conv_in", "conv_kernel_inp"),
        ("conv", "conv_kernel"),
        ("convt", "convt_kernel"),
    ):
        if source in model:
            values[key + "_kt"], values[key + "_kf"] = map(int, model[source].split(","))
    for key, source in (
        ("enc_skip", "emb_gru_skip_enc"),
        ("erb_skip", "emb_gru_skip"),
        ("df_skip", "df_gru_skip"),
    ):
        mode = model.get(source, "none").lower()
        if mode not in ("none", "identity", "groupedlinear"):
            raise ValueError(f"Unsupported {source}: {mode}")
        values[key] = ("none", "identity", "groupedlinear").index(mode)
    values["norm_alpha"] = _norm_alpha(
        values["hop"], values["sr"], audio.getfloat("norm_tau", 1.0)
    )
    for key in ("lsnr_min", "lsnr_max"):
        values[key] = audio.getfloat(key, fallback=values[key])
    if model.getboolean("mask_pf", fallback=False):
        values["pf_beta"] = model.getfloat("pf_beta", fallback=0.02)
    values["lsnr_dropout"] = model.getboolean("lsnr_dropout", fallback=False)
    if model.getint("df_n_iter", fallback=1) != 1:
        raise ValueError("DeepFilterNet3 requires a single deep filtering pass")


def _validate_fft_factors(fft: int) -> None:
    remaining = fft
    for radix in (2, 3, 5, 7):
        while remaining % radix == 0:
            remaining //= radix
    if remaining != 1:
        raise ValueError("DeepFilterNet3 FFT factors must be 2, 3, 5 or 7")


def _validate_df_config(values: dict[str, Any]) -> None:
    if values.get("lsnr_dropout"):
        raise ValueError("DeepFilterNet3 LSNR dropout is unsupported")
    fft, hop, erb, df = (values[key] for key in ("fft", "hop", "nb_erb", "nb_df"))
    valid_dims = (
        values["sr"] == 48000,
        4 <= fft <= 2048 and fft % 2 == 0,
        1 <= hop <= fft // 2 and fft % hop == 0,
        8 <= erb <= fft // 2 + 1 and erb % 8 == 0,
        2 <= df <= fft // 2 - 1 and df % 2 == 0,
    )
    if not all(valid_dims):
        raise ValueError("Invalid 48 kHz DeepFilterNet3 FFT, hop, ERB or DF dimensions")
    _validate_fft_factors(fft)
    if values["convt_kf"] != 3:
        raise ValueError(
            "DeepFilterNet3 transpose kernels require a frequency width of three"
        )
    for key, upper in (
        ("conv_ch", 256),
        ("emb_hidden", 512),
        ("df_hidden", 512),
        ("df_order", 16),
        ("groups", 256),
        ("min_erb_bins", 32),
    ):
        if not 1 <= values[key] <= upper:
            raise ValueError(f"Invalid DeepFilterNet3 {key}")
    if not (
        0 <= values["df_lookahead"] < values["df_order"]
        and values["df_lookahead"] <= values["conv_lookahead"] <= 16
    ):
        raise ValueError("Invalid DeepFilterNet3 lookahead")
    if not (
        0 <= values["norm_alpha"] < 1
        and 0 <= values["pf_beta"] <= 1
        and -100 <= values["lsnr_min"] <= values["lsnr_max"] <= 100
    ):
        raise ValueError("Invalid DeepFilterNet3 normalization or gain parameters")


def _config(config: Mapping[str, Any] | str | Path | None) -> dict[str, Any]:
    values: dict[str, Any] = dict(DEFAULTS)
    if isinstance(config, Mapping):
        values.update(config)
    elif config is not None:
        _load_ini_config(config, values)
    if isinstance(config, Mapping) and "norm_alpha" not in config:
        values["norm_alpha"] = _norm_alpha(values["hop"], values["sr"], 1.0)
    _validate_df_config(values)
    return values


def _erb_widths(cfg: Mapping[str, Any]) -> list[int]:
    fft, count, minimum = (cfg[key] for key in ("fft", "nb_erb", "min_erb_bins"))
    scale = np.float32(24.7) * np.float32(9.265)
    step = np.float32(9.265) * np.log1p(np.float32(24000) / scale) / np.float32(count)
    widths = []
    previous = excess = 0
    for band in range(1, count + 1):
        hz = scale * (
            np.exp(np.float32(band) * step / np.float32(9.265)) - np.float32(1)
        )
        edge = math.floor(hz / (np.float32(48000) / fft) + 0.5)
        width = edge - previous - excess
        widths.append(max(width, minimum))
        previous, excess = edge, max(0, minimum - width)
    widths[-1] += fft // 2 + 1 - sum(widths)
    if widths[-1] <= 0:
        raise ValueError("Invalid minimum ERB bandwidth")
    return widths


def _convolutions(cfg: Mapping[str, Any]) -> list[tuple[str, int, int, int, int, bool]]:
    c = cfg["conv_ch"]
    ki, fi = cfg["conv_in_kt"], cfg["conv_in_kf"]
    kt, kf = cfg["conv_kt"], cfg["conv_kf"]
    ut, uf = cfg["convt_kt"], cfg["convt_kf"]
    return [
        ("enc.erb_conv0", 1, c, ki, fi, False),
        ("enc.erb_conv1", c, c, kt, kf, False),
        ("enc.erb_conv2", c, c, kt, kf, False),
        ("enc.erb_conv3", c, c, kt, kf, False),
        ("enc.df_conv0", 2, c, ki, fi, False),
        ("enc.df_conv1", c, c, kt, kf, False),
        ("erb_dec.conv3p", c, c, 1, 1, False),
        ("erb_dec.convt3", c, c, kt, kf, False),
        ("erb_dec.conv2p", c, c, 1, 1, False),
        ("erb_dec.convt2", c, c, ut, uf, True),
        ("erb_dec.conv1p", c, c, 1, 1, False),
        ("erb_dec.convt1", c, c, ut, uf, True),
        ("erb_dec.conv0p", c, c, 1, 1, False),
        ("erb_dec.conv0_out", c, 1, kt, kf, False),
        ("df_dec.df_convp", c, 2 * cfg["df_order"], cfg["df_pathway_kt"], 1, False),
    ]


def _mat(weight: np.ndarray) -> np.ndarray:
    rows, cols = weight.shape
    return np.pad(weight, ((0, _round8(rows) - rows), (0, _round8(cols) - cols)))


def _collect_conv_layers(
    state: Mapping[str, np.ndarray], name: str, kt: int, kf: int
) -> list[tuple[int, np.ndarray]]:
    prefix = name + "."
    layers = sorted(
        (int(k[len(prefix) : -7]), w)
        for k, w in state.items()
        if k.startswith(prefix)
        and k.endswith(".weight")
        and w.ndim == 4
        and k[len(prefix) : -7].isdigit()
    )
    if not 1 <= len(layers) <= 2 or not (1 <= kt <= 16 and 1 <= kf <= 15 and kf % 2):
        raise ValueError(f"Invalid convolution {name}")
    return layers


def _normalize_conv_weight(
    name: str,
    w: np.ndarray,
    ci: int,
    co: int,
    kt: int,
    kf: int,
    transpose: bool,
) -> tuple[np.ndarray, int]:
    divisor = w.shape[1]
    if not divisor or (co if transpose else ci) % divisor:
        raise ValueError(f"Invalid convolution groups in {name}")
    groups = (co if transpose else ci) // divisor
    if ci % groups or co % groups:
        raise ValueError(f"Invalid convolution groups in {name}")
    expected = (ci, co // groups, kt, kf) if transpose else (co, ci // groups, kt, kf)
    if w.shape != expected:
        raise ValueError(f"{name} has shape {w.shape}, expected {expected}")
    if transpose:
        w = w.reshape(groups, ci // groups, co // groups, kt, kf)
        w = w.transpose(0, 2, 1, 3, 4).reshape(co, ci // groups, kt, kf)
    return w, groups


def _bn_scale(
    state: Mapping[str, np.ndarray],
    name: str,
    bn: str,
    bias: np.ndarray,
    co: int,
) -> np.ndarray:
    variance = state[f"{bn}.running_var"]
    bn_tensors = (
        bias,
        variance,
        state[f"{bn}.weight"],
        state[f"{bn}.bias"],
        state[f"{bn}.running_mean"],
    )
    if any(v.shape != (co,) for v in bn_tensors) or np.any(variance < 0):
        raise ValueError(f"Invalid batch normalization in {name}")
    return state[f"{bn}.weight"] / np.sqrt(variance + np.float32(1e-5))


def _pack_conv(
    state: Mapping[str, np.ndarray],
    dest: dict[str, np.ndarray],
    spec: tuple[str, int, int, int, int, bool],
) -> None:
    name, ci, co, kt, kf, transpose = spec
    layers = _collect_conv_layers(state, name, kt, kf)
    index, raw_w = layers[0]
    w, groups = _normalize_conv_weight(name, raw_w, ci, co, kt, kf, transpose)
    bias = state.get(f"{name}.{index}.bias", np.zeros(co, np.float32))
    tail = layers[-1][0]
    bn = f"{name}.{tail + 1}"
    scale = _bn_scale(state, name, bn, bias, co)
    if len(layers) == 2:
        point = layers[1][1]
        if point.shape != (co, co, 1, 1):
            raise ValueError(f"Invalid pointwise convolution in {name}")
        point = point[:, :, 0, 0]
        bias = point @ bias + state.get(f"{name}.{tail}.bias", 0.0)
        dest[name + ".point"] = _mat(scale[:, None] * point)
    else:
        w = w * scale[:, None, None, None]
    dest[name + ".bias"] = (bias - state[f"{bn}.running_mean"]) * scale + state[
        f"{bn}.bias"
    ]
    if groups == 1 and len(layers) == 1:
        dest[name + ".weight"] = _mat(w.transpose(0, 2, 3, 1).reshape(co, -1))
    else:
        dest[name + ".weight"] = w.transpose(2, 3, 1, 0)


def _pack_linear(
    dest: dict[str, np.ndarray],
    name: str,
    weight: np.ndarray,
    ci: int,
    co: int,
) -> None:
    if weight.ndim == 2:
        if weight.shape != (co, ci):
            raise ValueError(f"Invalid linear shape for {name}: {weight.shape}")
        weight = weight.T[None, :, :]
    if weight.ndim != 3:
        raise ValueError(f"Invalid grouped linear {name}")
    groups, k, n = weight.shape
    if not 1 <= groups <= 256 or groups * k != ci or groups * n != co:
        raise ValueError(f"Invalid grouped linear shape for {name}: {weight.shape}")
    packed = weight.transpose(0, 2, 1)
    dest[name] = _mat(packed[0])[None] if groups == 1 else packed


def _pack_gru(
    state: Mapping[str, np.ndarray],
    dest: dict[str, np.ndarray],
    name: str,
    hidden: int,
    ci: int,
    co: int | None,
) -> int:
    _pack_linear(dest, name + ".in", state[name + ".linear_in.0.weight"], ci, hidden)
    if co is not None:
        _pack_linear(
            dest, name + ".out", state[name + ".linear_out.0.weight"], hidden, co
        )
    count = sum(key.startswith(name + ".gru.weight_ih_l") for key in state)
    if not 1 <= count <= 8:
        raise ValueError(f"Invalid recurrent layer count in {name}")
    for layer in range(count):
        prefix = f"{name}.layer{layer}"
        gi, gh, bi, bh = (
            state[f"{name}.gru.{key}_l{layer}"]
            for key in (
                "weight_ih",
                "weight_hh",
                "bias_ih",
                "bias_hh",
            )
        )
        if (
            gi.shape != (3 * hidden, hidden)
            or gh.shape != gi.shape
            or bi.shape != (3 * hidden,)
            or bh.shape != bi.shape
        ):
            raise ValueError(f"Invalid recurrent tensor shape in {prefix}")
        dest[prefix + ".ih"] = _mat(gi)
        gates = gh.reshape(3, hidden, hidden).transpose(2, 1, 0)
        dest[prefix + ".hh"] = np.pad(gates, ((0, 0), (0, 0), (0, 1)))
        dest[prefix + ".bias"] = np.stack((bi, bh))
    return count


def _pack_state(
    state: Mapping[str, np.ndarray], cfg: dict[str, Any]
) -> dict[str, np.ndarray]:
    dest: dict[str, np.ndarray] = {}
    c, erb, df, emb, dh, order = (
        cfg[key]
        for key in ("conv_ch", "nb_erb", "nb_df", "emb_hidden", "df_hidden", "df_order")
    )
    width = c * erb // 4
    for spec in _convolutions(cfg):
        _pack_conv(state, dest, spec)
    w = state["enc.emb_gru.linear_in.0.weight"]
    cfg["enc_concat"] = int(w.ndim == 3 and w.shape[0] * w.shape[1] == 2 * width)
    _pack_linear(
        dest, "enc.df_fc_emb", state["enc.df_fc_emb.0.weight"], c * df // 2, width
    )
    enc_in = width * (1 + cfg["enc_concat"])
    cfg["enc_layers"] = _pack_gru(state, dest, "enc.emb_gru", emb, enc_in, width)
    cfg["erb_layers"] = _pack_gru(state, dest, "erb_dec.emb_gru", emb, width, width)
    cfg["df_layers"] = _pack_gru(state, dest, "df_dec.df_gru", dh, width, None)
    for mode, name, ci, co in (
        ("enc_skip", "enc.emb_gru.gru_skip", enc_in, width),
        ("erb_skip", "erb_dec.emb_gru.gru_skip", width, width),
        ("df_skip", "df_dec.df_skip", width, dh),
    ):
        weight = state.get(name + ".weight")
        if weight is not None:
            _pack_linear(dest, name, weight, ci, co)
            cfg[mode] = 2
        else:
            cfg[mode] = int(cfg.get(mode, 0))
            if cfg[mode] not in (0, 1) or (cfg[mode] == 1 and ci != co):
                raise ValueError(f"Invalid or missing skip projection {name}")
    _pack_linear(dest, "enc.lsnr", state["enc.lsnr_fc.0.weight"], width, 1)
    dest["enc.lsnr.bias"] = state["enc.lsnr_fc.0.bias"]
    if dest["enc.lsnr.bias"].shape != (1,):
        raise ValueError("Invalid LSNR bias")
    _pack_linear(
        dest, "df_dec.df_out", state["df_dec.df_out.0.weight"], dh, df * order * 2
    )
    return dest


def synthetic_state(
    config: Mapping[str, Any] | None = None, *, seed: int = 0
) -> dict[str, np.ndarray]:
    """Return deterministic upstream-shaped tensors, including nontrivial BN statistics."""
    cfg = _config(config)
    rng = np.random.default_rng(seed)
    state: dict[str, np.ndarray] = {}

    def normal(shape: tuple[int, ...], scale: float = 1.0) -> np.ndarray:
        return rng.standard_normal(shape, dtype=np.float32) * np.float32(scale)

    for name, ci, co, kt, kf, trans in _convolutions(cfg):
        g = math.gcd(ci, co)
        point = g > 1 and max(kt, kf) > 1
        index = int(kt > 1)
        shape = (ci, co // g, kt, kf) if trans else (co, ci // g, kt, kf)
        state[f"{name}.{index}.weight"] = normal(
            shape, 0.5 / math.sqrt(ci // g * kt * kf)
        )
        if point:
            index += 1
            state[f"{name}.{index}.weight"] = normal(
                (co, co, 1, 1), 0.7 / math.sqrt(co)
            )
        bn = f"{name}.{index + 1}"
        state[bn + ".weight"] = 1 + normal((co,), 0.1)
        state[bn + ".bias"] = normal((co,), 0.08)
        state[bn + ".running_mean"] = normal((co,), 0.08)
        state[bn + ".running_var"] = np.exp(normal((co,), 0.2))

    def linear(name: str, ci: int, co: int, scale: float = 0.7) -> None:
        groups = math.gcd(cfg["groups"], math.gcd(ci, co))
        state[name + ".weight"] = normal(
            (groups, ci // groups, co // groups), scale / math.sqrt(ci // groups)
        )

    def gru(name: str, ci: int, h: int, co: int | None, layers: int) -> None:
        linear(name + ".linear_in.0", ci, h)
        for i in range(layers):
            for source in ("ih", "hh"):
                state[f"{name}.gru.weight_{source}_l{i}"] = normal(
                    (3 * h, h), 0.7 / math.sqrt(h)
                )
                state[f"{name}.gru.bias_{source}_l{i}"] = normal((3 * h,), 0.12)
        if co is not None:
            linear(name + ".linear_out.0", h, co)

    c, erb, df, emb, dh, order = (
        cfg[key]
        for key in ("conv_ch", "nb_erb", "nb_df", "emb_hidden", "df_hidden", "df_order")
    )
    width = c * erb // 4
    enc_in = width * (1 + int(bool(cfg.get("enc_concat", False))))
    linear("enc.df_fc_emb.0", c * df // 2, width)
    gru("enc.emb_gru", enc_in, emb, width, cfg.get("enc_layers", 1))
    gru("erb_dec.emb_gru", width, emb, width, cfg.get("erb_layers", 2))
    gru("df_dec.df_gru", width, dh, None, cfg.get("df_layers", 2))
    for mode, name, ci, co, default in (
        ("enc_skip", "enc.emb_gru.gru_skip", enc_in, width, 0),
        ("erb_skip", "erb_dec.emb_gru.gru_skip", width, width, 0),
        ("df_skip", "df_dec.df_skip", width, dh, 2),
    ):
        if cfg.get(mode, default) == 2:
            linear(name, ci, co)
    state["enc.lsnr_fc.0.weight"] = normal((1, width), 0.7 / math.sqrt(width))
    state["enc.lsnr_fc.0.bias"] = normal((1,), 0.15)
    linear("df_dec.df_out.0", dh, df * order * 2, 0.8)
    return state


def _resolve_df_source(
    source: str | Path,
    config: Mapping[str, Any] | str | Path | None,
) -> tuple[Any, Mapping[str, Any] | str | Path | None]:
    path = Path(source)
    if path.is_dir():
        candidates = sorted((path / "checkpoints").glob("*.best"))
        if not candidates:
            candidates = sorted((path / "checkpoints").glob("*.ckpt"))
        if len(candidates) != 1:
            raise ValueError("Specify a unique DeepFilterNet3 checkpoint file")
        path = candidates[0]
    if config is None:
        config = next(
            (
                p
                for p in (path.parent / "config.ini", path.parent.parent / "config.ini")
                if p.is_file()
            ),
            None,
        )
    if path.suffix == ".safetensors":
        from safetensors.numpy import load_file  # type: ignore[import-not-found]

        return load_file(path), config
    return load_torch_zip(path), config


def _to_f32_array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().float().numpy()
    return np.asarray(value, dtype=np.float32)


def _normalize_df_state(source: Any) -> dict[str, np.ndarray]:
    if not isinstance(source, Mapping):
        raise ValueError("Expected a DeepFilterNet3 state dictionary")
    for key in ("state_dict", "model_state_dict", "model"):
        nested = source.get(key)
        if isinstance(nested, Mapping):
            source = nested
            break
    return {
        key.removeprefix("module.").removeprefix("_orig_mod."): _to_f32_array(value)
        for key, value in source.items()
    }


def _extract_erb_widths(
    state: Mapping[str, np.ndarray], cfg: Mapping[str, Any]
) -> list[int]:
    if "mask.erb_inv_fb" not in state:
        return _erb_widths(cfg)
    inverse = state["mask.erb_inv_fb"]
    if inverse.shape != (cfg["nb_erb"], cfg["fft"] // 2 + 1):
        raise ValueError("Invalid inverse ERB filterbank dimensions")
    counts = (inverse != 0).sum(axis=1)
    indices = np.repeat(np.arange(cfg["nb_erb"]), counts)
    if (
        np.any(counts == 0)
        or indices.size != inverse.shape[1]
        or not np.array_equal(
            inverse.T,
            np.eye(cfg["nb_erb"], dtype=np.float32)[indices],
        )
    ):
        raise ValueError(
            "DeepFilterNet3 requires contiguous, non-overlapping ERB bands"
        )
    return counts.tolist()


def _write_df_tfw(
    output_path: str | Path,
    cfg: dict[str, Any],
    widths: list[int],
    tensors: Mapping[str, np.ndarray],
) -> Path:
    payload = {}
    for key, value in tensors.items():
        dtype = "f32" if key.endswith(".bias") else "f16"
        with np.errstate(over="ignore", invalid="ignore"):
            value = np.asarray(value, dtype="<f4" if dtype == "f32" else "<f2")
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite DeepFilterNet3 tensor {key}")
        payload[key] = (value, dtype)
    writer = TfwWriter(output_path)
    descriptors = {}
    for key, (value, dtype) in payload.items():
        offset = writer.write_tensor(key, value, alignment=256)
        descriptors[key] = dict(
            offset=offset, nbytes=value.nbytes, shape=list(value.shape), dtype=dtype
        )
    return writer.finish(
        dict(
            format=PACKER_FORMAT,
            version=1,
            config=cfg,
            erb_widths=widths,
            tensors=descriptors,
        )
    )


def pack_deepfilternet3_weights(
    source: Mapping[str, Any] | str | Path | None,
    output_path: str | Path,
    *,
    config: Mapping[str, Any] | str | Path | None = None,
    seed: int = 0,
) -> Path:
    """Pack a state dict, a checkpoint/model directory, or seeded weights (source=None)."""
    if isinstance(source, (str, Path)):
        source, config = _resolve_df_source(source, config)
    cfg = _config(config)
    if source is None:
        source = synthetic_state(cfg, seed=seed)
    state = _normalize_df_state(source)
    tensors = _pack_state(state, cfg)
    widths = _extract_erb_widths(state, cfg)
    return _write_df_tfw(output_path, cfg, widths, tensors)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(
        pack_deepfilternet3_weights(
            args.checkpoint, args.output, config=args.config, seed=args.seed
        )
    )


if __name__ == "__main__":
    main()
