# SPDX-License-Identifier: MIT
"""Weight packer for Bare-Metal Neural Vocoder Engine (Vocos + BigVGAN SnakeBeta)."""

from __future__ import annotations

import json
import pathlib
from typing import TYPE_CHECKING, Any

import numpy as np  # type: ignore[import-not-found]

if TYPE_CHECKING:
    import torch  # type: ignore[import-not-found]

from tinyfused_runtime._vocoder import validate_vocos_model

from tinyfused_metal.packers._p90_tfw import _TfwWriter
from tinyfused_metal.tfw import atomic_write_text

VOCOS_PACK_VERSION = "vocos_metal_tfw_v1"
PACK_VERSION = VOCOS_PACK_VERSION


def _np32(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().float().numpy()


def pack_hf_vocos(model: Any, tfw_path: str | pathlib.Path) -> pathlib.Path:
    """Pack a ``vocos.Vocos`` model such as ``charactr/vocos-mel-24khz``, all in FP32 and laid out for the kernels.

    ``stem.w`` holds a row of the first convolution as seven frames of channels, and zeros up to a multiple of 32. ``taps`` has
    the depthwise weights of neighbouring channels side by side. The layer scale is multiplied into the second product.
    """
    cfg = validate_vocos_model(model)
    n_fft, hop, dim, channels = (int(cfg[name]) for name in ("n_fft", "hop", "dim", "in_c"))
    if n_fft < 64 or hop % 8 or 2 * hop > n_fft or dim % 16 or dim > 1024 or cfg["mid_dim"] % 16:
        raise ValueError(f"unsupported sizes: n_fft={n_fft}, hop={hop}, dim={dim}, intermediate_dim={cfg['mid_dim']}")
    tensors = {name: _np32(value) for name, value in model.state_dict().items() if not name.startswith("feature_extractor.")}
    window = tensors.pop("head.istft.window").reshape(-1)
    if window.shape != (n_fft,):
        raise ValueError(f"unsupported window of {window.size} samples for frames of {n_fft}")
    cfg["stem_k"] = (7 * channels + 31) // 32 * 32

    out_path = pathlib.Path(tfw_path)
    w = _TfwWriter(out_path)

    def add(name: str, source: str) -> None:
        w.add_f32(name, tensors.pop(source))

    stem = np.zeros((dim, cfg["stem_k"]), dtype=np.float32)
    stem[:, : 7 * channels] = tensors.pop("backbone.embed.weight").transpose(0, 2, 1).reshape(dim, -1)
    w.add_f32("stem.w", stem)
    add("stem.b", "backbone.embed.bias")
    add("stem_ln.w", "backbone.norm.weight")
    add("stem_ln.b", "backbone.norm.bias")
    for i in range(int(cfg["num_layers"])):
        block = f"backbone.convnext.{i}."
        gamma = tensors.pop(f"{block}gamma")
        w.add_f32(f"L{i}.taps", tensors.pop(f"{block}dwconv.weight").reshape(dim, 7).T)
        add(f"L{i}.dw.b", f"{block}dwconv.bias")
        add(f"L{i}.ln.w", f"{block}norm.weight")
        add(f"L{i}.ln.b", f"{block}norm.bias")
        add(f"L{i}.pw1.w", f"{block}pwconv1.weight")
        add(f"L{i}.pw1.b", f"{block}pwconv1.bias")
        w.add_f32(f"L{i}.pw2.w", tensors.pop(f"{block}pwconv2.weight") * gamma[:, None])
        w.add_f32(f"L{i}.pw2.b", tensors.pop(f"{block}pwconv2.bias") * gamma)
    add("out_ln.w", "backbone.final_layer_norm.weight")
    add("out_ln.b", "backbone.final_layer_norm.bias")
    add("head.w", "head.out.weight")
    add("head.b", "head.out.bias")
    w.add_f32("window", window)
    turns = 2 * np.pi * np.arange(n_fft, dtype=np.float64) / n_fft
    w.add_f32("turns", np.stack([np.cos(turns), np.sin(turns)], axis=1))
    if tensors:
        raise ValueError(f"Vocos model has weights that nothing uses: {sorted(tensors)[:4]}")
    total_bytes = w.finish()
    meta = {
        "version": 1,
        "pack_version": VOCOS_PACK_VERSION,
        "arch": "vocos",
        "total_bytes": total_bytes,
        "config": cfg,
        "tensors": w.tensors,
    }
    atomic_write_text(pathlib.Path(f"{out_path}.json"), json.dumps(meta, indent=2))
    return out_path


def pack_bigvgan_from_module(
    model: torch.nn.Module, config: dict[str, Any], tfw_path: str | pathlib.Path
) -> pathlib.Path:
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    cfg = dict(config)
    cfg["mode"] = 1
    has_beta = int(cfg.get("has_beta", 1))
    out_path = pathlib.Path(tfw_path)
    w = _TfwWriter(out_path)
    w.add_f32("pre.w", _np32(sd["conv_pre.weight"]))
    w.add_f32("pre.b", _np32(sd["conv_pre.bias"]))
    for s in range(len(cfg["up_rates"])):
        sp = f"U{s}."
        w.add_f32(f"{sp}a", _np32(sd[f"up_acts.{s}.alpha"]).reshape(-1))
        if has_beta:
            w.add_f32(f"{sp}b", _np32(sd[f"up_acts.{s}.beta"]).reshape(-1))
        w.add_f32(f"{sp}w", _np32(sd[f"ups.{s}.weight"]))
        w.add_f32(f"{sp}bc", _np32(sd[f"ups.{s}.bias"]))
        for r in range(len(cfg["res_kernels"])):
            rb_idx = s * len(cfg["res_kernels"]) + r
            rp = f"{sp}R{r}."
            for d in range(len(cfg["res_dils"])):
                dp = f"{rp}D{d}."
                mp = f"resblocks.{rb_idx}."
                w.add_f32(f"{dp}a1", _np32(sd[f"{mp}acts1.{d}.alpha"]).reshape(-1))
                if has_beta:
                    w.add_f32(f"{dp}b1", _np32(sd[f"{mp}acts1.{d}.beta"]).reshape(-1))
                w.add_f32(f"{dp}c1.w", _np32(sd[f"{mp}convs1.{d}.weight"]))
                w.add_f32(f"{dp}c1.b", _np32(sd[f"{mp}convs1.{d}.bias"]))
                w.add_f32(f"{dp}a2", _np32(sd[f"{mp}acts2.{d}.alpha"]).reshape(-1))
                if has_beta:
                    w.add_f32(f"{dp}b2", _np32(sd[f"{mp}acts2.{d}.beta"]).reshape(-1))
                w.add_f32(f"{dp}c2.w", _np32(sd[f"{mp}convs2.{d}.weight"]))
                w.add_f32(f"{dp}c2.b", _np32(sd[f"{mp}convs2.{d}.bias"]))
    w.add_f32("post.a", _np32(sd["act_post.alpha"]).reshape(-1))
    if has_beta:
        w.add_f32("post.b", _np32(sd["act_post.beta"]).reshape(-1))
    w.add_f32("post.w", _np32(sd["conv_post.weight"]))
    w.add_f32("post.bc", _np32(sd["conv_post.bias"]))

    total_bytes = w.finish()
    meta = {"version": 1, "arch": "bigvgan", "total_bytes": total_bytes, "config": cfg, "tensors": w.tensors}
    atomic_write_text(pathlib.Path(f"{out_path}.json"), json.dumps(meta, indent=2))
    return out_path
