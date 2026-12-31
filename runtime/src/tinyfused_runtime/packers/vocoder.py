# SPDX-License-Identifier: MIT
"""Weight packer for TinyFused Neural Vocoder Engine (Vocos + BigVGAN SnakeBeta)."""

from __future__ import annotations

import json
import pathlib
from typing import TYPE_CHECKING, Any

import numpy as np  # type: ignore[import-not-found]

if TYPE_CHECKING:
    import torch  # type: ignore[import-not-found]

from ._p90_tfw import _pad_rows_8, _TfwWriter
from ._tfw import atomic_write_text

VOCOS_PACK_VERSION = "vocos_tfw_v3"
PACK_VERSION = VOCOS_PACK_VERSION


def _np32(t: torch.Tensor) -> np.ndarray:
    return np.asarray(t.detach().cpu().float().numpy(), dtype=np.float32)


def _validate_vocos_istft(head: Any) -> tuple[int, int, str]:
    if head is None or type(head).__name__ != "ISTFTHead":
        raise ValueError(f"unsupported Vocos head: {type(head).__name__}")
    istft = getattr(head, "istft", None)
    if istft is None:
        raise ValueError("ISTFTHead missing istft module")
    padding = str(getattr(istft, "padding", ""))
    if padding not in ("center", "same"):
        raise ValueError(f"unsupported ISTFT padding: {padding!r}")
    n_fft = int(getattr(istft, "n_fft", 0))
    hop = int(getattr(istft, "hop_length", 0))
    if n_fft <= 0 or (n_fft & (n_fft - 1)) != 0 or n_fft > 2048 or hop <= 0:
        raise ValueError(f"unsupported ISTFT geometry: n_fft={n_fft}, hop={hop}")
    return n_fft, hop, padding


def _validate_vocos_blocks(blocks: Any, dim: int) -> int:
    if not blocks:
        raise ValueError("Vocos backbone has no convnext blocks")
    mid_dim = int(blocks[0].pwconv1.out_features)
    for idx, blk in enumerate(blocks):
        if getattr(blk, "adanorm", False):
            raise ValueError(f"block {idx} uses AdaLayerNorm")
        dw = blk.dwconv
        if tuple(dw.kernel_size) != (7,) or tuple(dw.padding) != (3,) or int(dw.groups) != dim:
            raise ValueError(f"block {idx} unsupported dwconv geometry")
        if getattr(blk, "gamma", None) is None:
            raise ValueError(f"block {idx} missing layer-scale gamma")
        if int(blk.pwconv1.out_features) != mid_dim:
            raise ValueError(f"block {idx} mismatched intermediate_dim")
    return mid_dim


def validate_vocos_model(model: Any) -> dict[str, Any]:
    """Validate an upstream ``vocos.Vocos`` instance (fail-closed W6)."""
    bb = getattr(model, "backbone", None)
    head = getattr(model, "head", None)
    if bb is None or type(bb).__name__ != "VocosBackbone":
        raise ValueError(f"unsupported Vocos backbone: {type(bb).__name__}")
    if getattr(bb, "adanorm", False):
        raise ValueError("conditional AdaLayerNorm Vocos backbone is not supported natively")
    n_fft, hop, padding = _validate_vocos_istft(head)
    embed = getattr(bb, "embed", None)
    if embed is None or tuple(embed.kernel_size) != (7,) or tuple(embed.padding) != (3,) or tuple(embed.stride) != (1,):
        raise ValueError("unsupported Vocos stem conv geometry")
    blocks = getattr(bb, "convnext", None)
    in_c = int(embed.in_channels)
    dim = int(embed.out_channels)
    mid_dim = _validate_vocos_blocks(blocks, dim)
    return {
        "mode": 0,
        "in_c": in_c,
        "dim": dim,
        "mid_dim": mid_dim,
        "num_layers": len(blocks),
        "dw_kernel": 7,
        "n_fft": n_fft,
        "hop": hop,
        "pad_mode": 0 if padding == "center" else 1,
        "ln_eps": float(getattr(bb.norm, "eps", 1e-6)),
    }


def pack_hf_vocos(model: Any, tfw_path: str | pathlib.Path) -> pathlib.Path:
    """Pack a real ``vocos.Vocos`` instance (e.g. ``charactr/vocos-mel-24khz``) into `.tfw`."""
    cfg = validate_vocos_model(model)
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    consumed: set[str] = set()

    def _take(key: str) -> np.ndarray:
        consumed.add(key)
        return _np32(sd[key])

    head_w_raw = _take("head.out.weight")
    head_w, head_out, head_out_pad = _pad_rows_8(head_w_raw)
    cfg["head_out"] = head_out
    cfg["head_out_pad"] = head_out_pad
    cfg["has_f32_w"] = 1

    out_path = pathlib.Path(tfw_path)
    w = _TfwWriter(out_path)
    w.add_f32("emb.w", _take("backbone.embed.weight"))
    w.add_f32("emb.b", _take("backbone.embed.bias"))
    w.add_f32("emb_ln.w", _take("backbone.norm.weight"))
    w.add_f32("emb_ln.b", _take("backbone.norm.bias"))
    for i in range(int(cfg["num_layers"])):
        p = f"backbone.convnext.{i}."
        op = f"L{i}."
        w.add_f32(f"{op}dw.w", _take(f"{p}dwconv.weight"))
        w.add_f32(f"{op}dw.b", _take(f"{p}dwconv.bias"))
        w.add_f32(f"{op}ln.w", _take(f"{p}norm.weight"))
        w.add_f32(f"{op}ln.b", _take(f"{p}norm.bias"))
        pw1 = _take(f"{p}pwconv1.weight")
        pw2 = _take(f"{p}pwconv2.weight")
        w.add_f16(f"{op}pw1.w", pw1)
        w.add_f32(f"{op}pw1.w32", pw1)
        w.add_f32(f"{op}pw1.b", _take(f"{p}pwconv1.bias"))
        w.add_f16(f"{op}pw2.w", pw2)
        w.add_f32(f"{op}pw2.w32", pw2)
        w.add_f32(f"{op}pw2.b", _take(f"{p}pwconv2.bias"))
        w.add_f32(f"{op}gamma", _take(f"{p}gamma"))
    w.add_f32("fin_ln.w", _take("backbone.final_layer_norm.weight"))
    w.add_f32("fin_ln.b", _take("backbone.final_layer_norm.bias"))
    w.add_f16("head.w", head_w)
    w.add_f32("head.w32", head_w_raw)
    w.add_f32("head.b", _take("head.out.bias"))
    if "head.istft.window" in sd:
        win = _take("head.istft.window").reshape(-1)
    else:
        n_fft = int(cfg["n_fft"])
        win = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / n_fft)).astype(np.float32)
    w.add_f32("istft_window", win)

    extra = [name for name, _ in model.named_parameters() if name not in consumed]
    if extra:
        raise ValueError(f"Vocos model has unsupported extra parameters: {extra[:4]}")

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


def pack_vocos_from_module(
    model: torch.nn.Module, config: dict[str, Any], tfw_path: str | pathlib.Path
) -> pathlib.Path:
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    n_fft = int(config["n_fft"])
    head_w, head_out, head_out_pad = _pad_rows_8(_np32(sd["head.weight"]))
    cfg = dict(config)
    cfg["mode"] = 0
    cfg["head_out"] = head_out
    cfg["head_out_pad"] = head_out_pad

    out_path = pathlib.Path(tfw_path)
    w = _TfwWriter(out_path)
    w.add_f32("emb.w", _np32(sd["embed.weight"]))
    w.add_f32("emb.b", _np32(sd["embed.bias"]))
    w.add_f32("emb_ln.w", _np32(sd["embed_ln.weight"]))
    w.add_f32("emb_ln.b", _np32(sd["embed_ln.bias"]))
    for i in range(int(config["num_layers"])):
        p = f"layers.{i}."
        op = f"L{i}."
        w.add_f32(f"{op}dw.w", _np32(sd[f"{p}dw.weight"]))
        w.add_f32(f"{op}dw.b", _np32(sd[f"{p}dw.bias"]))
        w.add_f32(f"{op}ln.w", _np32(sd[f"{p}ln.weight"]))
        w.add_f32(f"{op}ln.b", _np32(sd[f"{p}ln.bias"]))
        w.add_f16(f"{op}pw1.w", _np32(sd[f"{p}pw1.weight"]))
        w.add_f32(f"{op}pw1.b", _np32(sd[f"{p}pw1.bias"]))
        w.add_f16(f"{op}pw2.w", _np32(sd[f"{p}pw2.weight"]))
        w.add_f32(f"{op}pw2.b", _np32(sd[f"{p}pw2.bias"]))
        w.add_f32(f"{op}gamma", _np32(sd[f"{p}gamma"]))
    w.add_f32("fin_ln.w", _np32(sd["final_ln.weight"]))
    w.add_f32("fin_ln.b", _np32(sd["final_ln.bias"]))
    w.add_f16("head.w", head_w)
    w.add_f32("head.b", _np32(sd["head.bias"]))
    win = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / n_fft)).astype(np.float32)
    w.add_f32("istft_window", win)

    total_bytes = w.finish()
    meta = {"version": 1, "arch": "vocos", "total_bytes": total_bytes, "config": cfg, "tensors": w.tensors}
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
