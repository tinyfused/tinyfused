# SPDX-License-Identifier: MIT
"""Weight packer for TinyFused Time-Series Foundation Engine (TimesFM 2.5, Kronos, TTM, PatchTST-FM)."""

from __future__ import annotations

import json
import pathlib
from typing import TYPE_CHECKING, Any

import numpy as np  # type: ignore[import-not-found]

if TYPE_CHECKING:
    import torch  # type: ignore[import-not-found]

from ._p90_tfw import _pad_rows_8, _TfwWriter
from ._tfw import atomic_write_text

TTM_R2_PACK_VERSION = "ts_fm_ttm_r2_v1"
PACK_VERSION = TTM_R2_PACK_VERSION
_GATE_MODES = {"softmax": 0, "sigmoid": 1}


def _np32(t: torch.Tensor) -> np.ndarray:
    return np.asarray(t.detach().cpu().float().numpy(), dtype=np.float32)


_TTM_UNSUPPORTED_FLAGS = (
    "self_attn",
    "use_positional_encoding",
    "resolution_prefix_tuning",
    "decoder_raw_residual",
    "enable_forecast_channel_mixing",
)
_TTM_UNSUPPORTED_FIELDS = (
    "categorical_vocab_size_list",
    "prediction_channel_indices",
    "prediction_filter_length",
    "masked_context_length",
)
_TTM_UNSUPPORTED_ENCODER_OPTS = (
    "add_tokens",
    "add_fft_tokens",
    "base_norm",
    "positional_encoder",
)


def _validate_ttm_r2_config(cfg: Any) -> tuple[bool, str]:
    if cfg is None or getattr(cfg, "model_type", None) != "tinytimemixer":
        raise ValueError("not a TinyTimeMixer model")
    if getattr(cfg, "mode", None) != "common_channel":
        raise ValueError(f"unsupported TTM mode={getattr(cfg, 'mode', None)!r}")
    if getattr(cfg, "use_decoder", True) and getattr(cfg, "decoder_mode", None) != "common_channel":
        raise ValueError(f"unsupported TTM decoder_mode={getattr(cfg, 'decoder_mode', None)!r}")
    if "layer" not in str(getattr(cfg, "norm_mlp", "LayerNorm")).lower():
        raise ValueError(f"unsupported TTM norm_mlp={getattr(cfg, 'norm_mlp', None)!r}")
    for flag in _TTM_UNSUPPORTED_FLAGS:
        if getattr(cfg, flag, False):
            raise ValueError(f"unsupported TTM feature {flag}=True")
    for field in _TTM_UNSUPPORTED_FIELDS:
        if getattr(cfg, field, None) is not None:
            raise ValueError(f"unsupported TTM field {field}")
    if getattr(cfg, "scaling", "std") != "std":
        raise ValueError(f"unsupported TTM scaling={getattr(cfg, 'scaling', None)!r}")
    gated = bool(getattr(cfg, "gated_attn", True))
    gate_mode_str = str(getattr(cfg, "gate_mode", "softmax"))
    return gated, gate_mode_str


def _validate_ttm_r2_modules(model: Any, cfg: Any, gated: bool, gate_mode_str: str) -> None:
    if getattr(model, "multi_quantile_head_block", None) is not None:
        raise ValueError("multi_quantile_head_block is not supported natively")
    if getattr(model, "distribution_output", None) is not None:
        raise ValueError("distribution_output is not supported natively")
    enc = getattr(getattr(model, "backbone", None), "encoder", None)
    if enc is None:
        raise ValueError("TinyTimeMixer model missing backbone.encoder")
    for opt in _TTM_UNSUPPORTED_ENCODER_OPTS:
        if getattr(enc, opt, None) is not None:
            raise ValueError(f"unsupported TTM encoder module {opt}")
    if gated and gate_mode_str not in _GATE_MODES:
        raise ValueError(f"unsupported TTM gate_mode={gate_mode_str!r}")
    if getattr(cfg, "use_register_context_gating", False):
        raise ValueError("use_register_context_gating=True unsupported")


def validate_hf_ttm_r2(model: Any) -> dict[str, Any]:
    """Validate an upstream ``TinyTimeMixerForPrediction`` instance (fail-closed W6)."""
    cfg = getattr(model, "config", None)
    gated, gate_mode_str = _validate_ttm_r2_config(cfg)
    _validate_ttm_r2_modules(model, cfg, gated, gate_mode_str)

    ctx_len = int(cfg.context_length)
    patch_len = int(cfg.patch_length)
    patch_stride = int(cfg.patch_stride)
    num_patches = (max(ctx_len, patch_len) - patch_len) // patch_stride + 1
    new_seq = patch_len + patch_stride * (num_patches - 1)
    seq_start = ctx_len - new_seq
    d_model = int(cfg.d_model)
    use_dec = bool(getattr(cfg, "use_decoder", True))
    dec_d = int(getattr(cfg, "decoder_d_model", d_model)) if use_dec else d_model
    ap_levels = int(getattr(cfg, "adaptive_patching_levels", 0))
    dec_ap = int(getattr(cfg, "decoder_adaptive_patching_levels", 0))
    if dec_ap != 0:
        raise ValueError(f"decoder_adaptive_patching_levels={dec_ap} unsupported")

    return {
        "mode": 4,
        "context_length": ctx_len,
        "patch_length": patch_len,
        "patch_stride": patch_stride,
        "sequence_start": seq_start,
        "num_patches": num_patches,
        "d_model": d_model,
        "decoder_d_model": dec_d,
        "prediction_length": int(cfg.prediction_length),
        "out_dim": int(cfg.prediction_length),
        "num_layers": int(cfg.num_layers),
        "decoder_num_layers": int(getattr(cfg, "decoder_num_layers", 0)) if use_dec else 0,
        "adaptive_patching_levels": ap_levels,
        "expansion_factor": int(getattr(cfg, "expansion_factor", 2)),
        "gated_attn": 1 if gated else 0,
        "gate_mode": _GATE_MODES.get(gate_mode_str, 2) if gated else 2,
        "use_decoder": 1 if use_dec else 0,
        "has_adapter": 1 if (use_dec and d_model != dec_d) else 0,
        "ln_eps": float(getattr(cfg, "norm_eps", 1e-5)),
        "minimum_scale": float(getattr(cfg, "minimum_scale", 1e-5)),
    }


def _pack_ttm_r2_layer(
    w: _TfwWriter,
    sd: dict[str, Any],
    src_prefix: str,
    dst_prefix: str,
    has_pm: bool,
    gated: bool,
    consumed: set[str],
) -> None:
    def _take(key: str) -> np.ndarray:
        consumed.add(key)
        return _np32(sd[key])

    if has_pm:
        pm = f"{src_prefix}patch_mixer."
        w.add_f32(f"{dst_prefix}pm.ln.w", _take(f"{pm}norm.norm.weight"))
        w.add_f32(f"{dst_prefix}pm.ln.b", _take(f"{pm}norm.norm.bias"))
        w.add_f32(f"{dst_prefix}pm.fc1.w", _take(f"{pm}mlp.fc1.weight"))
        w.add_f32(f"{dst_prefix}pm.fc1.b", _take(f"{pm}mlp.fc1.bias"))
        w.add_f32(f"{dst_prefix}pm.fc2.w", _take(f"{pm}mlp.fc2.weight"))
        w.add_f32(f"{dst_prefix}pm.fc2.b", _take(f"{pm}mlp.fc2.bias"))
        if gated:
            w.add_f32(f"{dst_prefix}pm.g.w", _take(f"{pm}gating_block.attn_layer.weight"))
            w.add_f32(f"{dst_prefix}pm.g.b", _take(f"{pm}gating_block.attn_layer.bias"))
    fm = f"{src_prefix}feature_mixer."
    w.add_f32(f"{dst_prefix}fm.ln.w", _take(f"{fm}norm.norm.weight"))
    w.add_f32(f"{dst_prefix}fm.ln.b", _take(f"{fm}norm.norm.bias"))
    w.add_f32(f"{dst_prefix}fm.fc1.w", _take(f"{fm}mlp.fc1.weight"))
    w.add_f32(f"{dst_prefix}fm.fc1.b", _take(f"{fm}mlp.fc1.bias"))
    w.add_f32(f"{dst_prefix}fm.fc2.w", _take(f"{fm}mlp.fc2.weight"))
    w.add_f32(f"{dst_prefix}fm.fc2.b", _take(f"{fm}mlp.fc2.bias"))
    if gated:
        w.add_f32(f"{dst_prefix}fm.g.w", _take(f"{fm}gating_block.attn_layer.weight"))
        w.add_f32(f"{dst_prefix}fm.g.b", _take(f"{fm}gating_block.attn_layer.bias"))


def pack_hf_ttm_r2(model: Any, tfw_path: str | pathlib.Path) -> pathlib.Path:
    """Pack a real Hugging Face ``TinyTimeMixerForPrediction`` checkpoint into `.tfw`."""
    cfg = validate_hf_ttm_r2(model)
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    consumed: set[str] = set()

    def _take(key: str) -> np.ndarray:
        consumed.add(key)
        return _np32(sd[key])

    out_path = pathlib.Path(tfw_path)
    w = _TfwWriter(out_path)
    w.add_f32("patcher.w", _take("backbone.encoder.patcher.weight"))
    w.add_f32("patcher.b", _take("backbone.encoder.patcher.bias"))
    w.add_f32("head.w", _take("head.base_forecast_block.weight"))
    w.add_f32("head.b", _take("head.base_forecast_block.bias"))
    if cfg["use_decoder"] and cfg["has_adapter"]:
        w.add_f32("dec.adp.w", _take("decoder.adapter.weight"))
        w.add_f32("dec.adp.b", _take("decoder.adapter.bias"))

    gated = bool(cfg["gated_attn"])
    ap_levels = int(cfg["adaptive_patching_levels"])
    num_layers = int(cfg["num_layers"])
    num_patches = int(cfg["num_patches"])
    d_model = int(cfg["d_model"])

    if ap_levels > 0:
        for st in range(ap_levels):
            level = ap_levels - 1 - st
            ap = 1 << level
            if d_model // ap <= 4:
                ap = 1
            s_cur = num_patches * ap
            for lyr in range(num_layers):
                src = f"backbone.encoder.mlp_mixer_encoder.mixers.{st}.mixer_layers.{lyr}."
                _pack_ttm_r2_layer(w, sd, src, f"E{st}.{lyr}.", s_cur > 1, gated, consumed)
    else:
        for lyr in range(num_layers):
            src = f"backbone.encoder.mlp_mixer_encoder.mixers.{lyr}."
            _pack_ttm_r2_layer(w, sd, src, f"E0.{lyr}.", num_patches > 1, gated, consumed)

    if cfg["use_decoder"]:
        for lyr in range(int(cfg["decoder_num_layers"])):
            src = f"decoder.decoder_block.mixers.{lyr}."
            _pack_ttm_r2_layer(w, sd, src, f"D{lyr}.", num_patches > 1, gated, consumed)

    extra = [name for name, _ in model.named_parameters() if name not in consumed]
    if extra:
        raise ValueError(f"TinyTimeMixer model has unsupported extra parameters: {extra[:4]}")

    total_bytes = w.finish()
    meta = {
        "version": 1,
        "pack_version": TTM_R2_PACK_VERSION,
        "arch": "ts_fm_ttm_r2",
        "total_bytes": total_bytes,
        "config": cfg,
        "tensors": w.tensors,
    }
    atomic_write_text(pathlib.Path(f"{out_path}.json"), json.dumps(meta, indent=2))
    return out_path


def _pack_ts_fm_io_blocks(
    w: _TfwWriter, sd: dict[str, Any], mode: int, out_dim: int, out_dim_pad: int
) -> None:
    if mode == 0:  # TIMESFM
        w.add_f16("in.h.w", _np32(sd["in_block.hidden.weight"]))
        w.add_f32("in.h.b", _np32(sd["in_block.hidden.bias"]))
        w.add_f16("in.o.w", _np32(sd["in_block.output.weight"]))
        in_b = _np32(sd["in_block.output.bias"])
        if "in_block.residual.bias" in sd:
            in_b = in_b + _np32(sd["in_block.residual.bias"])
        w.add_f32("in.o.b", in_b)
        w.add_f16("in.r.w", _np32(sd["in_block.residual.weight"]))

        w.add_f16("out.h.w", _np32(sd["out_block.hidden.weight"]))
        w.add_f32("out.h.b", _np32(sd["out_block.hidden.bias"]))
        oo_w, _, _ = _pad_rows_8(_np32(sd["out_block.output.weight"]))
        w.add_f16("out.o.w", oo_w)
        out_b = np.zeros((out_dim_pad,), dtype=np.float32)
        ob_t = _np32(sd["out_block.output.bias"])
        if "out_block.residual.bias" in sd:
            ob_t = ob_t + _np32(sd["out_block.residual.bias"])
        out_b[:out_dim] = ob_t
        w.add_f32("out.o.b", out_b)
        or_w, _, _ = _pad_rows_8(_np32(sd["out_block.residual.weight"]))
        w.add_f16("out.r.w", or_w)
    elif mode == 1:  # KRONOS
        w.add_f16("tok_emb", _np32(sd["tok_emb.weight"]))
        oo_w, _, _ = _pad_rows_8(_np32(sd["lm_head.weight"]))
        w.add_f16("out.o.w", oo_w)
        if "lm_head.bias" in sd:
            w.add_f32("out.o.b", _np32(sd["lm_head.bias"]))
    else:  # TTM (2) or PatchTST (3)
        w.add_f16("in.o.w", _np32(sd["in_proj.weight"]))
        w.add_f32("in.o.b", _np32(sd["in_proj.bias"]))
        oo_w, _, _ = _pad_rows_8(_np32(sd["head.weight"]))
        w.add_f16("out.o.w", oo_w)
        w.add_f32("out.o.b", _np32(sd["head.bias"]))


def _pack_ts_fm_transformer_layer(
    w: _TfwWriter,
    sd: dict[str, Any],
    p: str,
    op: str,
    *,
    is_rms: int,
    is_gated: int,
    has_bias: int,
    has_qk_norm: int,
) -> None:
    w.add_f32(f"{op}ln1.w", _np32(sd[f"{p}ln1.weight"]))
    if not is_rms:
        w.add_f32(f"{op}ln1.b", _np32(sd[f"{p}ln1.bias"]))
    w.add_f16(
        f"{op}qkv.w",
        np.concatenate([_np32(sd[f"{p}q.weight"]), _np32(sd[f"{p}k.weight"]), _np32(sd[f"{p}v.weight"])], axis=0),
    )
    if has_bias:
        w.add_f32(
            f"{op}qkv.b",
            np.concatenate([_np32(sd[f"{p}q.bias"]), _np32(sd[f"{p}k.bias"]), _np32(sd[f"{p}v.bias"])], axis=0),
        )
    if has_qk_norm:
        w.add_f32(f"{op}q_nw", _np32(sd[f"{p}q_norm.weight"]))
        w.add_f32(f"{op}k_nw", _np32(sd[f"{p}k_norm.weight"]))
    w.add_f16(f"{op}out.w", _np32(sd[f"{p}out.weight"]))
    if has_bias:
        w.add_f32(f"{op}out.b", _np32(sd[f"{p}out.bias"]))
    w.add_f32(f"{op}ln2.w", _np32(sd[f"{p}ln2.weight"]))
    if not is_rms:
        w.add_f32(f"{op}ln2.b", _np32(sd[f"{p}ln2.bias"]))
    if is_gated:
        w.add_f16(
            f"{op}fc1.w",
            np.concatenate([_np32(sd[f"{p}gate.weight"]), _np32(sd[f"{p}up.weight"])], axis=0),
        )
        if has_bias:
            w.add_f32(
                f"{op}fc1.b",
                np.concatenate([_np32(sd[f"{p}gate.bias"]), _np32(sd[f"{p}up.bias"])], axis=0),
            )
    else:
        w.add_f16(f"{op}fc1.w", _np32(sd[f"{p}fc1.weight"]))
        if has_bias:
            w.add_f32(f"{op}fc1.b", _np32(sd[f"{p}fc1.bias"]))
    w.add_f16(f"{op}fc2.w", _np32(sd[f"{p}fc2.weight"]))
    if has_bias:
        w.add_f32(f"{op}fc2.b", _np32(sd[f"{p}fc2.bias"]))


def pack_ts_fm_from_module(
    model: torch.nn.Module,
    config: dict[str, Any],
    tfw_path: str | pathlib.Path,
) -> pathlib.Path:
    """Pack a TimesFM 2.5, Kronos, TTM (TinyTimeMixer), or PatchTST-FM module into `.tfw`."""
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    mode = int(config["mode"])
    d_model = int(config["d_model"])
    num_layers = int(config["num_layers"])
    out_dim = int(config["out_dim"])
    out_dim_pad = ((out_dim + 7) // 8) * 8
    is_rms = int(config.get("is_rms", 1))
    is_gated = int(config.get("is_gated", 1))
    has_bias = int(config.get("has_bias", 0))
    has_qk_norm = int(config.get("has_qk_norm", 0))
    has_final_norm = int(config.get("has_final_norm", 1))

    cfg = {
        "mode": mode,
        "d_model": d_model,
        "num_layers": num_layers,
        "num_heads": int(config.get("num_heads", 8)),
        "num_kv_heads": int(config.get("num_kv_heads", config.get("num_heads", 8))),
        "head_dim": int(config.get("head_dim", d_model // max(int(config.get("num_heads", 8)), 1))),
        "mlp_dim": int(config.get("mlp_dim", d_model * 4)),
        "is_rms": is_rms,
        "is_gated": is_gated,
        "act_type": int(config.get("act_type", 0)),
        "has_bias": has_bias,
        "has_qk_norm": has_qk_norm,
        "has_rope": int(config.get("has_rope", 1)),
        "rope_theta": float(config.get("rope_theta", 10000.0)),
        "ln_eps": float(config.get("ln_eps", 1e-6)),
        "is_causal": int(config.get("is_causal", 1)),
        "in_dim": int(config.get("in_dim", 64)),
        "in_hidden_dim": int(config.get("in_hidden_dim", d_model)),
        "out_hidden_dim": int(config.get("out_hidden_dim", d_model)),
        "out_dim": out_dim,
        "out_dim_pad": out_dim_pad,
        "vocab_size": int(config.get("vocab_size", 0)),
        "num_patches": int(config.get("num_patches", 64)),
        "patch_mlp_dim": int(config.get("patch_mlp_dim", 128)),
        "has_final_norm": has_final_norm,
    }
    out_path = pathlib.Path(tfw_path)
    w = _TfwWriter(out_path)
    _pack_ts_fm_io_blocks(w, sd, mode, out_dim, out_dim_pad)

    if has_final_norm:
        w.add_f32("final_ln.w", _np32(sd["final_ln.weight"]))
        if not is_rms:
            w.add_f32("final_ln.b", _np32(sd["final_ln.bias"]))

    for i in range(num_layers):
        p = f"layers.{i}."
        op = f"L{i}."
        if mode == 2:  # TTM
            w.add_f32(f"{op}pm.ln.w", _np32(sd[f"{p}pm_ln.weight"]))
            w.add_f32(f"{op}pm.ln.b", _np32(sd[f"{p}pm_ln.bias"]))
            w.add_f16(f"{op}pm.fc1.w", _np32(sd[f"{p}pm_fc1.weight"]))
            w.add_f32(f"{op}pm.fc1.b", _np32(sd[f"{p}pm_fc1.bias"]))
            w.add_f16(f"{op}pm.fc2.w", _np32(sd[f"{p}pm_fc2.weight"]))
            w.add_f32(f"{op}pm.fc2.b", _np32(sd[f"{p}pm_fc2.bias"]))
            w.add_f32(f"{op}ln2.w", _np32(sd[f"{p}ln2.weight"]))
            w.add_f32(f"{op}ln2.b", _np32(sd[f"{p}ln2.bias"]))
            w.add_f16(f"{op}fc1.w", _np32(sd[f"{p}fc1.weight"]))
            w.add_f32(f"{op}fc1.b", _np32(sd[f"{p}fc1.bias"]))
            w.add_f16(f"{op}fc2.w", _np32(sd[f"{p}fc2.weight"]))
            w.add_f32(f"{op}fc2.b", _np32(sd[f"{p}fc2.bias"]))
        else:
            _pack_ts_fm_transformer_layer(
                w, sd, p, op,
                is_rms=is_rms, is_gated=is_gated,
                has_bias=has_bias, has_qk_norm=has_qk_norm,
            )

    total_bytes = w.finish()
    meta = {
        "version": 1,
        "arch": f"ts_fm_mode{mode}",
        "total_bytes": total_bytes,
        "config": cfg,
        "tensors": w.tensors,
    }
    atomic_write_text(pathlib.Path(f"{out_path}.json"), json.dumps(meta, indent=2))
    return out_path
