# SPDX-License-Identifier: MIT
"""Weight packer for TinyFused LLM-Codec TTS Engine (Bark, Qwen2-TTS/OuteTTS/Spark-TTS, Qwen3-TTS)."""

from __future__ import annotations

import json
import pathlib
from typing import TYPE_CHECKING, Any

import numpy as np  # type: ignore[import-not-found]

if TYPE_CHECKING:
    import torch  # type: ignore[import-not-found]

from ._p90_tfw import _pad_rows_8, _TfwWriter, finalize_p90_tfw
from ._tfw import atomic_write_text

PACK_VERSION = "llm_tts_tfw_v2"
_SUPPORTED_ACTS = {"silu": 0, "gelu": 1, "gelu_new": 2, "gelu_fast": 2, "gelu_pytorch_tanh": 2, "relu": 3}
_BARK_CAUSAL_TYPES = frozenset({"semantic", "coarse_acoustics"})


def _np32(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().float().numpy()


def _pad_v8(v: int) -> int:
    return ((v + 7) // 8) * 8


def _validate_core_geometry(cfg: dict[str, Any]) -> None:
    d_model = int(cfg.get("d_model", 0))
    n_layers = int(cfg.get("num_layers", 0))
    n_heads = int(cfg.get("num_heads", 0))
    n_kv = int(cfg.get("num_kv_heads", 0))
    hd = int(cfg.get("head_dim", 0))
    mlp = int(cfg.get("mlp_dim", 0))
    if d_model <= 0 or n_layers <= 0 or n_heads <= 0 or n_kv <= 0:
        raise ValueError(f"Invalid llm_tts core dims: {cfg}")
    if n_heads % n_kv != 0:
        raise ValueError(f"num_heads ({n_heads}) must be divisible by num_kv_heads ({n_kv})")
    if hd <= 0 or hd > 256:
        raise ValueError(f"Unsupported head_dim={hd} (must be in 1..256)")
    if mlp <= 0 or (mlp & 3) != 0:
        raise ValueError(f"Unsupported mlp_dim={mlp} (must be positive multiple of 4)")


def _validate_vocab_and_modes(cfg: dict[str, Any]) -> None:
    arch_mode = int(cfg.get("arch_mode", 0))
    if arch_mode not in (0, 1, 2):
        raise ValueError(f"Unsupported arch_mode={arch_mode}")
    act = int(cfg.get("act_type", 0))
    if act not in (0, 1, 2, 3):
        raise ValueError(f"Unsupported act_type={act}")
    if int(cfg.get("has_rope", 0)) and (int(cfg["head_dim"]) & 1) != 0:
        raise ValueError("RoPE requires even head_dim")
    if int(cfg.get("has_pos_emb", 0)) and int(cfg.get("max_pos", 0)) <= 0:
        raise ValueError("has_pos_emb=1 requires max_pos > 0")
    if int(cfg.get("num_codebooks", 0)) <= 0 or int(cfg.get("codec_vocab", 0)) <= 0:
        raise ValueError("num_codebooks and codec_vocab must be positive")
    if arch_mode != 2 and int(cfg.get("text_vocab", 0)) <= 0:
        raise ValueError("text_vocab must be positive")


def validate_llm_tts_config(cfg: dict[str, Any]) -> None:
    """Fail-closed W6 validation of packed llm_tts configuration."""
    _validate_core_geometry(cfg)
    _validate_vocab_and_modes(cfg)


def _write_meta(out_path: pathlib.Path, cfg: dict[str, Any], w: _TfwWriter) -> pathlib.Path:
    return finalize_p90_tfw(out_path, w, cfg, "llm_tts", version=2, pack_version=PACK_VERSION)


def _verify_consumed_params(
    model: torch.nn.Module,
    consumed: set[str],
    arch: str,
    *,
    allowed: frozenset[str] = frozenset(),
) -> None:
    extra = [
        name
        for name, _ in model.named_parameters()
        if name not in consumed and name not in allowed
    ]
    if extra:
        raise ValueError(f"{arch} model has unsupported extra parameters: {extra[:4]}")


def _pack_bark_layers(
    w: _TfwWriter,
    sd: dict[str, torch.Tensor],
    num_layers: int,
    has_ln_bias: bool,
    has_proj_bias: bool,
    consumed: set[str],
) -> None:
    def _take(key: str) -> np.ndarray:
        consumed.add(key)
        return _np32(sd[key])

    for i in range(num_layers):
        p = f"layers.{i}."
        op = f"L{i}."
        w.add_f32(f"{op}ln1.w", _take(f"{p}layernorm_1.weight"))
        if has_ln_bias:
            w.add_f32(f"{op}ln1.b", _take(f"{p}layernorm_1.bias"))
        w.add_f16(f"{op}qkv.w", _take(f"{p}attn.att_proj.weight"))
        w.add_f16(f"{op}out.w", _take(f"{p}attn.out_proj.weight"))
        if has_proj_bias:
            w.add_f32(f"{op}qkv.b", _take(f"{p}attn.att_proj.bias"))
            w.add_f32(f"{op}out.b", _take(f"{p}attn.out_proj.bias"))
        w.add_f32(f"{op}ln2.w", _take(f"{p}layernorm_2.weight"))
        if has_ln_bias:
            w.add_f32(f"{op}ln2.b", _take(f"{p}layernorm_2.bias"))
        w.add_f16(f"{op}fc1.w", _take(f"{p}mlp.in_proj.weight"))
        w.add_f16(f"{op}fc2.w", _take(f"{p}mlp.out_proj.weight"))
        if has_proj_bias:
            w.add_f32(f"{op}fc1.b", _take(f"{p}mlp.in_proj.bias"))
            w.add_f32(f"{op}fc2.b", _take(f"{p}mlp.out_proj.bias"))


def pack_bark_causal(model: torch.nn.Module, tfw_path: str | pathlib.Path) -> pathlib.Path:
    """Pack a real HF BarkSemanticModel or BarkCoarseModel."""
    c = model.config
    mtype = str(getattr(c, "model_type", ""))
    if mtype not in _BARK_CAUSAL_TYPES:
        raise ValueError(f"Unsupported Bark causal model_type: {mtype!r}")
    d_model = int(c.hidden_size)
    n_heads = int(c.num_heads)
    if d_model % n_heads != 0:
        raise ValueError(f"Bark hidden_size ({d_model}) not divisible by num_heads ({n_heads})")
    has_bias = bool(getattr(c, "bias", False))
    v_in = int(c.input_vocab_size)
    v_out = int(c.output_vocab_size)
    v_pad = _pad_v8(v_out)
    cfg: dict[str, Any] = {
        "arch_mode": 1,
        "model_type": mtype,
        "d_model": d_model,
        "num_layers": int(c.num_layers),
        "num_heads": n_heads,
        "num_kv_heads": n_heads,
        "head_dim": d_model // n_heads,
        "mlp_dim": 4 * d_model,
        "is_rms": 0,
        "has_ln_bias": int(has_bias),
        "is_gated": 0,
        "act_type": 1,  # Exact erf GELU (nn.GELU())
        "has_bias": int(has_bias),
        "has_qkv_bias": int(has_bias),
        "has_out_bias": int(has_bias),
        "has_mlp_bias": int(has_bias),
        "has_qk_norm": 0,
        "has_rope": 0,
        "is_causal": 1,
        "has_pos_emb": 1,
        "max_pos": int(c.block_size),
        "rope_theta": 10000.0,
        "ln_eps": 1e-5,
        "text_vocab": v_in,
        "num_codebooks": 1,
        "num_heads_out": 1,
        "n_codes_given": 0,
        "codec_vocab": v_out,
        "codec_vocab_pad": v_pad,
    }
    validate_llm_tts_config(cfg)
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    consumed: set[str] = set()

    def _take(key: str) -> np.ndarray:
        consumed.add(key)
        return _np32(sd[key])

    out_path = pathlib.Path(tfw_path)
    w = _TfwWriter(out_path)
    w.add_f16("text_emb", _take("input_embeds_layer.weight"))
    w.add_f16("pos_emb", _take("position_embeds_layer.weight"))
    hw, _, _ = _pad_rows_8(_take("lm_head.weight"))
    w.add_f16("codec_heads.w", hw)
    w.add_f32("final_ln.w", _take("layernorm_final.weight"))
    if has_bias:
        w.add_f32("final_ln.b", _take("layernorm_final.bias"))
    _pack_bark_layers(w, sd, int(c.num_layers), has_ln_bias=has_bias, has_proj_bias=has_bias, consumed=consumed)
    _verify_consumed_params(model, consumed, "Bark")
    return _write_meta(out_path, cfg, w)


def pack_bark_fine(model: torch.nn.Module, tfw_path: str | pathlib.Path) -> pathlib.Path:
    """Pack a real HF BarkFineModel (non-causal multi-codebook acoustic refiner)."""
    c = model.config
    mtype = str(getattr(c, "model_type", ""))
    if mtype != "fine_acoustics":
        raise ValueError(f"Unsupported Bark fine model_type: {mtype!r}")
    d_model = int(c.hidden_size)
    n_heads = int(c.num_heads)
    if d_model % n_heads != 0:
        raise ValueError(f"BarkFine hidden_size ({d_model}) not divisible by num_heads ({n_heads})")
    n_total = int(c.n_codes_total)
    n_given = int(c.n_codes_given)
    n_heads_out = n_total - n_given
    if n_heads_out <= 0:
        raise ValueError(f"BarkFine invalid n_codes_total={n_total}, n_codes_given={n_given}")
    has_proj_bias = bool(getattr(c, "bias", False))
    v_in = int(c.input_vocab_size)
    v_out = int(c.output_vocab_size)
    if v_in != v_out:
        raise ValueError(f"BarkFine expects input_vocab_size == output_vocab_size ({v_in} != {v_out})")
    v_pad = _pad_v8(v_out)
    cfg: dict[str, Any] = {
        "arch_mode": 2,
        "model_type": mtype,
        "d_model": d_model,
        "num_layers": int(c.num_layers),
        "num_heads": n_heads,
        "num_kv_heads": n_heads,
        "head_dim": d_model // n_heads,
        "mlp_dim": 4 * d_model,
        "is_rms": 0,
        "has_ln_bias": 1,  # BarkFine always uses nn.LayerNorm (with bias)
        "is_gated": 0,
        "act_type": 1,  # Exact erf GELU
        "has_bias": int(has_proj_bias),
        "has_qkv_bias": int(has_proj_bias),
        "has_out_bias": int(has_proj_bias),
        "has_mlp_bias": int(has_proj_bias),
        "has_qk_norm": 0,
        "has_rope": 0,
        "is_causal": 0,
        "has_pos_emb": 1,
        "max_pos": int(c.block_size),
        "rope_theta": 10000.0,
        "ln_eps": 1e-5,
        "text_vocab": v_in,
        "num_codebooks": n_total,
        "num_heads_out": n_heads_out,
        "n_codes_given": n_given,
        "codec_vocab": v_out,
        "codec_vocab_pad": v_pad,
    }
    validate_llm_tts_config(cfg)
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    consumed: set[str] = set()

    def _take(key: str) -> np.ndarray:
        consumed.add(key)
        return _np32(sd[key])

    out_path = pathlib.Path(tfw_path)
    w = _TfwWriter(out_path)
    cb_embs = np.stack([_take(f"input_embeds_layers.{k}.weight") for k in range(n_total)], axis=0)
    w.add_f16("codec_emb", cb_embs)
    w.add_f16("pos_emb", _take("position_embeds_layer.weight"))
    heads = [_pad_rows_8(_take(f"lm_heads.{k}.weight"))[0] for k in range(n_heads_out)]
    w.add_f16("codec_heads.w", np.concatenate(heads, axis=0))
    w.add_f32("final_ln.w", _take("layernorm_final.weight"))
    w.add_f32("final_ln.b", _take("layernorm_final.bias"))
    _pack_bark_layers(w, sd, int(c.num_layers), has_ln_bias=True, has_proj_bias=has_proj_bias, consumed=consumed)
    _verify_consumed_params(model, consumed, "BarkFine")
    return _write_meta(out_path, cfg, w)


def _qwen2_rope_theta(c: Any) -> float:
    """Validate Qwen2 RoPE config across transformers 4.x (None) and 5.x (default dict) and return rope_theta."""
    allowed_keys = {"rope_type", "type", "rope_theta"}
    theta: Any = None
    for attr in ("rope_scaling", "rope_parameters"):
        val = getattr(c, attr, None)
        if val is None:
            continue
        if not isinstance(val, dict):
            raise TypeError(f"Unsupported Qwen2 {attr}: {val!r}")
        rtype = val.get("rope_type", val.get("type"))
        if rtype != "default" or not set(val).issubset(allowed_keys):
            raise ValueError(f"Unsupported Qwen2 {attr}: {val!r}")
        if theta is None and val.get("rope_theta") is not None:
            theta = val["rope_theta"]
    if theta is None:
        raw_theta = getattr(c, "rope_theta", None)
        theta = 1000000.0 if raw_theta is None else raw_theta
    return float(theta)


def _validate_qwen2_config(c: Any) -> tuple[int, dict[str, Any]]:
    if str(getattr(c, "model_type", "")) != "qwen2":
        raise ValueError(f"Expected qwen2 config, got {getattr(c, 'model_type', None)!r}")
    if bool(getattr(c, "use_sliding_window", False)):
        raise ValueError("Qwen2 sliding_window is not supported by llm_tts")
    rope_theta = _qwen2_rope_theta(c)
    act_name = str(getattr(c, "hidden_act", "silu")).lower()
    if act_name not in _SUPPORTED_ACTS:
        raise ValueError(f"Unsupported Qwen2 hidden_act={act_name!r}")
    d_model = int(c.hidden_size)
    n_heads = int(c.num_attention_heads)
    if d_model % n_heads != 0:
        raise ValueError(f"Qwen2 hidden_size ({d_model}) not divisible by num_attention_heads ({n_heads})")
    v_size = int(c.vocab_size)
    cfg: dict[str, Any] = {
        "arch_mode": 1,
        "model_type": "qwen2",
        "d_model": d_model,
        "num_layers": int(c.num_hidden_layers),
        "num_heads": n_heads,
        "num_kv_heads": int(getattr(c, "num_key_value_heads", n_heads)),
        "head_dim": d_model // n_heads,
        "mlp_dim": int(c.intermediate_size),
        "is_rms": 1,
        "has_ln_bias": 0,
        "is_gated": 1,
        "act_type": _SUPPORTED_ACTS[act_name],
        "has_bias": 0,
        "has_qkv_bias": 1,
        "has_out_bias": 0,
        "has_mlp_bias": 0,
        "has_qk_norm": 0,
        "has_rope": 1,
        "is_causal": 1,
        "has_pos_emb": 0,
        "max_pos": int(getattr(c, "max_position_embeddings", 32768)),
        "rope_theta": rope_theta,
        "ln_eps": float(getattr(c, "rms_norm_eps", 1e-6)),
        "text_vocab": v_size,
        "num_codebooks": 1,
        "num_heads_out": 1,
        "n_codes_given": 0,
        "codec_vocab": v_size,
        "codec_vocab_pad": _pad_v8(v_size),
    }
    validate_llm_tts_config(cfg)
    return v_size, cfg


def pack_qwen2_tts(model: torch.nn.Module, tfw_path: str | pathlib.Path) -> pathlib.Path:
    """Pack a real HF Qwen2ForCausalLM TTS backbone (e.g. OuteTTS-0.2-500M, Spark-TTS-0.5B LLM)."""
    v_size, cfg = _validate_qwen2_config(model.config)
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if "model.layers.0.self_attn.q_proj.bias" not in sd:
        cfg["has_qkv_bias"] = 0
    if "model.layers.0.self_attn.o_proj.bias" in sd:
        raise ValueError("Qwen2 o_proj.bias is not supported")
    if "model.layers.0.mlp.gate_proj.bias" in sd:
        raise ValueError("Qwen2 mlp bias is not supported")
    out_path = pathlib.Path(tfw_path)
    w = _TfwWriter(out_path)
    consumed: set[str] = set()

    def _take(key: str) -> np.ndarray:
        consumed.add(key)
        return _np32(sd[key])

    emb_np = _take("model.embed_tokens.weight")
    w.add_f16("text_emb", emb_np)
    lm_w = sd.get("lm_head.weight")
    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    if (lm_w is None or tied) and (v_size & 7) == 0:
        # Zero-duplication tied LM head (saves ~283 MB on OuteTTS-0.2-500M / Spark-TTS!)
        w.tensors["codec_heads.w"] = w.tensors["text_emb"]
    else:
        hw, _, _ = _pad_rows_8(_take("lm_head.weight") if lm_w is not None else emb_np)
        w.add_f16("codec_heads.w", hw)
    w.add_f32("final_ln.w", _take("model.norm.weight"))
    has_qkv_bias = bool(cfg["has_qkv_bias"])
    for i in range(int(cfg["num_layers"])):
        p = f"model.layers.{i}."
        op = f"L{i}."
        w.add_f32(f"{op}ln1.w", _take(f"{p}input_layernorm.weight"))
        w.add_f16(
            f"{op}qkv.w",
            np.concatenate(
                [
                    _take(f"{p}self_attn.q_proj.weight"),
                    _take(f"{p}self_attn.k_proj.weight"),
                    _take(f"{p}self_attn.v_proj.weight"),
                ],
                axis=0,
            ),
        )
        if has_qkv_bias:
            w.add_f32(
                f"{op}qkv.b",
                np.concatenate(
                    [
                        _take(f"{p}self_attn.q_proj.bias"),
                        _take(f"{p}self_attn.k_proj.bias"),
                        _take(f"{p}self_attn.v_proj.bias"),
                    ],
                    axis=0,
                ),
            )
        w.add_f16(f"{op}out.w", _take(f"{p}self_attn.o_proj.weight"))
        w.add_f32(f"{op}ln2.w", _take(f"{p}post_attention_layernorm.weight"))
        w.add_f16(
            f"{op}fc1.w",
            np.concatenate(
                [_take(f"{p}mlp.gate_proj.weight"), _take(f"{p}mlp.up_proj.weight")],
                axis=0,
            ),
        )
        w.add_f16(f"{op}fc2.w", _take(f"{p}mlp.down_proj.weight"))
    allowed = frozenset({"lm_head.weight"}) if tied else frozenset()
    _verify_consumed_params(model, consumed, "Qwen2", allowed=allowed)
    return _write_meta(out_path, cfg, w)


def pack_hf_llm_tts(model: torch.nn.Module, tfw_path: str | pathlib.Path) -> pathlib.Path:
    """Pack a supported Hugging Face LLM-Codec TTS model, failing closed on unsupported configs."""
    cfg = getattr(model, "config", None)
    mtype = str(getattr(cfg, "model_type", ""))
    if mtype in _BARK_CAUSAL_TYPES:
        return pack_bark_causal(model, tfw_path)
    if mtype == "fine_acoustics":
        return pack_bark_fine(model, tfw_path)
    if mtype == "qwen2":
        return pack_qwen2_tts(model, tfw_path)
    raise ValueError(f"Unsupported HF LLM-TTS model_type={mtype!r} ({type(model).__name__})")


def _pack_ref_layer(
    w: _TfwWriter, sd: dict[str, torch.Tensor], idx: int, cfg: dict[str, Any]
) -> None:
    p = f"layers.{idx}."
    op = f"L{idx}."
    has_ln_bias = bool(cfg["has_ln_bias"])
    has_qkv_bias = bool(cfg["has_qkv_bias"])
    has_out_bias = bool(cfg["has_out_bias"])
    has_mlp_bias = bool(cfg["has_mlp_bias"])
    has_qk_norm = bool(cfg["has_qk_norm"])
    is_gated = bool(cfg["is_gated"])
    w.add_f32(f"{op}ln1.w", _np32(sd[f"{p}ln1.weight"]))
    if has_ln_bias:
        w.add_f32(f"{op}ln1.b", _np32(sd[f"{p}ln1.bias"]))
    w.add_f16(
        f"{op}qkv.w",
        np.concatenate(
            [_np32(sd[f"{p}q.weight"]), _np32(sd[f"{p}k.weight"]), _np32(sd[f"{p}v.weight"])],
            axis=0,
        ),
    )
    if has_qkv_bias:
        w.add_f32(
            f"{op}qkv.b",
            np.concatenate(
                [_np32(sd[f"{p}q.bias"]), _np32(sd[f"{p}k.bias"]), _np32(sd[f"{p}v.bias"])],
                axis=0,
            ),
        )
    if has_qk_norm:
        w.add_f32(f"{op}q_nw", _np32(sd[f"{p}q_norm.weight"]))
        w.add_f32(f"{op}k_nw", _np32(sd[f"{p}k_norm.weight"]))
    w.add_f16(f"{op}out.w", _np32(sd[f"{p}out.weight"]))
    if has_out_bias:
        w.add_f32(f"{op}out.b", _np32(sd[f"{p}out.bias"]))
    w.add_f32(f"{op}ln2.w", _np32(sd[f"{p}ln2.weight"]))
    if has_ln_bias:
        w.add_f32(f"{op}ln2.b", _np32(sd[f"{p}ln2.bias"]))
    if is_gated:
        w.add_f16(
            f"{op}fc1.w",
            np.concatenate([_np32(sd[f"{p}gate.weight"]), _np32(sd[f"{p}up.weight"])], axis=0),
        )
    else:
        w.add_f16(f"{op}fc1.w", _np32(sd[f"{p}fc1.weight"]))
        if has_mlp_bias:
            w.add_f32(f"{op}fc1.b", _np32(sd[f"{p}fc1.bias"]))
    w.add_f16(f"{op}fc2.w", _np32(sd[f"{p}fc2.weight"]))
    if has_mlp_bias:
        w.add_f32(f"{op}fc2.b", _np32(sd[f"{p}fc2.bias"]))


def pack_llm_tts_from_module(
    model: torch.nn.Module, config: dict[str, Any], tfw_path: str | pathlib.Path
) -> pathlib.Path:
    """Pack a multi-codebook LLM-Codec TTS module with strict W6 validation."""
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    k_cnt = int(config["num_codebooks"])
    v_c = int(config["codec_vocab"])
    is_rms = int(config.get("is_rms", 1))
    has_bias = int(config.get("has_bias", 0))
    cfg = dict(config)
    cfg.setdefault("arch_mode", 0)
    cfg.setdefault("has_ln_bias", 0 if is_rms else 1)
    cfg.setdefault("has_qkv_bias", has_bias)
    cfg.setdefault("has_out_bias", has_bias)
    cfg.setdefault("has_mlp_bias", has_bias)
    cfg.setdefault("has_qk_norm", 1)
    cfg.setdefault("is_gated", 1)
    cfg.setdefault("is_causal", 1)
    cfg.setdefault("has_pos_emb", 0)
    cfg.setdefault("num_heads_out", k_cnt)
    cfg["codec_vocab_pad"] = _pad_v8(v_c)
    validate_llm_tts_config(cfg)

    out_path = pathlib.Path(tfw_path)
    w = _TfwWriter(out_path)
    w.add_f16("text_emb", _np32(sd["text_emb.weight"]))
    cb_embs = np.stack([_np32(sd[f"codec_embs.{k}.weight"]) for k in range(k_cnt)], axis=0)
    w.add_f16("codec_emb", cb_embs)
    cb_heads = [_pad_rows_8(_np32(sd[f"codec_heads.{k}.weight"]))[0] for k in range(k_cnt)]
    w.add_f16("codec_heads.w", np.concatenate(cb_heads, axis=0))
    w.add_f32("final_ln.w", _np32(sd["final_ln.weight"]))
    if cfg["has_ln_bias"]:
        w.add_f32("final_ln.b", _np32(sd["final_ln.bias"]))
    for i in range(int(cfg["num_layers"])):
        _pack_ref_layer(w, sd, i, cfg)
    return _write_meta(out_path, cfg, w)
