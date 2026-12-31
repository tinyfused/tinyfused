# SPDX-License-Identifier: MIT
"""Weight packer for TinyFused Extended ASR engine (HF Whisper, FastConformer CTC, Voxtral)."""

from __future__ import annotations

import hashlib
import json
import pathlib
from typing import TYPE_CHECKING, Any

import numpy as np  # type: ignore[import-not-found]

if TYPE_CHECKING:
    import torch  # type: ignore[import-not-found]

from ._p90_tfw import _TrackedWeightStore, _pad_rows_8, _TfwWriter, finalize_p90_tfw
from ._tfw import default_cache_dir, load_backend_module

PACK_VERSION = "asr_ext_tfw_v2"


def _np32(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().float().numpy()


def _finalize(out_path: pathlib.Path, w: _TfwWriter, cfg: dict[str, Any], arch: str) -> pathlib.Path:
    return finalize_p90_tfw(out_path, w, cfg, arch)


def _check_positive_mult4(name: str, val: int) -> None:
    if val <= 0 or (val % 4) != 0:
        raise ValueError(f"{name} must be a positive multiple of 4, got {val}")


def validate_whisper_config(cfg_raw: dict[str, Any]) -> dict[str, Any]:
    """Validate HF Whisper config (W6 fail-closed) and return normalized config fields."""
    model_type = str(cfg_raw.get("model_type", "")).lower()
    if model_type != "whisper":
        raise ValueError(f"Unsupported model_type={model_type!r}; expected 'whisper'")

    act = str(cfg_raw.get("activation_function", "gelu")).lower()
    if act != "gelu":
        raise ValueError(f"Unsupported activation_function={act!r}; only 'gelu' is supported")
    if bool(cfg_raw.get("use_weighted_layer_sum", False)):
        raise ValueError("use_weighted_layer_sum=True is not supported")
    if cfg_raw.get("pruned_heads"):
        raise ValueError("pruned_heads is not supported")

    n_mels = int(cfg_raw.get("num_mel_bins", 80))
    d_model = int(cfg_raw.get("d_model", 384))
    enc_layers = int(cfg_raw.get("encoder_layers", 4))
    enc_heads = int(cfg_raw.get("encoder_attention_heads", 6))
    enc_ffn = int(cfg_raw.get("encoder_ffn_dim", d_model * 4))
    dec_layers = int(cfg_raw.get("decoder_layers", enc_layers))
    dec_heads = int(cfg_raw.get("decoder_attention_heads", enc_heads))
    dec_ffn = int(cfg_raw.get("decoder_ffn_dim", enc_ffn))
    max_src = int(cfg_raw.get("max_source_positions", 1500))
    max_tgt = int(cfg_raw.get("max_target_positions", 448))
    vocab_size = int(cfg_raw.get("vocab_size", 51865))

    _check_positive_mult4("num_mel_bins", n_mels)
    _check_positive_mult4("d_model", d_model)
    _check_positive_mult4("encoder_ffn_dim", enc_ffn)
    _check_positive_mult4("decoder_ffn_dim", dec_ffn)
    if enc_layers <= 0 or enc_heads <= 0 or (d_model % enc_heads) != 0:
        raise ValueError(f"Invalid encoder geometry: L={enc_layers}, H={enc_heads}, D={d_model}")
    if dec_layers <= 0 or dec_heads <= 0 or (d_model % dec_heads) != 0:
        raise ValueError(f"Invalid decoder geometry: L={dec_layers}, H={dec_heads}, D={d_model}")
    if max_src <= 0 or max_tgt <= 0 or vocab_size <= 0:
        raise ValueError("Invalid Whisper max_source_positions / max_target_positions / vocab_size")

    eos_raw = cfg_raw.get("eos_token_id", 50257)
    eos_id = int(eos_raw[0]) if isinstance(eos_raw, list) else int(eos_raw)
    pad_raw = cfg_raw.get("pad_token_id", eos_id)
    pad_id = eos_id if pad_raw is None else int(pad_raw)

    return {
        "mode": 2,
        "n_mels": n_mels,
        "enc_d": d_model,
        "enc_layers": enc_layers,
        "enc_heads": enc_heads,
        "enc_head_dim": d_model // enc_heads,
        "enc_mlp_dim": enc_ffn,
        "enc_max_pos": max_src,
        "enc_has_pos": 1,
        "ln_eps": 1e-5,
        "dec_d": d_model,
        "dec_layers": dec_layers,
        "dec_heads": dec_heads,
        "dec_kv_heads": dec_heads,
        "dec_head_dim": d_model // dec_heads,
        "dec_mlp_dim": dec_ffn,
        "dec_max_pos": max_tgt,
        "scale_embedding": int(bool(cfg_raw.get("scale_embedding", False))),
        "dec_vocab_size": vocab_size,
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
    }


def _whisper_prefix(store: Any) -> str:
    if store.has("model.encoder.conv1.weight"):
        return "model."
    if store.has("encoder.conv1.weight"):
        return ""
    raise ValueError("Checkpoint does not contain HF Whisper encoder weights")


def _zero_like_bias(w: np.ndarray) -> np.ndarray:
    return np.zeros((w.shape[0],), dtype=np.float32)


def _pack_whisper_encoder(w: _TfwWriter, store: Any, pfx: str, enc_layers: int) -> None:
    ep = f"{pfx}encoder."
    w.add_f32("stem1.w", store.get_f32(f"{ep}conv1.weight"))
    w.add_f32("stem1.b", store.get_f32(f"{ep}conv1.bias"))
    w.add_f32("stem2.w", store.get_f32(f"{ep}conv2.weight"))
    w.add_f32("stem2.b", store.get_f32(f"{ep}conv2.bias"))
    w.add_f32("enc.pos", store.get_f32(f"{ep}embed_positions.weight"))

    for i in range(enc_layers):
        lp = f"{ep}layers.{i}."
        op = f"enc.L{i}."
        w.add_f32(f"{op}attn_ln.w", store.get_f32(f"{lp}self_attn_layer_norm.weight"))
        w.add_f32(f"{op}attn_ln.b", store.get_f32(f"{lp}self_attn_layer_norm.bias"))
        qw = store.get_f32(f"{lp}self_attn.q_proj.weight")
        kw = store.get_f32(f"{lp}self_attn.k_proj.weight")
        vw = store.get_f32(f"{lp}self_attn.v_proj.weight")
        qb = store.get_f32(f"{lp}self_attn.q_proj.bias")
        kb = store.get_f32(f"{lp}self_attn.k_proj.bias") if store.has(f"{lp}self_attn.k_proj.bias") else _zero_like_bias(kw)
        vb = store.get_f32(f"{lp}self_attn.v_proj.bias")
        w.add_f16(f"{op}qkv.w", np.concatenate([qw, kw, vw], axis=0))
        w.add_f32(f"{op}qkv.b", np.concatenate([qb, kb, vb], axis=0))
        w.add_f16(f"{op}out.w", store.get_f32(f"{lp}self_attn.out_proj.weight"))
        w.add_f32(f"{op}out.b", store.get_f32(f"{lp}self_attn.out_proj.bias"))
        w.add_f32(f"{op}ff2_ln.w", store.get_f32(f"{lp}final_layer_norm.weight"))
        w.add_f32(f"{op}ff2_ln.b", store.get_f32(f"{lp}final_layer_norm.bias"))
        w.add_f16(f"{op}ff2.w1", store.get_f32(f"{lp}fc1.weight"))
        w.add_f32(f"{op}ff2.b1", store.get_f32(f"{lp}fc1.bias"))
        w.add_f16(f"{op}ff2.w2", store.get_f32(f"{lp}fc2.weight"))
        w.add_f32(f"{op}ff2.b2", store.get_f32(f"{lp}fc2.bias"))

    w.add_f32("enc.ln.w", store.get_f32(f"{ep}layer_norm.weight"))
    w.add_f32("enc.ln.b", store.get_f32(f"{ep}layer_norm.bias"))


def _pack_whisper_decoder(
    w: _TfwWriter, store: Any, pfx: str, dec_layers: int, has_lm: bool
) -> tuple[int, int]:
    dp = f"{pfx}decoder."
    tok_emb = store.get_f32(f"{dp}embed_tokens.weight")
    w.add_f16("dec.tok_emb", tok_emb)
    w.add_f32("dec.pos_emb", store.get_f32(f"{dp}embed_positions.weight"))

    for i in range(dec_layers):
        lp = f"{dp}layers.{i}."
        op = f"dec.L{i}."
        w.add_f32(f"{op}self_ln.w", store.get_f32(f"{lp}self_attn_layer_norm.weight"))
        w.add_f32(f"{op}self_ln.b", store.get_f32(f"{lp}self_attn_layer_norm.bias"))
        sqw = store.get_f32(f"{lp}self_attn.q_proj.weight")
        skw = store.get_f32(f"{lp}self_attn.k_proj.weight")
        svw = store.get_f32(f"{lp}self_attn.v_proj.weight")
        sqb = store.get_f32(f"{lp}self_attn.q_proj.bias")
        skb = store.get_f32(f"{lp}self_attn.k_proj.bias") if store.has(f"{lp}self_attn.k_proj.bias") else _zero_like_bias(skw)
        svb = store.get_f32(f"{lp}self_attn.v_proj.bias")
        w.add_f16(f"{op}self_qkv.w", np.concatenate([sqw, skw, svw], axis=0))
        w.add_f32(f"{op}self_qkv.b", np.concatenate([sqb, skb, svb], axis=0))
        w.add_f16(f"{op}self_out.w", store.get_f32(f"{lp}self_attn.out_proj.weight"))
        w.add_f32(f"{op}self_out.b", store.get_f32(f"{lp}self_attn.out_proj.bias"))

        w.add_f32(f"{op}cross_ln.w", store.get_f32(f"{lp}encoder_attn_layer_norm.weight"))
        w.add_f32(f"{op}cross_ln.b", store.get_f32(f"{lp}encoder_attn_layer_norm.bias"))
        w.add_f16(f"{op}cross_q.w", store.get_f32(f"{lp}encoder_attn.q_proj.weight"))
        w.add_f32(f"{op}cross_q.b", store.get_f32(f"{lp}encoder_attn.q_proj.bias"))
        ckw = store.get_f32(f"{lp}encoder_attn.k_proj.weight")
        cvw = store.get_f32(f"{lp}encoder_attn.v_proj.weight")
        ckb = store.get_f32(f"{lp}encoder_attn.k_proj.bias") if store.has(f"{lp}encoder_attn.k_proj.bias") else _zero_like_bias(ckw)
        cvb = store.get_f32(f"{lp}encoder_attn.v_proj.bias")
        w.add_f16(f"{op}cross_kv.w", np.concatenate([ckw, cvw], axis=0))
        w.add_f32(f"{op}cross_kv.b", np.concatenate([ckb, cvb], axis=0))
        w.add_f16(f"{op}cross_out.w", store.get_f32(f"{lp}encoder_attn.out_proj.weight"))
        w.add_f32(f"{op}cross_out.b", store.get_f32(f"{lp}encoder_attn.out_proj.bias"))

        w.add_f32(f"{op}ffn_ln.w", store.get_f32(f"{lp}final_layer_norm.weight"))
        w.add_f32(f"{op}ffn_ln.b", store.get_f32(f"{lp}final_layer_norm.bias"))
        w.add_f16(f"{op}fc1.w", store.get_f32(f"{lp}fc1.weight"))
        w.add_f32(f"{op}fc1.b", store.get_f32(f"{lp}fc1.bias"))
        w.add_f16(f"{op}fc2.w", store.get_f32(f"{lp}fc2.weight"))
        w.add_f32(f"{op}fc2.b", store.get_f32(f"{lp}fc2.bias"))

    w.add_f32("dec.final_ln.w", store.get_f32(f"{dp}layer_norm.weight"))
    w.add_f32("dec.final_ln.b", store.get_f32(f"{dp}layer_norm.bias"))
    lm_src = store.get_f32("proj_out.weight") if store.has("proj_out.weight") else tok_emb
    lm_w, v_size, v_pad = _pad_rows_8(lm_src)
    if has_lm:
        w.add_f16("dec.lm_head.w", lm_w)
    return v_size, v_pad


_WHISPER_OPTIONAL_KEYS = frozenset({
    "proj_out.weight",
    "model.decoder.embed_tokens.weight",
    "decoder.embed_tokens.weight",
})


def pack_hf_whisper_weights(
    source: str | pathlib.Path,
    tfw_path: str | pathlib.Path | None = None,
    *,
    cache_dir: str | pathlib.Path | None = None,
    _digest_fn: Any = None,
) -> pathlib.Path:
    """Pack a real Hugging Face Whisper checkpoint into `.tfw` + `.tfw.json`."""
    model_dir = load_backend_module("packers.vit").resolve_hf_model_dir(str(source))
    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg = validate_whisper_config(cfg_raw)

    if tfw_path is None:
        base = pathlib.Path(cache_dir) if cache_dir else default_cache_dir("asr_ext")
        base.mkdir(parents=True, exist_ok=True)
        digest = (
            _digest_fn(model_dir)
            if _digest_fn is not None
            else hashlib.sha256(f"{PACK_VERSION}:{model_dir}".encode()).hexdigest()[:16]
        )
        out_path = base / f"whisper_{digest}.tfw"
        if out_path.exists() and pathlib.Path(f"{out_path}.json").exists():
            return out_path
    else:
        out_path = pathlib.Path(tfw_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

    store = _TrackedWeightStore(model_dir)
    try:
        pfx = _whisper_prefix(store)
        has_decoder = store.has(f"{pfx}decoder.embed_tokens.weight")
        has_cls = store.has("projector.weight") and store.has("classifier.weight")
        has_lm = has_decoder and (store.has("proj_out.weight") or store.has(f"{pfx}decoder.embed_tokens.weight"))

        cfg["has_decoder"] = int(has_decoder)
        cfg["has_lm_head"] = int(has_lm)
        cfg["has_cls_head"] = int(has_cls)

        w = _TfwWriter(out_path)
        _pack_whisper_encoder(w, store, pfx, int(cfg["enc_layers"]))
        if has_decoder:
            v_size, v_pad = _pack_whisper_decoder(w, store, pfx, int(cfg["dec_layers"]), has_lm)
            cfg["dec_vocab_size"] = v_size
            cfg["dec_vocab_pad"] = v_pad
        else:
            cfg["dec_vocab_pad"] = ((int(cfg["dec_vocab_size"]) + 7) // 8) * 8

        if has_cls:
            proj_w = store.get_f32("projector.weight")
            head_w, num_labels, num_labels_pad = _pad_rows_8(store.get_f32("classifier.weight"))
            w.add_f16("cls.proj.w", proj_w)
            w.add_f32("cls.proj.b", store.get_f32("projector.bias"))
            w.add_f16("cls.head.w", head_w)
            w.add_f32("cls.head.b", store.get_f32("classifier.bias"))
            cfg["cls_proj_dim"] = int(proj_w.shape[0])
            cfg["num_labels"] = num_labels
            cfg["num_labels_pad"] = num_labels_pad

        unexpected = sorted(store.keys() - store.consumed - _WHISPER_OPTIONAL_KEYS)
        if unexpected:
            raise ValueError(
                f"Unsupported extra weights in whisper checkpoint: {unexpected[:4]}"
            )

        return _finalize(out_path, w, cfg, "asr_ext_hf_whisper")
    finally:
        store.close()


def _pack_asr_stem_and_attn_ff2(
    w: _TfwWriter, sd: dict[str, torch.Tensor], p: str, op: str
) -> None:
    w.add_f32(f"{op}attn_ln.w", _np32(sd[f"{p}attn_ln.weight"]))
    w.add_f32(f"{op}attn_ln.b", _np32(sd[f"{p}attn_ln.bias"]))
    w.add_f16(
        f"{op}qkv.w",
        np.concatenate([_np32(sd[f"{p}q.weight"]), _np32(sd[f"{p}k.weight"]), _np32(sd[f"{p}v.weight"])], axis=0),
    )
    w.add_f32(
        f"{op}qkv.b",
        np.concatenate([_np32(sd[f"{p}q.bias"]), _np32(sd[f"{p}k.bias"]), _np32(sd[f"{p}v.bias"])], axis=0),
    )
    w.add_f16(f"{op}out.w", _np32(sd[f"{p}out.weight"]))
    w.add_f32(f"{op}out.b", _np32(sd[f"{p}out.bias"]))


def _pack_asr_ffn(w: _TfwWriter, sd: dict[str, torch.Tensor], p: str, op: str, tag: str) -> None:
    w.add_f32(f"{op}{tag}_ln.w", _np32(sd[f"{p}{tag}_ln.weight"]))
    w.add_f32(f"{op}{tag}_ln.b", _np32(sd[f"{p}{tag}_ln.bias"]))
    w.add_f16(f"{op}{tag}.w1", _np32(sd[f"{p}{tag}_fc1.weight"]))
    w.add_f32(f"{op}{tag}.b1", _np32(sd[f"{p}{tag}_fc1.bias"]))
    w.add_f16(f"{op}{tag}.w2", _np32(sd[f"{p}{tag}_fc2.weight"]))
    w.add_f32(f"{op}{tag}.b2", _np32(sd[f"{p}{tag}_fc2.bias"]))


def _pack_asr_stem(w: _TfwWriter, sd: dict[str, torch.Tensor], enc_has_pos: int) -> None:
    for s in ("stem1", "stem2"):
        w.add_f32(f"{s}.w", _np32(sd[f"{s}.weight"]))
        w.add_f32(f"{s}.b", _np32(sd[f"{s}.bias"]))
    if enc_has_pos:
        w.add_f32("enc.pos", _np32(sd["enc_pos"]))


def _init_asr_ext_pack(
    model: torch.nn.Module,
    config: dict[str, Any],
    tfw_path: str | pathlib.Path,
    *,
    mode: int,
    default_has_pos: int,
    head_key: str,
) -> tuple[dict[str, torch.Tensor], dict[str, Any], pathlib.Path, _TfwWriter, np.ndarray, int, int]:
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    enc_d = int(config["enc_d"])
    enc_layers = int(config["enc_layers"])
    head_w, vocab_size, vocab_pad = _pad_rows_8(_np32(sd[head_key]))
    cfg: dict[str, Any] = {
        "mode": mode,
        "n_mels": int(config["n_mels"]),
        "enc_d": enc_d,
        "enc_layers": enc_layers,
        "enc_heads": int(config["enc_heads"]),
        "enc_head_dim": int(config.get("enc_head_dim", enc_d // int(config["enc_heads"]))),
        "enc_mlp_dim": int(config["enc_mlp_dim"]),
        "enc_max_pos": int(config.get("enc_max_pos", 1500)),
        "enc_has_pos": int(config.get("enc_has_pos", default_has_pos)),
        "ln_eps": float(config.get("ln_eps", 1e-5)),
    }
    out_path = pathlib.Path(tfw_path)
    w = _TfwWriter(out_path)
    _pack_asr_stem(w, sd, cfg["enc_has_pos"])
    return sd, cfg, out_path, w, head_w, vocab_size, vocab_pad


def pack_conformer_ctc_from_module(
    model: torch.nn.Module,
    config: dict[str, Any],
    tfw_path: str | pathlib.Path,
) -> pathlib.Path:
    """Pack a FastConformer-CTC / Parakeet-Unified / Cohere-2.0 PyTorch module into `.tfw`."""
    sd, cfg, out_path, w, ctc_w, vocab_size, vocab_pad = _init_asr_ext_pack(
        model, config, tfw_path, mode=0, default_has_pos=0, head_key="ctc_head.weight"
    )
    cfg["conv_kernel"] = int(config.get("conv_kernel", 9))
    cfg["vocab_size"] = vocab_size
    cfg["vocab_size_pad"] = vocab_pad
    for i in range(cfg["enc_layers"]):
        p, op = f"layers.{i}.", f"enc.L{i}."
        _pack_asr_ffn(w, sd, p, op, "ff1")
        _pack_asr_stem_and_attn_ff2(w, sd, p, op)
        w.add_f32(f"{op}conv_ln.w", _np32(sd[f"{p}conv_ln.weight"]))
        w.add_f32(f"{op}conv_ln.b", _np32(sd[f"{p}conv_ln.bias"]))
        w.add_f16(f"{op}pw1.w", _np32(sd[f"{p}pw1.weight"]))
        w.add_f32(f"{op}pw1.b", _np32(sd[f"{p}pw1.bias"]))
        w.add_f32(f"{op}dw.w", _np32(sd[f"{p}dw.weight"]))
        w.add_f32(f"{op}dw.b", _np32(sd[f"{p}dw.bias"]))
        w.add_f16(f"{op}pw2.w", _np32(sd[f"{p}pw2.weight"]))
        w.add_f32(f"{op}pw2.b", _np32(sd[f"{p}pw2.bias"]))
        _pack_asr_ffn(w, sd, p, op, "ff2")
        w.add_f32(f"{op}final_ln.w", _np32(sd[f"{p}final_ln.weight"]))
        w.add_f32(f"{op}final_ln.b", _np32(sd[f"{p}final_ln.bias"]))
    w.add_f16("ctc.w", ctc_w)
    w.add_f32("ctc.b", _np32(sd["ctc_head.bias"]))
    return _finalize(out_path, w, cfg, "asr_ext_conformer_ctc")


def pack_voxtral_from_module(
    model: torch.nn.Module,
    config: dict[str, Any],
    tfw_path: str | pathlib.Path,
) -> pathlib.Path:
    """Pack a Voxtral (Whisper Audio Encoder + Frame-Stack Adapter + Mistral LLM) module into `.tfw`."""
    sd, cfg, out_path, w, lm_w, dec_vocab, dec_vocab_pad = _init_asr_ext_pack(
        model, config, tfw_path, mode=1, default_has_pos=1, head_key="lm_head.weight"
    )
    dec_layers = int(config["dec_layers"])
    cfg.update(
        {
            "stack_k": int(config.get("stack_k", 4)),
            "dec_d": int(config["dec_d"]),
            "dec_layers": dec_layers,
            "dec_heads": int(config["dec_heads"]),
            "dec_kv_heads": int(config["dec_kv_heads"]),
            "dec_head_dim": int(config["dec_head_dim"]),
            "dec_mlp_dim": int(config["dec_mlp_dim"]),
            "dec_rope_theta": float(config.get("dec_rope_theta", 1000000.0)),
            "dec_rms_eps": float(config.get("dec_rms_eps", 1e-5)),
            "dec_vocab_size": dec_vocab,
            "dec_vocab_pad": dec_vocab_pad,
            "eos_token_id": int(config.get("eos_token_id", 2)),
        }
    )
    for i in range(cfg["enc_layers"]):
        p, op = f"enc_layers.{i}.", f"enc.L{i}."
        _pack_asr_stem_and_attn_ff2(w, sd, p, op)
        _pack_asr_ffn(w, sd, p, op, "ff2")
    w.add_f32("enc.ln.w", _np32(sd["enc_ln.weight"]))
    w.add_f32("enc.ln.b", _np32(sd["enc_ln.bias"]))
    for s in ("proj1", "proj2"):
        w.add_f16(f"{s}.w", _np32(sd[f"{s}.weight"]))
        w.add_f32(f"{s}.b", _np32(sd[f"{s}.bias"]))
    for i in range(dec_layers):
        p, op = f"dec_layers.{i}.", f"dec.L{i}."
        w.add_f32(f"{op}ln1.w", _np32(sd[f"{p}ln1.weight"]))
        w.add_f16(f"{op}qkv.w", np.concatenate([_np32(sd[f"{p}q.weight"]), _np32(sd[f"{p}k.weight"]), _np32(sd[f"{p}v.weight"])], axis=0))
        w.add_f16(f"{op}out.w", _np32(sd[f"{p}out.weight"]))
        w.add_f32(f"{op}ln2.w", _np32(sd[f"{p}ln2.weight"]))
        w.add_f16(f"{op}fc1.w", np.concatenate([_np32(sd[f"{p}gate.weight"]), _np32(sd[f"{p}up.weight"])], axis=0))
        w.add_f16(f"{op}fc2.w", _np32(sd[f"{p}down.weight"]))
    w.add_f32("dec.final_ln.w", _np32(sd["dec_final_ln.weight"]))
    w.add_f16("dec.lm_head.w", lm_w)
    return _finalize(out_path, w, cfg, "asr_ext_voxtral")
