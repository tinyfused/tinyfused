# SPDX-License-Identifier: MIT
"""Unified zero-PyTorch text encoder & reranker weight packer for CUDA (v7) and Metal (v5)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import pathlib
import re
import sys
from collections.abc import Callable
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime._bert_layers import CentredInputs, Probe, centred_inputs, write_layer
from tinyfused_runtime._text_modules import activation_number, checked_pooling, esm_tokenizer

from ._text_enc_shared import (
    ACT_GELU_EXACT,
    ACT_RELU,
    HEAD_DEBERTA_CLS,
    HEAD_DENSE_PROJ,
    HEAD_LINEAR,
    HEAD_MODERNBERT_CLS,
    HEAD_RERANK,
    HEAD_TOKEN,
    NORM_LAYERNORM,
    NORM_RMSNORM,
    POOL_CLS,
    POOL_MEAN,
    POS_ABS,
    POS_MPNET,
    POS_ROPE,
    TextEncTensorWriter,
    TextEncWeightLoader,
    _compute_mpnet_rel_bucket_lut,
    _deberta_spm_to_tokenizer_json,
    _rerank_head_keys,
    _rope_inv_freq,
    _spm_bpe_to_tokenizer_json,
    _swap_halves,
    build_base_cfg_out,
    cfg_deberta,
    cfg_rope_encoder,
    init_text_enc_state,
    pack_deberta_rel_table,
    pack_emb_proj,
    pack_layer_albert,
    pack_layer_modernbert,
    pack_layer_nomic,
    pack_layer_plamo,
    project_deberta_rel_qk,
    resolve_text_enc_model_dir,
    text_enc_source_files,
)

_IGNORED_PREFIXES = (
    "cls.predictions.", "cls.seq_relationship.", "lm_head.", "predictions.",
    "vocab_transform.", "vocab_layer_norm.", "vocab_projector.",
    "discriminator_predictions.", "contact_head.", "pooler.", "head.",
)
_IGNORED_SUFFIXES = (
    ".position_ids", ".token_type_ids", ".rotary_emb.inv_freq", ".rotary_embeddings.inv_freq",
    ".pooler.dense.weight", ".pooler.dense.bias", ".pooler.weight", ".pooler.bias",
)
_BASE_ENCODER_OPTIONAL = frozenset({"classifier.weight", "classifier.bias"})
_ESM_UNUSED = ("contact_head.", "embeddings.position_embeddings.weight")
_LARGE_GTE_ACTIVATION = 250.0


@dataclass(frozen=True)
class TextEncPackProfile:
    """Explicit backend differences between CUDA (v7) and Metal (v5) text_enc packers."""

    pack_version: str
    is_cuda: bool
    max_rope_seq: int
    default_has_cls_dense_bias: int
    init_gemma2_head: bool
    init_modernbert_cls_head: bool
    plamo_cfg_theta: bool
    write_centred_flag: bool


CUDA_PROFILE = TextEncPackProfile(
    pack_version="text_enc-cuda-tfw-v7",
    is_cuda=True,
    max_rope_seq=32768,
    default_has_cls_dense_bias=1,
    init_gemma2_head=True,
    init_modernbert_cls_head=False,
    plamo_cfg_theta=False,
    write_centred_flag=False,
)

METAL_PROFILE = TextEncPackProfile(
    pack_version="text_enc-metal-tfw-v5",
    is_cuda=False,
    max_rope_seq=8192,
    default_has_cls_dense_bias=0,
    init_gemma2_head=False,
    init_modernbert_cls_head=True,
    plamo_cfg_theta=True,
    write_centred_flag=True,
)


# ---------------------------------------------------------------------------
# CUDA-specific high-precision splitting helpers (DeBERTa & GTE)
# ---------------------------------------------------------------------------


def _has_split_geom(cfg: dict[str, Any], model_types: tuple[str, ...]) -> bool:
    width, heads = int(cfg.get("hidden_size") or 0), int(cfg.get("num_attention_heads") or 1)
    return (
        cfg.get("model_type") in model_types
        and width in (384, 768, 1024)
        and width == 64 * heads
        and int(cfg.get("intermediate_size") or 0) % 64 == 0
    )


def splits_deberta_inputs(cfg: dict[str, Any]) -> bool:
    """Whether the engine has the attention and the products that use ``_DebertaProbe``."""
    width = int(cfg.get("hidden_size") or 0)
    return _has_split_geom(cfg, ("deberta-v2", "deberta-v3")) and int(cfg.get("embedding_size") or width) == width


def _splits_gte_inputs(cfg: dict[str, Any]) -> bool:
    """Whether the engine has the attention and the products for ``_finer_gte_layers``."""
    return _has_split_geom(cfg, ("gte", "new"))


def _two_halves(w: np.ndarray) -> np.ndarray:
    high = w.astype(np.float16)
    return np.concatenate([high, (w - high).astype(np.float16)])


def _with_rests(w: np.ndarray, gated: bool = False) -> np.ndarray:
    high = w.astype(np.float16)
    exponent = (high.view(np.uint16) >> 10 & 31).astype(np.int32)
    steps = np.rint(np.ldexp((w - high).astype(np.float32), 33 - exponent))
    rests = np.where(exponent == 0, 128, np.clip(steps, -128, 127) + 128).astype(np.uint8)
    order = np.array([(2 * t, 2 * t + 8, 2 * t + 1, 2 * t + 9) for t in range(4)]).ravel()
    rests = rests.reshape(len(w), -1, 16)[..., order].reshape(w.shape)

    def tiles(x: np.ndarray) -> np.ndarray:
        if gated:
            x = x.reshape(2, -1, 32, x.shape[1]).swapaxes(0, 1)
        x = x.reshape(-1, 64, w.shape[1] // 32, 32).swapaxes(1, 2)
        return np.ascontiguousarray(x).view(np.uint8).reshape(*x.shape[:2], -1)

    return np.concatenate([tiles(high), tiles(rests)], axis=2).ravel()


def _finer_gte_layers(
    ld: TextEncWeightLoader, prefix: str, layers: int, heads: int, eps: float, inv_freq: np.ndarray
) -> int:
    n = 128
    norm = lambda x, w, b: (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + eps) * w + b
    word = ld.get(f"{prefix}embeddings.word_embeddings.weight", as_f16=True)
    ids = (np.arange(2 * n) * 397 % max(len(word) // 4, 1) + 3) % len(word)
    x = word[ids].astype(np.float32)
    if ld.has(kinds := f"{prefix}embeddings.token_type_embeddings.weight"):
        x = x + ld.get(kinds)[0]
    x = norm(x, ld.get(f"{prefix}embeddings.LayerNorm.weight"), ld.get(f"{prefix}embeddings.LayerNorm.bias"))
    angle = np.arange(n, dtype=np.float32)[:, None] * inv_freq
    cos, sin = np.cos(angle), np.sin(angle)
    count = 0
    for i in range(layers):
        lp = f"{prefix}encoder.layer.{i}"
        get = lambda name, lp=lp: (ld.get(f"{lp}.{name}.weight"), ld.get(f"{lp}.{name}.bias"))
        w, b = get("attention.qkv_proj")
        q, k, v = ((x @ part.T + c).reshape(2, n, heads, -1).transpose(0, 2, 1, 3) for part, c in zip(np.split(w, 3), np.split(b, 3), strict=True))
        turned = [np.concatenate([a0 * cos - a1 * sin, a1 * cos + a0 * sin], axis=-1) for a0, a1 in (np.split(a, 2, axis=-1) for a in (q, k))]
        score = turned[0] @ turned[1].transpose(0, 1, 3, 2) / math.sqrt(q.shape[-1])
        share = np.exp(score - score.max(-1, keepdims=True))
        out = (share / share.sum(-1, keepdims=True) @ v).transpose(0, 2, 1, 3).reshape(x.shape)
        w, b = get("attention.o_proj")
        x = norm(x + out @ w.T + b, *get("attn_ln"))
        up, gate = np.split(x @ ld.get(f"{lp}.mlp.up_gate_proj.weight").T, 2, axis=-1)
        f = up * 0.5 * gate * (1 + np.tanh(math.sqrt(2 / math.pi) * (gate + 0.044715 * gate**3)))
        if np.abs(f).max() > _LARGE_GTE_ACTIVATION * np.sqrt((f * f).mean()):
            count = min(i + 4, layers)
        w, b = get("mlp.down_proj")
        x = norm(x + f @ w.T + b, *get("mlp_ln"))
    return count


class _DebertaProbe(Probe):
    LARGE_MEAN = 8.0

    def __init__(self, word_emb: np.ndarray, norm: tuple[np.ndarray, np.ndarray], eps: float, act: str) -> None:
        super().__init__(eps, act)
        self.x = self._norm(word_emb[self._ids(len(word_emb), 2 * self.TOKENS)].astype(np.float32), norm).reshape(2, self.TOKENS, -1)

    def layer(
        self, w: dict[str, np.ndarray], qkv_w: list[np.ndarray], qkv_b: list[np.ndarray],
        relative: list[np.ndarray], lut: np.ndarray, scale: float, heads: int,
    ) -> tuple[np.ndarray, float]:
        n, x = self.TOKENS, self.x
        split = lambda a: a.reshape(*a.shape[:-1], heads, -1)
        q, k, v = (split(x @ a.T + b) for a, b in zip(qkv_w, qkv_b, strict=True))
        mean, spread = k.mean((0, 1)), k.std((0, 1))
        rq, rk = (split(a) for a in relative)
        bucket = lut[len(lut) // 2 + np.arange(n)[:, None] - np.arange(n)[None, :]]
        rows, cols = np.arange(n)[:, None], np.arange(n)[None, :]
        out = np.empty_like(q)
        for h in range(heads):
            for i in range(2):
                a, c, e = q[i, :, h], k[i, :, h], v[i, :, h]
                s = (a @ c.T + (a @ rk[:, h].T)[rows, bucket] + (c @ rq[:, h].T)[cols, bucket]) * scale
                p = np.exp(s - s.max(-1, keepdims=True))
                out[i, :, h] = p / p.sum(-1, keepdims=True) @ e
        x = self._norm(x + out.reshape(x.shape) @ w["o_w"].T + w["o_b"], (w["ln1_w"], w["ln1_b"]))
        f = self._activation(x @ w["fc1_w"].T + w["fc1_b"])
        self.x = self._norm(x + f @ w["fc2_w"].T + w["fc2_b"], (w["ln2_w"], w["ln2_b"]))
        return mean.reshape(-1), float(np.linalg.norm(mean) / max(float(np.linalg.norm(spread)), 1e-12))


# ---------------------------------------------------------------------------
# Architecture & prefix resolvers
# ---------------------------------------------------------------------------


def _cfg_basic_head(model_type: str, st: Any) -> None:
    if st.is_token_classifier:
        st.head_mode = HEAD_LINEAR
    elif st.is_reranker and model_type in ("distilbert", "electra"):
        st.head_mode = HEAD_DEBERTA_CLS
        st.head_act_type = ACT_RELU if model_type == "distilbert" else ACT_GELU_EXACT


def _cfg_basic_encoder(model_type: str, sub_cfg: dict[str, Any], st: Any) -> bool:
    if model_type in ("xlm-roberta", "roberta", "bert"):
        st.pos_mode = POS_ABS
        st.pos_offset = st.pad_token_id + 1 if model_type != "bert" else 0
        st.act_type = activation_number(str(sub_cfg.get("hidden_act", "gelu")))
        _cfg_basic_head(model_type, st)
        return True
    if model_type == "mpnet":
        st.pos_mode, st.pos_offset, st.has_tt_emb = POS_MPNET, st.pad_token_id + 1, 0
        st.act_type = activation_number(str(sub_cfg.get("hidden_act", "gelu")))
        return True
    if model_type == "distilbert":
        st.pos_mode, st.pos_offset, st.has_tt_emb = POS_ABS, 0, 0
        st.act_type = activation_number(str(sub_cfg.get("activation", "gelu")))
        _cfg_basic_head(model_type, st)
        return True
    if model_type in ("electra", "albert"):
        st.pos_mode, st.pos_offset = POS_ABS, 0
        st.emb_dim = int(sub_cfg.get("embedding_size", st.hidden_dim if model_type == "electra" else 128))
        st.act_type = activation_number(str(sub_cfg.get("hidden_act", "gelu" if model_type == "electra" else "gelu_new")))
        _cfg_basic_head(model_type, st)
        return True
    return False


def _cfg_modernbert_head(cfg: dict[str, Any], st: Any) -> None:
    st.head_mode = HEAD_MODERNBERT_CLS
    st.head_pool = POOL_MEAN if str(cfg.get("classifier_pooling", "cls")).lower() == "mean" else POOL_CLS
    st.head_act_type = activation_number(str(cfg.get("classifier_activation", cfg.get("hidden_activation", "gelu"))))
    st.has_cls_dense_bias = int(bool(cfg.get("classifier_bias", False)))


def _resolve_layer_is_global(cfg: dict[str, Any], num_layers: int, every_n: int, offset: int = 0) -> list[int]:
    ltypes = cfg.get("layer_types")
    if isinstance(ltypes, list) and len(ltypes) == num_layers:
        return [1 if str(t) == "full_attention" else 0 for t in ltypes]
    if every_n > 0:
        return [1 if ((i + offset) % every_n == 0) else 0 for i in range(num_layers)]
    return [1] * num_layers


def _cfg_modernbert(cfg: dict[str, Any], st: Any, *, is_cuda: bool) -> None:
    st.pre_norm, st.norm_type = 1, NORM_LAYERNORM
    st.has_norm_bias = int(bool(cfg.get("norm_bias", False)))
    st.emb_norm = st.has_final_norm = 1
    st.layer0_skip_attn_norm = 0 if is_cuda else 1
    st.pos_mode, st.has_pos_emb, st.has_tt_emb, st.is_gated = POS_ROPE, 0, 0, 1
    st.act_type = activation_number(str(cfg.get("hidden_activation", cfg.get("hidden_act", "gelu"))))
    st.has_qkv_bias = st.has_o_bias = int(bool(cfg.get("attention_bias", False)))
    st.has_fc1_bias = st.has_fc2_bias = int(bool(cfg.get("mlp_bias", False)))
    st.local_attn_window = int(cfg["sliding_window"]) * 2 if cfg.get("sliding_window") is not None else int(cfg.get("local_attention", 128))
    st.global_attn_every_n_layers = int(cfg.get("global_attn_every_n_layers", 3))
    st.layer_is_global = _resolve_layer_is_global(cfg, st.num_layers, st.global_attn_every_n_layers)
    rp = cfg.get("rope_parameters", {}) if isinstance(cfg.get("rope_parameters"), dict) else {}
    st.rope_theta = float(rp.get("full_attention", {}).get("rope_theta", cfg.get("global_rope_theta", cfg.get("rotary_emb_base", 160000.0))))
    st.rope_theta_local = float(rp.get("sliding_attention", {}).get("rope_theta", cfg.get("local_rope_theta", cfg.get("local_attn_rotary_emb_base", 10000.0))))
    if is_cuda and (st.is_reranker or st.is_token_classifier):
        _cfg_modernbert_head(cfg, st)


def _cfg_gemma2_per_layer_metal(plc: dict[str, Any], st: Any) -> None:
    for idx_l in range(st.num_layers):
        lcfg = plc.get(f"{idx_l:02d}") or plc.get(str(idx_l))
        if not isinstance(lcfg, dict):
            continue
        if "head_dim" in lcfg:
            st.layer_head_dim[idx_l] = int(lcfg["head_dim"])
            if st.layer_is_global[idx_l]:
                st.global_head_dim = int(lcfg["head_dim"])
        if "num_key_value_heads" in lcfg:
            st.layer_kv_heads[idx_l] = int(lcfg["num_key_value_heads"])
            if st.layer_is_global[idx_l]:
                st.global_n_kv_heads = int(lcfg["num_key_value_heads"])


def _cfg_gemma2_per_layer(sub_cfg: dict[str, Any], st: Any, *, is_cuda: bool) -> None:
    plc = sub_cfg.get("per_layer_config", {})
    if is_cuda:
        if isinstance(plc, dict) and plc:
            first_plc = next(iter(plc.values()))
            st.global_head_dim = int(first_plc.get("head_dim", st.head_dim))
            st.global_n_kv_heads = int(first_plc.get("num_key_value_heads", st.n_kv_heads))
        else:
            st.global_head_dim = int(sub_cfg.get("global_head_dim", st.head_dim))
            st.global_n_kv_heads = int(sub_cfg.get("global_num_key_value_heads", st.n_kv_heads))
    elif isinstance(plc, dict):
        _cfg_gemma2_per_layer_metal(plc, st)


def _cfg_gemma2(sub_cfg: dict[str, Any], st: Any, *, is_cuda: bool) -> None:
    st.pre_norm, st.norm_type = 1, NORM_RMSNORM
    st.has_norm_bias = st.rmsnorm_add_one = st.emb_norm = 0
    st.emb_scale = 1.0 if is_cuda else math.sqrt(float(st.hidden_dim))
    st.has_final_norm = st.post_attn_norm = st.post_ffn_norm = st.qk_norm = st.v_norm = st.has_ple = st.has_layer_scalar = 1
    st.attn_scale, st.attn_logit_softcap = 1.0, float(sub_cfg.get("attn_logit_softcapping", 0.0) or 0.0)
    st.pos_mode, st.has_pos_emb, st.has_tt_emb, st.is_gated = POS_ROPE, 0, 0, 1
    st.act_type = activation_number(str(sub_cfg.get("hidden_activation", "gelu_pytorch_tanh")))
    st.has_qkv_bias = st.has_o_bias = st.has_fc1_bias = st.has_fc2_bias = 0
    st.ple_dim = int(sub_cfg.get("hidden_size_per_layer_input", st.hidden_dim))
    st.ple_norm_eps = st.ln_eps * float(st.hidden_dim) if is_cuda else st.ln_eps
    st.local_attn_window = int(sub_cfg.get("sliding_window", 512)) * 2
    st.global_attn_every_n_layers, st.global_attn_offset = 6, 1
    if not is_cuda:
        st.head_mode, st.pool_mode, st.default_l2_norm = HEAD_DENSE_PROJ, POOL_MEAN, 1
        st.output_dim = st.dense1_dim = int(sub_cfg.get("embedding_dim", st.hidden_dim))
    st.layer_is_global = _resolve_layer_is_global(sub_cfg, st.num_layers, 6, offset=1)
    _cfg_gemma2_per_layer(sub_cfg, st, is_cuda=is_cuda)
    rp = sub_cfg.get("rope_parameters", {}) if isinstance(sub_cfg.get("rope_parameters"), dict) else {}
    st.rope_theta = float(rp.get("full_attention", {}).get("rope_theta", 1000000.0))
    st.rope_theta_local = float(rp.get("sliding_attention", {}).get("rope_theta", 10000.0))


def _resolve_arch(
    model_type: str, is_gemma2: bool, cfg: dict[str, Any], sub_cfg: dict[str, Any], st: Any, profile: TextEncPackProfile
) -> None:
    if _cfg_basic_encoder(model_type, sub_cfg, st) or cfg_rope_encoder(
        model_type, cfg, sub_cfg, st, plamo_cfg_theta=profile.plamo_cfg_theta
    ):
        return
    if model_type in ("deberta-v2", "deberta-v3"):
        cfg_deberta(sub_cfg, st)
    elif model_type == "modernbert":
        _cfg_modernbert(cfg, st, is_cuda=profile.is_cuda)
    elif is_gemma2:
        _cfg_gemma2(sub_cfg, st, is_cuda=profile.is_cuda)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")


def _detect_modernbert_prefix(all_keys: set[str], st: Any, is_cuda: bool) -> str:
    prefix = "model." if "model.embeddings.tok_embeddings.weight" in all_keys else ""
    if is_cuda:
        st.layer0_skip_attn_norm = 0 if f"{prefix}layers.0.attn_norm.weight" in all_keys else 1
        st.has_norm_bias = int(f"{prefix}embeddings.norm.bias" in all_keys)
        st.has_qkv_bias = int(f"{prefix}layers.0.attn.Wqkv.bias" in all_keys)
        st.has_o_bias = int(f"{prefix}layers.0.attn.Wo.bias" in all_keys)
        st.has_fc1_bias = int(f"{prefix}layers.0.mlp.Wi.bias" in all_keys)
        st.has_fc2_bias = int(f"{prefix}layers.0.mlp.Wo.bias" in all_keys)
    return prefix


def _detect_gemma_prefix(ld: TextEncWeightLoader, is_cuda: bool) -> str:
    if not is_cuda and ld._mode == "onnx":
        return "model."
    return next((p for p in ("language_model.", "model.", "") if ld.has(f"{p}embed_tokens.weight")), "")


_DIRECT_PREFIX_KEYS = {
    "esm": ("esm.", "esm.embeddings.word_embeddings.weight"),
    "deberta-v2": ("deberta.", "deberta.embeddings.word_embeddings.weight"),
    "deberta-v3": ("deberta.", "deberta.embeddings.word_embeddings.weight"),
    "plamo": ("model.", "model.embed_tokens.weight"),
}
_STD_PREFIXES = ("", "roberta.", "bert.", "distilbert.", "electra.", "albert.", "new.", "mpnet.", "model.")


def _detect_prefix(
    model_type: str, is_gemma2: bool, all_keys: set[str], ld: TextEncWeightLoader, st: Any, profile: TextEncPackProfile
) -> str:
    if model_type in _DIRECT_PREFIX_KEYS:
        pref, marker = _DIRECT_PREFIX_KEYS[model_type]
        return pref if marker in all_keys else ""
    if model_type == "modernbert":
        return _detect_modernbert_prefix(all_keys, st, profile.is_cuda)
    if is_gemma2:
        return _detect_gemma_prefix(ld, profile.is_cuda)
    return next((p for p in _STD_PREFIXES if f"{p}embeddings.word_embeddings.weight" in all_keys), "")


# ---------------------------------------------------------------------------
# Embeddings, Layers, Heads, Verification & Manifest
# ---------------------------------------------------------------------------


def _first_layer_head_dim(st: Any, global_flag: int) -> int:
    for k in range(st.num_layers):
        if st.layer_is_global[k] == global_flag:
            return int(st.layer_head_dim[k])
    return int(st.head_dim)


def _pack_rope_inv_freq(
    st: Any, ld: TextEncWeightLoader, write_tensor: Any, profile: TextEncPackProfile
) -> None:
    if profile.is_cuda and st.is_gemma2 and ld.has("model.rotary_emb.full_attention_inv_freq"):
        write_tensor("rope_inv_freq", ld.get("model.rotary_emb.full_attention_inv_freq").reshape(-1), np.float32)
        write_tensor("rope_inv_freq_local", ld.get("model.rotary_emb.sliding_attention_inv_freq").reshape(-1), np.float32)
        return
    if profile.is_cuda:
        write_tensor("rope_inv_freq", _rope_inv_freq(st.global_head_dim, st.rope_theta, st.rope_factor), np.float32)
        if st.rope_theta_local > 0.0:
            write_tensor("rope_inv_freq_local", _rope_inv_freq(st.head_dim, st.rope_theta_local, st.rope_factor), np.float32)
        return
    write_tensor("rope_inv_freq", _rope_inv_freq(_first_layer_head_dim(st, 1), st.rope_theta, st.rope_factor), np.float32)
    if st.rope_theta_local > 0.0 and 0 in st.layer_is_global:
        write_tensor("rope_inv_freq_local", _rope_inv_freq(_first_layer_head_dim(st, 0), st.rope_theta_local, st.rope_factor), np.float32)


def _pack_pos_and_ple(
    st: Any, ld: TextEncWeightLoader, pick: Any, gemma_proj: Any, write_tensor: Any, profile: TextEncPackProfile
) -> None:
    def write_ple() -> None:
        if not (st.is_gemma2 and st.has_ple):
            return
        ple = gemma_proj(f"{st.prefix}ple.per_layer_model_projection", as_f16=st.is_onnx_gemma)
        if not st.is_onnx_gemma:
            st.emb_scale = math.sqrt(float(st.hidden_dim))
            ple = ple / st.emb_scale
            st.ple_norm_eps = st.ln_eps
        write_tensor("ple_proj_w", ple, np.float16)
        write_tensor("ple_proj_norm_w", ld.get(f"{st.prefix}ple.per_layer_projection_norm.weight"), np.float32)

    if profile.is_cuda:
        write_ple()
    if st.pos_mode == POS_MPNET:
        write_tensor("rel_pos_bias", ld.get(pick(f"{st.prefix}encoder.relative_attention_bias.weight")), np.float32)
        write_tensor("rel_bucket_lut", _compute_mpnet_rel_bucket_lut(32, 128), np.uint8)
    elif st.pos_mode == POS_ROPE:
        _pack_rope_inv_freq(st, ld, write_tensor, profile)
    if not profile.is_cuda:
        write_ple()


def _pack_emb_norm(
    st: Any, ld: TextEncWeightLoader, pick: Any, we: np.ndarray, pe: np.ndarray | None,
    te: np.ndarray | None, write_tensor: Any, cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray] | None:
    if not st.emb_norm:
        return None
    if st.model_type == "modernbert":
        write_tensor("emb_ln_w", ld.get(pick(f"{st.prefix}embeddings.norm.weight")), np.float32)
        if st.has_norm_bias:
            write_tensor("emb_ln_b", ld.get(pick(f"{st.prefix}embeddings.norm.bias")), np.float32)
        return None
    w_k = pick(f"{st.prefix}embeddings.LayerNorm.weight", f"{st.prefix}embeddings.LayerNorm.gamma", "emb_ln.weight")
    b_k = pick(f"{st.prefix}embeddings.LayerNorm.bias", f"{st.prefix}embeddings.LayerNorm.beta", "emb_ln.bias")
    emb_norm_weights = (ld.get(w_k), ld.get(b_k))
    centred: CentredInputs | None = None
    if st.emb_dim == st.hidden_dim:
        centred = centred_inputs(st.model_type, we, pe[st.pos_offset :] if pe is not None else None, te, emb_norm_weights, st.ln_eps, cfg)
    st.centred = centred
    write_tensor("emb_ln_w", emb_norm_weights[0], np.float32)
    write_tensor("emb_ln_b", emb_norm_weights[1] - (centred.shift if centred else 0.0), np.float32)
    return emb_norm_weights


def _load_word_emb(st: Any, ld: TextEncWeightLoader, pick: Any, profile: TextEncPackProfile) -> np.ndarray:
    if st.model_type == "modernbert":
        we = ld.get(pick(f"{st.prefix}embeddings.tok_embeddings.weight"), as_f16=True)
    elif st.model_type == "plamo" or st.is_gemma2:
        we = ld.get(pick(f"{st.prefix}embed_tokens.weight"), as_f16=True)
    else:
        we = ld.get(pick(f"{st.prefix}embeddings.word_embeddings.weight"), as_f16=not st.finer)
    if profile.is_cuda:
        st.vocab_size = int(we.shape[0])
    else:
        st.emb_dim = int(we.shape[1])
    return we


def _pack_embeddings(
    st: Any, ld: TextEncWeightLoader, pick: Any, pick_opt: Any, gemma_proj: Any,
    write_tensor: Any, cfg: dict[str, Any], profile: TextEncPackProfile,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray] | None]:
    we = _load_word_emb(st, ld, pick, profile)
    write_tensor("word_emb", _two_halves(we) if st.finer else we, np.float16)
    pe = te = None
    if st.has_pos_emb:
        if (pk := pick_opt(f"{st.prefix}embeddings.position_embeddings.weight")):
            pe = ld.get(pk, as_f16=True)
            st.max_pos = int(pe.shape[0])
            write_tensor("pos_emb", pe, np.float16)
        else:
            st.has_pos_emb = 0
    if st.has_tt_emb:
        if (tk := pick_opt(f"{st.prefix}embeddings.token_type_embeddings.weight")):
            te = ld.get(tk, as_f16=not st.finer)
            st.type_vocab_size = int(te.shape[0])
            write_tensor("tt_emb", _two_halves(te) if st.finer else te, np.float16)
        else:
            st.has_tt_emb = 0
    emb_norm_weights = _pack_emb_norm(st, ld, pick, we, pe, te, write_tensor, cfg)
    pack_emb_proj(st, ld, pick_opt, write_tensor)
    _pack_pos_and_ple(st, ld, pick, gemma_proj, write_tensor, profile)
    return we, emb_norm_weights


def _pack_deberta_relative(
    st: Any, i: int, ld: TextEncWeightLoader, attention: str, sub_cfg: dict[str, Any],
    qkv_w: list[np.ndarray], qkv_b: list[np.ndarray], layer: dict[str, np.ndarray], write_tensor: Any,
) -> None:
    if i == 0:
        st.relative, st.kinds, st.lut = pack_deberta_rel_table(
            ld, write_tensor, st.prefix, sub_cfg,
            rel_span=st.rel_span, rel_buckets=st.rel_buckets, rel_max=st.rel_max,
            max_pos=st.max_pos, hidden_dim=st.hidden_dim, ln_eps=st.ln_eps,
        )
    projected = project_deberta_rel_qk(
        ld, attention, sub_cfg, st.relative, st.kinds, qkv_w, qkv_b, st.num_heads, st.head_dim
    )
    write_tensor(f"l{i}.relative_qk", np.concatenate(projected, axis=1), np.float16)
    if st.probe is None:
        return
    scale = 1.0 / math.sqrt(st.head_dim * (1 + len(set(st.kinds))))
    mean, size = st.probe.layer(layer, qkv_w, qkv_b, projected, st.lut, scale, st.num_heads)
    qkv_b[1] = qkv_b[1] - mean
    write_tensor(f"l{i}.qkv_b", np.concatenate(qkv_b), np.float32)
    shift = (projected[0] * mean).reshape(len(st.relative), st.num_heads, st.head_dim).sum(-1)
    write_tensor(f"l{i}.relative_shift", shift * scale, np.float32)
    early = i < math.ceil(st.num_layers * 5 / 12)
    st.two_inputs.append(3 if early else int(size > st.probe.LARGE_MEAN))
    if early:
        tables = np.concatenate(projected, axis=1).astype(np.float32)
        write_tensor(f"l{i}.relative_rest", tables - tables.astype(np.float16), np.float16)


def _pack_esm_deberta_sublayers(
    lp: str, i: int, is_esm: bool, ld: TextEncWeightLoader, pick: Any, write_tensor: Any
) -> dict[str, np.ndarray]:
    layer: dict[str, np.ndarray] = {}
    ln1 = "attention.LayerNorm" if is_esm else "attention.output.LayerNorm"
    ln2 = "LayerNorm" if is_esm else "output.LayerNorm"
    for dst, src in (("o", "attention.output.dense"), ("fc1", "intermediate.dense"), ("fc2", "output.dense"), ("ln1", ln1), ("ln2", ln2)):
        key, is_norm = f"{lp}.{src}", dst.startswith("ln")
        wk = pick(key + ".weight", key + ".gamma") if is_norm else key + ".weight"
        bk = pick(key + ".bias", key + ".beta") if is_norm else key + ".bias"
        layer[f"{dst}_w"], layer[f"{dst}_b"] = ld.get(wk), ld.get(bk)
        write_tensor(f"l{i}.{dst}_w", layer[f"{dst}_w"], np.float32 if is_norm else np.float16)
        write_tensor(f"l{i}.{dst}_b", layer[f"{dst}_b"], np.float32)
    return layer


def _pack_layer_esm_deberta(
    st: Any, i: int, ld: TextEncWeightLoader, pick: Any, write_tensor: Any, sub_cfg: dict[str, Any]
) -> None:
    lp, is_esm = f"{st.prefix}encoder.layer.{i}", st.model_type == "esm"
    attention = f"{lp}.attention.self"
    names = ("query", "key", "value") if is_esm else ("query_proj", "key_proj", "value_proj")
    qkv_w = [ld.get(f"{attention}.{key}.weight") for key in names]
    qkv_b = [ld.get(f"{attention}.{key}.bias") for key in names]
    write_tensor(f"l{i}.qkv_w", np.concatenate(qkv_w), np.float16)
    if st.probe is None:
        write_tensor(f"l{i}.qkv_b", np.concatenate(qkv_b), np.float32)
    layer = _pack_esm_deberta_sublayers(lp, i, is_esm, ld, pick, write_tensor)
    if not is_esm:
        _pack_deberta_relative(st, i, ld, attention, sub_cfg, qkv_w, qkv_b, layer, write_tensor)


def _pack_layer_gemma2(
    st: Any, i: int, ld: TextEncWeightLoader, gemma_proj: Any, write_tensor: Any, profile: TextEncPackProfile
) -> None:
    lp = f"{st.prefix}layers.{i}"
    if profile.is_cuda:
        dh_l = st.global_head_dim if st.layer_is_global[i] else st.head_dim
        hkv_l = st.global_n_kv_heads if st.layer_is_global[i] else st.n_kv_heads
    else:
        dh_l, hkv_l = st.layer_head_dim[i], st.layer_kv_heads[i]
    if st.is_onnx_gemma:
        qkv = gemma_proj(f"{lp}.attn.qkv_proj")
        qn_all = ld.get(f"{lp}.attn.qkv_norm.weight").reshape(-1)
        q_dim_l = st.num_heads * dh_l
        q_norm, k_norm = qn_all[:q_dim_l], qn_all[q_dim_l : q_dim_l + hkv_l * dh_l]
        proj = gemma_proj(f"{lp}.attn.o_proj")
        up_gate = _swap_halves(gemma_proj(f"{lp}.mlp.gate_up_proj"), st.mlp_dim)
        ple_block = f"{lp}.ple"
    else:
        attn = f"{lp}.self_attn"
        qkv = np.concatenate([gemma_proj(f"{attn}.{k}_proj") for k in ("q", "k", "v")])
        q_norm = np.tile(ld.get(f"{attn}.q_norm.weight"), st.num_heads)
        k_norm = np.tile(ld.get(f"{attn}.k_norm.weight"), hkv_l)
        proj = gemma_proj(f"{attn}.o_proj")
        up_gate = np.concatenate([gemma_proj(f"{lp}.mlp.{k}_proj") for k in ("up", "gate")])
        ple_block = f"{lp}.ple_block"
    if profile.is_cuda:
        write_tensor(f"l{i}.qkv_w", qkv, np.float16)
        write_tensor(f"l{i}.o_w", proj, np.float16)
        write_tensor(f"l{i}.fc1_w", up_gate, np.float16)
        write_tensor(f"l{i}.fc2_w", gemma_proj(f"{lp}.mlp.down_proj"), np.float16)
        write_tensor(f"l{i}.ple_gate_w", gemma_proj(f"{ple_block}.per_layer_input_gate"), np.float16)
        write_tensor(f"l{i}.ple_out_w", gemma_proj(f"{ple_block}.per_layer_projection"), np.float16)
        write_tensor(f"l{i}.q_norm_w", q_norm, np.float32)
        write_tensor(f"l{i}.k_norm_w", k_norm, np.float32)
        write_tensor(f"l{i}.ln1_w", ld.get(f"{lp}.input_layernorm.weight"), np.float32)
        write_tensor(f"l{i}.ln2_w", ld.get(f"{lp}.pre_feedforward_layernorm.weight"), np.float32)
        write_tensor(f"l{i}.post_attn_norm_w", ld.get(f"{lp}.post_attention_layernorm.weight"), np.float32)
        write_tensor(f"l{i}.post_ffn_norm_w", ld.get(f"{lp}.post_feedforward_layernorm.weight"), np.float32)
        write_tensor(f"l{i}.ple_norm_w", ld.get(f"{ple_block}.post_per_layer_input_norm.weight"), np.float32)
    else:
        write_tensor(f"l{i}.ln1_w", ld.get(f"{lp}.input_layernorm.weight"), np.float32)
        write_tensor(f"l{i}.qkv_w", qkv, np.float16)
        write_tensor(f"l{i}.q_norm_w", q_norm, np.float32)
        write_tensor(f"l{i}.k_norm_w", k_norm, np.float32)
        write_tensor(f"l{i}.o_w", proj, np.float16)
        write_tensor(f"l{i}.post_attn_norm_w", ld.get(f"{lp}.post_attention_layernorm.weight"), np.float32)
        write_tensor(f"l{i}.ln2_w", ld.get(f"{lp}.pre_feedforward_layernorm.weight"), np.float32)
        write_tensor(f"l{i}.fc1_w", up_gate, np.float16)
        write_tensor(f"l{i}.fc2_w", gemma_proj(f"{lp}.mlp.down_proj"), np.float16)
        write_tensor(f"l{i}.post_ffn_norm_w", ld.get(f"{lp}.post_feedforward_layernorm.weight"), np.float32)
        write_tensor(f"l{i}.ple_gate_w", gemma_proj(f"{ple_block}.per_layer_input_gate"), np.float16)
        write_tensor(f"l{i}.ple_out_w", gemma_proj(f"{ple_block}.per_layer_projection"), np.float16)
        write_tensor(f"l{i}.ple_norm_w", ld.get(f"{ple_block}.post_per_layer_input_norm.weight"), np.float32)
    sc_key = f"{lp}.layer_scalar"
    st.layer_scalars.append(float(ld.get(sc_key).flat[0]) if ld.has(sc_key) else 1.0)


def _pack_layer_gte(st: Any, i: int, ld: TextEncWeightLoader, write_tensor: Any, profile: TextEncPackProfile) -> None:
    lp = f"{st.prefix}encoder.layer.{i}"
    use_finer = profile.is_cuda and i < st.finer
    if profile.is_cuda:
        st.two_inputs.append(7 if use_finer else 0)

    def write_w(name: str, src: str, gated: bool = False) -> None:
        w = ld.get(src, as_f16=not use_finer)
        write_tensor(name, _with_rests(w, gated) if use_finer else w, np.uint8 if use_finer else np.float16)

    write_w(f"l{i}.qkv_w", f"{lp}.attention.qkv_proj.weight")
    write_tensor(f"l{i}.qkv_b", ld.get(f"{lp}.attention.qkv_proj.bias"), np.float32)
    write_w(f"l{i}.o_w", f"{lp}.attention.o_proj.weight")
    write_tensor(f"l{i}.o_b", ld.get(f"{lp}.attention.o_proj.bias"), np.float32)
    write_tensor(f"l{i}.ln1_w", ld.get(f"{lp}.attn_ln.weight"), np.float32)
    write_tensor(f"l{i}.ln1_b", ld.get(f"{lp}.attn_ln.bias"), np.float32)
    write_w(f"l{i}.fc1_w", f"{lp}.mlp.up_gate_proj.weight", gated=True)
    write_w(f"l{i}.fc2_w", f"{lp}.mlp.down_proj.weight")
    write_tensor(f"l{i}.fc2_b", ld.get(f"{lp}.mlp.down_proj.bias"), np.float32)
    write_tensor(f"l{i}.ln2_w", ld.get(f"{lp}.mlp_ln.weight"), np.float32)
    write_tensor(f"l{i}.ln2_b", ld.get(f"{lp}.mlp_ln.bias"), np.float32)


def _pack_layer(
    st: Any, i: int, ld: TextEncWeightLoader, pick: Any, gemma_proj: Any, write_tensor: Any,
    offsets: dict[str, int], all_keys: set[str], sub_cfg: dict[str, Any], profile: TextEncPackProfile,
) -> None:
    mt = st.model_type
    if mt in ("esm", "deberta-v2", "deberta-v3"):
        _pack_layer_esm_deberta(st, i, ld, pick, write_tensor, sub_cfg)
    elif mt == "modernbert":
        pack_layer_modernbert(
            ld, write_tensor, st.prefix, i, st.mlp_dim,
            layer0_skip_attn_norm=st.layer0_skip_attn_norm, has_norm_bias=st.has_norm_bias,
            has_qkv_bias=st.has_qkv_bias, has_o_bias=st.has_o_bias,
            has_fc1_bias=st.has_fc1_bias, has_fc2_bias=st.has_fc2_bias,
        )
    elif mt == "plamo":
        pack_layer_plamo(ld, write_tensor, st.prefix, i, st.mlp_dim, all_keys)
    elif st.is_gemma2:
        _pack_layer_gemma2(st, i, ld, gemma_proj, write_tensor, profile)
    elif mt == "nomic_bert":
        pack_layer_nomic(ld, write_tensor, st.prefix, i, has_qkv_bias=st.has_qkv_bias, has_o_bias=st.has_o_bias, has_fc2_bias=st.has_fc2_bias)
    elif mt in ("gte", "new"):
        _pack_layer_gte(st, i, ld, write_tensor, profile)
    elif mt == "albert":
        pack_layer_albert(ld, write_tensor, offsets, st.prefix, i, sub_cfg)
    else:
        write_layer(ld, pick, write_tensor, (mt, st.prefix, i, st.num_layers), st.num_heads, st.centred)


def _pack_final_norm(st: Any, ld: TextEncWeightLoader, pick: Any, write_tensor: Any, all_keys: set[str]) -> None:
    if not st.has_final_norm:
        return
    if st.model_type == "esm":
        key = f"{st.prefix}encoder.emb_layer_norm_after"
        write_tensor("final_norm.w", ld.get(key + ".weight"), np.float32)
        write_tensor("final_norm.b", ld.get(key + ".bias"), np.float32)
    elif st.model_type == "modernbert":
        write_tensor("final_norm.w", ld.get(pick(f"{st.prefix}final_norm.weight")), np.float32)
        if f"{st.prefix}final_norm.bias" in all_keys:
            write_tensor("final_norm.b", ld.get(f"{st.prefix}final_norm.bias"), np.float32)
    else:
        write_tensor("final_norm.w", ld.get(pick(f"{st.prefix}norm.weight", "norm.weight")), np.float32)


def _pack_cls_head(st: Any, ld: TextEncWeightLoader, pick: Any, write_tensor: Any, all_keys: set[str]) -> None:
    if st.head_mode == HEAD_MODERNBERT_CLS:
        write_tensor("cls_head.dense_w", ld.get(pick("head.dense.weight")), np.float32)
        st.has_cls_dense_bias = int("head.dense.bias" in all_keys)
        if st.has_cls_dense_bias:
            write_tensor("cls_head.dense_b", ld.get("head.dense.bias"), np.float32)
        write_tensor("cls_head.norm_w", ld.get(pick("head.norm.weight")), np.float32)
        if "head.norm.bias" in all_keys:
            write_tensor("cls_head.norm_b", ld.get("head.norm.bias"), np.float32)
        ow = ld.get(pick("classifier.weight"))
        st.num_labels = int(ow.shape[0])
        write_tensor("cls_head.out_w", ow, np.float32)
        write_tensor("cls_head.out_b", ld.get(pick("classifier.bias")), np.float32)
    elif st.head_mode in (HEAD_LINEAR, HEAD_DEBERTA_CLS):
        if st.head_mode == HEAD_DEBERTA_CLS:
            dw_k = pick("pre_classifier.weight", "classifier.dense.weight", "pooler.dense.weight")
            write_tensor("cls_dense_w", ld.get(dw_k), np.float32)
            write_tensor("cls_dense_b", ld.get(dw_k.replace(".weight", ".bias")), np.float32)
        ow_k = pick("classifier.out_proj.weight", "classifier.weight")
        ow = ld.get(ow_k)
        st.num_labels = int(ow.shape[0])
        write_tensor("cls_out_w", ow, np.float32)
        write_tensor("cls_out_b", ld.get(ow_k.replace(".weight", ".bias")), np.float32)
    else:
        dense, out = _rerank_head_keys(all_keys, st.prefix)
        write_tensor("cls_dense_w", ld.get(f"{dense}.weight"), np.float32)
        write_tensor("cls_dense_b", ld.get(f"{dense}.bias"), np.float32)
        ow = ld.get(f"{out}.weight")
        st.num_labels = int(ow.shape[0])
        write_tensor("cls_out_w", ow, np.float32)
        write_tensor("cls_out_b", ld.get(f"{out}.bias"), np.float32)


def _pack_final_and_head(
    st: Any, ld: TextEncWeightLoader, pick: Any, pick_opt: Any, gemma_proj: Any, write_tensor: Any, all_keys: set[str]
) -> None:
    del pick_opt
    _pack_final_norm(st, ld, pick, write_tensor, all_keys)
    if st.head_mode == HEAD_DENSE_PROJ:
        d1 = gemma_proj(f"{st.prefix}embedding_projection", as_f16=False)
        st.dense1_dim = st.output_dim = int(d1.shape[0])
        write_tensor("dense1_w", d1, np.float32)
    if st.pool_mode in (HEAD_RERANK, HEAD_TOKEN):
        _pack_cls_head(st, ld, pick, write_tensor, all_keys)


def _deberta_pretraining_key(key: str, prefix: str, has_pos_emb: int) -> bool:
    return (
        key.startswith(("lm_predictions.", "mask_predictions."))
        or key in (f"{prefix}embeddings.word_embeddings._weight", f"{prefix}embeddings.position_embeddings._weight")
        or (not has_pos_emb and key == f"{prefix}embeddings.position_embeddings.weight")
    )


def _verify_weights(
    ld: TextEncWeightLoader, model_type: str, *, base_encoder: bool, prefix: str, has_pos_emb: int
) -> None:
    if ld._mode == "onnx":
        return
    ignored_exact = _BASE_ENCODER_OPTIONAL if base_encoder else frozenset()
    is_deberta = model_type in ("deberta-v2", "deberta-v3")
    extra = sorted(
        k
        for k in (set(ld.keys()) - ld.consumed - ignored_exact)
        if not k.startswith(_IGNORED_PREFIXES)
        and not k.endswith(_IGNORED_SUFFIXES)
        and not (is_deberta and _deberta_pretraining_key(k, prefix, has_pos_emb))
        and not (model_type == "esm" and k.removeprefix("esm.").startswith(_ESM_UNUSED))
    )
    if extra:
        raise ValueError(f"Unsupported extra weights in {model_type} checkpoint: {extra[:4]}")


def _version_suffix(
    model_dir: pathlib.Path, cfg: dict[str, Any], model_class: str | None,
    pooling: tuple[int, int] | None, profile: TextEncPackProfile,
) -> tuple[str, bool, pathlib.Path, bool, bool, pathlib.Path]:
    suffix = ""
    if profile.is_cuda and model_class and cfg.get("architectures") in (None, [], ["AutoModel"]):
        cfg["architectures"] = [model_class]
        suffix += f"-as-{model_class}"
    if cfg.get("model_type") in ("esm", "deberta-v2", "deberta-v3") or any(
        "TokenClassification" in a for a in (cfg.get("architectures") or ())
    ):
        suffix += "-v02-r1.1"
    if profile.is_cuda and splits_deberta_inputs(cfg):
        suffix += "-two-halves"
    if profile.is_cuda and _splits_gte_inputs(cfg):
        suffix += "-finer-weight-tiles"
    tok_src = model_dir / "tokenizer.json"
    deberta_spm = cfg.get("model_type") in ("deberta-v2", "deberta-v3") and (model_dir / "spm.model").is_file()
    esm_vocab = cfg.get("model_type") == "esm" and (model_dir / "vocab.txt").is_file()
    spm_src = model_dir / "tokenizer.model"
    has_tok = tok_src.is_file() or deberta_spm or esm_vocab or (not profile.is_cuda and spm_src.is_file())
    if deberta_spm and not tok_src.is_file():
        suffix += "-spm-proto"
    if esm_vocab and not tok_src.is_file():
        suffix += "-unknown-runs"
    if pooling is not None:
        suffix += "-pooling-{}-{}".format(*pooling)
    return suffix, has_tok, tok_src, deberta_spm, esm_vocab, spm_src


def _write_tokenizer(
    model_dir: pathlib.Path, out_tok: pathlib.Path, tok_src: pathlib.Path,
    deberta_spm: bool, esm_vocab: bool, spm_src: pathlib.Path,
    profile: TextEncPackProfile, atomic_write_text: Callable[[pathlib.Path, str], None],
) -> None:
    if tok_src.is_file():
        atomic_write_text(out_tok, tok_src.read_text(encoding="utf-8"))
    elif deberta_spm:
        atomic_write_text(out_tok, _deberta_spm_to_tokenizer_json(model_dir))
    elif not profile.is_cuda and spm_src.is_file():
        tok_cfg_p = model_dir / "tokenizer_config.json"
        tok_cfg = json.loads(tok_cfg_p.read_text(encoding="utf-8")) if tok_cfg_p.is_file() else {}
        atomic_write_text(out_tok, _spm_bpe_to_tokenizer_json(spm_src, tok_cfg))
    elif esm_vocab:
        atomic_write_text(out_tok, esm_tokenizer((model_dir / "vocab.txt").read_text(encoding="utf-8")))


def _resolve_model_type(cfg_root: dict[str, Any], profile: TextEncPackProfile) -> tuple[str, bool, dict[str, Any], list[str]]:
    model_type = str(cfg_root.get("model_type", "")).lower()
    archs = [str(a) for a in (cfg_root.get("architectures") or ())]
    if profile.is_cuda:
        if model_type == "camembert":
            model_type = "roberta"
        if not model_type and archs and all(re.match(r"Bert(For|Model)", a) for a in archs):
            model_type = "bert"
    is_gemma2 = model_type in ("embedding_gemma2", "embedding_gemma2_text")
    if is_gemma2:
        model_type = "embedding_gemma2"
    sub_cfg: dict[str, Any] = cfg_root.get("text_config", cfg_root) if is_gemma2 else cfg_root
    return model_type, is_gemma2, sub_cfg, archs


def _build_manifest_config(st: Any, profile: TextEncPackProfile) -> dict[str, Any]:
    cfg_out = build_base_cfg_out(st, max_rope_seq=profile.max_rope_seq)
    if profile.write_centred_flag and getattr(st, "centred", None):
        cfg_out["centred"] = 1
    if st.rope_theta_local > 0.0:
        cfg_out["rope_theta_local"] = st.rope_theta_local
    has_local = st.local_attn_window > 0 if profile.is_cuda else (0 in st.layer_is_global)
    if has_local:
        cfg_out["layer_is_global"] = st.layer_is_global
    if not profile.is_cuda and len(set(st.layer_head_dim)) > 1:
        cfg_out["layer_head_dim"] = st.layer_head_dim
    if not profile.is_cuda and len(set(st.layer_kv_heads)) > 1:
        cfg_out["layer_kv_heads"] = st.layer_kv_heads
    if st.has_layer_scalar and st.layer_scalars:
        cfg_out["layer_scalars"] = st.layer_scalars
    if profile.is_cuda and any(st.two_inputs):
        cfg_out["two_inputs"] = st.two_inputs
    return cfg_out


def _write_manifest(
    out_tfw: pathlib.Path, out_json: pathlib.Path, out_tok: pathlib.Path,
    model_id_or_dir: str | pathlib.Path, model_type: str, sig: str, has_tok: bool,
    st: Any, tw: TextEncTensorWriter, profile: TextEncPackProfile,
    atomic_write_text: Callable[[pathlib.Path, str], None],
) -> None:
    if st.pool_mode in (HEAD_RERANK, HEAD_TOKEN):
        st.output_dim = st.num_labels
    if st.rel_span:
        st.attn_scale = 1.0 / math.sqrt(st.head_dim * (1 + len(set(st.kinds))))
    manifest: dict[str, Any] = {
        "source_signature": sig, "format": "tfw_text_enc_v1", "model_id": str(model_id_or_dir),
        "model_type": model_type, "tokenizer_path": str(out_tok) if has_tok else "",
        "total_bytes": tw.cursor, "config": _build_manifest_config(st, profile), "tensors": tw.offsets,
    }
    if tw.relative_tensor_bytes:
        manifest["relative_tensor_bytes"] = tw.relative_tensor_bytes
    atomic_write_text(out_json, json.dumps(manifest, indent=2))
    print(f"Packed {model_id_or_dir} ({model_type}) -> {out_tfw} ({tw.cursor / 1e6:.2f} MB, {len(tw.offsets)} tensors)", file=sys.stderr)


def pack_text_enc_weights_for_backend(
    model_id_or_dir: str | pathlib.Path,
    out_tfw_path: str | pathlib.Path,
    *,
    profile: TextEncPackProfile,
    loader_cls: type[TextEncWeightLoader],
    cached_snapshot_fn: Callable[..., pathlib.Path | None],
    source_signature_fn: Callable[..., str],
    cache_is_fresh_fn: Callable[..., bool],
    atomic_tfw_output_fn: Callable[[pathlib.Path], Any],
    atomic_write_text_fn: Callable[[pathlib.Path, str], None],
    force: bool = False,
    model_class: str | None = None,
    pack_version: str | None = None,
) -> pathlib.Path:
    out_tfw = pathlib.Path(out_tfw_path)
    out_json, out_tok = pathlib.Path(f"{out_tfw}.json"), pathlib.Path(f"{out_tfw}.tokenizer.json")
    model_dir = resolve_text_enc_model_dir(model_id_or_dir, cached_snapshot_fn=cached_snapshot_fn)
    cfg_root = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    pooling = checked_pooling(model_dir, cfg_root)
    suffix, has_tok, tok_src, deberta_spm, esm_vocab, spm_src = _version_suffix(
        model_dir, cfg_root, model_class, pooling, profile
    )
    active_version = profile.pack_version if pack_version is None else pack_version
    sig = source_signature_fn(*text_enc_source_files(model_dir), version=active_version + suffix)
    fresh = (out_tfw, out_tok) if has_tok else (out_tfw,)
    if not force and cache_is_fresh_fn(out_json, sig, *fresh):
        return out_tfw
    out_tfw.parent.mkdir(parents=True, exist_ok=True)
    _write_tokenizer(model_dir, out_tok, tok_src, deberta_spm, esm_vocab, spm_src, profile, atomic_write_text_fn)

    model_type, is_gemma2, sub_cfg, archs = _resolve_model_type(cfg_root, profile)
    st = init_text_enc_state(
        model_type, sub_cfg, cfg_root, archs, pooling,
        default_has_cls_dense_bias=profile.default_has_cls_dense_bias,
        is_gemma2=is_gemma2,
        init_gemma2_head=profile.init_gemma2_head,
        init_modernbert_cls_head=profile.init_modernbert_cls_head,
    )
    _resolve_arch(model_type, is_gemma2, cfg_root, sub_cfg, st, profile)
    tensor_alignment = 256 if st.rel_span or model_type == "esm" or st.is_token_classifier else 64

    with loader_cls(model_dir) as ld, atomic_tfw_output_fn(out_tfw) as fout:
        all_keys = set(ld.keys())
        tw = TextEncTensorWriter(all_keys, model_id_or_dir, fout, tensor_alignment)
        st.prefix = _detect_prefix(model_type, is_gemma2, all_keys, ld, st, profile)
        if profile.is_cuda and _splits_gte_inputs(cfg_root):
            inv_freq = _rope_inv_freq(st.head_dim, st.rope_theta, st.rope_factor)
            st.finer = _finer_gte_layers(ld, st.prefix, st.num_layers, st.num_heads, st.ln_eps, inv_freq)
        st.is_onnx_gemma = is_gemma2 and (
            ld.has(f"{st.prefix}ple.per_layer_model_projection.MatMul.weight")
            if profile.is_cuda
            else ld._mode == "onnx"
        )
        if not profile.is_cuda and st.is_onnx_gemma:
            st.emb_scale = 1.0

        def gemma_proj(base: str, as_f16: bool = True) -> np.ndarray:
            return ld.get(base + ".MatMul.weight", as_f16=as_f16).T if st.is_onnx_gemma else ld.get(base + ".weight", as_f16=as_f16)

        we, emb_norm_weights = _pack_embeddings(st, ld, tw.pick, tw.pick_opt, gemma_proj, tw.write_tensor, cfg_root, profile)
        if profile.is_cuda and splits_deberta_inputs(cfg_root):
            st.probe = _DebertaProbe(we, emb_norm_weights, st.ln_eps, str(cfg_root.get("hidden_act", "gelu")))
        for i in range(st.num_layers):
            _pack_layer(st, i, ld, tw.pick, gemma_proj, tw.write_tensor, tw.offsets, all_keys, sub_cfg, profile)
        _pack_final_and_head(st, ld, tw.pick, tw.pick_opt, gemma_proj, tw.write_tensor, all_keys)
        _verify_weights(ld, model_type, base_encoder=st.pool_mode not in (HEAD_RERANK, HEAD_TOKEN), prefix=st.prefix, has_pos_emb=st.has_pos_emb)
        tw.pad_to_page()

    _write_manifest(out_tfw, out_json, out_tok, model_id_or_dir, model_type, sig, has_tok, st, tw, profile, atomic_write_text_fn)
    return out_tfw
