# SPDX-License-Identifier: MIT
"""Shared time-series forecaster packer helpers for CUDA and Metal ``ts_forecaster.py``."""

from __future__ import annotations

import functools
import json
import math
import mmap
import pathlib
import struct
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from numpy.typing import NDArray  # type: ignore[import-not-found]

_ST_DTYPES: dict[str, tuple[np.dtype[Any], int]] = {
    "F64": (np.dtype("<f8"), 8),
    "F32": (np.dtype("<f4"), 4),
    "F16": (np.dtype("<f2"), 2),
    "BF16": (np.dtype("<u2"), 2),
    "I64": (np.dtype("<i8"), 8),
    "I32": (np.dtype("<i4"), 4),
    "I16": (np.dtype("<i2"), 2),
    "I8": (np.dtype("i1"), 1),
    "U8": (np.dtype("u1"), 1),
    "BOOL": (np.dtype("?"), 1),
}


class _MmapSafetensorsFile:
    """Zero-dependency mmap reader for a single ``.safetensors`` shard."""

    def __init__(self, path: pathlib.Path) -> None:
        self.path = path
        self._fp = path.open("rb")
        self._size = path.stat().st_size
        if self._size < 8:
            self._fp.close()
            raise ValueError(f"File too short to be safetensors: {path}")
        self._mm: mmap.mmap | None = mmap.mmap(
            self._fp.fileno(), 0, access=mmap.ACCESS_READ
        )
        (header_len,) = struct.unpack("<Q", self._mm[:8])
        if header_len == 0 or header_len > 100 * 1024 * 1024 or 8 + header_len > self._size:
            self.close()
            raise ValueError(f"Invalid safetensors header length {header_len}: {path}")
        raw = json.loads(self._mm[8 : 8 + header_len].decode("utf-8"))
        if not isinstance(raw, dict):
            self.close()
            raise ValueError(f"Safetensors header is not a JSON object: {path}")
        self._data_offset = 8 + header_len
        self._entries: dict[str, dict[str, Any]] = {
            str(k): entry
            for k, entry in raw.items()
            if k != "__metadata__" and isinstance(entry, dict)
        }
        self.entries = self._entries

    def __enter__(self) -> _MmapSafetensorsFile:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying memory map and file descriptor."""
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if not self._fp.closed:
            self._fp.close()

    def keys(self) -> list[str]:
        """Return all tensor names stored in this shard."""
        return list(self._entries.keys())

    def get_float32(self, key: str) -> NDArray[np.float32]:
        """Read tensor ``key`` and materialize it as a contiguous ``float32`` array."""
        if key not in self._entries:
            raise KeyError(f"Missing tensor {key!r} in {self.path}")
        if self._mm is None:
            raise RuntimeError(f"Safetensors file already closed: {self.path}")
        entry = self._entries[key]
        dtype_tag = str(entry["dtype"])
        if dtype_tag not in _ST_DTYPES:
            raise ValueError(f"Unsupported safetensors dtype {dtype_tag!r} for {key}")
        np_dtype, itemsize = _ST_DTYPES[dtype_tag]
        shape = tuple(int(dim) for dim in entry["shape"])
        start_rel, end_rel = (
            int(entry["data_offsets"][0]),
            int(entry["data_offsets"][1]),
        )
        start = self._data_offset + start_rel
        end = self._data_offset + end_rel
        expected_bytes = math.prod(shape) * itemsize if shape else itemsize
        if start_rel < 0 or end_rel < start_rel or end > self._size:
            raise ValueError(
                f"Out-of-bounds safetensors slice for {key} in {self.path}"
            )
        if (end_rel - start_rel) != expected_bytes:
            raise ValueError(
                f"Byte size mismatch for {key}: got {end_rel - start_rel}, expected {expected_bytes}"
            )
        view = np.frombuffer(
            self._mm, dtype=np_dtype, count=expected_bytes // itemsize, offset=start
        )
        arr = view.reshape(shape)
        if dtype_tag == "BF16":
            f32 = (np.array(arr, copy=True).astype(np.uint32) << 16).view(np.float32)
            return np.ascontiguousarray(f32, dtype=np.float32)
        return np.array(arr, dtype=np.float32, copy=True)

    get_f32 = get_float32


class SafetensorsLoader:
    """Multi-shard safetensors loader using stdlib ``mmap`` + ``numpy`` only."""

    def __init__(self, model_dir: pathlib.Path) -> None:
        idx = model_dir / "model.safetensors.index.json"
        self._key_to_file: dict[str, pathlib.Path] = {}
        self._open_files: dict[pathlib.Path, _MmapSafetensorsFile] = {}
        if idx.is_file():
            weight_map = json.loads(idx.read_text(encoding="utf-8")).get("weight_map")
            if not isinstance(weight_map, dict):
                raise ValueError(f"Malformed safetensors index: {idx}")
            for key, filename in weight_map.items():
                self._key_to_file[str(key)] = model_dir / str(filename)
        else:
            sf = model_dir / "model.safetensors"
            if not sf.is_file():
                cands = sorted(model_dir.glob("*.safetensors"))
                if not cands:
                    raise FileNotFoundError(
                        f"No .safetensors files found in {model_dir}"
                    )
                sf = cands[0]
            shard = _MmapSafetensorsFile(sf)
            self._open_files[sf] = shard
            for key in shard.keys():
                self._key_to_file[key] = sf

    def __enter__(self) -> SafetensorsLoader:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Close all open safetensors shard handles."""
        for shard in self._open_files.values():
            shard.close()
        self._open_files.clear()

    def has(self, key: str) -> bool:
        """Return whether tensor ``key`` exists in the checkpoint."""
        return key in self._key_to_file

    def get(self, key: str) -> NDArray[np.float32]:
        """Load tensor ``key`` as contiguous ``float32``."""
        if key not in self._key_to_file:
            raise KeyError(f"Missing tensor {key!r} in safetensors checkpoint")
        path = self._key_to_file[key]
        shard = self._open_files.get(path)
        if shard is None:
            shard = _MmapSafetensorsFile(path)
            self._open_files[path] = shard
        return shard.get_float32(key)


def _source_files(model_dir: pathlib.Path) -> list[pathlib.Path]:
    patterns = ("config.json", "*.safetensors", "*.safetensors.index.json")
    return sorted({p for pat in patterns for p in model_dir.glob(pat) if p.is_file()})


def compute_t5_rel_pos_lut(
    num_buckets: int = 32,
    max_distance: int = 128,
    *,
    bucket_multiple: int = 4,
) -> NDArray[np.uint8]:
    """Compute exact T5 bidirectional relative-position bucket LUT."""
    if num_buckets <= 0 or (num_buckets % bucket_multiple) != 0:
        raise ValueError(
            f"num_buckets must be a positive multiple of {bucket_multiple}, got {num_buckets}"
        )
    if max_distance <= 0:
        raise ValueError(f"max_distance must be positive, got {max_distance}")
    rel = np.arange(-max_distance, max_distance + 1, dtype=np.int64)
    half = num_buckets // 2
    buckets = np.where(rel > 0, half, 0).astype(np.int64)
    abs_rel = np.abs(rel)
    max_exact = half // 2
    is_small = abs_rel < max_exact
    safe_rel = np.maximum(abs_rel, 1).astype(np.float64)
    denom = math.log(float(max_distance) / float(max_exact))
    log_bucket = max_exact + np.floor(
        np.log(safe_rel / float(max_exact)) / denom * float(half - max_exact)
    ).astype(np.int64)
    log_bucket = np.minimum(log_bucket, half - 1)
    buckets = buckets + np.where(is_small, abs_rel, log_bucket)
    return np.ascontiguousarray(buckets, dtype=np.uint8)


def fold_batchnorm1d_affine(
    bn_weight: NDArray[np.floating[Any]] | None,
    bn_bias: NDArray[np.floating[Any]] | None,
    running_mean: NDArray[np.floating[Any]],
    running_var: NDArray[np.floating[Any]],
    eps: float = 1e-5,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Fold eval-mode ``BatchNorm1d`` into static FP32 ``(scale, shift)`` in FP64."""
    mean64 = np.asarray(running_mean, dtype=np.float64)
    var64 = np.asarray(running_var, dtype=np.float64)
    w64 = (
        np.ones_like(mean64, dtype=np.float64)
        if bn_weight is None
        else np.asarray(bn_weight, dtype=np.float64)
    )
    b64 = (
        np.zeros_like(mean64, dtype=np.float64)
        if bn_bias is None
        else np.asarray(bn_bias, dtype=np.float64)
    )
    scale64 = w64 / np.sqrt(var64 + float(eps))
    shift64 = b64 - scale64 * mean64
    return (
        np.ascontiguousarray(scale64, dtype=np.float32),
        np.ascontiguousarray(shift64, dtype=np.float32),
    )


def _pack_chronos_resblock(
    loader: SafetensorsLoader, put: Any, src_prefix: str, dst_prefix: str
) -> None:
    put(f"{dst_prefix}_hid_w", loader.get(f"{src_prefix}.hidden_layer.weight"), np.float16)
    put(f"{dst_prefix}_hid_b", loader.get(f"{src_prefix}.hidden_layer.bias"), np.float32)
    put(f"{dst_prefix}_out_w", loader.get(f"{src_prefix}.output_layer.weight"), np.float16)
    put(f"{dst_prefix}_res_w", loader.get(f"{src_prefix}.residual_layer.weight"), np.float16)
    comb_b = loader.get(f"{src_prefix}.output_layer.bias").astype(np.float64) + loader.get(
        f"{src_prefix}.residual_layer.bias"
    ).astype(np.float64)
    put(f"{dst_prefix}_comb_b", comb_b, np.float32)


def _write_aligned_tensor(
    writer: Any, tensor_align: int, name: str, arr: NDArray[Any], dtype: Any
) -> None:
    writer.write_tensor(name, np.ascontiguousarray(arr, dtype=dtype), alignment=tensor_align)


def _validate_chronos_bolt_alignment(
    d_model: int,
    d_ff: int,
    in_dim: int,
    out_dim: int,
    patch_size: int,
    strict_cuda_checks: bool,
) -> None:
    if strict_cuda_checks:
        if in_dim % 8 != 0 or out_dim % 8 != 0 or d_model % 8 != 0 or d_ff % 8 != 0:
            raise ValueError(
                f"Chronos-Bolt dimensions must be multiples of 8: in={in_dim}, out={out_dim}, D={d_model}, FFN={d_ff}"
            )
    elif d_model % 4 != 0 or d_ff % 4 != 0 or in_dim % 4 != 0:
        raise ValueError(
            f"Unsupported Chronos-Bolt alignment: d_model={d_model}, d_ff={d_ff}, patch_size={patch_size}"
        )


def _parse_chronos_bolt_config(
    raw_cfg: dict[str, Any], strict_cuda_checks: bool
) -> tuple[dict[str, Any], int, int]:
    cc = raw_cfg.get("chronos_config")
    if not isinstance(cc, dict):
        raise ValueError("Chronos-Bolt config.json missing 'chronos_config'")
    d_model = int(raw_cfg["d_model"])
    d_kv = int(raw_cfg["d_kv"])
    d_ff = int(raw_cfg["d_ff"])
    num_heads = int(raw_cfg["num_heads"])
    num_layers = int(raw_cfg["num_layers"])
    num_decoder_layers = int(raw_cfg.get("num_decoder_layers", num_layers))
    act_fn = str(raw_cfg.get("dense_act_fn", "relu"))
    if (act_fn if strict_cuda_checks else act_fn.lower()) != "relu":
        raise ValueError(f"Unsupported Chronos-Bolt activation: {act_fn!r}")
    if bool(raw_cfg.get("is_gated_act", False)):
        raise ValueError("Gated FFN is not supported for Chronos-Bolt")
    if strict_cuda_checks:
        if d_kv != 64 or num_heads * d_kv != d_model:
            raise ValueError(
                f"Chronos-Bolt requires d_kv==64 and num_heads*64==d_model; got d_kv={d_kv}, H={num_heads}, D={d_model}"
            )
    elif d_kv != 64:
        raise ValueError(f"Chronos-Bolt requires d_kv == 64, got {d_kv}")

    patch_size = int(cc["input_patch_size"])
    prediction_length = int(cc["prediction_length"])
    quantiles = [float(q) for q in cc["quantiles"]]
    _validate_chronos_bolt_alignment(
        d_model, d_ff, 2 * patch_size, len(quantiles) * prediction_length, patch_size, strict_cuda_checks
    )
    cfg = {
        "model_family": "chronos_bolt",
        "d_model": d_model,
        "d_kv": d_kv,
        "d_ff": d_ff,
        "num_heads": num_heads,
        "num_layers": num_layers,
        "num_decoder_layers": num_decoder_layers,
        "ln_eps": float(raw_cfg.get("layer_norm_epsilon", 1e-6)),
        "norm_eps": 1e-5,
        "patch_size": patch_size,
        "patch_length": patch_size,
        "patch_stride": int(cc.get("input_patch_stride", patch_size)),
        "context_length": int(cc["context_length"]),
        "prediction_length": prediction_length,
        "use_reg_token": 1 if bool(cc.get("use_reg_token", strict_cuda_checks)) else 0,
        "num_quantiles": len(quantiles),
        "quantiles": quantiles,
        "rel_num_buckets": int(raw_cfg.get("relative_attention_num_buckets", 32)),
        "rel_max_distance": int(raw_cfg.get("relative_attention_max_distance", 128)),
    }
    return cfg, int(raw_cfg.get("reg_token_id", 1)), int(raw_cfg.get("decoder_start_token_id", 0))


def _pack_chronos_encoder_layers(
    loader: SafetensorsLoader, put: Any, num_layers: int
) -> None:
    for i in range(num_layers):
        p = f"encoder.block.{i}"
        put(f"enc.l{i}.sa_ln_w", loader.get(f"{p}.layer.0.layer_norm.weight"), np.float32)
        eq = loader.get(f"{p}.layer.0.SelfAttention.q.weight")
        ek = loader.get(f"{p}.layer.0.SelfAttention.k.weight")
        ev = loader.get(f"{p}.layer.0.SelfAttention.v.weight")
        put(f"enc.l{i}.sa_qkv_w", np.concatenate([eq, ek, ev], axis=0), np.float16)
        put(f"enc.l{i}.sa_o_w", loader.get(f"{p}.layer.0.SelfAttention.o.weight"), np.float16)
        put(f"enc.l{i}.ff_ln_w", loader.get(f"{p}.layer.1.layer_norm.weight"), np.float32)
        put(f"enc.l{i}.ff_wi_w", loader.get(f"{p}.layer.1.DenseReluDense.wi.weight"), np.float16)
        put(f"enc.l{i}.ff_wo_w", loader.get(f"{p}.layer.1.DenseReluDense.wo.weight"), np.float16)
    put("enc_final_ln_w", loader.get("encoder.final_layer_norm.weight"), np.float32)


def _pack_chronos_decoder_layers(
    loader: SafetensorsLoader, put: Any, num_decoder_layers: int
) -> None:
    for i in range(num_decoder_layers):
        p = f"decoder.block.{i}"
        put(f"dec.l{i}.sa_ln_w", loader.get(f"{p}.layer.0.layer_norm.weight"), np.float32)
        put(f"dec.l{i}.sa_v_w", loader.get(f"{p}.layer.0.SelfAttention.v.weight"), np.float16)
        put(f"dec.l{i}.sa_o_w", loader.get(f"{p}.layer.0.SelfAttention.o.weight"), np.float16)
        put(f"dec.l{i}.ca_ln_w", loader.get(f"{p}.layer.1.layer_norm.weight"), np.float32)
        put(f"dec.l{i}.ca_q_w", loader.get(f"{p}.layer.1.EncDecAttention.q.weight"), np.float16)
        ck = loader.get(f"{p}.layer.1.EncDecAttention.k.weight")
        cv = loader.get(f"{p}.layer.1.EncDecAttention.v.weight")
        put(f"dec.l{i}.ca_kv_w", np.concatenate([ck, cv], axis=0), np.float16)
        put(f"dec.l{i}.ca_o_w", loader.get(f"{p}.layer.1.EncDecAttention.o.weight"), np.float16)
        put(f"dec.l{i}.ff_ln_w", loader.get(f"{p}.layer.2.layer_norm.weight"), np.float32)
        put(f"dec.l{i}.ff_wi_w", loader.get(f"{p}.layer.2.DenseReluDense.wi.weight"), np.float16)
        put(f"dec.l{i}.ff_wo_w", loader.get(f"{p}.layer.2.DenseReluDense.wo.weight"), np.float16)
    put("dec_final_ln_w", loader.get("decoder.final_layer_norm.weight"), np.float32)


def pack_chronos_bolt_core(
    raw_cfg: dict[str, Any],
    loader: SafetensorsLoader,
    writer: Any,
    tensor_align: int,
    *,
    strict_cuda_checks: bool,
    lut_fn: Any,
) -> dict[str, Any]:
    """Pack Chronos-Bolt tensors into ``writer`` and return the ``config`` metadata dict."""
    cfg, reg_token_id, dec_start_id = _parse_chronos_bolt_config(
        raw_cfg, strict_cuda_checks
    )
    put = functools.partial(_write_aligned_tensor, writer, tensor_align)

    shared_w = loader.get("shared.weight")
    put("dec_start_emb", shared_w[dec_start_id], np.float32)
    reg_tok = (
        shared_w[reg_token_id]
        if cfg["use_reg_token"]
        else np.zeros((cfg["d_model"],), dtype=np.float32)
    )
    put("reg_token", reg_tok, np.float32)
    _pack_chronos_resblock(loader, put, "input_patch_embedding", "in")

    rel_buckets = cfg["rel_num_buckets"]
    num_heads = cfg["num_heads"]
    rel_w = loader.get("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight")
    if rel_w.shape != (rel_buckets, num_heads):
        raise ValueError(
            f"Unexpected encoder relative_attention_bias shape {rel_w.shape}, expected {(rel_buckets, num_heads)}"
        )
    put("enc_rel_bias", np.ascontiguousarray(rel_w.T, dtype=np.float32), np.float32)
    put("enc_rel_lut", lut_fn(rel_buckets, cfg["rel_max_distance"]), np.uint8)

    _pack_chronos_encoder_layers(loader, put, cfg["num_layers"])
    _pack_chronos_decoder_layers(loader, put, cfg["num_decoder_layers"])
    _pack_chronos_resblock(loader, put, "output_patch_embedding", "out")
    return cfg


def pack_patchtst_embeddings(
    loader: SafetensorsLoader,
    put: Any,
    d_model: int,
    seq_len: int,
    *,
    use_cls_token: int = 1,
) -> None:
    """Pack PatchTST input patch embedder, CLS token, and positional encoding."""
    put("emb_w", loader.get("model.encoder.embedder.input_embedding.weight"), np.float32)
    emb_b = (
        loader.get("model.encoder.embedder.input_embedding.bias")
        if loader.has("model.encoder.embedder.input_embedding.bias")
        else np.zeros((d_model,), dtype=np.float32)
    )
    put("emb_b", emb_b, np.float32)
    cls_tok = (
        loader.get("model.encoder.positional_encoder.cls_token").reshape(d_model)
        if use_cls_token and loader.has("model.encoder.positional_encoder.cls_token")
        else np.zeros((d_model,), dtype=np.float32)
    )
    put("cls_token", cls_tok, np.float32)
    pos_enc = loader.get("model.encoder.positional_encoder.position_enc")
    if pos_enc.shape != (seq_len, d_model):
        raise ValueError(
            f"Unexpected position_enc shape {pos_enc.shape}, expected {(seq_len, d_model)}"
        )
    put("pos_enc", pos_enc, np.float32)


def pack_patchtst_layers_and_head(
    loader: SafetensorsLoader,
    put: Any,
    projection: Any,
    *,
    num_layers: int,
    norm_type: int,
    norm_eps: float,
    has_bias: int,
    prediction_length: int,
) -> None:
    """Pack PatchTST encoder blocks (folding BatchNorm1d in FP64) and linear head."""
    for i in range(num_layers):
        lp = f"model.encoder.layers.{i}"
        for sub_idx, tag in ((1, "norm1"), (3, "norm3")):
            if norm_type == 0:
                bp = f"{lp}.norm_sublayer{sub_idx}.batchnorm"
                w_bn = loader.get(f"{bp}.weight") if loader.has(f"{bp}.weight") else None
                b_bn = loader.get(f"{bp}.bias") if loader.has(f"{bp}.bias") else None
                sc, sh = fold_batchnorm1d_affine(
                    w_bn, b_bn, loader.get(f"{bp}.running_mean"), loader.get(f"{bp}.running_var"), eps=norm_eps
                )
                put(f"l{i}.{tag}_scale", sc, np.float32)
                put(f"l{i}.{tag}_shift", sh, np.float32)
            else:
                np_pfx = f"{lp}.norm_sublayer{sub_idx}"
                put(f"l{i}.{tag}_scale", loader.get(f"{np_pfx}.weight"), np.float32)
                put(f"l{i}.{tag}_shift", loader.get(f"{np_pfx}.bias"), np.float32)

        q_w = loader.get(f"{lp}.self_attn.q_proj.weight")
        k_w = loader.get(f"{lp}.self_attn.k_proj.weight")
        v_w = loader.get(f"{lp}.self_attn.v_proj.weight")
        projection(f"l{i}.qkv_w", np.concatenate([q_w, k_w, v_w], axis=0))
        if has_bias:
            q_b = loader.get(f"{lp}.self_attn.q_proj.bias")
            k_b = loader.get(f"{lp}.self_attn.k_proj.bias")
            v_b = loader.get(f"{lp}.self_attn.v_proj.bias")
            put(f"l{i}.qkv_b", np.concatenate([q_b, k_b, v_b], axis=0), np.float32)
        projection(f"l{i}.o_w", loader.get(f"{lp}.self_attn.out_proj.weight"))
        if has_bias:
            put(f"l{i}.o_b", loader.get(f"{lp}.self_attn.out_proj.bias"), np.float32)
        projection(f"l{i}.ff0_w", loader.get(f"{lp}.ff.0.weight"))
        if has_bias:
            put(f"l{i}.ff0_b", loader.get(f"{lp}.ff.0.bias"), np.float32)
        projection(f"l{i}.ff3_w", loader.get(f"{lp}.ff.3.weight"))
        if has_bias:
            put(f"l{i}.ff3_b", loader.get(f"{lp}.ff.3.bias"), np.float32)

    projection("head_w", loader.get("head.projection.weight"))
    head_b = (
        loader.get("head.projection.bias")
        if loader.has("head.projection.bias")
        else np.zeros((prediction_length,), dtype=np.float32)
    )
    put("head_b", head_b, np.float32)
