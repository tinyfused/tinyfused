# SPDX-License-Identifier: MIT
"""Shared orchestration helpers for CUDA and Metal ``ts_forecaster`` packers."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import urllib.error
from collections.abc import Callable
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from numpy.typing import NDArray  # type: ignore[import-not-found]

from tinyfused_runtime.packers._common import download_url_atomic
from tinyfused_runtime.packers._ts_forecaster_shared import (
    SafetensorsLoader,
    _source_files,
    compute_t5_rel_pos_lut,
    pack_chronos_bolt_core,
    pack_patchtst_embeddings,
    pack_patchtst_layers_and_head,
)

PACKER_FORMAT_ID = "tfw_ts_forecaster"


def detect_model_family(raw_cfg: dict[str, Any]) -> str:
    """Detect ``'chronos_bolt'`` or ``'patchtst'`` from HuggingFace ``config.json``."""
    archs = [str(a) for a in raw_cfg.get("architectures", [])]
    mtype = str(raw_cfg.get("model_type", "")).lower()
    if (
        any("ChronosBolt" in a for a in archs)
        or raw_cfg.get("chronos_pipeline_class") == "ChronosBoltPipeline"
        or (mtype == "t5" and isinstance(raw_cfg.get("chronos_config"), dict))
    ):
        return "chronos_bolt"
    if mtype == "patchtst" or any("PatchTST" in a for a in archs):
        return "patchtst"
    raise ValueError(
        f"Unrecognized ts_forecaster config (model_type={mtype!r}, architectures={archs!r})"
    )


def _download_repo_http(repo_id: str, cached: pathlib.Path, dl: Callable[[str, pathlib.Path], None]) -> pathlib.Path:
    cached.mkdir(parents=True, exist_ok=True)
    base_url = f"https://huggingface.co/{repo_id}/resolve/main"
    dl(f"{base_url}/config.json", cached / "config.json")
    try:
        dl(f"{base_url}/model.safetensors", cached / "model.safetensors")
    except urllib.error.HTTPError:
        idx_dst = cached / "model.safetensors.index.json"
        dl(f"{base_url}/model.safetensors.index.json", idx_dst)
        weight_map = json.loads(idx_dst.read_text(encoding="utf-8")).get("weight_map", {})
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid safetensors index downloaded for {repo_id}") from None
        for shard in sorted({str(v) for v in weight_map.values()}):
            dl(f"{base_url}/{shard}", cached / shard)
    return cached


def resolve_model_dir_http(
    model_id_or_dir: str | pathlib.Path,
    *,
    default_cache_dir_fn: Callable[[str], pathlib.Path],
    atomic_output_fn: Callable[..., Any],
    user_agent: str,
) -> pathlib.Path:
    """Resolve a local model directory or download a HuggingFace repo without PyTorch."""
    p = pathlib.Path(model_id_or_dir)
    if p.exists() and (p / "config.json").is_file():
        return p
    repo_id = str(model_id_or_dir)
    cached = default_cache_dir_fn("hf_models") / repo_id.strip("/").replace("/", "__")
    has_weights = (cached / "model.safetensors").is_file() or (
        cached / "model.safetensors.index.json"
    ).is_file()
    if (cached / "config.json").is_file() and has_weights:
        return cached
    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

        return pathlib.Path(
            snapshot_download(
                repo_id=repo_id,
                allow_patterns=["config.json", "*.safetensors", "*.safetensors.index.json"],
            )
        )
    except ImportError:
        pass

    def dl(url: str, dst: pathlib.Path) -> None:
        download_url_atomic(url, dst, user_agent=user_agent, atomic_output_fn=atomic_output_fn)

    return _download_repo_http(repo_id, cached, dl)


def _parse_patchtst_modes(
    raw_cfg: dict[str, Any], use_cls_token: int
) -> tuple[int, int, int, float, int]:
    norm_map = {"batchnorm": 0, "layernorm": 1}
    norm_type_str = str(raw_cfg.get("norm_type", "batchnorm")).lower()
    if norm_type_str not in norm_map:
        raise ValueError(f"Unsupported PatchTST norm_type: {norm_type_str!r}")
    act_map = {"gelu": 0, "relu": 1}
    act_str = str(raw_cfg.get("activation_function", "gelu")).lower()
    if act_str not in act_map:
        raise ValueError(f"Unsupported PatchTST activation_function: {act_str!r}")
    scaling_raw = raw_cfg.get("scaling", "std")
    if scaling_raw == "std":
        scaling_mode, default_min_scale = 1, 1e-5
    elif scaling_raw == "mean" or scaling_raw is True:
        scaling_mode, default_min_scale = 2, 1e-10
    elif scaling_raw in (None, False, "none"):
        scaling_mode, default_min_scale = 0, 1e-5
    else:
        raise ValueError(f"Unsupported PatchTST scaling: {scaling_raw!r}")
    minimum_scale = float(raw_cfg.get("minimum_scale", default_min_scale))
    pool_raw = raw_cfg.get("pooling_type", None)
    pool_map: dict[Any, int] = {"mean": 1, "max": 2, None: 3}
    if use_cls_token:
        pooling_type = 0
    elif pool_raw in pool_map:
        pooling_type = pool_map[pool_raw]
    else:
        raise ValueError(f"Unsupported PatchTST pooling_type: {pool_raw!r}")
    return norm_map[norm_type_str], act_map[act_str], scaling_mode, minimum_scale, pooling_type


def _check_cuda_patchtst_flags(raw_cfg: dict[str, Any]) -> None:
    pre_norm = bool(raw_cfg.get("pre_norm", True))
    norm_type = str(raw_cfg.get("norm_type", "batchnorm"))
    if not pre_norm or norm_type != "batchnorm":
        raise ValueError(
            f"PatchTST packer requires pre_norm=True and norm_type='batchnorm'; got pre_norm={pre_norm}, norm_type={norm_type!r}"
        )
    act_fn = str(raw_cfg.get("activation_function", "gelu"))
    if act_fn != "gelu":
        raise ValueError(f"Unsupported PatchTST activation_function: {act_fn!r}")
    required = (
        bool(raw_cfg.get("use_cls_token", True)),
        bool(raw_cfg.get("share_embedding", True)),
        bool(raw_cfg.get("share_projection", True)),
        not bool(raw_cfg.get("channel_attention", False)),
    )
    if not all(required):
        raise ValueError(
            "PatchTST packer requires use_cls_token=True, share_embedding=True, share_projection=True, channel_attention=False"
        )
    scaling = str(raw_cfg.get("scaling", "std"))
    if scaling != "std":
        raise ValueError(f"Unsupported PatchTST scaling: {scaling!r}")


def _check_cuda_patchtst_dims(
    d_model: int, num_heads: int, d_ff: int, context_length: int, patch_length: int, patch_stride: int
) -> int:
    if d_model % num_heads != 0 or d_model % 8 != 0 or d_ff % 8 != 0:
        raise ValueError(
            f"Invalid PatchTST dims: d_model={d_model}, num_heads={num_heads}, d_ff={d_ff}"
        )
    d_kv = d_model // num_heads
    if not (0 < d_kv <= 64 and 0 < patch_length <= 64):
        raise ValueError(f"Unsupported PatchTST d_kv={d_kv} or patch_length={patch_length}")
    if context_length <= patch_length or patch_stride <= 0:
        raise ValueError(
            f"Invalid PatchTST context/patch geometry: L={context_length}, P={patch_length}, stride={patch_stride}"
        )
    return d_kv


def validate_cuda_patchtst_cfg(raw_cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a PatchTST config for Bare-CUDA."""
    _check_cuda_patchtst_flags(raw_cfg)
    d_model = int(raw_cfg["d_model"])
    num_heads = int(raw_cfg["num_attention_heads"])
    d_ff = int(raw_cfg["ffn_dim"])
    context_length = int(raw_cfg["context_length"])
    patch_length = int(raw_cfg["patch_length"])
    patch_stride = int(raw_cfg["patch_stride"])
    d_kv = _check_cuda_patchtst_dims(
        d_model, num_heads, d_ff, context_length, patch_length, patch_stride
    )
    num_patches = (context_length - patch_length) // patch_stride + 1
    new_seq_len = patch_length + patch_stride * (num_patches - 1)
    return {
        "model_family": "patchtst",
        "d_model": d_model,
        "d_kv": d_kv,
        "d_ff": d_ff,
        "num_heads": num_heads,
        "num_layers": int(raw_cfg["num_hidden_layers"]),
        "num_decoder_layers": 0,
        "num_input_channels": int(raw_cfg["num_input_channels"]),
        "context_length": context_length,
        "prediction_length": int(raw_cfg["prediction_length"]),
        "patch_length": patch_length,
        "patch_stride": patch_stride,
        "num_patches": num_patches,
        "sequence_start": context_length - new_seq_len,
        "seq_len": num_patches + 1,
        "use_cls_token": 1,
        "pre_norm": 1,
        "norm_type": 0,
        "norm_eps": float(raw_cfg.get("norm_eps", 1e-5)),
        "scaling_mode": 1,
        "minimum_scale": float(raw_cfg.get("minimum_scale", 1e-5)),
        "has_revin_affine": 0,
        "act_type": 0,
        "pooling_type": 0,
        "has_bias": 1,
    }


def _check_metal_patchtst_flags(raw_cfg: dict[str, Any]) -> None:
    if bool(raw_cfg.get("channel_attention", False)):
        raise ValueError("PatchTST channel_attention=True is not supported")
    if not bool(raw_cfg.get("share_embedding", True)):
        raise ValueError("PatchTST share_embedding=False is not supported")
    if not bool(raw_cfg.get("share_projection", True)):
        raise ValueError("PatchTST share_projection=False is not supported")
    if str(raw_cfg.get("loss", "mse")).lower() != "mse":
        raise ValueError(
            f"Only deterministic MSE PatchTSTForPrediction is supported, got loss={raw_cfg.get('loss')!r}"
        )


def validate_metal_patchtst_cfg(raw_cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a PatchTST config for Bare-Metal."""
    _check_metal_patchtst_flags(raw_cfg)
    d_model = int(raw_cfg["d_model"])
    num_heads = int(raw_cfg["num_attention_heads"])
    if d_model % num_heads != 0:
        raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
    d_ff = int(raw_cfg["ffn_dim"])
    context_length = int(raw_cfg["context_length"])
    patch_length = int(raw_cfg["patch_length"])
    patch_stride = int(raw_cfg.get("patch_stride", patch_length))
    use_cls_token = 1 if raw_cfg.get("use_cls_token", False) else 0
    norm_type, act_type, scaling_mode, minimum_scale, pooling_type = _parse_patchtst_modes(
        raw_cfg, use_cls_token
    )
    if context_length <= patch_length:
        raise ValueError(
            f"context_length ({context_length}) must exceed patch_length ({patch_length})"
        )
    if d_model % 4 != 0 or d_ff % 4 != 0:
        raise ValueError(
            f"PatchTST requires d_model and d_ff divisible by 4, got d_model={d_model}, d_ff={d_ff}"
        )
    num_patches = (max(context_length, patch_length) - patch_length) // patch_stride + 1
    new_seq_len = patch_length + patch_stride * (num_patches - 1)
    return {
        "model_family": "patchtst",
        "d_model": d_model,
        "d_kv": d_model // num_heads,
        "d_ff": d_ff,
        "num_heads": num_heads,
        "num_layers": int(raw_cfg["num_hidden_layers"]),
        "num_decoder_layers": 0,
        "context_length": context_length,
        "prediction_length": int(raw_cfg["prediction_length"]),
        "num_input_channels": int(raw_cfg["num_input_channels"]),
        "patch_length": patch_length,
        "patch_stride": patch_stride,
        "num_patches": num_patches,
        "sequence_start": context_length - new_seq_len,
        "seq_len": num_patches + use_cls_token,
        "use_cls_token": use_cls_token,
        "pre_norm": 1 if raw_cfg.get("pre_norm", True) else 0,
        "norm_type": norm_type,
        "norm_eps": float(raw_cfg.get("norm_eps", 1e-5)),
        "scaling_mode": scaling_mode,
        "minimum_scale": minimum_scale,
        "has_revin_affine": 0,
        "act_type": act_type,
        "pooling_type": pooling_type,
        "has_bias": 1 if raw_cfg.get("bias", True) else 0,
    }


def _pack_patchtst_body(
    raw_cfg: dict[str, Any],
    loader: SafetensorsLoader,
    writer: Any,
    *,
    tensor_align: int,
    fp32: bool,
    cuda: bool,
) -> dict[str, Any]:
    cfg = validate_cuda_patchtst_cfg(raw_cfg) if cuda else validate_metal_patchtst_cfg(raw_cfg)

    def put(name: str, arr: NDArray[Any], dtype: Any) -> None:
        writer.write_tensor(name, np.ascontiguousarray(arr, dtype=dtype), alignment=tensor_align)

    def projection(name: str, arr: NDArray[Any]) -> None:
        put(name + "_f32", arr, np.float32) if fp32 else put(name, arr, np.float16)

    pack_patchtst_embeddings(
        loader, put, cfg["d_model"], cfg["seq_len"], use_cls_token=cfg["use_cls_token"]
    )
    if not cuda:
        for wk, bk in (
            ("model.scaler.scaler.affine_weight", "model.scaler.scaler.affine_bias"),
            ("model.revin.affine_weight", "model.revin.affine_bias"),
        ):
            if loader.has(wk) and loader.has(bk):
                put("revin_w", loader.get(wk).reshape(cfg["num_input_channels"]), np.float32)
                put("revin_b", loader.get(bk).reshape(cfg["num_input_channels"]), np.float32)
                cfg["has_revin_affine"] = 1
                break
    pack_patchtst_layers_and_head(
        loader,
        put,
        projection,
        num_layers=cfg["num_layers"],
        norm_type=cfg["norm_type"],
        norm_eps=cfg["norm_eps"],
        has_bias=cfg["has_bias"],
        prediction_length=cfg["prediction_length"],
    )
    return cfg


def _load_ts_family(model_dir: pathlib.Path, model_family: str | None) -> tuple[dict[str, Any], str]:
    raw_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if not isinstance(raw_cfg, dict):
        raise ValueError(f"Expected JSON object in {model_dir / 'config.json'}")
    family = model_family if model_family is not None else detect_model_family(raw_cfg)
    if family not in ("chronos_bolt", "patchtst"):
        raise ValueError(
            f"Unsupported model_family {family!r}; expected 'chronos_bolt' or 'patchtst'"
        )
    return raw_cfg, family


def _write_ts_forecaster_tfw(
    model_id_or_dir: str | pathlib.Path,
    model_dir: pathlib.Path,
    raw_cfg: dict[str, Any],
    family: str,
    sig: str,
    out_tfw: pathlib.Path,
    *,
    cuda: bool,
    tfw_writer_cls: type[Any],
    tensor_align: int,
    patchtst_fp32: bool,
) -> pathlib.Path:
    lut_fn = (
        compute_t5_rel_pos_lut
        if cuda
        else (lambda nb=32, md=128: compute_t5_rel_pos_lut(nb, md, bucket_multiple=2))
    )
    writer = tfw_writer_cls(out_tfw)
    try:
        with SafetensorsLoader(model_dir) as loader:
            if family == "chronos_bolt":
                cfg = pack_chronos_bolt_core(
                    raw_cfg, loader, writer, tensor_align, strict_cuda_checks=cuda, lut_fn=lut_fn
                )
            else:
                cfg = _pack_patchtst_body(
                    raw_cfg, loader, writer, tensor_align=tensor_align, fp32=patchtst_fp32, cuda=cuda
                )
        return writer.finish(
            {
                "source_signature": sig,
                "format": PACKER_FORMAT_ID,
                "model_family": family,
                "model_id": str(model_id_or_dir),
                "config": cfg,
            }
        )
    except BaseException:
        if hasattr(writer, "_out"):
            writer._out.__exit__(*sys.exc_info())
        raise


def pack_ts_forecaster_core(
    model_id_or_dir: str | pathlib.Path,
    out_tfw_path: str | pathlib.Path,
    *,
    pack_version: str,
    cuda: bool,
    resolve_dir_fn: Callable[[str | pathlib.Path], pathlib.Path],
    dropin_mod: Any,
    tfw_writer_cls: type[Any],
    tensor_align: int,
    source_signature_fn: Callable[..., str],
    cache_is_fresh_fn: Callable[..., bool],
    tfw_sidecar_path_fn: Callable[[pathlib.Path], pathlib.Path],
    model_family: str | None = None,
    force: bool = False,
    patchtst_fp32: bool = False,
) -> pathlib.Path:
    """Pack a Chronos-Bolt or PatchTST checkpoint into ``.tfw`` + ``.tfw.json``."""
    out_tfw = pathlib.Path(out_tfw_path)
    model_dir = resolve_dir_fn(model_id_or_dir)
    src_files = _source_files(model_dir)
    if not cuda and not src_files:
        raise FileNotFoundError(f"No checkpoint files found in {model_dir}")
    version = pack_version
    if patchtst_fp32:
        from tinyfused_runtime._patchtst import pack_version as patchtst_pack_version

        version = patchtst_pack_version(dropin_mod, model_dir, version)
    sig = source_signature_fn(*src_files, version=version)
    if not force and cache_is_fresh_fn(tfw_sidecar_path_fn(out_tfw), sig, out_tfw):
        return out_tfw
    raw_cfg, family = _load_ts_family(model_dir, model_family)
    return _write_ts_forecaster_tfw(
        model_id_or_dir,
        model_dir,
        raw_cfg,
        family,
        sig,
        out_tfw,
        cuda=cuda,
        tfw_writer_cls=tfw_writer_cls,
        tensor_align=tensor_align,
        patchtst_fp32=patchtst_fp32,
    )


def ts_forecaster_cli(
    pack_fn: Callable[..., pathlib.Path],
    default_cache_dir_fn: Callable[[str], pathlib.Path],
    *,
    allow_family: bool = False,
) -> None:
    """Shared CLI entry point for ts_forecaster packers."""
    ap = argparse.ArgumentParser(
        description="Pack Chronos-Bolt or PatchTST safetensors into tinyfused .tfw"
    )
    if allow_family:
        ap.add_argument("model_id", help="HuggingFace repo ID or local model directory")
        ap.add_argument("--family", choices=("chronos_bolt", "patchtst"), default=None)
    else:
        ap.add_argument("model_id", nargs="?", default="amazon/chronos-bolt-small")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out_path = args.out
    if out_path is None:
        slug = str(args.model_id).strip("/").replace("/", "__")
        out_path = str(default_cache_dir_fn("ts_forecaster") / f"{slug}.tfw")
    kw: dict[str, Any] = {"force": bool(args.force)}
    if allow_family:
        kw["model_family"] = args.family
    packed = pack_fn(args.model_id, out_path, **kw)
    print(f"Packed {args.model_id} -> {packed}")
