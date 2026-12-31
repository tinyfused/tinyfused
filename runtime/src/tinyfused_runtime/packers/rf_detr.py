# SPDX-License-Identifier: Apache-2.0
"""Pack official RF-DETR detection safetensors or deterministic test weights."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._tfw import (
    TFW_PAGE_ALIGN,
    align_up,
    atomic_tfw_output,
    atomic_write_text,
    default_cache_dir,
    tfw_sidecar_path,
)

PACKER_FORMAT = "tfw_rf_detr"
VARIANTS = {
    "nano": (384, 16, 2, 2),
    "small": (512, 16, 2, 3),
    "medium": (576, 16, 2, 4),
    "base": (560, 14, 4, 3),
    "large": (704, 16, 2, 4),
}

_SYNTHETIC = {
    "image_height": 24,
    "image_width": 32,
    "patch_size": 4,
    "position_height": 4,
    "position_width": 5,
    "num_windows": 2,
    "num_register_tokens": 2,
    "hidden_size": 32,
    "num_backbone_layers": 3,
    "num_heads": 4,
    "backbone_ffn_dim": 64,
    "backbone_output_norm": 1,
    "backbone_norm_eps": 1e-6,
    "window_block_indexes": [0, 2],
    "out_feature_indexes": [1, 2, 3],
    "projector_levels": [3, 4, 5],
    "projector_hidden": 16,
    "projector_blocks": 2,
    "projector_shortcut": 1,
    "projector_relu": 0,
    "projector_bn_folded": 0,
    "projector_norm_eps": 1e-6,
    "d_model": 32,
    "num_decoder_layers": 3,
    "num_queries": 13,
    "num_classes": 11,
    "decoder_self_heads": 4,
    "decoder_cross_heads": 4,
    "decoder_points": 3,
    "decoder_ffn_dim": 64,
    "decoder_gelu": 0,
    "decoder_norm_eps": 1e-5,
    "bbox_reparam": 0,
    "lite_refpoint_refine": 0,
    "learned_queries": 0,
}


def _variant(value: str) -> str:
    name = value.lower().removeprefix("roboflow/").removeprefix("rf-detr-")
    if name not in VARIANTS:
        raise ValueError(f"Unsupported RF-DETR detection variant {value!r}")
    return name


def _official_config(
    variant: str,
    cfg: Mapping[str, Any],
    tensor: Callable[[str], np.ndarray],
    keys: set[str],
    image_size: tuple[int, int] | None,
) -> dict[str, Any]:
    resolution, patch, windows, decoder_layers = VARIANTS[variant]
    vit = cfg.get("backbone_config", {})
    stem = "backbone.0.encoder.encoder."
    patch_shape = tensor(stem + "embeddings.patch_embeddings.projection.weight").shape
    d, _, patch_size, _ = patch_shape
    position_count = tensor(stem + "embeddings.position_embeddings").shape[-2] - 1
    pos = math.isqrt(position_count)
    if pos * pos != position_count or patch_size != vit.get("patch_size", patch):
        raise ValueError("Invalid RF-DETR patch or position embedding shape")
    class_shape = tensor("class_embed.weight").shape
    register_key = stem + "embeddings.register_tokens"
    register_count = tensor(register_key).shape[-2] if register_key in keys else 0
    stages = vit.get(
        "out_indices", [2, 5, 8, 11] if variant == "base" else [3, 6, 9, 12]
    )
    depth = vit.get("num_hidden_layers", 12)
    levels = [
        {2.0: 3, 1.0: 4, 0.5: 5}[scale]
        for scale in cfg.get("projector_scale_factors", [1.0])
    ]
    h, w = image_size or (resolution, resolution)
    prefix = "backbone.0.projector.stages.0.0.cv1"
    if cfg.get("segmentation_head") or cfg.get("enable_keypoint_processing"):
        raise ValueError("Expected an RF-DETR object detection checkpoint")
    if vit.get("use_swiglu_ffn") or cfg.get(
        "decoder_activation_function", "relu"
    ) not in {"relu", "gelu"}:
        raise ValueError("Unsupported RF-DETR feed-forward activation")
    if cfg.get("activation_function", "silu") not in {"silu", "relu"}:
        raise ValueError("Unsupported RF-DETR projector activation")
    return {
        "image_height": h,
        "image_width": w,
        "patch_size": patch_size,
        "position_height": pos,
        "position_width": pos,
        "num_windows": vit.get("num_windows", windows),
        "num_register_tokens": register_count,
        "hidden_size": d,
        "num_backbone_layers": depth,
        "num_heads": vit.get("num_attention_heads", d // 64),
        "backbone_ffn_dim": tensor(stem + "encoder.layer.0.mlp.fc1.weight").shape[0],
        "backbone_output_norm": int(vit.get("apply_layernorm", True)),
        "backbone_norm_eps": vit.get("layer_norm_eps", 1e-6),
        "window_block_indexes": [
            i
            for i in vit.get(
                "window_block_indexes", sorted(set(range(depth)) - set(stages))
            )
            if i < depth
        ],
        "out_feature_indexes": stages,
        "projector_levels": levels,
        "projector_hidden": tensor(prefix + ".conv.weight").shape[0] // 2,
        "projector_blocks": cfg.get("c2f_num_blocks", 3),
        "projector_shortcut": int(cfg.get("projector_shortcut", False)),
        "projector_relu": int(cfg.get("activation_function", "silu") == "relu"),
        "projector_bn_folded": int(prefix + ".bn.running_var" in keys),
        "projector_norm_eps": cfg.get("projector_norm_eps", 1e-6),
        "d_model": class_shape[1],
        "num_classes": class_shape[0],
        "num_queries": cfg.get("num_queries", 300),
        "num_decoder_layers": cfg.get("decoder_layers", decoder_layers),
        "decoder_self_heads": cfg.get("decoder_self_attention_heads", 8),
        "decoder_cross_heads": cfg.get("decoder_cross_attention_heads", 16),
        "decoder_points": cfg.get("decoder_n_points", 2),
        "decoder_ffn_dim": tensor("transformer.decoder.layers.0.linear1.weight").shape[
            0
        ],
        "decoder_gelu": int(cfg.get("decoder_activation_function", "relu") == "gelu"),
        "decoder_norm_eps": cfg.get("layer_norm_eps", 1e-5),
        "bbox_reparam": int(cfg.get("bbox_reparam", True)),
        "lite_refpoint_refine": int(cfg.get("lite_refpoint_refine", True)),
        "learned_queries": 1,
    }


class _Weights:
    def __init__(
        self,
        get: Callable[[str], np.ndarray] | None,
        keys: set[str],
        seed: int,
        config: Mapping[str, Any],
    ) -> None:
        self._read = get
        self.keys = keys
        self.rng = np.random.default_rng(seed)
        self.config = config

    def get(self, key: str) -> np.ndarray:
        if self._read is None:
            raise KeyError(key)
        return self._read(key)

    def optional(self, key: str, shape: tuple[int, ...]) -> np.ndarray:
        if key in self.keys:
            return self.get(key)
        return np.zeros(shape, np.float32)

    def put(
        self, name: str, shape: tuple[int, ...], source: Callable[[], np.ndarray]
    ) -> np.ndarray:
        if self._read is not None:
            value = np.asarray(source())
        elif name.endswith(".w") and "norm" in name:
            value = self.rng.normal(1.0, 0.1, size=shape)
        elif name == "enc.class.b":
            # Make one foreground class dominate ranking so top-K roundoff is observable.
            value = np.linspace(1.8, -1.8, shape[0])
        else:
            std = (
                0.65 / np.sqrt(shape[-1])
                if name.endswith(".w") and len(shape) == 2
                else 0.12
            )
            value = self.rng.normal(0.0, std, size=shape)
        if value.shape != shape:
            raise ValueError(
                f"Invalid RF-DETR tensor {name!r}: expected {shape}, got {value.shape}"
            )
        if (
            not np.isfinite(value).all()
            or np.max(np.abs(value)) > np.finfo(np.float16).max
        ):
            raise ValueError(f"RF-DETR tensor {name!r} cannot be represented in FP16")
        return np.ascontiguousarray(value, dtype="<f2")

    def _vector(self, name: str, key: str, size: int) -> np.ndarray:
        return self.put(name, (size,), lambda: self.get(key).reshape(size))

    def _pair(
        self,
        name: str,
        key: str,
        out: int,
        width: int,
        *,
        source: Callable[[], np.ndarray] | None = None,
        bias: Callable[[], np.ndarray] | None = None,
        scale: str | None = None,
    ) -> Iterator[tuple[str, np.ndarray]]:
        def matrix() -> np.ndarray:
            result = self.get(key + ".weight") if source is None else source()
            return (
                result
                if scale is None
                else result.astype(np.float32) * self.get(scale)[:, None]
            )

        def shift() -> np.ndarray:
            result = self.get(key + ".bias") if bias is None else bias()
            return (
                result if scale is None else result.astype(np.float32) * self.get(scale)
            )

        yield name + ".w", self.put(name + ".w", (out, width), matrix)
        yield name + ".b", self.put(name + ".b", (out,), shift)

    def _norm(self, name: str, key: str, width: int) -> Iterator[tuple[str, np.ndarray]]:
        yield name + ".w", self._vector(name + ".w", key + ".weight", width)
        yield name + ".b", self._vector(name + ".b", key + ".bias", width)

    def _mlp(
        self, name: str, key: str, width: int, out: int, depth: int
    ) -> Iterator[tuple[str, np.ndarray]]:
        d = self.config["d_model"]
        for i in range(depth):
            yield from self._pair(
                f"{name}.{i}",
                f"{key}.layers.{i}",
                out if i + 1 == depth else d,
                width,
            )
            width = d

    def _bn_affine(self, key: str) -> np.ndarray:
        return self.get(key + ".bn.weight") / np.sqrt(
            self.get(key + ".bn.running_var") + 1e-5
        )

    def _conv(
        self, name: str, key: str, out: int, width: int, k: int
    ) -> Iterator[tuple[str, np.ndarray]]:
        folded = self.config["projector_bn_folded"]

        def filter_weight() -> np.ndarray:
            weight = (
                self.get(key + ".conv.weight")
                .transpose(0, 2, 3, 1)
                .reshape(out, width * k * k)
            )
            return (
                weight.astype(np.float32) * self._bn_affine(key)[:, None]
                if folded
                else weight
            )

        def bias() -> np.ndarray:
            offset = self.optional(key + ".conv.bias", (out,))
            if folded:
                offset = (
                    offset - self.get(key + ".bn.running_mean")
                ) * self._bn_affine(key) + self.get(key + ".bn.bias")
            return offset

        yield from self._pair(
            name, key, out, width * k * k, source=filter_weight, bias=bias
        )
        if not folded:
            yield from self._norm(name + ".norm", key + ".bn", out)

    def _backbone_tensors(self) -> Iterator[tuple[str, np.ndarray]]:
        c = self.config
        h = c["hidden_size"]
        stem = "backbone.0.encoder.encoder."
        emb, patch = stem + "embeddings.", c["patch_size"]
        patch_key = emb + "patch_embeddings.projection"
        yield from self._pair(
            "patch",
            patch_key,
            h,
            patch * patch * 3,
            source=lambda: self.get(patch_key + ".weight")
            .transpose(0, 2, 3, 1)
            .reshape(h, -1),
        )
        yield "cls", self._vector("cls", emb + "cls_token", h)
        pos_shape = (1 + c["position_height"] * c["position_width"], h)
        yield (
            "position",
            self.put(
                "position",
                pos_shape,
                lambda: self.get(emb + "position_embeddings").reshape(pos_shape),
            ),
        )
        if c["num_register_tokens"]:
            shape = (c["num_register_tokens"], h)
            yield (
                "registers",
                self.put(
                    "registers",
                    shape,
                    lambda: self.get(emb + "register_tokens").reshape(shape),
                ),
            )

        for i in range(c["num_backbone_layers"]):
            key, name = f"{stem}encoder.layer.{i}", f"vit.{i}"
            for j in (1, 2):
                yield from self._norm(f"{name}.norm{j}", f"{key}.norm{j}", h)
            qkv = [
                f"{key}.attention.attention.{part}"
                for part in ("query", "key", "value")
            ]
            yield from self._pair(
                name + ".qkv",
                "",
                3 * h,
                h,
                source=lambda qkv=qkv: np.concatenate(
                    [self.get(k + ".weight") for k in qkv]
                ),
                bias=lambda qkv=qkv: np.concatenate(
                    [self.optional(k + ".bias", (h,)) for k in qkv]
                ),
            )
            yield from self._pair(
                name + ".out",
                key + ".attention.output.dense",
                h,
                h,
                scale=key + ".layer_scale1.lambda1",
            )
            mid = c["backbone_ffn_dim"]
            yield from self._pair(name + ".fc1", key + ".mlp.fc1", mid, h)
            yield from self._pair(
                name + ".fc2",
                key + ".mlp.fc2",
                h,
                mid,
                scale=key + ".layer_scale2.lambda1",
            )
        if c["backbone_output_norm"]:
            yield from self._norm("backbone.norm", stem + "layernorm", h)

    def _projector_tensors(self) -> Iterator[tuple[str, np.ndarray]]:
        c = self.config
        h, d = c["hidden_size"], c["d_model"]
        pr = "backbone.0.projector."
        for stage, level in enumerate(c["projector_levels"]):
            name, key = f"proj.{level}", f"{pr}stages.{stage}"
            features = len(c["out_feature_indexes"])
            channels = h // 2 if level == 3 else h
            for i in range(features):
                sample = f"{pr}stages_sampling.{stage}.{i}.0"
                if level == 3:
                    yield from self._pair(
                        f"{name}.sample.{i}",
                        sample,
                        4 * channels,
                        h,
                        source=lambda sample=sample: self.get(sample + ".weight")
                        .transpose(2, 3, 1, 0)
                        .reshape(-1, h),
                        bias=lambda sample=sample: np.tile(
                            self.get(sample + ".bias"), 4
                        ),
                    )
                elif level == 5:
                    yield from self._conv(f"{name}.sample.{i}", sample, h, h, 3)
            ch, blocks = c["projector_hidden"], c["projector_blocks"]
            yield from self._conv(
                name + ".cv1", key + ".0.cv1", ch * 2, features * channels, 1
            )
            for i in range(blocks):
                for part in ("cv1", "cv2"):
                    yield from self._conv(
                        f"{name}.b.{i}.{part}", f"{key}.0.m.{i}.{part}", ch, ch, 3
                    )
            yield from self._conv(name + ".cv2", key + ".0.cv2", d, (2 + blocks) * ch, 1)
            yield from self._norm(name + ".norm", key + ".1", d)

    def _decoder_tensors(self) -> Iterator[tuple[str, np.ndarray]]:
        c = self.config
        d = c["d_model"]
        yield from self._pair("enc.output", "transformer.enc_output.0", d, d)
        yield from self._norm("enc.norm", "transformer.enc_output_norm.0", d)
        yield from self._pair(
            "enc.class", "transformer.enc_out_class_embed.0", c["num_classes"], d
        )
        yield from self._mlp("enc.box", "transformer.enc_out_bbox_embed.0", d, 4, 3)
        if c["learned_queries"]:
            num = c["num_queries"]
            yield (
                "query",
                self.put("query", (num, d), lambda: self.get("query_feat.weight")[:num]),
            )
            yield (
                "refpoint",
                self.put(
                    "refpoint", (num, 4), lambda: self.get("refpoint_embed.weight")[:num]
                ),
            )

        dec = "transformer.decoder."
        yield from self._mlp("dec.position", dec + "ref_point_head", 2 * d, d, 2)
        samples = (
            c["decoder_cross_heads"] * c["decoder_points"] * len(c["projector_levels"])
        )
        for i in range(c.get("num_decoder_layers", 3)):
            name, key = f"dec.{i}", f"{dec}layers.{i}"
            attn = key + ".self_attn"
            for part, lo, hi in (("qk", 0, 2 * d), ("v", 2 * d, 3 * d)):
                yield from self._pair(
                    f"{name}.{part}",
                    "",
                    hi - lo,
                    d,
                    source=lambda attn=attn, lo=lo, hi=hi: self.get(
                        attn + ".in_proj_weight"
                    )[lo:hi],
                    bias=lambda attn=attn, lo=lo, hi=hi: self.optional(
                        attn + ".in_proj_bias", (3 * d,)
                    )[lo:hi],
                )
            yield from self._pair(name + ".self", attn + ".out_proj", d, d)
            cross = key + ".cross_attn"
            for part, original, out in (
                ("offset", "sampling_offsets", 2 * samples),
                ("attention", "attention_weights", samples),
                ("value", "value_proj", d),
                ("cross", "output_proj", d),
            ):
                yield from self._pair(f"{name}.{part}", f"{cross}.{original}", out, d)
            mid = c["decoder_ffn_dim"]
            yield from self._pair(name + ".fc1", key + ".linear1", mid, d)
            yield from self._pair(name + ".fc2", key + ".linear2", d, mid)
            for j in (1, 2, 3):
                yield from self._norm(f"{name}.norm{j}", f"{key}.norm{j}", d)
        yield from self._norm("dec.norm", dec + "norm", d)
        yield from self._pair("head.class", "class_embed", c["num_classes"], d)
        yield from self._mlp("head.box", "bbox_embed", d, 4, 3)

    def tensors(self) -> Iterator[tuple[str, np.ndarray]]:
        yield from self._backbone_tensors()
        yield from self._projector_tensors()
        yield from self._decoder_tensors()


def _write(path: Path, variant: str, weights: _Weights) -> Path:
    if path.suffix != ".tfw":
        raise ValueError("Expected an output path with a .tfw suffix")
    tensors = {}
    with atomic_tfw_output(path) as output:
        for name, value in weights.tensors():
            offset = align_up(output.tell(), 256)
            output.write(bytes(offset - output.tell()))
            output.write(memoryview(value).cast("B"))
            tensors[name] = {
                "offset": offset,
                "nbytes": value.nbytes,
                "shape": list(value.shape),
                "dtype": "f16",
            }
        size = align_up(output.tell(), TFW_PAGE_ALIGN)
        output.write(bytes(size - output.tell()))
    manifest = {
        "format": PACKER_FORMAT,
        "version": 1,
        "license": "apache-2.0",
        "variant": variant,
        "total_bytes": size,
        "config": weights.config,
        "tensors": tensors,
    }
    atomic_write_text(tfw_sidecar_path(path), json.dumps(manifest, indent=2) + "\n")
    return path


def pack_rf_detr_weights(
    checkpoint: str | Path | None = None,
    output_path: str | Path | None = None,
    *,
    variant: str = "nano",
    config: Mapping[str, Any] | None = None,
    image_size: tuple[int, int] | None = None,
    synthetic: bool = False,
    seed: int = 0,
) -> Path:
    """Pack a local safetensors file, a model directory, or an official HF model.

    With no checkpoint, download the selected variant through `huggingface_hub`.
    A local file uses its sibling `config.json` when available. `image_size`
    is the inference (height, width), independent of the stored position grid.
    Synthetic tests may override any native config field via `config`.
    """
    name = _variant(variant)
    if synthetic:
        if checkpoint is not None:
            raise ValueError("Choose either a checkpoint or synthetic RF-DETR weights")
        cfg = {**_SYNTHETIC, **(config or {})}
        if image_size is not None:
            cfg["image_height"], cfg["image_width"] = image_size
        if output_path is None:
            raise ValueError("Provide an output path for synthetic RF-DETR weights")
        return _write(Path(output_path), name, _Weights(None, set(), seed, cfg))

    from safetensors import safe_open  # type: ignore[import-not-found]

    if checkpoint is None or str(checkpoint).lower().startswith("roboflow/"):
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

        name = _variant(str(checkpoint)) if checkpoint is not None else name
        repo = f"Roboflow/rf-detr-{name}"
        checkpoint = hf_hub_download(repo, "model.safetensors")
        if config is None:
            config = json.loads(
                Path(hf_hub_download(repo, "config.json")).read_text(encoding="utf-8")
            )
    checkpoint = Path(checkpoint)
    if checkpoint.is_dir():
        checkpoint = checkpoint / "model.safetensors"
    if config is None:
        sidecar = checkpoint.with_name("config.json")
        config = (
            json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
        )
    output = (
        Path(output_path)
        if output_path is not None
        else default_cache_dir("rf_detr") / f"{name}.tfw"
    )
    with safe_open(checkpoint, framework="numpy") as source:
        original = {
            key.removeprefix("module.").removeprefix("model."): key
            for key in source.keys()
        }

        def tensor(key: str) -> np.ndarray:
            if key not in original:
                raise ValueError(f"Missing RF-DETR checkpoint tensor {key!r}")
            return source.get_tensor(original[key])

        keys = set(original)
        cfg = _official_config(name, config, tensor, keys, image_size)
        return _write(output, name, _Weights(tensor, keys, seed, cfg))
