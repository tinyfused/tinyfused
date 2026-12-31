# SPDX-License-Identifier: MIT
"""Write the Chronos-2 TFW layout shared by CUDA and Metal."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import IO, Any

import numpy as np
from numpy.typing import NDArray

from ._checkpoint import file_digest

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "chronos2-tfw-2"


def resolve(
    reference: str | Path, cached_snapshot: Callable[[str], Path | None]
) -> Path:
    """Resolve the checkpoint without treating a local adapter as a Hub ID."""
    local = Path(reference)
    if local.is_dir():
        return local
    cached = cached_snapshot(str(reference))
    if cached is not None:
        return cached
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=str(reference),
            allow_patterns=[
                "config.json",
                "adapter_config.json",
                "*.safetensors",
                "*.safetensors.index.json",
            ],
        )
    )


class _Weights:
    def __init__(self, source: Path, stack: ExitStack) -> None:
        self.stack = stack
        self.handles: dict[Path, Any] = {}
        index = source / "model.safetensors.index.json"
        self.shards: dict[str, Path] = {}
        self.single = source / "model.safetensors"
        self.files = [source / "config.json"]
        if index.is_file():
            mapping = json.loads(index.read_bytes())["weight_map"]
            for key, name in mapping.items():
                if Path(name).is_absolute() or ".." in Path(name).parts:
                    raise ValueError("invalid Chronos-2 shard path")
                self.shards[key] = source / name
            self.files.extend([index, *sorted(set(self.shards.values()))])
        else:
            if not self.single.is_file():
                candidates = sorted(source.glob("*.safetensors"))
                if len(candidates) != 1:
                    raise ValueError(
                        "expected one Chronos-2 checkpoint or a shard index"
                    )
                self.single = candidates[0]
            self.files.append(self.single)

    def signature(self) -> str:
        digest = hashlib.sha256(PACK_VERSION.encode())
        for path in self.files:
            digest.update(file_digest(path))
        return digest.hexdigest()

    def get(self, name: str, *shape: int) -> NDArray[np.float32]:
        from safetensors import safe_open

        path = self.shards[name] if self.shards else self.single
        if path not in self.handles:
            self.handles[path] = self.stack.enter_context(
                safe_open(str(path), framework="numpy")
            )
        value = self.handles[path].get_tensor(name)
        if shape and value.shape != shape:
            raise ValueError(f"{name} has shape {value.shape}, expected {shape}")
        return np.asarray(value, dtype=np.float32)


def _config(raw: dict[str, Any]) -> dict[str, Any]:
    cc = raw["chronos_config"]
    patch = int(cc["input_patch_size"])
    if any(
        raw.get(name, "relu") != "relu"
        for name in ("feed_forward_proj", "dense_act_fn")
    ):
        raise ValueError("Chronos-2 requires ReLU")
    if cc.get("use_reg_token") and raw.get("reg_token_id", 1) != 1:
        raise ValueError("Chronos-2 requires REG token 1")
    if patch != cc["output_patch_size"] or patch != cc["input_patch_stride"]:
        raise ValueError("Chronos-2 requires equal patch sizes and stride")
    levels = [float(q) for q in cc["quantiles"]]
    dims = {
        k: int(raw[k]) for k in ("d_model", "d_kv", "d_ff", "num_heads", "num_layers")
    }
    if (
        min(*dims.values(), patch, len(levels)) <= 0
        or dims["d_model"] != dims["d_kv"] * dims["num_heads"]
    ):
        raise ValueError("inconsistent Chronos-2 model dimensions")
    if any(
        n % 8 for n in (3 * patch, len(levels) * patch, dims["d_model"], dims["d_ff"])
    ):
        raise ValueError("Chronos-2 projections require dimensions divisible by eight")
    return {
        **dims,
        "ln_eps": float(raw.get("layer_norm_epsilon", 1e-6)),
        "rope_theta": float(raw.get("rope_theta", 10000.0)),
        "patch_size": patch,
        "context_length": int(cc["context_length"]),
        "max_output_patches": int(cc.get("max_output_patches", 1)),
        "time_encoding_scale": int(cc.get("time_encoding_scale", cc["context_length"])),
        "use_arcsinh": int(bool(cc.get("use_arcsinh"))),
        "use_reg_token": int(bool(cc.get("use_reg_token"))),
        "num_quantiles": len(levels),
        "quantiles": levels,
    }


class _Layout:
    def __init__(self, stream: IO[bytes], weights: _Weights, alignment: int) -> None:
        self.stream = stream
        self.weights = weights
        self.alignment = alignment
        self.offsets: dict[str, int] = {}

    def pad(self, alignment: int) -> None:
        self.stream.write(bytes(-self.stream.tell() % alignment))

    def put(self, name: str, value: NDArray[Any], dtype: Any = np.float16) -> None:
        self.pad(self.alignment)
        self.offsets[name] = self.stream.tell()
        self.stream.write(np.ascontiguousarray(value, dtype=dtype).tobytes())

    def projection(
        self, branch: str, tag: str, inputs: int, hidden: int, outputs: int
    ) -> None:
        prefix = branch + "_patch_embedding."
        get = self.weights.get
        self.put(tag + "_hid_w", get(prefix + "hidden_layer.weight", hidden, inputs))
        self.put(tag + "_hid_b", get(prefix + "hidden_layer.bias", hidden), np.float32)
        self.put(tag + "_out_w", get(prefix + "output_layer.weight", outputs, hidden))
        self.put(tag + "_res_w", get(prefix + "residual_layer.weight", outputs, inputs))
        bias = get(prefix + "output_layer.bias", outputs) + get(
            prefix + "residual_layer.bias", outputs
        )
        self.put(tag + "_comb_b", bias, np.float32)

    def attention(self, prefix: str, tag: str, width: int, *, group: bool) -> None:
        get = self.weights.get
        self.put(tag + "_ln_w", get(prefix + "layer_norm.weight", width), np.float32)
        q, k, v, o = (
            get(prefix + "self_attention." + key + ".weight", width, width)
            for key in "qkvo"
        )
        self.put(tag + "_qkv_w", np.concatenate((q, k, v)))
        self.put(tag + "_o_w", o)
        if group:
            # For a singleton group attention has just one possible value.
            self.put(tag + "_vo_w", o.astype(np.float64) @ v.astype(np.float64))

    def encode(self, cfg: dict[str, Any], reg_token: int) -> None:
        get = self.weights.get
        width, hidden, head = cfg["d_model"], cfg["d_ff"], cfg["d_kv"]
        exponent = np.arange(0, head, 2, dtype=np.float64) / head
        self.put("rope_inv_freq", 1.0 / (cfg["rope_theta"] ** exponent), np.float32)
        token = (
            get("shared.weight")[reg_token] if cfg["use_reg_token"] else np.zeros(width)
        )
        if token.shape != (width,):
            raise ValueError("incorrect Chronos-2 token width")
        self.put("reg_token", token, np.float32)
        self.projection("input", "in", 3 * cfg["patch_size"], hidden, width)
        for i in range(cfg["num_layers"]):
            prefix, tag = f"encoder.block.{i}.layer.", f"l{i}"
            self.attention(prefix + "0.", tag + ".t", width, group=False)
            self.attention(prefix + "1.", tag + ".g", width, group=True)
            self.put(
                tag + ".ff_ln_w", get(prefix + "2.layer_norm.weight", width), np.float32
            )
            self.put(tag + ".ff_wi_w", get(prefix + "2.mlp.wi.weight", hidden, width))
            self.put(tag + ".ff_wo_w", get(prefix + "2.mlp.wo.weight", width, hidden))
        self.put(
            "final_ln_w", get("encoder.final_layer_norm.weight", width), np.float32
        )
        self.projection(
            "output", "out", width, hidden, cfg["num_quantiles"] * cfg["patch_size"]
        )


def pack(tfw: Any, source: Path, model_id: str, output: Path, force: bool) -> Path:
    """Stream tensors to an atomic output, retaining the native v1 manifest."""
    # Chronos merges PEFT adapters into the live model during loading.
    # A cached base pack cannot represent that merged state.
    if (source / "adapter_config.json").is_file():
        raise ValueError("Chronos-2 adapters require the SDK")
    sidecar = Path(str(output) + ".json")
    with ExitStack() as stack:
        weights = _Weights(source, stack)
        signature = weights.signature()
        if not force and tfw.cache_is_fresh(sidecar, signature, output):
            return output
        raw = json.loads((source / "config.json").read_bytes())
        cfg = _config(raw)
        with tfw.atomic_tfw_output(output) as stream:
            layout = _Layout(stream, weights, tfw.TFW_TENSOR_ALIGN)
            layout.encode(cfg, int(raw.get("reg_token_id", 1)))
            layout.pad(tfw.TFW_PAGE_ALIGN)
            size = stream.tell()
    manifest = {
        "source_signature": signature,
        "format": "tfw_chronos2_v1",
        "model_id": model_id,
        "total_bytes": size,
        "config": cfg,
        "tensors": layout.offsets,
    }
    tfw.atomic_write_text(sidecar, json.dumps(manifest, indent=2))
    return output
