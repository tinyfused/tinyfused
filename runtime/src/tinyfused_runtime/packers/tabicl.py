# SPDX-License-Identifier: MIT
"""Pack BSD-3-Clause TabICL v1 classifier checkpoints or deterministic test weights."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from ._tfw import (
    TFW_PAGE_ALIGN,
    TFW_TENSOR_ALIGN,
    align_up,
    atomic_tfw_output,
    atomic_write_text,
    load_torch_zip,
    tfw_sidecar_path,
    validate_tfw,
)

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "1"

PACKER_FORMAT = "tfw_tabicl"
_DEFAULTS = {
    "embed_dim": 128,
    "col_num_blocks": 3,
    "col_nhead": 4,
    "col_num_inds": 128,
    "row_num_blocks": 3,
    "row_nhead": 8,
    "row_num_cls": 4,
    "icl_num_blocks": 12,
    "icl_nhead": 4,
    "max_classes": 10,
    "ff_factor": 2,
    "normalize_input": 1,
    "projection_bits": 16,
    "row_rope_base": 100000.0,
}
_LIMITS = {
    "embed_dim": 1024,
    "col_num_blocks": 64,
    "col_num_inds": 4096,
    "row_num_blocks": 64,
    "row_num_cls": 32,
    "icl_num_blocks": 64,
    "max_classes": 1024,
    "ff_factor": 8,
    "icl_dim": 4096,
}


def _config(values: Mapping[str, Any]) -> dict[str, Any]:
    cfg = _DEFAULTS | {key: values[key] for key in _DEFAULTS if key in values}
    for key in _DEFAULTS.keys() - {"row_rope_base"}:
        if type(cfg[key]) is not int:
            raise ValueError(f"Invalid TabICL integer field {key}")
    if cfg["projection_bits"] not in (16, 32):
        raise ValueError("Invalid TabICL projection precision")
    d, cls = cfg["embed_dim"], cfg["row_num_cls"]
    cfg["icl_dim"] = values.get("icl_dim", d * cls)
    if type(cfg["icl_dim"]) is not int or cfg["icl_dim"] != d * cls:
        raise ValueError("TabICL icl_dim must equal embed_dim * row_num_cls")
    for key, limit in _LIMITS.items():
        if not 0 < cfg[key] <= limit:
            raise ValueError(f"Invalid TabICL configuration field {key}")
    for width, name in (
        (d, "col_nhead"),
        (d, "row_nhead"),
        (cfg["icl_dim"], "icl_nhead"),
    ):
        heads = cfg[name]
        max_width = 128 if cfg["projection_bits"] == 32 else 256
        if heads <= 0 or width % heads or width // heads > max_width:
            raise ValueError(f"Invalid TabICL attention dimensions for {name}")
    base = cfg["row_rope_base"]
    if (
        (d // cfg["row_nhead"]) % 2
        or cfg["normalize_input"] not in (0, 1)
        or type(base) not in (int, float)
        or not 1 <= base <= float(np.finfo(np.float32).max)
    ):
        raise ValueError("Invalid TabICL RoPE or normalization configuration")
    return cfg


def _schema(cfg: Mapping[str, Any]) -> Iterator[tuple[str, tuple[int, ...], str]]:
    projection = "float32" if cfg["projection_bits"] == 32 else "float16"

    def linear(
        name: str, out: int, inputs: int
    ) -> Iterator[tuple[str, tuple[int, ...], str]]:
        yield name + ".weight", (out, inputs), projection
        yield name + ".bias", (out,), "float32"

    def norm(name: str, d: int) -> Iterator[tuple[str, tuple[int, ...], str]]:
        yield name + ".weight", (d,), "float32"
        yield name + ".bias", (d,), "float32"

    def block(name: str, d: int) -> Iterator[tuple[str, tuple[int, ...], str]]:
        hidden = cfg["ff_factor"] * d
        yield name + ".attn.in_proj_weight", (3 * d, d), projection
        yield name + ".attn.in_proj_bias", (3 * d,), "float32"
        yield from linear(name + ".attn.out_proj", d, d)
        yield from linear(name + ".linear1", hidden, d)
        yield from linear(name + ".linear2", d, hidden)
        yield from norm(name + ".norm1", d)
        yield from norm(name + ".norm2", d)

    d, icl = cfg["embed_dim"], cfg["icl_dim"]
    yield from linear("col_embedder.in_linear", d, 1)
    yield from linear("col_embedder.out_w", d, d)
    yield from linear("col_embedder.out_b", d, d)
    yield from norm("col_embedder.ln_w", d)
    yield from norm("col_embedder.ln_b", d)
    for i in range(cfg["col_num_blocks"]):
        name = f"col_embedder.tf_col.blocks.{i}"
        yield name + ".ind_vectors", (cfg["col_num_inds"], d), "float32"
        yield from block(name + ".multihead_attn1", d)
        yield from block(name + ".multihead_attn2", d)
    yield "row_interactor.cls_tokens", (cfg["row_num_cls"], d), "float32"
    yield from norm("row_interactor.out_ln", d)
    for i in range(cfg["row_num_blocks"]):
        yield from block(f"row_interactor.tf_row.blocks.{i}", d)
    classes = cfg["max_classes"]
    yield "icl_predictor.y_encoder.weight", (icl, classes), "float32"
    yield "icl_predictor.y_encoder.bias", (icl,), "float32"
    yield from norm("icl_predictor.ln", icl)
    yield from linear("icl_predictor.decoder.0", 2 * icl, icl)
    yield from linear("icl_predictor.decoder.2", classes, 2 * icl)
    for i in range(cfg["icl_num_blocks"]):
        yield from block(f"icl_predictor.tf_icl.blocks.{i}", icl)


def validate_tabicl_manifest(path: str | Path) -> dict[str, Any]:
    """Validate the exact tensor schema, aligned ranges and model dimensions."""
    path = Path(path)
    return _validate_tabicl_manifest(path, validate_tfw(path))


def _validate_tabicl_manifest(path: Path, meta: dict[str, Any]) -> dict[str, Any]:
    if meta.get("format") != PACKER_FORMAT or "offsets" in meta:
        raise ValueError("Invalid TabICL manifest format")
    cfg, entries = meta.get("config"), meta.get("tensors")
    if not isinstance(cfg, dict) or not isinstance(entries, dict):
        raise ValueError("Invalid TabICL manifest")
    size = path.stat().st_size
    if type(meta.get("total_bytes")) is not int or meta["total_bytes"] != size:
        raise ValueError("TabICL manifest size does not match the weight file")
    cfg = _config(cfg)
    spans: list[tuple[int, int]] = []
    schema = list(_schema(cfg))
    if entries.keys() != {name for name, _, _ in schema}:
        raise ValueError("Invalid TabICL tensor names")
    for name, shape, dtype in schema:
        entry = entries[name]
        count = math.prod(shape) * np.dtype(dtype).itemsize
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid TabICL tensor descriptor for {name}")
        off, nbytes, dims = entry.get("offset"), entry.get("nbytes"), entry.get("shape")
        if (
            type(off) is not int
            or off % TFW_TENSOR_ALIGN
            or type(nbytes) is not int
            or nbytes != count
            or not isinstance(dims, list)
            or any(type(dim) is not int for dim in dims)
            or tuple(dims) != shape
            or entry.get("dtype") != dtype
        ):
            raise ValueError(f"Invalid TabICL tensor descriptor for {name}")
        spans.append((off, off + nbytes))
    spans.sort()
    if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
        raise ValueError("Overlapping TabICL tensors")
    return cfg


def _checkpoint(
    source: str | Path | Mapping[str, Any],
) -> tuple[Mapping[str, Any], dict[str, Any]]:
    if isinstance(source, Mapping):
        payload = source
    else:
        path = Path(source)
        if path.suffix == ".safetensors":
            from safetensors import safe_open

            with safe_open(path, framework="np") as file:
                cfg = json.loads((file.metadata() or {}).get("config", "{}"))
                return {name: file.get_tensor(name) for name in file.keys()}, cfg
        payload = load_torch_zip(path)
    if not isinstance(payload, Mapping):
        raise ValueError("Expected a mapping in the TabICL checkpoint")
    cfg = payload.get("config", {})
    state = next(
        (
            payload[key]
            for key in ("state_dict", "model_state_dict", "model")
            if key in payload
        ),
        payload,
    )
    if not isinstance(cfg, Mapping) or not isinstance(state, Mapping):
        raise ValueError("Invalid TabICL checkpoint configuration or state dictionary")
    return state, dict(cfg)


def _as_array(value: Any) -> np.ndarray[Any, Any]:
    if callable(getattr(value, "detach", None)):
        value = value.detach().cpu().float().numpy()
    return np.asarray(value)


def _write(path: str | Path, cfg: dict[str, Any], weights: Mapping[str, Any]) -> Path:
    path = Path(path)
    tensors = {}
    arrays = []
    cursor = 0
    for name, shape, dtype in _schema(cfg):
        if name not in weights:
            raise ValueError(f"Missing TabICL tensor {name}")
        array = _as_array(weights[name])
        if array.shape != shape or array.dtype.kind != "f":
            raise ValueError(f"Invalid shape or dtype for TabICL tensor {name}")
        with np.errstate(over="ignore", invalid="ignore"):
            array = np.ascontiguousarray(array, dtype=np.dtype(dtype).newbyteorder("<"))
        if not np.isfinite(array).all():
            raise ValueError(f"Nonfinite or out-of-range TabICL tensor {name}")
        cursor = align_up(cursor, TFW_TENSOR_ALIGN)
        tensors[name] = {
            "offset": cursor,
            "nbytes": array.nbytes,
            "shape": shape,
            "dtype": dtype,
        }
        arrays.append((cursor, array))
        cursor += array.nbytes
    total = align_up(cursor, TFW_PAGE_ALIGN)
    with atomic_tfw_output(path) as output:
        for offset, array in arrays:
            output.write(bytes(offset - output.tell()))
            output.write(array.data.cast("B"))
        output.write(bytes(total - output.tell()))
    atomic_write_text(
        tfw_sidecar_path(path),
        json.dumps(
            {
                "format": PACKER_FORMAT,
                "config": cfg,
                "tensors": tensors,
                "total_bytes": total,
            },
            indent=2,
        ),
    )
    return path


def pack_tabicl_weights(
    checkpoint: str | Path | Mapping[str, Any],
    output: str | Path,
    *,
    config: Mapping[str, Any] | None = None,
) -> Path:
    """Pack a TabICL v1 PyTorch ZIP, safetensors file, or in-memory state dictionary.

    Pass architecture settings for safetensors files with nonstandard dimensions
    and no JSON config metadata. Set normalize_input to 0 for preprocessed tables.
    """
    state, embedded_cfg = _checkpoint(checkpoint)
    if not isinstance(embedded_cfg, Mapping):
        raise ValueError("Invalid TabICL checkpoint configuration")
    settings = dict(embedded_cfg) | dict(config or {})
    if (
        settings.get("norm_first", True) is not True
        or settings.get("activation", "gelu") != "gelu"
        or settings.get("row_rope_interleaved", True) is not True
        or settings.get("col_affine", True) is not True
        or any(
            settings.get(key)
            for key in (
                "col_feature_group",
                "col_target_aware",
                "bias_free_ln",
                "col_ssmax",
                "icl_ssmax",
            )
        )
    ):
        raise ValueError("Expected the TabICL v1 pre-LN GELU classifier architecture")
    weights = {}
    for key, value in state.items():
        if not isinstance(key, str):
            raise ValueError("Invalid TabICL checkpoint tensor name")
        name = key.removeprefix("module.").removeprefix("_orig_mod.")
        if name in weights:
            raise ValueError(f"Duplicate TabICL checkpoint tensor {name}")
        weights[name] = value
    return _write(output, _config(settings), weights)


def pack_synthetic_tabicl(
    output: str | Path,
    *,
    config: Mapping[str, Any] | None = None,
    seed: int = 0,
) -> Path:
    """Build deterministic weights using the same schema and packing path."""
    cfg = _config(config or {})
    rng = np.random.default_rng(seed)
    weights = {}
    for name, shape, _ in _schema(cfg):
        if name.endswith((".ind_vectors", ".cls_tokens")):
            scale = 0.3
        elif len(shape) == 2:
            scale = 0.16 / math.sqrt(shape[-1])
        else:
            scale = 0.02
        value = rng.standard_normal(shape, dtype=np.float32) * np.float32(scale)
        if len(shape) == 1 and name.endswith(".weight"):
            value += 1
        weights[name] = value
    return _write(output, cfg, weights)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path)
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.synthetic == (args.checkpoint is not None):
        parser.error("Provide a checkpoint or use --synthetic")
    cfg = json.loads(args.config.read_text(encoding="utf-8")) if args.config else None
    if args.synthetic:
        pack_synthetic_tabicl(args.output, config=cfg, seed=args.seed)
    else:
        pack_tabicl_weights(args.checkpoint, args.output, config=cfg)
    print(args.output)


if __name__ == "__main__":
    main()
