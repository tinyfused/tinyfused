# SPDX-License-Identifier: MIT
"""Zero-PyTorch ``.tfw`` weight packer for the ``idefics3_vlm`` engine.

Packs an ``Idefics3ForConditionalGeneration`` checkpoint (reference model:
``ibm-granite/granite-docling-258M``, Apache-2.0) into one 256-byte
tensor-aligned, 16 KB page-aligned ``.tfw`` blob plus a ``.tfw.json`` sidecar.
The bare-Metal and bare-CUDA packers are the same source modulo the package
name, so both backends read byte-identical files.

Layout (FP16 matrices, FP32 vectors):

- Vision tower (SigLIP): ``v.patch_w`` ``[D, 3*P*P]`` (Conv2d flattened
  ``c*P*P + ky*P + kx``), ``v.patch_b``, ``v.pos`` ``[N_pos, D]``, per layer
  ``v.{l}.ln1_w/b``, ``v.{l}.qkv_w`` ``[3D, D]`` + ``v.{l}.qkv_b``,
  ``v.{l}.o_w/b``, ``v.{l}.ln2_w/b``, ``v.{l}.fc1_w/b``, ``v.{l}.fc2_w/b``,
  then ``v.post_w/b``.
- Connector: ``c.proj_w`` ``[D_text, D_vis * scale_factor**2]``.
- Text decoder (Llama): ``t.embed`` ``[V, D]`` (tied LM head), per layer
  ``t.{l}.in_norm``, ``t.{l}.qkv_w`` ``[(H + 2*KV)*Dh, D]``, ``t.{l}.o_w``,
  ``t.{l}.post_norm``, ``t.{l}.gu_w`` ``[2*F, D]`` (gate rows then up rows),
  ``t.{l}.down_w``, then ``t.norm`` and ``t.rope`` ``[max_pos, Dh/2, 2]``
  (cos, sin). Every decode matrix also carries a Q8_g32 copy
  (``<name>.q8`` int8 ``[N, K]`` + ``<name>.s8`` FP16 ``[N, K/32]``).

Safetensors are read with ``mmap`` + NumPy (BF16/FP16/FP32); no torch and no
third-party safetensors package are required.
"""

from __future__ import annotations

import json
import math
import pathlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._common import (
    MmapSafetensorsReader,
    close_handles,
    make_packer_main,
    quantize_q8_g32 as _q8_g32,
)


def quantize_q8_g32(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return _q8_g32(w, zero_scale=0.0)  # type: ignore[import-not-found]
from tinyfused_runtime._rotary import unscaled_theta

from ._tfw import (
    TfwWriter,
    cache_is_fresh,
    default_cache_dir,
    source_signature,
    tfw_sidecar_path,
)

PACKER_FORMAT = "tfw_idefics3_vlm"
# Version 1 packed a model saved by Transformers 5 with the wrong rotary base.
# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "idefics3-vlm-3"

Q8_GROUP = 32

_ST_DTYPES: dict[str, tuple[str, int]] = {
    "F32": ("<f4", 4),
    "F16": ("<f2", 2),
    "BF16": ("<u2", 2),
}


class _SafetensorsReader(MmapSafetensorsReader):
    """Bounds-checked mmap reader for one ``.safetensors`` file (F32/F16/BF16)."""

    def __init__(self, path: pathlib.Path) -> None:
        super().__init__(
            path, allowed_dtypes=frozenset(_ST_DTYPES), strict_dtype_key=True
        )


class _TensorStore:
    """All ``*.safetensors`` shards of a checkpoint directory behind one key lookup."""

    def __init__(self, model_dir: pathlib.Path) -> None:
        self._readers: list[_SafetensorsReader] = []
        self._owner: dict[str, _SafetensorsReader] = {}
        try:
            for path in sorted(model_dir.glob("*.safetensors")):
                reader = _SafetensorsReader(path)
                self._readers.append(reader)
                for key in reader.entries:
                    self._owner[key] = reader
        except BaseException:
            self.close()
            raise
        if not self._readers:
            raise FileNotFoundError(f"No .safetensors files in {model_dir}")

    def close(self) -> None:
        close_handles(self._readers)

    def get(self, key: str, shape: tuple[int, ...]) -> Any:
        """Return tensor ``key`` as FP32, failing closed on a missing key or wrong shape."""
        reader = self._owner.get(key)
        if reader is None:
            raise KeyError(f"Checkpoint is missing tensor {key!r}")
        arr = reader.get_f32(key)
        if tuple(arr.shape) != shape:
            raise ValueError(
                f"Tensor {key!r} has shape {tuple(arr.shape)}, expected {shape}"
            )
        return arr


@dataclass(frozen=True)
class Idefics3Dims:
    """Validated architecture of one Idefics3 checkpoint (parsed once from ``config.json``)."""

    vis_dim: int
    vis_layers: int
    vis_heads: int
    vis_ffn: int
    vis_eps: float
    image_size: int
    patch: int
    scale_factor: int
    dim: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    ffn: int
    vocab: int
    rms_eps: float
    rope_theta: float
    max_pos: int
    image_token_id: int
    bos_id: int
    eos_id: int
    pad_id: int

    @property
    def grid(self) -> int:
        return self.image_size // self.patch

    @property
    def qkv_rows(self) -> int:
        return (self.heads + 2 * self.kv_heads) * self.head_dim

    @property
    def image_seq_len(self) -> int:
        return (self.grid // self.scale_factor) ** 2


def _int(cfg: dict[str, Any], key: str, default: int | None = None) -> int:
    value = cfg.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"config.json field {key!r} must be an integer, got {value!r}")
    return value


def _int_first(key: str, *cfgs: dict[str, Any], default: int | None = None) -> int:
    """First integer ``key`` among ``cfgs`` (top-level config before text_config)."""
    for cfg in cfgs:
        if cfg.get(key) is not None:
            return _int(cfg, key)
    if default is None:
        raise ValueError(f"config.json field {key!r} is missing")
    return default


def parse_dims(raw: dict[str, Any]) -> Idefics3Dims:
    """Parse and validate ``config.json`` of an ``idefics3`` checkpoint."""
    if raw.get("model_type") != "idefics3":
        raise ValueError(
            f"Expected model_type 'idefics3', got {raw.get('model_type')!r}"
        )
    vc = raw.get("vision_config")
    tc = raw.get("text_config")
    if not isinstance(vc, dict) or not isinstance(tc, dict):
        raise ValueError("config.json needs vision_config and text_config objects")
    if (
        vc.get("hidden_act", "gelu_pytorch_tanh") != "gelu_pytorch_tanh"
        or tc.get("hidden_act") != "silu"
    ):
        raise ValueError(
            "Only gelu_pytorch_tanh vision and silu text activations are supported"
        )
    if tc.get("attention_bias") or tc.get("mlp_bias"):
        raise ValueError("Only bias-free Llama text models are supported")
    if raw.get("tie_word_embeddings") is not True:
        raise ValueError("Only tied LM heads (tie_word_embeddings: true) are supported")
    dims = Idefics3Dims(
        vis_dim=_int(vc, "hidden_size"),
        vis_layers=_int(vc, "num_hidden_layers"),
        vis_heads=_int(vc, "num_attention_heads"),
        vis_ffn=_int(vc, "intermediate_size"),
        vis_eps=float(vc.get("layer_norm_eps", 1e-6)),
        image_size=_int(vc, "image_size"),
        patch=_int(vc, "patch_size"),
        scale_factor=_int(raw, "scale_factor", 2),
        dim=_int(tc, "hidden_size"),
        layers=_int(tc, "num_hidden_layers"),
        heads=_int(tc, "num_attention_heads"),
        kv_heads=_int(tc, "num_key_value_heads"),
        head_dim=_int(
            tc, "head_dim", _int(tc, "hidden_size") // _int(tc, "num_attention_heads")
        ),
        ffn=_int(tc, "intermediate_size"),
        vocab=_int_first("vocab_size", raw, tc),
        rms_eps=float(tc.get("rms_norm_eps", 1e-6)),
        rope_theta=unscaled_theta(tc),
        max_pos=_int(tc, "max_position_embeddings"),
        image_token_id=_int(raw, "image_token_id"),
        bos_id=_int_first("bos_token_id", raw, tc),
        eos_id=_int_first("eos_token_id", raw, tc),
        pad_id=_int_first("pad_token_id", raw, tc, default=0),
    )
    _check_dims(dims)
    return dims


def _check_dims(d: Idefics3Dims) -> None:
    rules = {
        "vision head_dim must be 64": d.vis_dim == 64 * d.vis_heads,
        "text head_dim must be 64": d.head_dim == 64 and d.dim == d.heads * d.head_dim,
        "num_attention_heads must be a multiple of num_key_value_heads": d.heads
        % d.kv_heads
        == 0,
        "text hidden/ffn sizes must be multiples of 32": d.dim % 32 == 0
        and d.ffn % 32 == 0,
        "vision hidden/ffn sizes must be multiples of 64": d.vis_dim % 64 == 0
        and d.vis_ffn % 64 == 0,
        "image_size must be a multiple of patch_size": d.image_size % d.patch == 0,
        "patch grid must be divisible by scale_factor": d.grid % d.scale_factor == 0,
        "3 * patch_size**2 must be a multiple of 8": (3 * d.patch * d.patch) % 8 == 0,
        "max_position_embeddings must be positive": d.max_pos > 0,
    }
    failed = [msg for msg, ok in rules.items() if not ok]
    if failed:
        raise ValueError("Unsupported Idefics3 geometry: " + "; ".join(failed))


def rope_table(theta: float, head_dim: int, max_pos: int) -> Any:
    """Return ``[max_pos, head_dim/2, 2]`` FP32 (cos, sin) for NeoX half-split RoPE.

    Mirrors HF Llama: FP32 ``inv_freq``, FP32 ``pos * inv_freq``; cos/sin are
    taken in FP64 and rounded once, so every host produces the same bytes.
    """
    exponent = np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim)
    inv_freq = (1.0 / np.power(float(theta), exponent)).astype(np.float32)
    pos = np.arange(max_pos, dtype=np.float32)
    ang = (pos[:, None] * inv_freq[None, :]).astype(np.float64)
    return np.stack([np.cos(ang), np.sin(ang)], axis=-1).astype(np.float32)


def _vision_tensors(store: _TensorStore, d: Idefics3Dims) -> list[tuple[str, Any]]:
    pre = "model.vision_model."
    dv, fv = d.vis_dim, d.vis_ffn
    patch_w = store.get(
        pre + "embeddings.patch_embedding.weight", (dv, 3, d.patch, d.patch)
    )
    out: list[tuple[str, Any]] = [
        ("v.patch_w", patch_w.reshape(dv, 3 * d.patch * d.patch).astype(np.float16)),
        ("v.patch_b", store.get(pre + "embeddings.patch_embedding.bias", (dv,))),
        (
            "v.pos",
            store.get(
                pre + "embeddings.position_embedding.weight", (d.grid * d.grid, dv)
            ),
        ),
    ]
    for li in range(d.vis_layers):
        lp = f"{pre}encoder.layers.{li}."
        qkv_w = [store.get(f"{lp}self_attn.{n}_proj.weight", (dv, dv)) for n in "qkv"]
        qkv_b = [store.get(f"{lp}self_attn.{n}_proj.bias", (dv,)) for n in "qkv"]
        out += [
            (f"v.{li}.ln1_w", store.get(lp + "layer_norm1.weight", (dv,))),
            (f"v.{li}.ln1_b", store.get(lp + "layer_norm1.bias", (dv,))),
            (f"v.{li}.qkv_w", np.concatenate(qkv_w, axis=0).astype(np.float16)),
            (f"v.{li}.qkv_b", np.concatenate(qkv_b, axis=0)),
            (
                f"v.{li}.o_w",
                store.get(lp + "self_attn.out_proj.weight", (dv, dv)).astype(
                    np.float16
                ),
            ),
            (f"v.{li}.o_b", store.get(lp + "self_attn.out_proj.bias", (dv,))),
            (f"v.{li}.ln2_w", store.get(lp + "layer_norm2.weight", (dv,))),
            (f"v.{li}.ln2_b", store.get(lp + "layer_norm2.bias", (dv,))),
            (
                f"v.{li}.fc1_w",
                store.get(lp + "mlp.fc1.weight", (fv, dv)).astype(np.float16),
            ),
            (f"v.{li}.fc1_b", store.get(lp + "mlp.fc1.bias", (fv,))),
            (
                f"v.{li}.fc2_w",
                store.get(lp + "mlp.fc2.weight", (dv, fv)).astype(np.float16),
            ),
            (f"v.{li}.fc2_b", store.get(lp + "mlp.fc2.bias", (dv,))),
        ]
    out += [
        ("v.post_w", store.get(pre + "post_layernorm.weight", (dv,))),
        ("v.post_b", store.get(pre + "post_layernorm.bias", (dv,))),
    ]
    return out


def _with_q8(name: str, w: Any) -> list[tuple[str, Any]]:
    q, s = quantize_q8_g32(w)
    return [(name, w.astype(np.float16)), (name + ".q8", q), (name + ".s8", s)]


def _text_tensors(store: _TensorStore, d: Idefics3Dims) -> list[tuple[str, Any]]:
    pre = "model.text_model."
    D, F, Dh = d.dim, d.ffn, d.head_dim
    out = _with_q8("t.embed", store.get(pre + "embed_tokens.weight", (d.vocab, D)))
    for li in range(d.layers):
        lp = f"{pre}layers.{li}."
        qkv = np.concatenate(
            [
                store.get(lp + "self_attn.q_proj.weight", (d.heads * Dh, D)),
                store.get(lp + "self_attn.k_proj.weight", (d.kv_heads * Dh, D)),
                store.get(lp + "self_attn.v_proj.weight", (d.kv_heads * Dh, D)),
            ],
            axis=0,
        )
        gate_up = np.concatenate(
            [
                store.get(lp + "mlp.gate_proj.weight", (F, D)),
                store.get(lp + "mlp.up_proj.weight", (F, D)),
            ],
            axis=0,
        )
        out.append((f"t.{li}.in_norm", store.get(lp + "input_layernorm.weight", (D,))))
        out += _with_q8(f"t.{li}.qkv_w", qkv)
        out += _with_q8(
            f"t.{li}.o_w", store.get(lp + "self_attn.o_proj.weight", (D, d.heads * Dh))
        )
        out.append(
            (
                f"t.{li}.post_norm",
                store.get(lp + "post_attention_layernorm.weight", (D,)),
            )
        )
        out += _with_q8(f"t.{li}.gu_w", gate_up)
        out += _with_q8(
            f"t.{li}.down_w", store.get(lp + "mlp.down_proj.weight", (D, F))
        )
    out.append(("t.norm", store.get(pre + "norm.weight", (D,))))
    out.append(("t.rope", rope_table(d.rope_theta, Dh, d.max_pos)))
    return out


def _preprocessor(model_dir: pathlib.Path, d: Idefics3Dims) -> dict[str, Any]:
    path = model_dir / "preprocessor_config.json"
    raw = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    tile = raw.get("max_image_size", {}).get("longest_edge", d.image_size)
    if tile != d.image_size:
        raise ValueError(
            f"max_image_size {tile} must equal vision image_size {d.image_size}"
        )
    return {
        "longest_edge": int(raw.get("size", {}).get("longest_edge", 4 * d.image_size)),
        "tile": int(tile),
        "resample": int(raw.get("resample", 1)),
        "rescale_factor": float(raw.get("rescale_factor", 1.0 / 255.0)),
        "image_mean": [float(v) for v in raw.get("image_mean", [0.5, 0.5, 0.5])],
        "image_std": [float(v) for v in raw.get("image_std", [0.5, 0.5, 0.5])],
        "do_image_splitting": bool(raw.get("do_image_splitting", True)),
    }


def _config_json(d: Idefics3Dims) -> dict[str, Any]:
    return {
        "vision": {
            "hidden_size": d.vis_dim,
            "num_layers": d.vis_layers,
            "num_heads": d.vis_heads,
            "ffn": d.vis_ffn,
            "ln_eps": d.vis_eps,
            "image_size": d.image_size,
            "patch_size": d.patch,
        },
        "scale_factor": d.scale_factor,
        "image_seq_len": d.image_seq_len,
        "text": {
            "hidden_size": d.dim,
            "num_layers": d.layers,
            "num_heads": d.heads,
            "num_kv_heads": d.kv_heads,
            "head_dim": d.head_dim,
            "ffn": d.ffn,
            "vocab_size": d.vocab,
            "rms_eps": d.rms_eps,
            "rope_theta": d.rope_theta,
            "max_position_embeddings": d.max_pos,
        },
        "image_token_id": d.image_token_id,
        "bos_token_id": d.bos_id,
        "eos_token_id": d.eos_id,
        "pad_token_id": d.pad_id,
    }


def resolve_model_dir(model_id_or_dir: str | pathlib.Path) -> pathlib.Path:
    """Return a local checkpoint directory, downloading a HuggingFace repo if needed."""
    path = pathlib.Path(model_id_or_dir).expanduser()
    if (path / "config.json").is_file():
        return path
    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
    except ImportError as exc:
        raise FileNotFoundError(
            f"{model_id_or_dir!r} is not a local checkpoint and huggingface_hub is not installed"
        ) from exc
    local = snapshot_download(
        repo_id=str(model_id_or_dir),
        allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"],
    )
    return pathlib.Path(local)


def _model_label(model_id_or_dir: str | pathlib.Path) -> str:
    """Repo id for hub names; only the directory name for local paths (no host paths in the sidecar)."""
    text = str(model_id_or_dir)
    path = pathlib.Path(text).expanduser()
    return path.name if path.exists() else text


def pack_idefics3_vlm_weights(
    model_id_or_dir: str | pathlib.Path,
    out_tfw_path: str | pathlib.Path,
    *,
    force: bool = False,
) -> pathlib.Path:
    """Pack an Idefics3 checkpoint into ``out_tfw_path`` (+ ``.tfw.json``); reuse a fresh cache."""
    out_tfw = pathlib.Path(out_tfw_path)
    model_dir = resolve_model_dir(model_id_or_dir)
    sources = sorted(
        p
        for pat in ("config.json", "preprocessor_config.json", "*.safetensors")
        for p in model_dir.glob(pat)
    )
    sig = source_signature(*sources, version=PACK_VERSION)
    if not force and cache_is_fresh(tfw_sidecar_path(out_tfw), sig, out_tfw):
        return out_tfw
    raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    dims = parse_dims(raw)
    meta: dict[str, Any] = {
        "format": PACKER_FORMAT,
        "arch": "idefics3",
        "model_id": _model_label(model_id_or_dir),
        "config": _config_json(dims),
        "preprocessor": _preprocessor(model_dir, dims),
        "source_signature": sig,
    }
    store = _TensorStore(model_dir)
    writer = TfwWriter(out_tfw)
    try:
        for name, arr in _vision_tensors(store, dims):
            writer.write_tensor(name, np.ascontiguousarray(arr))
        cw = store.get(
            "model.connector.modality_projection.proj.weight",
            (dims.dim, dims.vis_dim * dims.scale_factor**2),
        )
        writer.write_tensor("c.proj_w", cw.astype(np.float16))
        for name, arr in _text_tensors(store, dims):
            writer.write_tensor(name, np.ascontiguousarray(arr))
    except BaseException as exc:
        writer._out.__exit__(type(exc), exc, exc.__traceback__)  # drop the temp file
        raise
    finally:
        store.close()
    return writer.finish(meta)


main = make_packer_main(
    pack_idefics3_vlm_weights,
    description="Pack an Idefics3 checkpoint into .tfw",
    cache_subdir="idefics3_vlm",
    model_help="HuggingFace repo id or local checkpoint directory",
)


if __name__ == "__main__":
    main()
