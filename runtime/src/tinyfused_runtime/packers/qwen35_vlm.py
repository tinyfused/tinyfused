# SPDX-License-Identifier: MIT
"""Torch-free ``.tfw`` packer for the ``qwen35_vlm`` engine (Qwen3.5 hybrid OCR VLMs).

Covers three checkpoints that share the ``qwen3_5_text`` hybrid language model
(18 Gated DeltaNet + 6 gated full-attention layers):

- ``ATH-MaaS/OvisOCR3`` and ``datalab-to/surya-ocr-2.5``: Qwen3.5 ViT frontend
  (``vision_kind = 0``): 12 x 768 blocks, axial 2-D RoPE, bilinear learned
  position grid, 2x2 block-major patch merger.
- ``openbmb/MiniCPM-OCR-1.0``: SigLIP-SO400M frontend (``vision_kind = 1``):
  27 x 1152 blocks (head dim 72), nearest-bucket position grid, optional
  layer-6 window merger (``16x`` mode), raster 2x2 MLP merger.

Pack-time transforms (all exact up to one FP32 -> FP16 rounding):

1. ``Qwen3_5RMSNorm`` weights (input/post-attention/final/q_norm/k_norm) are
   stored as ``1 + w`` in FP32. ``linear_attn.norm`` (``RMSNormGated``) is
   stored unchanged: it multiplies by ``w``, not ``1 + w``.
2. Gated DeltaNet projections are stacked into one ``[qkv | z | b | a]``
   matrix; ``A_log`` is stored as ``-exp(A_log)`` (FP32).
3. Full-attention ``q_proj`` rows are per head ``[Q 256 | gate 256]``; they
   are de-interleaved and stacked as ``[Q | K | V | gate]``.
4. MLP ``gate_proj`` / ``up_proj`` are stacked ``[gate | up]`` for a paired
   SwiGLU GEMM.
5. The Conv3d patch embedding is summed over its two temporal taps (a still
   image repeats one frame), giving a ``[768, 3*16*16]`` matrix; the SigLIP
   Conv2d patch embedding is flattened and zero-padded to a multiple of 32.
6. Optional ``quant="q8"`` adds symmetric group-32 int8 copies (with FP16
   scales) of every language-model matrix and the tied embedding.

This module is byte-identical in ``tinyfused-metal`` and ``tinyfused-cuda``
apart from the ``tfw`` import line, so both produce identical ``.tfw`` files.
"""

from __future__ import annotations

import itertools
import json
import mmap
import os
import pathlib
import struct
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._tfw import (
    TfwWriter,
    cache_is_fresh,
    source_signature,
    tfw_sidecar_path,
)

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "tinyfused-qwen35-vlm-2"

FORMAT = "tinyfused-qwen35-vlm"
FORMAT_REVISION = 1
VISION_QWEN35 = 0
VISION_SIGLIP = 1
QUANT_MODES = ("fp16", "q8")
Q8_GROUP = 32

_ST_DTYPES: dict[str, np.dtype[Any]] = {
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "BF16": np.dtype("<u2"),
}


# ---------------------------------------------------------------------------
# Torch-free safetensors reader
# ---------------------------------------------------------------------------
class SafetensorsFile:
    """Memory-mapped reader for one ``.safetensors`` file (F32 / F16 / BF16)."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = pathlib.Path(path)
        with self.path.open("rb") as fh:
            self._mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        size = len(self._mm)
        if size < 8:
            raise ValueError(f"{self.path}: too small to be a safetensors file")
        (hlen,) = struct.unpack("<Q", self._mm[:8])
        if hlen <= 0 or 8 + hlen > size:
            raise ValueError(f"{self.path}: header length {hlen} out of bounds")
        header = json.loads(self._mm[8 : 8 + hlen].decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError(f"{self.path}: header is not a JSON object")
        header.pop("__metadata__", None)
        self._base = 8 + hlen
        self._entries: dict[str, tuple[str, tuple[int, ...], int, int]] = {}
        for name, meta in header.items():
            self._entries[name] = self._parse_entry(name, meta, size - self._base)

    def _parse_entry(
        self, name: str, meta: Any, payload: int
    ) -> tuple[str, tuple[int, ...], int, int]:
        if not isinstance(meta, dict):
            raise ValueError(f"{self.path}: tensor {name!r} entry is not an object")
        dtype = meta.get("dtype")
        if dtype not in _ST_DTYPES:
            raise ValueError(
                f"{self.path}: tensor {name!r} has unsupported dtype {dtype!r}"
            )
        shape = tuple(int(d) for d in meta.get("shape", []))
        begin, end = (int(x) for x in meta.get("data_offsets", (0, -1)))
        count = int(np.prod(shape)) if shape else 1
        if (
            begin < 0
            or end > payload
            or end - begin != count * _ST_DTYPES[dtype].itemsize
        ):
            raise ValueError(f"{self.path}: tensor {name!r} data_offsets out of bounds")
        return dtype, shape, begin, end

    def keys(self) -> list[str]:
        """Return every tensor name in the file."""
        return list(self._entries)

    def __contains__(self, name: object) -> bool:
        """Return whether ``name`` is a tensor in this file."""
        return name in self._entries

    def shape(self, name: str) -> tuple[int, ...]:
        """Return the shape recorded for ``name``."""
        return self._entries[name][1]

    def get(self, name: str) -> np.ndarray:
        """Return ``name`` as a float32 array (BF16 / F16 widened exactly)."""
        raw = self.stored(name)
        if self._entries[name][0] == "BF16":
            return (raw.astype(np.uint32) << 16).view(np.float32)
        return raw.astype(np.float32)

    def stored(self, name: str) -> np.ndarray:
        """Return the bytes of ``name`` in the file (BF16 as ``uint16``), not a copy."""
        dtype, shape, begin, end = self._entries[name]
        raw = np.frombuffer(
            self._mm,
            dtype=_ST_DTYPES[dtype],
            count=(end - begin) // _ST_DTYPES[dtype].itemsize,
            offset=self._base + begin,
        )
        return raw.reshape(shape)

    def close(self) -> None:
        """Release the memory map."""
        self._mm.close()


class TensorStore:
    """Union of one or more safetensors shards, addressed by tensor name."""

    def __init__(self, files: list[pathlib.Path]) -> None:
        if not files:
            raise FileNotFoundError("no .safetensors files given")
        self.files = [SafetensorsFile(p) for p in files]
        self._owner: dict[str, SafetensorsFile] = {}
        for f in self.files:
            for k in f.keys():
                self._owner[k] = f

    def __contains__(self, name: object) -> bool:
        """Return whether any shard holds ``name``."""
        return name in self._owner

    def get(self, name: str) -> np.ndarray:
        """Return ``name`` as float32, or raise ``KeyError`` naming the missing tensor."""
        owner = self._owner.get(name)
        if owner is None:
            raise KeyError(f"checkpoint is missing tensor {name!r}")
        return owner.get(name)

    def same(self, name: str, other: str) -> bool:
        """Return whether two tensors have the same type, shape and bytes."""
        a, b = (self._owner[n].stored(n) for n in (name, other))
        return bool(a.dtype == b.dtype and np.array_equal(a, b))

    def shape(self, name: str) -> tuple[int, ...]:
        """Return the shape of ``name``."""
        owner = self._owner.get(name)
        if owner is None:
            raise KeyError(f"checkpoint is missing tensor {name!r}")
        return owner.shape(name)

    def close(self) -> None:
        """Release every shard."""
        for f in self.files:
            f.close()


# ---------------------------------------------------------------------------
# Config parsing (one place where the HF config becomes the engine contract)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LmSpec:
    """Language-model hyperparameters taken from ``text_config``."""

    hidden: int
    layers: int
    inter: int
    vocab: int
    heads: int
    kv_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    mrope: tuple[int, int, int]
    mrope_interleaved: int
    eps: float
    lin_k_heads: int
    lin_v_heads: int
    lin_k_dim: int
    lin_v_dim: int
    conv_k: int
    layer_types: tuple[int, ...]  # 1 = full attention, 0 = Gated DeltaNet


@dataclass(frozen=True)
class VisionSpec:
    """Vision-frontend hyperparameters (both kinds share one record)."""

    kind: int
    hidden: int
    layers: int
    heads: int
    inter: int
    patch: int
    patch_k: int
    patch_k_pad: int
    pos_side: int
    rope_theta: float
    eps: float
    merge: int
    merger_in: int
    merger_hidden: int
    out_hidden: int
    insert_layer: int
    vm_inter: int
    downsample: int


def _text_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    tc = cfg.get("text_config")
    if not isinstance(tc, dict):
        raise ValueError("config.json has no text_config object")
    return tc


def parse_lm_spec(cfg: dict[str, Any]) -> LmSpec:
    """Return the language-model contract for a ``qwen3_5`` / ``minicpm_ocr`` config."""
    tc = _text_cfg(cfg)
    if not tc.get("attn_output_gate", True):
        raise ValueError(
            "full-attention layers without the sigmoid output gate are not supported"
        )
    rope = tc.get("rope_parameters") or {}
    head_dim = int(tc.get("head_dim") or tc["hidden_size"] // tc["num_attention_heads"])
    partial = float(
        rope.get("partial_rotary_factor", tc.get("partial_rotary_factor", 1.0))
    )
    section = rope.get("mrope_section")
    interleaved = int(bool(rope.get("mrope_interleaved", False))) if section else 0
    mrope = tuple(int(s) for s in section) if section else (0, 0, 0)
    if len(mrope) != 3:
        raise ValueError(f"mrope_section must have 3 entries, got {section!r}")
    n_layers = int(tc["num_hidden_layers"])
    types = tc.get("layer_types")
    if types is None:
        interval = int(tc.get("full_attention_interval", 4))
        types = [
            "full_attention" if (i + 1) % interval == 0 else "linear_attention"
            for i in range(n_layers)
        ]
    if len(types) != n_layers:
        raise ValueError("layer_types length differs from num_hidden_layers")
    return LmSpec(
        hidden=int(tc["hidden_size"]),
        layers=n_layers,
        inter=int(tc["intermediate_size"]),
        vocab=int(tc["vocab_size"]),
        heads=int(tc["num_attention_heads"]),
        kv_heads=int(tc["num_key_value_heads"]),
        head_dim=head_dim,
        rotary_dim=int(head_dim * partial),
        rope_theta=float(rope.get("rope_theta", tc.get("rope_theta", 10000.0))),
        mrope=(mrope[0], mrope[1], mrope[2]),
        mrope_interleaved=interleaved,
        eps=float(tc.get("rms_norm_eps", 1e-6)),
        lin_k_heads=int(tc["linear_num_key_heads"]),
        lin_v_heads=int(tc["linear_num_value_heads"]),
        lin_k_dim=int(tc["linear_key_head_dim"]),
        lin_v_dim=int(tc["linear_value_head_dim"]),
        conv_k=int(tc["linear_conv_kernel_dim"]),
        layer_types=tuple(1 if t == "full_attention" else 0 for t in types),
    )


def parse_vision_spec(cfg: dict[str, Any]) -> VisionSpec:
    """Return the vision-frontend contract; ``vision_kind`` follows ``model_type``."""
    vc = cfg.get("vision_config")
    if not isinstance(vc, dict):
        raise ValueError("config.json has no vision_config object")
    out_hidden = int(_text_cfg(cfg)["hidden_size"])
    if cfg.get("model_type") == "minicpm_ocr":
        hidden = int(vc["hidden_size"])
        patch = int(vc["patch_size"])
        k = 3 * patch * patch
        inter = int(vc["intermediate_size"])
        merge = 2
        mode = str(cfg.get("downsample_mode", "4x"))
        return VisionSpec(
            kind=VISION_SIGLIP,
            hidden=hidden,
            layers=int(vc["num_hidden_layers"]),
            heads=int(vc["num_attention_heads"]),
            inter=inter,
            patch=patch,
            patch_k=k,
            patch_k_pad=(k + 31) // 32 * 32,
            pos_side=int(vc["image_size"]) // patch,
            rope_theta=0.0,
            eps=float(vc.get("layer_norm_eps", 1e-6)),
            merge=merge,
            merger_in=hidden * merge * merge,
            merger_hidden=hidden * merge * merge,
            out_hidden=out_hidden,
            insert_layer=int(
                cfg["insert_layer_id"]
                if "insert_layer_id" in cfg
                else vc.get("insert_layer_id", 6)
            ),
            vm_inter=inter * merge * merge,
            downsample=16 if mode == "16x" else 4,
        )
    if vc.get("deepstack_visual_indexes"):
        raise ValueError("deepstack vision features are not supported")
    hidden = int(vc["hidden_size"])
    patch = int(vc["patch_size"])
    merge = int(vc.get("spatial_merge_size", 2))
    k = int(vc.get("in_channels", 3)) * patch * patch
    return VisionSpec(
        kind=VISION_QWEN35,
        hidden=hidden,
        layers=int(vc["depth"]),
        heads=int(vc["num_heads"]),
        inter=int(vc["intermediate_size"]),
        patch=patch,
        patch_k=k,
        patch_k_pad=(k + 31) // 32 * 32,
        pos_side=int(round(int(vc["num_position_embeddings"]) ** 0.5)),
        rope_theta=float((vc.get("rope_parameters") or {}).get("rope_theta", 10000.0)),
        eps=1e-6,
        merge=merge,
        merger_in=hidden * merge * merge,
        merger_hidden=hidden * merge * merge,
        out_hidden=int(vc.get("out_hidden_size", out_hidden)),
        insert_layer=-1,
        vm_inter=0,
        downsample=4,
    )


def _eos_ids(cfg: dict[str, Any], gen: dict[str, Any]) -> list[int]:
    raw = gen.get(
        "eos_token_id", _text_cfg(cfg).get("eos_token_id", cfg.get("eos_token_id"))
    )
    if raw is None:
        return []
    return [int(x) for x in (raw if isinstance(raw, list) else [raw])]


def manifest_config(
    cfg: dict[str, Any], gen: dict[str, Any], lm: LmSpec, vis: VisionSpec
) -> dict[str, Any]:
    """Return the flat ``config`` block the native engines read."""
    return {
        "vision_kind": vis.kind,
        "lm_hidden": lm.hidden,
        "lm_layers": lm.layers,
        "lm_inter": lm.inter,
        "lm_vocab": lm.vocab,
        "lm_heads": lm.heads,
        "lm_kv_heads": lm.kv_heads,
        "lm_head_dim": lm.head_dim,
        "lm_rotary_dim": lm.rotary_dim,
        "lm_rope_theta": lm.rope_theta,
        "mrope_t": lm.mrope[0],
        "mrope_h": lm.mrope[1],
        "mrope_w": lm.mrope[2],
        "mrope_interleaved": lm.mrope_interleaved,
        "lm_eps": lm.eps,
        "lin_k_heads": lm.lin_k_heads,
        "lin_v_heads": lm.lin_v_heads,
        "lin_k_dim": lm.lin_k_dim,
        "lin_v_dim": lm.lin_v_dim,
        "lin_conv": lm.conv_k,
        "layer_types": list(lm.layer_types),
        "vis_hidden": vis.hidden,
        "vis_layers": vis.layers,
        "vis_heads": vis.heads,
        "vis_inter": vis.inter,
        "vis_patch": vis.patch,
        "vis_patch_k": vis.patch_k,
        "vis_patch_k_pad": vis.patch_k_pad,
        "vis_pos_side": vis.pos_side,
        "vis_rope_theta": vis.rope_theta,
        "vis_eps": vis.eps,
        "vis_merge": vis.merge,
        "merger_in": vis.merger_in,
        "merger_hidden": vis.merger_hidden,
        "vis_out": vis.out_hidden,
        "insert_layer": vis.insert_layer,
        "vm_inter": vis.vm_inter,
        "downsample": vis.downsample,
        "image_token_id": int(cfg.get("image_token_id", -1)),
        "video_token_id": int(cfg.get("video_token_id", -1)),
        "vision_start_token_id": int(cfg.get("vision_start_token_id", -1)),
        "vision_end_token_id": int(cfg.get("vision_end_token_id", -1)),
        "eos_token_ids": _eos_ids(cfg, gen),
    }


# ---------------------------------------------------------------------------
# Tensor transforms
# ---------------------------------------------------------------------------
def quantize_q8_g32(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-32 int8 quantization along K: ``(int8 [N, K], fp16 scales [N, K/32])``."""
    n, k = w.shape
    if k % Q8_GROUP:
        raise ValueError(f"Q8_g32 needs K % 32 == 0, got K={k}")
    g = w.astype(np.float32).reshape(n, k // Q8_GROUP, Q8_GROUP)
    amax = np.abs(g).max(axis=-1)
    # Floor at the smallest FP16 subnormal: amax/127 below 2^-24 would round to a zero scale.
    scales = np.where(amax > 0.0, np.maximum(amax / 127.0, 2.0**-24), 1.0).astype(
        np.float16
    )
    q = np.clip(np.rint(g / scales.astype(np.float32)[..., None]), -127, 127).astype(
        np.int8
    )
    return q.reshape(n, k), scales


def fold_one_plus(w: np.ndarray) -> np.ndarray:
    """Return ``1 + w`` in FP32 (Gemma-style zero-centered RMSNorm weight)."""
    return (1.0 + w.astype(np.float64)).astype(np.float32)


def deinterleave_q_gate(
    q_proj: np.ndarray, heads: int, head_dim: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split per-head ``[Q | gate]`` rows of ``q_proj`` into ``(Q, gate)``, each ``[heads*head_dim, K]``."""
    k = q_proj.shape[1]
    blocks = q_proj.reshape(heads, 2, head_dim, k)
    return blocks[:, 0].reshape(heads * head_dim, k), blocks[:, 1].reshape(
        heads * head_dim, k
    )


def _fp16(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float16)


def _fp32(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float32)


@dataclass(frozen=True)
class Tensor:
    """One named output tensor."""

    name: str
    data: np.ndarray


def _linear(name: str, w: np.ndarray, q8: bool) -> Iterator[Tensor]:
    yield Tensor(name, _fp16(w))
    if q8:
        q, s = quantize_q8_g32(w)
        yield Tensor(f"{name}.q8", q)
        yield Tensor(f"{name}.q8s", s)


def lm_tensors(st: TensorStore, prefix: str, lm: LmSpec, q8: bool) -> Iterator[Tensor]:
    """Yield every language-model tensor in engine layout."""
    yield from _linear("lm.embed", st.get(f"{prefix}embed_tokens.weight"), q8)
    yield Tensor("lm.norm", fold_one_plus(st.get(f"{prefix}norm.weight")))
    for i in range(lm.layers):
        lp = f"{prefix}layers.{i}."
        out = f"lm.{i}."
        yield Tensor(
            out + "in_norm", fold_one_plus(st.get(lp + "input_layernorm.weight"))
        )
        yield Tensor(
            out + "post_norm",
            fold_one_plus(st.get(lp + "post_attention_layernorm.weight")),
        )
        gate_up = np.concatenate(
            [st.get(lp + "mlp.gate_proj.weight"), st.get(lp + "mlp.up_proj.weight")]
        )
        yield from _linear(out + "gate_up", gate_up, q8)
        yield from _linear(out + "down", st.get(lp + "mlp.down_proj.weight"), q8)
        if lm.layer_types[i]:
            yield from _full_attn_tensors(st, lp + "self_attn.", out, lm, q8)
        else:
            yield from _gdn_tensors(st, lp + "linear_attn.", out, lm, q8)


def _full_attn_tensors(
    st: TensorStore, lp: str, out: str, lm: LmSpec, q8: bool
) -> Iterator[Tensor]:
    q, gate = deinterleave_q_gate(st.get(lp + "q_proj.weight"), lm.heads, lm.head_dim)
    qkvg = np.concatenate(
        [q, st.get(lp + "k_proj.weight"), st.get(lp + "v_proj.weight"), gate]
    )
    yield from _linear(out + "qkvg", qkvg, q8)
    yield from _linear(out + "o_proj", st.get(lp + "o_proj.weight"), q8)
    yield Tensor(out + "q_norm", fold_one_plus(st.get(lp + "q_norm.weight")))
    yield Tensor(out + "k_norm", fold_one_plus(st.get(lp + "k_norm.weight")))


def _gdn_tensors(
    st: TensorStore, lp: str, out: str, lm: LmSpec, q8: bool
) -> Iterator[Tensor]:
    proj = np.concatenate(
        [
            st.get(lp + "in_proj_qkv.weight"),
            st.get(lp + "in_proj_z.weight"),
            st.get(lp + "in_proj_b.weight"),
            st.get(lp + "in_proj_a.weight"),
        ]
    )
    yield from _linear(out + "in_proj", proj, q8)
    yield from _linear(out + "out_proj", st.get(lp + "out_proj.weight"), q8)
    conv = st.get(lp + "conv1d.weight")
    yield Tensor(out + "conv_w", _fp32(conv.reshape(conv.shape[0], lm.conv_k)))
    a_log = st.get(lp + "A_log").astype(np.float64)
    yield Tensor(out + "neg_a", _fp32(-np.exp(a_log)))
    yield Tensor(out + "dt_bias", _fp32(st.get(lp + "dt_bias")))
    yield Tensor(out + "gnorm", _fp32(st.get(lp + "norm.weight")))


def _ln(st: TensorStore, src: str, dst: str) -> Iterator[Tensor]:
    yield Tensor(dst + "_w", _fp32(st.get(src + ".weight")))
    yield Tensor(dst + "_b", _fp32(st.get(src + ".bias")))


def _dense(st: TensorStore, src: str, dst: str) -> Iterator[Tensor]:
    yield Tensor(dst + "_w", _fp16(st.get(src + ".weight")))
    yield Tensor(dst + "_b", _fp32(st.get(src + ".bias")))


def qwen_vision_tensors(st: TensorStore, vis: VisionSpec) -> Iterator[Tensor]:
    """Yield the Qwen3.5 ViT frontend (OvisOCR3 / surya) in engine layout."""
    p = "model.visual."
    w = st.get(p + "patch_embed.proj.weight")  # [D, C, T, P, P]
    w2 = w.sum(axis=2, dtype=np.float64).reshape(w.shape[0], -1)
    pad = np.zeros((w2.shape[0], vis.patch_k_pad), dtype=np.float64)
    pad[:, : w2.shape[1]] = w2
    yield Tensor("vis.patch_w", _fp16(pad))
    yield Tensor("vis.patch_b", _fp32(st.get(p + "patch_embed.proj.bias")))
    yield Tensor("vis.pos", _fp32(st.get(p + "pos_embed.weight")))
    for j in range(vis.layers):
        bp = f"{p}blocks.{j}."
        out = f"vis.{j}."
        yield from _ln(st, bp + "norm1", out + "ln1")
        yield from _dense(st, bp + "attn.qkv", out + "qkv")
        yield from _dense(st, bp + "attn.proj", out + "proj")
        yield from _ln(st, bp + "norm2", out + "ln2")
        yield from _dense(st, bp + "mlp.linear_fc1", out + "fc1")
        yield from _dense(st, bp + "mlp.linear_fc2", out + "fc2")
    yield from _ln(st, p + "merger.norm", "vis.mg.ln")
    yield from _dense(st, p + "merger.linear_fc1", "vis.mg.fc1")
    yield from _dense(st, p + "merger.linear_fc2", "vis.mg.fc2")


def _siglip_attn(st: TensorStore, src: str, out: str) -> Iterator[Tensor]:
    names = ("q_proj", "k_proj", "v_proj")
    yield Tensor(
        out + "qkv_w",
        _fp16(np.concatenate([st.get(f"{src}{n}.weight") for n in names])),
    )
    yield Tensor(
        out + "qkv_b", _fp32(np.concatenate([st.get(f"{src}{n}.bias") for n in names]))
    )
    yield from _dense(st, src + "out_proj", out + "proj")


def siglip_vision_tensors(st: TensorStore, vis: VisionSpec) -> Iterator[Tensor]:
    """Yield the MiniCPM-OCR SigLIP frontend + window merger + MLP merger."""
    p = "model.vision_tower."
    w = st.get(p + "embeddings.patch_embedding.weight").reshape(vis.hidden, -1)
    pad = np.zeros((vis.hidden, vis.patch_k_pad), dtype=np.float32)
    pad[:, : w.shape[1]] = w
    yield Tensor("vis.patch_w", _fp16(pad))
    yield Tensor("vis.patch_b", _fp32(st.get(p + "embeddings.patch_embedding.bias")))
    yield Tensor("vis.pos", _fp32(st.get(p + "embeddings.position_embedding.weight")))
    for j in range(vis.layers):
        bp = f"{p}encoder.layers.{j}."
        out = f"vis.{j}."
        yield from _ln(st, bp + "layer_norm1", out + "ln1")
        yield from _siglip_attn(st, bp + "self_attn.", out)
        yield from _ln(st, bp + "layer_norm2", out + "ln2")
        yield from _dense(st, bp + "mlp.fc1", out + "fc1")
        yield from _dense(st, bp + "mlp.fc2", out + "fc2")
    yield from _ln(st, p + "post_layernorm", "vis.post_ln")
    vm = p + "vit_merger."
    yield from _ln(st, vm + "layer_norm1", "vis.vm.ln1")
    yield from _siglip_attn(st, vm + "self_attn.", "vis.vm.")
    yield from _ln(st, vm + "pre_norm", "vis.vm.pre")
    yield from _dense(st, vm + "linear_1", "vis.vm.fc1")
    yield from _dense(st, vm + "linear_2", "vis.vm.fc2")
    mg = "model.merger.mlp.0."
    yield from _ln(st, mg + "pre_norm", "vis.mg.ln")
    yield from _dense(st, mg + "linear_1", "vis.mg.fc1")
    yield from _dense(st, mg + "linear_2", "vis.mg.fc2")


def check_output_head(st: TensorStore, cfg: dict[str, Any]) -> None:
    """Refuse a model whose output head is not its token embedding.

    The engine computes the logits with the embedding. The weights decide, because a
    file can call the two tied and still hold a head with other values.
    """
    head, embedding = "lm_head.weight", "model.language_model.embed_tokens.weight"
    if head in st:
        if not st.same(head, embedding):
            raise ValueError(
                "The model has an output head of its own (lm_head.weight differs from "
                "the token embedding), which this engine does not support"
            )
    elif cfg.get("tie_word_embeddings") is not True:
        raise ValueError(
            "config.json does not tie the output head to the token embedding, "
            "and the file has no lm_head.weight"
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def _safetensor_files(model_dir: pathlib.Path) -> list[pathlib.Path]:
    single = model_dir / "model.safetensors"
    if single.is_file():
        return [single]
    shards = sorted(model_dir.glob("model-*-of-*.safetensors"))
    if shards:
        return shards
    # Transformers 5 names the single Qwen3.5-0.8B shard after the full filename.
    shard = model_dir / "model.safetensors-00001-of-00001.safetensors"
    if shard.is_file():
        return [shard]
    raise FileNotFoundError(f"no model.safetensors in {model_dir}")


def _read_json(path: pathlib.Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def default_model_id(model_dir: pathlib.Path) -> str:
    """Infer ``org/name`` from a Hugging Face cache path, else the directory name."""
    for part in reversed(model_dir.resolve().parts):
        if part.startswith("models--"):
            return part[len("models--") :].replace("--", "/")
    return model_dir.resolve().name


def pack_qwen35_vlm_weights(
    model_dir: str | os.PathLike[str],
    out_path: str | os.PathLike[str],
    *,
    quant: str = "fp16",
    model_id: str | None = None,
) -> pathlib.Path:
    """Pack a Qwen3.5-VL OCR checkpoint into ``out_path`` (``.tfw``) + ``.tfw.json``.

    Re-packing is skipped when the sidecar already records the same source
    signature (checkpoint name/size/mtime + packer format + ``quant``).
    """
    if quant not in QUANT_MODES:
        raise ValueError(f"quant must be one of {QUANT_MODES}, got {quant!r}")
    mdir = pathlib.Path(model_dir)
    out = pathlib.Path(out_path)
    files = _safetensor_files(mdir)
    cfg_path = mdir / "config.json"
    sig = source_signature(*files, cfg_path, version=f"{PACK_VERSION}-{quant}")
    if cache_is_fresh(tfw_sidecar_path(out), sig, out):
        return out
    cfg = _read_json(cfg_path)
    if not cfg:
        raise FileNotFoundError(f"missing or empty config.json in {mdir}")
    gen = _read_json(mdir / "generation_config.json")
    lm = parse_lm_spec(cfg)
    vis = parse_vision_spec(cfg)
    st = TensorStore(files)
    try:
        check_output_head(st, cfg)
        writer = TfwWriter(out)
        try:
            vision = (
                qwen_vision_tensors
                if vis.kind == VISION_QWEN35
                else siglip_vision_tensors
            )
            tensors: dict[str, dict[str, Any]] = {}
            for t in itertools.chain(
                lm_tensors(st, "model.language_model.", lm, quant == "q8"),
                vision(st, vis),
            ):
                off = writer.write_tensor(t.name, t.data)
                tensors[t.name] = {
                    "offset": off,
                    "nbytes": int(t.data.nbytes),
                    "dtype": str(t.data.dtype),
                    "shape": [int(d) for d in t.data.shape],
                }
        except BaseException:
            writer._out.__exit__(*sys.exc_info())  # discard the temp file
            raise
        writer.finish(
            {
                "format": FORMAT,
                "format_revision": FORMAT_REVISION,
                "arch": "qwen35_vlm",
                "model_id": model_id or default_model_id(mdir),
                "quant": quant,
                "source_signature": sig,
                "config": manifest_config(cfg, gen, lm, vis),
                "tensors": tensors,
            }
        )
    finally:
        st.close()
    return out
