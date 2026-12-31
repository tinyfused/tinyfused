# SPDX-License-Identifier: MIT
"""Unified weight packer for tinyfused Canary (FastConformer Encoder + Transformer Decoder).

Pure Python + NumPy (ZERO ``torch``, ``nemo_toolkit``, ``safetensors``, or ``pyyaml``
required to pack!). Reads any of:
  1. HuggingFace checkpoint directory (``model.safetensors`` or sharded index + ``config.json``)
  2. Single ``.safetensors`` file (auto-discovers sibling ``config.json`` / ``tokenizer.json``)
  3. NeMo ``.nemo`` tar archive (extracts ``model_weights.ckpt`` via allowlisted
     :class:`tinyfused_runtime.packers._tfw.TorchZip` + ``checked_strided_view``, ``model_config.yaml``,
     and SentencePiece tokenizer)
  4. Extracted NeMo directory (``model_weights.ckpt`` + ``model_config.yaml`` / ``config.json``)

Writes a single 16 KB page-aligned binary ``.tfw`` + ``.tfw.json`` sidecar shared with
CUDA via :class:`tinyfused_runtime.packers._tfw.TfwWriter` (atomic write + ``cache_is_fresh``).

Exact pack-time transforms:
  1. NeMo -> HF canonical key mapping + ``permute_for_sinusoids`` on decoder residual dim
     so NeMo ``.nemo`` and HF ``model.safetensors`` pack into bit-identical ``.tfw`` weights.
  2. FP64 BatchNorm folding into depthwise Conv1d weights AND ``depthwise_conv.bias``
     (``dw_b_folded = bn_b + (dw_b - bn_mean) * bn_scale``).
  3. Fused encoder QKV ``[3*D, D]``, decoder self-attn QKV ``[3*D, D]``, and cross-attn
     KV ``[2*D, D]`` matrices (with concatenated FP32 biases).
  4. Precomputed ``CanaryPositionalEmbedding`` (``[sin, cos] / sqrt(D)`` with NeMo
     ``max_timescale = 10000**((D-2)/D)``), Slaney 128-mel filterbank, and symmetric Hann.
  5. Optional group-32 Q8 weights for decoder matrices + FP16 / Q8 / W4FFN encoder modes.
"""

from __future__ import annotations

import json
import math
import pathlib
import re
import struct
import tarfile
import tempfile
from collections.abc import Mapping
from typing import Any

import numpy as np

from ._common import quantize_q8_g32
from ._common import quantize_q4_g32  # type: ignore[import-not-found]

from ._common import close_handles
from ._tfw import (
    TFW_TENSOR_ALIGN,
    TfwWriter,
    TorchTensor,
    TorchZip,
    cache_is_fresh,
    source_signature,
    tfw_sidecar_path,
)

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "canary-tfw-1"

CANARY_PACKER_FORMAT = "canary-tfw-1"

CANARY_LANGUAGES: dict[str, str] = {
    "bg": "Bulgarian",
    "hr": "Croatian",
    "cs": "Czech",
    "da": "Danish",
    "nl": "Dutch",
    "en": "English",
    "et": "Estonian",
    "fi": "Finnish",
    "fr": "French",
    "de": "German",
    "el": "Greek",
    "hu": "Hungarian",
    "it": "Italian",
    "lv": "Latvian",
    "lt": "Lithuanian",
    "mt": "Maltese",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "sk": "Slovak",
    "sl": "Slovenian",
    "es": "Spanish",
    "sv": "Swedish",
    "ru": "Russian",
    "uk": "Ukrainian",
}

DEFAULT_CANARY_SPECIAL_TOKENS: dict[str, int] = {
    "<unk>": 0,
    "<|nospeech|>": 1,
    "<pad>": 2,
    "<|endoftext|>": 3,
    "<|startoftranscript|>": 4,
    "<|pnc|>": 5,
    "<|nopnc|>": 6,
    "<|startofcontext|>": 7,
    "<|itn|>": 8,
    "<|noitn|>": 9,
    "<|timestamp|>": 10,
    "<|notimestamp|>": 11,
    "<|diarize|>": 12,
    "<|nodiarize|>": 13,
    "<|spkchange|>": 14,
    "<|audioseparator|>": 15,
    "<|emo:undefined|>": 16,
    "<|emo:neutral|>": 17,
    "<|emo:happy|>": 18,
    "<|emo:sad|>": 19,
    "<|emo:angry|>": 20,
    "<|unklang|>": 21,
    "<|predict_lang|>": 22,
    "<|nopredict_lang|>": 23,
    "<|bg|>": 46,
    "<|hr|>": 58,
    "<|cs|>": 59,
    "<|da|>": 60,
    "<|nl|>": 62,
    "<|en|>": 64,
    "<|et|>": 66,
    "<|fi|>": 70,
    "<|fr|>": 71,
    "<|de|>": 78,
    "<|el|>": 79,
    "<|hu|>": 89,
    "<|it|>": 99,
    "<|lv|>": 117,
    "<|lt|>": 120,
    "<|mt|>": 127,
    "<|pl|>": 150,
    "<|pt|>": 151,
    "<|ro|>": 154,
    "<|ru|>": 157,
    "<|sk|>": 167,
    "<|sl|>": 168,
    "<|es|>": 171,
    "<|sv|>": 175,
    "<|uk|>": 192,
}

_NEMO_ENC_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^encoder\.pre_encode\.conv\."), "model.encoder.subsampling.layers."),
    (re.compile(r"^encoder\.pre_encode\.out\."), "model.encoder.subsampling.linear."),
    (re.compile(r"^encoder\.pos_enc\."), "model.encoder.encode_positions."),
    (
        re.compile(r"^encoder\.layers\.(\d+)\.conv\.batch_norm\."),
        r"model.encoder.layers.\1.conv.norm.",
    ),
    (re.compile(r"^encoder\."), "model.encoder."),
    (re.compile(r"linear_([kv])"), r"\1_proj"),
    (re.compile(r"linear_out"), "o_proj"),
    (re.compile(r"linear_q"), "q_proj"),
    (re.compile(r"pos_bias_([uv])"), r"bias_\1"),
    (re.compile(r"linear_pos"), "relative_k_proj"),
)

_NEMO_DEC_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"^transf_decoder\._embedding\.token_embedding\."),
        "model.decoder.embed_tokens.",
    ),
    (
        re.compile(r"^transf_decoder\._embedding\.layer_norm\."),
        "model.decoder.embedding_layernorm.",
    ),
    (
        re.compile(r"^transf_decoder\._decoder\.final_layer_norm\."),
        "model.decoder.norm.",
    ),
    (
        re.compile(r"^transf_decoder\._decoder\.layers\.(\d+)\.layer_norm_1\."),
        r"model.decoder.layers.\1.input_layernorm.",
    ),
    (
        re.compile(r"^transf_decoder\._decoder\.layers\.(\d+)\.layer_norm_2\."),
        r"model.decoder.layers.\1.post_attention_layernorm.",
    ),
    (
        re.compile(r"^transf_decoder\._decoder\.layers\.(\d+)\.layer_norm_3\."),
        r"model.decoder.layers.\1.final_layernorm.",
    ),
    (
        re.compile(r"^transf_decoder\._decoder\.layers\.(\d+)\.first_sub_layer\."),
        r"model.decoder.layers.\1.self_attn.",
    ),
    (
        re.compile(r"^transf_decoder\._decoder\.layers\.(\d+)\.second_sub_layer\."),
        r"model.decoder.layers.\1.encoder_attn.",
    ),
    (
        re.compile(
            r"^transf_decoder\._decoder\.layers\.(\d+)\.third_sub_layer\.dense_in\."
        ),
        r"model.decoder.layers.\1.mlp.fc1.",
    ),
    (
        re.compile(
            r"^transf_decoder\._decoder\.layers\.(\d+)\.third_sub_layer\.dense_out\."
        ),
        r"model.decoder.layers.\1.mlp.fc2.",
    ),
    (re.compile(r"query_net"), "q_proj"),
    (re.compile(r"key_net"), "k_proj"),
    (re.compile(r"value_net"), "v_proj"),
    (re.compile(r"out_projection"), "o_proj"),
)

_DECODER_DIM_INPUT_SUFFIXES: tuple[str, ...] = (
    "embed_tokens.weight",
    "proj_out.weight",
    "q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "mlp.fc1.weight",
)

_DECODER_DIM_OUTPUT_SUFFIXES: tuple[str, ...] = (
    "o_proj.weight",
    "o_proj.bias",
    "mlp.fc2.weight",
    "mlp.fc2.bias",
    "norm.weight",
    "norm.bias",
)


def slaney_mel_filterbank(sample_rate: int, n_fft: int, n_mels: int) -> np.ndarray:
    """Compute the exact Slaney-normalized Mel filterbank ``[n_mels, n_fft//2 + 1]`` FP32."""
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(hz: float) -> float:
        if hz >= min_log_hz:
            return min_log_mel + math.log(hz / min_log_hz) / logstep
        return hz / f_sp

    def mel_to_hz(mels: np.ndarray) -> np.ndarray:
        hz = f_sp * mels
        log_mask = mels >= min_log_mel
        hz[log_mask] = min_log_hz * np.exp(logstep * (mels[log_mask] - min_log_mel))
        return hz

    fft_hz = np.fft.rfftfreq(int(n_fft), d=1.0 / float(sample_rate))
    edges = mel_to_hz(
        np.linspace(
            hz_to_mel(0.0), hz_to_mel(float(sample_rate) / 2.0), int(n_mels) + 2
        )
    )
    widths = np.diff(edges)
    ramps = np.subtract.outer(edges, fft_hz)
    rising = -ramps[:-2] / widths[:-1, None]
    falling = ramps[2:] / widths[1:, None]
    tri = np.minimum(rising, falling)
    # np.where, not np.maximum(0.0, tri): maximum may keep -0.0 (it does on x86 SIMD) and
    # the packed bytes must not depend on the packing host.
    weights = np.where(tri > 0.0, tri, 0.0)
    weights *= (2.0 / (edges[2:] - edges[:-2]))[:, None]
    return np.ascontiguousarray(weights, dtype=np.float32)


def canary_positional_embedding(max_pos: int, d_model: int) -> np.ndarray:
    """Compute exact ``CanaryPositionalEmbedding`` table ``[max_pos, d_model]`` FP32.

    Matches HuggingFace ``CanaryPositionalEmbedding`` and NeMo ``FixedPositionalEncoding``
    (in the concatenated ``[sin, cos]`` basis, pre-scaled by ``1 / sqrt(d_model)``).
    """
    if d_model <= 0 or (d_model % 2) != 0:
        raise ValueError(f"d_model must be a positive even integer, got {d_model}")
    half_dim = d_model // 2
    max_timescale = 10000.0 ** ((float(d_model) - 2.0) / float(d_model))
    denom = float(max(half_dim - 1, 1))
    log_inc = math.log(max_timescale) / denom
    inv_timescales = np.exp(-log_inc * np.arange(half_dim, dtype=np.float64))
    positions = np.arange(max_pos, dtype=np.float64)[:, None]
    scaled_time = positions * inv_timescales[None, :]
    table = np.concatenate([np.sin(scaled_time), np.cos(scaled_time)], axis=1)
    table /= math.sqrt(float(d_model))
    return np.ascontiguousarray(table, dtype=np.float32)


def _permute_decoder_sinusoids(arr: np.ndarray, key: str, d_model: int) -> np.ndarray:
    """Permute NeMo interleaved sin/cos decoder hidden axis to HF concatenated sin/cos."""
    perm = np.empty(d_model, dtype=np.int64)
    perm[: d_model // 2] = np.arange(0, d_model, 2, dtype=np.int64)
    perm[d_model // 2 :] = np.arange(1, d_model, 2, dtype=np.int64)
    if key.endswith(_DECODER_DIM_INPUT_SUFFIXES):
        if arr.ndim == 2 and arr.shape[1] == d_model:
            return np.ascontiguousarray(arr[:, perm])
    if key.endswith(_DECODER_DIM_OUTPUT_SUFFIXES):
        if arr.ndim >= 1 and arr.shape[0] == d_model:
            return np.ascontiguousarray(arr[perm])
    return arr


def _map_nemo_key(key: str) -> str | None:
    """Map one NeMo ``model_weights.ckpt`` state_dict key to HF canonical layout."""
    if key.startswith("preprocessor.") or key.endswith(".position_embedding.pos_enc"):
        return None
    if key.startswith("encoder."):
        out = key
        for pat, repl in _NEMO_ENC_SUBS:
            out = pat.sub(repl, out)
        return out
    if key.startswith("transf_decoder."):
        out = key
        for pat, repl in _NEMO_DEC_SUBS:
            out = pat.sub(repl, out)
        return out
    if key == "log_softmax.mlp.layer0.weight":
        return "proj_out.weight"
    if key == "log_softmax.mlp.layer0.bias":
        return "proj_out.bias"
    if key == "encoder_decoder_proj.weight":
        return "encoder_decoder_proj.weight"
    if key == "encoder_decoder_proj.bias":
        return "encoder_decoder_proj.bias"
    return key


# ---------------------------------------------------------------------------
# Zero-dependency YAML subset parser for NeMo model_config.yaml
# ---------------------------------------------------------------------------


def _parse_yaml_scalar(raw: str) -> Any:
    text = raw.strip()
    if not text or text in ("null", "Null", "NULL", "~"):
        return None
    if text in ("true", "True", "TRUE"):
        return True
    if text in ("false", "False", "FALSE"):
        return False
    if (text.startswith('"') and text.endswith('"')) or (
        text.startswith("'") and text.endswith("'")
    ):
        return text[1:-1]
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(item) for item in inner.split(",")]
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Parse indented NeMo ``model_config.yaml`` mappings without requiring PyYAML."""
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        stripped = cleaned.lstrip(" ")
        if stripped.startswith("- "):
            # Skip block list items (not needed for model dimension config)
            continue
        colon = stripped.find(":")
        if colon < 0:
            continue
        key = stripped[:colon].strip().strip('"').strip("'")
        val_str = stripped[colon + 1 :].strip()
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if not val_str:
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_yaml_scalar(val_str)
    return root


# ---------------------------------------------------------------------------
# Zero-dependency SentencePiece .model protobuf vocab extractor
# ---------------------------------------------------------------------------


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    shift = 0
    val = 0
    while pos < len(buf):
        byte = buf[pos]
        pos += 1
        val |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return val, pos
        shift += 7
    raise ValueError("Truncated varint in SentencePiece model")


def _skip_proto_field(buf: bytes, pos: int, wire_type: int) -> int:
    if wire_type == 0:
        _, pos = _read_varint(buf, pos)
        return pos
    if wire_type == 1:
        return pos + 8
    if wire_type == 2:
        length, pos = _read_varint(buf, pos)
        return pos + length
    if wire_type == 5:
        return pos + 4
    raise ValueError(f"Unsupported protobuf wire type {wire_type}")


def _extract_sentencepiece_vocab(model_bytes: bytes) -> list[str]:
    """Extract piece strings in ID order from a SentencePiece ``.model`` protobuf."""
    pieces: list[str] = []
    pos = 0
    end = len(model_bytes)
    while pos < end:
        tag, pos = _read_varint(model_bytes, pos)
        field_num = tag >> 3
        wire_type = tag & 0x7
        if field_num == 1 and wire_type == 2:
            msg_len, pos = _read_varint(model_bytes, pos)
            msg_end = pos + msg_len
            piece_str = ""
            mpos = pos
            while mpos < msg_end:
                mtag, mpos = _read_varint(model_bytes, mpos)
                mfield = mtag >> 3
                mwire = mtag & 0x7
                if mfield == 1 and mwire == 2:
                    slen, mpos = _read_varint(model_bytes, mpos)
                    piece_str = model_bytes[mpos : mpos + slen].decode(
                        "utf-8", errors="replace"
                    )
                    mpos += slen
                else:
                    mpos = _skip_proto_field(model_bytes, mpos, mwire)
            pieces.append(piece_str)
            pos = msg_end
        else:
            pos = _skip_proto_field(model_bytes, pos, wire_type)
    return pieces


def _extract_tokenizer_json_vocab(
    tok_json: Mapping[str, Any],
) -> tuple[list[str], dict[str, int]]:
    vocab_raw = tok_json.get("model", {}).get("vocab", {})
    tok_to_id: dict[str, int] = {}
    if isinstance(vocab_raw, dict):
        for piece, tid in vocab_raw.items():
            tok_to_id[str(piece)] = int(tid)
    elif isinstance(vocab_raw, list):
        for idx, item in enumerate(vocab_raw):
            piece = item[0] if isinstance(item, (list, tuple)) and item else str(item)
            tok_to_id[str(piece)] = idx
    specials: dict[str, int] = {}
    for entry in tok_json.get("added_tokens", []):
        if isinstance(entry, dict) and "content" in entry and "id" in entry:
            content = str(entry["content"])
            tid = int(entry["id"])
            tok_to_id[content] = tid
            if entry.get("special", False) or (
                content.startswith("<") and content.endswith(">")
            ):
                specials[content] = tid
    if not tok_to_id:
        return [], specials
    max_id = max(tok_to_id.values())
    vocab = [""] * (max_id + 1)
    for piece, tid in tok_to_id.items():
        if 0 <= tid <= max_id:
            vocab[tid] = piece
    return vocab, specials


# ---------------------------------------------------------------------------
# Pure-Python Safetensors & NeMo/TorchZip Tensor Source Abstraction
# ---------------------------------------------------------------------------


class _SafetensorsSource:
    """Pure-Python multi-shard ``.safetensors`` reader (zero heavy deps)."""

    def __init__(self, shard_paths: list[pathlib.Path]) -> None:
        self._handles: list[Any] = []
        self._index: dict[str, tuple[int, int, str, list[int], int, int]] = {}
        for sidx, spath in enumerate(shard_paths):
            fh = spath.open("rb")
            self._handles.append(fh)
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
            data_base = 8 + hdr_len
            for key, info in hdr.items():
                if key == "__metadata__":
                    continue
                s0, s1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                self._index[key] = (
                    sidx,
                    data_base,
                    str(info["dtype"]),
                    [int(d) for d in info["shape"]],
                    s0,
                    s1,
                )

    def keys(self) -> set[str]:
        return set(self._index.keys())

    def has(self, key: str) -> bool:
        return key in self._index

    def shape(self, key: str) -> list[int]:
        return list(self._index[key][3])

    def get_f32(self, key: str) -> np.ndarray:
        sidx, data_base, dtype, shape, s0, s1 = self._index[key]
        fh = self._handles[sidx]
        fh.seek(data_base + s0)
        raw = fh.read(s1 - s0)
        if dtype == "F32":
            return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        if dtype == "F16":
            return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
            return u16.view(np.float32).reshape(shape).copy()
        if dtype == "F64":
            return np.frombuffer(raw, dtype="<f8").astype(np.float32).reshape(shape)
        raise ValueError(f"Unsupported safetensors dtype {dtype!r} for {key!r}")

    def close(self) -> None:
        close_handles(self._handles)


class _TorchZipSource:
    """Torch-free NeMo ``model_weights.ckpt`` reader backed by :class:`TorchZip`."""

    def __init__(self, ckpt_path: pathlib.Path, *, d_dec: int | None = None) -> None:
        self._tz = TorchZip(ckpt_path)
        raw_state = self._tz.load()
        if not isinstance(raw_state, Mapping):
            self._tz.close()
            raise ValueError(f"Checkpoint {ckpt_path} did not contain a state dict")
        state_dict: Mapping[str, Any] = raw_state
        if "state_dict" in raw_state and isinstance(raw_state["state_dict"], Mapping):
            state_dict = raw_state["state_dict"]

        self._tensors: dict[str, tuple[TorchTensor, bool]] = {}
        self._is_nemo = any(
            str(k).startswith(("transf_decoder.", "encoder.pre_encode."))
            for k in state_dict
        )
        for orig_key, val in state_dict.items():
            if not isinstance(val, TorchTensor):
                continue
            key_str = str(orig_key)
            if self._is_nemo:
                mapped = _map_nemo_key(key_str)
                if mapped is None:
                    continue
                needs_perm = key_str.startswith("transf_decoder.") or (
                    key_str == "log_softmax.mlp.layer0.weight"
                )
                self._tensors[mapped] = (val, needs_perm)
            else:
                self._tensors[key_str] = (val, False)
        if d_dec is not None:
            self._d_dec = d_dec
        elif "model.decoder.embed_tokens.weight" in self._tensors:
            self._d_dec = int(
                self._tensors["model.decoder.embed_tokens.weight"][0].shape[1]
            )
        else:
            self._d_dec = 1024

    def keys(self) -> set[str]:
        return set(self._tensors.keys())

    def has(self, key: str) -> bool:
        return key in self._tensors

    def shape(self, key: str) -> list[int]:
        return [int(d) for d in self._tensors[key][0].shape]

    def get_f32(self, key: str) -> np.ndarray:
        tensor, needs_perm = self._tensors[key]
        arr = self._tz.array(tensor)
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32, copy=False)
        else:
            arr = arr.copy()
        if needs_perm:
            arr = _permute_decoder_sinusoids(arr, key, self._d_dec)
        return arr

    def close(self) -> None:
        self._tz.close()


# ---------------------------------------------------------------------------
# Config Extraction & Normalization (HF config.json OR NeMo model_config.yaml)
# ---------------------------------------------------------------------------


def _infer_canary_defaults(src: _SafetensorsSource | _TorchZipSource) -> dict[str, Any]:
    all_keys = src.keys()
    enc_ids = {int(k.split(".")[3]) for k in all_keys if k.startswith("model.encoder.layers.") and len(k.split(".")) > 4}
    dec_ids = {int(k.split(".")[3]) for k in all_keys if k.startswith("model.decoder.layers.") and len(k.split(".")) > 4}
    def shape_or(k: str, default: list[int]) -> list[int]:
        return src.shape(k) if src.has(k) else default
    enc_w1 = shape_or("model.encoder.layers.0.feed_forward1.linear1.weight", [4096, 1024])
    dec_emb = shape_or("model.decoder.embed_tokens.weight", [16384, 1024])
    dec_fc1 = shape_or("model.decoder.layers.0.mlp.fc1.weight", [4096, 1024])
    u_shape = shape_or("model.encoder.layers.0.self_attn.bias_u", [8, 128])
    sub0 = shape_or("model.encoder.subsampling.layers.0.weight", [256, 1, 3, 3])
    dw = shape_or("model.encoder.layers.0.conv.depthwise_conv.weight", [1024, 1, 9])
    h_enc = int(u_shape[0])
    d_dec = int(dec_emb[1])
    return {
        "sample_rate": 16000, "n_fft": 512, "win_length": 400, "hop_length": 160,
        "n_mels": 128, "preemph": 0.97, "subsampling_channels": int(sub0[0]),
        "subsampling_factor": 8, "enc_layers": max(enc_ids) + 1 if enc_ids else 32,
        "enc_d_model": int(enc_w1[1]), "enc_heads": h_enc, "enc_head_dim": int(u_shape[1]),
        "enc_ffn": int(enc_w1[0]), "conv_kernel_size": int(dw[-1]), "scale_input": 0,
        "has_enc_proj": 1 if src.has("encoder_decoder_proj.weight") else 0,
        "dec_layers": max(dec_ids) + 1 if dec_ids else 8, "dec_d_model": d_dec,
        "dec_heads": h_enc, "dec_head_dim": d_dec // max(1, h_enc),
        "dec_ffn": int(dec_fc1[0]), "vocab_size": int(dec_emb[0]), "max_pos": 1024,
        "pad_token_id": 2, "eos_token_id": 3, "bos_token_id": 4,
        "decoder_start_token_id": 7, "eps": 1e-5,
    }


def _apply_canary_hf_cfg(cfg: dict[str, Any], hf_cfg: Mapping[str, Any], proc_cfg: Mapping[str, Any] | None) -> None:
    ec = hf_cfg.get("encoder_config", {})
    if isinstance(ec, Mapping):
        cfg["n_mels"] = int(ec.get("num_mel_bins", cfg["n_mels"]))
        cfg["subsampling_channels"] = int(ec.get("subsampling_conv_channels", cfg["subsampling_channels"]))
        cfg["enc_layers"] = int(ec.get("num_hidden_layers", cfg["enc_layers"]))
        cfg["enc_d_model"] = int(ec.get("hidden_size", cfg["enc_d_model"]))
        cfg["enc_heads"] = int(ec.get("num_attention_heads", cfg["enc_heads"]))
        cfg["enc_head_dim"] = int(ec.get("head_dim", cfg["enc_d_model"] // max(1, cfg["enc_heads"])))
        cfg["enc_ffn"] = int(ec.get("intermediate_size", cfg["enc_ffn"]))
        cfg["conv_kernel_size"] = int(ec.get("conv_kernel_size", cfg["conv_kernel_size"]))
        cfg["scale_input"] = 1 if bool(ec.get("scale_input", False)) else 0
    dc = hf_cfg.get("decoder_config", {})
    if isinstance(dc, Mapping):
        cfg["dec_layers"] = int(dc.get("num_hidden_layers", cfg["dec_layers"]))
        cfg["dec_d_model"] = int(dc.get("hidden_size", cfg["dec_d_model"]))
        cfg["dec_heads"] = int(dc.get("num_attention_heads", cfg["dec_heads"]))
        cfg["dec_head_dim"] = int(dc.get("head_dim", cfg["dec_d_model"] // max(1, cfg["dec_heads"])))
        cfg["dec_ffn"] = int(dc.get("intermediate_size", cfg["dec_ffn"]))
        cfg["vocab_size"] = int(dc.get("vocab_size", cfg["vocab_size"]))
        cfg["max_pos"] = int(dc.get("max_position_embeddings", cfg["max_pos"]))
        for k in ("pad_token_id", "eos_token_id", "bos_token_id"):
            cfg[k] = int(dc.get(k, cfg[k]))
    for k in ("pad_token_id", "eos_token_id", "bos_token_id", "decoder_start_token_id"):
        cfg[k] = int(hf_cfg.get(k, cfg[k]))
    if proc_cfg:
        fe = proc_cfg.get("feature_extractor", proc_cfg)
        if isinstance(fe, Mapping):
            cfg["sample_rate"] = int(fe.get("sampling_rate", cfg["sample_rate"]))
            cfg["n_fft"] = int(fe.get("n_fft", cfg["n_fft"]))
            cfg["win_length"] = int(fe.get("win_length", cfg["win_length"]))
            cfg["hop_length"] = int(fe.get("hop_length", cfg["hop_length"]))
            cfg["n_mels"] = int(fe.get("feature_size", cfg["n_mels"]))
            if fe.get("preemphasis") is not None:
                cfg["preemph"] = float(fe["preemphasis"])


def _apply_canary_nemo_cfg(cfg: dict[str, Any], nemo_cfg: Mapping[str, Any]) -> None:
    pre = nemo_cfg.get("preprocessor", {})
    if isinstance(pre, Mapping):
        cfg["sample_rate"] = int(pre.get("sample_rate", cfg["sample_rate"]))
        cfg["n_fft"] = int(pre.get("n_fft", cfg["n_fft"]))
        cfg["n_mels"] = int(pre.get("features", cfg["n_mels"]))
        if "window_size" in pre:
            cfg["win_length"] = int(round(float(pre["window_size"]) * cfg["sample_rate"]))
        if "window_stride" in pre:
            cfg["hop_length"] = int(round(float(pre["window_stride"]) * cfg["sample_rate"]))
        if pre.get("preemph") is not None:
            cfg["preemph"] = float(pre["preemph"])
    enc_n = nemo_cfg.get("encoder", {})
    if isinstance(enc_n, Mapping):
        cfg["enc_layers"] = int(enc_n.get("n_layers", cfg["enc_layers"]))
        cfg["enc_d_model"] = int(enc_n.get("d_model", cfg["enc_d_model"]))
        cfg["enc_heads"] = int(enc_n.get("n_heads", cfg["enc_heads"]))
        cfg["enc_head_dim"] = cfg["enc_d_model"] // max(1, cfg["enc_heads"])
        cfg["enc_ffn"] = int(enc_n.get("d_model", cfg["enc_d_model"])) * int(enc_n.get("ff_expansion_factor", 4))
        cfg["conv_kernel_size"] = int(enc_n.get("conv_kernel_size", cfg["conv_kernel_size"]))
        cfg["subsampling_channels"] = int(enc_n.get("subsampling_conv_channels", cfg["subsampling_channels"]))
        cfg["scale_input"] = 1 if bool(enc_n.get("xscaling", False)) else 0
    dec_n = nemo_cfg.get("transf_decoder", {})
    if isinstance(dec_n, Mapping):
        cd = dec_n.get("config_dict", dec_n)
        if isinstance(cd, Mapping):
            cfg["dec_layers"] = int(cd.get("num_layers", cfg["dec_layers"]))
            cfg["dec_d_model"] = int(cd.get("hidden_size", cfg["dec_d_model"]))
            cfg["dec_heads"] = int(cd.get("num_attention_heads", cfg["dec_heads"]))
            cfg["dec_head_dim"] = cfg["dec_d_model"] // max(1, cfg["dec_heads"])
            cfg["dec_ffn"] = int(cd.get("inner_size", cfg["dec_ffn"]))
            cfg["max_pos"] = int(cd.get("max_sequence_length", cfg["max_pos"]))
    head_n = nemo_cfg.get("head", {})
    if isinstance(head_n, Mapping) and "num_classes" in head_n:
        cfg["vocab_size"] = int(head_n["num_classes"])


def _infer_config_from_sources(
    hf_cfg: Mapping[str, Any] | None,
    proc_cfg: Mapping[str, Any] | None,
    nemo_cfg: Mapping[str, Any] | None,
    src: _SafetensorsSource | _TorchZipSource,
) -> dict[str, Any]:
    cfg = _infer_canary_defaults(src)
    if hf_cfg or proc_cfg:
        _apply_canary_hf_cfg(cfg, hf_cfg or {}, proc_cfg)
    if nemo_cfg:
        _apply_canary_nemo_cfg(cfg, nemo_cfg)
    return cfg


_HF_SIDE_FILES = ("config.json", "processor_config.json", "tokenizer.json")
_CKPT_SIDE_FILES = ("model_config.yaml", "config.json", "tokenizer.json")


def _with_siblings(
    base_files: list[pathlib.Path], directory: pathlib.Path, names: tuple[str, ...]
) -> list[pathlib.Path]:
    return base_files + [p for n in names if (p := directory / n).is_file()]


def _collect_file_source(source: pathlib.Path) -> tuple[str, list[pathlib.Path]]:
    suf = source.suffix.lower()
    if suf == ".safetensors":
        return "safetensors", _with_siblings([source], source.parent, _HF_SIDE_FILES)
    if suf in (".nemo", ".tar", ".gz", ".tgz"):
        return "nemo_archive", [source]
    if suf in (".ckpt", ".pt", ".pth", ".bin"):
        return "torch_zip", _with_siblings([source], source.parent, _CKPT_SIDE_FILES)
    raise ValueError(f"Unsupported Canary checkpoint file: {source}")


def _collect_source_files(source: pathlib.Path) -> tuple[str, list[pathlib.Path]]:
    """Inspect ``source`` and return ``(kind, fingerprint_paths)``."""
    if source.is_file():
        return _collect_file_source(source)
    if not source.is_dir():
        raise FileNotFoundError(f"Canary checkpoint source not found: {source}")

    index_path = source / "model.safetensors.index.json"
    if index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        shards = sorted({source / p for p in idx.get("weight_map", {}).values()})
        return "safetensors_sharded", _with_siblings([index_path, *shards], source, _HF_SIDE_FILES)

    st_path = source / "model.safetensors"
    if st_path.is_file():
        return "safetensors", _with_siblings([st_path], source, _HF_SIDE_FILES)

    ckpt_path = source / "model_weights.ckpt"
    if ckpt_path.is_file():
        return "torch_zip", _with_siblings([ckpt_path], source, _CKPT_SIDE_FILES)

    nemo_files = sorted(source.glob("*.nemo"))
    if nemo_files:
        return "nemo_archive", [nemo_files[0]]

    raise FileNotFoundError(
        f"No model.safetensors, model_weights.ckpt, or *.nemo found in {source}"
    )


def _scan_nemo_meta(
    tar: tarfile.TarFile, members: list[tarfile.TarInfo]
) -> tuple[dict[str, Any] | None, list[str], dict[str, int]]:
    nemo_cfg: dict[str, Any] | None = None
    vocab: list[str] = []
    specials: dict[str, int] = {}
    for member in members:
        if not member.isfile():
            continue
        base = pathlib.PurePosixPath(member.name).name
        if base == "model_config.yaml":
            if (fh := tar.extractfile(member)) is not None:
                nemo_cfg = _parse_simple_yaml(fh.read().decode("utf-8"))
        elif base == "tokenizer.json":
            if (fh := tar.extractfile(member)) is not None:
                vocab, specials = _extract_tokenizer_json_vocab(json.loads(fh.read().decode("utf-8")))
    return nemo_cfg, vocab, specials


def _extract_nemo_ckpt_and_spm(
    tar: tarfile.TarFile,
    members: list[tarfile.TarInfo],
    ckpt_dest: pathlib.Path,
    vocab: list[str],
    tok_model_target: str,
) -> tuple[bool, list[str]]:
    found_ckpt = False
    for member in members:
        if not member.isfile():
            continue
        base = pathlib.PurePosixPath(member.name).name
        if base == "model_weights.ckpt":
            if (fh := tar.extractfile(member)) is not None:
                with ckpt_dest.open("wb") as out_fh:
                    while chunk := fh.read(8 * 1024 * 1024):
                        out_fh.write(chunk)
                found_ckpt = True
        elif not vocab and base.endswith(".model") and (not tok_model_target or base == tok_model_target):
            if (fh := tar.extractfile(member)) is not None:
                vocab = _extract_sentencepiece_vocab(fh.read())
    return found_ckpt, vocab


def _open_nemo_archive(
    archive_path: pathlib.Path, tmp_dir: pathlib.Path
) -> tuple[
    _TorchZipSource,
    dict[str, Any] | None,
    list[str],
    dict[str, int],
]:
    """Read ``model_weights.ckpt``, ``model_config.yaml``, and tokenizer from a ``.nemo`` tar."""
    ckpt_dest = tmp_dir / "model_weights.ckpt"
    with tarfile.open(archive_path, "r:*") as tar:
        members = tar.getmembers()
        nemo_cfg, vocab, specials = _scan_nemo_meta(tar, members)
        tok_model_target = ""
        if nemo_cfg and isinstance(nemo_cfg.get("tokenizer"), Mapping):
            tok_model_target = str(nemo_cfg["tokenizer"].get("model_path", "")).split("nemo:")[-1].lstrip("./")
        found_ckpt, vocab = _extract_nemo_ckpt_and_spm(tar, members, ckpt_dest, vocab, tok_model_target)

    if not found_ckpt:
        raise FileNotFoundError(f"Archive {archive_path} does not contain model_weights.ckpt")
    d_dec_hint: int | None = None
    if nemo_cfg and isinstance(nemo_cfg.get("transf_decoder"), Mapping):
        cd = nemo_cfg["transf_decoder"].get("config_dict", nemo_cfg["transf_decoder"])
        if isinstance(cd, Mapping) and "hidden_size" in cd:
            d_dec_hint = int(cd["hidden_size"])
    if vocab and not specials:
        specials = {p: idx for idx, p in enumerate(vocab) if p.startswith("<") and p.endswith(">")}
    return _TorchZipSource(ckpt_dest, d_dec=d_dec_hint), nemo_cfg, vocab, specials


def _load_dir_metadata(
    base_dir: pathlib.Path,
) -> tuple[
    dict[str, Any] | None,
    dict[str, Any] | None,
    dict[str, Any] | None,
    list[str],
    dict[str, int],
]:
    cfg_path = base_dir / "config.json"
    hf_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else None
    proc_path = base_dir / "processor_config.json"
    proc_cfg = json.loads(proc_path.read_text(encoding="utf-8")) if proc_path.is_file() else None
    yaml_path = base_dir / "model_config.yaml"
    nemo_cfg = _parse_simple_yaml(yaml_path.read_text(encoding="utf-8")) if yaml_path.is_file() else None
    vocab: list[str] = []
    specials: dict[str, int] = {}
    tok_path = base_dir / "tokenizer.json"
    if tok_path.is_file():
        vocab, specials = _extract_tokenizer_json_vocab(
            json.loads(tok_path.read_text(encoding="utf-8"))
        )
    else:
        sp_models = sorted(base_dir.glob("*.model"))
        if sp_models:
            vocab = _extract_sentencepiece_vocab(sp_models[0].read_bytes())
            specials = {
                piece: idx
                for idx, piece in enumerate(vocab)
                if piece.startswith("<") and piece.endswith(">")
            }
    return hf_cfg, proc_cfg, nemo_cfg, vocab, specials


def _infer_d_dec_hint(
    hf_cfg: dict[str, Any] | None, nemo_cfg: dict[str, Any] | None
) -> int | None:
    if hf_cfg and isinstance(hf_cfg.get("decoder_config"), Mapping):
        return int(hf_cfg["decoder_config"].get("hidden_size", 1024))
    if nemo_cfg and isinstance(nemo_cfg.get("transf_decoder"), Mapping):
        cd = nemo_cfg["transf_decoder"].get("config_dict", nemo_cfg["transf_decoder"])
        if isinstance(cd, Mapping) and "hidden_size" in cd:
            return int(cd["hidden_size"])
    return None


def _load_source_bundle(
    source: pathlib.Path, kind: str, fp_paths: list[pathlib.Path], tmp_dir: pathlib.Path
) -> tuple[
    _SafetensorsSource | _TorchZipSource,
    dict[str, Any] | None,
    dict[str, Any] | None,
    dict[str, Any] | None,
    list[str],
    dict[str, int],
]:
    if kind == "nemo_archive":
        src_tz, nemo_cfg, vocab, specials = _open_nemo_archive(fp_paths[0], tmp_dir)
        return src_tz, None, None, nemo_cfg, vocab, specials

    base_dir = source if source.is_dir() else source.parent
    hf_cfg, proc_cfg, nemo_cfg, vocab, specials = _load_dir_metadata(base_dir)
    if kind == "torch_zip":
        d_dec_hint = _infer_d_dec_hint(hf_cfg, nemo_cfg)
        return _TorchZipSource(fp_paths[0], d_dec=d_dec_hint), hf_cfg, proc_cfg, nemo_cfg, vocab, specials
    shard_paths = [p for p in fp_paths if p.suffix.lower() == ".safetensors"]
    return _SafetensorsSource(shard_paths), hf_cfg, proc_cfg, nemo_cfg, vocab, specials


def _canary_get_or_zeros(
    src: _SafetensorsSource | _TorchZipSource, key: str, shape: tuple[int, ...]
) -> np.ndarray:
    if src.has(key):
        return src.get_f32(key).reshape(shape)
    return np.zeros(shape, dtype=np.float32)


def _canary_put(writer: TfwWriter, name: str, arr: np.ndarray) -> int:
    return writer.write_tensor(name, arr, alignment=TFW_TENSOR_ALIGN)


def _canary_put_enc_mat(
    writer: TfwWriter,
    enc_quant: str,
    name: str,
    w_f32: np.ndarray,
    *,
    is_ffn: bool = False,
) -> None:
    if enc_quant == "w4ffn" and is_ffn:
        q4, s4 = quantize_q4_g32(w_f32)
        _canary_put(writer, name, q4)
        _canary_put(writer, name + ".s", s4)
    elif enc_quant in ("q8", "w4ffn"):
        q8, s8 = quantize_q8_g32(w_f32)
        _canary_put(writer, name, q8)
        _canary_put(writer, name + ".s", s8)
    else:
        _canary_put(writer, name, w_f32.astype(np.float16))


def _canary_put_dec_mat(
    writer: TfwWriter, include_dec_q8: bool, prefix: str, w_f32: np.ndarray
) -> None:
    _canary_put(writer, prefix + ".f16", w_f32.astype(np.float16))
    if include_dec_q8:
        q8, s8 = quantize_q8_g32(w_f32)
        _canary_put(writer, prefix + ".q8", q8)
        _canary_put(writer, prefix + ".s8", s8)


def _pack_canary_subsampling(
    src: _SafetensorsSource | _TorchZipSource,
    writer: TfwWriter,
    sub_c: int,
    d_enc: int,
) -> None:
    sub_pfx = "model.encoder.subsampling"
    for layer_idx, name, is_pw in (
        (0, "conv0", False),
        (2, "conv2", False),
        (3, "conv3", True),
        (5, "conv5", False),
        (6, "conv6", True),
    ):
        w_raw = src.get_f32(f"{sub_pfx}.layers.{layer_idx}.weight")
        w_out = w_raw.reshape(sub_c, sub_c).astype(np.float16) if is_pw else w_raw.reshape(sub_c, 9)
        _canary_put(writer, f"pre.{name}.w", w_out)
        _canary_put(
            writer,
            f"pre.{name}.b",
            _canary_get_or_zeros(src, f"{sub_pfx}.layers.{layer_idx}.bias", (sub_c,)),
        )
    _canary_put(
        writer, "pre.out.w", src.get_f32(f"{sub_pfx}.linear.weight").astype(np.float16)
    )
    _canary_put(
        writer, "pre.out.b", _canary_get_or_zeros(src, f"{sub_pfx}.linear.bias", (d_enc,))
    )


def _pack_canary_encoder(
    src: _SafetensorsSource | _TorchZipSource,
    writer: TfwWriter,
    cfg: Mapping[str, Any],
    enc_quant: str,
) -> None:
    n_enc = int(cfg["enc_layers"])
    d_enc = int(cfg["enc_d_model"])
    d_ff_enc = int(cfg["enc_ffn"])
    conv_k = int(cfg["conv_kernel_size"])
    d_dec = int(cfg["dec_d_model"])
    eps = float(cfg["eps"])

    for idx in range(n_enc):
        pfx = f"model.encoder.layers.{idx}"
        op = f"enc.L{idx}"
        for hf_nm, tfw_nm in (
            ("norm_feed_forward1", "norm_ff1"),
            ("norm_self_att", "norm_att"),
            ("norm_conv", "norm_conv"),
            ("norm_feed_forward2", "norm_ff2"),
            ("norm_out", "norm_out"),
        ):
            _canary_put(writer, f"{op}.{tfw_nm}.w", src.get_f32(f"{pfx}.{hf_nm}.weight"))
            _canary_put(writer, f"{op}.{tfw_nm}.b", src.get_f32(f"{pfx}.{hf_nm}.bias"))

        for ff_idx in (1, 2):
            _canary_put_enc_mat(
                writer,
                enc_quant,
                f"{op}.ff{ff_idx}.w1",
                src.get_f32(f"{pfx}.feed_forward{ff_idx}.linear1.weight"),
                is_ffn=True,
            )
            _canary_put(
                writer,
                f"{op}.ff{ff_idx}.b1",
                _canary_get_or_zeros(src, f"{pfx}.feed_forward{ff_idx}.linear1.bias", (d_ff_enc,)),
            )
            _canary_put_enc_mat(
                writer,
                enc_quant,
                f"{op}.ff{ff_idx}.w2",
                src.get_f32(f"{pfx}.feed_forward{ff_idx}.linear2.weight"),
                is_ffn=True,
            )
            _canary_put(
                writer,
                f"{op}.ff{ff_idx}.b2",
                _canary_get_or_zeros(src, f"{pfx}.feed_forward{ff_idx}.linear2.bias", (d_enc,)),
            )

        wq = src.get_f32(f"{pfx}.self_attn.q_proj.weight")
        wk = src.get_f32(f"{pfx}.self_attn.k_proj.weight")
        wv = src.get_f32(f"{pfx}.self_attn.v_proj.weight")
        _canary_put_enc_mat(writer, enc_quant, f"{op}.attn.qkv", np.concatenate([wq, wk, wv], axis=0))
        bq = _canary_get_or_zeros(src, f"{pfx}.self_attn.q_proj.bias", (d_enc,))
        bk = _canary_get_or_zeros(src, f"{pfx}.self_attn.k_proj.bias", (d_enc,))
        bv = _canary_get_or_zeros(src, f"{pfx}.self_attn.v_proj.bias", (d_enc,))
        _canary_put(writer, f"{op}.attn.qkv.b", np.concatenate([bq, bk, bv], axis=0))
        _canary_put(
            writer,
            f"{op}.attn.pos",
            src.get_f32(f"{pfx}.self_attn.relative_k_proj.weight").astype(np.float16),
        )
        _canary_put_enc_mat(
            writer, enc_quant, f"{op}.attn.out", src.get_f32(f"{pfx}.self_attn.o_proj.weight")
        )
        _canary_put(
            writer, f"{op}.attn.out.b", _canary_get_or_zeros(src, f"{pfx}.self_attn.o_proj.bias", (d_enc,))
        )
        _canary_put(writer, f"{op}.attn.u", src.get_f32(f"{pfx}.self_attn.bias_u"))
        _canary_put(writer, f"{op}.attn.v", src.get_f32(f"{pfx}.self_attn.bias_v"))

        _canary_put_enc_mat(
            writer,
            enc_quant,
            f"{op}.conv.pw1",
            src.get_f32(f"{pfx}.conv.pointwise_conv1.weight").reshape(2 * d_enc, d_enc),
        )
        _canary_put(
            writer,
            f"{op}.conv.pw1.b",
            _canary_get_or_zeros(src, f"{pfx}.conv.pointwise_conv1.bias", (2 * d_enc,)),
        )
        dw_w = src.get_f32(f"{pfx}.conv.depthwise_conv.weight").reshape(d_enc, conv_k).astype(np.float64)
        dw_b = _canary_get_or_zeros(src, f"{pfx}.conv.depthwise_conv.bias", (d_enc,)).astype(np.float64)
        bn_w = src.get_f32(f"{pfx}.conv.norm.weight").astype(np.float64)
        bn_b = src.get_f32(f"{pfx}.conv.norm.bias").astype(np.float64)
        bn_m = src.get_f32(f"{pfx}.conv.norm.running_mean").astype(np.float64)
        bn_var = src.get_f32(f"{pfx}.conv.norm.running_var").astype(np.float64)
        bn_scale = bn_w / np.sqrt(bn_var + eps)
        _canary_put(writer, f"{op}.conv.dw_w", (dw_w * bn_scale[:, None]).astype(np.float32))
        _canary_put(writer, f"{op}.conv.dw_b", (bn_b + (dw_b - bn_m) * bn_scale).astype(np.float32))
        _canary_put_enc_mat(
            writer,
            enc_quant,
            f"{op}.conv.pw2",
            src.get_f32(f"{pfx}.conv.pointwise_conv2.weight").reshape(d_enc, d_enc),
        )
        _canary_put(
            writer,
            f"{op}.conv.pw2.b",
            _canary_get_or_zeros(src, f"{pfx}.conv.pointwise_conv2.bias", (d_enc,)),
        )

    if int(cfg["has_enc_proj"]) != 0:
        _canary_put(
            writer, "enc.proj.w", src.get_f32("encoder_decoder_proj.weight").astype(np.float16)
        )
        _canary_put(
            writer, "enc.proj.b", _canary_get_or_zeros(src, "encoder_decoder_proj.bias", (d_dec,))
        )


def _pack_canary_decoder(
    src: _SafetensorsSource | _TorchZipSource,
    writer: TfwWriter,
    cfg: Mapping[str, Any],
    include_dec_q8: bool,
) -> None:
    n_dec = int(cfg["dec_layers"])
    d_dec = int(cfg["dec_d_model"])
    d_ff_dec = int(cfg["dec_ffn"])
    max_pos = int(cfg["max_pos"])

    embed_w = src.get_f32("model.decoder.embed_tokens.weight")
    embed_off = _canary_put(writer, "dec.embed.f16", embed_w.astype(np.float16))
    _canary_put(writer, "dec.pos_emb", canary_positional_embedding(max_pos, d_dec))
    _canary_put(writer, "dec.emb_ln.w", src.get_f32("model.decoder.embedding_layernorm.weight"))
    _canary_put(writer, "dec.emb_ln.b", src.get_f32("model.decoder.embedding_layernorm.bias"))
    _canary_put(writer, "dec.norm.w", src.get_f32("model.decoder.norm.weight"))
    _canary_put(writer, "dec.norm.b", src.get_f32("model.decoder.norm.bias"))

    if src.has("proj_out.weight"):
        proj_w = src.get_f32("proj_out.weight")
        if proj_w.shape == embed_w.shape and np.array_equal(proj_w, embed_w):
            writer.offsets["dec.proj_out.f16"] = embed_off
        else:
            _canary_put(writer, "dec.proj_out.f16", proj_w.astype(np.float16))
    else:
        proj_w = embed_w
        writer.offsets["dec.proj_out.f16"] = embed_off

    if include_dec_q8:
        q8_lm, s8_lm = quantize_q8_g32(proj_w)
        _canary_put(writer, "dec.proj_out.q8", q8_lm)
        _canary_put(writer, "dec.proj_out.s8", s8_lm)
    _canary_put(
        writer, "dec.proj_out.b", _canary_get_or_zeros(src, "proj_out.bias", (int(cfg["vocab_size"]),))
    )

    for lidx in range(n_dec):
        pfx = f"model.decoder.layers.{lidx}"
        op = f"dec.L{lidx}"

        _canary_put(writer, f"{op}.sa_ln.w", src.get_f32(f"{pfx}.input_layernorm.weight"))
        _canary_put(writer, f"{op}.sa_ln.b", src.get_f32(f"{pfx}.input_layernorm.bias"))
        sq = src.get_f32(f"{pfx}.self_attn.q_proj.weight")
        sk = src.get_f32(f"{pfx}.self_attn.k_proj.weight")
        sv = src.get_f32(f"{pfx}.self_attn.v_proj.weight")
        _canary_put_dec_mat(writer, include_dec_q8, f"{op}.sa_qkv", np.concatenate([sq, sk, sv], axis=0))
        sbq = _canary_get_or_zeros(src, f"{pfx}.self_attn.q_proj.bias", (d_dec,))
        sbk = _canary_get_or_zeros(src, f"{pfx}.self_attn.k_proj.bias", (d_dec,))
        sbv = _canary_get_or_zeros(src, f"{pfx}.self_attn.v_proj.bias", (d_dec,))
        _canary_put(writer, f"{op}.sa_qkv.b", np.concatenate([sbq, sbk, sbv], axis=0))
        _canary_put_dec_mat(writer, include_dec_q8, f"{op}.sa_out", src.get_f32(f"{pfx}.self_attn.o_proj.weight"))
        _canary_put(writer, f"{op}.sa_out.b", _canary_get_or_zeros(src, f"{pfx}.self_attn.o_proj.bias", (d_dec,)))

        _canary_put(writer, f"{op}.xa_ln.w", src.get_f32(f"{pfx}.post_attention_layernorm.weight"))
        _canary_put(writer, f"{op}.xa_ln.b", src.get_f32(f"{pfx}.post_attention_layernorm.bias"))
        _canary_put_dec_mat(writer, include_dec_q8, f"{op}.xa_q", src.get_f32(f"{pfx}.encoder_attn.q_proj.weight"))
        _canary_put(writer, f"{op}.xa_q.b", _canary_get_or_zeros(src, f"{pfx}.encoder_attn.q_proj.bias", (d_dec,)))
        xk = src.get_f32(f"{pfx}.encoder_attn.k_proj.weight")
        xv = src.get_f32(f"{pfx}.encoder_attn.v_proj.weight")
        _canary_put(writer, f"{op}.xa_kv.f16", np.concatenate([xk, xv], axis=0).astype(np.float16))
        xbk = _canary_get_or_zeros(src, f"{pfx}.encoder_attn.k_proj.bias", (d_dec,))
        xbv = _canary_get_or_zeros(src, f"{pfx}.encoder_attn.v_proj.bias", (d_dec,))
        _canary_put(writer, f"{op}.xa_kv.b", np.concatenate([xbk, xbv], axis=0))
        _canary_put_dec_mat(writer, include_dec_q8, f"{op}.xa_out", src.get_f32(f"{pfx}.encoder_attn.o_proj.weight"))
        _canary_put(writer, f"{op}.xa_out.b", _canary_get_or_zeros(src, f"{pfx}.encoder_attn.o_proj.bias", (d_dec,)))

        _canary_put(writer, f"{op}.mlp_ln.w", src.get_f32(f"{pfx}.final_layernorm.weight"))
        _canary_put(writer, f"{op}.mlp_ln.b", src.get_f32(f"{pfx}.final_layernorm.bias"))
        _canary_put_dec_mat(writer, include_dec_q8, f"{op}.fc1", src.get_f32(f"{pfx}.mlp.fc1.weight"))
        _canary_put(writer, f"{op}.fc1.b", _canary_get_or_zeros(src, f"{pfx}.mlp.fc1.bias", (d_ff_dec,)))
        _canary_put_dec_mat(writer, include_dec_q8, f"{op}.fc2", src.get_f32(f"{pfx}.mlp.fc2.weight"))
        _canary_put(writer, f"{op}.fc2.b", _canary_get_or_zeros(src, f"{pfx}.mlp.fc2.bias", (d_dec,)))


def pack_canary_weights(
    source: str | pathlib.Path,
    out_path: str | pathlib.Path,
    *,
    enc_quant: str = "fp16",
    include_dec_q8: bool = True,
    force: bool = False,
) -> pathlib.Path:
    """Pack a Canary checkpoint (HF safetensors or NeMo ``.nemo``/``.ckpt``) into ``.tfw``.

    Parameters
    ----------
    source : str | pathlib.Path
        Checkpoint directory, ``model.safetensors``, a NeMo ``.nemo`` archive, or ``model_weights.ckpt``.
    out_path : str | pathlib.Path
        Destination ``.tfw`` file path (sidecar written to ``<out_path>.json``).
    enc_quant : str
        Encoder weight quantization: ``"fp16"``, ``"q8"``, or ``"w4ffn"``.
    include_dec_q8 : bool
        When ``True``, also store group-32 INT8 decoder matrices alongside FP16 (BF12 packs
        on GPU directly from the FP16 matrices at load time).
    force : bool
        Re-pack even when :func:`cache_is_fresh` reports an up-to-date cache.
    """
    if enc_quant not in ("fp16", "q8", "w4ffn"):
        raise ValueError(
            f"Unsupported enc_quant={enc_quant!r}; expected 'fp16', 'q8', or 'w4ffn'"
        )

    src_path = pathlib.Path(source).expanduser()
    dst_path = pathlib.Path(out_path).expanduser()
    meta_path = tfw_sidecar_path(dst_path)

    kind, fp_paths = _collect_source_files(src_path)
    sig = source_signature(
        *fp_paths,
        version=f"{PACK_VERSION}:{enc_quant}:q8={int(include_dec_q8)}",
    )
    if not force and cache_is_fresh(meta_path, sig, dst_path):
        return dst_path

    with tempfile.TemporaryDirectory(prefix="tf-canary-pack-") as tmp_str:
        src, hf_cfg, proc_cfg, nemo_cfg, vocab, specials = _load_source_bundle(
            src_path, kind, fp_paths, pathlib.Path(tmp_str)
        )
        try:
            cfg = _infer_config_from_sources(hf_cfg, proc_cfg, nemo_cfg, src)
            cfg["has_dec_q8"] = 1 if include_dec_q8 else 0
            writer = TfwWriter(dst_path)
            try:
                _canary_put(
                    writer,
                    "mel_fb",
                    slaney_mel_filterbank(
                        int(cfg["sample_rate"]), int(cfg["n_fft"]), int(cfg["n_mels"])
                    ),
                )
                _canary_put(
                    writer,
                    "hann_win",
                    np.hanning(int(cfg["win_length"])).astype(np.float32),
                )
                _pack_canary_subsampling(
                    src, writer, int(cfg["subsampling_channels"]), int(cfg["enc_d_model"])
                )
                _pack_canary_encoder(src, writer, cfg, enc_quant)
                _pack_canary_decoder(src, writer, cfg, include_dec_q8)

                merged_specials = (
                    dict(specials)
                    if specials
                    else {
                        k: tid
                        for k, tid in DEFAULT_CANARY_SPECIAL_TOKENS.items()
                        if tid < int(cfg["vocab_size"])
                    }
                )
                meta: dict[str, Any] = {
                    "format": CANARY_PACKER_FORMAT,
                    "source_signature": sig,
                    "enc_quant": enc_quant,
                    "has_dec_q8": include_dec_q8,
                    "config": cfg,
                    "special_tokens": merged_specials,
                }
                if vocab:
                    meta["vocabulary"] = vocab
                writer.finish(meta)
            except BaseException:
                writer._out.__exit__(RuntimeError, RuntimeError("pack aborted"), None)
                raise
        finally:
            src.close()

    return dst_path
