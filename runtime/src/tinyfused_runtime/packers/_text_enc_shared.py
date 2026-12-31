# SPDX-License-Identifier: MIT
"""Shared text-encoder packer helpers used by CUDA and Metal ``text_enc.py``."""

from __future__ import annotations

import json
import math
import pathlib
import struct
import zipfile
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import IO, Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime._text_modules import activation_number

from ._common import safe_open
from ._onnx_pb import iter_fields

POS_ABS = 0
POS_MPNET = 1
POS_ROPE = 2
POS_DISENTANGLED = 3

ACT_GELU_EXACT = 0
ACT_GELU_TANH = 1
ACT_GEGLU_TANH = 1
ACT_SILU = 2
ACT_RELU = 3

POOL_CLS = 0
POOL_MEAN = 1
HEAD_RERANK = 2
HEAD_TOKEN = 3

NORM_LAYERNORM = 0
NORM_RMSNORM = 1

HEAD_STANDARD = 0
HEAD_MODERNBERT_CLS = 1
HEAD_DENSE_PROJ = 2
HEAD_LINEAR = 3
HEAD_DEBERTA_CLS = 4

SAFETENSORS_DTYPES: dict[str, tuple[np.dtype[Any], bool]] = {
    "F32": (np.dtype("<f4"), False),
    "F16": (np.dtype("<f2"), False),
    "BF16": (np.dtype("<u2"), True),
    "F64": (np.dtype("<f8"), False),
    "I64": (np.dtype("<i8"), False),
    "I32": (np.dtype("<i4"), False),
    "I16": (np.dtype("<i2"), False),
    "I8": (np.dtype("i1"), False),
    "U8": (np.dtype("u1"), False),
}

ONNX_DTYPES: dict[int, tuple[np.dtype[Any], bool]] = {
    1: (np.dtype("<f4"), False),  # FLOAT
    2: (np.dtype("<u1"), False),  # UINT8
    3: (np.dtype("i1"), False),  # INT8
    6: (np.dtype("<i4"), False),  # INT32
    7: (np.dtype("<i8"), False),  # INT64
    9: (np.dtype("?"), False),  # BOOL
    10: (np.dtype("<f2"), False),  # FLOAT16
    11: (np.dtype("<f8"), False),  # DOUBLE
    16: (np.dtype("<u2"), True),  # BFLOAT16
}

_ROOT_WEIGHTS = ("*.safetensors", "pytorch_model*.bin")
_TOKENIZER_FILES = ("tokenizer.json", "vocab.txt", "spm.model", "tokenizer.model")


def _bf16_u16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    return (raw_u16.astype(np.uint32) << 16).view(np.float32)


def _rope_inv_freq(head_dim: int, theta: float, factor: float = 1.0) -> np.ndarray:
    return (
        (1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim)))) / factor
    ).astype(np.float32)


def _spm_proto_fields(data: bytes) -> Iterator[tuple[int, int | bytes]]:
    """Yield ``(field_number, value)`` pairs from a protobuf message."""
    for num, wire, val in iter_fields(data):
        yield num, (val if wire == 0 else bytes(val))


def _compute_mpnet_rel_bucket_lut(num_buckets: int = 32, max_distance: int = 128) -> np.ndarray:
    rel_pos = np.arange(-128, 129, dtype=np.int64)
    n = -rel_pos
    hb = num_buckets // 2
    ret = (n < 0).astype(np.int64) * hb
    an = np.abs(n)
    max_exact = hb // 2
    with np.errstate(divide="ignore"):
        val_large = max_exact + (
            np.log(np.maximum(an, 1).astype(np.float32) / max_exact)
            / math.log(max_distance / max_exact)
            * (hb - max_exact)
        ).astype(np.int64)
    ret += np.where(an < max_exact, an, np.minimum(val_large, hb - 1))
    return ret.astype(np.uint8)


# ---------------------------------------------------------------------------
# Strict Zero-ONNX Protobuf Initializer Reader & Unified Weight Loader
# ---------------------------------------------------------------------------


def _pb_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    val = shift = 0
    end = len(buf)
    while True:
        if pos >= end:
            raise ValueError("Truncated protobuf varint")
        byte = buf[pos]
        pos += 1
        val |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return val, pos
        shift += 7
        if shift >= 70:
            raise ValueError("Protobuf varint exceeds 10 bytes")


def _pb_slice(buf: memoryview, pos: int, ln: int, end: int) -> tuple[memoryview, int]:
    if ln < 0 or ln > end - pos:
        raise ValueError("Truncated protobuf length-delimited field")
    return buf[pos : pos + ln], pos + ln


def _pb_skip(buf: memoryview, pos: int, wt: int) -> int:
    end = len(buf)
    if wt == 0:
        _, pos = _pb_varint(buf, pos)
        return pos
    if wt == 1:
        if end - pos < 8:
            raise ValueError("Truncated protobuf fixed64 field")
        return pos + 8
    if wt == 2:
        ln, pos = _pb_varint(buf, pos)
        _, pos = _pb_slice(buf, pos, ln, end)
        return pos
    if wt == 5:
        if end - pos < 4:
            raise ValueError("Truncated protobuf fixed32 field")
        return pos + 4
    raise ValueError(f"Unsupported protobuf wire type: {wt}")


def _pb_parse_kv(buf: memoryview) -> tuple[str, str]:
    key, val, pos, end = "", "", 0, len(buf)
    while pos < end:
        tag, pos = _pb_varint(buf, pos)
        field, wt = tag >> 3, tag & 7
        if wt == 2 and field in (1, 2):
            ln, pos = _pb_varint(buf, pos)
            payload, pos = _pb_slice(buf, pos, ln, end)
            txt = bytes(payload).decode("utf-8")
            if field == 1:
                key = txt
            else:
                val = txt
        else:
            pos = _pb_skip(buf, pos, wt)
    return key, val


def _pb_apply_tensor_len_field(field: int, payload: memoryview, meta: dict[str, Any]) -> None:
    if field == 1:
        pos, end = 0, len(payload)
        while pos < end:
            dim_val, pos = _pb_varint(payload, pos)
            meta["dims"].append(dim_val)
    elif field == 4:
        meta["float_data"].extend(np.frombuffer(payload, dtype=np.dtype("<f4")).tolist())
    elif field == 8:
        meta["name"] = bytes(payload).decode("utf-8")
    elif field == 9:
        meta["raw_data"] = bytes(payload)
    elif field == 13:
        ek, ev = _pb_parse_kv(payload)
        meta["ext"][ek] = ev


def _pb_parse_tensor_meta(buf: memoryview) -> tuple[str, dict[str, Any]]:
    meta: dict[str, Any] = {
        "dims": [], "data_type": 0, "name": "", "raw_data": b"",
        "float_data": [], "ext": {}, "data_location": 0,
    }
    pos, end = 0, len(buf)
    while pos < end:
        tag, pos = _pb_varint(buf, pos)
        field, wt = tag >> 3, tag & 7
        if wt == 2:
            ln, pos = _pb_varint(buf, pos)
            payload, pos = _pb_slice(buf, pos, ln, end)
            _pb_apply_tensor_len_field(field, payload, meta)
        elif wt == 0 and field in (1, 2, 14):
            val, pos = _pb_varint(buf, pos)
            if field == 1:
                meta["dims"].append(val)
            elif field == 2:
                meta["data_type"] = val
            else:
                meta["data_location"] = val
        elif field == 4 and wt == 5:
            if end - pos < 4:
                raise ValueError("Truncated protobuf float32 field")
            meta["float_data"].append(struct.unpack_from("<f", buf, pos)[0])
            pos += 4
        else:
            pos = _pb_skip(buf, pos, wt)
    name = meta.pop("name")
    meta["dims"] = tuple(meta["dims"])
    return name, meta


def _parse_onnx_graph_initializers(gslice: memoryview, out: dict[str, dict[str, Any]]) -> None:
    gpos, gend = 0, len(gslice)
    while gpos < gend:
        tag, gpos = _pb_varint(gslice, gpos)
        field, wt = tag >> 3, tag & 7
        if field == 0:
            raise ValueError("Invalid protobuf field number 0")
        if field == 5 and wt == 2:
            ln, gpos = _pb_varint(gslice, gpos)
            tslice, gpos = _pb_slice(gslice, gpos, ln, gend)
            name, meta = _pb_parse_tensor_meta(tslice)
            if name:
                if name in out:
                    raise ValueError(f"Duplicate ONNX initializer name: {name!r}")
                out[name] = meta
        else:
            gpos = _pb_skip(gslice, gpos, wt)


def _parse_onnx_initializers(onnx_path: pathlib.Path) -> dict[str, dict[str, Any]]:
    mv = memoryview(onnx_path.read_bytes())
    pos, end, graph_slices = 0, len(mv), []
    while pos < end:
        tag, pos = _pb_varint(mv, pos)
        field, wt = tag >> 3, tag & 7
        if field == 0:
            raise ValueError("Invalid protobuf field number 0")
        if field == 7 and wt == 2:
            ln, pos = _pb_varint(mv, pos)
            gslice, pos = _pb_slice(mv, pos, ln, end)
            graph_slices.append(gslice)
        else:
            pos = _pb_skip(mv, pos, wt)
    if not graph_slices:
        raise ValueError(f"ONNX file has no GraphProto: {onnx_path}")
    out: dict[str, dict[str, Any]] = {}
    for gslice in graph_slices:
        _parse_onnx_graph_initializers(gslice, out)
    return out


class WeightLoaderIndexMixin:
    """Shared ``keys()`` / ``has()`` dispatch across safetensors, ONNX, torch legacy, and TorchZip."""

    _mode_attr: str = "_mode"
    _sf_attr: str = "_sf_map"
    _onnx_attr: str = "_onnx_inits"

    def _active_index(self) -> Any:
        mode = getattr(self, self._mode_attr)
        if mode == "safetensors":
            return getattr(self, self._sf_attr)
        if mode == "onnx":
            return getattr(self, self._onnx_attr)
        if mode == "pytorch_legacy":
            return self._pt_sd
        return self._bin_descs

    def keys(self) -> list[str]:
        idx = self._active_index()
        return list(idx.keys()) if idx is not None else []

    def has(self, key: str) -> bool:
        idx = self._active_index()
        return idx is not None and key in idx


class TextEncWeightLoader(WeightLoaderIndexMixin):
    """Unified zero-torch, zero-onnx tensor loader for `.safetensors`, `.bin`, and `.onnx`."""

    _torch_zip_cls: type[Any] | None = None
    _torch_tensor_cls: type[Any] | None = None

    def __init__(self, model_dir: pathlib.Path) -> None:
        self.model_dir = model_dir
        self._mode = "safetensors"
        self._sf_map: dict[str, pathlib.Path] = {}
        self._sf_handles: dict[pathlib.Path, Any] = {}
        self._sf_headers: dict[pathlib.Path, tuple[int, dict[str, Any]]] = {}
        self._sf_raw_files: dict[pathlib.Path, IO[bytes]] = {}
        self._torch: Any = None
        self._bin_descs: dict[str, Any] = {}
        self._pt_sd: dict[str, Any] | None = None
        self._onnx_path: pathlib.Path | None = None
        self._onnx_inits: dict[str, dict[str, Any]] = {}
        self._onnx_ext_files: dict[pathlib.Path, IO[bytes]] = {}
        self.consumed: set[str] = set()
        self._discover_sources(model_dir)

    @property
    def mode(self) -> str:
        return self._mode

    def _discover_sources(self, model_dir: pathlib.Path) -> None:
        sf_idx, sf_single, bin_single = (
            model_dir / "model.safetensors.index.json",
            model_dir / "model.safetensors",
            model_dir / "pytorch_model.bin",
        )
        onnx_fp16, onnx_fp32 = model_dir / "onnx" / "model_fp16.onnx", model_dir / "onnx" / "model.onnx"
        if sf_idx.exists():
            wm = json.loads(sf_idx.read_text(encoding="utf-8"))["weight_map"]
            for k, fn in wm.items():
                self._sf_map[k] = model_dir / fn
        elif sf_single.exists():
            self._index_safetensors_file(sf_single)
        elif bin_single.exists():
            self._load_pytorch_bin(bin_single)
        elif (cands := sorted(model_dir.glob("*.safetensors"))):
            for cand in cands:
                self._index_safetensors_file(cand)
        elif onnx_fp16.exists() or onnx_fp32.exists():
            self._mode = "onnx"
            self._onnx_path = onnx_fp16 if onnx_fp16.exists() else onnx_fp32
            self._onnx_inits = _parse_onnx_initializers(self._onnx_path)
        else:
            raise FileNotFoundError(
                f"No .safetensors, pytorch_model.bin, or onnx/model*.onnx found in {model_dir}"
            )

    def _load_pytorch_bin(self, bin_single: pathlib.Path) -> None:
        self._mode = "pytorch_bin"
        try:
            if self._torch_zip_cls is None or self._torch_tensor_cls is None:
                raise RuntimeError("TorchZip backend classes are not configured")
            self._torch = self._torch_zip_cls(bin_single)
            obj = self._torch.load()
            if isinstance(obj, dict):
                for k, val in obj.items():
                    if isinstance(val, self._torch_tensor_cls):
                        self._bin_descs[k] = val
        except zipfile.BadZipFile:
            import torch  # type: ignore[import-not-found]

            self._mode = "pytorch_legacy"
            self._torch = None
            self._pt_sd = torch.load(str(bin_single), map_location="cpu", weights_only=True)

    def _read_sf_header(self, path: pathlib.Path) -> tuple[int, dict[str, Any]]:
        if path not in self._sf_headers:
            with path.open("rb") as fh:
                hdr_len = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
            self._sf_headers[path] = (8 + hdr_len, hdr)
        return self._sf_headers[path]

    def _index_safetensors_file(self, path: pathlib.Path) -> None:
        _, hdr = self._read_sf_header(path)
        for k in hdr:
            if k != "__metadata__":
                self._sf_map[k] = path

    def __enter__(self) -> TextEncWeightLoader:
        return self

    def __exit__(self, *exc: object) -> None:
        for h in self._sf_handles.values():
            h.__exit__(None, None, None)
        self._sf_handles.clear()
        for fh in (*self._sf_raw_files.values(), *self._onnx_ext_files.values()):
            fh.close()
        self._sf_raw_files.clear()
        self._onnx_ext_files.clear()
        if self._torch is not None:
            self._torch.close()
            self._torch = None
        self._pt_sd = None

    def _get_sf_raw(self, path: pathlib.Path, key: str) -> np.ndarray:
        data_base, hdr = self._read_sf_header(path)
        entry = hdr[key]
        dt_str = str(entry["dtype"])
        if dt_str not in SAFETENSORS_DTYPES:
            raise TypeError(f"Unsupported safetensors dtype {dt_str!r} for {key}")
        np_dt, is_bf16 = SAFETENSORS_DTYPES[dt_str]
        start, end = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
        fh = self._sf_raw_files.get(path)
        if fh is None:
            fh = path.open("rb")
            self._sf_raw_files[path] = fh
        fh.seek(data_base + start)
        arr = np.frombuffer(fh.read(end - start), dtype=np_dt).reshape(tuple(entry["shape"]))
        return _bf16_u16_to_f32(arr) if is_bf16 else arr.copy()

    def _get_onnx_tensor(self, key: str) -> np.ndarray:
        meta = self._onnx_inits[key]
        dt_code = int(meta["data_type"])
        if dt_code not in ONNX_DTYPES:
            raise TypeError(f"Unsupported ONNX data_type {dt_code} for {key}")
        np_dt, is_bf16 = ONNX_DTYPES[dt_code]
        dims = tuple(meta["dims"])
        ext = meta["ext"]
        if int(meta["data_location"]) == 1 or ext.get("location"):
            if self._onnx_path is None:
                raise RuntimeError("ONNX path not initialized")
            loc = self._onnx_path.parent / ext["location"]
            fh = self._onnx_ext_files.get(loc)
            if fh is None:
                fh = loc.open("rb")
                self._onnx_ext_files[loc] = fh
            off = int(ext.get("offset", "0"))
            length = int(ext.get("length", "0")) or math.prod(int(d) for d in dims) * np_dt.itemsize
            fh.seek(off)
            arr = np.frombuffer(fh.read(length), dtype=np_dt).reshape(dims)
        elif meta["raw_data"]:
            arr = np.frombuffer(meta["raw_data"], dtype=np_dt).reshape(dims)
        elif meta["float_data"]:
            arr = np.asarray(meta["float_data"], dtype=np.float32).reshape(dims)
        else:
            raise ValueError(f"ONNX initializer {key!r} has no inline or external data")
        return _bf16_u16_to_f32(arr) if is_bf16 else arr.copy()

    def _get_sf_tensor(self, key: str) -> np.ndarray:
        p = self._sf_map[key]
        _, hdr = self._read_sf_header(p)
        if hdr.get(key, {}).get("dtype") == "BF16":
            return self._get_sf_raw(p, key)
        try:
            h = self._sf_handles.get(p)
            if h is None:
                h = safe_open(str(p), framework="numpy")
                h.__enter__()
                self._sf_handles[p] = h
            return h.get_tensor(key)
        except (TypeError, ImportError):
            return self._get_sf_raw(p, key)

    def get(self, key: str, as_f16: bool = False) -> np.ndarray:
        self.consumed.add(key)
        out_dt = np.float16 if as_f16 else np.float32
        if self._mode == "safetensors":
            return np.asarray(self._get_sf_tensor(key), dtype=out_dt)
        if self._mode == "onnx":
            return np.asarray(self._get_onnx_tensor(key), dtype=out_dt)
        if self._mode == "pytorch_legacy":
            if self._pt_sd is None:
                raise RuntimeError("weight loader is closed")
            return np.asarray(self._pt_sd[key].detach().cpu().float().numpy(), dtype=out_dt)
        if self._torch is None:
            raise RuntimeError("weight loader is closed")
        return np.asarray(self._torch.array(self._bin_descs[key]), dtype=out_dt)


def make_weight_loader_cls(torch_zip_cls: type[Any], torch_tensor_cls: type[Any]) -> type[TextEncWeightLoader]:
    return type(
        "_WeightLoader",
        (TextEncWeightLoader,),
        {"_torch_zip_cls": torch_zip_cls, "_torch_tensor_cls": torch_tensor_cls},
    )


def _select_hf_weight_patterns(rfiles: set[str]) -> tuple[list[str], list[str]]:
    has_sf = any(fn.endswith(".safetensors") and "/" not in fn for fn in rfiles)
    has_bin = any(fn.endswith(".bin") and "/" not in fn for fn in rfiles)
    ignore = ["openvino/*", "coreml/*", "flax*", "tf_*", "imgs/*"]
    if has_sf:
        return ["*.safetensors", "*.safetensors.index.json"], [*ignore, "onnx/*"]
    if has_bin:
        return ["pytorch_model.bin", "pytorch_model*.bin", "pytorch_model.bin.index.json"], [*ignore, "onnx/*"]
    if "onnx/model_fp16.onnx" in rfiles:
        return ["onnx/model_fp16.onnx", "onnx/model_fp16.onnx_data"], ignore
    if "onnx/model.onnx" in rfiles:
        return ["onnx/model.onnx", "onnx/model.onnx_data"], ignore
    return ["*.safetensors", "*.safetensors.index.json", "pytorch_model.bin"], [*ignore, "onnx/*"]


def resolve_text_enc_model_dir(
    model_id_or_dir: str | pathlib.Path, *, cached_snapshot_fn: Callable[..., pathlib.Path | None]
) -> pathlib.Path:
    p = pathlib.Path(model_id_or_dir)
    if p.exists() and (p / "config.json").exists():
        return p
    onnx = ("onnx/model_fp16.onnx", "onnx/model.onnx")
    cached = cached_snapshot_fn(str(model_id_or_dir), weights=(*_ROOT_WEIGHTS, *onnx))
    if cached is not None and any((cached / name).is_file() for name in _TOKENIZER_FILES):
        return cached
    from huggingface_hub import HfApi, snapshot_download  # type: ignore[import-not-found]

    rfiles = {s.rfilename for s in HfApi().model_info(str(model_id_or_dir)).siblings}
    weights, ignore = _select_hf_weight_patterns(rfiles)
    allow = [
        "config.json", "modules.json", "1_Pooling/config.json", "2_Normalize/config.json",
        "2_Dense/config.json", "3_Dense/config.json", "tokenizer.json", "spm.model",
        "tokenizer.model", "vocab.txt", "tokenizer_config.json", "special_tokens_map.json",
        *weights,
    ]
    return pathlib.Path(snapshot_download(repo_id=str(model_id_or_dir), allow_patterns=allow, ignore_patterns=ignore))


# ---------------------------------------------------------------------------
# SentencePiece -> Rust tokenizers JSON converters (DeBERTa & SPM BPE)
# ---------------------------------------------------------------------------


def _parse_deberta_spm(
    spm_path: pathlib.Path, added_token_cls: Any
) -> tuple[list[Any], dict[str, Any], list[Any], dict[int, Any], dict[int, Any]]:
    vocab: list[Any] = []
    normal_pieces: dict[str, Any] = {}
    user_defined: list[Any] = []
    trainer: dict[int, Any] = {}
    normalization: dict[int, Any] = {}
    for number, payload in _spm_proto_fields(spm_path.read_bytes()):
        if number == 1:
            piece: Any = dict(_spm_proto_fields(payload))
            token = piece[1].decode("utf-8")
            score = struct.unpack("<f", piece.get(2, bytes(4)))[0]
            kind = piece.get(3, 1)
            if kind == 1:
                normal_pieces[token] = (-score, len(vocab))
            vocab.append((token, score))
            if kind == 4:
                user_defined.append(added_token_cls(token, normalized=False))
        elif number == 2:
            trainer = dict(_spm_proto_fields(payload))
        elif number == 3:
            normalization = dict(_spm_proto_fields(payload))
    return vocab, normal_pieces, user_defined, trainer, normalization


def _build_deberta_spm_model(
    models: Any, trainer: dict[int, Any], vocab: list[Any], normal_pieces: dict[str, Any]
) -> tuple[Any, int, bool]:
    unknown = trainer.get(40, 0)
    if not 0 <= unknown < len(vocab):
        raise ValueError("Expected a DeBERTa SentencePiece model with an unknown token")
    byte_fallback = bool(trainer.get(35, False))
    model_type = trainer.get(3, 1)
    if model_type == 1:
        return models.Unigram(vocab, unk_id=unknown, byte_fallback=byte_fallback), unknown, byte_fallback
    if model_type == 2:
        ranked = [
            (rank, piece[:i], piece[i:])
            for piece, rank in normal_pieces.items()
            for i in range(1, len(piece))
            if piece[:i] in normal_pieces and piece[i:] in normal_pieces
        ]
        model = models.BPE(
            {token: i for i, (token, _) in enumerate(vocab)},
            [(left, right) for _, left, right in sorted(ranked)],
            unk_token=vocab[unknown][0],
            fuse_unk=True,
            byte_fallback=byte_fallback,
        )
        return model, unknown, byte_fallback
    raise ValueError("Expected a DeBERTa SentencePiece Unigram or BPE model")


def _configure_deberta_pipeline(
    tokenizer: Any, config: dict[str, Any], normalization: dict[int, Any], byte_fallback: bool,
    normalizers: Any, pre_tokenizers: Any, decoders: Any, regex_cls: Any,
) -> None:
    normalize = []
    if config.get("do_lower_case"):
        normalize.append(normalizers.Lowercase())
    if normalization.get(2):
        normalize.append(normalizers.Precompiled(normalization[2]))
    if normalization.get(4, True):
        normalize.extend([normalizers.Strip(), normalizers.Replace(regex_cls(" {2,}"), " ")])
    tokenizer.normalizer = normalizers.Sequence(normalize)
    prefix = "always" if normalization.get(3, True) else "never"
    pretokenize = []
    if config.get("split_by_punct"):
        pretokenize.append(pre_tokenizers.Punctuation(behavior="isolated"))
    if normalization.get(5, True):
        pretokenize.append(pre_tokenizers.Metaspace(replacement="▁", prepend_scheme=prefix, split=False))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(pretokenize)
    decode = [decoders.Metaspace(replacement="▁", prepend_scheme=prefix)] if normalization.get(5, True) else []
    if byte_fallback:
        decode.append(decoders.ByteFallback())
    tokenizer.decoder = decoders.Sequence(decode)


def _deberta_spm_to_tokenizer_json(model_dir: pathlib.Path) -> str:
    """Read the vocabulary and normalizer directly from SentencePiece ModelProto."""
    from tokenizers import (  # type: ignore[import-not-found]
        AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors,
    )

    config_path = model_dir / "tokenizer_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    vocab, normal_pieces, user_defined, trainer, normalization = _parse_deberta_spm(
        model_dir / "spm.model", AddedToken
    )
    model, unknown, byte_fallback = _build_deberta_spm_model(models, trainer, vocab, normal_pieces)
    tokenizer = Tokenizer(model)
    tokenizer.add_tokens(user_defined)
    _configure_deberta_pipeline(
        tokenizer, config, normalization, byte_fallback, normalizers, pre_tokenizers, decoders, Regex
    )
    cls, sep = "[CLS]", "[SEP]"
    tokenizer.add_special_tokens([cls, sep, "[PAD]", "[MASK]", vocab[unknown][0]])
    tokenizer.post_processor = processors.TemplateProcessing(
        single=f"{cls} $A {sep}",
        pair=f"{cls} $A {sep} $B:1 {sep}:1",
        special_tokens=[(token, tokenizer.token_to_id(token)) for token in (cls, sep)],
    )
    return str(tokenizer.to_str())


def _parse_spm_bpe_proto(raw: bytes) -> tuple[list[tuple[str, float, int]], bool, int, str, str]:
    pieces: list[tuple[str, float, int]] = []
    add_dummy_prefix, bos_id, unk_token, bos_token = True, 1, "<unk>", "<s>"
    for field_num, payload in _spm_proto_fields(raw):
        if not isinstance(payload, bytes):
            continue
        sub: Any = dict(_spm_proto_fields(payload))
        if field_num == 1:
            pieces.append((
                sub.get(1, b"").decode("utf-8", "replace"),
                float(struct.unpack("<f", sub.get(2, bytes(4)))[0]),
                int(sub.get(3, 1)),
            ))
        elif field_num == 2:
            bos_id = int(sub.get(41, bos_id))
            unk_token = sub[45].decode("utf-8", "replace") if 45 in sub else unk_token
            bos_token = sub[46].decode("utf-8", "replace") if 46 in sub else bos_token
        elif field_num == 3 and 3 in sub:
            add_dummy_prefix = bool(sub[3])
    return pieces, add_dummy_prefix, bos_id, unk_token, bos_token


def _build_spm_bpe_merges(pieces: list[tuple[str, float, int]], vocab: dict[str, int]) -> list[list[str]]:
    scored: list[tuple[float, int, str, str]] = []
    for idx, (piece, score, ptype) in enumerate(pieces):
        if ptype != 1 or len(piece) < 2:
            continue
        for split_at in range(1, len(piece)):
            left, right = piece[:split_at], piece[split_at:]
            li, ri = vocab.get(left), vocab.get(right)
            if li is not None and ri is not None and pieces[li][2] not in (2, 3) and pieces[ri][2] not in (2, 3):
                scored.append((-score, idx, left, right))
    merges: list[list[str]] = []
    seen: set[tuple[str, str]] = set()
    for _, _, left, right in sorted(scored):
        if (left, right) not in seen:
            seen.add((left, right))
            merges.append([left, right])
    return merges


def _spm_bpe_to_tokenizer_json(spm_path: pathlib.Path, tok_cfg: dict[str, Any]) -> str:
    """Convert a SentencePiece BPE `.model` file into a Rust `tokenizers` JSON string."""
    pieces, add_dummy_prefix, bos_id, unk_token, bos_token = _parse_spm_bpe_proto(spm_path.read_bytes())
    vocab = {piece: idx for idx, (piece, _, _) in enumerate(pieces)}
    merges = _build_spm_bpe_merges(pieces, vocab)
    added_tokens = [
        {"id": idx, "content": piece, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": ptype in (2, 3)}
        for idx, (piece, _, ptype) in enumerate(pieces) if ptype in (2, 3, 4)
    ]
    norm_steps: list[dict[str, Any]] = ([{"type": "Prepend", "prepend": "\u2581"}] if add_dummy_prefix else []) + [
        {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"}
    ]
    post_proc = None
    if bool(tok_cfg.get("add_bos_token", True)) and bos_token in vocab:
        bos_entry = {"SpecialToken": {"id": bos_token, "type_id": 0}}
        post_proc = {
            "type": "TemplateProcessing",
            "single": [bos_entry, {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [bos_entry, {"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 0}}],
            "special_tokens": {bos_token: {"id": bos_token, "ids": [bos_id], "tokens": [bos_token]}},
        }
    return json.dumps({
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": added_tokens,
        "normalizer": {"type": "Sequence", "normalizers": norm_steps}, "pre_tokenizer": None,
        "post_processor": post_proc,
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
            {"type": "ByteFallback"}, {"type": "Fuse"}, {"type": "Strip", "content": " ", "start": 1, "stop": 0},
        ]},
        "model": {
            "type": "BPE", "dropout": None, "unk_token": unk_token, "continuing_subword_prefix": None,
            "end_of_word_suffix": None, "fuse_unk": True, "byte_fallback": True, "ignore_merges": False,
            "vocab": vocab, "merges": merges,
        },
    })


# ---------------------------------------------------------------------------
# Layer packers, state init, writer & architecture config resolvers
# ---------------------------------------------------------------------------


def _rerank_head_keys(keys: set[str], prefix: str) -> tuple[str, str]:
    if "classifier.dense.weight" not in keys and "classifier.weight" in keys:
        for pooler in (f"{prefix}pooler.dense", "pooler.dense", f"{prefix}pooler", "pooler"):
            if f"{pooler}.weight" in keys:
                return pooler, "classifier"
    return "classifier.dense", "classifier.out_proj"


def _swap_halves(arr: np.ndarray, split: int) -> np.ndarray:
    """Swap ``[a, b]`` -> ``[b, a]`` along axis 0 at ``split``."""
    return np.concatenate([arr[split:], arr[:split]], axis=0)


def pack_layer_modernbert(
    ld: Any, write_tensor: Any, prefix: str, i: int, mlp_dim: int,
    *, layer0_skip_attn_norm: int, has_norm_bias: int, has_qkv_bias: int,
    has_o_bias: int, has_fc1_bias: int, has_fc2_bias: int,
) -> None:
    lp = f"{prefix}layers.{i}"
    if not (i == 0 and layer0_skip_attn_norm):
        write_tensor(f"l{i}.ln1_w", ld.get(f"{lp}.attn_norm.weight"), np.float32)
        if has_norm_bias:
            write_tensor(f"l{i}.ln1_b", ld.get(f"{lp}.attn_norm.bias"), np.float32)
    write_tensor(f"l{i}.qkv_w", ld.get(f"{lp}.attn.Wqkv.weight", as_f16=True), np.float16)
    if has_qkv_bias:
        write_tensor(f"l{i}.qkv_b", ld.get(f"{lp}.attn.Wqkv.bias"), np.float32)
    write_tensor(f"l{i}.o_w", ld.get(f"{lp}.attn.Wo.weight", as_f16=True), np.float16)
    if has_o_bias:
        write_tensor(f"l{i}.o_b", ld.get(f"{lp}.attn.Wo.bias"), np.float32)
    write_tensor(f"l{i}.ln2_w", ld.get(f"{lp}.mlp_norm.weight"), np.float32)
    if has_norm_bias:
        write_tensor(f"l{i}.ln2_b", ld.get(f"{lp}.mlp_norm.bias"), np.float32)
    write_tensor(f"l{i}.fc1_w", _swap_halves(ld.get(f"{lp}.mlp.Wi.weight", as_f16=True), mlp_dim), np.float16)
    if has_fc1_bias:
        write_tensor(f"l{i}.fc1_b", _swap_halves(ld.get(f"{lp}.mlp.Wi.bias"), mlp_dim), np.float32)
    write_tensor(f"l{i}.fc2_w", ld.get(f"{lp}.mlp.Wo.weight", as_f16=True), np.float16)
    if has_fc2_bias:
        write_tensor(f"l{i}.fc2_b", ld.get(f"{lp}.mlp.Wo.bias"), np.float32)


def pack_layer_plamo(ld: Any, write_tensor: Any, prefix: str, i: int, mlp_dim: int, all_keys: set[str]) -> None:
    lp = f"{prefix}layers.layers.{i}" if f"{prefix}layers.layers.{i}.norm.weight" in all_keys else f"{prefix}layers.{i}"
    write_tensor(f"l{i}.ln1_w", ld.get(f"{lp}.norm.weight"), np.float32)
    write_tensor(f"l{i}.qkv_w", ld.get(f"{lp}.self_attn.qkv_proj.weight", as_f16=True), np.float16)
    write_tensor(f"l{i}.q_norm_w", ld.get(f"{lp}.self_attn.q_weight").reshape(-1), np.float32)
    write_tensor(f"l{i}.k_norm_w", ld.get(f"{lp}.self_attn.k_weight").reshape(-1), np.float32)
    write_tensor(f"l{i}.o_w", ld.get(f"{lp}.self_attn.o_proj.weight", as_f16=True), np.float16)
    write_tensor(f"l{i}.ln2_w", ld.get(f"{lp}.norm2.weight"), np.float32)
    write_tensor(f"l{i}.fc1_w", _swap_halves(ld.get(f"{lp}.mlp.gate_up_proj.weight", as_f16=True), mlp_dim), np.float16)
    write_tensor(f"l{i}.fc2_w", ld.get(f"{lp}.mlp.down_proj.weight", as_f16=True), np.float16)


def pack_layer_nomic(
    ld: Any, write_tensor: Any, prefix: str, i: int, *, has_qkv_bias: int, has_o_bias: int, has_fc2_bias: int
) -> None:
    lp = f"{prefix}encoder.layers.{i}"
    write_tensor(f"l{i}.qkv_w", ld.get(f"{lp}.attn.Wqkv.weight", as_f16=True), np.float16)
    if has_qkv_bias:
        write_tensor(f"l{i}.qkv_b", ld.get(f"{lp}.attn.Wqkv.bias"), np.float32)
    write_tensor(f"l{i}.o_w", ld.get(f"{lp}.attn.out_proj.weight", as_f16=True), np.float16)
    if has_o_bias:
        write_tensor(f"l{i}.o_b", ld.get(f"{lp}.attn.out_proj.bias"), np.float32)
    write_tensor(f"l{i}.ln1_w", ld.get(f"{lp}.norm1.weight"), np.float32)
    write_tensor(f"l{i}.ln1_b", ld.get(f"{lp}.norm1.bias"), np.float32)
    write_tensor(f"l{i}.fc1_w", np.concatenate([ld.get(f"{lp}.mlp.fc11.weight", as_f16=True), ld.get(f"{lp}.mlp.fc12.weight", as_f16=True)], axis=0), np.float16)
    write_tensor(f"l{i}.fc2_w", ld.get(f"{lp}.mlp.fc2.weight", as_f16=True), np.float16)
    if has_fc2_bias:
        write_tensor(f"l{i}.fc2_b", ld.get(f"{lp}.mlp.fc2.bias"), np.float32)
    write_tensor(f"l{i}.ln2_w", ld.get(f"{lp}.norm2.weight"), np.float32)
    write_tensor(f"l{i}.ln2_b", ld.get(f"{lp}.norm2.bias"), np.float32)


def pack_deberta_rel_table(
    ld: Any, write_tensor: Any, prefix: str, cfg: dict[str, Any],
    *, rel_span: int, rel_buckets: int, rel_max: int, max_pos: int, hidden_dim: int, ln_eps: float,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    enc = f"{prefix}encoder."
    relative = ld.get(enc + "rel_embeddings.weight")
    if relative.shape != (2 * rel_span, hidden_dim):
        raise ValueError("Unexpected DeBERTa relative embedding shape")
    if "layer_norm" in cfg["norm_rel_ebd"]:
        centered = relative - relative.mean(1, keepdims=True)
        relative = centered / np.sqrt((centered * centered).mean(1, keepdims=True) + ln_eps)
        relative = relative * ld.get(enc + "LayerNorm.weight") + ld.get(enc + "LayerNorm.bias")
    kinds = cfg.get("pos_att_type", ("c2p", "p2c"))
    kinds = kinds.split("|") if isinstance(kinds, str) else list(kinds)
    if not set(kinds) <= {"c2p", "p2c"} or not kinds:
        raise ValueError("Unsupported DeBERTa pos_att_type")
    delta = np.arange(1 - max_pos, max_pos)
    if rel_buckets:
        mid = rel_buckets // 2
        distance = np.maximum(np.abs(delta), mid)
        bucket = mid + np.ceil(np.log(distance / mid) / np.log((rel_max - 1) / mid) * (mid - 1))
        delta = np.where(np.abs(delta) > mid, np.sign(delta) * bucket, delta)
    lut = np.clip(delta + rel_span, 0, 2 * rel_span - 1).astype(np.int32)
    write_tensor("disentangled_lut", lut, np.int32)
    return relative, kinds, lut


def project_deberta_rel_qk(
    ld: Any, attention: str, cfg: dict[str, Any], relative: np.ndarray, kinds: list[str],
    qkv_w: list[np.ndarray], qkv_b: list[np.ndarray], num_heads: int, head_dim: int,
) -> list[np.ndarray]:
    projected = []
    for term, key, wi in (("p2c", "pos_query_proj", 0), ("c2p", "pos_key_proj", 1)):
        if term not in kinds:
            projected.append(np.zeros((len(relative), num_heads * head_dim), dtype=np.float32))
        elif cfg.get("share_att_key", True):
            projected.append(relative @ qkv_w[wi].T + qkv_b[wi])
        else:
            pw = ld.get(f"{attention}.{key}.weight")
            pb = ld.get(f"{attention}.{key}.bias") if ld.has(f"{attention}.{key}.bias") else 0
            projected.append(relative @ pw.T + pb)
    return projected


def pack_layer_albert(
    ld: Any, write_tensor: Any, offsets: dict[str, int], prefix: str, i: int, cfg: dict[str, Any]
) -> None:
    n_groups, inner_n, n_outer = int(cfg.get("num_hidden_groups", 1)), int(cfg.get("inner_group_num", 1)), int(cfg.get("num_hidden_layers", 12))
    outer_l, inner_j = i // inner_n, i % inner_n
    g_idx = int(outer_l / (n_outer / n_groups))
    alias = f"albert_g{g_idx}_j{inner_j}."
    if f"{alias}qkv_w" not in offsets:
        lp = f"{prefix}encoder.albert_layer_groups.{g_idx}.albert_layers.{inner_j}"
        write_tensor(f"{alias}qkv_w", np.concatenate([ld.get(f"{lp}.attention.{k}.weight", as_f16=True) for k in ("query", "key", "value")], axis=0), np.float16)
        write_tensor(f"{alias}qkv_b", np.concatenate([ld.get(f"{lp}.attention.{k}.bias") for k in ("query", "key", "value")], axis=0), np.float32)
        for dst, src, is_norm in (
            ("o", "attention.dense", False), ("ln1", "attention.LayerNorm", True),
            ("fc1", "ffn", False), ("fc2", "ffn_output", False), ("ln2", "full_layer_layer_norm", True),
        ):
            write_tensor(f"{alias}{dst}_w", ld.get(f"{lp}.{src}.weight", as_f16=not is_norm), np.float32 if is_norm else np.float16)
            write_tensor(f"{alias}{dst}_b", ld.get(f"{lp}.{src}.bias"), np.float32)
    for suf in ("qkv_w", "qkv_b", "o_w", "o_b", "ln1_w", "ln1_b", "fc1_w", "fc1_b", "fc2_w", "fc2_b", "ln2_w", "ln2_b"):
        offsets[f"l{i}.{suf}"] = offsets[f"{alias}{suf}"]


def build_base_cfg_out(st: Any, *, max_rope_seq: int) -> dict[str, Any]:
    """Build the common ``config`` dictionary written into ``.tfw.json``."""
    return {
        "hidden_dim": st.hidden_dim, "output_dim": st.output_dim, "num_layers": st.num_layers,
        "num_heads": st.num_heads, "n_kv_heads": st.n_kv_heads, "head_dim": st.head_dim,
        "global_head_dim": st.global_head_dim, "global_n_kv_heads": st.global_n_kv_heads,
        "mlp_dim": st.mlp_dim, "ln_eps": st.ln_eps, "vocab_size": st.vocab_size, "max_pos": st.max_pos,
        "type_vocab_size": st.type_vocab_size, "pos_offset": st.pos_offset, "mask_token_id": st.mask_token_id,
        "relative_span": st.rel_span, "pos_mode": st.pos_mode, "rope_theta": st.rope_theta,
        "rope_factor": st.rope_factor, "is_gated": st.is_gated, "act_type": st.act_type,
        "act_mode": st.act_type, "has_qkv_bias": st.has_qkv_bias, "has_o_bias": st.has_o_bias,
        "has_fc1_bias": st.has_fc1_bias, "has_fc2_bias": st.has_fc2_bias, "has_pos_emb": st.has_pos_emb,
        "has_tt_emb": st.has_tt_emb, "pool_mode": st.pool_mode, "head_mode": st.head_mode,
        "head_pool": st.head_pool, "head_act_type": st.head_act_type,
        "has_cls_dense_bias": st.has_cls_dense_bias, "dense1_dim": st.dense1_dim, "dense2_dim": st.dense2_dim,
        "default_l2_norm": st.default_l2_norm, "num_labels": st.num_labels,
        "max_seq_len": min(st.max_pos - st.pos_offset, 8192) if st.has_pos_emb else min(st.max_pos, max_rope_seq),
        "pre_norm": st.pre_norm, "norm_type": st.norm_type, "has_norm_bias": st.has_norm_bias,
        "rmsnorm_add_one": st.rmsnorm_add_one, "emb_norm": st.emb_norm, "emb_dim": st.emb_dim,
        "has_emb_proj": st.has_emb_proj, "emb_scale": st.emb_scale,
        "layer0_skip_attn_norm": st.layer0_skip_attn_norm, "has_final_norm": st.has_final_norm,
        "post_attn_norm": st.post_attn_norm, "post_ffn_norm": st.post_ffn_norm,
        "qk_norm": st.qk_norm, "v_norm": st.v_norm, "attn_scale": st.attn_scale,
        "attn_logit_softcap": st.attn_logit_softcap, "local_attn_window": st.local_attn_window,
        "global_attn_every_n_layers": st.global_attn_every_n_layers, "global_attn_offset": st.global_attn_offset,
        "has_ple": st.has_ple, "ple_dim": st.ple_dim, "ple_norm_eps": st.ple_norm_eps,
        "has_layer_scalar": st.has_layer_scalar,
    }


_TOKEN_CLS_MODELS = (
    "modernbert", "deberta-v2", "deberta-v3", "bert", "roberta", "xlm-roberta", "distilbert", "electra", "albert",
)


def _modernbert_cls_head_state(sub_cfg: dict[str, Any]) -> tuple[int, int, int]:
    head_pool = 1 if str(sub_cfg.get("classifier_pooling", "cls")).lower() == "mean" else 0
    head_act = activation_number(str(sub_cfg.get("classifier_activation", sub_cfg.get("hidden_activation", "gelu"))))
    return 1, head_pool, head_act


def _detect_head_flags(archs: list[str], pooling: tuple[int, int] | None) -> tuple[bool, bool]:
    is_reranker = any("SequenceClassification" in a for a in archs)
    is_token = any("TokenClassification" in a for a in archs) and pooling is None and not any(a.endswith("Model") for a in archs)
    return is_reranker, is_token


def _resolve_text_enc_head_state(
    model_type: str, sub_cfg: dict[str, Any], cfg_root: dict[str, Any], archs: list[str],
    pooling: tuple[int, int] | None, hidden_dim: int,
    *, is_gemma2: bool, init_gemma2_head: bool, init_modernbert_cls_head: bool,
) -> dict[str, Any]:
    pool_mode = head_mode = head_pool = head_act_type = num_labels = dense1_dim = 0
    default_l2_norm, output_dim = 1, hidden_dim
    is_reranker, is_token_classifier = _detect_head_flags(archs, pooling)
    if is_token_classifier and model_type not in _TOKEN_CLS_MODELS:
        raise ValueError(f"Unsupported token classification model: {model_type}")
    if is_reranker or is_token_classifier:
        pool_mode, default_l2_norm = (3 if is_token_classifier else 2), 0
        num_labels = int(cfg_root.get("num_labels", len(cfg_root.get("id2label", {0: "L0"}))))
        if init_modernbert_cls_head and model_type == "modernbert":
            head_mode, head_pool, head_act_type = _modernbert_cls_head_state(sub_cfg)
    elif init_gemma2_head and is_gemma2:
        pool_mode, head_mode, default_l2_norm = 1, 2, 1
        output_dim = dense1_dim = int(sub_cfg.get("embedding_dim", hidden_dim))
    elif pooling is not None:
        pool_mode, default_l2_norm = pooling
    return {
        "is_reranker": is_reranker, "is_token_classifier": is_token_classifier, "pool_mode": pool_mode,
        "head_mode": head_mode, "head_pool": head_pool, "head_act_type": head_act_type,
        "default_l2_norm": default_l2_norm, "num_labels": num_labels, "output_dim": output_dim,
        "dense1_dim": dense1_dim, "dense2_dim": 0,
    }


def init_text_enc_state(
    model_type: str, sub_cfg: dict[str, Any], cfg_root: dict[str, Any], archs: list[str],
    pooling: tuple[int, int] | None, *, default_has_cls_dense_bias: int,
    is_gemma2: bool = False, init_gemma2_head: bool = False, init_modernbert_cls_head: bool = False,
) -> SimpleNamespace:
    hidden_dim = int(sub_cfg.get("hidden_size", sub_cfg.get("dim", sub_cfg.get("n_embd", 768))))
    num_layers = int(sub_cfg.get("num_hidden_layers", sub_cfg.get("n_layers", sub_cfg.get("n_layer", 12))))
    num_heads = int(sub_cfg.get("num_attention_heads", sub_cfg.get("n_heads", sub_cfg.get("n_head", 12))))
    n_kv_heads = int(sub_cfg.get("num_key_value_heads", num_heads))
    head_dim = int(sub_cfg.get("head_dim", sub_cfg.get("hidden_size_per_head", hidden_dim // max(num_heads, 1))))
    mlp_dim = int(sub_cfg.get("intermediate_size", sub_cfg.get("hidden_dim", sub_cfg.get("n_inner", hidden_dim * 4))))
    default_eps = 1e-12 if model_type in ("distilbert", "electra", "albert") else 1e-5
    ln_eps = float(sub_cfg.get("rms_norm_eps", sub_cfg.get("norm_eps", sub_cfg.get("layer_norm_eps", sub_cfg.get("layer_norm_epsilon", default_eps)))))
    if model_type == "albert":
        num_layers = int(sub_cfg.get("num_hidden_layers", 12)) * int(sub_cfg.get("inner_group_num", 1))
    vocab_size = int(sub_cfg.get("vocab_size", 30522))
    max_pos = int(sub_cfg.get("max_position_embeddings", sub_cfg.get("n_positions", 512)))
    type_vocab_size = int(sub_cfg.get("type_vocab_size", 0))
    raw_pad = sub_cfg.get("pad_token_id")
    head = _resolve_text_enc_head_state(
        model_type, sub_cfg, cfg_root, archs, pooling, hidden_dim,
        is_gemma2=is_gemma2, init_gemma2_head=init_gemma2_head, init_modernbert_cls_head=init_modernbert_cls_head,
    )
    return SimpleNamespace(
        model_type=model_type, is_gemma2=is_gemma2, **head,
        hidden_dim=hidden_dim, num_layers=num_layers, num_heads=num_heads, n_kv_heads=n_kv_heads,
        head_dim=head_dim, mlp_dim=mlp_dim, ln_eps=ln_eps, vocab_size=vocab_size, max_pos=max_pos,
        type_vocab_size=type_vocab_size, pad_token_id=0 if raw_pad is None else int(raw_pad),
        has_cls_dense_bias=default_has_cls_dense_bias, rel_span=0, rel_buckets=0, rel_max=0,
        mask_token_id=-1, pos_mode=0, pos_offset=0, rope_theta=10000.0, rope_theta_local=0.0,
        rope_factor=1.0, is_gated=0, act_type=0, has_qkv_bias=1, has_o_bias=1, has_fc1_bias=1,
        has_fc2_bias=1, has_pos_emb=1, has_tt_emb=1 if type_vocab_size > 0 else 0, pre_norm=0,
        norm_type=0, has_norm_bias=1, rmsnorm_add_one=0, emb_norm=1, emb_dim=hidden_dim,
        has_emb_proj=0, emb_scale=1.0, layer0_skip_attn_norm=0, has_final_norm=0,
        post_attn_norm=0, post_ffn_norm=0, qk_norm=0, v_norm=0, attn_scale=0.0,
        attn_logit_softcap=0.0, local_attn_window=0, global_attn_every_n_layers=1,
        global_attn_offset=0, global_head_dim=head_dim, global_n_kv_heads=n_kv_heads,
        layer_is_global=[1] * num_layers, layer_head_dim=[head_dim] * num_layers,
        layer_kv_heads=[n_kv_heads] * num_layers, has_ple=0, ple_dim=0, ple_norm_eps=ln_eps,
        has_layer_scalar=0, layer_scalars=[], prefix="", finer=0, centred=None, probe=None,
        is_onnx_gemma=False, two_inputs=[], relative=None, kinds=[], lut=None,
    )


class TextEncTensorWriter:
    """Shared aligned binary writer + tensor key picker for ``text_enc`` packers."""

    def __init__(self, all_keys: set[str], model_id_or_dir: str | pathlib.Path, fout: Any, tensor_alignment: int) -> None:
        self.all_keys, self.model_id_or_dir, self.fout, self.tensor_alignment = all_keys, model_id_or_dir, fout, tensor_alignment
        self.offsets: dict[str, int] = {}
        self.relative_tensor_bytes: dict[str, int] = {}
        self.cursor = 0

    def pick(self, *cands: str) -> str:
        for c in cands:
            if c in self.all_keys:
                return c
        raise KeyError(f"None of {cands} found in {self.model_id_or_dir} (sample keys: {sorted(self.all_keys)[:10]})")

    def pick_opt(self, *cands: str) -> str | None:
        return next((c for c in cands if c in self.all_keys), None)

    def write_tensor(self, name: str, arr: np.ndarray, dtype: Any) -> None:
        if (pad := (-self.cursor) % self.tensor_alignment):
            self.fout.write(b"\x00" * pad)
            self.cursor += pad
        raw = np.ascontiguousarray(arr, dtype=dtype).tobytes()
        self.offsets[name] = self.cursor
        if name == "disentangled_lut" or name.endswith(".relative_qk"):
            self.relative_tensor_bytes[name] = len(raw)
        self.fout.write(raw)
        self.cursor += len(raw)

    def pad_to_page(self) -> None:
        page_size = 16384 if self.tensor_alignment == 256 else 4096
        if (page_pad := (-self.cursor) % page_size):
            self.fout.write(b"\x00" * page_pad)
            self.cursor += page_pad


def pack_emb_proj(st: Any, ld: Any, pick_opt: Any, write_tensor: Any) -> None:
    """Pack optional embedding->hidden linear projection (ELECTRA / ALBERT)."""
    ep_cands: list[str] = []
    if st.model_type != "electra" or st.emb_dim != st.hidden_dim:
        ep_cands.append(f"{st.prefix}embeddings_project.weight")
    else:
        for sfx in ("embeddings_project.weight", "embeddings_project.bias"):
            if ld.has(f"{st.prefix}{sfx}"):
                ld.consumed.add(f"{st.prefix}{sfx}")
    ep_cands.append(f"{st.prefix}encoder.embedding_hidden_mapping_in.weight")
    if (ep_w_key := pick_opt(*ep_cands)) is not None:
        ep_w = ld.get(ep_w_key, as_f16=True)
        st.emb_dim, st.has_emb_proj = int(ep_w.shape[1]), 1
        write_tensor("emb_proj_w", ep_w, np.float16)
        write_tensor("emb_proj_b", ld.get(ep_w_key.replace(".weight", ".bias")), np.float32)


def text_enc_source_files(model_dir: pathlib.Path) -> list[pathlib.Path]:
    """Collect checkpoint and tokenizer source files for cache signatures."""
    names = (
        "config.json", "tokenizer.json", "spm.model", "special_tokens_map.json",
        "tokenizer_config.json", "tokenizer.model", "vocab.txt", "*.safetensors",
        "*.safetensors.index.json", "pytorch_model.bin", "onnx/model_fp16.onnx",
        "onnx/model_fp16.onnx_data", "onnx/model.onnx", "onnx/model.onnx_data",
    )
    return sorted({p for pat in names for p in model_dir.glob(pat) if p.is_file()})


def cfg_deberta(sub_cfg: dict[str, Any], st: Any) -> None:
    if (
        sub_cfg.get("embedding_size", st.hidden_dim) != st.hidden_dim
        or sub_cfg.get("conv_kernel_size", 0)
        or not sub_cfg.get("relative_attention", True)
    ):
        raise ValueError("Unsupported DeBERTa embedding or attention configuration")
    st.pos_mode = POS_DISENTANGLED
    sub_cfg.setdefault("position_biased_input", True)
    sub_cfg.setdefault("norm_rel_ebd", "none")
    st.has_pos_emb = int(bool(sub_cfg["position_biased_input"]))
    st.has_tt_emb = int(st.type_vocab_size > 0)
    rel_max = int(sub_cfg.get("max_relative_positions", -1))
    st.rel_max = rel_max if rel_max > 1 else st.max_pos
    st.rel_buckets = max(0, int(sub_cfg.get("position_buckets", -1)))
    st.rel_span = st.rel_buckets or st.rel_max
    bad = bool(st.rel_buckets) and (st.rel_buckets < 4 or st.rel_buckets % 2 != 0 or st.rel_max <= st.rel_buckets // 2 + 1)
    if st.rel_span > 2048 or bad:
        raise ValueError("Unsupported DeBERTa relative position geometry")
    st.act_type = activation_number(str(sub_cfg.get("hidden_act", "gelu")))
    if st.is_token_classifier:
        st.head_mode = HEAD_LINEAR
    elif st.is_reranker:
        st.head_mode = HEAD_DEBERTA_CLS
        st.head_act_type = activation_number(str(sub_cfg.get("pooler_hidden_act", "gelu")))
        if int(sub_cfg.get("pooler_hidden_size", st.hidden_dim)) != st.hidden_dim:
            raise ValueError("DeBERTa pooler must have the encoder hidden size")


def cfg_rope_encoder(
    model_type: str, cfg: dict[str, Any], sub_cfg: dict[str, Any], st: Any, *, plamo_cfg_theta: bool = False
) -> bool:
    """Populate RoPE encoder state (Nomic, GTE, ESM-2, PLaMo); return True if matched."""
    if model_type == "nomic_bert":
        st.pos_mode, st.has_pos_emb = POS_ROPE, 0
        st.max_pos = max(st.max_pos, int(cfg.get("n_positions") or 0))
        st.rope_theta = float(cfg.get("rotary_emb_base", cfg.get("rope_parameters", {}).get("rope_theta", 1000.0)))
        st.is_gated, st.act_type = 1, ACT_SILU
        st.has_qkv_bias = st.has_o_bias = int(bool(cfg.get("qkv_proj_bias", False)))
        st.has_fc1_bias = int(bool(cfg.get("mlp_fc1_bias", False)))
        st.has_fc2_bias = int(bool(cfg.get("mlp_fc2_bias", False)))
        return True
    if model_type in ("gte", "new"):
        st.pos_mode, st.has_pos_emb = POS_ROPE, 0
        rp = cfg.get("rope_parameters", {})
        st.rope_theta = float(rp.get("rope_theta", cfg.get("rope_theta", 160000.0)))
        if rp.get("rope_type") == "linear":
            st.rope_factor = float(rp.get("factor", 1.0))
        st.is_gated, st.act_type = 1, ACT_GELU_EXACT
        st.has_qkv_bias = st.has_o_bias = st.has_fc2_bias = 1
        st.has_fc1_bias = 0
        return True
    if model_type == "esm":
        if sub_cfg.get("position_embedding_type") != "rotary" or sub_cfg.get("is_folding_model"):
            raise ValueError("Expected an ESM-2 rotary encoder")
        st.pre_norm = st.has_final_norm = 1
        st.emb_norm = int(bool(sub_cfg.get("emb_layer_norm_before")))
        st.pos_mode, st.has_pos_emb, st.has_tt_emb = POS_ROPE, 0, 0
        if sub_cfg.get("token_dropout"):
            st.mask_token_id = int(sub_cfg["mask_token_id"])
        return True
    if model_type == "plamo":
        st.pre_norm, st.norm_type = 1, NORM_RMSNORM
        st.has_norm_bias = st.rmsnorm_add_one = st.emb_norm = 0
        st.has_final_norm, st.pos_mode, st.has_pos_emb, st.has_tt_emb = 1, POS_ROPE, 0, 0
        st.rope_theta = float(cfg.get("rope_theta", 10000.0)) if plamo_cfg_theta else 10000.0
        st.qk_norm, st.v_norm, st.is_gated, st.act_type = 1, 0, 1, ACT_SILU
        st.has_qkv_bias = st.has_o_bias = st.has_fc1_bias = st.has_fc2_bias = 0
        return True
    return False
