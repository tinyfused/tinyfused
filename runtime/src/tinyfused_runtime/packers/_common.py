# SPDX-License-Identifier: MIT
"""Shared quantization, audio filterbank, safetensors, and `.tfw` helpers for canonical packers."""

from __future__ import annotations

import argparse
import glob
import json
import math
import mmap
import os
import pathlib
import struct
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np  # type: ignore[import-not-found]

TFW_TENSOR_ALIGN = 256
TFW_PAGE_ALIGN = 16384

_MMAP_ST_DTYPES: dict[str, tuple[np.dtype[Any], int]] = {
    "F32": (np.dtype("<f4"), 4),
    "F16": (np.dtype("<f2"), 2),
    "BF16": (np.dtype("<u2"), 2),
    "F64": (np.dtype("<f8"), 8),
    "I64": (np.dtype("<i8"), 8),
    "I32": (np.dtype("<i4"), 4),
    "I16": (np.dtype("<i2"), 2),
    "I8": (np.dtype("i1"), 1),
    "U8": (np.dtype("u1"), 1),
    "BOOL": (np.dtype("?"), 1),
}


def quantize_q8_g32(
    w_f32: np.ndarray, *, zero_scale: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric group-32 INT8 quantization along last axis: ``(int8[N,K], fp16[N,K//32])``."""
    w32 = np.asarray(w_f32, dtype=np.float32)
    rows, cols = w32.shape
    if cols % 32 != 0:
        raise ValueError(f"Q8_g32 requires K divisible by 32, got shape {w32.shape}")
    grouped = w32.reshape(rows, cols // 32, 32)
    amax = np.max(np.abs(grouped), axis=-1)
    if zero_scale != 0.0:
        scales = np.where(amax > 0.0, amax / 127.0, zero_scale).astype(np.float16)
    else:
        scales = (amax / 127.0).astype(np.float16)
    scales_f32 = np.where(scales == 0, 1.0, scales.astype(np.float32))[..., None]
    quant = np.clip(np.rint(grouped / scales_f32), -127, 127).astype(np.int8)
    return np.ascontiguousarray(quant.reshape(rows, cols)), np.ascontiguousarray(scales)


def quantize_q4_g32(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric group-32 signed 4-bit quantization packed 2 nibbles/byte (+8 offset)."""
    w32 = np.asarray(w_f32, dtype=np.float32)
    rows, cols = w32.shape
    if cols % 32 != 0:
        raise ValueError(f"Q4_g32 requires K divisible by 32, got shape {w32.shape}")
    grouped = w32.reshape(rows, cols // 32, 32)
    amax = np.max(np.abs(grouped), axis=-1)
    scales = np.where(amax > 0.0, amax / 7.0, 1.0).astype(np.float16)
    scales_f32 = np.where(scales == 0, 1.0, scales.astype(np.float32))[..., None]
    quant = np.clip(np.rint(grouped / scales_f32), -7, 7).astype(np.int32) + 8
    pairs = quant.reshape(rows, cols // 2, 2)
    packed = (pairs[..., 0] | (pairs[..., 1] << 4)).astype(np.uint8)
    return np.ascontiguousarray(packed), np.ascontiguousarray(scales)


def slaney_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    *,
    cast_before_norm: bool = False,
) -> np.ndarray:
    """Slaney-normalized mel filterbank ``[n_mels, n_fft // 2 + 1]`` float32."""
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0

    def hz_to_mel(hz: float) -> float:
        return (
            min_log_mel + float(np.log(hz / min_log_hz)) / float(logstep)
            if hz >= min_log_hz
            else hz / f_sp
        )

    def mel_to_hz(mels: np.ndarray) -> np.ndarray:
        hz = f_sp * mels
        log = mels >= min_log_mel
        hz[log] = min_log_hz * np.exp(logstep * (mels[log] - min_log_mel))
        return hz

    fft_hz = (
        np.fft.rfftfreq(int(n_fft), d=1.0 / sample_rate)
        if cast_before_norm
        else np.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1)
    )
    edges = mel_to_hz(
        np.linspace(hz_to_mel(0.0), hz_to_mel(sample_rate / 2.0), int(n_mels) + 2)
    )
    widths = np.diff(edges)
    ramps = np.subtract.outer(edges, fft_hz)
    rising = -ramps[:-2] / widths[:-1, None]
    falling = ramps[2:] / widths[1:, None]
    weights = np.maximum(0.0, np.minimum(rising, falling))
    if cast_before_norm:
        weights = weights.astype(np.float32)
    weights *= (2.0 / (edges[2:] - edges[:-2]))[:, None]
    return np.ascontiguousarray(weights, dtype=np.float32)


class ChunkedTfwWriter:
    """In-memory aligned chunk writer producing a page-padded ``.tfw`` + JSON sidecar."""

    def __init__(
        self, *, align: int = TFW_TENSOR_ALIGN, page_size: int = TFW_PAGE_ALIGN
    ) -> None:
        self._align = align
        self._page_size = page_size
        self.chunks: list[bytes] = []
        self.offset = 0
        self.offsets: dict[str, int] = {}

    def add(self, name: str, arr: np.ndarray) -> int:
        arr = np.ascontiguousarray(arr)
        pad = (self._align - (self.offset % self._align)) % self._align
        if pad:
            self.chunks.append(b"\x00" * pad)
            self.offset += pad
        off = self.offset
        self.offsets[name] = off
        raw = arr.tobytes()
        self.chunks.append(raw)
        self.offset += len(raw)
        return off

    def write(self, out_path: pathlib.Path, meta: dict[str, Any]) -> None:
        from tinyfused_runtime.packers._tfw import atomic_tfw_output, atomic_write_text

        pad = (self._page_size - (self.offset % self._page_size)) % self._page_size
        if pad:
            self.chunks.append(b"\x00" * pad)
            self.offset += pad
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_tfw_output(out_path) as f:
            for c in self.chunks:
                f.write(c)
        meta_out = dict(meta)
        meta_out["total_bytes"] = self.offset
        meta_out["offsets"] = self.offsets
        atomic_write_text(pathlib.Path(str(out_path) + ".json"), json.dumps(meta_out, indent=2))


def write_aligned_tensor_records(
    out_path: pathlib.Path,
    tensors: list[tuple[str, bytes, list[int], str]],
    *,
    align: int = TFW_TENSOR_ALIGN,
    page_size: int = TFW_PAGE_ALIGN,
    atomic_output_fn: Any = None,
) -> tuple[dict[str, Any], int]:
    """Write ``(name, raw_bytes, shape, dtype)`` tuples with alignment and page padding."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if atomic_output_fn is None:
        from tinyfused_runtime.packers._tfw import atomic_tfw_output

        ctx_fn = atomic_tfw_output
    else:
        ctx_fn = atomic_output_fn
    index: dict[str, Any] = {}
    offset = 0
    with ctx_fn(out_path) as out_f:
        for name, raw, shape, dtype in tensors:
            pad = (align - (offset % align)) % align
            if pad:
                out_f.write(b"\x00" * pad)
                offset += pad
            index[name] = {
                "offset": offset,
                "nbytes": len(raw),
                "shape": shape,
                "dtype": dtype,
            }
            out_f.write(raw)
            offset += len(raw)
        tail_pad = (page_size - (offset % page_size)) % page_size
        if tail_pad:
            out_f.write(b"\x00" * tail_pad)
            offset += tail_pad
    return index, offset


def unique_json_pairs(
    pairs: list[tuple[str, Any]], *, label: str = "JSON"
) -> dict[str, Any]:
    """``json.loads(..., object_pairs_hook=...)`` helper rejecting duplicate keys."""
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"Duplicate {label} key {key!r}")
        out[key] = value
    return out


class MmapSafetensorsReader:
    """Bounds-checked mmap reader for one ``.safetensors`` file (F32 / F16 / BF16)."""

    def __init__(
        self,
        path: pathlib.Path,
        *,
        max_header_bytes: int = 100 * 1024 * 1024,
        allowed_dtypes: frozenset[str] | None = None,
        strict_dtype_key: bool = False,
    ) -> None:
        self.path = path
        self._allowed_dtypes = allowed_dtypes
        self._strict_dtype_key = strict_dtype_key
        self._fp = path.open("rb")
        size = path.stat().st_size
        try:
            if size < 8:
                raise ValueError(f"File too small to be safetensors: {path}")
            (header_len,) = struct.unpack("<Q", self._fp.read(8))
            if header_len <= 0 or header_len > max_header_bytes or 8 + header_len > size:
                raise ValueError(f"Invalid safetensors header length {header_len} in {path}")
            header = json.loads(self._fp.read(header_len).decode("utf-8"))
            if not isinstance(header, dict):
                raise ValueError(f"Safetensors header is not a JSON object: {path}")
        except BaseException:
            self._fp.close()
            raise
        header.pop("__metadata__", None)
        self.entries: dict[str, dict[str, Any]] = header
        self._data_start = 8 + header_len
        self._size = size
        self._mm: mmap.mmap | None = mmap.mmap(
            self._fp.fileno(), 0, access=mmap.ACCESS_READ
        )

    def __enter__(self) -> MmapSafetensorsReader:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if not self._fp.closed:
            self._fp.close()

    def has(self, key: str) -> bool:
        return key in self.entries

    def get_array(self, key: str, out_dtype: Any) -> np.ndarray:
        entry = self.entries.get(key)
        if entry is None:
            raise KeyError(f"Missing tensor {key!r} in {self.path}")
        if self._mm is None:
            raise RuntimeError(f"Safetensors reader for {self.path} is closed")
        dtype_name = (
            str(entry["dtype"]) if self._strict_dtype_key else str(entry.get("dtype"))
        )
        if (
            self._allowed_dtypes is not None and dtype_name not in self._allowed_dtypes
        ) or dtype_name not in _MMAP_ST_DTYPES:
            raise ValueError(f"Unsupported safetensors dtype {dtype_name!r} for {key!r}")
        np_dtype, itemsize = _MMAP_ST_DTYPES[dtype_name]
        shape = tuple(int(d) for d in entry["shape"])
        start, end = (int(v) for v in entry["data_offsets"])
        numel = math.prod(shape)
        if start < 0 or end - start != numel * itemsize or self._data_start + end > self._size:
            raise ValueError(f"Out-of-bounds tensor {key!r} in {self.path}")
        view = np.frombuffer(
            self._mm, dtype=np_dtype, count=numel, offset=self._data_start + start
        )
        if dtype_name == "BF16":
            f32 = (view.astype(np.uint32) << 16).view(np.float32)
            return f32.astype(out_dtype, copy=False).reshape(shape)
        return view.astype(out_dtype).reshape(shape)

    def get_f32(self, key: str) -> np.ndarray:
        return self.get_array(key, np.float32)

    def get(self, key: str) -> np.ndarray:
        return self.get_array(key, np.float64)


def close_handles(handles: list[Any]) -> None:
    """Close every open reader/mmap in ``handles`` and clear the list."""
    for handle in handles:
        handle.close()
    handles.clear()


def download_url_atomic(
    url: str,
    dst: pathlib.Path,
    *,
    user_agent: str,
    atomic_output_fn: Any,
    timeout: int = 120,
) -> None:
    """Download ``url`` to ``dst`` atomically if not already present and non-empty."""
    if dst.is_file() and dst.stat().st_size > 0:
        return
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(req, timeout=timeout) as resp, atomic_output_fn(dst) as out_fp:
        while chunk := resp.read(1024 * 1024):
            out_fp.write(chunk)


def resolve_hf_safetensors_dir(model_id_or_path: str) -> pathlib.Path:
    """Resolve a local dir or HF Hub snapshot containing ``model.safetensors``."""
    p = pathlib.Path(model_id_or_path)
    if p.is_dir() and (p / "model.safetensors").exists():
        return p
    hf_home = pathlib.Path(
        os.environ.get("HF_HUB_CACHE")
        or os.path.join(
            os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
            "hub",
        )
    )
    repo_slug = "models--" + model_id_or_path.replace("/", "--")
    snaps = sorted(glob.glob(str(hf_home / repo_slug / "snapshots" / "*")))
    for s in reversed(snaps):
        sp = pathlib.Path(s)
        if (sp / "model.safetensors").exists():
            return sp
    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

    return pathlib.Path(
        snapshot_download(
            model_id_or_path, allow_patterns=["*.json", "model.safetensors"]
        )
    )


def run_packer_cli(
    pack_fn: Any,
    *,
    description: str | None = None,
    cache_subdir: str | None = None,
    model_arg: str = "model_id",
    model_help: str | None = None,
    default_model: str | None = None,
    out_fn: Any = None,
    print_packed: bool = True,
) -> None:
    """Shared argparse CLI entrypoint for standard ``<model_id> [-o OUT] [--force]`` packers."""
    ap = argparse.ArgumentParser(description=description)
    kw: dict[str, Any] = {}
    if default_model is not None:
        kw["nargs"] = "?"
        kw["default"] = default_model
    if model_help is not None:
        kw["help"] = model_help
    ap.add_argument(model_arg, **kw)
    ap.add_argument("-o", "--out", default=None, help="Output .tfw path")
    ap.add_argument(
        "--force", action="store_true", help="Repack even if the cache is fresh"
    )
    args = ap.parse_args()
    model_val = getattr(args, model_arg)
    out = args.out
    if out is None:
        slug = str(model_val).strip("/").replace("/", "__")
        if out_fn is not None:
            out = str(out_fn(slug))
        else:
            from tinyfused_runtime.packers._tfw import default_cache_dir

            out = str(default_cache_dir(cache_subdir or "packers") / f"{slug}.tfw")
    packed = pack_fn(model_val, out, force=args.force)
    if print_packed:
        print(f"Packed {model_val} -> {packed}")


def make_packer_main(pack_fn: Any, **kwargs: Any) -> Callable[[], None]:
    """Return a standard ``main()`` CLI function delegating to :func:`run_packer_cli`."""

    def main() -> None:
        run_packer_cli(pack_fn, **kwargs)

    return main


def safetensors_get_f32(st: Any, key: str) -> np.ndarray:
    """Read a tensor from a ``safetensors.safe_open`` handle as float32 (incl. BF16)."""
    arr = st.get_tensor(key)
    if arr.dtype == np.float32:
        return arr
    if arr.dtype == np.float16:
        return arr.astype(np.float32)
    if str(arr.dtype) == "bfloat16":
        u16 = arr.view(np.uint16).astype(np.uint32) << 16
        return u16.view(np.float32)
    return arr.astype(np.float32)


try:
    from safetensors import safe_open as safe_open  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency only needed during packing

    def safe_open(*args: Any, **kwargs: Any) -> Any:
        raise ImportError(
            "`safetensors` is required to pack HuggingFace checkpoints: pip install safetensors"
        )


def compute_llama3_inv_freq(
    head_dim: int = 64,
    theta: float = 500000.0,
    factor: float = 8.0,
    low_freq_factor: float = 1.0,
    high_freq_factor: float = 4.0,
    original_max_len: int = 8192,
) -> np.ndarray:
    """Compute exact FP64 -> FP32 Llama-3 wavelength-scaled RoPE inverse frequencies."""
    exponents = np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim)
    inv_freq = 1.0 / (theta**exponents)
    wavelen = 2.0 * np.pi / inv_freq
    low_wavelen = float(original_max_len) / low_freq_factor
    high_wavelen = float(original_max_len) / high_freq_factor
    smooth = (float(original_max_len) / wavelen - low_freq_factor) / (
        high_freq_factor - low_freq_factor
    )
    blended = (1.0 - smooth) * inv_freq / factor + smooth * inv_freq
    out = np.where(
        wavelen < high_wavelen,
        inv_freq,
        np.where(wavelen > low_wavelen, inv_freq / factor, blended),
    )
    return np.ascontiguousarray(out.astype(np.float32))


def extract_rope_settings(
    llama_cfg: Any,
) -> tuple[float, float, float, float, int]:
    """Read Llama-3 RoPE settings from transformers 4 (rope_scaling) or 5 (rope_parameters)."""
    llama_map: Mapping[str, Any] = llama_cfg if isinstance(llama_cfg, Mapping) else {}
    rope_params = llama_map.get("rope_parameters")
    rp_map: Mapping[str, Any] = rope_params if isinstance(rope_params, Mapping) else {}
    rope_scaling = llama_map.get("rope_scaling")
    rs_map: Mapping[str, Any] = (
        rope_scaling if isinstance(rope_scaling, Mapping) else rp_map
    )
    raw_theta = llama_map.get("rope_theta")
    if raw_theta is None:
        raw_theta = rp_map.get("rope_theta")
    rope_theta = 500_000.0 if raw_theta is None else float(raw_theta)
    return (
        rope_theta,
        float(rs_map.get("factor", 8.0)),
        float(rs_map.get("low_freq_factor", 1.0)),
        float(rs_map.get("high_freq_factor", 4.0)),
        int(rs_map.get("original_max_position_embeddings", 8192)),
    )


def extract_pad_token_id(win_cfg: Any, default: int = 4254) -> int:
    """Read ``pad_token_id`` from a loudkit window block, tolerating explicit ``null``."""
    if not isinstance(win_cfg, Mapping):
        return default
    raw = win_cfg.get("pad_token_id")
    return default if raw is None else int(raw)


def pad_axis(arr: np.ndarray, axis: int, target: int, label: str = "axis") -> np.ndarray:
    """Zero-pad ``arr`` along ``axis`` up to ``target``, failing if ``arr`` is larger."""
    ax = axis if axis >= 0 else arr.ndim + axis
    cur = int(arr.shape[ax])
    if cur == target:
        return np.ascontiguousarray(arr)
    if cur > target:
        raise ValueError(f"Cannot pad {label} from {cur} down to {target}")
    shape = list(arr.shape)
    shape[ax] = target
    out = np.zeros(tuple(shape), dtype=arr.dtype)
    slices: list[slice] = [slice(None)] * arr.ndim
    slices[ax] = slice(0, cur)
    out[tuple(slices)] = arr
    return out
