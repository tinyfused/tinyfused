# SPDX-License-Identifier: MIT
"""Zero-PyTorch ``.tfw`` packer for the two neural stages of pyannote speaker diarization.

One packer, two model families, one canonical ``.tfw`` + ``.tfw.json`` layout that
the bare-Metal and bare-CUDA ``pyannote_diar`` engines both read:

- ``family = "pyannet"`` (``pyannote/segmentation-3.0``, MIT, gated): SincNet
  front end + 4-layer BiLSTM (H=128) + powerset classifier. The parametric sinc
  filterbank (``low_hz_``, ``band_hz_``, half Hamming window) is evaluated here in
  float64 into a static ``[80, 256]`` Conv1d weight, so the engines never run
  trigonometry. LSTM gate rows are interleaved (row ``4*j + gate``) so the four
  gates of hidden unit ``j`` sit in adjacent SIMD lanes; ``W_hh`` stays FP32 (an
  FP16 ``W_hh`` flips powerset decisions over 589 recurrent steps). The 60-channel
  SincNet convs are zero-padded to 64 so every GEMM dimension is a multiple of 8.
- ``family = "wespeaker_resnet34"`` (``pyannote/wespeaker-voxceleb-resnet34-LM``,
  CC-BY-4.0, ungated): Kaldi fbank tables (Hamming window, mel banks, FFT
  twiddles) + ResNet34 (``m_channels=32``) with every BatchNorm2d folded into its
  Conv2d in float64 and stored FP32 (FP16 conv weights or activations drop
  embeddings pooled over 2-3 frames to cos 0.99998 against PyTorch), + the
  ``seg_1`` projection after temporal statistics pooling.

Checkpoints are read without PyTorch: ``.safetensors`` directly, PyTorch zip files
(``pytorch_model.bin``) through the strict allowlist unpickler of
the package `tfw` module, extended only with inert stand-ins for the four metadata
classes pyannote pickles next to the weights.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import pathlib
import struct
import urllib.request
import zipfile
from itertools import combinations
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._common import make_packer_main
from ._tfw import (
    TfwWriter,
    TorchTensor,
    TorchZip,
    _SafeUnpickler,
    atomic_output,
    cache_is_fresh,
    default_cache_dir,
    source_signature,
    tfw_sidecar_path,
)

PACKER_FORMAT = "tfw_pyannote_diar"
FAMILY_SEGMENTATION = "pyannet"
FAMILY_EMBEDDING = "wespeaker_resnet34"
SEGMENTATION_REPO = "pyannote/segmentation-3.0"
EMBEDDING_REPO = "pyannote/wespeaker-voxceleb-resnet34-LM"
# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "pyannote-diar-fp32-conv"

SAMPLE_RATE = 16000
SINC_FILTERS = 80
SINC_KERNEL = 251
SINC_KERNEL_PADDED = 256
SINC_MIN_LOW_HZ = 50.0
SINC_MIN_BAND_HZ = 50.0
CONV_CHANNELS = 60
CONV_CHANNELS_PADDED = 64
LSTM_HIDDEN = 128
RESNET_BLOCKS = (3, 4, 6, 3)
RESNET_CHANNELS = 32
BN_EPS = 1e-5
FBANK_FRAME = 400
FBANK_SHIFT = 160
FBANK_FFT = 512
FBANK_MELS = 80
FBANK_LOW_HZ = 20.0
FBANK_PREEMPH = 0.97
FBANK_SCALE = 32768.0
FBANK_LOG_FLOOR = float(np.finfo(np.float32).eps)
EMBED_MIN_SAMPLES = FBANK_FRAME

_ST_DTYPES: dict[str, str] = {
    "F32": "<f4",
    "F16": "<f2",
    "BF16": "<u2",
    "F64": "<f8",
    "I64": "<i8",
    "I32": "<i4",
    "I16": "<i2",
    "I8": "i1",
    "U8": "u1",
    "BOOL": "?",
}


# ---------------------------------------------------------------------------
# Checkpoint readers (no PyTorch)
# ---------------------------------------------------------------------------
class _InertRecord:
    """Stand-in for metadata objects pickled next to the weights; runs no code."""

    def __init__(self, *args: Any) -> None:
        self.args = args
        self.state: Any = None

    def __setstate__(self, state: Any) -> None:
        self.args = ()
        self.state = state


class _InertVersion(str):
    """Stand-in for ``torch.torch_version.TorchVersion`` (a ``str`` subclass)."""


_METADATA_GLOBALS: dict[tuple[str, str], type] = {
    ("torch.torch_version", "TorchVersion"): _InertVersion,
    ("pyannote.audio.core.task", "Specifications"): _InertRecord,
    ("pyannote.audio.core.task", "Problem"): _InertRecord,
    ("pyannote.audio.core.task", "Resolution"): _InertRecord,
}


class _CheckpointUnpickler(_SafeUnpickler):
    """The strict tensor allowlist plus inert stand-ins for pyannote metadata."""

    def find_class(self, module: str, name: str) -> Any:
        stub = _METADATA_GLOBALS.get((module, name))
        if stub is not None:
            return stub
        return super().find_class(module, name)


def _read_safetensors(path: pathlib.Path) -> dict[str, Any]:
    data = path.read_bytes()
    if len(data) < 8:
        raise ValueError(f"File too small to be safetensors: {path}")
    (header_len,) = struct.unpack("<Q", data[:8])
    if header_len == 0 or header_len > (64 << 20) or 8 + header_len > len(data):
        raise ValueError(f"Invalid safetensors header length {header_len} in {path}")
    header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    if not isinstance(header, dict):
        raise TypeError(f"Safetensors header is not a JSON object: {path}")
    base = 8 + header_len
    return {
        str(name): _safetensors_entry(data, base, str(name), entry, path)
        for name, entry in header.items()
        if name != "__metadata__"
    }


def _safetensors_entry(
    data: bytes, base: int, name: str, entry: Any, path: pathlib.Path
) -> Any:
    try:
        dtype = np.dtype(_ST_DTYPES[str(entry["dtype"])])
        shape = tuple(int(d) for d in entry["shape"])
        start, end = (int(v) for v in entry["data_offsets"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Malformed safetensors entry {name!r} in {path}: {exc}"
        ) from None
    numel = math.prod(shape)
    if (
        min(start, end, *shape, 0) < 0
        or end - start != numel * dtype.itemsize
        or base + end > len(data)
    ):
        raise ValueError(f"Out-of-bounds safetensors tensor {name!r} in {path}")
    arr = np.frombuffer(data, dtype=dtype, count=numel, offset=base + start).reshape(
        shape
    )
    if entry["dtype"] == "BF16":
        return (arr.astype(np.uint32) << 16).view(np.float32)
    return np.array(arr)


def _read_torch_zip(path: pathlib.Path) -> tuple[dict[str, Any], Any]:
    with zipfile.ZipFile(path) as zf:
        pkl = next((n for n in zf.namelist() if n.endswith("data.pkl")), None)
        if pkl is None:
            raise ValueError(f"No data.pkl inside {path}; not a PyTorch zip checkpoint")
        root = _CheckpointUnpickler(io.BytesIO(zf.read(pkl))).load()
    state = root.get("state_dict", root) if isinstance(root, dict) else None
    if not isinstance(state, dict):
        raise TypeError(f"{path} holds no state_dict mapping")
    with TorchZip(path) as reader:
        tensors = {
            str(k): reader.array(v)
            for k, v in state.items()
            if isinstance(v, TorchTensor)
        }
    meta = root.get("pyannote.audio") if isinstance(root, dict) else None
    return tensors, meta


def load_checkpoint(
    path: str | os.PathLike[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read a ``.safetensors`` or PyTorch zip checkpoint into NumPy arrays.

    Returns ``(state_dict, task)`` where ``task`` holds whatever pyannote task
    metadata the file carries (``classes``, ``powerset_max_classes``, ``duration``).
    """
    src = pathlib.Path(path)
    if src.suffix == ".safetensors":
        return _read_safetensors(src), {}
    tensors, meta = _read_torch_zip(src)
    return tensors, _task_metadata(meta)


def _task_metadata(meta: Any) -> dict[str, Any]:
    spec = meta.get("specifications") if isinstance(meta, dict) else None
    state = getattr(spec, "state", None)
    if not isinstance(state, dict):
        return {}
    keys = ("classes", "powerset_max_classes", "duration")
    return {k: state[k] for k in keys if state.get(k) is not None}


# ---------------------------------------------------------------------------
# Pure derivations (float64, then rounded once)
# ---------------------------------------------------------------------------
def sinc_filterbank(
    low_hz: Any,
    band_hz: Any,
    window_half: Any,
    n_half: Any,
    *,
    min_low_hz: float = SINC_MIN_LOW_HZ,
    min_band_hz: float = SINC_MIN_BAND_HZ,
    sample_rate: float = float(SAMPLE_RATE),
) -> Any:
    """Evaluate asteroid ``ParamSincFB.filters()`` in float64: ``[2*P, 2*half+1]``.

    Rows ``0..P-1`` are the even (cos) band-pass filters and ``P..2P-1`` the odd
    (sin) ones, matching ``torch.cat([cos_filters, sin_filters])``.
    """
    low = min_low_hz + np.abs(np.asarray(low_hz, np.float64).reshape(-1, 1))
    high = np.clip(
        low + min_band_hz + np.abs(np.asarray(band_hz, np.float64).reshape(-1, 1)),
        min_low_hz,
        sample_rate / 2,
    )
    n_ = np.asarray(n_half, np.float64).reshape(1, -1)
    window = np.asarray(window_half, np.float64).reshape(1, -1)
    band = (high - low)[:, 0]
    ft_low, ft_high = low @ n_, high @ n_
    cos_left = (np.sin(ft_high) - np.sin(ft_low)) / (n_ / 2) * window
    sin_left = (np.cos(ft_low) - np.cos(ft_high)) / (n_ / 2) * window
    cos_f = np.concatenate([cos_left, 2 * band[:, None], cos_left[:, ::-1]], axis=1)
    sin_f = np.concatenate(
        [sin_left, np.zeros_like(band[:, None]), -sin_left[:, ::-1]], axis=1
    )
    return (
        np.concatenate([cos_f, sin_f], axis=0)
        / np.concatenate([2 * band, 2 * band])[:, None]
    )


def fold_batchnorm(
    conv_w: Any, gamma: Any, beta: Any, mean: Any, var: Any, eps: float = BN_EPS
) -> tuple[Any, Any]:
    """Fold an inference BatchNorm into the preceding bias-free conv (float64)."""
    scale = np.asarray(gamma, np.float64) / np.sqrt(np.asarray(var, np.float64) + eps)
    w = np.asarray(conv_w, np.float64) * scale.reshape(
        -1, *([1] * (np.ndim(conv_w) - 1))
    )
    b = np.asarray(beta, np.float64) - np.asarray(mean, np.float64) * scale
    return w, b


def powerset_mapping(num_speakers: int, max_per_frame: int) -> Any:
    """pyannote ``Powerset.mapping``: one row per speaker set, in ``combinations`` order."""
    sets = [
        s
        for k in range(max_per_frame + 1)
        for s in combinations(range(num_speakers), k)
    ]
    mapping = np.zeros((len(sets), num_speakers), dtype=np.float32)
    for row, members in enumerate(sets):
        mapping[row, list(members)] = 1.0
    return mapping


def lstm_gate_permutation(hidden: int = LSTM_HIDDEN) -> Any:
    """Row order ``4*j + gate`` from PyTorch's ``[i; f; g; o]`` stacking."""
    return np.array(
        [g * hidden + j for j in range(hidden) for g in range(4)], dtype=np.int64
    )


def _mel_scale(freq: Any) -> Any:
    return 1127.0 * np.log(1.0 + np.asarray(freq, np.float64) / 700.0)


def kaldi_mel_banks(
    num_bins: int = FBANK_MELS,
    n_fft: int = FBANK_FFT,
    sample_rate: float = float(SAMPLE_RATE),
    low_freq: float = FBANK_LOW_HZ,
) -> Any:
    """torchaudio ``kaldi.get_mel_banks`` (no VTLN), float64: ``[num_bins, n_fft // 2]``."""
    mel_low, mel_high = _mel_scale(low_freq), _mel_scale(sample_rate / 2)
    delta = (mel_high - mel_low) / (num_bins + 1)
    left = mel_low + np.arange(num_bins, dtype=np.float64)[:, None] * delta
    center, right = left + delta, left + 2 * delta
    mel = _mel_scale((sample_rate / n_fft) * np.arange(n_fft // 2, dtype=np.float64))[
        None, :
    ]
    up = (mel - left) / (center - left)
    down = (right - mel) / (right - center)
    return np.maximum(0.0, np.minimum(up, down))


def mel_bin_ranges(mel: Any) -> Any:
    """First and one-past-last nonzero FFT bin of every mel filter: ``int32 [num_bins, 2]``."""
    ranges = np.zeros((mel.shape[0], 2), dtype=np.int32)
    for row, weights in enumerate(mel):
        nz = np.flatnonzero(weights)
        if nz.size:
            ranges[row] = (nz[0], nz[-1] + 1)
    return ranges


def kaldi_hamming(length: int = FBANK_FRAME) -> Any:
    """``torch.hamming_window(length, periodic=False)`` in float64."""
    return 0.54 - 0.46 * np.cos(
        2.0 * np.pi * np.arange(length, dtype=np.float64) / (length - 1)
    )


def fft_twiddles(n_fft: int = FBANK_FFT) -> Any:
    """``[n_fft // 2, 2]`` of ``(cos, -sin)(2 pi k / n_fft)`` for a radix-2 forward FFT."""
    ang = 2.0 * np.pi * np.arange(n_fft // 2, dtype=np.float64) / n_fft
    return np.stack([np.cos(ang), -np.sin(ang)], axis=1)


# ---------------------------------------------------------------------------
# Family detection and strict key validation
# ---------------------------------------------------------------------------
def detect_family(keys: set[str]) -> str:
    """Return ``"pyannet"`` or ``"wespeaker_resnet34"`` from checkpoint keys."""
    if "sincnet.conv1d.0.filterbank.low_hz_" in keys and "classifier.weight" in keys:
        return FAMILY_SEGMENTATION
    if "resnet.seg_1.weight" in keys and "resnet.conv1.weight" in keys:
        return FAMILY_EMBEDDING
    raise ValueError(
        "Checkpoint is neither a pyannote PyanNet (sincnet.*/lstm.*/classifier.*) nor a "
        "WeSpeaker ResNet34 (resnet.*) state_dict"
    )


def _require(state: dict[str, Any], key: str, shape: tuple[int, ...]) -> Any:
    if key not in state:
        raise KeyError(f"Missing tensor {key!r} in checkpoint")
    arr = np.asarray(state[key])
    if tuple(arr.shape) != shape:
        raise ValueError(
            f"Tensor {key!r} has shape {tuple(arr.shape)}, expected {shape}"
        )
    return arr.astype(np.float64)


def _reject_unknown(
    state: dict[str, Any], used: set[str], ignorable: tuple[str, ...]
) -> None:
    extra = sorted(k for k in state if k not in used and not k.endswith(ignorable))
    if extra:
        raise ValueError(f"Unsupported extra tensors in checkpoint: {extra[:8]}")


class _Packer:
    """Collects tensors in write order, tracking which checkpoint keys were consumed."""

    def __init__(self, state: dict[str, Any]) -> None:
        self.state = state
        self.used: set[str] = set()
        self.tensors: list[tuple[str, Any]] = []

    def get(self, key: str, shape: tuple[int, ...]) -> Any:
        self.used.add(key)
        return _require(self.state, key, shape)

    def put(self, name: str, arr: Any, dtype: Any) -> None:
        self.tensors.append((name, np.ascontiguousarray(np.asarray(arr), dtype=dtype)))


# ---------------------------------------------------------------------------
# PyanNet (segmentation)
# ---------------------------------------------------------------------------
def _segmentation_task(
    task: dict[str, Any], num_classes: int
) -> tuple[int, int, float]:
    classes = task.get("classes")
    num_speakers = len(classes) if isinstance(classes, (list, tuple)) else 3
    max_per_frame = int(task.get("powerset_max_classes") or 2)
    duration = float(task.get("duration") or 10.0)
    expected = len(powerset_mapping(num_speakers, max_per_frame))
    if expected != num_classes:
        raise ValueError(
            f"Classifier has {num_classes} outputs but a {num_speakers}-speaker powerset "
            f"(max {max_per_frame} per frame) has {expected}"
        )
    return num_speakers, max_per_frame, duration


def _pack_sincnet(pk: _Packer, filters: Any = None) -> None:
    p = "sincnet."
    half = SINC_KERNEL // 2
    window = pk.get(p + "conv1d.0.filterbank.window_", (half,))
    n_half = pk.get(p + "conv1d.0.filterbank.n_", (1, half))
    expected_n = 2 * np.pi * np.arange(-half, 0, dtype=np.float64) / SAMPLE_RATE
    if not np.allclose(n_half.ravel(), expected_n, rtol=1e-6, atol=1e-9):
        raise ValueError(
            "ParamSincFB n_ buffer does not match a 16 kHz, 251-tap filterbank"
        )
    low = pk.get(p + "conv1d.0.filterbank.low_hz_", (SINC_FILTERS // 2, 1))
    band = pk.get(p + "conv1d.0.filterbank.band_hz_", (SINC_FILTERS // 2, 1))
    if filters is None:
        filters = sinc_filterbank(low, band, window, n_half)
    elif (
        filters.shape != (SINC_FILTERS, SINC_KERNEL)
        or filters.dtype != np.float32
        or not np.isfinite(filters).all()
    ):
        raise ValueError("invalid ParamSincFB filters")
    padded = np.zeros((SINC_FILTERS, SINC_KERNEL_PADDED), dtype=np.float64)
    padded[:, :SINC_KERNEL] = filters
    wav_norm = np.zeros(4)
    wav_norm[0] = pk.get(p + "wav_norm1d.weight", (1,))[0]
    wav_norm[1] = pk.get(p + "wav_norm1d.bias", (1,))[0]
    pk.put("sinc.wav_norm", wav_norm, np.float32)
    pk.put("sinc.filters", padded, np.float32)
    for i, ch in enumerate((SINC_FILTERS, CONV_CHANNELS, CONV_CHANNELS)):
        width = SINC_FILTERS if i == 0 else CONV_CHANNELS_PADDED
        norm = np.zeros((2, width))
        norm[0, :ch] = pk.get(f"{p}norm1d.{i}.weight", (ch,))
        norm[1, :ch] = pk.get(f"{p}norm1d.{i}.bias", (ch,))
        pk.put(f"sinc.norm{i}", norm, np.float32)
    for i, (cin, cin_pad) in enumerate(
        ((SINC_FILTERS, SINC_FILTERS), (CONV_CHANNELS, CONV_CHANNELS_PADDED)), start=1
    ):
        w = pk.get(f"{p}conv1d.{i}.weight", (CONV_CHANNELS, cin, 5))
        tap_major = np.zeros((CONV_CHANNELS_PADDED, 5, cin_pad))
        tap_major[:CONV_CHANNELS, :, :cin] = w.transpose(0, 2, 1)
        bias = np.zeros(CONV_CHANNELS_PADDED)
        bias[:CONV_CHANNELS] = pk.get(f"{p}conv1d.{i}.bias", (CONV_CHANNELS,))
        pk.put(
            f"sinc.conv{i}.w",
            tap_major.reshape(CONV_CHANNELS_PADDED, 5 * cin_pad),
            np.float32,
        )
        pk.put(f"sinc.conv{i}.b", bias, np.float32)


def _count_lstm_layers(state: dict[str, Any]) -> int:
    layers = 0
    while f"lstm.weight_ih_l{layers}" in state:
        layers += 1
    return layers


def _pack_lstm(pk: _Packer, num_layers: int) -> None:
    perm = lstm_gate_permutation()
    gates = 4 * LSTM_HIDDEN
    for layer in range(num_layers):
        in_dim = CONV_CHANNELS if layer == 0 else 2 * LSTM_HIDDEN
        in_pad = CONV_CHANNELS_PADDED if layer == 0 else 2 * LSTM_HIDDEN
        w_ih, w_hh, bias = [], [], []
        for sfx in ("", "_reverse"):
            key = f"l{layer}{sfx}"
            padded = np.zeros((gates, in_pad))
            padded[:, :in_dim] = pk.get(f"lstm.weight_ih_{key}", (gates, in_dim))
            w_ih.append(padded[perm])
            w_hh.append(pk.get(f"lstm.weight_hh_{key}", (gates, LSTM_HIDDEN))[perm])
            b = pk.get(f"lstm.bias_ih_{key}", (gates,)) + pk.get(
                f"lstm.bias_hh_{key}", (gates,)
            )
            bias.append(b[perm])
        pk.put(f"lstm.{layer}.w_ih", np.concatenate(w_ih), np.float32)
        pk.put(f"lstm.{layer}.bias", np.concatenate(bias), np.float32)
        pk.put(f"lstm.{layer}.w_hh", np.concatenate(w_hh), np.float32)


def _pack_head(pk: _Packer) -> int:
    pk.put("head.lin0.w", pk.get("linear.0.weight", (128, 2 * LSTM_HIDDEN)), np.float32)
    pk.put("head.lin0.b", pk.get("linear.0.bias", (128,)), np.float32)
    pk.put("head.lin1.w", pk.get("linear.1.weight", (128, 128)), np.float32)
    pk.put("head.lin1.b", pk.get("linear.1.bias", (128,)), np.float32)
    num_classes = int(
        np.asarray(pk.state.get("classifier.weight", np.zeros((0, 0)))).shape[0]
    )
    pk.put("head.cls.w", pk.get("classifier.weight", (num_classes, 128)), np.float32)
    pk.put("head.cls.b", pk.get("classifier.bias", (num_classes,)), np.float32)
    return num_classes


def pack_segmentation(
    state: dict[str, Any],
    task: dict[str, Any],
    sinc_stride: int = 10,
    *,
    sinc_filters: Any = None,
) -> tuple[list[tuple[str, Any]], dict[str, Any]]:
    """Validate a PyanNet state_dict and lay it out for the engines."""
    num_layers = _count_lstm_layers(state)
    if num_layers < 1:
        raise ValueError("PyanNet checkpoint has no lstm.weight_ih_l0")
    pk = _Packer(state)
    _pack_sincnet(pk, sinc_filters)
    _pack_lstm(pk, num_layers)
    num_classes = _pack_head(pk)
    _reject_unknown(state, pk.used, ())
    num_speakers, max_per_frame, duration = _segmentation_task(task, num_classes)
    config = {
        "family": FAMILY_SEGMENTATION,
        "sample_rate": SAMPLE_RATE,
        "chunk_duration": duration,
        "chunk_samples": round(duration * SAMPLE_RATE),
        "sinc_filters": SINC_FILTERS,
        "sinc_kernel": SINC_KERNEL,
        "sinc_kernel_padded": SINC_KERNEL_PADDED,
        "sinc_stride": int(sinc_stride),
        "conv_channels": CONV_CHANNELS,
        "conv_channels_padded": CONV_CHANNELS_PADDED,
        "conv_kernel": 5,
        "pool": 3,
        "lstm_layers": num_layers,
        "lstm_hidden": LSTM_HIDDEN,
        "linear_hidden": 128,
        "num_classes": num_classes,
        "num_speakers": num_speakers,
        "max_speakers_per_frame": max_per_frame,
        "powerset_mapping": powerset_mapping(num_speakers, max_per_frame)
        .astype(int)
        .tolist(),
        "inorm_eps": 1e-5,
        "leaky_slope": 0.01,
    }
    return pk.tensors, config


# ---------------------------------------------------------------------------
# WeSpeaker ResNet34 (embedding)
# ---------------------------------------------------------------------------
def _fold_conv(
    pk: _Packer, conv: str, bn: str, cout: int, cin: int, k: int
) -> tuple[Any, Any]:
    w = pk.get(conv + ".weight", (cout, cin, k, k))
    folded = fold_batchnorm(
        w,
        pk.get(bn + ".weight", (cout,)),
        pk.get(bn + ".bias", (cout,)),
        pk.get(bn + ".running_mean", (cout,)),
        pk.get(bn + ".running_var", (cout,)),
    )
    return folded[0].transpose(2, 3, 1, 0).reshape(k * k, cin, cout), folded[1]


def _pack_block(pk: _Packer, stage: int, idx: int, cin: int, cout: int) -> None:
    src, dst = f"resnet.layer{stage}.{idx}", f"res.{stage}.{idx}"
    w, b = _fold_conv(pk, src + ".conv1", src + ".bn1", cout, cin, 3)
    pk.put(dst + ".conv1.w", w, np.float32)
    pk.put(dst + ".conv1.b", b, np.float32)
    w, b = _fold_conv(pk, src + ".conv2", src + ".bn2", cout, cout, 3)
    pk.put(dst + ".conv2.w", w, np.float32)
    pk.put(dst + ".conv2.b", b, np.float32)
    if cin != cout:
        w, b = _fold_conv(pk, src + ".shortcut.0", src + ".shortcut.1", cout, cin, 1)
        pk.put(dst + ".short.w", w, np.float32)
        pk.put(dst + ".short.b", b, np.float32)


def pack_embedding(
    state: dict[str, Any],
) -> tuple[list[tuple[str, Any]], dict[str, Any]]:
    """Validate a WeSpeaker ResNet34 state_dict and lay it out for the engines."""
    pk = _Packer(state)
    mel = kaldi_mel_banks()
    pk.put("fbank.window", kaldi_hamming(), np.float32)
    pk.put("fbank.mel", mel, np.float32)
    pk.put("fbank.mel_range", mel_bin_ranges(mel), np.int32)
    pk.put("fbank.twiddle", fft_twiddles(), np.float32)
    w, b = _fold_conv(pk, "resnet.conv1", "resnet.bn1", RESNET_CHANNELS, 1, 3)
    pk.put("stem.w", w.reshape(9, RESNET_CHANNELS), np.float32)
    pk.put("stem.b", b, np.float32)
    cin = RESNET_CHANNELS
    for stage, blocks in enumerate(RESNET_BLOCKS, start=1):
        cout = RESNET_CHANNELS << (stage - 1)
        for idx in range(blocks):
            _pack_block(pk, stage, idx, cin, cout)
            cin = cout
    stats_dim = 2 * cin * (FBANK_MELS // 8)
    embed_dim = int(
        np.asarray(state.get("resnet.seg_1.weight", np.zeros((0, 0)))).shape[0]
    )
    pk.put(
        "pool.seg1.w", pk.get("resnet.seg_1.weight", (embed_dim, stats_dim)), np.float32
    )
    pk.put("pool.seg1.b", pk.get("resnet.seg_1.bias", (embed_dim,)), np.float32)
    _reject_unknown(state, pk.used, ("num_batches_tracked",))
    config = {
        "family": FAMILY_EMBEDDING,
        "sample_rate": SAMPLE_RATE,
        "frame_length": FBANK_FRAME,
        "frame_shift": FBANK_SHIFT,
        "n_fft": FBANK_FFT,
        "num_mel_bins": FBANK_MELS,
        "preemphasis": FBANK_PREEMPH,
        "waveform_scale": FBANK_SCALE,
        "log_floor": FBANK_LOG_FLOOR,
        "m_channels": RESNET_CHANNELS,
        "num_blocks": list(RESNET_BLOCKS),
        "bn_eps": BN_EPS,
        "stats_dim": stats_dim,
        "embed_dim": embed_dim,
        "stats_eps": 1e-8,
        "min_num_samples": EMBED_MIN_SAMPLES,
    }
    return pk.tensors, config


# ---------------------------------------------------------------------------
# Source resolution, cache freshness and the packing entry point
# ---------------------------------------------------------------------------
def _hf_cache_dir(repo_id: str) -> pathlib.Path:
    base = default_cache_dir("hf_models")
    return base / repo_id.strip("/").replace("/", "__")


def _download(url: str, dst: pathlib.Path) -> None:
    if dst.is_file() and dst.stat().st_size > 0:
        return
    headers = {"User-Agent": "tinyfused/pyannote_diar"}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp, atomic_output(dst) as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)


def _checkpoint_in_dir(folder: pathlib.Path) -> pathlib.Path | None:
    for name in ("pytorch_model.bin", "model.safetensors"):
        if (folder / name).is_file():
            return folder / name
    found = sorted(folder.glob("*.safetensors"))
    return found[0] if found else None


def resolve_checkpoint(model: str | os.PathLike[str]) -> pathlib.Path:
    """Resolve a checkpoint file, a folder holding one, or a HuggingFace repo id."""
    local = pathlib.Path(model)
    if local.is_file():
        return local
    if local.is_dir():
        found = _checkpoint_in_dir(local)
        if found is None:
            raise FileNotFoundError(f"No pytorch_model.bin or *.safetensors in {local}")
        return found
    repo_id = str(model)
    cached = _hf_cache_dir(repo_id)
    found = _checkpoint_in_dir(cached) if cached.is_dir() else None
    if found is not None:
        return found
    _download(
        f"https://huggingface.co/{repo_id}/resolve/main/pytorch_model.bin",
        cached / "pytorch_model.bin",
    )
    return cached / "pytorch_model.bin"


def pack_pyannote_diar_weights(
    model: str | os.PathLike[str],
    out_tfw_path: str | os.PathLike[str],
    *,
    force: bool = False,
) -> pathlib.Path:
    """Pack a PyanNet or WeSpeaker ResNet34 checkpoint into one ``.tfw`` + sidecar.

    The family is detected from the checkpoint keys. A fresh cache (same source
    file name, size and mtime) is reused unless ``force`` is set.
    """
    out_tfw = pathlib.Path(out_tfw_path)
    ckpt = resolve_checkpoint(model)
    sig = source_signature(ckpt, version=PACK_VERSION)
    return _pack_resolved(ckpt, out_tfw, model_id=str(model), sig=sig, force=force)


def _pack_resolved(
    ckpt: pathlib.Path,
    out_tfw: pathlib.Path,
    *,
    model_id: str,
    sig: str,
    force: bool = False,
) -> pathlib.Path:
    if not force and cache_is_fresh(tfw_sidecar_path(out_tfw), sig, out_tfw):
        return out_tfw
    state, task = load_checkpoint(ckpt)
    return pack_state(state, task, out_tfw, model_id=model_id, sig=sig)


def pack_state(
    state: dict[str, Any],
    task: dict[str, Any],
    out_tfw: pathlib.Path,
    *,
    model_id: str,
    sig: str | None = None,
    sinc_filters: Any = None,
) -> pathlib.Path:
    """Write the validated weights of one already loaded network."""
    family = detect_family(set(state))
    if family == FAMILY_SEGMENTATION:
        tensors, config = pack_segmentation(state, task, sinc_filters=sinc_filters)
    else:
        tensors, config = pack_embedding(state)
    writer = TfwWriter(out_tfw)
    shapes: dict[str, list[int]] = {}
    dtypes: dict[str, str] = {}
    for name, arr in tensors:
        writer.write_tensor(name, arr)
        shapes[name] = [int(d) for d in arr.shape]
        dtypes[name] = arr.dtype.name
    return writer.finish(
        {
            "format": PACKER_FORMAT,
            "source_signature": sig,
            "model_id": model_id,
            "family": family,
            "config": config,
            "shapes": shapes,
            "dtypes": dtypes,
        }
    )


main = make_packer_main(
    pack_pyannote_diar_weights,
    description="Pack pyannote segmentation (PyanNet) or WeSpeaker ResNet34 weights into .tfw",
    cache_subdir="pyannote_diar",
    model_arg="model",
    model_help="HuggingFace repo id, checkpoint file, or folder",
)


if __name__ == "__main__":
    main()
