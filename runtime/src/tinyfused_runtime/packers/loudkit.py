# SPDX-License-Identifier: MIT
"""Shared zero-PyTorch ``.tfw`` weight packer for LoudKit & Chatterbox across CUDA and Metal."""

from __future__ import annotations

import json
import math
import mmap
import pathlib
import struct
import sys
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from numpy.typing import NDArray  # type: ignore[import-not-found]

_ST_DTYPES: dict[str, tuple[np.dtype[Any], int]] = {
    "F64": (np.dtype("<f8"), 8),
    "F32": (np.dtype("<f4"), 4),
    "F16": (np.dtype("<f2"), 2),
    "BF16": (np.dtype("<u2"), 2),
    "I64": (np.dtype("<i8"), 8),
    "I32": (np.dtype("<i4"), 4),
    "I16": (np.dtype("<i2"), 2),
    "I8": (np.dtype("i1"), 1),
    "U8": (np.dtype("u1"), 1),
    "BOOL": (np.dtype("?"), 1),
}

DEFAULT_SILENCE_IDS: tuple[int, ...] = (
    129, 463, 489, 604, 669, 697, 705, 1442, 1589, 1678, 1818, 2137, 2439, 2461,
    2577, 2799, 2893, 3059, 3238, 3418, 3504, 3859, 3896, 4015, 4097, 4254, 4299,
    5333, 5468, 5625, 6438,
)

_TOOM_TAPS = np.array(
    [
        [5, 0, 0, 0],
        [3 / 2, 3 / 2, 3 / 2, 3 / 2],
        [2 / 3, -2 / 3, 2 / 3, -2 / 3],
        [32 / 9, 16 / 9, 8 / 9, 4 / 9],
        [8 / 3, -4 / 3, 2 / 3, -1 / 3],
        [1 / 18, 1 / 9, 2 / 9, 4 / 9],
        [0, 0, 0, 5 / 2],
    ]
)


def compute_llama3_inv_freq(
    head_dim: int = 64,
    theta: float = 500000.0,
    factor: float = 8.0,
    low_freq_factor: float = 1.0,
    high_freq_factor: float = 4.0,
    original_max_len: int = 8192,
) -> NDArray[np.float32]:
    """Compute Llama-3 scaled RoPE inverse frequencies (pure NumPy, zero safetensors import)."""
    idx = np.arange(0, head_dim, 2, dtype=np.float64)
    inv_freq = 1.0 / (theta ** (idx / float(head_dim)))
    wavelen = 2.0 * math.pi / inv_freq
    low_wl, high_wl = float(original_max_len) / low_freq_factor, float(original_max_len) / high_freq_factor
    smooth = (float(original_max_len) / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
    scaled = np.where(wavelen > low_wl, inv_freq / factor, inv_freq)
    scaled = np.where((wavelen >= high_wl) & (wavelen <= low_wl), (1.0 - smooth) * inv_freq / factor + smooth * inv_freq, scaled)
    return np.ascontiguousarray(scaled.astype(np.float32))


def _pad_axis(arr: NDArray[Any], axis: int, target: int, label: str) -> NDArray[Any]:
    cur = int(arr.shape[axis])
    if cur == target:
        return np.ascontiguousarray(arr)
    if cur > target:
        raise ValueError(f"Cannot shrink {label} from {cur} to {target}")
    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis] = (0, target - cur)
    return np.ascontiguousarray(np.pad(arr, pad_width, mode="constant", constant_values=0))


class SafetensorsReader:
    """Zero-dependency mmap reader for ``.safetensors`` files supporting F32/F16/BF16."""

    def __init__(self, path: str | pathlib.Path) -> None:
        self.path = pathlib.Path(path)
        self._fp = self.path.open("rb")
        self._size = self.path.stat().st_size
        if self._size < 8:
            self._fp.close()
            raise ValueError(f"File too small to be safetensors: {self.path}")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        (header_len,) = struct.unpack("<Q", self._mm[:8])
        if header_len == 0 or header_len > 100 * 1024 * 1024 or 8 + header_len > self._size:
            self.close()
            raise ValueError(f"Invalid safetensors header length {header_len} in {self.path}")
        raw_header = json.loads(self._mm[8 : 8 + header_len].decode("utf-8"))
        if not isinstance(raw_header, dict):
            self.close()
            raise ValueError(f"Safetensors header is not a JSON object: {self.path}")
        self._data_offset = 8 + header_len
        meta_obj = raw_header.pop("__metadata__", None)
        self.metadata: dict[str, str] = (
            {str(k): str(v) for k, v in meta_obj.items()} if isinstance(meta_obj, dict) else {}
        )
        self.entries: dict[str, dict[str, Any]] = {k: v for k, v in raw_header.items() if isinstance(v, dict)}

    def __enter__(self) -> SafetensorsReader:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        for attr in ("_mm", "_fp"):
            obj = getattr(self, attr, None)
            if obj is not None:
                obj.close()
                setattr(self, attr, None)

    def keys(self) -> list[str]:
        return list(self.entries.keys())

    def has(self, key: str) -> bool:
        return key in self.entries

    def shape(self, key: str) -> tuple[int, ...]:
        return tuple(int(d) for d in self.entries[key]["shape"])

    def dtype_name(self, key: str) -> str:
        return str(self.entries[key]["dtype"])

    def tensor(self, key: str) -> NDArray[Any]:
        if key not in self.entries:
            raise KeyError(f"Missing tensor {key!r} in {self.path}")
        entry = self.entries[key]
        dtype_tag = str(entry["dtype"])
        if dtype_tag not in _ST_DTYPES:
            raise ValueError(f"Unsupported safetensors dtype {dtype_tag!r} for {key!r}")
        np_dtype, itemsize = _ST_DTYPES[dtype_tag]
        shape = tuple(int(d) for d in entry["shape"])
        begin, end = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
        expected = math.prod(shape) * itemsize
        if begin < 0 or end < begin or self._data_offset + end > self._size or end - begin != expected:
            raise ValueError(f"Out-of-bounds safetensors slice for {key!r}: [{begin}, {end}) vs expected {expected}")
        view = np.frombuffer(
            self._mm, dtype=np_dtype, count=math.prod(shape), offset=self._data_offset + begin
        ).reshape(shape)
        if dtype_tag == "BF16":
            return np.ascontiguousarray((view.astype(np.uint32) << 16).view(np.float32))
        return np.array(view, copy=True)

    get_array = tensor

    def get_f32(self, key: str) -> np.ndarray:
        arr = self.tensor(key)
        return arr if arr.dtype == np.float32 else arr.astype(np.float32)

    def get_f16(self, key: str) -> np.ndarray:
        arr = self.tensor(key)
        return arr if arr.dtype == np.float16 else arr.astype(np.float16)


def _fold_weight_norm_f32(g_raw: np.ndarray, v_raw: np.ndarray) -> np.ndarray:
    g, v = g_raw.astype(np.float64), v_raw.astype(np.float64)
    axes = tuple(ax for ax, dim in enumerate(g.shape) if dim == 1) or tuple(range(1, v.ndim))
    return np.ascontiguousarray((g * (v / np.maximum(np.sqrt(np.sum(v * v, axis=axes, keepdims=True)), 1e-12))).astype(np.float32))


class MultiTensorStore:
    """Unified lookup across single-file LoudKit or split-file Chatterbox checkpoints."""

    def __init__(self, readers: list[tuple[str, SafetensorsReader]]) -> None:
        self._key_map: dict[str, tuple[SafetensorsReader, str]] = {
            (f"{pfx}{k}" if pfx and not k.startswith(pfx) else k): (r, k)
            for pfx, r in readers
            for k in r.keys()
        }

    def has(self, key: str) -> bool:
        return key in self._key_map

    def keys(self) -> set[str]:
        return set(self._key_map.keys())

    def shape(self, key: str) -> tuple[int, ...]:
        r, k = self._key_map[key]
        return r.shape(k)

    def _get(self, key: str) -> tuple[SafetensorsReader, str]:
        if key not in self._key_map:
            raise KeyError(f"Missing required tensor {key!r}")
        return self._key_map[key]

    def get_array(self, key: str) -> np.ndarray:
        r, k = self._get(key)
        return r.tensor(k)

    def get_f32(self, key: str) -> np.ndarray:
        r, k = self._get(key)
        return r.get_f32(k)

    def get_f16(self, key: str) -> np.ndarray:
        r, k = self._get(key)
        return r.get_f16(k)

    def get_conv_weight_f32(self, prefix: str) -> np.ndarray:
        if self.has(f"{prefix}.weight"):
            return self.get_f32(f"{prefix}.weight")
        for g_k, v_k in (
            (f"{prefix}.parametrizations.weight.original0", f"{prefix}.parametrizations.weight.original1"),
            (f"{prefix}.weight_g", f"{prefix}.weight_v"),
        ):
            if self.has(g_k) and self.has(v_k):
                return _fold_weight_norm_f32(self.get_f32(g_k), self.get_f32(v_k))
        raise KeyError(f"Missing conv weight (direct or weight_norm) for {prefix!r}")


def load_voice_safetensors(path: str | pathlib.Path) -> dict[str, Any]:
    """Load a LoudKit ``voices/*.safetensors`` voice profile with metadata."""
    voice_path = pathlib.Path(path)
    with SafetensorsReader(voice_path) as reader:
        header = json.loads(reader.metadata.get("voice", "{}") or "{}")
        ptok_key = "prompt_tokens" if reader.has("prompt_tokens") else "flow_prompt_tokens"
        pmel_key = "prompt_mel" if reader.has("prompt_mel") else "flow_prompt_mel"
        pmel = reader.tensor(pmel_key).astype(np.float32)
        if pmel.ndim == 3:
            pmel = pmel[0]
        if pmel.ndim == 2 and pmel.shape[0] != 80 and pmel.shape[1] == 80:
            pmel = np.ascontiguousarray(pmel.T)
        return {
            "name": str(header.get("name", voice_path.stem)),
            "language": str(header.get("language", "en")),
            "source_sample_rate": int(header.get("source_sample_rate", 24000)),
            "speaker_embedding": reader.tensor("speaker_embedding").astype(np.float32).reshape(-1),
            "flow_embedding": reader.tensor("flow_embedding").astype(np.float32).reshape(-1),
            "prompt_tokens": reader.tensor(ptok_key).astype(np.int64).reshape(-1),
            "prompt_mel": np.ascontiguousarray(pmel, dtype=np.float32),
            "cond_prompt_tokens": reader.tensor("cond_prompt_tokens").astype(np.int64).reshape(-1),
        }


def load_voice_profile_arrays(path: str | pathlib.Path) -> dict[str, np.ndarray]:
    """Read a LoudKit ``voices/*.safetensors`` file as raw numpy arrays."""
    vp = pathlib.Path(path)
    if not vp.is_file():
        raise FileNotFoundError(f"Voice profile not found: {vp}")
    with SafetensorsReader(vp) as reader:
        keys: Iterable[str] = ("speaker_embedding", "flow_embedding", "prompt_tokens", "prompt_mel", "cond_prompt_tokens")
        return {
            k: np.ascontiguousarray(reader.tensor(k), dtype=np.int64 if k.endswith("_tokens") else np.float32)
            for k in keys
        }


def _resolve_dir_sources(src: pathlib.Path) -> tuple[list[tuple[str, pathlib.Path]], str]:
    for name in ("loudr-1-turbo.safetensors", "loudr-1.safetensors"):
        if (cand := src / name).is_file():
            return [("", cand)], "loudkit"
    st_files = sorted(src.glob("*.safetensors"))
    for st_file in st_files:
        if st_file.name.startswith("loud"):
            return [("", st_file)], "loudkit"
    if (s3 := src / "s3gen.safetensors").is_file():
        for name in ("t3_mtl23ls_v2.safetensors", "t3_cfg.safetensors"):
            if (t3 := src / name).is_file():
                return [("t3.", t3), ("s3gen.", s3)], "chatterbox"
        t3_matches = [p for p in st_files if p.name.startswith("t3") and p.name != "s3gen.safetensors"]
        if t3_matches:
            return [("t3.", t3_matches[0]), ("s3gen.", s3)], "chatterbox"
    if len(st_files) == 1:
        return [("", st_files[0])], "loudkit"
    raise FileNotFoundError(f"No loudr-1 / loudr-1-turbo / chatterbox .safetensors files found in {src}")


def resolve_loudkit_sources(
    source: str | pathlib.Path, s3gen_path: str | pathlib.Path | None = None
) -> tuple[list[tuple[str, pathlib.Path]], str]:
    src = pathlib.Path(source)
    if s3gen_path is not None:
        s3p = pathlib.Path(s3gen_path)
        if not src.is_file():
            raise FileNotFoundError(f"Missing T3 checkpoint: {src}")
        if not s3p.is_file():
            raise FileNotFoundError(f"Missing S3Gen checkpoint: {s3p}")
        return [("t3.", src), ("s3gen.", s3p)], "chatterbox"
    if src.is_file():
        return [("", src)], "loudkit"
    if not src.is_dir():
        raise FileNotFoundError(f"Checkpoint path does not exist: {src}")
    return _resolve_dir_sources(src)


def _extract_manifest(readers: list[tuple[str, SafetensorsReader]]) -> dict[str, Any]:
    for _, reader in readers:
        if raw := reader.metadata.get("manifest"):
            if isinstance(parsed := json.loads(raw), dict):
                return dict(parsed)
    return {}


def _numbered_indices(keys: set[str], prefix: str, slot: int) -> list[int]:
    return sorted({int(p[slot]) for k in keys if k.startswith(prefix) and len(p := k.split(".")) > slot + 1 and p[slot].isdigit()})


def _detect_geometry(store: MultiTensorStore, manifest: Mapping[str, Any]) -> dict[str, int]:
    layers = _numbered_indices(store.keys(), "t3.tfmr.layers.", 3)
    if not layers or layers != list(range(len(layers))):
        raise ValueError(f"Non-contiguous or empty T3 layers found: {layers[:8]}")
    q_s, k_s = store.shape("t3.tfmr.layers.0.self_attn.q_proj.weight"), store.shape("t3.tfmr.layers.0.self_attn.k_proj.weight")
    llama = manifest.get("llama_config")
    hd = int(llama["head_dim"]) if isinstance(llama, Mapping) and "head_dim" in llama else 64
    if q_s[0] % hd != 0 or k_s[0] % hd != 0:
        raise ValueError(f"Unexpected T3 projection shapes q={q_s}, k={k_s}")
    mids = _numbered_indices(store.keys(), "s3gen.flow.decoder.estimator.mid_blocks.", 5)
    if not mids:
        raise ValueError("No s3gen.flow.decoder.estimator.mid_blocks.* tensors found")
    return {
        "n_layers": len(layers), "hidden": int(q_s[1]), "n_heads": int(q_s[0] // hd),
        "n_kv_heads": int(k_s[0] // hd), "head_dim": hd,
        "inter_orig": int(store.shape("t3.tfmr.layers.0.mlp.gate_proj.weight")[0]),
        "text_vocab": int(store.shape("t3.text_emb.weight")[0]),
        "speech_vocab": int(store.shape("t3.speech_emb.weight")[0]),
        "max_text_pos": int(store.shape("t3.text_pos_emb.emb.weight")[0]),
        "max_speech_pos": int(store.shape("t3.speech_pos_emb.emb.weight")[0]),
        "speaker_dim": int(store.shape("t3.cond_enc.spkr_enc.weight")[1]),
        "flow_spk_dim": int(store.shape("s3gen.flow.spk_embed_affine_layer.weight")[1]),
        "n_mid": len(mids),
        "has_mtp2": int(store.has("t3.head2.weight") and store.has("t3.fuse.0.weight")),
    }


def _resolve_variant_fields(
    geom: Mapping[str, int], manifest: Mapping[str, Any], source_kind: str, *, metal: bool
) -> dict[str, Any]:
    has_mtp2 = bool(geom["has_mtp2"])
    dec_blk = manifest.get("decode")
    manifest_dec = str(dec_blk.get("mode", "single")) if isinstance(dec_blk, Mapping) else ("fusion_mtp2" if has_mtp2 else "single")
    if metal and manifest_dec == "fusion_mtp2" and not has_mtp2:
        raise ValueError("Manifest declares fusion_mtp2 but t3.head2 / t3.fuse weights are absent")
    is_cb = (source_kind == "chatterbox" or (geom["n_layers"] >= 30 and not manifest)) if metal else (manifest.get("format") != "loudkit-checkpoint")
    if is_cb:
        return {
            "variant": "chatterbox-en" if geom["text_vocab"] <= 1024 else "chatterbox-mtl",
            "decode_mode": "fusion_mtp2" if has_mtp2 else "single",
            "flow_guidance": "cfg_dual_path", "flow_guidance_rate": 0.7, "euler_steps": 10, "t3_cfg_batch": 2,
            "window_mode": "ragged", "static_length": 0 if metal else 255,
            "static_prompt_tokens": 0 if metal else 238, "pad_token_id": 4254,
        }
    from ._common import extract_pad_token_id  # imports safetensors

    win = manifest.get("window")
    wmap: Mapping[str, Any] = win if isinstance(win, Mapping) else {}
    guidance = str(manifest.get("guidance", "single_path"))
    default_rate = 0.0 if (not metal or guidance == "single_path") else 0.7
    steps = int(manifest.get("n_cfm_timesteps", manifest.get("euler_steps", 1 if has_mtp2 else 2)))
    if metal:
        s_len, s_prompt, w_mode = int(wmap.get("static_length", 255) or 0), int(wmap.get("static_prompt_tokens", 238) or 0), "static"
    else:
        raw_sl = wmap.get("static_length") if isinstance(win, Mapping) else 255
        w_mode = "static" if raw_sl is not None else "ragged"
        s_len, s_prompt = (int(raw_sl) if raw_sl is not None else 255), int(wmap.get("static_prompt_tokens") or 238)
    return {
        "variant": "loudr-1-turbo" if has_mtp2 else "loudr-1",
        "decode_mode": ("fusion_mtp2" if has_mtp2 else "single") if metal else manifest_dec,
        "flow_guidance": guidance, "flow_guidance_rate": float(manifest.get("guidance_rate", default_rate)),
        "euler_steps": steps, "t3_cfg_batch": 1, "window_mode": w_mode,
        "static_length": s_len, "static_prompt_tokens": s_prompt,
        "pad_token_id": extract_pad_token_id(wmap) if (metal or isinstance(win, Mapping)) else 4254,
    }


def _build_config_meta(
    geom: Mapping[str, int], manifest: Mapping[str, Any], source_kind: str, *, metal: bool, estimator_fp32: bool = False
) -> dict[str, Any]:
    from ._common import extract_rope_settings  # imports safetensors

    v = _resolve_variant_fields(geom, manifest, source_kind, metal=metal)
    llama = manifest.get("llama_config") if isinstance(manifest.get("llama_config"), Mapping) else {}
    st = manifest.get("speech_tokens") if isinstance(manifest.get("speech_tokens"), Mapping) else {}
    r_theta, r_fac, r_low, r_high, r_orig = extract_rope_settings(llama)
    sr = int(manifest.get("sample_rate", 24000))
    if metal:
        return {
            "variant": v["variant"], "decode_mode": v["decode_mode"],
            "flow_guidance": v["flow_guidance"], "flow_guidance_rate": v["flow_guidance_rate"],
            "euler_steps": v["euler_steps"], "t3_cfg_batch": v["t3_cfg_batch"],
            "t3_n_layers": geom["n_layers"], "t3_hidden": geom["hidden"],
            "t3_n_heads": geom["n_heads"], "t3_n_kv_heads": geom["n_kv_heads"],
            "t3_head_dim": geom["head_dim"], "t3_inter_orig": geom["inter_orig"],
            "t3_inter_pad": ((geom["inter_orig"] + 31) // 32) * 32,
            "t3_rms_eps": float(llama.get("rms_norm_eps", 1e-5)),
            "t3_rope_theta": r_theta, "t3_rope_factor": r_fac,
            "t3_rope_low_freq": r_low, "t3_rope_high_freq": r_high, "t3_rope_orig_max": r_orig,
            "t3_text_vocab": geom["text_vocab"], "t3_speech_vocab": geom["speech_vocab"],
            "t3_start_speech": int(st.get("start", 6561)), "t3_stop_speech": int(st.get("stop", 6562)),
            "t3_max_text_pos": geom["max_text_pos"], "t3_max_speech_pos": geom["max_speech_pos"],
            "flow_enc_dim": 512, "flow_enc_heads": 8, "flow_enc_ff": 2048,
            "flow_enc_blocks": 6, "flow_enc_up_blocks": 4,
            "flow_est_dim": 256, "flow_est_n_mid": geom["n_mid"], "flow_est_n_tf": 4,
            "flow_est_heads": 8, "flow_est_hd": 64,
            "static_length": v["static_length"], "static_prompt_tokens": v["static_prompt_tokens"],
            "pad_token_id": v["pad_token_id"], "sample_rate": sr,
        }
    return {
        "model_variant": v["variant"], "hidden_size": geom["hidden"], "n_layers": geom["n_layers"],
        "n_heads": geom["n_heads"], "n_kv_heads": geom["n_kv_heads"], "head_dim": geom["head_dim"],
        "intermediate_size": geom["inter_orig"], "intermediate_pad": ((geom["inter_orig"] + 63) // 64) * 64,
        "rms_norm_eps": float(llama.get("rms_norm_eps", 1e-5)),
        "rope_theta": r_theta, "rope_factor": r_fac, "rope_low_freq_factor": r_low,
        "rope_high_freq_factor": r_high, "rope_orig_max_pos": r_orig,
        "text_vocab": geom["text_vocab"], "speech_vocab": geom["speech_vocab"],
        "max_text_pos": geom["max_text_pos"], "max_speech_pos": geom["max_speech_pos"],
        "start_text_token": 255, "stop_text_token": 0,
        "start_speech_token": int(st.get("start", 6561)), "stop_speech_token": int(st.get("stop", 6562)),
        "speaker_dim": geom["speaker_dim"], "flow_spk_dim": geom["flow_spk_dim"],
        "t3_cfg_batch": v["t3_cfg_batch"], "decode_mode": v["decode_mode"],
        "has_fusion_mtp2": geom["has_mtp2"], "flow_guidance": v["flow_guidance"],
        "flow_guidance_rate": v["flow_guidance_rate"], "euler_steps": v["euler_steps"],
        "window_mode": v["window_mode"], "static_prompt_tokens": v["static_prompt_tokens"],
        "static_length": v["static_length"], "pad_token_id": v["pad_token_id"],
        "sample_rate": sr, "estimator_fp32": int(estimator_fp32),
        "enc_dim": 512, "enc_heads": 8, "enc_ff": 2048, "enc_blocks": 6, "enc_up_blocks": 4,
        "est_dim": 256, "est_mid_blocks": 12, "est_tf_blocks": 4, "est_heads": 8, "est_head_dim": 64,
        "voc_base_channels": 512,
    }


def _quantize_q8_g32(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, k = w_f32.shape
    if k % 32 != 0:
        raise ValueError(f"K={k} must be divisible by 32 for Q8_g32")
    g = w_f32.reshape(n, k // 32, 32)
    amax = np.max(np.abs(g), axis=-1)
    scales = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float16)
    q = np.clip(np.round(g / np.where(scales == 0, 1.0, scales.astype(np.float32))[..., None]), -127, 127).astype(np.int8)
    return np.ascontiguousarray(q.reshape(n, k)), np.ascontiguousarray(scales)


def _toom_streams(w: np.ndarray, stream_fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    outputs, inputs, taps = w.shape
    pts = (np.pad(w, ((0, 0), (0, 0), (0, -taps % 4))).reshape(outputs, inputs, -1, 4) @ _TOOM_TAPS.T).astype(np.float32)
    return np.stack([stream_fn(pts[..., i]) for i in range(7)])


def _conv_gemm_f32(w_ock: np.ndarray) -> np.ndarray:
    c_out, c_in, k_sz = w_ock.shape
    return np.ascontiguousarray(np.transpose(w_ock, (0, 2, 1)).reshape(c_out, k_sz * c_in))


def _conv_koc(w_ock: np.ndarray, dtype: Any) -> np.ndarray:
    return np.ascontiguousarray(np.transpose(w_ock.astype(dtype), (2, 0, 1)))


def _write_t3_mat(writer: Any, name: str, w_f16: np.ndarray, *, metal: bool, include_q8: bool) -> None:
    if not metal:
        writer.write_tensor(name, w_f16)
        return
    writer.write_tensor(f"{name}.f16", np.ascontiguousarray(w_f16, dtype=np.float16))
    if include_q8:
        q, s = _quantize_q8_g32(w_f16.astype(np.float32))
        writer.write_tensor(f"{name}.q8", q)
        writer.write_tensor(f"{name}.q8_s", s)


def _pack_t3_stage(
    writer: Any,
    store: MultiTensorStore,
    meta: Mapping[str, Any],
    *,
    stream_fn: Callable[[np.ndarray], np.ndarray] | None,
    include_q8: bool,
) -> None:
    metal = stream_fn is not None
    get_c = store.get_f32 if metal else store.get_f16
    xf_c = stream_fn if stream_fn is not None else (lambda a: a)
    inv_freq = compute_llama3_inv_freq(
        head_dim=int(meta["t3_head_dim" if metal else "head_dim"]),
        theta=float(meta["t3_rope_theta" if metal else "rope_theta"]),
        factor=float(meta["t3_rope_factor" if metal else "rope_factor"]),
        low_freq_factor=float(meta["t3_rope_low_freq" if metal else "rope_low_freq_factor"]),
        high_freq_factor=float(meta["t3_rope_high_freq" if metal else "rope_high_freq_factor"]),
        original_max_len=int(meta["t3_rope_orig_max" if metal else "rope_orig_max_pos"]),
    )
    writer.write_tensor("t3.rope_inv_freq", inv_freq)
    for dst, src in (("text_emb", "text_emb.weight"), ("text_pos_emb", "text_pos_emb.emb.weight"), ("speech_emb", "speech_emb.weight"), ("speech_pos_emb", "speech_pos_emb.emb.weight")):
        writer.write_tensor(f"t3.{dst}", store.get_f16(f"t3.{src}"))
    writer.write_tensor("t3.cond.spkr_w", get_c("t3.cond_enc.spkr_enc.weight"))
    writer.write_tensor("t3.cond.spkr_b", store.get_f32("t3.cond_enc.spkr_enc.bias"))
    writer.write_tensor("t3.cond.emo_w", get_c("t3.cond_enc.emotion_adv_fc.weight").reshape(-1))
    writer.write_tensor("t3.cond.perc_query" if metal else "t3.cond.perc_q", get_c("t3.cond_enc.perceiver.pre_attention_query").reshape(32, -1))
    writer.write_tensor("t3.cond.perc_ln_w", store.get_f32("t3.cond_enc.perceiver.attn.norm.weight"))
    writer.write_tensor("t3.cond.perc_ln_b", store.get_f32("t3.cond_enc.perceiver.attn.norm.bias"))
    for dst_k, src_k in (("perc_q", "to_q"), ("perc_k", "to_k"), ("perc_v", "to_v"), ("perc_o", "proj_out")):
        writer.write_tensor(f"t3.cond.{dst_k}_w", xf_c(get_c(f"t3.cond_enc.perceiver.attn.{src_k}.weight")))
        writer.write_tensor(f"t3.cond.{dst_k}_b", store.get_f32(f"t3.cond_enc.perceiver.attn.{src_k}.bias"))

    inter_pad = int(meta["t3_inter_pad" if metal else "intermediate_pad"])
    n_layers = int(meta["t3_n_layers" if metal else "n_layers"])
    for idx in range(n_layers):
        lp, op = f"t3.tfmr.layers.{idx}", (f"t3.l{idx}" if metal else f"t3.L{idx}")
        writer.write_tensor(f"{op}.{'ln1_w' if metal else 'in_ln'}", store.get_f32(f"{lp}.input_layernorm.weight"))
        writer.write_tensor(f"{op}.{'ln2_w' if metal else 'post_ln'}", store.get_f32(f"{lp}.post_attention_layernorm.weight"))
        qkv = np.concatenate([store.get_f16(f"{lp}.self_attn.{k}_proj.weight") for k in ("q", "k", "v")], axis=0)
        _write_t3_mat(writer, f"{op}.{'qkv' if metal else 'qkv_w'}", qkv, metal=metal, include_q8=include_q8)
        _write_t3_mat(writer, f"{op}.{'o' if metal else 'o_w'}", store.get_f16(f"{lp}.self_attn.o_proj.weight"), metal=metal, include_q8=include_q8)
        gu = np.concatenate([_pad_axis(store.get_f16(f"{lp}.mlp.{k}_proj.weight"), 0, inter_pad, "rows") for k in ("gate", "up")], axis=0)
        _write_t3_mat(writer, f"{op}.{'gate_up' if metal else 'gate_up_w'}", gu, metal=metal, include_q8=include_q8)
        down = _pad_axis(store.get_f16(f"{lp}.mlp.down_proj.weight"), -1, inter_pad, "cols")
        _write_t3_mat(writer, f"{op}.{'down' if metal else 'down_w'}", down, metal=metal, include_q8=include_q8)

    writer.write_tensor("t3.norm_w" if metal else "t3.final_norm", store.get_f32("t3.tfmr.norm.weight"))
    _write_t3_mat(writer, "t3.speech_head", store.get_f16("t3.speech_head.weight"), metal=metal, include_q8=include_q8)
    has_mtp = (meta["decode_mode"] == "fusion_mtp2") if metal else bool(int(meta["has_fusion_mtp2"]))
    if has_mtp:
        _write_t3_mat(writer, "t3.head2" if metal else "t3.head2_w", store.get_f16("t3.head2.weight"), metal=metal, include_q8=include_q8)
        for i in (0, 2):
            writer.write_tensor(f"t3.fuse{i}.f16" if metal else f"t3.fuse{i}_w", store.get_f16(f"t3.fuse.{i}.weight"))
            writer.write_tensor(f"t3.fuse{i}_b", store.get_f32(f"t3.fuse.{i}.bias"))


def _pack_conformer_block(
    writer: Any, store: MultiTensorStore, src_pfx: str, dst_pfx: str, *, stream_fn: Callable[[np.ndarray], np.ndarray] | None
) -> None:
    metal = stream_fn is not None
    xf = stream_fn if stream_fn is not None else (lambda a: a)
    mha_k, ff_k = ("ln_mha", "ln_ff") if metal else ("norm_mha", "norm_ff")
    writer.write_tensor(f"{dst_pfx}.{mha_k}_w", store.get_f32(f"{src_pfx}.norm_mha.weight"))
    writer.write_tensor(f"{dst_pfx}.{mha_k}_b", store.get_f32(f"{src_pfx}.norm_mha.bias"))
    writer.write_tensor(f"{dst_pfx}.qkv_w", xf(np.concatenate([store.get_f32(f"{src_pfx}.self_attn.linear_{k}.weight") for k in ("q", "k", "v")], axis=0)))
    qb, kb, vb = [store.get_f32(f"{src_pfx}.self_attn.linear_{k}.bias") for k in ("q", "k", "v")]
    pos_u, pos_v = store.get_f32(f"{src_pfx}.self_attn.pos_bias_u").reshape(-1), store.get_f32(f"{src_pfx}.self_attn.pos_bias_v").reshape(-1)
    writer.write_tensor(f"{dst_pfx}.qkv_b", np.concatenate([qb + pos_u, kb, vb, qb + pos_v]) if metal else np.concatenate([qb, kb, vb], axis=0))
    writer.write_tensor(f"{dst_pfx}.pos_w", xf(store.get_f32(f"{src_pfx}.self_attn.linear_pos.weight")))
    if not metal:
        writer.write_tensor(f"{dst_pfx}.pos_u", pos_u)
        writer.write_tensor(f"{dst_pfx}.pos_v", pos_v)
    writer.write_tensor(f"{dst_pfx}.out_w", xf(store.get_f32(f"{src_pfx}.self_attn.linear_out.weight")))
    writer.write_tensor(f"{dst_pfx}.out_b", store.get_f32(f"{src_pfx}.self_attn.linear_out.bias"))
    writer.write_tensor(f"{dst_pfx}.{ff_k}_w", store.get_f32(f"{src_pfx}.norm_ff.weight"))
    writer.write_tensor(f"{dst_pfx}.{ff_k}_b", store.get_f32(f"{src_pfx}.norm_ff.bias"))
    for i in (1, 2):
        writer.write_tensor(f"{dst_pfx}.ff{i}_w", xf(store.get_f32(f"{src_pfx}.feed_forward.w_{i}.weight")))
        writer.write_tensor(f"{dst_pfx}.ff{i}_b", store.get_f32(f"{src_pfx}.feed_forward.w_{i}.bias"))


def _pack_flow_encoder_stage(
    writer: Any, store: MultiTensorStore, *, stream_fn: Callable[[np.ndarray], np.ndarray] | None
) -> None:
    metal = stream_fn is not None
    mat_xf, conv_xf = (stream_fn, stream_fn) if stream_fn is not None else (lambda a: a, _conv_gemm_f32)
    p, ep = "s3gen.flow", "s3gen.flow.encoder"
    writer.write_tensor("flow.input_emb", store.get_f32(f"{p}.input_embedding.weight"))
    writer.write_tensor("flow.spk_w", store.get_f32(f"{p}.spk_embed_affine_layer.weight"))
    writer.write_tensor("flow.spk_b", store.get_f32(f"{p}.spk_embed_affine_layer.bias"))
    for tag in ("embed", "up_embed"):
        writer.write_tensor(f"flow.enc.{tag}_w", mat_xf(store.get_f32(f"{ep}.{tag}.out.0.weight")))
        writer.write_tensor(f"flow.enc.{tag}_b", store.get_f32(f"{ep}.{tag}.out.0.bias"))
        writer.write_tensor(f"flow.enc.{tag}_ln_w", store.get_f32(f"{ep}.{tag}.out.1.weight"))
        writer.write_tensor(f"flow.enc.{tag}_ln_b", store.get_f32(f"{ep}.{tag}.out.1.bias"))
    for short, orig in (("pre_c1", "pre_lookahead_layer.conv1"), ("pre_c2", "pre_lookahead_layer.conv2"), ("up_conv", "up_layer.conv")):
        writer.write_tensor(f"flow.enc.{short}_w", conv_xf(store.get_f32(f"{ep}.{orig}.weight")))
        writer.write_tensor(f"flow.enc.{short}_b", store.get_f32(f"{ep}.{orig}.bias"))
    for i in range(6):
        _pack_conformer_block(writer, store, f"{ep}.encoders.{i}", f"flow.enc.{'b' if metal else 'e'}{i}", stream_fn=stream_fn)
    for i in range(4):
        _pack_conformer_block(writer, store, f"{ep}.up_encoders.{i}", f"flow.enc.u{i}", stream_fn=stream_fn)
    writer.write_tensor("flow.enc.after_ln_w", store.get_f32(f"{ep}.after_norm.weight"))
    writer.write_tensor("flow.enc.after_ln_b", store.get_f32(f"{ep}.after_norm.bias"))
    writer.write_tensor("flow.enc.proj_w", mat_xf(store.get_f32(f"{p}.encoder_proj.weight")))
    writer.write_tensor("flow.enc.proj_b", store.get_f32(f"{p}.encoder_proj.bias"))


def _pack_estimator_block(
    writer: Any,
    store: MultiTensorStore,
    sp: str,
    op: str,
    *,
    w_dtype: Any,
    has_tail: bool,
    n_tf: int,
    stream_fn: Callable[[np.ndarray], np.ndarray] | None,
) -> None:
    metal = stream_fn is not None
    mat_xf = stream_fn if stream_fn is not None else (lambda a: a)
    conv_xf = stream_fn if stream_fn is not None else (lambda w: _conv_koc(w, w_dtype))
    rp = f"{sp}.0"
    r_pfx = f"{op}.r." if metal else f"{op}."
    for tag, blk in (("b1", "block1"), ("b2", "block2")):
        c_tag = f"{tag}_conv" if metal else f"{tag}_c"
        writer.write_tensor(f"{r_pfx}{c_tag}_w", conv_xf(store.get_array(f"{rp}.{blk}.block.0.weight").astype(w_dtype)))
        writer.write_tensor(f"{r_pfx}{c_tag}_b", store.get_f32(f"{rp}.{blk}.block.0.bias"))
        writer.write_tensor(f"{r_pfx}{tag}_ln_w", store.get_f32(f"{rp}.{blk}.block.2.weight"))
        writer.write_tensor(f"{r_pfx}{tag}_ln_b", store.get_f32(f"{rp}.{blk}.block.2.bias"))
    t_tag = "mlp" if metal else "t"
    writer.write_tensor(f"{r_pfx}{t_tag}_w", store.get_f32(f"{rp}.mlp.1.weight") if metal else store.get_array(f"{rp}.mlp.1.weight").astype(w_dtype))
    writer.write_tensor(f"{r_pfx}{t_tag}_b", store.get_f32(f"{rp}.mlp.1.bias"))
    res_w = store.get_array(f"{rp}.res_conv.weight")
    writer.write_tensor(f"{r_pfx}res_w", stream_fn(res_w.astype(np.float16)) if stream_fn is not None else res_w[:, :, 0].astype(w_dtype))
    writer.write_tensor(f"{r_pfx}res_b", store.get_f32(f"{rp}.res_conv.bias"))
    for j in range(n_tf):
        tp, td = f"{sp}.1.{j}", (f"{op}.tf{j}" if metal else f"{op}.T{j}")
        n1, n3, ff0 = ("ln1", "ln3", "ff0") if metal else ("n1", "n3", "ff1")
        writer.write_tensor(f"{td}.{n1}_w", store.get_f32(f"{tp}.norm1.weight"))
        writer.write_tensor(f"{td}.{n1}_b", store.get_f32(f"{tp}.norm1.bias"))
        qkv = np.concatenate([store.get_array(f"{tp}.attn1.to_{k}.weight").astype(w_dtype) for k in ("q", "k", "v")], axis=0)
        writer.write_tensor(f"{td}.qkv_w", mat_xf(qkv))
        writer.write_tensor(f"{td}.out_w", mat_xf(store.get_array(f"{tp}.attn1.to_out.0.weight").astype(w_dtype)))
        writer.write_tensor(f"{td}.out_b", store.get_f32(f"{tp}.attn1.to_out.0.bias"))
        writer.write_tensor(f"{td}.{n3}_w", store.get_f32(f"{tp}.norm3.weight"))
        writer.write_tensor(f"{td}.{n3}_b", store.get_f32(f"{tp}.norm3.bias"))
        writer.write_tensor(f"{td}.{ff0}_w", mat_xf(store.get_array(f"{tp}.ff.net.0.proj.weight").astype(w_dtype)))
        writer.write_tensor(f"{td}.{ff0}_b", store.get_f32(f"{tp}.ff.net.0.proj.bias"))
        writer.write_tensor(f"{td}.ff2_w", mat_xf(store.get_array(f"{tp}.ff.net.2.weight").astype(w_dtype)))
        writer.write_tensor(f"{td}.ff2_b", store.get_f32(f"{tp}.ff.net.2.bias"))
    if has_tail:
        writer.write_tensor(f"{op}.tail_w", conv_xf(store.get_array(f"{sp}.2.weight").astype(w_dtype)))
        writer.write_tensor(f"{op}.tail_b", store.get_f32(f"{sp}.2.bias"))


def _pack_estimator_stage(
    writer: Any,
    store: MultiTensorStore,
    *,
    n_mid: int,
    n_tf: int,
    estimator_fp32: bool,
    stream_fn: Callable[[np.ndarray], np.ndarray] | None,
) -> None:
    metal = stream_fn is not None
    w_dtype = np.float16 if metal else (np.float32 if estimator_fp32 else np.float16)
    ep = "s3gen.flow.decoder.estimator"
    t_pfx = "flow.est.t_l" if metal else "flow.est.time_l"
    for i in (1, 2):
        w = store.get_f32(f"{ep}.time_mlp.linear_{i}.weight") if metal else store.get_array(f"{ep}.time_mlp.linear_{i}.weight").astype(w_dtype)
        writer.write_tensor(f"{t_pfx}{i}_w", w)
        writer.write_tensor(f"{t_pfx}{i}_b", store.get_f32(f"{ep}.time_mlp.linear_{i}.bias"))
    specs = (
        [(f"{ep}.down_blocks.0", "flow.est.down0" if metal else "flow.est.S0", True)]
        + [(f"{ep}.mid_blocks.{m}", f"flow.est.mid{m}" if metal else f"flow.est.S{1 + m}", False) for m in range(n_mid)]
        + [(f"{ep}.up_blocks.0", "flow.est.up0" if metal else "flow.est.S13", True)]
    )
    for sp, op, has_tail in specs:
        _pack_estimator_block(writer, store, sp, op, w_dtype=w_dtype, has_tail=has_tail, n_tf=n_tf, stream_fn=stream_fn)
    fc_tag, fln_tag, fp_tag = ("fin_conv", "fin_ln", "fin_proj") if metal else ("final_c", "final_ln", "final_proj")
    fc_w = store.get_array(f"{ep}.final_block.block.0.weight").astype(w_dtype)
    writer.write_tensor(f"flow.est.{fc_tag}_w", stream_fn(fc_w) if stream_fn is not None else _conv_koc(fc_w, w_dtype))
    writer.write_tensor(f"flow.est.{fc_tag}_b", store.get_f32(f"{ep}.final_block.block.0.bias"))
    writer.write_tensor(f"flow.est.{fln_tag}_w", store.get_f32(f"{ep}.final_block.block.2.weight"))
    writer.write_tensor(f"flow.est.{fln_tag}_b", store.get_f32(f"{ep}.final_block.block.2.bias"))
    fp_w = store.get_array(f"{ep}.final_proj.weight")
    writer.write_tensor(f"flow.est.{fp_tag}_w", stream_fn(fp_w.astype(np.float16)) if stream_fn is not None else fp_w[:, :, 0].astype(w_dtype))
    writer.write_tensor(f"flow.est.{fp_tag}_b", store.get_f32(f"{ep}.final_proj.bias"))


def _pack_vocoder_resblock(
    writer: Any, store: MultiTensorStore, src_pfx: str, dst_pfx: str, *, stream_fn: Callable[[np.ndarray], np.ndarray] | None
) -> None:
    for m in range(3):
        a1, a2 = store.get_f32(f"{src_pfx}.activations1.{m}.alpha"), store.get_f32(f"{src_pfx}.activations2.{m}.alpha")
        w1, w2 = store.get_conv_weight_f32(f"{src_pfx}.convs1.{m}"), store.get_conv_weight_f32(f"{src_pfx}.convs2.{m}")
        b1, b2 = store.get_f32(f"{src_pfx}.convs1.{m}.bias"), store.get_f32(f"{src_pfx}.convs2.{m}.bias")
        if stream_fn is None:
            writer.write_tensor(f"{dst_pfx}.a1.{m}", a1.reshape(-1))
            writer.write_tensor(f"{dst_pfx}.a2.{m}", a2.reshape(-1))
            writer.write_tensor(f"{dst_pfx}.c1.{m}.w", _conv_koc(w1, np.float32))
            writer.write_tensor(f"{dst_pfx}.c1.{m}.b", b1)
            writer.write_tensor(f"{dst_pfx}.c2.{m}.w", _conv_koc(w2, np.float32))
            writer.write_tensor(f"{dst_pfx}.c2.{m}.b", b2)
        else:
            writer.write_tensor(f"{dst_pfx}.a1_{m}", a1)
            writer.write_tensor(f"{dst_pfx}.c1_{m}_w", _toom_streams(w1, stream_fn) if w1.shape[2] >= 7 else stream_fn(w1))
            writer.write_tensor(f"{dst_pfx}.c1_{m}_b", b1)
            writer.write_tensor(f"{dst_pfx}.a2_{m}", a2)
            writer.write_tensor(f"{dst_pfx}.c2_{m}_w", _toom_streams(w2, stream_fn) if w2.shape[2] >= 7 else stream_fn(w2))
            writer.write_tensor(f"{dst_pfx}.c2_{m}_b", b2)


def _pack_vocoder_stage(
    writer: Any, store: MultiTensorStore, *, stream_fn: Callable[[np.ndarray], np.ndarray] | None
) -> None:
    metal = stream_fn is not None
    conv_xf = stream_fn if stream_fn is not None else (lambda w: _conv_koc(w, np.float32))
    vp = "s3gen.mel2wav"
    for k, idx in enumerate((0, 2, 4, 6, 8)):
        writer.write_tensor(f"voc.f0.c{k}_w", conv_xf(store.get_conv_weight_f32(f"{vp}.f0_predictor.condnet.{idx}")))
        writer.write_tensor(f"voc.f0.c{k}_b", store.get_f32(f"{vp}.f0_predictor.condnet.{idx}.bias"))
    writer.write_tensor("voc.f0.cls_w", store.get_f32(f"{vp}.f0_predictor.classifier.weight").reshape(-1))
    cls_b = store.get_f32(f"{vp}.f0_predictor.classifier.bias")
    writer.write_tensor("voc.f0.cls_b", cls_b.reshape(-1) if metal else cls_b.reshape(1))
    src_tag = "ms" if metal else "src"
    writer.write_tensor(f"voc.{src_tag}_w", store.get_f32(f"{vp}.m_source.l_linear.weight").reshape(-1 if metal else 9))
    writer.write_tensor(f"voc.{src_tag}_b", store.get_f32(f"{vp}.m_source.l_linear.bias").reshape(-1 if metal else 1))
    for name in ("conv_pre", "conv_post"):
        writer.write_tensor(f"voc.{name}_w", conv_xf(store.get_conv_weight_f32(f"{vp}.{name}")))
        writer.write_tensor(f"voc.{name}_b", store.get_f32(f"{vp}.{name}.bias"))
    for i, stride in enumerate((8, 5, 3)):
        uw = store.get_conv_weight_f32(f"{vp}.ups.{i}")
        if stream_fn is not None:
            uw_p = np.pad(uw, ((0, 0), (0, 0), (0, -uw.shape[2] % stride))).transpose(1, 0, 2)
            writer.write_tensor(f"voc.up{i}_w", np.stack([stream_fn(uw_p[..., ph::stride][..., ::-1]) for ph in range(stride)]))
            writer.write_tensor(f"voc.up{i}_b", store.get_f32(f"{vp}.ups.{i}.bias"))
            writer.write_tensor(f"voc.sd{i}_w", stream_fn(store.get_conv_weight_f32(f"{vp}.source_downs.{i}")))
            writer.write_tensor(f"voc.sd{i}_b", store.get_f32(f"{vp}.source_downs.{i}.bias"))
        else:
            c_in, c_out, k_sz = uw.shape
            writer.write_tensor(f"voc.ups.{i}.w", np.ascontiguousarray(np.transpose(uw, (2, 1, 0)).reshape(k_sz * c_out, c_in).astype(np.float32)))
            writer.write_tensor(f"voc.ups.{i}.b", store.get_f32(f"{vp}.ups.{i}.bias"))
            writer.write_tensor(f"voc.sdown.{i}.w", _conv_koc(store.get_conv_weight_f32(f"{vp}.source_downs.{i}"), np.float32))
            writer.write_tensor(f"voc.sdown.{i}.b", store.get_f32(f"{vp}.source_downs.{i}.bias"))
        _pack_vocoder_resblock(writer, store, f"{vp}.source_resblocks.{i}", f"voc.srb{i}" if metal else f"voc.srb.{i}", stream_fn=stream_fn)
    for r in range(9):
        _pack_vocoder_resblock(writer, store, f"{vp}.resblocks.{r}", f"voc.rb{r}" if metal else f"voc.rb.{r}", stream_fn=stream_fn)


def _pack_loudkit_common(
    source: str | pathlib.Path,
    out_path: str | pathlib.Path,
    *,
    tfw_mod: Any,
    sig_version: str,
    s3gen_path: str | pathlib.Path | None,
    force: bool,
    metal: bool,
    stream_fn: Callable[[np.ndarray], np.ndarray] | None,
    include_q8: bool,
    estimator_fp32: bool,
    packer_format: str,
) -> pathlib.Path:
    sources, source_kind = resolve_loudkit_sources(source, s3gen_path=s3gen_path)
    target = pathlib.Path(out_path)
    sig = tfw_mod.source_signature(*(p for _, p in sources), version=sig_version)
    if not force and tfw_mod.cache_is_fresh(tfw_mod.tfw_sidecar_path(target), sig, target):
        return target
    readers: list[tuple[str, SafetensorsReader]] = []
    try:
        readers = [(pfx, SafetensorsReader(p)) for pfx, p in sources]
        manifest = _extract_manifest(readers)
        store = MultiTensorStore(readers)
        geom = _detect_geometry(store, manifest)
        cfg = _build_config_meta(geom, manifest, source_kind, metal=metal, estimator_fp32=estimator_fp32)
        base_writer = tfw_mod.TfwWriter(target)
        tensors: dict[str, dict[str, Any]] = {}

        class _Writer:
            def write_tensor(self, name: str, arr: NDArray[Any], *, alignment: int = tfw_mod.TFW_TENSOR_ALIGN) -> int:
                contig = np.ascontiguousarray(arr)
                pos = base_writer.write_tensor(name, contig, alignment=alignment)
                if not metal:
                    tensors[name] = {"offset": pos, "nbytes": int(contig.nbytes), "shape": [int(d) for d in contig.shape], "dtype": str(contig.dtype)}
                return pos

        try:
            w = _Writer()
            _pack_t3_stage(w, store, cfg, stream_fn=stream_fn, include_q8=include_q8)
            _pack_flow_encoder_stage(w, store, stream_fn=stream_fn)
            _pack_estimator_stage(
                w, store, n_mid=int(cfg["flow_est_n_mid"]) if metal else 12,
                n_tf=int(cfg["flow_est_n_tf"]) if metal else 4,
                estimator_fp32=estimator_fp32, stream_fn=stream_fn,
            )
            _pack_vocoder_stage(w, store, stream_fn=stream_fn)
            if metal:
                sidecar: dict[str, Any] = {"format": packer_format, "source_signature": sig, "tensor_align": tfw_mod.TFW_TENSOR_ALIGN, "t3_has_q8": bool(include_q8), **cfg}
            else:
                sil = [int(x) for x in manifest["silence_token_ids"]] if isinstance(manifest.get("silence_token_ids"), list) else list(DEFAULT_SILENCE_IDS)
                sidecar = {"format": packer_format, "source_signature": sig, "model_variant": cfg["model_variant"], "config": cfg, "tensors": tensors, "silence_token_ids": sil}
            if manifest:
                sidecar["manifest"] = manifest
            return base_writer.finish(sidecar)
        except BaseException:
            base_writer._out.__exit__(*sys.exc_info())
            raise
    finally:
        for _, reader in readers:
            reader.close()


def pack_loudkit_cuda(
    model_path: str | pathlib.Path,
    out_path: str | pathlib.Path,
    *,
    tfw_mod: Any,
    pack_version: str,
    s3gen_path: str | pathlib.Path | None = None,
    estimator_fp32: bool = False,
    force: bool = False,
) -> pathlib.Path:
    """Pack LoudKit/Chatterbox weights in the canonical Bare-CUDA ``.tfw`` layout."""
    return _pack_loudkit_common(
        model_path, out_path, tfw_mod=tfw_mod, sig_version=f"{pack_version}|est_f32={int(estimator_fp32)}",
        s3gen_path=s3gen_path, force=force, metal=False, stream_fn=None,
        include_q8=False, estimator_fp32=estimator_fp32, packer_format="tinyfused_loudkit",
    )


def pack_loudkit_metal(
    source: str | pathlib.Path,
    out_path: str | pathlib.Path,
    *,
    tfw_mod: Any,
    stream_fn: Callable[[np.ndarray], np.ndarray],
    pack_version: str,
    packer_format: str,
    s3gen_path: str | pathlib.Path | None = None,
    include_q8: bool = False,
    force: bool = False,
) -> pathlib.Path:
    """Pack LoudKit/Chatterbox weights in the canonical Bare-Metal ``.tfw`` layout."""
    return _pack_loudkit_common(
        source, out_path, tfw_mod=tfw_mod, sig_version=f"{pack_version}-q8={int(include_q8)}",
        s3gen_path=s3gen_path, force=force, metal=True, stream_fn=stream_fn,
        include_q8=include_q8, estimator_fp32=False, packer_format=packer_format,
    )
