# SPDX-License-Identifier: MIT
"""Zero-PyTorch ``.tfw`` packer for the ``phonon_tts`` engine (``gradium/phonon-31m-en``).

Reads the Apache-2.0 runtime checkpoint (``model.safetensors`` holding the
flow LM in BF16 and the Mimi decoder in F32), ``default-voice.safetensors`` and
the SentencePiece-Unigram ``tokenizer.json`` with only the standard library and
NumPy, and writes one 16 KB page-aligned ``.tfw`` + ``.tfw.json`` pair.

Layout decisions made here (and nowhere else):

- Every GEMV/GEMM weight is stored FP16 (BF16 -> FP16 is exact for normal-range
  weights) plus a symmetric group-32 int8 copy (``.q8`` + FP16 ``.s8`` scales)
  for the decode GEMVs. BF12 is derived from the FP16 bits on the GPU.
- Constants of the released inference path are folded in FP64: the speaker
  conditioning added to every audio-latent position (``lm.cond``), the BOS
  embedding (``lm.bos_embed``) and the flow head's 1-step time embedding,
  folded into the condition-projection bias (``flow.cond_b``).
- Raw fused ``in_proj`` rows keep the checkpoint's interleaved RoPE pairs.
- The six adaLN projections and the final one are concatenated into one
  ``[6 * 3 * D + 2 * D, D]`` matrix, since they share the input ``silu(c)``.
- SEANet convolutions are repacked so each one is a single GEMM over
  time-major activations ``[T, C]``: a causal ``Conv1d(k)`` becomes
  ``W[Cout, k * Cin]`` read over ``k`` consecutive rows, and a causal
  ``ConvTranspose1d(k = 2 s)`` becomes ``W[s * Cout, 2 * Cin]`` over the rows
  ``[x(t - 1), x(t)]``, writing output rows ``t * s .. t * s + s - 1``.

The packer source is identical in ``tinyfused-metal`` and ``tinyfused-cuda``
apart from the package name, so both produce byte-identical files.
"""

from __future__ import annotations

import functools
import json
import math
import pathlib
import urllib.error
from typing import Any

import numpy as np

from ._common import (
    MmapSafetensorsReader,
    download_url_atomic,
    make_packer_main,
    quantize_q8_g32 as _q8_g32,
)


def quantize_q8_g32(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return _q8_g32(w, zero_scale=0.0)  # type: ignore[import-not-found]

from ._tfw import (
    TFW_TENSOR_ALIGN,
    TfwWriter,
    atomic_output,
    cache_is_fresh,
    default_cache_dir,
    source_signature,
    tfw_sidecar_path,
)

_PACKER_FORMAT = "tfw_phonon_tts"
# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "phonon-tts"

_HEAD_DIM = 64
_Q8_GROUP = 32
_SOURCE_FILES = (
    "config.json",
    "generation_config.json",
    "processor_config.json",
    "model.safetensors",
    "default-voice.safetensors",
    "tokenizer.json",
    "tokenizer.5.0.0.json",
    "tokenizer_config.json",
)
_REQUIRED_FILES = ("config.json", "model.safetensors", "default-voice.safetensors")

_ST_DTYPES: dict[str, tuple[str, int]] = {
    "F32": ("<f4", 4),
    "BF16": ("<u2", 2),
    "F16": ("<f2", 2),
}


class SafetensorsFile(MmapSafetensorsReader):
    """Bounds-checked mmap reader for one ``.safetensors`` file (F32 / F16 / BF16)."""

    def __init__(self, path: pathlib.Path) -> None:
        super().__init__(
            path,
            max_header_bytes=64 * 1024 * 1024,
            allowed_dtypes=frozenset(_ST_DTYPES),
        )


# ---------------------------------------------------------------------------
# Model download / source resolution
# ---------------------------------------------------------------------------
_download_file = functools.partial(
    download_url_atomic,
    user_agent="tinyfused/phonon_tts",
    atomic_output_fn=atomic_output,
)


def _hf_cache_dir(repo_id: str) -> pathlib.Path:
    base = default_cache_dir("hf_models")
    return base / repo_id.strip("/").replace("/", "__")


def resolve_model_dir(model_id_or_dir: str | pathlib.Path) -> pathlib.Path:
    """Return a local directory holding the checkpoint, downloading only the needed files."""
    local = pathlib.Path(model_id_or_dir)
    if local.is_dir() and all((local / name).is_file() for name in _REQUIRED_FILES):
        return local
    repo_id = str(model_id_or_dir)
    cached = _hf_cache_dir(repo_id)
    base_url = f"https://huggingface.co/{repo_id}/resolve/main"
    for name in _SOURCE_FILES:
        try:
            _download_file(f"{base_url}/{name}", cached / name)
        except urllib.error.HTTPError as exc:
            if name in _REQUIRED_FILES:
                raise FileNotFoundError(
                    f"{repo_id}: cannot download required {name}"
                ) from exc
    return cached


def source_files(model_dir: pathlib.Path) -> list[pathlib.Path]:
    """Every source file the packed output depends on (for the cache signature)."""
    return sorted(p for name in _SOURCE_FILES if (p := model_dir / name).is_file())


def _read_json(path: pathlib.Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


# ---------------------------------------------------------------------------
# Pure layout transforms (unit-tested)
# ---------------------------------------------------------------------------
def conv_as_gemm(w: np.ndarray) -> np.ndarray:
    """``Conv1d`` weight ``[Cout, Cin, k]`` -> GEMM weight ``[Cout, k * Cin]`` (tap-major)."""
    cout, cin, k = w.shape
    return np.ascontiguousarray(np.transpose(w, (0, 2, 1)).reshape(cout, k * cin))


def convtr_as_gemm(w: np.ndarray, stride: int) -> np.ndarray:
    """``ConvTranspose1d`` weight ``[Cin, Cout, 2 s]`` -> GEMM weight ``[s * Cout, 2 * Cin]``.

    Output row ``t * s + j`` of a causal (right-trimmed) transposed convolution is
    ``W[:, :, j + s]^T x(t - 1) + W[:, :, j]^T x(t)``, so row ``j * Cout + co`` holds
    the taps for ``x(t - 1)`` in its first ``Cin`` columns and for ``x(t)`` after.
    """
    cin, cout, k = w.shape
    if k != 2 * stride:
        raise ValueError(f"ConvTranspose1d kernel {k} must be 2 * stride ({stride})")
    prev = np.transpose(w[:, :, stride:], (2, 1, 0))  # [s, Cout, Cin]
    cur = np.transpose(w[:, :, :stride], (2, 1, 0))
    return np.ascontiguousarray(
        np.concatenate([prev, cur], axis=2).reshape(stride * cout, 2 * cin)
    )


def condition_embedding(
    lut: np.ndarray,
    lut_proj: np.ndarray,
    dur_proj: np.ndarray,
    num_speakers: int,
    duration_delta: float,
    duration_scale: float,
    duration_max_period: float,
) -> np.ndarray:
    """Speaker-count LUT + sinusoidal duration delta, both projected to ``D`` (FP64)."""
    half = dur_proj.shape[1] // 2
    exponents = np.arange(half, dtype=np.float64) / (half - 1)
    phases = duration_scale * duration_delta / duration_max_period**exponents
    sinus = np.concatenate([np.cos(phases), np.sin(phases)])
    return np.asarray(lut_proj @ lut[num_speakers] + dur_proj @ sinus)


def _silu(x: np.ndarray) -> np.ndarray:
    return np.asarray(x / (1.0 + np.exp(-x)))


def time_embedding(
    freqs: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    alpha: np.ndarray,
    t: float,
    eps: float,
) -> np.ndarray:
    """Sinusoid -> Linear -> SiLU -> Linear -> mean-square norm, at flow time ``t`` (FP64)."""
    angles = t * freqs
    hidden = w2 @ _silu(w1 @ np.concatenate([np.cos(angles), np.sin(angles)]) + b1) + b2
    return np.asarray(alpha * hidden / np.sqrt(np.mean(hidden * hidden) + eps))


# ---------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------
class _Writer:
    def __init__(self, path: pathlib.Path) -> None:
        self.tfw = TfwWriter(path)

    def _put(self, name: str, arr: np.ndarray, dtype: Any) -> None:
        self.tfw.write_tensor(
            name, np.ascontiguousarray(arr, dtype=dtype), alignment=TFW_TENSOR_ALIGN
        )

    def f32(self, name: str, arr: np.ndarray) -> None:
        self._put(name, arr, np.float32)

    def f16(self, name: str, arr: np.ndarray) -> None:
        self._put(name, arr, np.float16)

    def gemv(self, name: str, arr: np.ndarray) -> None:
        """FP16 weight plus its Q8_g32 copy (decode GEMVs)."""
        self.f16(f"{name}.f16", arr)
        q, s = quantize_q8_g32(arr)
        self.tfw.write_tensor(f"{name}.q8", q, alignment=TFW_TENSOR_ALIGN)
        self.tfw.write_tensor(f"{name}.s8", s, alignment=TFW_TENSOR_ALIGN)

    def raw(self, name: str, data: bytes) -> None:
        self.tfw.write_tensor(
            name, np.frombuffer(data, dtype=np.uint8), alignment=TFW_TENSOR_ALIGN
        )


def _int(cfg: dict[str, Any], key: str, default: int) -> int:
    return int(cfg.get(key, default))


def _pack_flow_lm(
    st: SafetensorsFile, w: _Writer, cfg: dict[str, Any]
) -> dict[str, Any]:
    fl = cfg.get("flow_lm", {})
    d = _int(fl, "d_model", 512)
    n_heads = _int(fl, "num_heads", 8)
    n_layers = _int(fl, "num_layers", 6)
    if d % n_heads or d // n_heads != _HEAD_DIM:
        raise ValueError(
            f"phonon_tts needs head_dim {_HEAD_DIM}, got d_model={d}, heads={n_heads}"
        )
    cp = "flow_lm.condition_provider.conditioners."
    text_emb = st.get(cp + "transcript_in_segment.embed.weight")
    w.f16("lm.text_emb", text_emb)
    w.f16("lm.voice_proj", st.get(cp + "speaker_wavs.output_proj.weight"))
    latent_proj = st.get("flow_lm.input_linear.weight")
    w.gemv("lm.latent_proj", latent_proj)
    cond = condition_embedding(
        st.get(cp + "num_speakers.embed.weight"),
        st.get(cp + "num_speakers.output_proj.weight"),
        st.get(cp + "duration_delta.output_proj.weight"),
        _int(cfg, "num_speakers", 1),
        float(cfg.get("duration_delta", 0.0)),
        float(cfg.get("duration_delta_scale", 1000.0)),
        float(cfg.get("duration_delta_max_period", 10000.0)),
    )
    w.f32("lm.cond", cond)
    w.f32("lm.bos_embed", latent_proj @ st.get("flow_lm.bos_emb") + cond)
    for i in range(n_layers):
        p = f"flow_lm.transformer.layers.{i}."
        q = f"lm.layer{i}."
        w.f32(q + "ln1_w", st.get(p + "norm1.weight"))
        w.f32(q + "ln1_b", st.get(p + "norm1.bias"))
        w.gemv(q + "qkv", st.get(p + "self_attn.in_proj.weight"))
        w.gemv(q + "out", st.get(p + "self_attn.out_proj.weight"))
        w.f32(q + "ln2_w", st.get(p + "norm2.weight"))
        w.f32(q + "ln2_b", st.get(p + "norm2.bias"))
        w.gemv(q + "fc1", st.get(p + "linear1.weight"))
        w.gemv(q + "fc2", st.get(p + "linear2.weight"))
    w.f32("lm.out_norm_w", st.get("flow_lm.out_norm.weight"))
    w.f32("lm.out_norm_b", st.get("flow_lm.out_norm.bias"))
    w.f32("lm.eos_w", st.get("flow_lm.out_eos.weight").reshape(-1))
    w.f32("lm.eos_b", st.get("flow_lm.out_eos.bias").reshape(-1))
    w.f32("lm.emb_mean", st.get("flow_lm.emb_mean"))
    w.f32("lm.emb_std", st.get("flow_lm.emb_std"))
    return {
        "d_model": d,
        "num_heads": n_heads,
        "head_dim": _HEAD_DIM,
        "num_layers": n_layers,
        "ffn_dim": _int(fl, "dim_feedforward", 2048),
        "vocab_size": int(text_emb.shape[0]),
        "voice_dim": _int(cfg, "audio_prompt_dim", 512),
        "latent_dim": int(latent_proj.shape[1]),
        "rope_theta": float(fl.get("max_period", 10000.0)),
        "ln_eps": float(cfg.get("layer_norm_eps", 1e-5)),
    }


def _pack_flow_head(
    st: SafetensorsFile, w: _Writer, cfg: dict[str, Any]
) -> dict[str, Any]:
    fh = cfg.get("flow_head_config", {})
    steps = _int(cfg, "lsd_decode_steps", 1)
    if steps != 1:
        raise ValueError(
            f"phonon_tts implements the 1-step LSD sampler, config asks {steps}"
        )
    eps_t = float(fh.get("rms_norm_eps", 1e-5))
    p = "flow_lm.flow_net."
    t_embs = []
    for idx, t in ((0, 0.0), (1, 1.0)):
        tp = f"{p}time_embed.{idx}."
        t_embs.append(
            time_embedding(
                st.get(tp + "freqs"),
                st.get(tp + "mlp.0.weight"),
                st.get(tp + "mlp.0.bias"),
                st.get(tp + "mlp.2.weight"),
                st.get(tp + "mlp.2.bias"),
                st.get(tp + "mlp.3.alpha"),
                t,
                eps_t,
            )
        )
    in_proj = st.get(p + "input_proj.weight")
    w.gemv("flow.in_proj", in_proj)
    w.f32("flow.in_proj_b", st.get(p + "input_proj.bias"))
    w.gemv("flow.cond", st.get(p + "cond_embed.weight"))
    w.f32("flow.cond_b", st.get(p + "cond_embed.bias") + (t_embs[0] + t_embs[1]) / 2.0)
    depth = 0
    while st.has(f"{p}res_blocks.{depth}.in_ln.weight"):
        depth += 1
    ada_w, ada_b = [], []
    for b in range(depth):
        bp = f"{p}res_blocks.{b}."
        ada_w.append(st.get(bp + "adaLN_modulation.1.weight"))
        ada_b.append(st.get(bp + "adaLN_modulation.1.bias"))
        q = f"flow.block{b}."
        w.f32(q + "ln_w", st.get(bp + "in_ln.weight"))
        w.f32(q + "ln_b", st.get(bp + "in_ln.bias"))
        w.gemv(q + "fc1", st.get(bp + "mlp.0.weight"))
        w.f32(q + "fc1_b", st.get(bp + "mlp.0.bias"))
        w.gemv(q + "fc2", st.get(bp + "mlp.2.weight"))
        w.f32(q + "fc2_b", st.get(bp + "mlp.2.bias"))
    ada_w.append(st.get(p + "final_layer.adaLN_modulation.1.weight"))
    ada_b.append(st.get(p + "final_layer.adaLN_modulation.1.bias"))
    w.gemv("flow.ada", np.concatenate(ada_w, axis=0))
    w.f32("flow.ada_b", np.concatenate(ada_b))
    w.gemv("flow.final", st.get(p + "final_layer.linear.weight"))
    w.f32("flow.final_b", st.get(p + "final_layer.linear.bias"))
    return {
        "flow_depth": depth,
        "flow_dim": int(in_proj.shape[0]),
        "flow_ln_eps": float(fh.get("layer_norm_eps", 1e-6)),
    }


def _pack_mimi(st: SafetensorsFile, w: _Writer, cfg: dict[str, Any]) -> dict[str, Any]:
    mc = cfg.get("mimi", {})
    dim = _int(mc, "dimension", 512)
    ratios = [int(r) for r in mc.get("ratios", [6, 5, 4])]
    n_filters = _int(mc, "n_filters", 64)
    sample_rate = _int(mc, "sample_rate", 24000)
    frame_rate = float(mc.get("frame_rate", 12.5))
    hop = math.prod(ratios)
    stride = round(sample_rate / hop / frame_rate)
    w.f32("mimi.in_proj", st.get("mimi.quantizer.output_proj.weight")[:, :, 0])
    up = st.get("mimi.upsample.convtr.convtr.weight")[:, 0, :]  # [C, 2 * stride]
    if up.shape != (dim, 2 * stride):
        raise ValueError(
            f"Unexpected Mimi upsample shape {up.shape}, expected {(dim, 2 * stride)}"
        )
    w.f32("mimi.up", up)
    n_tl = _int(mc, "transformer_num_layers", 2)
    for i in range(n_tl):
        p = f"mimi.decoder_transformer.transformer.layers.{i}."
        q = f"mimi.layer{i}."
        w.f32(q + "ln1_w", st.get(p + "norm1.weight"))
        w.f32(q + "ln1_b", st.get(p + "norm1.bias"))
        w.f16(q + "qkv", st.get(p + "self_attn.in_proj.weight"))
        w.f16(q + "out", st.get(p + "self_attn.out_proj.weight"))
        w.f32(q + "ls1", st.get(p + "layer_scale_1.scale"))
        w.f32(q + "ln2_w", st.get(p + "norm2.weight"))
        w.f32(q + "ln2_b", st.get(p + "norm2.bias"))
        w.f16(q + "fc1", st.get(p + "linear1.weight"))
        w.f16(q + "fc2", st.get(p + "linear2.weight"))
        w.f32(q + "ls2", st.get(p + "layer_scale_2.scale"))
    if _int(mc, "n_residual_layers", 1) != 1:
        raise ValueError("phonon_tts implements one SEANet residual block per stage")
    # decoder.model = [conv, (ELU, convtr, resblock) * len(ratios), ELU, conv]
    d = "mimi.decoder.model."
    w.f16("mimi.conv0", conv_as_gemm(st.get(d + "0.conv.weight")))
    w.f32("mimi.conv0_b", st.get(d + "0.conv.bias"))
    for s_idx, ratio in enumerate(ratios):
        up_i, res_i = 2 + 3 * s_idx, 3 + 3 * s_idx
        q = f"mimi.stage{s_idx}."
        w.f16(q + "up", convtr_as_gemm(st.get(f"{d}{up_i}.convtr.weight"), ratio))
        w.f32(q + "up_b", np.tile(st.get(f"{d}{up_i}.convtr.bias"), ratio))
        w.f16(q + "res1", conv_as_gemm(st.get(f"{d}{res_i}.block.1.conv.weight")))
        w.f32(q + "res1_b", st.get(f"{d}{res_i}.block.1.conv.bias"))
        w.f16(q + "res2", conv_as_gemm(st.get(f"{d}{res_i}.block.3.conv.weight")))
        w.f32(q + "res2_b", st.get(f"{d}{res_i}.block.3.conv.bias"))
    out_i = 2 + 3 * len(ratios)
    out_w = st.get(f"{d}{out_i}.conv.weight")
    w.f32("mimi.out", conv_as_gemm(out_w).reshape(-1))
    w.f32("mimi.out_b", st.get(f"{d}{out_i}.conv.bias"))
    return {
        "mimi_dim": dim,
        "mimi_heads": _int(mc, "transformer_num_heads", 8),
        "mimi_layers": n_tl,
        "mimi_ffn_dim": _int(mc, "transformer_dim_feedforward", 2048),
        # moshi's `context` counts the past positions a query may see besides itself
        "mimi_window": _int(mc, "transformer_context", 250) + 1,
        "mimi_rope_theta": float(mc.get("transformer_max_period", 10000.0)),
        "mimi_ratios": ratios,
        "mimi_n_filters": n_filters,
        "mimi_kernel": _int(mc, "kernel_size", 7),
        "mimi_last_kernel": int(out_w.shape[2]),
        "mimi_res_kernel": _int(mc, "residual_kernel_size", 3),
        "mimi_compress": _int(mc, "compress", 2),
        "latent_stride": stride,
        "frame_size": hop * stride,
        "sample_rate": sample_rate,
    }


def _tokenizer_blob(model_dir: pathlib.Path) -> bytes:
    for name in ("tokenizer.5.0.0.json", "tokenizer.json"):
        path = model_dir / name
        if path.is_file():
            tok = json.loads(path.read_text(encoding="utf-8"))
            model = tok.get("model", {})
            if model.get("type") != "Unigram":
                raise ValueError(
                    f"{path}: expected a Unigram tokenizer, got {model.get('type')!r}"
                )
            slim = {
                "vocab": model["vocab"],
                "unk_id": model.get("unk_id", 0),
                "byte_fallback": bool(model.get("byte_fallback", False)),
                "normalizer": tok.get("normalizer"),
                "pre_tokenizer": tok.get("pre_tokenizer"),
            }
            return json.dumps(slim, ensure_ascii=True, separators=(",", ":")).encode(
                "utf-8"
            )
    raise FileNotFoundError(f"No tokenizer.json in {model_dir}")


def pack_phonon_tts(
    model_dir: pathlib.Path, out_tfw: pathlib.Path, sig: str, model_id: str
) -> pathlib.Path:
    """Pack an already-resolved checkpoint directory (no cache check)."""
    cfg = _read_json(model_dir / "config.json")
    gen = _read_json(model_dir / "generation_config.json")
    proc = _read_json(model_dir / "processor_config.json")
    tok_blob = _tokenizer_blob(model_dir)
    w = _Writer(out_tfw)
    with SafetensorsFile(model_dir / "model.safetensors") as st:
        lm_cfg = _pack_flow_lm(st, w, cfg)
        flow_cfg = _pack_flow_head(st, w, cfg)
        mimi_cfg = _pack_mimi(st, w, cfg)
    with SafetensorsFile(model_dir / "default-voice.safetensors") as vst:
        voice = vst.get("speaker_wavs")
    if voice.ndim != 3 or voice.shape[0] != 1 or voice.shape[1] != lm_cfg["voice_dim"]:
        raise ValueError(f"Unexpected default voice shape {voice.shape}")
    w.f32("voice.default", voice[0].T)
    w.raw("tokenizer.json", tok_blob)
    config: dict[str, Any] = {
        **lm_cfg,
        **flow_cfg,
        **mimi_cfg,
        "default_voice_frames": int(voice.shape[2]),
        "tokenizer_nbytes": len(tok_blob),
        "audio_bos_token_id": _int(cfg, "audio_bos_token_id", 4),
        "audio_prompt_token_id": _int(cfg, "audio_prompt_token_id", 5),
        "eos_threshold": float(gen.get("eos_threshold", cfg.get("eos_threshold", 4.0))),
        "min_frames_before_eos": _int(gen, "min_frames_before_eos", 0),
        "temperature": float(gen.get("temperature", cfg.get("temp", 0.3))),
        "frames_after_eos": _int(proc, "frames_after_eos", 1),
        "frames_after_eos_short_text": _int(proc, "frames_after_eos_short_text", 3),
        "short_text_max_words": _int(proc, "short_text_max_words", 4),
    }
    meta = {
        "source_signature": sig,
        "format": _PACKER_FORMAT,
        "model_id": model_id,
        "config": config,
    }
    return w.tfw.finish(meta)


def pack_phonon_tts_weights(
    model_id_or_dir: str | pathlib.Path,
    out_tfw_path: str | pathlib.Path,
    *,
    force: bool = False,
) -> pathlib.Path:
    """Pack ``gradium/phonon-31m-en`` (repo id or local dir) into ``out_tfw_path`` unless cached."""
    out_tfw = pathlib.Path(out_tfw_path)
    model_dir = resolve_model_dir(model_id_or_dir)
    sig = source_signature(*source_files(model_dir), version=PACK_VERSION)
    if not force and cache_is_fresh(tfw_sidecar_path(out_tfw), sig, out_tfw):
        return out_tfw
    return pack_phonon_tts(model_dir, out_tfw, sig, str(model_id_or_dir))


main = make_packer_main(
    pack_phonon_tts_weights,
    description="Pack gradium/phonon-31m-en into a .tfw weight cache",
    cache_subdir="phonon_tts",
    model_help="HuggingFace repo id or local checkpoint directory",
)


if __name__ == "__main__":
    main()
