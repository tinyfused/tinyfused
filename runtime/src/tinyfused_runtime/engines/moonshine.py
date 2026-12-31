# SPDX-License-Identifier: MIT
"""Shared Moonshine ASR ctypes bindings, transcription, and drop-in helpers."""

from __future__ import annotations

import ctypes
import pathlib
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Optional, Tuple, Union

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime._moonshine import (
    Attached,
    explicit_request,
    explicit_together,
    fill_up,
    preserve_methods,
)

from ._ctypes_wrapper import CTypesABI, decode_last_error

_F32P = ctypes.POINTER(ctypes.c_float)
_I32P = ctypes.POINTER(ctypes.c_int)

MOONSHINE_COMMON_ABI = CTypesABI(
    "tf_ms",
    {
        "destroy": (["v"], None),
        "last_error": ([], "s"),
        "hidden_size": (["v"], "i"),
        "vocab_size": (["v"], "i"),
        "bos_id": (["v"], "i"),
        "eos_id": (["v"], "i"),
        "last_formats": (["v"], "i"),
        "transcribe_beam": (
            ["v", "f*", "i", "i", "i", "i", "d", "i", "i*", "i", "d*", "d*"],
            "i",
        ),
        "probe": (["v", "f*", "i", "i", "i", "i*", "i", "f*", "i*", "f*"], "i"),
    },
)

MOONSHINE_CUDA_ABI = CTypesABI(
    "tf_ms",
    {
        "create": (["s", "s"], "v"),
        "get_bf12_stats": (["v", "i*", "i*", "i*"], "i"),
        "get_cubin_path": (["v", "s", "i"], "i"),
        "transcribe": (["v", "f*", "i", "i", "i", "i", "i*", "i", "d*", "d*"], "i"),
        "transcribe_clips": (
            ["v", "u64", "i", "u64", "i", "i", "v", "i", "i*", "i", "i*", "d*", "d*"],
            "i",
        ),
    },
)

MOONSHINE_METAL_ABI = CTypesABI(
    "tf_ms",
    {
        "create": (["s", "s", "s"], "v"),
        "has_fp32_dec": (["v"], "i"),
        "takes_clips": (["v", "i"], "i"),
        "transcribe": (["v", "f*", "i", "i", "i", "i", "i", "i*", "i", "d*", "d*"], "i"),
        "transcribe_clips": (
            ["v", "v", "i", "i", "v", "i", "i*", "i", "i*", "d*", "d*"],
            "i",
        ),
    },
)


def bind_moonshine_lib(lib: Any, *, cuda: bool) -> Any:
    """Bind ``tf_ms_*`` ctypes signatures on ``lib``."""
    MOONSHINE_COMMON_ABI.bind(lib)
    return (MOONSHINE_CUDA_ABI if cuda else MOONSHINE_METAL_ABI).bind(lib)


def last_formats(
    lib: ctypes.CDLL, handle: Any, format_codes: Mapping[str, int]
) -> frozenset[str]:
    """Weight formats the engine's last call dispatched (call inside a native_call)."""
    mask = int(lib.tf_ms_last_formats(handle))
    return frozenset(name for name, code in format_codes.items() if mask >> code & 1)


def precision_name(formats: frozenset[str]) -> Optional[str]:
    """Name the weight formats one native call dispatched (``fp16``, ``bf12``, ``fp16+q8``...)."""
    return "+".join(sorted(formats)) or None


def resolve_model_dir(
    model_id_or_path: Union[str, pathlib.Path],
    cached_snapshot_fn: Callable[[str], pathlib.Path | None],
) -> pathlib.Path:
    p = pathlib.Path(model_id_or_path)
    if p.exists() and (p / "model.safetensors").exists():
        return p
    if (cached := cached_snapshot_fn(str(model_id_or_path))) is not None:
        return cached
    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

    return pathlib.Path(snapshot_download(str(model_id_or_path)))


def finish_moonshine_init(engine: Any, init_ms: float) -> None:
    if not engine.handle:
        err = decode_last_error(engine.lib, "tf_ms_last_error", "unknown")
        raise RuntimeError(f"tf_ms_create failed: {err}")
    engine.init_ms = init_ms
    engine.hidden_size = int(engine.lib.tf_ms_hidden_size(engine.handle))
    engine.vocab_size = int(engine.lib.tf_ms_vocab_size(engine.handle))
    engine.bos_id = int(engine.lib.tf_ms_bos_id(engine.handle))
    engine.eos_id = int(engine.lib.tf_ms_eos_id(engine.handle))
    engine.last_formats = frozenset()


def moonshine_transcribe_beam_core(
    engine: Any,
    audio_f32: np.ndarray,
    quant_code: int,
    format_codes: Mapping[str, int],
    *,
    num_beams: int,
    max_new_tokens: int,
    length_penalty: float,
    early_stopping: int,
    measure_split: bool,
) -> Tuple[list[int], dict[str, float]]:
    wav = np.ascontiguousarray(audio_f32, dtype=np.float32).reshape(-1)
    tok_buf = np.zeros(max(1, max_new_tokens + 1), dtype=np.int32)
    me, md = ctypes.c_double(), ctypes.c_double()
    n = int(
        engine.lib.tf_ms_transcribe_beam(
            engine.handle,
            wav.ctypes.data_as(_F32P),
            int(wav.shape[0]),
            ctypes.c_int(quant_code),
            ctypes.c_int(num_beams),
            ctypes.c_int(max_new_tokens),
            ctypes.c_double(length_penalty),
            ctypes.c_int(early_stopping),
            tok_buf.ctypes.data_as(_I32P),
            int(tok_buf.shape[0]),
            ctypes.byref(me) if measure_split else None,
            ctypes.byref(md) if measure_split else None,
        )
    )
    if n < 0:
        err = decode_last_error(engine.lib, "tf_ms_last_error", "unknown")
        raise RuntimeError(f"tf_ms_transcribe_beam failed: {err}")
    engine.last_formats = last_formats(engine.lib, engine.handle, format_codes)
    return [engine.bos_id] + tok_buf[:n].tolist(), {
        "ms_enc": me.value,
        "ms_dec": md.value,
    }


def moonshine_transcribe_ids_core(
    engine: Any,
    audio_f32: np.ndarray,
    quant_code: int,
    format_codes: Mapping[str, int],
    extra_int_args: Tuple[int, ...],
    *,
    max_new_tokens: int,
    measure_split: bool,
) -> Tuple[list[int], dict[str, float]]:
    wav = np.ascontiguousarray(audio_f32, dtype=np.float32).reshape(-1)
    tok_buf = np.zeros(512, dtype=np.int32)
    me, md = ctypes.c_double(0.0), ctypes.c_double(0.0)
    n = int(
        engine.lib.tf_ms_transcribe(
            engine.handle,
            wav.ctypes.data_as(_F32P),
            int(wav.shape[0]),
            ctypes.c_int(quant_code),
            ctypes.c_int(max_new_tokens),
            *(ctypes.c_int(v) for v in extra_int_args),
            tok_buf.ctypes.data_as(_I32P),
            512,
            ctypes.byref(me) if measure_split else None,
            ctypes.byref(md) if measure_split else None,
        )
    )
    if n < 0:
        err = decode_last_error(engine.lib, "tf_ms_last_error", "unknown")
        raise RuntimeError(f"tf_ms_transcribe failed: {err}")
    engine.last_formats = last_formats(engine.lib, engine.handle, format_codes)
    return [engine.bos_id] + tok_buf[:n].tolist(), {
        "ms_enc": me.value,
        "ms_dec": md.value,
    }


def moonshine_transcribe_clips_core(
    engine: Any,
    audio: Any,
    format_codes: Mapping[str, int],
    *,
    max_new_tokens: int = 0,
    measure_split: bool = False,
    own: Optional[Sequence[int]] = None,
    stream: Optional[int] = None,
    cuda_abi: bool = False,
) -> Tuple[list[list[int]], dict[str, float]]:
    """Shared batch clip transcription for CUDA (13-arg ABI) and Metal (11-arg ABI)."""
    if stream is None:
        audio = np.ascontiguousarray(audio, dtype=np.float32)
    clips, samples = audio.shape
    frames = None if own is None else np.array(own, dtype=np.int32)
    if frames is not None and frames.shape != (clips,):
        raise ValueError(f"{frames.shape} frame counts for {clips} clips")
    tokens = np.zeros((clips, 512), dtype=np.int32)
    lengths = np.zeros(clips, dtype=np.int32)
    me, md = ctypes.c_double(), ctypes.c_double()
    data_ptr = audio.ctypes.data if stream is None else audio.data_ptr()
    head_args: tuple[Any, ...] = (
        (data_ptr, int(stream is not None), stream or 0) if cuda_abi else (data_ptr,)
    )
    done = int(
        engine.lib.tf_ms_transcribe_clips(
            engine.handle,
            *head_args,
            clips,
            samples,
            None if frames is None else frames.ctypes.data,
            max_new_tokens,
            tokens.ctypes.data_as(_I32P),
            tokens.shape[1],
            lengths.ctypes.data_as(_I32P),
            ctypes.byref(me) if measure_split else None,
            ctypes.byref(md) if measure_split else None,
        )
    )
    if done != clips:
        err = decode_last_error(engine.lib, "tf_ms_last_error", "unknown")
        raise RuntimeError(f"tf_ms_transcribe_clips failed: {err}")
    engine.last_formats = last_formats(engine.lib, engine.handle, format_codes)
    rows = [
        [engine.bos_id, *row[:n].tolist()]
        for row, n in zip(tokens, lengths.tolist(), strict=True)
    ]
    return rows, {"ms_enc": me.value, "ms_dec": md.value}


def moonshine_probe_core(
    engine: Any,
    audio_f32: np.ndarray,
    quant_code: int,
    max_new_tokens: int = 0,
) -> Tuple[list[int], np.ndarray, np.ndarray]:
    wav = np.ascontiguousarray(audio_f32, dtype=np.float32).reshape(-1)
    n_eff = max(int(wav.shape[0]), 512)
    t_enc_est = (((n_eff - 127) // 64 + 1 - 7) // 3 + 1 - 3) // 2 + 1
    enc_buf = np.zeros((t_enc_est, engine.hidden_size), dtype=np.float32)
    t_enc_out = ctypes.c_int(0)
    logits_buf = np.zeros(engine.vocab_size, dtype=np.float32)
    tok_buf = np.zeros(512, dtype=np.int32)
    n = int(
        engine.lib.tf_ms_probe(
            engine.handle,
            wav.ctypes.data_as(_F32P),
            int(wav.shape[0]),
            ctypes.c_int(quant_code),
            ctypes.c_int(max_new_tokens),
            tok_buf.ctypes.data_as(_I32P),
            512,
            enc_buf.ctypes.data_as(_F32P),
            ctypes.byref(t_enc_out),
            logits_buf.ctypes.data_as(_F32P),
        )
    )
    if n < 0:
        err = decode_last_error(engine.lib, "tf_ms_last_error", "unknown")
        raise RuntimeError(f"tf_ms_probe failed: {err}")
    return [engine.bos_id] + tok_buf[:n].tolist(), enc_buf[: t_enc_out.value].copy(), logits_buf.copy()


def resolve_moonshine_request(
    dropin: Any,
    torch: Any,
    model: Any,
    bm: Any,
    attached: Any,
    meta: dict[str, Any],
    activation: Any,
    inputs: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[bool, Any, Any, Any, str | None]:
    input_values = kwargs.get("input_values", inputs)
    live = activation is None or (
        activation.active and dropin._eligible(("moonshine",), "transformers")
    )
    if not live:
        return live, input_values, None, False, "inactive"
    if bm.handle is None or args or (inputs is not None and "input_values" in kwargs):
        return live, input_values, None, False, "audio input"
    request = explicit_request(
        dropin, torch, model, input_values, kwargs, bm.bos_id, bm.eos_id
    )
    if isinstance(request, str):
        return live, input_values, None, False, request
    change = attached.change(torch, model)
    if change:
        return live, input_values, None, False, change
    together = explicit_together(bm, input_values, request, meta["dec_quant"])
    if isinstance(together, str):
        return live, input_values, None, False, together
    return live, input_values, request, together, None


def run_moonshine_accelerated(
    dropin: Any,
    torch: Any,
    bm: Any,
    meta: dict[str, Any],
    one_clip_fn: Callable[[Any, dict[str, Any], Any, np.ndarray], list[int]],
    input_values: Any,
    search: Any,
    pad: int,
    own: Any,
    together: Any,
) -> Any:
    if together:
        rows = bm.transcribe_clips(input_values, search.max_new_tokens, own)
    else:
        audio = input_values.detach().to(device="cpu").to(torch.float32)
        rows = [one_clip_fn(bm, meta, search, wav) for wav in audio.numpy()]
    ids = torch.tensor(fill_up(rows, pad), dtype=torch.long, device=input_values.device)
    meta["effective_precision"] = precision_name(bm.last_formats)
    dropin.count_accelerated(meta)
    return ids


def prepare_moonshine_attach(
    dropin: Any,
    model: Any,
    model_dir: Union[str, pathlib.Path],
    *,
    handle_attr: str,
    handle_cls: type[Any],
    attached_cls: Any,
    tfw_resolver: Callable[[pathlib.Path], pathlib.Path],
    dec_quant: str,
    extra_meta: dict[str, Any],
    load_options: Mapping[str, Any] | None,
) -> tuple[Any, Any, Any, dict[str, Any], Any]:
    import torch  # type: ignore[import-not-found]

    mdir = dropin.snapshot_path(model_dir, model, load_options or {})
    t0 = time.perf_counter()
    tp = tfw_resolver(mdir)
    attached = attached_cls(torch, model)
    bm = handle_cls(tp)
    orig_generate = model.generate
    meta: dict[str, Any] = {
        "engine": "moonshine",
        "accelerated": True,
        "dec_quant": dec_quant,
        "precision": dec_quant,
        "effective_precision": None,
        "checkpoint": str(mdir),
        **extra_meta,
        "tfw_path": str(tp),
        "init_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "calls": {"accelerated": 0, "original": 0},
    }
    setattr(model, handle_attr, bm)
    model.tinyfused = meta
    return torch, bm, attached, meta, orig_generate


def finalize_moonshine_attach(
    dropin: Any, model: Any, meta: dict[str, Any], orig_generate: Any, accelerated_generate: Any
) -> Any:
    model.generate = dropin.verified(
        "moonshine",
        preserve_methods(dropin, model, meta, accelerated_generate),
        orig_generate,
        lambda: meta["effective_precision"],
    )
    return model


def install_moonshine_engine(
    mod: Any,
    dropin: Any,
    loader: Any,
    attach_fn: Callable[..., Any],
    config: dict[str, Any],
) -> bool | None:
    if not loader.install():
        return False
    if dropin._AUTO_UPSTREAM.get() is not None:
        return True
    activation = mod._ACTIVATION

    def _patched_from_pretrained(
        model: Any,
        pretrained_model_name_or_path: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if not activation.active or not dropin._eligible(("moonshine",), "transformers"):
            return model
        try:
            dropin.load_options(args, kwargs, *dropin.HF_LOAD_OPTIONS)
            attach_fn(
                model,
                pretrained_model_name_or_path,
                _activation=activation,
                _load_options=kwargs,
            )
        except Exception as exc:
            model.tinyfused = {
                "engine": "moonshine",
                "accelerated": False,
                "error": dropin.warn_load_fallback("moonshine", "checkpoint", str(exc)),
            }
        return model

    with dropin.commit_install("moonshine") as allowed:
        if not allowed or activation is not mod._ACTIVATION:
            return False
        previous, mod._CONFIG = mod._CONFIG, config
        loader.explicit = _patched_from_pretrained
    del previous  # an option can run code of its own as it goes, so only after the lock
    return None


def resolve_moonshine_tfw(
    mdir: pathlib.Path,
    tfw_path: Optional[Union[str, pathlib.Path]],
    checkpoint_pack_fn: Callable[[pathlib.Path], pathlib.Path],
    pack_weights_fn: Callable[..., Any],
    *,
    include_fp32: bool,
) -> pathlib.Path:
    if tfw_path is None:
        return checkpoint_pack_fn(mdir)
    tp = pathlib.Path(tfw_path)
    if not tp.exists() or not pathlib.Path(f"{tp}.json").exists():
        pack_weights_fn(mdir, tp, include_fp32_dec=include_fp32)
    return tp


def checkpoint_pack_moonshine(
    cached_pack_fn: Callable[..., pathlib.Path],
    content_digest_fn: Callable[[pathlib.Path], str],
    pack_weights_fn: Callable[..., Any],
    model_dir: pathlib.Path,
    *,
    include_fp32: bool,
    cache_dir: Any,
    pack_version: Any,
) -> pathlib.Path:
    """Return the checkpoint's ``.tfw``, packing it first when no fresh one exists."""
    weights = model_dir / "model.safetensors"
    return cached_pack_fn(
        "moonshine",
        model_dir,
        lambda source, staged: pack_weights_fn(
            source, staged, include_fp32_dec=include_fp32, force=True
        ),
        variant=f"rope=2:f32={int(include_fp32)}:sha256={content_digest_fn(weights)}",
        cache_dir=pathlib.Path(cache_dir) if cache_dir else None,
        version=pack_version,
    )


def moonshine_one_clip(
    bm: Any, meta: dict[str, Any], search: Any, wav: np.ndarray, *, pass_lpc: bool
) -> list[int]:
    """Decode one clip via greedy or beam search on a Moonshine handle."""
    if search.num_beams == 1:
        extra = {"lpc": int(meta["lpc"])} if pass_lpc else {}
        return bm.transcribe_ids(
            wav,
            quant=meta["dec_quant"],
            max_new_tokens=search.max_new_tokens,
            steps_per_batch=int(meta["steps_per_batch"]),
            **extra,
        )[0]
    return bm.transcribe_beam_ids(
        wav,
        quant=meta["dec_quant"],
        num_beams=search.num_beams,
        max_new_tokens=search.max_new_tokens,
        length_penalty=search.length_penalty,
        early_stopping=search.early_stopping,
    )[0]


def uninstall_moonshine_engine(mod: Any, activation_cls: type[Any], loader: Any) -> None:
    """Invalidate activation and uninstall the Moonshine loader."""
    mod._ACTIVATION.invalidate()
    mod._ACTIVATION = activation_cls()
    loader.uninstall()

