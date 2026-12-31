# SPDX-License-Identifier: MIT
"""Shared LoudKit & Chatterbox TTS ctypes bindings, windowing, stepwise decode, and hooks."""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import hashlib
import importlib
import math
import pathlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from numpy.typing import NDArray  # type: ignore[import-not-found]

from ._ctypes_wrapper import CTypesABI

MEL_BINS = 80
TOKEN_MEL_RATIO = 2
UPSAMPLE_PER_FRAME = 480
VOCODER_LENGTH_BUCKET = 64
STREAM_FLOW = 1
STREAM_VOCODER = 2

CANCEL_CB_TYPE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
DRAW_CB_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int
)

_U32P = ctypes.POINTER(ctypes.c_uint32)


class LkModelConfig(ctypes.Structure):
    """Exact mirror of ``struct LkModelConfig`` in ``tf_loudkit_engine.mm``."""

    _fields_ = [
        ("t3_n_layers", ctypes.c_int32),
        ("t3_hidden", ctypes.c_int32),
        ("t3_n_heads", ctypes.c_int32),
        ("t3_n_kv_heads", ctypes.c_int32),
        ("t3_head_dim", ctypes.c_int32),
        ("t3_inter_orig", ctypes.c_int32),
        ("t3_inter_pad", ctypes.c_int32),
        ("t3_text_vocab", ctypes.c_int32),
        ("t3_speech_vocab", ctypes.c_int32),
        ("t3_start_speech", ctypes.c_int32),
        ("t3_stop_speech", ctypes.c_int32),
        ("t3_cfg_batch", ctypes.c_int32),
        ("decode_mode", ctypes.c_int32),
        ("flow_guidance", ctypes.c_int32),
        ("flow_guidance_rate", ctypes.c_float),
        ("euler_steps", ctypes.c_int32),
        ("flow_est_n_mid", ctypes.c_int32),
        ("static_length", ctypes.c_int32),
        ("static_prompt_tokens", ctypes.c_int32),
        ("pad_token_id", ctypes.c_int32),
        ("sample_rate", ctypes.c_int32),
        ("t3_has_q8", ctypes.c_int32),
    ]


LOUDKIT_COMMON_ABI = CTypesABI(
    "tf_lk",
    {
        "destroy": (["v"], None),
        "last_error": ([], "s"),
        "device_name": (["v"], "s"),
    },
)

LOUDKIT_CUDA_ABI = CTypesABI(
    "tf_lk",
    {
        "create": (["s", "s", "s", "s", "i"], "v"),
        "cubin_path": (["v"], "s"),
        "get_config": (["v", "i*", "i", "f*", "i"], "i"),
        "bf12_stats": (["v", "i64*", "i64*", "i*"], "i"),
        "audit_kernels": (["v", "i*", "i*", "s", "i"], "i"),
        "philox_kat": (["v", _U32P, _U32P, _U32P, "i"], "i"),
        "t3_generate": (
            [
                "v", "i*", "i", "f*", "i*", "i", "f", "i*", "i", "i*", "i", "u64",
                "i", "i", "d", "d", "d", "i", "i", "i", "f", "i*", "i", "i*",
                "d*", "d*", CANCEL_CB_TYPE, "v", "v", "i", "v", DRAW_CB_TYPE, "v",
            ],
            "i",
        ),
        "t3_teacher_forced": (["v", "i*", "i", "f*", "i*", "i", "f", "i*", "i", "f*"], "i"),
        "t3_prefill_step": (
            ["v", "i*", "i", "f*", "i*", "i", "f", "i*", "i", "i", "i", "f", "f*"],
            "i",
        ),
        "t3_head2_logits": (["v", "i", "i", "f*"], "i"),
        "t3_decode_step_logits": (["v", "i", "i", "i", "i", "i", "f*"], "i"),
        "flow_decode": (
            ["v", "i*", "i", "v", "f*", "i", "i", "u64", "i", "f*", "i", "i", "f", "v", "d*", "v"],
            "i",
        ),
        "flow_debug": (["v", "i*", "i", "f*", "f*", "u64", "f*", "f*"], "i"),
        "voc_synthesize": (["v", "v", "i", "i", "u64", "v", "d*", "v", "v", "v"], "i"),
    },
)

LOUDKIT_METAL_ABI = CTypesABI(
    "tf_lk",
    {
        "create": (["s", "s", "s", "s"], "v"),
        "get_config": (["v", ctypes.POINTER(LkModelConfig)], "i"),
        "philox_4x32_10": (["u32", "u32", "u32", "u32", "u32", "u32", _U32P], None),
        "sample_step": (
            ["f*", "i", "u64", "i", "u8*", "i32*", "i", "d", "d", "d", "i", "i", "i", "i*", "d*"],
            "i",
        ),
        "gpu_gaussian_field": (["v", "u64", "u32", "i", "i", "f*"], "i"),
        "t3_generate": (
            [
                "v", "i32*", "i", "f*", "i32*", "i", "i32*", "i", "u64", "i", "i",
                "d", "d", "d", "i32*", "i", "i", "i", "f", "i", CANCEL_CB_TYPE,
                "v", "i32*", "i", "i32*", "d*", "d*",
            ],
            "i",
        ),
        "t3_prefill": (["v", "i32*", "i", "f*", "i32*", "i", "i32*", "i", "f", "i", "f*"], "i"),
        "bf12_stats": (["v", "i", "i*"], "i"),
        "t3_step": (["v", "i", "i", "i", "i", "i", "f", "i", "f*"], "i"),
        "t3_teacher_forced": (["v", "i32*", "i", "f*", "i32*", "i", "i32*", "i", "i", "f*"], "i"),
        "flow_decode": (
            ["v", "i32*", "i", "f*", "f*", "u64", "i", "i", "f", "i", "i", "i", "f*", "f*", "d*", "d*"],
            "i",
        ),
        "vocode": (["v", "f*", "i", "i", "u64", "i", "f*", "d*"], "i"),
    },
)


def bind_loudkit_lib(lib: Any, *, cuda: bool) -> Any:
    """Bind ``tf_lk_*`` ctypes signatures for CUDA or Metal LoudKit."""
    LOUDKIT_COMMON_ABI.bind(lib)
    return (LOUDKIT_CUDA_ABI if cuda else LOUDKIT_METAL_ABI).bind(lib)


def derive_stage_seed(seed: int, *tags: str | int) -> int:
    """Deterministic SHA-256 stage seed derivation (uint64 LE)."""
    payload = ":".join([str(int(seed)), *(str(tag) for tag in tags)]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little", signed=False)


def derive_window_seed(seed: int, stream: int) -> int:
    """Match ``loudkit.window._derive`` uint64 per-stage stream seed law."""
    return (
        int(seed) * 0x9E3779B97F4A7C15 + int(stream) * 0xBF58476D1CE4E5B9
    ) & 0xFFFFFFFFFFFFFFFF


@dataclass(frozen=True)
class TokenDraws:
    """Random numbers of the caller for the token sampler, on the card."""

    pointer: int
    rows: int
    stream: int
    draw: Callable[[int, int], None]


@dataclass(frozen=True)
class LoudkitVoice:
    """Pure-NumPy voice profile matching ``loudkit.VoiceProfile`` fields."""

    speaker_embedding: NDArray[Any]
    cond_prompt_tokens: NDArray[Any]
    prompt_tokens: NDArray[Any]
    prompt_mel: NDArray[Any]
    flow_embedding: NDArray[Any]
    emotion_adv: float = 0.5
    name: str = ""

    @classmethod
    def from_safetensors(
        cls,
        path: str | pathlib.Path,
        *,
        emotion_adv: float = 0.5,
        loader: Callable[[str | pathlib.Path], dict[str, Any]] | None = None,
    ) -> LoudkitVoice:
        if loader is None:
            from tinyfused_runtime.packers.loudkit import load_voice_safetensors as loader
        raw = loader(path)
        return cls(
            speaker_embedding=raw["speaker_embedding"],
            cond_prompt_tokens=raw["cond_prompt_tokens"],
            prompt_tokens=raw["prompt_tokens"],
            prompt_mel=raw["prompt_mel"],
            flow_embedding=raw["flow_embedding"],
            emotion_adv=float(emotion_adv),
            name=str(raw.get("name", "")),
        )


@dataclass(frozen=True)
class LoudkitSynthTiming:
    """Stage-by-stage timing breakdown (milliseconds)."""

    t3_ms: float
    flow_ms: float
    voc_ms: float
    total_ms: float
    n_tokens: int
    n_samples: int
    sample_rate: int = 24000


def frame_flow_window(
    speech_tokens: Sequence[int] | NDArray[Any],
    flow_prompt_tokens: NDArray[Any],
    flow_prompt_mel: NDArray[Any],
    *,
    static_length: int | None,
    static_prompt_tokens: int | None,
    pad_token_id: int,
    max_speech_tokens: int | None = 255,
) -> tuple[NDArray[Any], NDArray[Any], int, int]:
    """Build framed ``(row_tokens, cond_mel, prompt_frames, n_speech)`` matching ``loudkit.models.windowing``."""
    speech = np.asarray(speech_tokens, dtype=np.int32).reshape(-1)
    n_speech = int(speech.size)
    if max_speech_tokens is not None and n_speech > max_speech_tokens:
        raise ValueError(
            f"Speech window length {n_speech} exceeds max_speech_tokens={max_speech_tokens}"
        )
    prompt_toks = np.asarray(flow_prompt_tokens, dtype=np.int32).reshape(-1)
    prompt_mel = np.asarray(flow_prompt_mel, dtype=np.float32)
    if prompt_mel.ndim != 2 or prompt_mel.shape[0] != MEL_BINS:
        raise ValueError(f"Expected flow_prompt_mel shape (80, F), got {prompt_mel.shape}")

    if static_length is not None and static_length > 0:
        p_cap = int(static_prompt_tokens) if (static_prompt_tokens is not None and static_prompt_tokens > 0) else int(prompt_toks.size)
        p_tok = np.full(p_cap, int(pad_token_id), dtype=np.int32)
        keep_p = min(int(prompt_toks.size), p_cap)
        p_tok[:keep_p] = prompt_toks[:keep_p]
        s_cap = int(static_length)
        s_row = np.full(s_cap, int(pad_token_id), dtype=np.int32)
        keep_s = min(n_speech, s_cap)
        s_row[:keep_s] = speech[:keep_s]
        row = np.ascontiguousarray(np.concatenate([p_tok, s_row]), dtype=np.int32)
        prompt_frames = p_cap * TOKEN_MEL_RATIO
    else:
        row = np.ascontiguousarray(np.concatenate([prompt_toks, speech]), dtype=np.int32)
        prompt_frames = int(prompt_toks.size) * TOKEN_MEL_RATIO

    cond = np.zeros((MEL_BINS, int(row.size) * TOKEN_MEL_RATIO), dtype=np.float32)
    copy_f = min(int(prompt_mel.shape[1]), prompt_frames)
    cond[:, :copy_f] = prompt_mel[:, :copy_f]
    return row, cond, prompt_frames, n_speech


def vocoder_padded_frames(
    n_frames: int, *, static_length: int | None, ragged: bool, right_context: int
) -> int:
    if static_length is None or static_length <= 0:
        return n_frames
    full = int(static_length) * TOKEN_MEL_RATIO
    if not ragged:
        return full
    want = n_frames + right_context
    bucket = ((want + VOCODER_LENGTH_BUCKET - 1) // VOCODER_LENGTH_BUCKET) * VOCODER_LENGTH_BUCKET
    return min(full, bucket)


def eos_floor_from_config(n_text: int, config: Any) -> int:
    sampling = getattr(config, "sampling", None)
    floor_base = int(getattr(sampling, "min_tokens_floor", 10))
    ratio = float(getattr(sampling, "min_tokens_text_ratio", 1.2))
    return max(floor_base, int(math.floor(float(n_text) * ratio)))


def make_cancel_cb(
    should_cancel: Callable[[], bool] | None, *, capture_exc: bool = False
) -> tuple[Any, list[BaseException]]:
    exc_box: list[BaseException] = []
    if should_cancel is None:
        return CANCEL_CB_TYPE(0), exc_box

    def _cb(_ctx: ctypes.c_void_p) -> int:
        if not capture_exc:
            return 1 if should_cancel() else 0
        try:
            return 1 if should_cancel() else 0
        except BaseException as exc:
            exc_box.append(exc)
            return 1

    return CANCEL_CB_TYPE(_cb), exc_box


def prepare_t3_arrays(
    text_tokens: Sequence[int] | NDArray[Any],
    speaker_embedding: NDArray[Any],
    cond_prompt_tokens: Sequence[int] | NDArray[Any],
    extra_tokens: Sequence[int] | NDArray[Any] = (),
) -> tuple[NDArray[np.int32], NDArray[np.float32], NDArray[np.int32], NDArray[np.int32]]:
    return (
        np.ascontiguousarray(text_tokens, dtype=np.int32).reshape(-1),
        np.ascontiguousarray(speaker_embedding, dtype=np.float32).reshape(-1),
        np.ascontiguousarray(cond_prompt_tokens, dtype=np.int32).reshape(-1),
        np.ascontiguousarray(list(extra_tokens) if not isinstance(extra_tokens, np.ndarray) else extra_tokens, dtype=np.int32).reshape(-1),
    )


def parse_device_ordinal(device: str | None, default_id: int) -> int:
    if not device or ":" not in device:
        return default_id
    tail = device.split(":", 1)[1].strip()
    return int(tail) if tail.isdigit() else default_id


def check_cancel(
    should_cancel: Callable[[], bool] | None,
    cancel_exc_type: type[Exception],
    step: int,
) -> None:
    if should_cancel is not None and should_cancel():
        raise cancel_exc_type(f"at decode step {step}: cancelled")


def sample_stepwise_token(
    logits: NDArray[np.float32],
    out: list[int],
    seen: NDArray[np.bool_],
    sampler: Callable[..., int],
    eos_floor: int,
    stop_token: int,
    vocab: int,
    *,
    copy_for_floor: bool = False,
) -> int:
    cur = logits
    if len(out) < eos_floor:
        if copy_for_floor:
            cur = logits.copy()
        cur[stop_token] = -np.inf
    tok = int(sampler(cur, step=len(out), seen=seen))
    out.append(tok)
    if tok != stop_token and 0 <= tok < vocab:
        seen[tok] = True
    return tok


def run_stepwise_t3_decode(
    initial_logits: NDArray[np.float32],
    *,
    pref_list: Sequence[int],
    fused: bool,
    vocab: int,
    max_new_tokens: int,
    eos_floor: int,
    stop_token: int,
    sampler: Callable[..., int],
    should_cancel: Callable[[], bool] | None,
    cancel_exc_type: type[Exception],
    head2_fn: Callable[[int], NDArray[np.float32]],
    step_fn: Callable[[int, int, int], NDArray[np.float32]],
    copy_for_floor: bool = False,
) -> list[int]:
    """Shared stepwise T3 decode loop; always checks cancellation before head2 after first token."""
    seen = np.zeros(vocab, dtype=np.bool_)
    for tok in pref_list:
        if 0 <= tok < vocab:
            seen[tok] = True
    out: list[int] = []
    logits = initial_logits
    pair_idx = 0
    while len(out) < max_new_tokens:
        check_cancel(should_cancel, cancel_exc_type, len(out))
        tok_a = sample_stepwise_token(
            logits, out, seen, sampler, eos_floor, stop_token, vocab, copy_for_floor=copy_for_floor
        )
        if tok_a == stop_token or len(out) >= max_new_tokens:
            break
        tok_b = 0
        if fused:
            check_cancel(should_cancel, cancel_exc_type, len(out))
            logits2 = head2_fn(tok_a)
            tok_b = sample_stepwise_token(
                logits2, out, seen, sampler, eos_floor, stop_token, vocab, copy_for_floor=copy_for_floor
            )
            if tok_b == stop_token or len(out) >= max_new_tokens:
                break
        logits = step_fn(tok_a, tok_b, pair_idx)
        pair_idx += 1
    return out


def build_loudkit_text_frontend(ckpt: Any) -> Any:
    lk_ckpt = importlib.import_module("loudkit.checkpoint")
    try:
        lk_text = importlib.import_module("loudkit.frontend.text")
    except ImportError:
        lk_text = importlib.import_module("loudkit.models.text")
    return lk_text.GraphemeTextFrontend(
        ckpt.resolve_asset(lk_ckpt.TOKENIZER_FILENAME, manifest_key="tokenizer_sha256")
    )


def resolve_loudkit_targets(
    dropin: Any,
    lk_backends: Any,
    lk_exec: Any,
    *,
    stock_device: str,
    intercept: bool,
    need_default_exec: bool = False,
) -> tuple[dict[str, Any], tuple[Any, ...], Any, Any] | None:
    registry = dropin._target_export(lk_backends, "_REGISTRY")
    if type(registry) is not dict or not all(map(dropin.ordinary_owner, (lk_backends, lk_exec))):
        return None
    if intercept and stock_device not in registry:
        if dropin._auto_background():
            return None
        with contextlib.suppress(ImportError):
            importlib.import_module("loudkit.backends.torch_backend")
    devices = dropin._target_export(lk_exec, "_DEVICES")
    original_require = dropin._target_export(lk_backends, "require_backend")
    execution = dropin._target_export(lk_backends, "_default_execution") if need_default_exec else None
    if devices is None or original_require is None or (need_default_exec and execution is None):
        return None
    return registry, tuple(devices), original_require, execution


def plan_loudkit_patches(
    dropin: Any,
    lk_backends: Any,
    lk_exec: Any,
    *,
    device_name: str,
    stock_device: str,
    builder_backend: str,
    build_engine_fn: Callable[..., Any],
    registry: dict[str, Any],
    stock_devices: tuple[Any, ...],
    original_require: Any,
    settings: dict[str, Any],
    intercept: bool,
    activation: Any,
    execution: Any = None,
    vocoder_ragged: bool | None = None,
) -> list[Any]:
    def active() -> bool:
        return activation.active and dropin._eligible(("loudkit",), "loudkit")

    active_devices = (device_name, stock_device) if intercept else (device_name,)

    def require_backend(name: str) -> None:
        if not active() or name.split(":", 1)[0] not in active_devices:
            original_require(name)

    planned: list[Any] = []
    if device_name not in stock_devices:
        planned.append(
            dropin.prepare_attr_patch(
                lk_exec, "_DEVICES", dropin.LiveDevices(stock_devices, device_name, active)
            )
        )
    builder = dropin.loudkit_builder(
        builder_backend,
        partial(build_engine_fn, settings=settings),
        registry.get(stock_device),
        registry,
        original_require,
        stock_device,
        activation,
    )
    planned.append(
        dropin.prepare_attr_patch(
            lk_backends, "_REGISTRY", dropin.LiveRegistry(registry, device_name, builder, active)
        )
    )
    if intercept:
        planned.append(dropin.ItemPatch(registry, stock_device, builder, deferred=True))
    planned.append(dropin.prepare_attr_patch(lk_backends, "require_backend", require_backend))

    if execution is not None and vocoder_ragged is not None:
        def default_execution(original: Callable[..., Any]) -> Callable[..., Any]:
            def configured(ckpt: Any, name: str, *, decode: Any) -> Any:
                result = original(ckpt, name, decode=decode)
                if active() and name.split(":", 1)[0] == device_name:
                    return dataclasses.replace(result, vocoder_ragged=bool(vocoder_ragged))
                return result

            return configured

        if dropin.InPlacePatch.supports(lk_backends, "_default_execution"):
            planned.append(
                dropin.InPlacePatch(lk_backends, "_default_execution", default_execution, deferred=True)
            )
        else:
            planned.append(
                dropin.prepare_attr_patch(
                    lk_backends, "_default_execution", default_execution(execution)
                )
            )
    return planned


def commit_loudkit_patches(
    dropin: Any,
    lock: Any,
    patches: list[Any],
    planned: list[Any],
    options: dict[str, Any],
    settings: dict[str, Any],
    activation: Any,
    get_activation: Callable[[], Any],
    set_activation: Callable[[Any], None],
    *,
    on_already_installed: Callable[[], Any],
    on_committed: Callable[[], Any],
) -> Any:
    """Atomically publish planned LoudKit patches under ``commit_install`` and ``lock``."""
    with dropin.commit_install("loudkit") as allowed, lock:
        if not allowed or activation is not get_activation():
            return False
        if patches:
            return on_already_installed()
        try:
            dropin.publish_patches(patches, planned)
        except Exception:
            activation.invalidate()
            set_activation(dropin.Activation())
            raise
        dropin.retain_displaced(options.copy())
        options.update(settings)
        return on_committed()


def uninstall_loudkit_patches(
    dropin: Any,
    lock: Any,
    patches: list[Any],
    options: dict[str, Any],
    get_activation: Callable[[], Any],
    set_activation: Callable[[Any], None],
) -> None:
    """Restore LoudKit patches and invalidate hook activation under ``lock``."""
    with lock:
        get_activation().invalidate()
        set_activation(dropin.Activation())
        dropin.restore_patches(patches)
        dropin.retain_displaced(options.copy())
        options.clear()

