# SPDX-License-Identifier: MIT
"""Shared implementation of the piper-tts ``PiperVoice`` drop-in hook.

Each backend package's ``_piper_hook`` owns its isolated state (``_PATCH``,
``_ACTIVATION``, ``_CONFIG``) and passes itself as ``mod`` so monkeypatches and
per-backend ``_dropin`` state stay completely isolated.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import time
from functools import wraps
from threading import RLock
from typing import Any, Callable, Optional, Union
from weakref import WeakSet

from tinyfused_runtime._piper import bind_voice
from tinyfused_runtime._protocols import PiperHookModule


def cache_dir(mod: PiperHookModule) -> pathlib.Path:
    if mod._CONFIG["cache_dir"]:
        return pathlib.Path(mod._CONFIG["cache_dir"])
    return mod.default_cache_dir("piper")


def tfw_cache_path(mod: PiperHookModule, model_path: pathlib.Path) -> pathlib.Path:
    """Return the cached ``.tfw`` path for one ONNX voice (path, size and mtime keyed)."""
    sig = mod.source_signature(model_path, version=mod.PACK_VERSION)
    key = f"{model_path.resolve()}:{sig}"
    h = hashlib.sha256(key.encode()).hexdigest()[:10]
    return mod._cache_dir() / f"{model_path.stem}_{h}.tfw"


def upstream() -> tuple[Any, ...]:
    try:
        from piper_tts import (  # type: ignore[import-not-found]
            PiperConfig,
            PiperVoice,
            SynthesisConfig,
        )
        from piper_tts.voice import (  # type: ignore[import-not-found]
            _DEFAULT_SYNTHESIS_CONFIG,
            ESPEAK_DATA_DIR,
        )
    except ImportError:
        from piper import (  # type: ignore[import-not-found]
            PiperConfig,
            PiperVoice,
            SynthesisConfig,
        )
        from piper.voice import (  # type: ignore[import-not-found]
            _DEFAULT_SYNTHESIS_CONFIG,
            ESPEAK_DATA_DIR,
        )
    return (
        PiperConfig,
        PiperVoice,
        SynthesisConfig,
        _DEFAULT_SYNTHESIS_CONFIG,
        ESPEAK_DATA_DIR,
    )


def settings(voice: Any, syn_config: Any) -> tuple[int, float, float, float]:
    """Return speaker id, length, noise and noise-w scales stock piper would use."""
    config = voice.config

    def pick(value: Any, default: Any) -> Any:
        return default if value is None else value

    speaker_id = syn_config.speaker_id
    if config.num_speakers <= 1:
        speaker_id = 0
    elif speaker_id is None:
        speaker_id = getattr(config, "default_speaker_id", 0)
    return (
        int(speaker_id),
        float(pick(syn_config.length_scale, config.length_scale)),
        float(pick(syn_config.noise_scale, config.noise_scale)),
        float(pick(syn_config.noise_w_scale, config.noise_w_scale)),
    )


def native_ready(native: Any, meta: dict[str, Any]) -> bool:
    # Fail closed for multi-speaker voices until speaker conditioning is verified.
    return (
        native is not None
        and native.handle is not None
        and not meta.get("has_speakers", False)
    )


def ort_model(mod: PiperHookModule, path: pathlib.Path, alignments: bool) -> Union[str, bytes]:
    if not alignments:
        return str(path)
    try:
        import onnx  # type: ignore[import-not-found]
        from piper_tts.patch_voice_with_alignment import (  # type: ignore[import-not-found]
            add_alignment_output,
        )

        model = onnx.load(str(path))
        add_alignment_output(model)
        return bytes(model.SerializeToString())
    except Exception as exc:
        mod.warn_load_fallback(
            "piper", exc, "ONNX Runtime session without word alignments"
        )
        return str(path)


def close_voice(voice: Any) -> None:
    native = getattr(voice, "_tf_bm", None)
    if native is not None:
        native.close()


def ensure_ort_session(mod: PiperHookModule, voice: Any) -> Any:
    if voice.session is None:
        import onnxruntime  # type: ignore[import-not-found]

        voice.session = onnxruntime.InferenceSession(
            mod._ort_model(voice._tf_model_path, voice._tf_include_alignments),
            sess_options=onnxruntime.SessionOptions(),
            providers=["CPUExecutionProvider"],
        )
    return voice.session


def fallback_phoneme_ids_to_audio(
    mod: PiperHookModule,
    voice: Any,
    meta: dict[str, Any],
    native: Any,
    super_call: Callable[..., Any],
    phoneme_ids: list[int],
    syn_config: Any,
    include_alignments: bool,
) -> Any:
    mod.note_delegation(
        meta,
        str(
            meta.get("fallback_reason")
            or "multi-speaker, alignments or native unavailable"
        ),
        warn=native is not None,  # a load fallback already warned once
        engine="piper",
    )
    ensure_ort_session(mod, voice)
    return super_call(
        phoneme_ids,
        syn_config=syn_config,
        include_alignments=include_alignments,
    )


def options(
    mod: PiperHookModule,
    profile: Optional[str],
    lpc: Optional[int],
    lazy_ort: Optional[bool],
    seed: Any,
) -> dict[str, Any]:
    prof = profile if profile is not None else mod._CONFIG["profile"]
    if lpc is None:
        lpc = mod._CONFIG["lpc"]
    if lpc is None:
        lpc = 1 if prof == "interactive" else 0
    return {
        "profile": prof,
        "lpc": lpc,
        "lazy_ort": lazy_ort if lazy_ort is not None else mod._CONFIG["lazy_ort"],
        "seed": seed if seed is not None else mod._CONFIG["seed"],
    }


def _check_piper_sample_rate(meta: dict[str, Any], config: pathlib.Path) -> None:
    if not config.is_file():
        return
    cfg = json.loads(config.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        return
    audio = cfg.get("audio")
    expected_sr = (
        int(audio.get("sample_rate", 22050)) if isinstance(audio, dict) else 22050
    )
    sr = meta.get("sample_rate", 22050)
    if type(sr) is not int or sr != expected_sr:
        raise ValueError(
            f"Piper .tfw sample_rate {meta.get('sample_rate')!r} != config {expected_sr}"
        )


def _validate_piper_tfw(tfw: pathlib.Path, config: pathlib.Path) -> dict[str, Any]:
    """Validate an existing Piper ``.tfw`` + ``.tfw.json`` pair before native open."""
    meta_path = pathlib.Path(f"{tfw}.json")
    if not tfw.is_file():
        raise ValueError(f"Missing Piper .tfw file: {tfw}")
    if not meta_path.is_file():
        raise ValueError(f"Missing Piper .tfw.json sidecar: {meta_path}")
    file_size = tfw.stat().st_size
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise TypeError(f"Invalid Piper .tfw.json manifest: {meta_path}")
    tb = meta.get("total_bytes")
    if type(tb) is not int or tb <= 0 or tb > file_size:
        raise ValueError(
            f"Truncated or invalid Piper .tfw ({file_size} B vs total_bytes={tb!r})"
        )
    offsets = meta.get("offsets")
    if (
        not isinstance(offsets, dict)
        or not offsets
        or any(
            type(off) is not int or off < 0 or off >= tb for off in offsets.values()
        )
    ):
        raise ValueError(
            f"Missing, empty, or out-of-bounds tensor offsets in {meta_path}"
        )
    _check_piper_sample_rate(meta, config)
    return meta


def open_native(
    mod: PiperHookModule,
    open_handle: Callable[[pathlib.Path], Any],
    model: pathlib.Path,
    config: pathlib.Path,
    tfw: pathlib.Path,
    explicit_tfw: bool = False,
) -> tuple[Any, Optional[str], dict[str, Any], float]:
    """Pack or validate the voice and open the native handle; warn and return None on failure."""
    meta: dict[str, Any] = {}
    start = time.perf_counter()
    try:
        if not explicit_tfw or (
            not tfw.exists() and not pathlib.Path(f"{tfw}.json").exists()
        ):
            mod.pack_piper_weights(model, tfw, config)
        pack_ms = (time.perf_counter() - start) * 1000.0
        meta = _validate_piper_tfw(tfw, config)
        if meta.get("has_speakers", False):
            reason = "multi-speaker voice (fail-closed to ORT)"
            return None, mod.warn_load_fallback("piper", reason), meta, pack_ms
        return open_handle(tfw), None, meta, pack_ms
    except Exception as exc:
        pack_ms = (time.perf_counter() - start) * 1000.0
        return None, mod.warn_load_fallback("piper", exc), meta, pack_ms


def load_voice(
    mod: PiperHookModule,
    open_handle: Callable[[pathlib.Path], Any],
    model_path: Union[str, pathlib.Path],
    config_path: Optional[Union[str, pathlib.Path]] = None,
    espeak_data_dir: Optional[Union[str, pathlib.Path]] = None,
    download_dir: Optional[Union[str, pathlib.Path]] = None,
    include_alignments: bool = False,
    *,
    engine: str,
    profile: Optional[str] = None,
    lpc: Optional[int] = None,
    lazy_ort: Optional[bool] = None,
    tfw_path: Optional[Union[str, pathlib.Path]] = None,
    seed: Optional[int] = None,
) -> Any:
    """Load a Piper voice whose synthesis runs on ``open_handle``'s native engine."""
    vclass, PiperConfig, default_espeak = mod._voice_class()
    model = pathlib.Path(model_path)
    config = pathlib.Path(config_path or f"{model_path}.json")
    opts = mod._options(profile, lpc, lazy_ort, seed)
    t0 = time.perf_counter()
    cfg = PiperConfig.from_dict(json.loads(config.read_text(encoding="utf-8")))
    tfw = pathlib.Path(tfw_path) if tfw_path is not None else mod.tfw_cache_path(model)
    native, fallback_reason, tfw_meta, pack_ms = (
        mod._open(open_handle, model, config, tfw, True)
        if tfw_path is not None
        else mod._open(open_handle, model, config, tfw)
    )

    session = None
    if native is None or not opts["lazy_ort"]:
        import onnxruntime

        session = onnxruntime.InferenceSession(
            mod._ort_model(model, include_alignments),
            sess_options=onnxruntime.SessionOptions(),
            providers=["CPUExecutionProvider"],
        )

    voice = vclass(
        config=cfg,
        session=session,
        espeak_data_dir=pathlib.Path(espeak_data_dir or default_espeak),
        download_dir=pathlib.Path(download_dir or pathlib.Path.cwd()),
    )
    voice._tf_bm = native
    voice._tf_model_path = model
    voice._tf_include_alignments = include_alignments
    voice.tinyfused = {
        "engine": engine,
        "accelerated": native is not None,
        "fallback_reason": fallback_reason,
        **opts,
        "tfw_path": str(tfw),
        "vocab_size": int(tfw_meta.get("vocab_size", 0)),
        "has_speakers": bool(tfw_meta.get("has_speakers", False)),
        "pack_ms": round(pack_ms, 2),
        "native_init_ms": round(native.init_ms, 2) if native is not None else 0.0,
        "total_load_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "calls": {"accelerated": 0, "original": 0},
        "last_timings": {},
    }
    return voice


def _register_closer(activation: Any, token: Any, close_fn: Any) -> bool:
    """Attach ``close_fn`` to ``activation`` for uninstall; return True if retired."""
    with activation._lock:
        if activation._methods is None:
            return True
        if callable(close_fn):
            closers = getattr(activation, "_piper_handles", None)
            if closers is None:
                closers = WeakSet()
                activation._piper_handles = closers
            token._piper_close = close_fn
            closers.add(token)
        return False


def _piper_config(
    profile: str,
    lpc: Optional[int],
    lazy_ort: bool,
    cache_dir: Optional[Union[str, pathlib.Path]],
    seed: Optional[int],
) -> dict[str, Any]:
    return {
        "profile": str(profile),
        "lpc": None if lpc is None else int(lpc),
        "lazy_ort": lazy_ort,
        "cache_dir": str(cache_dir) if cache_dir else None,
        "seed": None if seed is None else int(seed),
    }


def _resolve_piper_owner(mod: PiperHookModule) -> tuple[str, Any] | None:
    upstream_name = next(
        (name for name in ("piper_tts", "piper") if mod.available_tested_upstream(name)),
        None,
    )
    if upstream_name is None:
        return None
    owner = mod._target_export(mod._prepare_module(upstream_name), "PiperVoice")
    if owner is None or not mod.ordinary_owner(owner):
        return None
    return upstream_name, owner


def install(
    mod: PiperHookModule,
    load: Callable[..., Any],
    *,
    profile: str,
    lpc: Optional[int],
    lazy_ort: bool,
    cache_dir: Optional[Union[str, pathlib.Path]],
    seed: Optional[int],
) -> bool | None:
    """Patch ``PiperVoice.load`` in place so new voices come from ``load`` (idempotent)."""
    activation = mod._ACTIVATION
    resolved = _resolve_piper_owner(mod)
    if resolved is None:
        return False
    upstream_name, owner = resolved

    patch = mod.InPlacePatch(
        owner, "load", mod._load_patch(load, upstream_name, activation), deferred=True
    )
    config = _piper_config(profile, lpc, lazy_ort, cache_dir, seed)
    with mod.commit_install("piper") as allowed:
        if not allowed or activation is not mod._ACTIVATION:
            return False
        previous, mod._CONFIG = mod._CONFIG, config
        if mod._PATCH is None:
            patch.apply()
            mod._PATCH = patch
    del previous
    return None


def _note_closed_fallback(mod: PiperHookModule, token: Any, meta: Any) -> None:
    if not (token.active and isinstance(meta, dict)):
        return
    note = getattr(mod, "note_delegation", None)
    if callable(note):
        note(
            meta,
            str(meta.get("fallback_reason") or "native handle closed"),
            warn=True,
            engine="piper",
        )
    else:
        mod.count_original(meta)


def _make_lazy_guards(
    mod: PiperHookModule,
    voice: Any,
    token: Any,
    synthesize_stock: Callable[..., Any],
) -> tuple[Callable[[], None], Callable[..., Any], Any]:
    lifecycle = RLock()
    closed = False
    native_synth = voice.phoneme_ids_to_audio
    orig_close = getattr(voice, "close", None)
    meta = getattr(voice, "tinyfused", None)

    def guarded_close() -> None:
        nonlocal closed
        with lifecycle:
            if closed:
                return
            closed = True
            if isinstance(meta, dict):
                meta["accelerated"] = False
            if callable(orig_close):
                orig_close()

    @wraps(native_synth)
    def guarded_native(*args: Any, **kwargs: Any) -> Any:
        with lifecycle:
            if not closed:
                return native_synth(*args, **kwargs)
        _note_closed_fallback(mod, token, meta)
        return synthesize_stock(*args, **kwargs)

    return guarded_close, guarded_native, orig_close


def lazy_piper_load(
    mod: PiperHookModule,
    orig_load: Any,
    load: Callable[..., Any],
    upstream_name: str,
    activation: Any,
    model_path: Any,
    config_path: Any = None,
    use_cuda: bool = False,
    espeak_data_dir: Any = None,
    download_dir: Any = None,
    include_alignments: bool = False,
) -> Any:
    def load_stock() -> Any:
        return orig_load(
            model_path,
            config_path,
            use_cuda,
            espeak_data_dir,
            download_dir,
            include_alignments,
        )

    if use_cuda or not activation.active or not mod._eligible(mod._BLOCKS, upstream_name):
        # not a gate: use_cuda asks for upstream's ONNX Runtime provider.
        return load_stock()

    voice = load(
        model_path,
        config_path=config_path,
        espeak_data_dir=espeak_data_dir,
        download_dir=download_dir,
        include_alignments=include_alignments,
    )
    stock = mod.lazy_stock(load_stock)

    @wraps(voice.phoneme_ids_to_audio)
    def synthesize_stock(*args: Any, **kwargs: Any) -> Any:
        return stock().phoneme_ids_to_audio(*args, **kwargs)

    meta = getattr(voice, "tinyfused", None)
    token = activation.child(meta if isinstance(meta, dict) else {})
    guarded_close, guarded_native, orig_close = _make_lazy_guards(
        mod, voice, token, synthesize_stock
    )
    if _register_closer(
        activation, token, guarded_close if callable(orig_close) else None
    ):
        guarded_close()
        return load_stock()
    if callable(orig_close):
        voice.close = guarded_close
    voice.phoneme_ids_to_audio = mod._route(
        synthesize_stock, guarded_native, mod._BLOCKS, upstream_name, token
    )
    return voice


def _eager_voice_eligible(
    mod: PiperHookModule, voice: Any, use_cuda: bool, activation: Any, upstream_name: str
) -> bool:
    if use_cuda or not activation.active or not mod._eligible(mod._BLOCKS, upstream_name):
        return False
    return voice.config.num_speakers == 1 and len(voice.session.get_outputs()) == 1


def _load_eager_native(
    mod: PiperHookModule, load: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Any | None:
    model = args[0] if args else kwargs["model_path"]
    config = args[1] if len(args) > 1 else kwargs.get("config_path")
    try:
        native = load(model, config_path=config, lazy_ort=True)
    except Exception as exc:
        mod.warn_load_fallback("piper", exc)
        return None
    return native if native.tinyfused["accelerated"] else None


def eager_piper_load(
    mod: PiperHookModule,
    orig_load: Any,
    load: Callable[..., Any],
    upstream_name: str,
    activation: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    voice = orig_load(*args, **kwargs)
    use_cuda = args[2] if len(args) > 2 else kwargs.get("use_cuda", False)
    if not _eager_voice_eligible(mod, voice, use_cuda, activation, upstream_name):
        return voice
    native = _load_eager_native(mod, load, args, kwargs)
    if native is None:
        return voice
    close_fn = getattr(native, "close", None)
    with activation._lock:
        retired = activation._methods is None
    if retired:
        if callable(close_fn):
            close_fn()
        return voice
    synthesize = bind_voice(voice, native, mod.count_original)
    bound_close = getattr(voice, "close", close_fn)
    token = activation.child(voice.tinyfused)
    if _register_closer(activation, token, bound_close):
        if callable(bound_close):
            bound_close()
        return voice
    voice.phoneme_ids_to_audio = mod._route(
        voice.phoneme_ids_to_audio, synthesize, mod._BLOCKS, upstream_name, token
    )
    return voice


def load_patch(
    mod: PiperHookModule, load: Callable[..., Any], upstream_name: str, activation: Any
) -> Callable[[Any], Any]:
    def make_load(orig_load: Any) -> Any:
        def public_load(*args: Any, **kwargs: Any) -> Any:
            if mod._CONFIG["lazy_ort"]:
                return mod._lazy_piper_load(
                    orig_load, load, upstream_name, activation, *args, **kwargs
                )
            return mod._eager_piper_load(
                orig_load, load, upstream_name, activation, args, kwargs
            )

        return public_load

    return make_load


def uninstall(mod: PiperHookModule) -> None:
    """Restore PiperVoice.load in place and close active native handles; idempotent."""
    old_act = mod._ACTIVATION
    mod._ACTIVATION = mod.Activation()
    old_act.invalidate()
    to_close: list[Any] = []
    with old_act._lock:
        closers = getattr(old_act, "_piper_handles", None)
        if closers is not None:
            for tok in list(closers):
                close = getattr(tok, "_piper_close", None)
                tok._piper_close = None
                if callable(close):
                    to_close.append(close)
            closers.clear()
    for close in to_close:
        close()
    if mod._PATCH is not None:
        mod._PATCH.restore()
        mod._PATCH = None
