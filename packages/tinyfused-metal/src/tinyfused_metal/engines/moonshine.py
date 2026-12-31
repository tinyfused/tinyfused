# SPDX-License-Identifier: MIT
"""Fail-closed 1-line drop-in accelerator for Hugging Face `transformers` `MoonshineForConditionalGeneration`."""

from __future__ import annotations

import ctypes
import pathlib
import sys
import time
from collections.abc import Mapping, Sequence
from typing import Any, Optional, Union

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime._env import resolve_weight_quant
from tinyfused_runtime._moonshine import Attached, Loader
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods
from tinyfused_runtime.engines.moonshine import (
    bind_moonshine_lib,
    checkpoint_pack_moonshine,
    finalize_moonshine_attach,
    finish_moonshine_init,
    install_moonshine_engine,
    last_formats,
    moonshine_one_clip,
    moonshine_transcribe_beam_core,
    moonshine_transcribe_clips_core,
    moonshine_transcribe_ids_core,
    prepare_moonshine_attach,
    resolve_model_dir,
    resolve_moonshine_request,
    resolve_moonshine_tfw,
    run_moonshine_accelerated,
    uninstall_moonshine_engine,
)

from tinyfused_metal import _dropin, load_library, shader_path
from tinyfused_metal._dropin import (
    Activation,
    accelerator_failed,
    cached_pack,
    cached_snapshot,
    content_digest,
    engine_uninstall,
    legacy_install,
    note_delegation,
)
from tinyfused_metal._native import NativeCalls, native_call
from tinyfused_metal.packers.moonshine import PACK_VERSION, pack_moonshine_weights
from tinyfused_metal.tfw import validate_tfw

_DIR = pathlib.Path(__file__).resolve().parent
_LIB_PATH = _DIR / "libtf_moonshine_metal.dylib"
_COMMON_MSL = _DIR / "tf_metal_common.metal"
_MOONSHINE_MSL = _DIR / "tf_moonshine.metal"

_LIB: Optional[ctypes.CDLL] = None
_ACTIVATION = Activation()
_CONFIG: dict[str, Any] = {
    "dec_quant": "auto",  # see MOONSHINE_QUANT
    "profile": "interactive",
    "lpc": None,
    "steps_per_batch": None,
    "cache_dir": None,
}

# quant mode -> decoder weight format. auto is lossless fp16; bf12/q8 require explicit opt-in.
MOONSHINE_QUANT = {
    "auto": "fp16",
    "fp16": "fp16",
    "q8": "q8",
    "bf12": "bf12",
    "fp32": "fp32",
}
# decoder weight format -> native quant_mode, also its bit in tf_ms_last_formats()
_FORMAT_CODES = {"fp16": 0, "q8": 1, "fp32": 2, "bf12": 3}


def decoder_format(quant: Optional[str]) -> str:
    """Resolve ``dec_quant`` (or ``TINYFUSED_QUANT`` when unset/auto) to a decoder weight format."""
    return resolve_weight_quant("moonshine", quant, MOONSHINE_QUANT)


def _last_formats(lib: ctypes.CDLL, handle: Any) -> frozenset[str]:
    return last_formats(lib, handle, _FORMAT_CODES)


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = bind_moonshine_lib(load_library("moonshine"), cuda=False)
    return _LIB


def _resolve_model_dir(model_id_or_path: Union[str, pathlib.Path]) -> pathlib.Path:
    return resolve_model_dir(model_id_or_path, cached_snapshot)


def _checkpoint_pack(model_dir: pathlib.Path, include_fp32: bool) -> pathlib.Path:
    """Return the checkpoint's .tfw, packing it first when no fresh one exists."""
    return checkpoint_pack_moonshine(
        cached_pack, content_digest, pack_moonshine_weights, model_dir,
        include_fp32=include_fp32, cache_dir=_CONFIG["cache_dir"], pack_version=PACK_VERSION,
    )


@attach_methods(
    {},
    destroy_fn="tf_ms_destroy",
    handle_attr="handle",
    lib_attr="lib",
    context_manager=False,
)
class _BareMetalMoonshineHandle(NativeCalls):
    _handle_attr = "handle"

    def __init__(self, tfw_path: pathlib.Path) -> None:
        self.lib = _get_lib()
        self.tfw_path = tfw_path
        t0 = time.perf_counter()
        validate_tfw(tfw_path)
        self.handle = self.lib.tf_ms_create(
            str(shader_path("tf_metal_common.metal", "moonshine")).encode(),
            str(shader_path("tf_moonshine.metal", "moonshine")).encode(),
            str(tfw_path).encode(),
        )
        finish_moonshine_init(self, (time.perf_counter() - t0) * 1000.0)
        self.has_fp32_dec = bool(self.lib.tf_ms_has_fp32_dec(self.handle))

    @native_call
    def transcribe_ids(
        self,
        audio_f32: np.ndarray,
        quant: str = "auto",
        max_new_tokens: int = 0,
        lpc: int = 1,
        steps_per_batch: int = 0,
        measure_split: bool = False,
    ) -> tuple[list[int], dict[str, float]]:
        return moonshine_transcribe_ids_core(
            self,
            audio_f32,
            _FORMAT_CODES[decoder_format(quant)],
            _FORMAT_CODES,
            (lpc, steps_per_batch),
            max_new_tokens=max_new_tokens,
            measure_split=measure_split,
        )

    @native_call
    def takes_clips(self, samples: int) -> bool:
        """Whether ``transcribe_batch_ids`` has kernels for clips of this length."""
        return bool(self.lib.tf_ms_takes_clips(self.handle, samples))

    @native_call
    def transcribe_batch_ids(
        self,
        audio: np.ndarray,
        max_new_tokens: int = 0,
        measure_split: bool = False,
        own: Optional[Sequence[int]] = None,
    ) -> tuple[list[list[int]], dict[str, float]]:
        """Greedy decoding of up to 32 clips together, with FP16 weights."""
        return moonshine_transcribe_clips_core(
            self,
            audio,
            _FORMAT_CODES,
            max_new_tokens=max_new_tokens,
            measure_split=measure_split,
            own=own,
            cuda_abi=False,
        )

    def transcribe_clips(
        self, audio: Any, max_new_tokens: int, own: Optional[Sequence[int]] = None
    ) -> list[list[int]]:
        """Decode a [clips, samples] tensor; ``own`` as in ``transcribe_batch_ids``."""
        import torch  # type: ignore[import-not-found]

        samples = audio.detach().to(device="cpu").to(torch.float32).numpy()
        return self.transcribe_batch_ids(samples, max_new_tokens, own=own)[0]

    @native_call
    def transcribe_beam_ids(
        self,
        audio_f32: np.ndarray,
        quant: str = "auto",
        num_beams: int = 5,
        max_new_tokens: int = 193,
        length_penalty: float = 1.0,
        early_stopping: int = 0,
        measure_split: bool = False,
    ) -> tuple[list[int], dict[str, float]]:
        """Beam search as Transformers runs it: the best hypothesis, EOS included."""
        return moonshine_transcribe_beam_core(
            self,
            audio_f32,
            _FORMAT_CODES[decoder_format(quant)],
            _FORMAT_CODES,
            num_beams=num_beams,
            max_new_tokens=max_new_tokens,
            length_penalty=length_penalty,
            early_stopping=early_stopping,
            measure_split=measure_split,
        )


class BareMetalMoonshine:
    """Zero-PyTorch, zero-transformers standalone bare-Metal Apple Silicon Moonshine engine!"""

    def __init__(
        self,
        model_dir: pathlib.Path,
        tfw_path: pathlib.Path,
        dec_quant: str = "auto",
        profile: str = "interactive",
        lpc: Optional[int] = None,
        steps_per_batch: Optional[int] = None,
    ) -> None:
        from tokenizers import Tokenizer  # type: ignore[import-not-found]

        t0 = time.perf_counter()
        self.model_dir = model_dir
        self.tfw_path = tfw_path
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.bm = _BareMetalMoonshineHandle(tfw_path)
        use_lpc = lpc if lpc is not None else (1 if profile == "interactive" else 0)
        use_k = steps_per_batch if steps_per_batch is not None else (4 if use_lpc > 0 else 16)
        self.dec_quant = dec_quant
        self.lpc = use_lpc
        self.steps_per_batch = use_k
        self.tinyfused = {
            "engine": "bare_metal_moonshine_standalone",
            "model_dir": str(model_dir),
            "tfw_path": str(tfw_path),
            "dec_quant": dec_quant,
            "profile": profile,
            "lpc": use_lpc,
            "steps_per_batch": use_k,
            "load_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_path: Union[str, pathlib.Path],
        *,
        tfw_path: Optional[Union[str, pathlib.Path]] = None,
        dec_quant: str = "auto",
        profile: str = "interactive",
        lpc: Optional[int] = None,
        steps_per_batch: Optional[int] = None,
        include_fp32_dec: bool = False,
    ) -> "BareMetalMoonshine":
        mdir = _resolve_model_dir(model_id_or_path)
        tp = resolve_moonshine_tfw(
            mdir,
            tfw_path,
            lambda d: _checkpoint_pack(d, include_fp32_dec),
            pack_moonshine_weights,
            include_fp32=include_fp32_dec,
        )
        return cls(
            mdir, tp, dec_quant=dec_quant, profile=profile, lpc=lpc, steps_per_batch=steps_per_batch
        )

    def transcribe_audio(self, pcm_16k: np.ndarray, max_new_tokens: int = 0) -> str:
        ids, _ = self.bm.transcribe_ids(
            pcm_16k,
            quant=self.dec_quant,
            max_new_tokens=max_new_tokens,
            lpc=self.lpc,
            steps_per_batch=self.steps_per_batch,
        )
        return str(self.tokenizer.decode(ids, skip_special_tokens=True))

    def close(self) -> None:
        self.bm.close()


def _resolve_metal_attach_knobs(
    dec_quant: Optional[str],
    profile: Optional[str],
    lpc: Optional[int],
    steps_per_batch: Optional[int],
) -> tuple[str, str, int, int]:
    prof = profile if profile is not None else _CONFIG["profile"]
    dq = decoder_format(dec_quant if dec_quant is not None else _CONFIG["dec_quant"])
    cfg_lpc = _CONFIG["lpc"]
    use_lpc = lpc if lpc is not None else (cfg_lpc if cfg_lpc is not None else (1 if prof == "interactive" else 0))
    cfg_k = _CONFIG["steps_per_batch"]
    use_k = steps_per_batch if steps_per_batch is not None else (cfg_k if cfg_k is not None else (4 if use_lpc > 0 else 16))
    return prof, dq, use_lpc, use_k


def attach_bare_metal(
    model: Any,
    model_dir: Union[str, pathlib.Path],
    *,
    tfw_path: Optional[Union[str, pathlib.Path]] = None,
    dec_quant: Optional[str] = None,
    profile: Optional[str] = None,
    lpc: Optional[int] = None,
    steps_per_batch: Optional[int] = None,
    _activation: Activation | None = None,
    _load_options: Mapping[str, Any] | None = None,
) -> Any:
    """Attach bare-Metal acceleration to a Hugging Face `MoonshineForConditionalGeneration` instance."""
    prof, dq, use_lpc, use_k = _resolve_metal_attach_knobs(dec_quant, profile, lpc, steps_per_batch)
    torch, bm, attached, meta, orig_generate = prepare_moonshine_attach(
        _dropin, model, model_dir, handle_attr="_tf_bm", handle_cls=_BareMetalMoonshineHandle,
        attached_cls=Attached,
        tfw_resolver=lambda d: resolve_moonshine_tfw(
            d, tfw_path, lambda p: _checkpoint_pack(p, include_fp32=(dq == "fp32")),
            pack_moonshine_weights, include_fp32=(dq == "fp32"),
        ),
        dec_quant=dq, extra_meta={"profile": prof, "lpc": use_lpc, "steps_per_batch": use_k},
        load_options=_load_options,
    )
    def _accelerated_generate(inputs: Any = None, *args: Any, **kwargs: Any) -> Any:
        live, input_values, request, together, reason = resolve_moonshine_request(
            _dropin, torch, model, bm, attached, meta, _activation, inputs, args, kwargs
        )
        if reason is None:
            search, pad, own = request
            try:
                return run_moonshine_accelerated(
                    _dropin, torch, bm, meta,
                    lambda h, m, s, w: moonshine_one_clip(h, m, s, w, pass_lpc=True),
                    input_values, search, pad, own, together,
                )
            except Exception as exc:
                accelerator_failed(meta, exc, "moonshine generate")
        note_delegation(meta, reason if live else "inactive", warn=live, engine="moonshine")
        return orig_generate(inputs, *args, **kwargs) if inputs is not None else orig_generate(*args, **kwargs)

    return finalize_moonshine_attach(_dropin, model, meta, orig_generate, _accelerated_generate)


_loader = Loader(
    _dropin,
    lambda path: _BareMetalMoonshineHandle(_checkpoint_pack(path, include_fp32=False)),
)


@legacy_install("moonshine")
def install(
    *,
    dec_quant: str = "auto",
    profile: str = "interactive",
    lpc: Optional[int] = None,
    steps_per_batch: Optional[int] = None,
    cache_dir: Optional[Union[str, pathlib.Path]] = None,
) -> bool | None:
    """Install bare-Metal drop-in acceleration on `MoonshineForConditionalGeneration.from_pretrained`."""
    config = {
        "dec_quant": dec_quant,
        "profile": profile,
        "lpc": lpc,
        "steps_per_batch": steps_per_batch,
        "cache_dir": str(cache_dir) if cache_dir else None,
    }
    return install_moonshine_engine(
        sys.modules[__name__], _dropin, _loader, attach_bare_metal, config
    )


@engine_uninstall("moonshine")
def uninstall() -> None:
    """Restore the original attribute exactly; idempotent."""
    uninstall_moonshine_engine(sys.modules[__name__], Activation, _loader)
