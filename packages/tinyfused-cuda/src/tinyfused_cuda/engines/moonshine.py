#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Bare-CUDA Moonshine drop-in & zero-PyTorch standalone runner (libtf_moonshine_cuda.so)."""

from __future__ import annotations

import ctypes
import pathlib
import sys
import time
from collections.abc import Mapping, Sequence
from typing import Any, Optional, Tuple, Union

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
    moonshine_probe_core,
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

from tinyfused_cuda import _dropin, load_library, shader_path
from tinyfused_cuda._dropin import (
    Activation,
    accelerator_failed,
    cached_pack,
    cached_snapshot,
    content_digest,
    engine_uninstall,
    legacy_install,
    note_delegation,
)
from tinyfused_cuda._native import NativeCalls, native_call
from tinyfused_cuda.packers.moonshine import PACK_VERSION, pack_moonshine_weights
from tinyfused_cuda.tfw import validate_tfw

_LIB: Optional[ctypes.CDLL] = None
_ACTIVATION = Activation()
_CONFIG: dict[str, Any] = {
    "dec_quant": "auto",  # see MOONSHINE_QUANT
    "steps_per_batch": 1,
    "cache_dir": None,
}

# quant mode -> decoder weight format. auto is lossless fp16; bf12/q8 require explicit opt-in.
MOONSHINE_QUANT = {
    "auto": "fp16",
    "fp16": "fp16",
    "fp16_raw": "fp16",
    "q8": "q8",
    "bf12": "bf12",
}
# decoder weight format -> native quant_mode, also its bit in tf_ms_last_formats()
_FORMAT_CODES = {"bf12": 0, "q8": 1, "fp16": 2}


def decoder_format(quant: Optional[str]) -> str:
    """Resolve ``dec_quant`` (or ``TINYFUSED_QUANT`` when unset/auto) to a decoder weight format."""
    return resolve_weight_quant("moonshine", quant, MOONSHINE_QUANT)


def _last_formats(lib: ctypes.CDLL, handle: Any) -> frozenset[str]:
    return last_formats(lib, handle, _FORMAT_CODES)


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = bind_moonshine_lib(load_library("moonshine"), cuda=True)
    return _LIB


def _resolve_model_dir(model_id_or_path: Union[str, pathlib.Path]) -> pathlib.Path:
    return resolve_model_dir(model_id_or_path, cached_snapshot)


def _checkpoint_pack(model_dir: pathlib.Path) -> pathlib.Path:
    """Return the checkpoint's .tfw, packing it first when no fresh one exists."""
    return checkpoint_pack_moonshine(
        cached_pack, content_digest, pack_moonshine_weights, model_dir,
        include_fp32=False, cache_dir=_CONFIG["cache_dir"], pack_version=PACK_VERSION,
    )


@attach_methods(
    {},
    destroy_fn="tf_ms_destroy",
    handle_attr="handle",
    lib_attr="lib",
    context_manager=False,
)
class BareCudaMoonshineHandle(NativeCalls):
    """Thin ctypes wrapper around libtf_moonshine_cuda.so (ZERO PyTorch/Transformers)."""

    _handle_attr = "handle"

    def __init__(self, tfw_path: Union[str, pathlib.Path]) -> None:
        self.lib = _get_lib()
        self.tfw_path = pathlib.Path(tfw_path)
        t0 = time.perf_counter()
        validate_tfw(self.tfw_path)
        self.handle = self.lib.tf_ms_create(
            str(shader_path("tf_moonshine_cuda.cuh", "moonshine")).encode(),
            str(self.tfw_path).encode(),
        )
        finish_moonshine_init(self, (time.perf_counter() - t0) * 1000.0)

    @native_call
    def bf12_stats(self) -> dict[str, int]:
        esc, hi8, lo4 = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
        nm = int(
            self.lib.tf_ms_get_bf12_stats(
                self.handle, ctypes.byref(esc), ctypes.byref(hi8), ctypes.byref(lo4)
            )
        )
        return {"n_mats": nm, "total_escapes": esc.value, "hi8_kb": hi8.value, "lo4_kb": lo4.value}

    @native_call
    def cubin_path(self) -> str:
        buf = ctypes.create_string_buffer(512)
        self.lib.tf_ms_get_cubin_path(self.handle, buf, 512)
        return buf.value.decode()

    def _quant_code(self, quant: str) -> int:
        return _FORMAT_CODES[decoder_format(quant)]

    @native_call
    def transcribe_ids(
        self,
        audio_f32: np.ndarray,
        quant: str = "auto",
        max_new_tokens: int = 0,
        steps_per_batch: int = 1,
        measure_split: bool = False,
    ) -> Tuple[list[int], dict[str, float]]:
        return moonshine_transcribe_ids_core(
            self,
            audio_f32,
            self._quant_code(quant),
            _FORMAT_CODES,
            (steps_per_batch,),
            max_new_tokens=max_new_tokens,
            measure_split=measure_split,
        )

    @native_call
    def transcribe_batch_ids(
        self,
        audio: Any,
        max_new_tokens: int = 0,
        stream: Optional[int] = None,
        measure_split: bool = False,
        own: Optional[Sequence[int]] = None,
    ) -> Tuple[list[list[int]], dict[str, float]]:
        """Greedy decoding of up to 32 clips together, with the FP16 weights."""
        return moonshine_transcribe_clips_core(
            self,
            audio,
            _FORMAT_CODES,
            max_new_tokens=max_new_tokens,
            measure_split=measure_split,
            own=own,
            stream=stream,
            cuda_abi=True,
        )

    def transcribe_clips(
        self, audio: Any, max_new_tokens: int, own: Optional[Sequence[int]] = None
    ) -> list[list[int]]:
        """Decode a [clips, samples] tensor of any device, without a detour if it is on the card."""
        import torch  # type: ignore[import-not-found]

        audio = audio.detach().to(torch.float32).contiguous()
        stream = None
        if audio.device.type == "cuda" and audio.device.index == 0:
            stream = torch.cuda.current_stream(audio.device).cuda_stream
        else:
            audio = audio.cpu().numpy()
        return self.transcribe_batch_ids(audio, max_new_tokens, stream, own=own)[0]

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
    ) -> Tuple[list[int], dict[str, float]]:
        """Beam search as Transformers runs it: the best hypothesis, EOS included."""
        return moonshine_transcribe_beam_core(
            self,
            audio_f32,
            self._quant_code(quant),
            _FORMAT_CODES,
            num_beams=num_beams,
            max_new_tokens=max_new_tokens,
            length_penalty=length_penalty,
            early_stopping=early_stopping,
            measure_split=measure_split,
        )

    @native_call
    def probe(
        self,
        audio_f32: np.ndarray,
        quant: str = "bf12",
        max_new_tokens: int = 0,
    ) -> Tuple[list[int], np.ndarray, np.ndarray]:
        return moonshine_probe_core(self, audio_f32, self._quant_code(quant), max_new_tokens)


class BareCudaMoonshine:
    """Zero-PyTorch, Zero-Transformers standalone Bare-CUDA Moonshine engine."""

    def __init__(
        self,
        model_dir: Union[str, pathlib.Path],
        tfw_path: Union[str, pathlib.Path],
        dec_quant: str = "auto",
        steps_per_batch: int = 1,
    ) -> None:
        from tokenizers import Tokenizer  # type: ignore[import-not-found]

        t0 = time.perf_counter()
        self.model_dir = pathlib.Path(model_dir)
        self.tfw_path = pathlib.Path(tfw_path)
        self.tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        self.bm = BareCudaMoonshineHandle(self.tfw_path)
        self.dec_quant = dec_quant
        self.steps_per_batch = steps_per_batch
        self.load_ms = (time.perf_counter() - t0) * 1000.0

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_path: Union[str, pathlib.Path],
        *,
        tfw_path: Optional[Union[str, pathlib.Path]] = None,
        dec_quant: str = "auto",
        steps_per_batch: int = 1,
    ) -> "BareCudaMoonshine":
        mdir = _resolve_model_dir(model_id_or_path)
        tp = resolve_moonshine_tfw(
            mdir, tfw_path, _checkpoint_pack, pack_moonshine_weights, include_fp32=False
        )
        return cls(mdir, tp, dec_quant=dec_quant, steps_per_batch=steps_per_batch)

    def transcribe_audio(self, pcm_16k: np.ndarray, max_new_tokens: int = 0) -> str:
        ids, _ = self.bm.transcribe_ids(
            pcm_16k,
            quant=self.dec_quant,
            max_new_tokens=max_new_tokens,
            steps_per_batch=self.steps_per_batch,
        )
        return str(self.tokenizer.decode(ids, skip_special_tokens=True))

    def close(self) -> None:
        self.bm.close()


def attach_bare_cuda(
    model: Any,
    model_dir: Union[str, pathlib.Path],
    *,
    tfw_path: Optional[Union[str, pathlib.Path]] = None,
    dec_quant: Optional[str] = None,
    steps_per_batch: Optional[int] = None,
    _activation: Activation | None = None,
    _load_options: Mapping[str, Any] | None = None,
) -> Any:
    """Attach Bare-CUDA acceleration to a HF `MoonshineForConditionalGeneration` instance."""
    dq = decoder_format(dec_quant if dec_quant is not None else _CONFIG["dec_quant"])
    spb = steps_per_batch if steps_per_batch is not None else int(_CONFIG["steps_per_batch"])
    torch, bm, attached, meta, orig_generate = prepare_moonshine_attach(
        _dropin, model, model_dir, handle_attr="_tf_bc", handle_cls=BareCudaMoonshineHandle,
        attached_cls=Attached,
        tfw_resolver=lambda d: resolve_moonshine_tfw(
            d, tfw_path, _checkpoint_pack, pack_moonshine_weights, include_fp32=False
        ),
        dec_quant=dq, extra_meta={"steps_per_batch": spb}, load_options=_load_options,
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
                    lambda h, m, s, w: moonshine_one_clip(h, m, s, w, pass_lpc=False),
                    input_values, search, pad, own, together,
                )
            except Exception as exc:
                accelerator_failed(meta, exc, "moonshine generate")
        note_delegation(meta, reason if live else "inactive", warn=live, engine="moonshine")
        return orig_generate(inputs, *args, **kwargs) if inputs is not None else orig_generate(*args, **kwargs)

    return finalize_moonshine_attach(_dropin, model, meta, orig_generate, _accelerated_generate)


_loader = Loader(_dropin, lambda path: BareCudaMoonshineHandle(_checkpoint_pack(path)))


@legacy_install("moonshine")
def install(
    *,
    dec_quant: str = "auto",
    steps_per_batch: int = 1,
    cache_dir: Optional[Union[str, pathlib.Path]] = None,
) -> bool | None:
    config = {
        "dec_quant": dec_quant,
        "steps_per_batch": steps_per_batch,
        "cache_dir": str(cache_dir) if cache_dir else None,
    }
    return install_moonshine_engine(
        sys.modules[__name__], _dropin, _loader, attach_bare_cuda, config
    )


@engine_uninstall("moonshine")
def uninstall() -> None:
    """Restore the original attribute exactly; idempotent."""
    uninstall_moonshine_engine(sys.modules[__name__], Activation, _loader)
