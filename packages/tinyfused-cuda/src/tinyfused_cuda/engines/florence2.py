# SPDX-License-Identifier: MIT
"""Zero-PyTorch / Zero-Transformers Bare-CUDA Florence-2 Python drop-in wrapper."""

from __future__ import annotations

import sys
from functools import partial, wraps
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime import _florence2
from tinyfused_runtime._checkpoint import pack_version
from tinyfused_runtime._env import resolve_weight_quant
from tinyfused_runtime._florence2 import is_florence2 as _is_florence2
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods
from tinyfused_runtime.engines.florence2 import (
    install_florence2,
    EARLY_STOPPING,
    EXTRA_SPECIAL_TOKENS,
    FLORENCE2_COMMON_METHODS,
    FLORENCE2_QUANT,
    NATIVE_TOKENS,
    PHRASE_GROUNDING_BLACKLIST,
    TASK_PROMPTS_WITH_INPUT,
    TASK_PROMPTS_WITHOUT_INPUTS,
    TASKS_POST_PROCESS_TYPE,
    Florence2Tokenizer,
    bind_florence2_abi,
    check_request as _check_request,
    decode_ids_core,
    find_default_tokenizer_json as _find_default_tokenizer_json,
    finish_florence2_init,
    florence2_encode_image_cuda,
    florence2_run_task_cuda,
    load_florence2_dropin,
    post_process_generation,
    validate_florence2_row,
    validate_search as _validate_search,
)

from tinyfused_cuda import load_library
from tinyfused_cuda._native import NativeCalls, native_call
from tinyfused_cuda.tfw import validate_tfw

from .. import _dropin, _photo
from .._dropin import ModelPatches, cached_pack, snapshot_path

STEPS_OF_ROWS = 4  # steps of several texts between two looks at which of them have ended


@attach_methods(
    {
        **FLORENCE2_COMMON_METHODS,
        "encode_image": florence2_encode_image_cuda,
        "run_task": florence2_run_task_cuda,
    },
    destroy_fn="tf_fl_destroy",
    handle_attr="_h",
    context_manager=False,
)
class BareCudaFlorence2(NativeCalls):
    """Standalone Bare-CUDA Florence-2 engine (zero PyTorch / transformers)."""

    _handle_attr = "_h"
    reports_decoder_end = True  # generate_ids() returns None instead of a cut text
    reads_device_pixels = False  # whether generate_ids() takes the image as a CUDA tensor too
    early_stopping_values = tuple(EARLY_STOPPING)
    _decodes_together = False  # whether the library has a decoder for several texts

    def __init__(
        self,
        tfw_path: Union[str, Path],
        tokenizer_json: Optional[Union[str, Path]] = None,
        lib_path: Optional[Union[str, Path]] = None,
        quant: Optional[str] = None,
        use_cuda_graph: bool = True,
        steps_per_batch: int = 8,
    ):
        self.tfw_path = Path(tfw_path)
        self.quant = resolve_weight_quant("florence2", quant, FLORENCE2_QUANT)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.steps_per_batch = int(steps_per_batch)
        self.tokenizer = Florence2Tokenizer(
            tokenizer_json or _find_default_tokenizer_json()
        )
        self._lib = load_library(
            "florence2", Path(lib_path) if lib_path is not None else None
        )
        self._bind_abi()

        validate_tfw(self.tfw_path)
        self._h = self._lib.tf_fl_create(None, None, str(self.tfw_path).encode())
        finish_florence2_init(self)

    def _bind_abi(self) -> None:
        bind_florence2_abi(self, create_arity=3, bind_cuda_extras=True)

    @native_call
    def _encode_pixels(self, pixels: Any) -> None:
        """Encode the normalized ``[3, 768, 768]`` image, a CUDA tensor in FP16 or FP32 or an FP32 array."""
        self._cached_img_key = None
        self._cached_img_size = None
        mode = int(self.use_cuda_graph)
        if isinstance(pixels, np.ndarray):
            status = self._lib.tf_fl_encode_image(
                self._h, None, 0, 0, pixels.ctypes.data, mode, None, None
            )
        else:
            cuda = _dropin.torch_module().cuda
            stream = cuda.current_stream(pixels.device).cuda_stream
            status = self._lib.tf_fl_encode_image_device(
                self._h,
                pixels.data_ptr(),
                pixels.numel(),
                int(pixels.element_size() == 2),
                stream,
                mode,
                None,
            )
        if status < 0:
            raise RuntimeError(self._lib.tf_fl_last_error().decode())

    @native_call
    def _encode_row(self, prompt_ids: np.ndarray, pixel_values: Any) -> None:
        """Encode an image and its prompt, whose keys and values then wait for a decoder."""
        on_card = getattr(pixel_values, "is_cuda", False)
        pixels = (
            pixel_values
            if on_card
            else np.ascontiguousarray(pixel_values, dtype=np.float32)
        )
        prompt = validate_florence2_row(prompt_ids, pixels)
        self._encode_pixels(pixels)
        status = self._lib.tf_fl_encode_prompt(
            self._h,
            prompt.ctypes.data,
            prompt.size,
            int(self.use_cuda_graph),
            int(self.quant == "q8"),
            None,
            None,
        )
        if status < 0:
            raise RuntimeError(self._lib.tf_fl_last_error().decode())

    @native_call
    def generate_ids(
        self,
        prompt_ids: np.ndarray,
        pixel_values: Any,
        *,
        max_new_tokens: int,
        num_beams: int,
        no_repeat_ngram_size: int,
        length_penalty: float,
        forced_bos: int | None,
        forced_eos: bool,
        early_stopping: bool | str = True,
    ) -> np.ndarray | None:
        """Generate from the exact normalized image and token IDs of a processor."""
        _check_request(
            max_new_tokens,
            num_beams,
            no_repeat_ngram_size,
            length_penalty,
            early_stopping,
        )
        self._encode_row(prompt_ids, pixel_values)
        return decode_ids_core(
            self,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            no_repeat_ngram_size=no_repeat_ngram_size,
            length_penalty=length_penalty,
            forced_bos=forced_bos,
            forced_eos=forced_eos,
            early_stopping=early_stopping,
            steps=self.steps_per_batch,
        )

    @native_call
    def _generate_together(
        self,
        rows: list[tuple[np.ndarray, Any]],
        *,
        max_new_tokens: int,
        num_beams: int,
        no_repeat_ngram_size: int,
        length_penalty: float,
        forced_bos: int | None,
        forced_eos: bool,
        early_stopping: bool | str,
    ) -> list[np.ndarray] | None:
        """Decode all rows at once. The buffers have room for them."""
        for row, (prompt_ids, pixel_values) in enumerate(rows):
            self._encode_row(prompt_ids, pixel_values)
            if self._lib.tf_fl_rows_put(self._h, row) < 0:
                raise RuntimeError(self._lib.tf_fl_last_error().decode())
        beyond = max_new_tokens > NATIVE_TOKENS
        tokens = np.zeros((len(rows), self._out_buf.size), dtype=np.int32)
        lengths = np.zeros(len(rows), dtype=np.int32)
        status = self._lib.tf_fl_rows_decode(
            self._h,
            len(rows),
            int(self._dec_prompt[0]),
            num_beams,
            length_penalty,
            min(max_new_tokens, NATIVE_TOKENS),
            2,
            no_repeat_ngram_size,
            -1 if forced_bos is None else forced_bos,
            STEPS_OF_ROWS,
            tokens.ctypes.data,
            tokens.shape[1],
            lengths.ctypes.data,
            None,
            int(forced_eos and not beyond),
            EARLY_STOPPING[early_stopping],
        )
        if status < 0:
            raise RuntimeError(self._lib.tf_fl_last_error().decode())
        if beyond and self._lib.tf_fl_reached_limit(self._h):
            return None
        return [text[:n].copy() for text, n in zip(tokens, lengths, strict=True)]

    @native_call
    def generate_rows(
        self, rows: list[tuple[np.ndarray, Any]], **search: Any
    ) -> list[np.ndarray] | None:
        """Generate the text of every prompt and image, with the arguments of ``generate_ids``."""
        search = {"early_stopping": True, **search}
        beams = search["num_beams"]
        _check_request(
            search["max_new_tokens"],
            beams,
            search["no_repeat_ngram_size"],
            search["length_penalty"],
            search["early_stopping"],
        )
        most = min(16, 24 // beams)
        texts: list[Any] = []
        for at in range(0, len(rows), most):
            part = rows[at : at + most]
            if (
                len(part) > 1
                and self._decodes_together
                and self.quant != "q8"
                and self._lib.tf_fl_rows_reserve(self._h, len(part), beams) == 0
            ):
                found = self._generate_together(part, **search)
            else:
                found = [self.generate_ids(*row, **search) for row in part]
            if found is None or any(text is None for text in found):
                return None
            texts.extend(found)
        return texts


__all__ = [
    "BareCudaFlorence2",
    "EXTRA_SPECIAL_TOKENS",
    "Florence2Tokenizer",
    "TASKS_POST_PROCESS_TYPE",
    "TASK_PROMPTS_WITHOUT_INPUTS",
    "TASK_PROMPTS_WITH_INPUT",
    "post_process_generation",
]

_patches = ModelPatches("florence2")
_processors: dict[type, tuple[Any, Any]] = {}  # their __call__ before and now


def _keep_pixels(kind: type) -> None:
    """Let the result of the model's processor keep the images on the card."""
    original = vars(kind).get("__call__")
    if kind.__name__ != "Florence2Processor" or kind in _processors or not original:
        return
    _processors[kind] = original, _photo.processor_call(original)
    kind.__call__ = _processors[kind][1]  # type: ignore[method-assign]


def _processor_init(original: Any) -> Any:
    @wraps(original)
    def run(self: Any, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        _keep_pixels(type(self))

    return run


def _load_dropin(
    model: Any, ref: Any, options: dict[str, Any], quant: str | None = None
) -> BareCudaFlorence2:
    from ..packers import florence2 as packer_mod

    return load_florence2_dropin(
        BareCudaFlorence2, packer_mod, snapshot_path, cached_pack, pack_version, model, ref, options, quant
    )


def _florence_setup(
    model: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    record: dict[str, Any],
    quant: str | None = None,
) -> Any:
    parts = _florence2.setup(
        _dropin, _load_dropin, model, ref, args, options, record, quant
    )
    _photo.attach_other("florence2")(model, record)
    loaded = sys.modules.get("transformers.processing_utils")
    for kind in loaded.ProcessorMixin.__subclasses__() if loaded else ():
        _keep_pixels(kind)
    return parts


def install(*, quant: str | None = None) -> bool:
    """Accelerate Florence-2 generation through the available model loaders."""
    return install_florence2(
        _patches,
        _florence_setup,
        _is_florence2,
        extra_targets=(
            *_photo.targets("CLIP"),
            ("transformers", "ProcessorMixin", "__init__", _processor_init),
        ),
        quant=quant,
    )


def uninstall() -> None:
    """Restore the upstream Florence-2 loader and models."""
    _patches.uninstall()
    _photo.detach("florence2")
    while _processors:
        kind, (original, ours) = _processors.popitem()
        if vars(kind).get("__call__") is ours:
            kind.__call__ = original  # type: ignore[method-assign]
