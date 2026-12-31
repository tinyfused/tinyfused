#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-PyTorch / Zero-Transformers bare-Metal Florence-2 Python drop-in wrapper."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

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
    florence2_encode_image_metal,
    florence2_run_task_metal,
    load_florence2_dropin,
    post_process_generation,
    validate_florence2_row,
    validate_search as _validate_search,
)

from tinyfused_metal import load_library, shader_path
from tinyfused_metal._native import NativeCalls, native_call
from tinyfused_metal._suite import bf12_stats
from tinyfused_metal.tfw import validate_tfw

from .. import _dropin
from .._dropin import ModelPatches, cached_pack, snapshot_path


@attach_methods(
    {
        **FLORENCE2_COMMON_METHODS,
        "encode_image": florence2_encode_image_metal,
        "run_task": florence2_run_task_metal,
    },
    destroy_fn="tf_fl_destroy",
    handle_attr="_h",
    context_manager=False,
)
class BareMetalFlorence2(NativeCalls):
    """Standalone bare-Metal Apple Silicon Florence-2 engine (zero PyTorch/transformers)."""

    _handle_attr = "_h"
    reports_decoder_end = True  # generate_ids() returns None instead of a cut text
    early_stopping_values = tuple(EARLY_STOPPING)

    def __init__(
        self,
        tfw_path: Union[str, Path],
        tokenizer_json: Optional[Union[str, Path]] = None,
        kit_dir: Optional[Union[str, Path]] = None,
        quant: Optional[str] = None,
        profile: str = "throughput",
    ):
        self.tfw_path = Path(tfw_path)
        self.quant = resolve_weight_quant("florence2", quant, FLORENCE2_QUANT)
        self.profile = profile
        self.tokenizer = Florence2Tokenizer(
            tokenizer_json or _find_default_tokenizer_json()
        )
        if kit_dir is not None:
            self.kit_dir = Path(kit_dir)
            self._lib = load_library(
                "florence2", lib_path=self.kit_dir / "libtf_florence2_metal.dylib"
            )
            common_msl = self.kit_dir / "tf_metal_common.metal"
            fl_msl = self.kit_dir / "tf_florence2.metal"
            dec_msl = self.kit_dir / "tf_transformer_dec.metal"
        else:
            self.kit_dir = Path(__file__).resolve().parent
            self._lib = load_library("florence2")
            common_msl = shader_path("tf_metal_common.metal", "florence2")
            fl_msl = shader_path("tf_florence2.metal", "florence2")
            dec_msl = shader_path("tf_transformer_dec.metal", "florence2")
        self._bind_abi()

        validate_tfw(self.tfw_path)
        self._h = self._lib.tf_fl_create(
            str(common_msl).encode(),
            str(fl_msl).encode(),
            str(dec_msl).encode(),
            str(self.tfw_path).encode(),
        )
        finish_florence2_init(self)

    def _bind_abi(self) -> None:
        bind_florence2_abi(self, create_arity=4, bind_cuda_extras=False)

    def _profile_params(self, profile: Optional[str] = None) -> Tuple[int, int]:
        p = profile or self.profile
        if p == "interactive":
            return (-2, 2)
        if p == "balanced":
            return (1, 4)
        return (0, 16)

    @native_call
    def bf12_stats(self) -> Dict[str, int]:
        """Matrices that ``fp16`` decodes from 12 bits without losing a bit; the others stay FP16."""
        return bf12_stats(self._lib.tf_fl_bf12_stats, self._h)

    @native_call
    def generate_ids(
        self,
        prompt_ids: np.ndarray,
        pixel_values: np.ndarray,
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
        _validate_search(no_repeat_ngram_size, length_penalty)
        pixels = np.ascontiguousarray(pixel_values, dtype=np.float32)
        prompt = validate_florence2_row(prompt_ids, pixels)
        _check_request(
            max_new_tokens,
            num_beams,
            no_repeat_ngram_size,
            length_penalty,
            early_stopping,
        )
        mode, steps = self._profile_params()
        q8 = 1 if self.quant == "q8" else 0
        self._cached_img_key = None
        self._cached_img_size = None
        if (
            self._lib.tf_fl_encode_image(
                self._h, None, 0, 0, pixels.ctypes.data, mode, None, None
            )
            < 0
        ):
            raise RuntimeError(self._lib.tf_fl_last_error().decode())
        if (
            self._lib.tf_fl_encode_prompt(
                self._h, prompt.ctypes.data, prompt.size, mode, q8, None, None
            )
            < 0
        ):
            raise RuntimeError(self._lib.tf_fl_last_error().decode())
        return decode_ids_core(
            self,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            no_repeat_ngram_size=no_repeat_ngram_size,
            length_penalty=length_penalty,
            forced_bos=forced_bos,
            forced_eos=forced_eos,
            early_stopping=early_stopping,
            steps=steps,
        )


_patches = ModelPatches("florence2")


def _load_dropin(
    model: Any, ref: Any, options: dict[str, Any], quant: str | None = None
) -> BareMetalFlorence2:
    from ..packers import florence2 as packer_mod

    return load_florence2_dropin(
        BareMetalFlorence2, packer_mod, snapshot_path, cached_pack, pack_version, model, ref, options, quant
    )


def _florence_setup(
    model: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    record: dict[str, Any],
    quant: str | None = None,
) -> Any:
    return _florence2.setup(
        _dropin, _load_dropin, model, ref, args, options, record, quant
    )


def install(*, quant: str | None = None) -> bool:
    """Accelerate Florence-2 generation through the available model loaders."""
    return install_florence2(_patches, _florence_setup, _is_florence2, quant=quant)


def uninstall() -> None:
    """Restore the upstream Florence-2 loader and models."""
    _patches.uninstall()


if __name__ == "__main__":
    import argparse
    import json
    import sys
    import time

    ap = argparse.ArgumentParser(description="Zero-PyTorch bare-Metal Florence-2 CLI")
    ap.add_argument("--tfw", required=True, help="Path to florence2_base_ft.tfw")
    ap.add_argument("--image", required=True, help="Path to input image")
    ap.add_argument(
        "--task",
        default="<CAPTION>",
        help="Florence-2 task prompt (e.g. <CAPTION>, <OD>, <OCR>)",
    )
    ap.add_argument("--quant", default=None, choices=sorted(FLORENCE2_QUANT))
    ap.add_argument("--beams", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument(
        "--profile",
        default="throughput",
        choices=["throughput", "balanced", "interactive"],
    )
    ap.add_argument("--tokenizer", default=None)
    args = ap.parse_args()

    t_start = time.perf_counter()
    eng = BareMetalFlorence2(
        args.tfw, tokenizer_json=args.tokenizer, quant=args.quant, profile=args.profile
    )
    t_init = (time.perf_counter() - t_start) * 1000.0
    parsed, info = eng.run_task(
        args.task,
        image=args.image,
        num_beams=args.beams,
        max_new_tokens=args.max_tokens,
        return_timings=True,
    )
    if not ("torch" not in sys.modules and "transformers" not in sys.modules):
        raise RuntimeError(
            "check failed: 'torch' not in sys.modules and 'transformers' not in sys.modules"
        )
    print(
        json.dumps(
            {
                "init_ms": round(t_init, 2),
                "timings": {
                    k: (round(v, 2) if isinstance(v, float) else v)
                    for k, v in info.items()
                    if k != "token_ids"
                },
                "result": parsed,
            },
            indent=2,
        )
    )
    eng.close()
