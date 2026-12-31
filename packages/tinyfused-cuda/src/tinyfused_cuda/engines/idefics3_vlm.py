# SPDX-License-Identifier: MIT
"""Zero-PyTorch bare-CUDA Idefics3 document VLM (``ibm-granite/granite-docling-258M``)."""

from __future__ import annotations

import ctypes
import json
import pathlib
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime import _idefics3
from tinyfused_runtime._checkpoint import pack_version
from tinyfused_runtime.engines import idefics3_vlm as _shared
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods
from tinyfused_runtime.engines.idefics3_vlm import (
    ENGINE,
    FAKE_IMAGE_TOKEN,
    GLOBAL_IMAGE_TOKEN,
    IMAGE_TOKEN,
    MAX_IMAGE_SIDE,
    QUANTS,
    Idefics3Tokenizer,
    SampleConfig,
    TileLayout,
    _iptr,
    chat_prompt,
    expand_prompt,
    image_prompt,
    preprocess_image,
    resized_sizes,
)

from tinyfused_cuda import _dropin, load_library, shader_path
from tinyfused_cuda._dropin import (
    ModelPatches,
    cached_pack,
    snapshot_path,
    torch_module,
)
from tinyfused_cuda._native import NativeCalls, native_call
from tinyfused_cuda.tfw import default_cache_dir, validate_tfw

DYLIB_NAME = "libtf_idefics3_vlm_cuda.so"
# kMaxRows and kNoMemory of the native engine, and the new tokens for which a batch starts with room.
_MAX_ROWS, _NO_MEMORY, _FIRST_TOKENS = 64, 1, 1024


def _load_lib(lib_path: pathlib.Path | None = None) -> ctypes.CDLL:
    lib = _shared.resolve_idefics3_lib(
        lib_path,
        dylib_name=DYLIB_NAME,
        env_var="TINYFUSED_CUDA_LIB_DIR",
        backend_label="CUDA",
        pkg_file=__file__,
        load_library=load_library,
    )
    return _shared.bind_idefics3_lib(lib, is_cuda=True)


@attach_methods(
    _shared.CUDA_METHODS, destroy_fn="tf_idefics3_vlm_destroy", context_manager=False
)
class BareCudaIdefics3VLM(NativeCalls):
    """Bare-CUDA Idefics3 engine over a packed ``.tfw`` (see ``packers/idefics3_vlm.py``)."""

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        max_ctx: int = 4096,
        tokenizer_json: str | pathlib.Path | None = None,
        lib_path: str | pathlib.Path | None = None,
    ) -> None:
        self.tfw_path = pathlib.Path(tfw_path)
        self._lib = _load_lib(pathlib.Path(lib_path) if lib_path else None)
        validate_tfw(self.tfw_path)
        meta = json.loads(
            pathlib.Path(str(self.tfw_path) + ".json").read_text(encoding="utf-8")
        )
        self.config: dict[str, Any] = meta["config"]
        self.preprocessor: dict[str, Any] = meta["preprocessor"]
        self.model_id: str = meta["model_id"]
        cuh = [
            str(shader_path("tf_vit_cuda.cuh", "vit")).encode(),
            str(shader_path("tf_idefics3_vlm_cuda.cuh", ENGINE)).encode(),
        ]
        self._handle = self._lib.tf_idefics3_vlm_create(
            *cuh, str(self.tfw_path).encode(), int(max_ctx)
        )
        if not self._handle:
            raise RuntimeError(f"tf_idefics3_vlm_create failed: {self._error()}")
        _shared.init_idefics3_info(self, tokenizer_json)

    from_pretrained = _shared.make_idefics3_from_pretrained(
        "tinyfused_cuda.packers.idefics3_vlm", default_cache_dir
    )

    @native_call
    def encode_images_device(self, pixel_values: Any, *, stream: Any = None) -> None:
        """Encode contiguous CUDA float32 tiles without copying them through host memory."""
        torch = torch_module()
        if (
            not isinstance(pixel_values, torch.Tensor)
            or not pixel_values.is_cuda
            or pixel_values.dtype != torch.float32
            or not pixel_values.is_contiguous()
            or pixel_values.ndim != 4
            or tuple(pixel_values.shape[1:]) != (3, self.tile, self.tile)
        ):
            raise ValueError(
                f"Expected contiguous CUDA float32 [tiles, 3, {self.tile}, {self.tile}]"
            )
        fn = getattr(self._lib, "tf_idefics3_vlm_encode_images_device", None)
        if fn is None:
            raise RuntimeError("The CUDA library does not support device tile input")
        if stream is None:
            stream = torch.cuda.current_stream(pixel_values.device)
        stream_handle = stream if isinstance(stream, int) else stream.cuda_stream
        elapsed = ctypes.c_double()
        rc = fn(
            self._handle,
            pixel_values.data_ptr(),
            pixel_values.numel(),
            pixel_values.shape[0],
            stream_handle,
            ctypes.byref(elapsed),
        )
        self._check(rc, "encode_images_device")
        self.last_ms["vision"] = elapsed.value

    @native_call
    def set_positions(self, rows: Any) -> None:
        """Let patch ``i`` of a tile add row ``rows[i]`` of the position table instead of row ``i``."""
        rows = np.ascontiguousarray(rows, np.int32)
        self._check(
            self._lib.tf_idefics3_vlm_set_positions(
                self._handle, _iptr(rows), rows.size
            ),
            "set_positions",
        )

    @native_call
    def generate_rows(
        self,
        prompts: list[Any],
        pixel_values: list[np.ndarray | None],
        max_new_tokens: list[int],
        eos_ids: tuple[int, ...],
    ) -> list[np.ndarray]:
        """Greedy ids of several prompts, as ``generate_ids`` gives them for each one alone."""
        done: list[np.ndarray] = []
        for start in range(0, len(prompts), _MAX_ROWS):
            part = slice(start, start + _MAX_ROWS)
            rows = prompts[part], pixel_values[part], max_new_tokens[part]
            texts = self._generate_together(*rows, eos_ids) if len(rows[0]) > 1 else None
            if texts is None:
                texts = [
                    self.generate_ids(ids, tiles, max_new_tokens=limit, eos_ids=eos_ids)
                    for ids, tiles, limit in zip(*rows, strict=True)
                ]
            done += texts
        return done

    @native_call
    def _generate_together(
        self,
        prompts: list[Any],
        pixel_values: list[np.ndarray | None],
        max_new_tokens: list[int],
        eos_ids: tuple[int, ...],
    ) -> list[np.ndarray] | None:
        """Return the new ids of each prompt, or None if the memory does not suffice."""
        length = max(
            len(ids) + min(limit, _FIRST_TOKENS) - 1
            for ids, limit in zip(prompts, max_new_tokens, strict=True)
        )
        rc = self._lib.tf_idefics3_vlm_batch_begin(
            self._handle, len(prompts), min(length, self.max_ctx)
        )
        if rc == _NO_MEMORY:
            return None
        self._check(rc, "batch_begin")
        for row, (ids, tiles) in enumerate(zip(prompts, pixel_values, strict=True)):
            if tiles is None:
                self.clear_images()
            else:
                self.encode_images(tiles)
            self.prefill(ids)
            self._check(
                self._lib.tf_idefics3_vlm_batch_row(self._handle, row), "batch_row"
            )
        limits = np.asarray(max_new_tokens, np.int32)
        eos = np.asarray(eos_ids, np.int32)
        out = np.zeros((len(prompts), int(limits.max())), np.int32)
        counts = np.zeros(len(prompts), np.int32)
        ms = ctypes.c_double()
        rc = self._lib.tf_idefics3_vlm_batch_generate(
            self._handle,
            _iptr(limits),
            _iptr(eos),
            eos.size,
            _iptr(out),
            out.shape[1],
            _iptr(counts),
            ctypes.byref(ms),
        )
        if rc == _NO_MEMORY:
            return None
        self._check(rc, "batch_generate")
        self.last_ms["decode"] = ms.value
        return [row[:count].copy() for row, count in zip(out, counts, strict=True)]


_patches = ModelPatches(ENGINE)


def _load_dropin(model: Any, ref: Any, options: dict[str, Any]) -> BareCudaIdefics3VLM:
    from tinyfused_cuda.packers.idefics3_vlm import (
        PACK_VERSION,
        pack_idefics3_vlm_weights,
    )

    source = snapshot_path(ref, model, options)
    packed = cached_pack(
        ENGINE,
        source,
        pack_idefics3_vlm_weights,
        variant=pack_version(source),
        version=PACK_VERSION,
    )
    return BareCudaIdefics3VLM(packed, max_ctx=0)


def _load_with_positions(
    model: Any, ref: Any, options: dict[str, Any]
) -> BareCudaIdefics3VLM:
    """Load the engine with the rows of the position table that this model reads in its own type."""
    engine = _load_dropin(model, ref, options)
    engine.set_positions(_idefics3.position_rows(torch_module(), model))
    return engine


def install() -> bool:
    """Accelerate greedy ``Idefics3ForConditionalGeneration.generate`` (granite-docling)."""
    return _patches.install(
        (
            "transformers",
            "Idefics3ForConditionalGeneration",
            "from_pretrained",
            _patches.loader(_idefics3.setup(_dropin, _load_with_positions)),
        )
    )


def uninstall() -> None:
    """Restore the upstream Idefics3 loader and models."""
    _patches.uninstall()


def main() -> None:
    _shared.run_cli_main(
        BareCudaIdefics3VLM, "Bare-CUDA Idefics3 document parsing (granite-docling)"
    )


if __name__ == "__main__":
    main()
