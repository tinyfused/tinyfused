# SPDX-License-Identifier: MIT
"""Zero-PyTorch bare-Metal Idefics3 document VLM (``ibm-granite/granite-docling-258M``)."""

from __future__ import annotations

import ctypes
import json
import pathlib
from typing import Any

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
    chat_prompt,
    expand_prompt,
    image_prompt,
    preprocess_image,
    resized_sizes,
)

from tinyfused_metal import _dropin, load_library, shader_path
from tinyfused_metal._dropin import ModelPatches, cached_pack, snapshot_path
from tinyfused_metal._native import NativeCalls
from tinyfused_metal.tfw import default_cache_dir, validate_tfw

DYLIB_NAME = "libtf_idefics3_vlm_metal.dylib"


def _load_lib(lib_path: pathlib.Path | None = None) -> ctypes.CDLL:
    lib = _shared.resolve_idefics3_lib(
        lib_path,
        dylib_name=DYLIB_NAME,
        env_var="TINYFUSED_METAL_LIB_DIR",
        backend_label="Metal",
        pkg_file=__file__,
        load_library=load_library,
    )
    return _shared.bind_idefics3_lib(lib, is_cuda=False)


@attach_methods(
    _shared.METAL_METHODS, destroy_fn="tf_idefics3_vlm_destroy", context_manager=False
)
class BareMetalIdefics3VLM(NativeCalls):
    """Bare-Metal Idefics3 engine over a packed ``.tfw`` (see ``packers/idefics3_vlm.py``)."""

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
        msl = [
            str(shader_path("tf_metal_common.metal", ENGINE)).encode(),
            str(shader_path("tf_vit.metal", "vit")).encode(),
            str(shader_path("tf_idefics3_vlm.metal", ENGINE)).encode(),
        ]
        self._handle = self._lib.tf_idefics3_vlm_create(
            *msl, str(self.tfw_path).encode(), int(max_ctx)
        )
        if not self._handle:
            raise RuntimeError(f"tf_idefics3_vlm_create failed: {self._error()}")
        _shared.init_idefics3_info(self, tokenizer_json)

    from_pretrained = _shared.make_idefics3_from_pretrained(
        "tinyfused_metal.packers.idefics3_vlm", default_cache_dir
    )


_patches = ModelPatches(ENGINE)


def _load_dropin(model: Any, ref: Any, options: dict[str, Any]) -> BareMetalIdefics3VLM:
    from tinyfused_metal.packers.idefics3_vlm import (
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
    return BareMetalIdefics3VLM(packed, max_ctx=0)


def install() -> bool:
    """Accelerate greedy ``Idefics3ForConditionalGeneration.generate`` (granite-docling)."""
    return _patches.install(
        (
            "transformers",
            "Idefics3ForConditionalGeneration",
            "from_pretrained",
            _patches.loader(_idefics3.setup(_dropin, _load_dropin)),
        )
    )


def uninstall() -> None:
    """Restore the upstream Idefics3 loader and models."""
    _patches.uninstall()


def main() -> None:
    _shared.run_cli_main(
        BareMetalIdefics3VLM, "Bare-Metal Idefics3 document parsing (granite-docling)"
    )


if __name__ == "__main__":
    main()
