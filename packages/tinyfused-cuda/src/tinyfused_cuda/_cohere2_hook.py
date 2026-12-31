# SPDX-License-Identifier: MIT
"""transformers Cohere ASR v2 drop-in shared by the Metal and CUDA cohere2 engines.

This file is byte-identical in ``tinyfused_metal`` and ``tinyfused_cuda``. Each
backend package keeps its own isolated patch and activation state here while
delegating shared logic to :mod:`tinyfused_runtime._cohere2_hook_shared`.
"""

from __future__ import annotations

import pathlib
import sys
from collections.abc import Callable
from typing import Any

from tinyfused_runtime import _cohere2
from tinyfused_runtime import _cohere2_hook_shared as _shared
from tinyfused_runtime._cohere2 import config_is_compatible as _config_is_compatible
from tinyfused_runtime._cohere2 import decode_batch as _decode_batch
from tinyfused_runtime._cohere2_hook_shared import (
    LazyCohereAsrV2 as _LazyCohereAsrV2,
    checkpoint_dir as _checkpoint_dir,
    stock_placement as _stock_placement,
)

from . import _dropin
from ._dropin import (
    Activation,
    AttrPatch,
    _eligible,
    accelerator_failed,
    commit_install,
    count_accelerated,
    generation_options_supported,
    generation_setting,
    generation_settings_supported,
    note_delegation,
    ordinary_attribute,
    prepare_attr_patch,
    snapshot_path,
    warn_load_fallback,
)

_MOD = sys.modules[__name__]
_AUTO = _dropin.ModelPatches("cohere2")
_PATCH: AttrPatch | None = None
_ACTIVATION = Activation()


def _generation_supported(
    model_config: Any, config: Any, options: dict[str, Any]
) -> bool:
    return _shared.generation_supported(_MOD, model_config, config, options)


def _resolve_model_dir(hf_id_or_path: Any, options: dict[str, Any]) -> pathlib.Path:
    return _shared.resolve_model_dir(_MOD, hf_id_or_path, options)


def _open_checkpoint(
    open_handle: Callable[[pathlib.Path], Any],
    hf_id: Any,
    options: dict[str, Any],
) -> tuple[Any, pathlib.Path | None, str | None]:
    return _shared.open_checkpoint(_MOD, open_handle, hf_id, options)


def _load(
    model_class: Any,
    open_handle: Callable[[pathlib.Path], Any],
    status: dict[str, Any],
    lazy_torch: bool,
    call: tuple[Any, Any, tuple[Any, ...], dict[str, Any]],
) -> Any:
    return _shared.load(_MOD, model_class, open_handle, status, lazy_torch, call)


def _publish(patch: AttrPatch, activation: Activation) -> bool | None:
    return _shared.publish(_MOD, patch, activation)


def install(
    open_handle: Callable[[pathlib.Path], Any],
    *,
    record: dict[str, Any],
    lazy_torch: bool,
) -> bool | None:
    return _shared.install(_MOD, open_handle, record=record, lazy_torch=lazy_torch)


def uninstall() -> None:
    _shared.uninstall(_MOD)
