# SPDX-License-Identifier: MIT
"""Replace the whole-utterance codec decode of Zyphra's MLX package.

The text frontend, language model, sampler and streaming decoder stay with it.
"""

from __future__ import annotations

import gc
import sys
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime._native_hooks import ZONOS3_MODULE

from .. import _dropin
from ..packers.zonos3 import PACK_VERSION, pack_zonos3_codec
from ._mlx_state import pin_weights, same_tree
from ._mps_chip import refusal
from ._sdk_source import defined_in, methods_defined_in, pinned

CHECKPOINT = "834e5b70b88294afc3c702a478487e0664dcc6b574c16fc6167d72444aabeafd"
_READER = "zonos3_mlx.gguf_io"
SOURCES = {
    ZONOS3_MODULE: "b87ac7b1b1c5128bac18c9914b2ce90fe6bd634981ab7ef153c91f2cbb0786de",
    _READER: "571e0e8857f5bba8833aa646ef5d00201060ee21e7c57596e369771047164401",
}
_FUNCTIONS = (
    "_gelu",
    "_layer_norm",
    "causal_depthwise",
    "convnext_block",
    "patch_up",
    "windowed_attention",
    "moss_layer",
    "sinc_resample",
    "CodecDecoder.__init__",
    "CodecDecoder._trunk",
    "CodecDecoder._residual",
    "CodecDecoder._istft",
    "CodecDecoder._mix",
    "Params.__init__",
    "Params.lin",
)
_EXPECTED = "expected the unmodified keep2 decoder and 1 to 1024 frames"
# The attachment and its record, and copies that only the streaming decoder reads.
_UNUSED = {
    "_tinyfused_zonos3",
    "tinyfused",
    "host_windows",
    "host_mixer",
    "host_rs_kernel",
}


def _compiled_from(module: Any, compiled: Any, name: str) -> bool:
    """Whether MLX compiled ``module``'s own function ``name`` into ``compiled``.

    MLX has no public way back to the function, but reports it to the garbage
    collector. If that ever changes, the call stays with the original.
    """
    return any(defined_in(module, fn, name) for fn in gc.get_referents(compiled))


def _unmodified(sdk: Any, decode: Any) -> bool:
    """Whether the original decode would run exactly the pinned network."""
    reader = sys.modules[_READER]
    return (
        pinned(SOURCES)
        and defined_in(sdk, decode, "CodecDecoder.decode")
        and defined_in(reader, sdk.matmul, "matmul")
        and _compiled_from(reader, reader._dense_matmul, "_dense_matmul")
        and methods_defined_in(sdk, _FUNCTIONS)
    )


def _state(decoder: Any) -> dict[str, Any]:
    """Every value a whole decode reads, in containers the caller cannot edit."""
    fields = {
        name: list(value) if isinstance(value, list) else value
        for name, value in vars(decoder).items()
        if name not in _UNUSED
    }
    params = vars(fields.pop("P"))
    return {
        **fields,
        "matrices": {name: dict(vars(w)) for name, w in params["w"].items()},
        "tensors": dict(params["t"]),
        "overrides": sorted(params.keys() - {"w", "t", "host"}),
    }


def _leaves(state: Any) -> dict[str, Any]:
    from mlx.utils import tree_flatten

    return dict(tree_flatten(state))


def _equal(left: Any, right: Any) -> bool:
    import mlx.core as mx

    if isinstance(left, mx.array) and isinstance(right, mx.array):
        return left.dtype == right.dtype and bool(mx.array_equal(left, right))
    return type(left) is type(right) and bool(left == right)


def _as_loaded(decoder: Any) -> bool:
    """Compare a decoder in use with a fresh one from the same file."""
    fresh = _leaves(_state(type(decoder)(decoder.path)))
    used = _leaves(_state(decoder))
    return fresh.keys() == used.keys() and all(
        _equal(value, used[name]) for name, value in fresh.items()
    )


class _Attached:
    """A native decoder and the state of the original it was built from."""

    def __init__(self, decoder: Any, engine: Any) -> None:
        import mlx.core as mx

        self.engine = engine
        self.state = _state(decoder)
        self.pinned = pin_weights(
            [v for v in _leaves(self.state).values() if isinstance(v, mx.array)]
        )

    def matches(self, decoder: Any) -> bool:
        return same_tree(self.state, _state(decoder)) and self.pinned()


def _attach(decoder: Any, load: Callable[[Path], Any]) -> _Attached | str:
    """Load the native decoder, or say why not, so that no later call tries again."""
    try:
        source = Path(decoder.path)
        if _dropin.content_digest(source) != CHECKPOINT or not _as_loaded(decoder):
            return _EXPECTED
        packed = _dropin.cached_pack(
            "zonos3", source, pack_zonos3_codec, "decoder", version=PACK_VERSION
        )
        return _Attached(decoder, load(packed))
    except Exception as exc:
        return f"native decoder not loaded: {type(exc).__name__}: {exc}"


def _declined(state: Any, decoder: Any) -> str | None:
    """Say why the attached native decoder cannot stand in for ``decoder``."""
    if state is None:
        return _EXPECTED
    if isinstance(state.native, str):
        return state.native
    return None if state.native.matches(decoder) else _EXPECTED


def _supported_codes(codes: Any) -> bool:
    return (
        type(codes) is np.ndarray
        and codes.dtype.kind in "iu"
        and codes.ndim == 2
        and codes.shape[1] == 10
        and 1 <= len(codes) <= 1024
    )


def wrap(patches: Any, load: Callable[[Path], Any]) -> Callable[..., Any]:
    """Build the replacement of ``CodecDecoder.decode``."""

    def factory(original: Callable[..., Any]) -> Callable[..., Any]:
        import mlx.core as mx

        sdk = sys.modules[ZONOS3_MODULE]

        def eligible(decoder: Any, codes: Any) -> bool:
            return (
                type(decoder) is sdk.CodecDecoder
                and _supported_codes(codes)
                and mx.default_device() == mx.Device(mx.gpu)
                and _unmodified(sdk, original)
            )

        def attached(decoder: Any) -> Any:
            return patches.state(decoder) or patches.load(
                decoder, lambda _: (_attach(decoder, load), {})
            )

        def run(engine: Any, codes: Any) -> Any:
            pcm = engine.decode(np.clip(codes, 0, 4095).astype(np.int32))
            # The original releases its buffers here, before the next prefill.
            mx.clear_cache()
            return pcm

        @wraps(original)
        def decode(self: Any, codes: Any) -> Any:
            state: Any = attached(self) if eligible(self, codes) else None
            if reason := _declined(state, self):
                return _dropin.delegate(
                    state.record if state else None,
                    original,
                    reason,
                    self,
                    codes,
                )
            return _dropin.run_accelerated(
                state.record, "ZONOS3 decoder", run, state.native.engine, codes
            )

        return decode

    return factory


def install(patches: Any, load: Any) -> bool:
    if reason := refusal("zonos3", "ZONOS3 decoder"):
        if _dropin.available_tested_upstream(ZONOS3_MODULE, ("zonos3",)):
            _dropin.warn_load_fallback("zonos3", reason)
        return False
    return bool(
        patches.install((ZONOS3_MODULE, "CodecDecoder", "decode", wrap(patches, load)))
    )
