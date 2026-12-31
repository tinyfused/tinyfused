# SPDX-License-Identifier: MIT
"""Drop-in runtime hook for ``vocos.Vocos`` neural vocoders."""

from __future__ import annotations

import json
from functools import wraps
from pathlib import Path
from typing import Any

from ._checkpoint import pack_version
from ._torch_state import refused_context
from ._vision import PackedModel, setup_packed_method


def matches_model(model: Any, _ref: Any = None) -> bool:
    """Return True if ``model`` is a supported unconditional ConvNeXt ``Vocos`` instance."""
    if type(model).__name__ != "Vocos":
        return False
    bb = getattr(model, "backbone", None)
    head = getattr(model, "head", None)
    if bb is None or type(bb).__name__ != "VocosBackbone" or getattr(bb, "adanorm", False):
        return False
    if head is None or type(head).__name__ != "ISTFTHead":
        return False
    istft = getattr(head, "istft", None)
    if istft is None or getattr(istft, "padding", None) not in ("center", "same"):
        return False
    n_fft = int(getattr(istft, "n_fft", 0))
    return n_fft > 0 and (n_fft & (n_fft - 1)) == 0 and n_fft <= 2048


def _is_plain_conv(conv: Any, groups: int) -> bool:
    """Whether a convolution takes each frame and the three on either side of it, with zeros outside."""
    sizes = [tuple(getattr(conv, name, ())) for name in ("kernel_size", "padding", "stride", "dilation")]
    return sizes == [(7,), (3,), (1,), (1,)] and conv.groups == groups and conv.padding_mode == "zeros"


def _head_sizes(head: Any) -> dict[str, int]:
    istft = getattr(head, "istft", None)
    padding = getattr(istft, "padding", None)
    if type(head).__name__ != "ISTFTHead":
        raise ValueError(f"unsupported Vocos head: {type(head).__name__}")
    if padding not in ("center", "same"):
        raise ValueError(f"unsupported ISTFT padding: {padding!r}")
    n_fft, hop = int(getattr(istft, "n_fft", 0)), int(getattr(istft, "hop_length", 0))
    if n_fft <= 0 or n_fft & (n_fft - 1) or n_fft > 2048 or hop <= 0:
        raise ValueError(f"unsupported ISTFT geometry: n_fft={n_fft}, hop={hop}")
    return {"n_fft": n_fft, "hop": hop, "pad_mode": int(padding == "same")}


def _block_width(block: Any, dim: int) -> int:
    if getattr(block, "adanorm", False) or getattr(block, "gamma", None) is None:
        raise ValueError("unsupported Vocos block: a conditional norm or no layer scale")
    if not _is_plain_conv(block.dwconv, dim):
        raise ValueError(f"unsupported Vocos block: {block.dwconv}")
    return int(block.pwconv1.out_features)


def validate_vocos_model(model: Any) -> dict[str, Any]:
    """The sizes of a ``vocos.Vocos`` model. ValueError: the kernels cannot compute it."""
    backbone: Any = getattr(model, "backbone", None)
    if type(backbone).__name__ != "VocosBackbone" or getattr(backbone, "adanorm", False):
        raise ValueError(f"unsupported Vocos backbone: {type(backbone).__name__}, or its norms are conditional")
    embed: Any = getattr(backbone, "embed", None)
    blocks: Any = getattr(backbone, "convnext", None)
    if not blocks or not _is_plain_conv(embed, 1):
        raise ValueError(f"unsupported Vocos backbone: {len(blocks or ())} blocks after {embed}")
    dim = int(embed.out_channels)
    widths = {_block_width(block, dim) for block in blocks}
    if len(widths) != 1:
        raise ValueError(f"unsupported Vocos backbone: blocks of the widths {sorted(widths)}")
    return {
        "mode": 0,
        "in_c": int(embed.in_channels),
        "dim": dim,
        "mid_dim": widths.pop(),
        "num_layers": len(blocks),
        "dw_kernel": 7,
        "ln_eps": float(getattr(backbone.norm, "eps", 1e-6)),
        **_head_sizes(getattr(model, "head", None)),
    }


def pack_variant(source: Path, model: Any) -> str:
    """Names the pack of a model by its files and its sizes, which Vocos reads from a ``config.yaml``."""
    return f"{pack_version(source)}:{json.dumps(validate_vocos_model(model), sort_keys=True)}"


def _check_tensor(torch: Any, native: Any, features: Any) -> str | None:
    if not isinstance(features, torch.Tensor):
        return "non-tensor features"
    if features.device.type != native.device_type:
        return f"unsupported device {features.device.type}"
    if str(features.dtype) not in native.dtypes:
        return f"unsupported dtype {features.dtype}"
    if features.ndim != 3:
        return f"unsupported ndim {features.ndim}"
    c_dim, t_dim = int(features.shape[-2]), int(features.shape[-1])
    if c_dim != native.in_c:
        return f"channel mismatch {c_dim} != {native.in_c}"
    if t_dim < (1 if native.pad_mode == 1 else 2):
        return f"sequence too short T={t_dim}"
    return None


def _check_decode(torch: Any, model: Any, native: Any, features: Any, kwargs: dict[str, Any]) -> str | None:
    if kwargs:
        return f"unsupported decode kwargs: {sorted(kwargs)}"
    if model.training:
        return "model is in training mode"
    if torch.is_grad_enabled():
        return refused_context(model, "autograd enabled")
    err = _check_tensor(torch, native, features)
    if err:
        return err
    first = next(model.backbone.parameters(), None)
    if first is None or first.device != features.device or first.dtype != features.dtype:
        return "model/input device or dtype mismatch"
    return None


def _make_decode(
    hooks: Any,
    model: Any,
    native: Any,
    packed: PackedModel,
    record: dict[str, Any],
) -> Any:
    original = model.decode
    torch = hooks.torch_module()

    @wraps(original)
    def decode(features_input: Any, **kwargs: Any) -> Any:
        reason = _check_decode(torch, model, native, features_input, kwargs)
        if reason is None and not packed.unchanged(model):
            reason = "modified vocos model"
        if reason is None and not native.has_room(*features_input.shape[::2]):
            reason = "not enough memory on the device"
        if reason:
            return hooks.delegate(record, original, reason, features_input, **kwargs)

        def infer() -> Any:
            x = features_input.contiguous()
            out = torch.empty((x.shape[0], native.out_len_for(x.shape[2])), dtype=x.dtype, device=x.device)
            native.decode_tensors(torch, x, out)
            return out

        return hooks.run_accelerated(record, "vocoder decode", infer)

    return decode


def setup(
    hooks: Any,
    load_native: Any,
    model: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    record: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    del args
    return setup_packed_method(
        hooks,
        load_native,
        model,
        ref,
        options,
        record,
        matches=matches_model,
        error_message="unsupported Vocos model configuration",
        arch="vocos",
        method_name="decode",
        make_method=_make_decode,
    )
