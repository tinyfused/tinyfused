# SPDX-License-Identifier: MIT
"""Weight packer for TinyFused SAM 2.1 (Hiera + 2D-RoPE Memory Attention) & SAM 3."""

from __future__ import annotations

import json
import pathlib
from typing import TYPE_CHECKING, Any

import numpy as np  # type: ignore[import-not-found]

if TYPE_CHECKING:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]

from ._p90_tfw import _TfwWriter, conv_nhwc as _conv_nhwc
from ._tfw import atomic_write_text


def _np32(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().float().numpy()


def pack_sam23_from_module(
    model: Any, config: dict[str, Any], tfw_path: str | pathlib.Path
) -> pathlib.Path:
    out_path = pathlib.Path(tfw_path)
    w = _TfwWriter(out_path)
    w.add_f16("stem.w", _conv_nhwc(model.stem))
    w.add_f32("stem.b", _np32(model.stem.bias))
    w.add_f32("pos2d", _np32(model.pos2d))
    w.add_f16("neck.w", _np32(model.neck.weight))
    w.add_f32("neck.b", _np32(model.neck.bias))

    for i, blk in enumerate(model.blocks):
        p = f"B{i}."
        w.add_f32(f"{p}ln1.w", _np32(blk.ln1.weight))
        w.add_f32(f"{p}ln1.b", _np32(blk.ln1.bias))
        w.add_f16(f"{p}qkv.w", _np32(blk.qkv.weight))
        w.add_f32(f"{p}qkv.b", _np32(blk.qkv.bias))
        w.add_f16(f"{p}proj.w", _np32(blk.proj.weight))
        w.add_f32(f"{p}proj.b", _np32(blk.proj.bias))
        if blk.skip is not None:
            w.add_f16(f"{p}skip.w", _np32(blk.skip.weight))
            w.add_f32(f"{p}skip.b", _np32(blk.skip.bias))
        w.add_f32(f"{p}ln2.w", _np32(blk.ln2.weight))
        w.add_f32(f"{p}ln2.b", _np32(blk.ln2.bias))
        w.add_f16(f"{p}fc1.w", _np32(blk.fc1.weight))
        w.add_f32(f"{p}fc1.b", _np32(blk.fc1.bias))
        w.add_f16(f"{p}fc2.w", _np32(blk.fc2.weight))
        w.add_f32(f"{p}fc2.b", _np32(blk.fc2.bias))

    for l, ml in enumerate(model.mem_layers):
        p = f"M{l}."
        w.add_f32(f"{p}ln1.w", _np32(ml.ln1.weight))
        w.add_f32(f"{p}ln1.b", _np32(ml.ln1.bias))
        w.add_f16(f"{p}sa.qkv.w", _np32(ml.sa_qkv.weight))
        w.add_f32(f"{p}sa.qkv.b", _np32(ml.sa_qkv.bias))
        w.add_f16(f"{p}sa.o.w", _np32(ml.sa_o.weight))
        w.add_f32(f"{p}sa.o.b", _np32(ml.sa_o.bias))
        w.add_f32(f"{p}ln2.w", _np32(ml.ln2.weight))
        w.add_f32(f"{p}ln2.b", _np32(ml.ln2.bias))
        w.add_f16(f"{p}xa.q.w", _np32(ml.xa_q.weight))
        w.add_f32(f"{p}xa.q.b", _np32(ml.xa_q.bias))
        w.add_f16(f"{p}xa.k.w", _np32(ml.xa_k.weight))
        w.add_f32(f"{p}xa.k.b", _np32(ml.xa_k.bias))
        w.add_f16(f"{p}xa.v.w", _np32(ml.xa_v.weight))
        w.add_f32(f"{p}xa.v.b", _np32(ml.xa_v.bias))
        w.add_f16(f"{p}xa.o.w", _np32(ml.xa_o.weight))
        w.add_f32(f"{p}xa.o.b", _np32(ml.xa_o.bias))
        w.add_f32(f"{p}ln3.w", _np32(ml.ln3.weight))
        w.add_f32(f"{p}ln3.b", _np32(ml.ln3.bias))
        w.add_f16(f"{p}fc1.w", _np32(ml.fc1.weight))
        w.add_f32(f"{p}fc1.b", _np32(ml.fc1.bias))
        w.add_f16(f"{p}fc2.w", _np32(ml.fc2.weight))
        w.add_f32(f"{p}fc2.b", _np32(ml.fc2.bias))

    if len(model.mem_layers) > 0:
        w.add_f32("mem.ln.w", _np32(model.mem_fin_ln.weight))
        w.add_f32("mem.ln.b", _np32(model.mem_fin_ln.bias))

    total_bytes = w.finish()
    meta = {"version": 1, "arch": "sam23", "total_bytes": total_bytes, "config": config, "tensors": w.tensors}
    atomic_write_text(pathlib.Path(f"{out_path}.json"), json.dumps(meta, indent=2))
    return out_path
