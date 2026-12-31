# SPDX-License-Identifier: MIT
"""Weight packer for TinyFused DETR Family Engine (RT-DETR v2, Table Transformer, Grounding DINO)."""

from __future__ import annotations

import json
import pathlib
from typing import TYPE_CHECKING, Any

import numpy as np  # type: ignore[import-not-found]

if TYPE_CHECKING:
    import torch  # type: ignore[import-not-found]

from ._p90_tfw import _TfwWriter, _pad_rows_8
from ._tfw import atomic_write_text


def _np32(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().float().numpy()


def pack_detr_ext_from_module(
    model: Any, config: dict[str, Any], tfw_path: str | pathlib.Path
) -> pathlib.Path:
    cfg = dict(config)
    use_deform = int(cfg.get("use_deform", 1))
    has_text = int(cfg.get("has_text_ca", 0))
    cls_w, num_cls, num_cls_pad = _pad_rows_8(_np32(model.cls_head.weight))
    cfg["num_classes"] = num_cls
    cfg["num_classes_pad"] = num_cls_pad

    out_path = pathlib.Path(tfw_path)
    w = _TfwWriter(out_path)
    for i, layer in enumerate(model.layers):
        p = f"L{i}."
        w.add_f16(
            f"{p}sa.qkv.w",
            np.concatenate([_np32(layer.sa_q.weight), _np32(layer.sa_k.weight), _np32(layer.sa_v.weight)], axis=0),
        )
        w.add_f32(
            f"{p}sa.qkv.b",
            np.concatenate([_np32(layer.sa_q.bias), _np32(layer.sa_k.bias), _np32(layer.sa_v.bias)], axis=0),
        )
        w.add_f16(f"{p}sa.o.w", _np32(layer.sa_o.weight))
        w.add_f32(f"{p}sa.o.b", _np32(layer.sa_o.bias))
        w.add_f32(f"{p}ln1.w", _np32(layer.ln1.weight))
        w.add_f32(f"{p}ln1.b", _np32(layer.ln1.bias))

        if has_text:
            w.add_f16(f"{p}ta.q.w", _np32(layer.ta_q.weight))
            w.add_f32(f"{p}ta.q.b", _np32(layer.ta_q.bias))
            w.add_f16(f"{p}ta.k.w", _np32(layer.ta_k.weight))
            w.add_f32(f"{p}ta.k.b", _np32(layer.ta_k.bias))
            w.add_f16(f"{p}ta.v.w", _np32(layer.ta_v.weight))
            w.add_f32(f"{p}ta.v.b", _np32(layer.ta_v.bias))
            w.add_f16(f"{p}ta.o.w", _np32(layer.ta_o.weight))
            w.add_f32(f"{p}ta.o.b", _np32(layer.ta_o.bias))
            w.add_f32(f"{p}lnt.w", _np32(layer.lnt.weight))
            w.add_f32(f"{p}lnt.b", _np32(layer.lnt.bias))

        if use_deform:
            w.add_f16(f"{p}val.w", _np32(layer.val_proj.weight))
            w.add_f32(f"{p}val.b", _np32(layer.val_proj.bias))
            ow, _, _ = _pad_rows_8(_np32(layer.off_proj.weight))
            w.add_f16(f"{p}off.w", ow)
            w.add_f32(f"{p}off.b", _np32(layer.off_proj.bias))
            aw, _, _ = _pad_rows_8(_np32(layer.aw_proj.weight))
            w.add_f16(f"{p}aw.w", aw)
            w.add_f32(f"{p}aw.b", _np32(layer.aw_proj.bias))
        else:
            w.add_f16(f"{p}ca.q.w", _np32(layer.ca_q.weight))
            w.add_f32(f"{p}ca.q.b", _np32(layer.ca_q.bias))
            w.add_f16(f"{p}ca.k.w", _np32(layer.ca_k.weight))
            w.add_f32(f"{p}ca.k.b", _np32(layer.ca_k.bias))
            w.add_f16(f"{p}ca.v.w", _np32(layer.ca_v.weight))
            w.add_f32(f"{p}ca.v.b", _np32(layer.ca_v.bias))

        w.add_f16(f"{p}ca.o.w", _np32(layer.ca_o.weight))
        w.add_f32(f"{p}ca.o.b", _np32(layer.ca_o.bias))
        w.add_f32(f"{p}ln2.w", _np32(layer.ln2.weight))
        w.add_f32(f"{p}ln2.b", _np32(layer.ln2.bias))
        w.add_f16(f"{p}fc1.w", _np32(layer.fc1.weight))
        w.add_f32(f"{p}fc1.b", _np32(layer.fc1.bias))
        w.add_f16(f"{p}fc2.w", _np32(layer.fc2.weight))
        w.add_f32(f"{p}fc2.b", _np32(layer.fc2.bias))
        w.add_f32(f"{p}ln3.w", _np32(layer.ln3.weight))
        w.add_f32(f"{p}ln3.b", _np32(layer.ln3.bias))

    w.add_f16("cls.w", cls_w)
    w.add_f32("cls.b", _np32(model.cls_head.bias))
    w.add_f16("box1.w", _np32(model.box1.weight))
    w.add_f32("box1.b", _np32(model.box1.bias))
    w.add_f16("box2.w", _np32(model.box2.weight))
    w.add_f32("box2.b", _np32(model.box2.bias))
    b3w, _, _ = _pad_rows_8(_np32(model.box3.weight))
    w.add_f16("box3.w", b3w)
    w.add_f32("box3.b", _np32(model.box3.bias))

    total_bytes = w.finish()
    meta = {"version": 1, "arch": "detr_ext", "total_bytes": total_bytes, "config": cfg, "tensors": w.tensors}
    atomic_write_text(pathlib.Path(f"{out_path}.json"), json.dumps(meta, indent=2))
    return out_path
