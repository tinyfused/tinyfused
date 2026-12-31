# SPDX-License-Identifier: MIT
"""Weight packer for TinyFused 3D Generation Engine (TRELLIS / TRELLIS.2 / Stable Fast 3D)."""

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


def pack_trellis3d_from_module(
    model: Any, config: dict[str, Any], tfw_path: str | pathlib.Path
) -> pathlib.Path:
    """Pack a TRELLIS flow transformer. ``config["gelu_tanh"]`` (default 1, as in TRELLIS) is 0 for an MLP with exact GELU."""
    cfg = dict(config)
    cfg["gelu_tanh"] = int(cfg.get("gelu_tanh", 1))
    ow, od, odp = _pad_rows_8(_np32(model.out_proj.weight))
    cfg["out_dim"] = od
    cfg["out_dim_pad"] = odp
    has_qk = int(cfg.get("has_qk_norm", 1))
    has_xa = int(cfg.get("has_xattn", 1))

    out_path = pathlib.Path(tfw_path)
    w = _TfwWriter(out_path)
    w.add_f16("in.w", _np32(model.in_proj.weight))
    w.add_f32("in.b", _np32(model.in_proj.bias))
    for i, lyr in enumerate(model.layers):
        p = f"L{i}."
        w.add_f16(f"{p}mod.w", _np32(lyr.ada_mod.weight))
        w.add_f32(f"{p}mod.b", _np32(lyr.ada_mod.bias))
        w.add_f16(f"{p}sa.qkv.w", _np32(lyr.sa_qkv.weight))
        w.add_f32(f"{p}sa.qkv.b", _np32(lyr.sa_qkv.bias))
        if has_qk:
            w.add_f32(f"{p}q_nw", _np32(lyr.q_norm.weight))
            w.add_f32(f"{p}k_nw", _np32(lyr.k_norm.weight))
        w.add_f16(f"{p}sa.o.w", _np32(lyr.sa_o.weight))
        w.add_f32(f"{p}sa.o.b", _np32(lyr.sa_o.bias))
        if has_xa:
            w.add_f32(f"{p}lnxa.w", _np32(lyr.ln_xa.weight))
            w.add_f32(f"{p}lnxa.b", _np32(lyr.ln_xa.bias))
            w.add_f16(f"{p}xa.q.w", _np32(lyr.xa_q.weight))
            w.add_f32(f"{p}xa.q.b", _np32(lyr.xa_q.bias))
            w.add_f16(f"{p}xa.k.w", _np32(lyr.xa_k.weight))
            w.add_f32(f"{p}xa.k.b", _np32(lyr.xa_k.bias))
            w.add_f16(f"{p}xa.v.w", _np32(lyr.xa_v.weight))
            w.add_f32(f"{p}xa.v.b", _np32(lyr.xa_v.bias))
            w.add_f16(f"{p}xa.o.w", _np32(lyr.xa_o.weight))
            w.add_f32(f"{p}xa.o.b", _np32(lyr.xa_o.bias))
        w.add_f16(f"{p}fc1.w", _np32(lyr.fc1.weight))
        w.add_f32(f"{p}fc1.b", _np32(lyr.fc1.bias))
        w.add_f16(f"{p}fc2.w", _np32(lyr.fc2.weight))
        w.add_f32(f"{p}fc2.b", _np32(lyr.fc2.bias))

    w.add_f16("fin.mod.w", _np32(model.fin_mod.weight))
    w.add_f32("fin.mod.b", _np32(model.fin_mod.bias))
    w.add_f16("out.w", ow)
    w.add_f32("out.b", _np32(model.out_proj.bias))
    total = w.finish()
    atomic_write_text(pathlib.Path(f"{out_path}.json"), json.dumps({"version": 1, "arch": "trellis3d", "total_bytes": total, "config": cfg, "tensors": w.tensors}, indent=2))
    return out_path
