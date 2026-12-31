# SPDX-License-Identifier: MIT
"""Graph builder & BN-folding weight packer for TinyFused General CNN Engine (Package 7)."""

from __future__ import annotations

import json
import os
import pathlib
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np  # type: ignore[import-not-found]

if TYPE_CHECKING:
    import torch  # type: ignore[import-not-found]
    from torch import nn

from ._p90_tfw import _pad_rows_8, _TfwWriter
from ._tfw import atomic_write_text

PACK_VERSION = "cnn_tfw_v2"

ACT_NONE = 0
ACT_RELU = 1
ACT_SILU = 2
ACT_GELU = 3
ACT_RELU6 = 4
ACT_HARDSWISH = 5
ACT_HARDSIGMOID = 6
ACT_SIGMOID = 7
ACT_LEAKY_RELU = 8

OP_CONV2D = 0
OP_DWCONV2D = 1
OP_POOL2D = 2
OP_GAP = 3
OP_SE_BLOCK = 4
OP_LAYERNORM = 5
OP_GROUPNORM = 6
OP_UPSAMPLE2D = 7
OP_CONCAT2 = 8
OP_LINEAR = 9
OP_ADD2 = 10
OP_SLICE_C = 11


def _conv_bn_affine(
    conv: nn.Conv2d, bn: nn.BatchNorm2d
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unfolded Conv2d weight plus exact FP32 post-GEMM BN scale and bias."""
    w = conv.weight.detach().cpu().float().numpy()  # [Co, Ci/g, Kh, Kw]
    if conv.bias is not None:
        b = conv.bias.detach().cpu().float().numpy()
    else:
        b = np.zeros((w.shape[0],), dtype=np.float32)
    gamma = bn.weight.detach().cpu().float().numpy() if bn.weight is not None else np.ones_like(b)
    beta = bn.bias.detach().cpu().float().numpy() if bn.bias is not None else np.zeros_like(b)
    mean = bn.running_mean.detach().cpu().float().numpy()
    var = bn.running_var.detach().cpu().float().numpy()
    scale = (gamma / np.sqrt(var + bn.eps)).astype(np.float32)
    b_eff = (beta + (b - mean) * scale).astype(np.float32)
    return w.astype(np.float32), scale, b_eff


def _fold_rows(w: np.ndarray, scale: np.ndarray) -> np.ndarray | None:
    """Return ``w`` scaled per output row if FP16 keeps every output row accurate, else None.

    A folded scale runs inside the FP16 matrix product. Checking per output row prevents a large-scale row from
    masking FP16 subnormal underflow on small-scale rows (e.g. ResNet-50 BN scales spanning 3.6e-5..556), and
    capping each active row at ``max(1.2 * err_w, 5e-4)`` handles both FP32-loaded and FP16-loaded checkpoints.
    """
    rows_w = w.reshape(w.shape[0], -1)
    folded = w * scale.reshape(-1, *([1] * (w.ndim - 1)))
    rows_f = folded.reshape(w.shape[0], -1)
    with np.errstate(over="ignore", invalid="ignore"):
        half_w = rows_w.astype(np.float16).astype(np.float32)
        half_f = rows_f.astype(np.float16).astype(np.float32)
    if not np.isfinite(half_f).all():
        return None
    norm_w = np.linalg.norm(rows_w, axis=1)
    norm_f = np.linalg.norm(rows_f, axis=1)
    err_w = np.linalg.norm(half_w - rows_w, axis=1) / np.maximum(norm_w, 1e-30)
    err_f = np.linalg.norm(half_f - rows_f, axis=1) / np.maximum(norm_f, 1e-30)
    active = norm_f > 0.0
    limit = np.maximum(1.2 * err_w, 5e-4)
    if np.any(err_f[active] > limit[active]):
        return None
    return folded.astype(np.float32)


def _keep_sums(w: np.ndarray) -> np.ndarray:
    """``w`` ``[Co, Ci, Kh, Kw]`` in FP16 with the sum of every filter, or of every row of a 1x1 convolution, kept.

    What comes out of a ReLU has a mean far from zero. The errors of weights that are rounded one by one add up in
    front of it to an offset of the whole channel. So the weights closest to the middle between two FP16 numbers go
    to the other one until the errors of a row cancel.
    """
    rows = w.reshape(-1, w.shape[2] * w.shape[3] if w.shape[2] * w.shape[3] > 1 else w.shape[1]).astype(np.float64)
    half = rows.astype(np.float16)
    if not np.isfinite(half).all():
        return half.reshape(w.shape)
    error = half - rows
    total = error.sum(axis=1, keepdims=True)
    with np.errstate(over="ignore"):
        other = np.nextafter(half, np.where(total > 0, -np.inf, np.inf).astype(np.float16))
    useful = (np.sign(error) == np.sign(total)) & np.isfinite(other)
    step = np.where(useful, np.abs(other - half.astype(np.float64)), 0.0)
    order = np.argsort(np.where(useful, step - 2 * np.abs(error), np.inf), axis=1, kind="stable")
    step = np.take_along_axis(step, order, axis=1)
    taken = np.zeros_like(useful)
    np.put_along_axis(taken, order, (step.cumsum(axis=1) - step / 2 <= np.abs(total)) & (step > 0), axis=1)
    return np.where(taken, other, half).reshape(w.shape)


def _rounded(w: np.ndarray) -> np.ndarray:
    """``_keep_sums`` with the filters shared out among a few threads, since a ResNet-50 has 23 million weights."""
    parts = np.array_split(w, max(1, min(w.shape[0], w.size >> 18)))
    if len(parts) == 1:
        return _keep_sums(w)
    with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        return np.concatenate(list(pool.map(_keep_sums, parts)))


def fold_conv_bn(
    conv: nn.Conv2d, bn: nn.BatchNorm2d | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Fold BatchNorm2d into Conv2d weights and bias in FP32."""
    w = conv.weight.detach().cpu().float().numpy()  # [Co, Ci/g, Kh, Kw]
    if conv.bias is not None:
        b = conv.bias.detach().cpu().float().numpy()
    else:
        b = np.zeros((w.shape[0],), dtype=np.float32)
    if bn is None:
        return w, b
    gamma = bn.weight.detach().cpu().float().numpy() if bn.weight is not None else np.ones_like(b)
    beta = bn.bias.detach().cpu().float().numpy() if bn.bias is not None else np.zeros_like(b)
    mean = bn.running_mean.detach().cpu().float().numpy()
    var = bn.running_var.detach().cpu().float().numpy()
    scale = gamma / np.sqrt(var + bn.eps)
    w_folded = w * scale[:, None, None, None]
    b_folded = beta + (b - mean) * scale
    return w_folded.astype(np.float32), b_folded.astype(np.float32)


class CnnGraphPacker:
    """Declarative builder that packs any NHWC CNN graph into `.tfw` + `.tfw.json`."""

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        in_c: int = 3,
        arch: str = "cnn",
        fold: bool = True,
        *,
        round_keep_sums: bool = True,
        check_gamma_fp16: bool = False,
    ) -> None:
        self.out_path = pathlib.Path(tfw_path)
        self.in_c = int(in_c)
        self.arch = arch
        self.fold = fold  # False keeps every BatchNorm scale out of the FP16 weights
        self.round_keep_sums = round_keep_sums
        self.check_gamma_fp16 = check_gamma_fp16
        self.writer = _TfwWriter(self.out_path)
        self.ops: list[dict[str, Any]] = []
        self._idx = 0
        self._max_slot = 0
        self._used_params: set[int] = set()

    def _mark(self, *items: Any) -> None:
        for item in items:
            if item is None:
                continue
            if hasattr(item, "parameters"):
                for p in item.parameters(recurse=False):
                    self._used_params.add(id(p))
            else:
                self._used_params.add(id(item))

    def _k(self, prefix: str) -> str:
        self._idx += 1
        return f"op{self._idx}.{prefix}"

    def _touch(self, *slots: int) -> None:
        for s in slots:
            if s >= 0:
                self._max_slot = max(self._max_slot, s)

    def conv2d(
        self,
        in0: int,
        out: int,
        conv: nn.Conv2d,
        bn: nn.BatchNorm2d | None = None,
        *,
        act: int = ACT_NONE,
        res: int = -1,
        gamma: torch.Tensor | None = None,
        same_pad: bool = False,
    ) -> int:
        self._touch(in0, out, res)
        self._mark(conv, bn, gamma)
        co, ci_g, kh, kw = conv.weight.shape
        sh, sw = conv.stride
        ph, pw = conv.padding
        dh, dw = conv.dilation
        if conv.groups == co and ci_g == 1:
            if (dh, dw) != (1, 1):
                raise ValueError(f"Depthwise Conv2d dilation {(dh, dw)} is not supported by tf_cnn_engine")
            if res >= 0 or gamma is not None:
                raise ValueError("Depthwise Conv2d does not support fused residual or LayerScale gamma")
            w, b = fold_conv_bn(conv, bn)
            # Depthwise Conv2d: w [C, Kh, Kw] FP32
            wk, bk = self._k("dw.w"), self._k("dw.b")
            self.writer.add_f32(wk, np.ascontiguousarray(w[:, 0, :, :]))
            self.writer.add_f32(bk, b)
            dw_op: dict[str, Any] = {
                "type": OP_DWCONV2D, "in0": in0, "out": out,
                "c_in": co, "c_out": co, "kh": kh, "kw": kw,
                "sh": sh, "sw": sw, "ph": ph, "pw": pw,
                "act": act, "w0": wk, "b0": bk,
            }
            if same_pad:
                dw_op["same_pad"] = 1
            self.ops.append(dw_op)
            return out
        if conv.groups != 1:
            raise ValueError(f"Grouped Conv2d (groups={conv.groups}, co={co}, ci_g={ci_g}) is not supported")
        bn_scale: np.ndarray | None = None
        if bn is not None:
            w, bn_scale, b = _conv_bn_affine(conv, bn)
            # Only fold BN into FP16 weights when source conv weights are >16-bit (single FP16 rounding).
            # Already-FP16 checkpoints keep post-GEMM FP32 bn_scale to avoid double FP16 rounding across 40+ layers.
            if self.fold and conv.weight.element_size() > 2:
                folded = _fold_rows(w, bn_scale)
                if folded is not None:
                    w, bn_scale = folded, None
        else:
            w, b = fold_conv_bn(conv, None)
        # Standard Conv2d: transpose [Co, Ci, Kh, Kw] -> [Co, Kh, Kw, Ci] -> flatten [Co, Kh*Kw*Ci]
        w_conv = _rounded(w) if self.round_keep_sums else w
        w_nhwc = np.ascontiguousarray(w_conv.transpose(0, 2, 3, 1).reshape(co, kh * kw * ci_g))
        w_pad, c_out, c_out_pad = _pad_rows_8(w_nhwc)
        wk, bk = self._k("c.w"), self._k("c.b")
        self.writer.add_f16(wk, w_pad)
        self.writer.add_f32(bk, b)
        op: dict[str, Any] = {
            "type": OP_CONV2D, "in0": in0, "in1": res, "out": out,
            "c_in": ci_g, "c_out": c_out, "c_out_pad": c_out_pad,
            "kh": kh, "kw": kw, "sh": sh, "sw": sw, "ph": ph, "pw": pw,
            "dh": dh, "dw": dw, "act": act, "w0": wk, "b0": bk,
        }
        if same_pad:
            op["same_pad"] = 1
        if bn_scale is not None:
            sk = self._k("c.bn_scale")
            self.writer.add_f32(sk, bn_scale)
            op["bn_scale"] = sk
        if gamma is not None:
            gk = self._k("gamma")
            self.writer.add_f32(gk, gamma.detach().cpu().float().numpy().reshape(-1))
            op["gamma"] = gk
        self.ops.append(op)
        return out

    def pointwise_linear(
        self,
        in0: int,
        out: int,
        fc: nn.Linear,
        *,
        act: int = ACT_NONE,
        res: int = -1,
        gamma: torch.Tensor | None = None,
    ) -> int:
        """Pack an ``nn.Linear`` applied per spatial pixel (e.g. ConvNeXt pwconv) as a 1x1 Conv2d."""
        self._touch(in0, out, res)
        self._mark(fc, gamma)
        w = fc.weight.detach().cpu().float().numpy()  # [Co, Ci]
        if w.ndim != 2:
            raise ValueError(f"Expected 2D Linear weight, got shape {w.shape}")
        co, ci = w.shape
        b = (
            fc.bias.detach().cpu().float().numpy()
            if fc.bias is not None
            else np.zeros((co,), dtype=np.float32)
        )
        gamma_arr: np.ndarray | None = None
        if gamma is not None:
            gamma_arr = gamma.detach().cpu().float().numpy().reshape(-1)
            if act == ACT_NONE and (not self.check_gamma_fp16 or fc.weight.element_size() > 2):
                folded = _fold_rows(w, gamma_arr)
                if folded is not None:
                    w = folded
                    b = (b * gamma_arr).astype(np.float32)
                    gamma_arr = None
        w_pad, c_out, c_out_pad = _pad_rows_8(np.ascontiguousarray(w))
        wk, bk = self._k("pw.w"), self._k("pw.b")
        self.writer.add_f16(wk, w_pad)
        self.writer.add_f32(bk, b)
        op: dict[str, Any] = {
            "type": OP_CONV2D, "in0": in0, "in1": res, "out": out,
            "c_in": int(ci), "c_out": c_out, "c_out_pad": c_out_pad,
            "kh": 1, "kw": 1, "sh": 1, "sw": 1, "ph": 0, "pw": 0,
            "dh": 1, "dw": 1, "act": act, "w0": wk, "b0": bk,
        }
        if gamma_arr is not None:
            gk = self._k("gamma")
            self.writer.add_f32(gk, gamma_arr)
            op["gamma"] = gk
        self.ops.append(op)
        return out

    def pool2d(self, in0: int, out: int, kh: int, kw: int, sh: int, sw: int, ph: int, pw: int, mode: int = 0) -> int:
        self._touch(in0, out)
        self.ops.append({
            "type": OP_POOL2D, "in0": in0, "out": out,
            "kh": kh, "kw": kw, "sh": sh, "sw": sw, "ph": ph, "pw": pw, "mode": mode,
        })
        return out

    def gap(self, in0: int, out: int) -> int:
        self._touch(in0, out)
        self.ops.append({"type": OP_GAP, "in0": in0, "out": out})
        return out

    def se_block(
        self,
        in0: int,
        out: int,
        fc1: nn.Conv2d | nn.Linear,
        fc2: nn.Conv2d | nn.Linear,
        *,
        act1: int = ACT_SILU,
        gate_act: int = ACT_SIGMOID,
    ) -> int:
        self._touch(in0, out)
        self._mark(fc1, fc2)
        w0 = fc1.weight.detach().cpu().float().numpy().reshape(fc1.weight.shape[0], -1)
        b0 = fc1.bias.detach().cpu().float().numpy() if fc1.bias is not None else np.zeros((w0.shape[0],), np.float32)
        w1 = fc2.weight.detach().cpu().float().numpy().reshape(fc2.weight.shape[0], -1)
        b1 = fc2.bias.detach().cpu().float().numpy() if fc2.bias is not None else np.zeros((w1.shape[0],), np.float32)
        k_w0, k_b0, k_w1, k_b1 = self._k("se.w0"), self._k("se.b0"), self._k("se.w1"), self._k("se.b1")
        self.writer.add_f16(k_w0, w0)
        self.writer.add_f32(k_b0, b0)
        self.writer.add_f16(k_w1, w1)
        self.writer.add_f32(k_b1, b1)
        self.ops.append({
            "type": OP_SE_BLOCK, "in0": in0, "out": out,
            "c_mid": int(w0.shape[0]), "c_out": int(w1.shape[0]), "c_out_pad": int(w1.shape[0]),
            "act": act1, "act2": gate_act, "w0": k_w0, "b0": k_b0, "w1": k_w1, "b1": k_b1,
        })
        return out

    def layernorm(self, in0: int, out: int, ln: nn.LayerNorm) -> int:
        self._touch(in0, out)
        self._mark(ln)
        wk, bk = self._k("ln.w"), self._k("ln.b")
        self.writer.add_f32(wk, ln.weight.detach().cpu().float().numpy())
        self.writer.add_f32(bk, ln.bias.detach().cpu().float().numpy())
        self.ops.append({"type": OP_LAYERNORM, "in0": in0, "out": out, "eps": float(ln.eps), "w0": wk, "b0": bk})
        return out

    def groupnorm(self, in0: int, out: int, gn: nn.GroupNorm, *, act: int = ACT_NONE) -> int:
        self._touch(in0, out)
        self._mark(gn)
        wk, bk = self._k("gn.w"), self._k("gn.b")
        self.writer.add_f32(wk, gn.weight.detach().cpu().float().numpy())
        self.writer.add_f32(bk, gn.bias.detach().cpu().float().numpy())
        self.ops.append({
            "type": OP_GROUPNORM, "in0": in0, "out": out,
            "groups": int(gn.num_groups), "eps": float(gn.eps), "act": act, "w0": wk, "b0": bk,
        })
        return out

    def upsample2d(self, in0: int, out: int, scale: int = 2, mode: int = 0) -> int:
        self._touch(in0, out)
        self.ops.append({"type": OP_UPSAMPLE2D, "in0": in0, "out": out, "sh": scale, "sw": scale, "mode": mode})
        return out

    def concat2(self, in0: int, in1: int, out: int) -> int:
        self._touch(in0, in1, out)
        self.ops.append({"type": OP_CONCAT2, "in0": in0, "in1": in1, "out": out})
        return out

    def add2(self, in0: int, in1: int, out: int, *, act: int = ACT_NONE) -> int:
        self._touch(in0, in1, out)
        self.ops.append({"type": OP_ADD2, "in0": in0, "in1": in1, "out": out, "act": act})
        return out

    def slice_c(self, in0: int, out: int, c_start: int, c_out: int) -> int:
        self._touch(in0, out)
        self.ops.append({"type": OP_SLICE_C, "in0": in0, "out": out, "c_start": c_start, "c_out": c_out})
        return out

    def linear(self, in0: int, out: int, fc: nn.Linear, *, act: int = ACT_NONE) -> int:
        self._touch(in0, out)
        self._mark(fc)
        w_pad, c_out, c_out_pad = _pad_rows_8(fc.weight.detach().cpu().float().numpy())
        wk, bk = self._k("fc.w"), self._k("fc.b")
        self.writer.add_f16(wk, w_pad)
        b = fc.bias.detach().cpu().float().numpy() if fc.bias is not None else np.zeros((c_out,), np.float32)
        self.writer.add_f32(bk, b)
        self.ops.append({
            "type": OP_LINEAR, "in0": in0, "out": out,
            "c_out": c_out, "c_out_pad": c_out_pad, "act": act, "w0": wk, "b0": bk,
        })
        return out

    def finalize(
        self,
        out_slot: int,
        out_dim: int,
        out_is_spatial: bool = False,
        extra_config: dict[str, Any] | None = None,
    ) -> pathlib.Path:
        total_bytes = self.writer.finish()
        cfg: dict[str, Any] = {
            "in_c": self.in_c,
            "num_slots": self._max_slot + 1,
            "out_slot": out_slot,
            "out_dim": out_dim,
            "out_is_spatial": int(out_is_spatial),
            "ops": self.ops,
        }
        if extra_config:
            cfg.update(extra_config)
        meta = {
            "version": 1,
            "arch": self.arch,
            "total_bytes": total_bytes,
            "config": cfg,
            "tensors": self.writer.tensors,
        }
        atomic_write_text(pathlib.Path(f"{self.out_path}.json"), json.dumps(meta, indent=2))
        return self.out_path


_HF_ACT_MAP: dict[str, int] = {
    "relu": ACT_RELU,
    "silu": ACT_SILU,
    "swish": ACT_SILU,
    "gelu": ACT_GELU,
    "relu6": ACT_RELU6,
    "hardswish": ACT_HARDSWISH,
    "hardsigmoid": ACT_HARDSIGMOID,
    "sigmoid": ACT_SIGMOID,
    "leaky_relu": ACT_LEAKY_RELU,
}


def _resolve_hf_act(name: str) -> int:
    key = str(name).lower()
    if key not in _HF_ACT_MAP:
        raise ValueError(f"Unsupported CNN activation {name!r}")
    return _HF_ACT_MAP[key]


def _validate_resnet_conv_layer(layer: Any, name: str) -> tuple[Any, Any]:
    conv = getattr(layer, "convolution", None)
    bn = getattr(layer, "normalization", None)
    if conv is None or bn is None:
        raise ValueError(f"ResNet layer {name} missing convolution or normalization")
    return conv, bn


def _pack_resnet_block(g: CnnGraphPacker, cur: int, blk: Any, act: int) -> int:
    from torch import nn

    layers = list(blk.layer)
    if len(layers) not in (2, 3):
        raise ValueError(f"Unsupported ResNet block with {len(layers)} conv layers")
    shortcut = getattr(blk, "shortcut", None)

    def project_residual() -> None:
        """Replace `cur` with its projection once the first convolution has read it. The last one then adds in place."""
        if shortcut is not None and not isinstance(shortcut, nn.Identity):
            sc_conv, sc_bn = _validate_resnet_conv_layer(shortcut, "shortcut")
            g.conv2d(cur, cur, sc_conv, sc_bn, act=ACT_NONE)

    if len(layers) == 3:
        c0, b0 = _validate_resnet_conv_layer(layers[0], "bottleneck.0")
        c1, b1 = _validate_resnet_conv_layer(layers[1], "bottleneck.1")
        c2, b2 = _validate_resnet_conv_layer(layers[2], "bottleneck.2")
        g.conv2d(cur, 1, c0, b0, act=act)
        project_residual()
        g.conv2d(1, 2, c1, b1, act=act)
        g.conv2d(2, 4, c2, b2, act=ACT_NONE)
        g.add2(4, cur, cur, act=act)
        return cur

    c0, b0 = _validate_resnet_conv_layer(layers[0], "basic.0")
    c1, b1 = _validate_resnet_conv_layer(layers[1], "basic.1")
    g.conv2d(cur, 1, c0, b0, act=act)
    project_residual()
    g.conv2d(1, 4, c1, b1, act=ACT_NONE)
    g.add2(4, cur, cur, act=act)
    return cur


def _verify_cnn_contract(
    model: Any, cfg: Any, stages: list[Any], used_params: set[int], arch: str
) -> None:
    cfg_depths = [int(x) for x in getattr(cfg, "depths", ())]
    actual_depths = [len(stage.layers) for stage in stages]
    if cfg_depths and actual_depths != cfg_depths:
        raise ValueError(
            f"{arch} config depths={cfg_depths} != actual stage depths={actual_depths}"
        )
    extra = [name for name, p in model.named_parameters() if id(p) not in used_params]
    if extra:
        raise ValueError(f"{arch} model has unsupported extra parameters: {extra[:4]}")


def _pair_int(value: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(value, int):
        return value, value
    return int(value[0]), int(value[1])


def _validate_hf_resnet(model: Any) -> tuple[Any, str, int, int, bool, Any]:
    cfg = getattr(model, "config", None)
    if cfg is None or getattr(cfg, "model_type", None) != "resnet":
        raise ValueError(f"Unsupported ResNet config model_type={getattr(cfg, 'model_type', None)!r}")
    layer_type = str(getattr(cfg, "layer_type", "bottleneck"))
    if layer_type not in ("bottleneck", "basic"):
        raise ValueError(f"Unsupported ResNet layer_type={layer_type!r}")
    num_channels = int(getattr(cfg, "num_channels", 3))
    if num_channels <= 0:
        raise ValueError(f"Invalid num_channels={num_channels}")
    act = _resolve_hf_act(getattr(cfg, "hidden_act", "relu"))
    is_cls = hasattr(model, "resnet") and hasattr(model, "classifier")
    backbone = model.resnet if is_cls else model
    if not (hasattr(backbone, "embedder") and hasattr(backbone, "encoder")):
        raise ValueError("Model does not expose ResNet embedder/encoder")
    return cfg, layer_type, num_channels, act, is_cls, backbone


def _pack_resnet_stem(g: CnnGraphPacker, backbone: Any, act: int) -> None:
    from torch import nn

    stem_conv, stem_bn = _validate_resnet_conv_layer(backbone.embedder.embedder, "stem")
    g.conv2d(0, 1, stem_conv, stem_bn, act=act)
    pool = backbone.embedder.pooler
    if not isinstance(pool, nn.MaxPool2d):
        raise TypeError(f"Unsupported ResNet stem pooler {type(pool).__name__}")
    kh, kw = _pair_int(pool.kernel_size)
    sh, sw = _pair_int(pool.stride)
    ph, pw = _pair_int(pool.padding)
    g.pool2d(1, 0, kh, kw, sh, sw, ph, pw, mode=0)


def _finalize_hf_resnet(
    model: Any,
    cfg: Any,
    g: CnnGraphPacker,
    stages: list[Any],
    cur: int,
    layer_type: str,
    is_cls: bool,
) -> pathlib.Path:
    from torch import nn

    extra = {
        "model_type": "resnet",
        "layer_type": layer_type,
        "hidden_act": str(getattr(cfg, "hidden_act", "relu")).lower(),
        "hidden_sizes": [int(x) for x in getattr(cfg, "hidden_sizes", [])],
        "depths": [int(x) for x in getattr(cfg, "depths", [])],
        "embedding_size": int(getattr(cfg, "embedding_size", 64)),
        "is_classifier": int(is_cls),
        "num_labels": int(getattr(cfg, "num_labels", 0)),
    }
    if is_cls:
        cls_layers = list(model.classifier) if isinstance(model.classifier, nn.Sequential) else [model.classifier]
        fc = next((m for m in cls_layers if isinstance(m, nn.Linear)), None)
        if fc is None:
            raise ValueError("ResNetForImageClassification classifier has no nn.Linear head")
        g.gap(cur, 1)
        g.linear(1, 2, fc)
        _verify_cnn_contract(model, cfg, stages, g._used_params, "ResNet")
        return g.finalize(2, int(fc.out_features), out_is_spatial=False, extra_config=extra)

    _verify_cnn_contract(model, cfg, stages, g._used_params, "ResNet")
    out_c = int(cfg.hidden_sizes[-1])
    return g.finalize(cur, out_c, out_is_spatial=True, extra_config=extra)


def pack_hf_resnet(model: Any, tfw_path: str | pathlib.Path, *, round_keep_sums: bool = True, check_gamma_fp16: bool = False) -> pathlib.Path:
    """Pack a Hugging Face ``ResNetForImageClassification`` or ``ResNetModel`` into `.tfw`."""
    cfg, layer_type, num_channels, act, is_cls, backbone = _validate_hf_resnet(model)
    g = CnnGraphPacker(tfw_path, in_c=num_channels, arch="hf_resnet", round_keep_sums=round_keep_sums, check_gamma_fp16=check_gamma_fp16)
    _pack_resnet_stem(g, backbone, act)

    stages = list(backbone.encoder.stages)
    if not stages:
        raise ValueError("ResNet encoder has no stages")
    cur = 0
    for stage in stages:
        for blk in stage.layers:
            cur = _pack_resnet_block(g, cur, blk, act)
    return _finalize_hf_resnet(model, cfg, g, stages, cur, layer_type, is_cls)


def _pack_convnext_block(g: CnnGraphPacker, cur: int, blk: Any, act: int) -> int:
    from torch import nn

    if hasattr(blk, "grn"):
        raise ValueError("ConvNeXtV2 GRN layers are not supported by hf_convnext packer")
    dw = getattr(blk, "dwconv", None)
    ln = getattr(blk, "layernorm", None)
    pw1 = getattr(blk, "pwconv1", None)
    pw2 = getattr(blk, "pwconv2", None)
    if not isinstance(dw, nn.Conv2d) or ln is None or not isinstance(pw1, nn.Linear) or not isinstance(pw2, nn.Linear):
        raise ValueError("ConvNextLayer missing expected dwconv/layernorm/pwconv1/pwconv2 modules")
    gamma = getattr(blk, "layer_scale_parameter", None)
    g.conv2d(cur, 2, dw)
    g.layernorm(2, 3, ln)
    g.pointwise_linear(3, 2, pw1, act=act)
    # Write pw2 in place into `cur` so cuBLASLt fuses bias + folded LayerScale + residual (beta=1.0).
    g.pointwise_linear(2, cur, pw2, act=ACT_NONE, gamma=gamma, res=cur)
    return cur


def _pack_convnext_stages(g: CnnGraphPacker, stages: list[Any], act: int) -> int:
    from torch import nn

    cur = 0
    for stage in stages:
        ds = getattr(stage, "downsampling_layer", None)
        # A stage without downsampling holds None, Identity or an empty ModuleList, depending on the transformers version.
        ds_layers = [] if ds is None or isinstance(ds, nn.Identity) else list(ds)
        if ds_layers:
            if len(ds_layers) != 2 or not isinstance(ds_layers[1], nn.Conv2d):
                raise ValueError("Unsupported ConvNeXt downsampling_layer structure")
            g.layernorm(cur, 2, ds_layers[0])
            nxt = 1 - cur
            g.conv2d(2, nxt, ds_layers[1])
            cur = nxt
        for blk in stage.layers:
            cur = _pack_convnext_block(g, cur, blk, act)
    return cur


def _finalize_hf_convnext(
    model: Any,
    cfg: Any,
    backbone: Any,
    g: CnnGraphPacker,
    stages: list[Any],
    cur: int,
    is_cls: bool,
) -> pathlib.Path:
    from torch import nn

    extra = {
        "model_type": "convnext",
        "hidden_act": str(getattr(cfg, "hidden_act", "gelu")).lower(),
        "hidden_sizes": [int(x) for x in getattr(cfg, "hidden_sizes", [])],
        "depths": [int(x) for x in getattr(cfg, "depths", [])],
        "patch_size": int(getattr(cfg, "patch_size", 4)),
        "layer_norm_eps": float(getattr(cfg, "layer_norm_eps", 1e-6)),
        "is_classifier": int(is_cls),
        "num_labels": int(getattr(cfg, "num_labels", 0)),
    }
    if is_cls:
        fc = model.classifier
        if not isinstance(fc, nn.Linear):
            raise ValueError("ConvNextForImageClassification classifier is not nn.Linear")
        g.gap(cur, 2)
        g.layernorm(2, 3, backbone.layernorm)
        g.linear(3, 2, fc)
        _verify_cnn_contract(model, cfg, stages, g._used_params, "ConvNeXt")
        return g.finalize(2, int(fc.out_features), out_is_spatial=False, extra_config=extra)

    if hasattr(backbone, "layernorm"):
        g._mark(backbone.layernorm)
    _verify_cnn_contract(model, cfg, stages, g._used_params, "ConvNeXt")
    out_c = int(cfg.hidden_sizes[-1])
    return g.finalize(cur, out_c, out_is_spatial=True, extra_config=extra)


def pack_hf_convnext(model: Any, tfw_path: str | pathlib.Path, *, round_keep_sums: bool = True, check_gamma_fp16: bool = False) -> pathlib.Path:
    """Pack a Hugging Face ``ConvNextForImageClassification`` or ``ConvNextModel`` into `.tfw`."""
    cfg = getattr(model, "config", None)
    if cfg is None or getattr(cfg, "model_type", None) != "convnext":
        raise ValueError(f"Unsupported ConvNeXt config model_type={getattr(cfg, 'model_type', None)!r}")
    num_channels = int(getattr(cfg, "num_channels", 3))
    if num_channels <= 0:
        raise ValueError(f"Invalid num_channels={num_channels}")
    act = _resolve_hf_act(getattr(cfg, "hidden_act", "gelu"))

    is_cls = hasattr(model, "convnext") and hasattr(model, "classifier")
    backbone = model.convnext if is_cls else model
    if not (hasattr(backbone, "embeddings") and hasattr(backbone, "encoder")):
        raise ValueError("Model does not expose ConvNeXt embeddings/encoder")

    g = CnnGraphPacker(tfw_path, in_c=num_channels, arch="hf_convnext", round_keep_sums=round_keep_sums, check_gamma_fp16=check_gamma_fp16)
    g.conv2d(0, 1, backbone.embeddings.patch_embeddings)
    g.layernorm(1, 0, backbone.embeddings.layernorm)

    stages = list(backbone.encoder.stages)
    if not stages:
        raise ValueError("ConvNeXt encoder has no stages")
    cur = _pack_convnext_stages(g, stages, act)
    return _finalize_hf_convnext(model, cfg, backbone, g, stages, cur, is_cls)


def _timm_act(act_mod: Any) -> int:
    from torch import nn

    if act_mod is None or isinstance(act_mod, nn.Identity):
        return ACT_NONE
    name = type(act_mod).__name__.lower()
    mapping = {
        "relu": ACT_RELU,
        "silu": ACT_SILU,
        "swish": ACT_SILU,
        "gelu": ACT_GELU,
        "relu6": ACT_RELU6,
        "hardswish": ACT_HARDSWISH,
        "hardsigmoid": ACT_HARDSIGMOID,
        "sigmoid": ACT_SIGMOID,
        "leakyrelu": ACT_LEAKY_RELU,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported timm CNN activation {type(act_mod).__name__!r}")
    return mapping[name]


def _is_same_pad_conv(conv: Any) -> bool:
    return type(conv).__name__ == "Conv2dSame"


def _pack_timm_se(g: CnnGraphPacker, in0: int, out: int, se: Any) -> int:
    from torch import nn

    if se is None or isinstance(se, nn.Identity):
        return in0
    if type(se).__name__ != "SqueezeExcite":
        raise ValueError(f"Unsupported timm SE module {type(se).__name__!r}")
    act1 = _timm_act(getattr(se, "act1", None))
    gate_act = _timm_act(getattr(se, "gate", None))
    return g.se_block(in0, out, se.conv_reduce, se.conv_expand, act1=act1, gate_act=gate_act)


def _pack_timm_efficientnet_block(g: CnnGraphPacker, cur: int, blk: Any) -> int:
    from torch import nn

    cls_name = type(blk).__name__
    if type(getattr(blk, "aa", nn.Identity())) is not nn.Identity:
        raise ValueError(f"Unsupported anti-aliasing layer in {cls_name}")
    if getattr(blk, "conv_s2d", None) is not None:
        raise ValueError(f"Unsupported conv_s2d in {cls_name}")
    has_skip = bool(getattr(blk, "has_skip", False))
    nxt = 1 - cur
    if cls_name == "ConvBnAct":
        act1 = _timm_act(getattr(blk.bn1, "act", None))
        g.conv2d(
            cur,
            nxt,
            blk.conv,
            blk.bn1,
            act=act1,
            res=(cur if has_skip else -1),
            same_pad=_is_same_pad_conv(blk.conv),
        )
        return nxt
    if cls_name == "EdgeResidual":
        act1 = _timm_act(getattr(blk.bn1, "act", None))
        act2 = _timm_act(getattr(blk.bn2, "act", None))
        g.conv2d(cur, 2, blk.conv_exp, blk.bn1, act=act1, same_pad=_is_same_pad_conv(blk.conv_exp))
        mid = _pack_timm_se(g, 2, 3, getattr(blk, "se", None))
        g.conv2d(
            mid,
            nxt,
            blk.conv_pwl,
            blk.bn2,
            act=act2,
            res=(cur if has_skip else -1),
            same_pad=_is_same_pad_conv(blk.conv_pwl),
        )
        return nxt
    if cls_name == "InvertedResidual":
        act1 = _timm_act(getattr(blk.bn1, "act", None))
        act2 = _timm_act(getattr(blk.bn2, "act", None))
        act3 = _timm_act(getattr(blk.bn3, "act", None))
        g.conv2d(cur, 2, blk.conv_pw, blk.bn1, act=act1, same_pad=_is_same_pad_conv(blk.conv_pw))
        g.conv2d(2, 3, blk.conv_dw, blk.bn2, act=act2, same_pad=_is_same_pad_conv(blk.conv_dw))
        mid = _pack_timm_se(g, 3, 2, getattr(blk, "se", None))
        g.conv2d(
            mid,
            nxt,
            blk.conv_pwl,
            blk.bn3,
            act=act3,
            res=(cur if has_skip else -1),
            same_pad=_is_same_pad_conv(blk.conv_pwl),
        )
        return nxt
    raise ValueError(f"Unsupported timm EfficientNet block {cls_name!r}")


def pack_timm_efficientnet(
    model: Any,
    tfw_path: str | pathlib.Path,
    *,
    round_keep_sums: bool = True,
    check_gamma_fp16: bool = False,
) -> pathlib.Path:
    """Pack a timm ``EfficientNet`` (e.g. ``tf_efficientnetv2_s``) into `.tfw`."""
    from torch import nn

    if type(model).__name__ != "EfficientNet" or type(model).__module__ != "timm.models.efficientnet":
        raise ValueError(f"Unsupported timm CNN class {type(model).__module__}.{type(model).__name__}")
    for attr, expected in (
        ("conv_stem", nn.Conv2d),
        ("bn1", nn.BatchNorm2d),
        ("conv_head", nn.Conv2d),
        ("bn2", nn.BatchNorm2d),
        ("classifier", nn.Linear),
    ):
        val = getattr(model, attr, None)
        if not isinstance(val, expected):
            raise TypeError(f"Unsupported timm EfficientNet {attr}: {type(val).__name__!r}")
    gp = getattr(model, "global_pool", None)
    pool_type = getattr(gp, "pool_type", None) or getattr(getattr(gp, "pool", None), "pool_type", None)
    if pool_type != "avg":
        raise ValueError(f"Unsupported timm EfficientNet global_pool type {pool_type!r}")
    fc = model.classifier

    in_c = int(model.conv_stem.in_channels)
    g = CnnGraphPacker(
        tfw_path,
        in_c=in_c,
        arch="timm_efficientnet",
        fold=False,
        round_keep_sums=round_keep_sums,
        check_gamma_fp16=check_gamma_fp16,
    )
    stem_act = _timm_act(getattr(model.bn1, "act", None))
    g.conv2d(0, 1, model.conv_stem, model.bn1, act=stem_act, same_pad=_is_same_pad_conv(model.conv_stem))
    cur = 1
    for stage in model.blocks:
        for blk in stage:
            cur = _pack_timm_efficientnet_block(g, cur, blk)

    head_act = _timm_act(getattr(model.bn2, "act", None))
    g.conv2d(cur, 2, model.conv_head, model.bn2, act=head_act, same_pad=_is_same_pad_conv(model.conv_head))
    g.gap(2, 3)
    g.linear(3, 2, fc)
    extra = {
        "model_type": "timm_efficientnet",
        "is_classifier": 1,
        "num_labels": int(fc.out_features),
        "architecture": str(getattr(model, "default_cfg", {}).get("architecture", "")),
    }
    return g.finalize(2, int(fc.out_features), out_is_spatial=False, extra_config=extra)


def pack_hf_cnn(
    model: Any,
    tfw_path: str | pathlib.Path,
    *,
    round_keep_sums: bool = True,
    check_gamma_fp16: bool = False,
) -> pathlib.Path:
    """Dispatch Hugging Face ResNet / ConvNeXt and timm EfficientNet packing with fail-closed validation (W6)."""
    if type(model).__name__ == "EfficientNet" and type(model).__module__ == "timm.models.efficientnet":
        return pack_timm_efficientnet(
            model, tfw_path, round_keep_sums=round_keep_sums, check_gamma_fp16=check_gamma_fp16
        )
    cfg = getattr(model, "config", None)
    mtype = getattr(cfg, "model_type", None)
    if mtype == "resnet":
        return pack_hf_resnet(
            model, tfw_path, round_keep_sums=round_keep_sums, check_gamma_fp16=check_gamma_fp16
        )
    if mtype == "convnext":
        return pack_hf_convnext(
            model, tfw_path, round_keep_sums=round_keep_sums, check_gamma_fp16=check_gamma_fp16
        )
    raise ValueError(f"Unsupported HF CNN model_type={mtype!r}")
