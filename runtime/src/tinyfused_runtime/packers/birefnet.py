# SPDX-License-Identifier: MIT
"""Weight packer for tinyfused Bare-CUDA & Bare-Metal BiRefNet-general (MIT).

Produces the EXACT SAME `.tfw` + `.tfw.json` binary format shared across Metal & CUDA engines!
Reads rembg's `birefnet-general.onnx` (973 MB fp32) and writes a single 16 KB page-aligned
binary file (.tfw, 441.84 MB) + JSON offset index (.tfw.json):
  1. Folds all 20 BatchNormalization nodes in ASPPDeformable in FP64.
  2. Compresses all 24 Swin-L relative position bias tensors [H, 144, 144] into
     bit-exact [H, 529] (23x23) float32 tables (max_diff = 0.0).
  3. Combines each DCNv2 branch's offset_conv (2*K) + modulator_conv (K) into one 3*K conv.
  4. Stores Linear / 1x1 weights in NN [K, N] layout, multi-tap Conv2d in tap-major NN
     [kh*kw, C_in, C_out_pad8], and DCNv2 regular_conv in [K, 64, 256].
  5. Splits final conv_out1.0 [1, 240] into p1 [192] + ipt1 [48] float32 vectors for
     algebraic bilinear-dot fusion (eliminating 905 MB of 1024^2 DRAM traffic!).
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any, Dict, Tuple

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime import _birefnet

from ._tfw import atomic_tfw_output, atomic_write_text

from . import _onnx_pb

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "v3_nn_all"

ALIGN = 256
PAGE_SIZE = 16384


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    bf16 = ((u32 + rounding_bias) >> 16).astype(np.uint16)
    return np.ascontiguousarray(bf16)


def _modpath(node_name: str) -> str:
    parts = node_name.strip("/").split("/")[:-1]
    out: list[str] = []
    for p in parts:
        if out and p.startswith(out[-1].split(".")[-1] + "."):
            p = p[len(out[-1].split(".")[-1]) + 1 :]
        out.append(p)
    return ".".join(out)


def find_default_onnx() -> str:
    candidates = [
        # upstream cache: rembg's model directory, only read
        pathlib.Path.home()
        / ".rembg"
        / "models"
        / "birefnet-general"
        / "birefnet-general.onnx",
        pathlib.Path.home()
        / ".u2net"
        / "models"
        / "birefnet-general"
        / "birefnet-general.onnx",
        pathlib.Path.home() / ".u2net" / "birefnet-general.onnx",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return str(candidates[0])


def _extract_onnx_consts(g: Any) -> Dict[str, Any]:
    consts: Dict[str, Any] = {}
    for n in g.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    consts[n.output[0]] = a.value
    return consts


def _extract_onnx_conv(
    n: Any,
    inits: Dict[str, np.ndarray],
    W: Dict[str, np.ndarray],
    conv_of_output: Dict[str, str],
    seen: set[str],
) -> None:
    if len(n.input) <= 1 or n.input[1] not in inits:
        return
    wn = n.input[1]
    if wn in seen:
        return
    seen.add(wn)
    has_named_weight = not wn.startswith("onnx::") and wn.endswith(".weight")
    key = wn[: -len(".weight")] if has_named_weight else _modpath(n.name)
    W[key + ".weight"] = inits[wn].transpose(0, 2, 3, 1).astype(np.float32)
    if len(n.input) > 2 and n.input[2] in inits:
        W[key + ".bias"] = inits[n.input[2]].astype(np.float32).reshape(-1)
    conv_of_output[n.output[0]] = key


def _extract_onnx_rel_add(
    n: Any, inits: Dict[str, np.ndarray], rel: Dict[str, np.ndarray]
) -> None:
    for x in n.input:
        if x in inits and inits[x].ndim == 4:
            rel.setdefault(_modpath(n.name)[: -len(".attn")], inits[x][0].astype(np.float32))


def _extract_onnx_weights(
    g: Any, inits: Dict[str, np.ndarray]
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, str], set[str]]:
    W: Dict[str, np.ndarray] = {
        k: v.astype(np.float32)
        for k, v in inits.items()
        if not k.startswith("onnx::") and v.ndim <= 2 and ".bn." not in k
    }
    rel: Dict[str, np.ndarray] = {}
    conv_of_output: Dict[str, str] = {}
    seen: set[str] = set()
    for n in g.node:
        if n.op_type == "Conv":
            _extract_onnx_conv(n, inits, W, conv_of_output, seen)
        elif n.op_type == "MatMul" and n.input[1] in inits:
            wn = n.input[1]
            if wn not in seen:
                seen.add(wn)
                W[_modpath(n.name) + ".weight"] = inits[wn].T.astype(np.float32).copy()
        elif n.op_type == "Add" and n.name.endswith("/attn/Add"):
            _extract_onnx_rel_add(n, inits, rel)
    return W, rel, conv_of_output, seen


def _fold_onnx_batchnorms(
    g: Any,
    inits: Dict[str, np.ndarray],
    consts: Dict[str, Any],
    producer: Dict[str, Any],
    W: Dict[str, np.ndarray],
    conv_of_output: Dict[str, str],
    seen: set[str],
) -> int:
    n_folded = 0
    for n in g.node:
        if n.op_type != "BatchNormalization":
            continue
        x, sc, b, mu, var = n.input[:5]
        if sc in seen:
            continue
        seen.add(sc)
        eps = next((a.value for a in n.attribute if a.name == "epsilon"), 1e-5)
        extra: Any = 0.0
        p = producer[x]
        if p.op_type == "Add":
            cin = [i for i in p.input if i in consts or i in inits]
            if cin:
                extra = np.asarray(consts.get(cin[0], inits.get(cin[0])), np.float64).reshape(-1)
            p = producer[[i for i in p.input if i not in cin][0]]
        if p.output[0] not in conv_of_output:
            raise RuntimeError(f"BN {n.name}: producer {p.name} ({p.op_type}) is not a mapped Conv")
        key = conv_of_output[p.output[0]]
        s = inits[sc].astype(np.float64) / np.sqrt(inits[var].astype(np.float64) + eps)
        w = W[key + ".weight"].astype(np.float64)
        b0 = W.get(key + ".bias", np.zeros(w.shape[0], np.float64)).astype(np.float64)
        W[key + ".weight"] = (w * s[:, None, None, None]).astype(np.float32)
        W[key + ".bias"] = ((b0 + extra - inits[mu].astype(np.float64)) * s + inits[b].astype(np.float64)).astype(np.float32)
        n_folded += 1
    return n_folded


def load_onnx_folded(
    onnx_path: str,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Parse birefnet-general.onnx, folding all 20 ASPP BatchNorms in FP64."""
    g = _onnx_pb.load_graph(onnx_path)
    inits = g.initializer
    consts = _extract_onnx_consts(g)
    producer = {o: n for n in g.node for o in n.output}
    W, rel, conv_of_output, seen = _extract_onnx_weights(g, inits)
    n_folded = _fold_onnx_batchnorms(g, inits, consts, producer, W, conv_of_output, seen)
    if n_folded != 20:
        raise RuntimeError(f"Expected 20 folded BatchNorms, got {n_folded}")
    del g
    return W, rel


def _extract_rpb_table(rel_144: np.ndarray) -> np.ndarray:
    ws = 12
    coords = np.stack(np.meshgrid(np.arange(ws), np.arange(ws), indexing="ij"))
    flat = coords.reshape(2, -1)
    rel_coords = flat[:, :, None] - flat[:, None, :]
    rel_idx = (rel_coords[0] + ws - 1) * (2 * ws - 1) + (rel_coords[1] + ws - 1)
    H = rel_144.shape[0]
    tbl = np.zeros((H, 529), dtype=np.float32)
    for idx_val in range(529):
        pos = np.argwhere(rel_idx == idx_val)[0]
        tbl[:, idx_val] = rel_144[:, pos[0], pos[1]]
    max_err = float(np.max(np.abs(rel_144 - tbl[:, rel_idx])))
    if max_err > 1e-6:
        raise RuntimeError(f"RPB 23x23 compression error too large: {max_err}")
    return np.ascontiguousarray(tbl, dtype=np.float32)


class _BiRefNetBuilder:
    def __init__(self, precision: str) -> None:
        self.precision = precision
        self.chunks: list[bytes] = []
        self.offsets: Dict[str, int] = {}
        self.shapes: Dict[str, list[int]] = {}
        self.dtypes: Dict[str, str] = {}
        self.cursor = 0

    def add_tensor(self, name: str, arr: np.ndarray, dtype_tag: str) -> None:
        raw = np.ascontiguousarray(arr).tobytes()
        pad = (ALIGN - (self.cursor % ALIGN)) % ALIGN
        if pad:
            self.chunks.append(b"\x00" * pad)
            self.cursor += pad
        self.offsets[name] = self.cursor
        self.shapes[name] = list(arr.shape)
        self.dtypes[name] = dtype_tag
        self.chunks.append(raw)
        self.cursor += len(raw)

    def add_f32(self, name: str, arr: np.ndarray) -> None:
        self.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32), "f32")

    def add_lowp(self, name: str, arr: np.ndarray) -> None:
        lowp = (
            _f32_to_bf16_u16(arr)
            if self.precision == "bf16"
            else np.ascontiguousarray(arr, dtype=np.float16)
        )
        self.add_tensor(name, lowp, self.precision)

    def add_linear(self, name: str, w_nk: np.ndarray) -> None:
        self.add_lowp(name, np.ascontiguousarray(w_nk.T))

    def add_conv_tapmajor(
        self, name: str, w_ohwi: np.ndarray, b: np.ndarray | None
    ) -> None:
        co, kh, kw, ci = w_ohwi.shape
        if kh == 1 and kw == 1:
            self.add_linear(name + ".w", w_ohwi.reshape(co, ci))
        else:
            co_pad = ((co + 7) // 8) * 8
            wt = np.ascontiguousarray(
                w_ohwi.reshape(co, kh * kw, ci).transpose(1, 2, 0)
            )
            if co_pad != co:
                wt = np.pad(wt, ((0, 0), (0, 0), (0, co_pad - co)), mode="constant")
            self.add_lowp(name + ".w", wt)
        if b is not None:
            self.add_f32(name + ".b", b.reshape(-1))


def _pack_birefnet_swin(
    b: _BiRefNetBuilder, W: Dict[str, np.ndarray], rel: Dict[str, np.ndarray]
) -> None:
    b.add_f32("bb.patch_embed.proj.w", W["bb.patch_embed.proj.weight"].reshape(192, 48))
    b.add_f32("bb.patch_embed.proj.b", W["bb.patch_embed.proj.bias"])
    b.add_f32("bb.patch_embed.norm.w", W["bb.patch_embed.norm.weight"])
    b.add_f32("bb.patch_embed.norm.b", W["bb.patch_embed.norm.bias"])

    for i, d in enumerate((2, 2, 18, 2)):
        for j in range(d):
            p = f"bb.layers.{i}.blocks.{j}"
            b.add_f32(p + ".norm1.w", W[p + ".norm1.weight"])
            b.add_f32(p + ".norm1.b", W[p + ".norm1.bias"])
            b.add_linear(p + ".qkv.w", W[p + ".attn.qkv.weight"])
            b.add_f32(p + ".qkv.b", W[p + ".attn.qkv.bias"])
            b.add_f32(p + ".rpb", _extract_rpb_table(rel[p]))
            b.add_linear(p + ".proj.w", W[p + ".attn.proj.weight"])
            b.add_f32(p + ".proj.b", W[p + ".attn.proj.bias"])
            b.add_f32(p + ".norm2.w", W[p + ".norm2.weight"])
            b.add_f32(p + ".norm2.b", W[p + ".norm2.bias"])
            b.add_linear(p + ".fc1.w", W[p + ".mlp.fc1.weight"])
            b.add_f32(p + ".fc1.b", W[p + ".mlp.fc1.bias"])
            b.add_linear(p + ".fc2.w", W[p + ".mlp.fc2.weight"])
            b.add_f32(p + ".fc2.b", W[p + ".mlp.fc2.bias"])
        b.add_f32(f"bb.norm{i}.w", W[f"bb.norm{i}.weight"])
        b.add_f32(f"bb.norm{i}.b", W[f"bb.norm{i}.bias"])
        if i < 3:
            ds = f"bb.layers.{i}.downsample"
            b.add_f32(ds + ".norm.w", W[ds + ".norm.weight"])
            b.add_f32(ds + ".norm.b", W[ds + ".norm.bias"])
            b.add_linear(ds + ".red.w", W[ds + ".reduction.weight"])


def _pack_birefnet_dec_blocks(b: _BiRefNetBuilder, W: Dict[str, np.ndarray]) -> None:
    dec_blocks = (
        "squeeze_module.0",
        "decoder.decoder_block4",
        "decoder.decoder_block3",
        "decoder.decoder_block2",
        "decoder.decoder_block1",
    )
    branches = (
        ("aspp1", 1),
        ("aspp_deforms.0", 1),
        ("aspp_deforms.1", 3),
        ("aspp_deforms.2", 7),
    )
    for blk in dec_blocks:
        b.add_conv_tapmajor(
            blk + ".conv_in", W[blk + ".conv_in.weight"], W[blk + ".conv_in.bias"]
        )
        for bname, k in branches:
            bp = f"{blk}.dec_att.{bname}.atrous_conv"
            w_om = np.concatenate(
                [W[bp + ".offset_conv.weight"], W[bp + ".modulator_conv.weight"]],
                axis=0,
            )
            b_om = np.concatenate(
                [W[bp + ".offset_conv.bias"], W[bp + ".modulator_conv.bias"]], axis=0
            )
            if k == 1:
                b.add_f32(bp + ".off_mod.w", w_om.reshape(3, 64))
                b.add_f32(bp + ".off_mod.b", b_om)
            else:
                b.add_conv_tapmajor(bp + ".off_mod", w_om, b_om)
            w_reg = W[bp + ".regular_conv.weight"]
            wt_reg = np.ascontiguousarray(
                w_reg.reshape(256, k * k, 64).transpose(1, 2, 0)
            )
            b.add_lowp(bp + ".reg.w", wt_reg)
            b.add_f32(bp + ".reg.b", W[bp + ".regular_conv.bias"])
        b.add_f32(
            blk + ".dec_att.gap.w",
            W[blk + ".dec_att.global_avg_pool.1.weight"].reshape(256, 64),
        )
        b.add_f32(blk + ".dec_att.gap.b", W[blk + ".dec_att.global_avg_pool.1.bias"])
        b.add_conv_tapmajor(
            blk + ".dec_att.conv1",
            W[blk + ".dec_att.conv1.weight"],
            W[blk + ".dec_att.conv1.bias"],
        )
        b.add_conv_tapmajor(
            blk + ".conv_out", W[blk + ".conv_out.weight"], W[blk + ".conv_out.bias"]
        )


def _pack_birefnet_tail(b: _BiRefNetBuilder, W: Dict[str, np.ndarray]) -> None:
    for idx in (4, 3, 2):
        lp = f"decoder.lateral_block{idx}.conv"
        b.add_conv_tapmajor(lp, W[lp + ".weight"], W[lp + ".bias"])
    for idx in (4, 3, 2):
        gp = f"decoder.gdt_convs_{idx}.0"
        b.add_conv_tapmajor(gp, W[gp + ".weight"], W[gp + ".bias"])
        ap = f"decoder.gdt_convs_attn_{idx}.0"
        b.add_f32(ap + ".w", W[ap + ".weight"].reshape(16))
        b.add_f32(ap + ".b", W[ap + ".bias"].reshape(1))

    for idx in (5, 4, 3, 2, 1):
        ip = f"decoder.ipt_blk{idx}"
        if idx == 1:
            b.add_f32(ip + ".conv1.w", W[ip + ".conv1.weight"].reshape(64, 27))
            b.add_f32(ip + ".conv1.b", W[ip + ".conv1.bias"])
        else:
            b.add_conv_tapmajor(
                ip + ".conv1", W[ip + ".conv1.weight"], W[ip + ".conv1.bias"]
            )
        b.add_conv_tapmajor(
            ip + ".conv_out", W[ip + ".conv_out.weight"], W[ip + ".conv_out.bias"]
        )

    co = (
        "decoder.conv_out1.0"
        if "decoder.conv_out1.0.weight" in W
        else "decoder.conv_out1"
    )
    w_out = W[co + ".weight"].reshape(240)
    b_out = W[co + ".bias"].reshape(1)
    b.add_f32("decoder.conv_out1.w_p1", w_out[:192])
    b.add_f32("decoder.conv_out1.w_ipt1", w_out[192:])
    b.add_f32("decoder.conv_out1.b", b_out)


def pack_birefnet_weights(
    onnx_path: str | pathlib.Path,
    out_path: str | pathlib.Path,
    precision: str = "fp16",
    force: bool = False,
) -> pathlib.Path:
    if precision not in ("bf16", "fp16"):
        raise ValueError(f"Unsupported precision={precision!r}")
    onnx_p = pathlib.Path(onnx_path)
    out_p = pathlib.Path(out_path)
    idx_p = pathlib.Path(str(out_p) + ".json")

    sig = _birefnet.signature(onnx_p, precision, PACK_VERSION)
    if not force and _birefnet.reusable(out_p, idx_p, sig, precision):
        return out_p

    W, rel = load_onnx_folded(str(onnx_p))
    out_p.parent.mkdir(parents=True, exist_ok=True)

    b = _BiRefNetBuilder(precision)
    _pack_birefnet_swin(b, W, rel)
    _pack_birefnet_dec_blocks(b, W)
    _pack_birefnet_tail(b, W)

    page_pad = (PAGE_SIZE - (b.cursor % PAGE_SIZE)) % PAGE_SIZE
    if page_pad:
        b.chunks.append(b"\x00" * page_pad)
        b.cursor += page_pad

    with atomic_tfw_output(out_p) as f:
        for c in b.chunks:
            f.write(c)

    meta = {
        "sig": sig,
        "precision": precision,
        "total_bytes": b.cursor,
        "n_tensors": len(b.offsets),
        "offsets": b.offsets,
        "shapes": b.shapes,
        "dtypes": b.dtypes,
    }
    atomic_write_text(idx_p, json.dumps(meta, indent=1))
    return out_p


def main(
    default_precision: str = "fp16",
    default_onnx: str | None = None,
    pack_fn: Any = None,
) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--onnx", default=find_default_onnx() if default_onnx is None else default_onnx
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--precision", choices=("bf16", "fp16"), default=default_precision)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    packer = pack_birefnet_weights if pack_fn is None else pack_fn
    p = packer(args.onnx, args.out, precision=args.precision, force=args.force)
    meta = json.loads(pathlib.Path(str(p) + ".json").read_text(encoding="utf-8"))
    print(
        f"Packed {p} ({meta['total_bytes'] / 1e6:.2f} MB, {meta['n_tensors']} tensors, precision={meta['precision']})"
    )


if __name__ == "__main__":
    main()
