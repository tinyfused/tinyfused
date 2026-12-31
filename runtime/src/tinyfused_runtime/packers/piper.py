# SPDX-License-Identifier: MIT
"""Pure ONNX-to-.tfw weight packer for tinyfused Bare-CUDA Piper TTS (VITS HiFi-GAN).

Produces the EXACT SAME 256B-aligned `.tfw` + `.tfw.json` binary format as tinyfused Metal Piper!
Reads a Piper .onnx model graph + .onnx.json config using `numpy` (ZERO onnx/PyTorch/ORT!).
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._common import ChunkedTfwWriter as TfwWriter

from . import _onnx_pb

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "piper_tfw_v4"

ALIGN = 256
PAGE_SIZE = 16384


def _pad_c(c: int, mult: int = 32) -> int:
    return ((c + mult - 1) // mult) * mult


def _pack_conv1d(w_oik: np.ndarray, *, dtype: Any = np.float32) -> np.ndarray:
    c_out, c_in, k = w_oik.shape
    c_in_pad = _pad_c(c_in, 32)
    w_koi = np.transpose(w_oik, (2, 0, 1)).astype(dtype, copy=False)
    if c_in_pad != c_in:
        padded = np.zeros((k, c_out, c_in_pad), dtype=dtype)
        padded[:, :, :c_in] = w_koi
        return np.ascontiguousarray(padded)
    return np.ascontiguousarray(w_koi)


def _pack_conv_transpose1d(w_iok: np.ndarray, *, dtype: Any = np.float32) -> np.ndarray:
    c_in, c_out, k = w_iok.shape
    w_koi = np.transpose(w_iok, (2, 1, 0)).reshape(k * c_out, c_in)
    return np.ascontiguousarray(w_koi.astype(dtype))


def _pack_conv1d_f16(w_oik: np.ndarray) -> np.ndarray:
    return _pack_conv1d(w_oik, dtype=np.float16)


def _pack_conv_transpose1d_f16(w_iok: np.ndarray) -> np.ndarray:
    return _pack_conv_transpose1d(w_iok, dtype=np.float16)


def _get_attrs(node: Any) -> dict[str, Any]:
    kinds = (_onnx_pb.INTS, _onnx_pb.INT, _onnx_pb.FLOAT)
    return {a.name: a.value for a in node.attribute if a.type in kinds}


class _PiperGraph:
    """Thin indexed view over an ONNX graph for Piper weight packing."""

    def __init__(self, g: Any) -> None:
        self.g = g
        self.inits: dict[str, np.ndarray] = {
            name: arr.astype(np.float32, copy=False)
            for name, arr in g.initializer.items()
            if arr.dtype in (np.float32, np.float16, np.float64)
        }
        self.node_by_name: dict[str, Any] = {n.name: n for n in g.node if n.name}
        self.producers = {out: n for n in g.node for out in n.output}

    def constant(self, name: str) -> np.ndarray:
        """Return a stored value, or exp(-stored), which some voices keep as nodes."""
        if name in self.inits:
            return self.inits[name]
        n = self.producers.get(name)
        if n is not None and n.op_type in ("Exp", "Neg", "Identity"):
            x = self.constant(n.input[0])
            return {"Exp": np.exp, "Neg": np.negative}.get(n.op_type, np.asarray)(x)
        raise ValueError(f"{name} is not a constant of the ONNX graph")

    def conv_wb_opt(
        self, node_name: str
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
        n = self.node_by_name[node_name]
        w = self.inits[n.input[1]].astype(np.float32, copy=False)
        b = (
            self.inits[n.input[2]].astype(np.float32, copy=False)
            if len(n.input) > 2 and n.input[2] in self.inits
            else None
        )
        return w, b, _get_attrs(n)

    def conv_wb(self, node_name: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        w, b, attrs = self.conv_wb_opt(node_name)
        if b is None:
            raise ValueError(f"Expected bias initializer on ONNX node {node_name}")
        return w, b, attrs


def _pack_piper_enc_p(wtr: TfwWriter, pg: _PiperGraph) -> dict[str, Any]:
    emb_w = pg.inits[pg.node_by_name["/enc_p/emb/Gather"].input[0]]
    vocab_size, D = int(emb_w.shape[0]), int(emb_w.shape[1])
    wtr.add("enc_p.emb", emb_w.astype(np.float32))

    n_enc_layers = 0
    while f"/enc_p/encoder/attn_layers.{n_enc_layers}/conv_q/Conv" in pg.node_by_name:
        n_enc_layers += 1
    if n_enc_layers <= 0:
        raise ValueError("No enc_p attention layers found in ONNX graph")

    emb_rel_k0 = pg.inits["enc_p.encoder.attn_layers.0.emb_rel_k"]
    head_dim = int(emb_rel_k0.shape[2])
    ffn0_w1, _, _ = pg.conv_wb("/enc_p/encoder/ffn_layers.0/conv_1/Conv")

    for i in range(n_enc_layers):
        wq, bq, _ = pg.conv_wb(f"/enc_p/encoder/attn_layers.{i}/conv_q/Conv")
        wk, bk, _ = pg.conv_wb(f"/enc_p/encoder/attn_layers.{i}/conv_k/Conv")
        wv, bv, _ = pg.conv_wb(f"/enc_p/encoder/attn_layers.{i}/conv_v/Conv")
        wo, bo, _ = pg.conv_wb(f"/enc_p/encoder/attn_layers.{i}/conv_o/Conv")
        wtr.add(f"enc_p.l{i}.qkv_w", np.concatenate([wq[:, :, 0], wk[:, :, 0], wv[:, :, 0]], axis=0).astype(np.float32))
        wtr.add(f"enc_p.l{i}.qkv_b", np.concatenate([bq, bk, bv], axis=0).astype(np.float32))
        wtr.add(f"enc_p.l{i}.o_w", wo[:, :, 0].astype(np.float32))
        wtr.add(f"enc_p.l{i}.o_b", bo.astype(np.float32))
        wtr.add(f"enc_p.l{i}.rel_k", pg.inits[f"enc_p.encoder.attn_layers.{i}.emb_rel_k"][0].astype(np.float32))
        wtr.add(f"enc_p.l{i}.rel_v", pg.inits[f"enc_p.encoder.attn_layers.{i}.emb_rel_v"][0].astype(np.float32))
        for tag, suf in (("ln1", "1"), ("ln2", "2")):
            wtr.add(f"enc_p.l{i}.{tag}_w", pg.inits[f"enc_p.encoder.norm_layers_{suf}.{i}.gamma"].astype(np.float32))
            wtr.add(f"enc_p.l{i}.{tag}_b", pg.inits[f"enc_p.encoder.norm_layers_{suf}.{i}.beta"].astype(np.float32))
        fw1, fb1, _ = pg.conv_wb(f"/enc_p/encoder/ffn_layers.{i}/conv_1/Conv")
        fw2, fb2, _ = pg.conv_wb(f"/enc_p/encoder/ffn_layers.{i}/conv_2/Conv")
        wtr.add(f"enc_p.l{i}.ffn1_w", np.ascontiguousarray(np.transpose(fw1, (2, 0, 1)).astype(np.float32)))
        wtr.add(f"enc_p.l{i}.ffn1_b", fb1.astype(np.float32))
        wtr.add(f"enc_p.l{i}.ffn2_w", np.ascontiguousarray(np.transpose(fw2, (2, 0, 1)).astype(np.float32)))
        wtr.add(f"enc_p.l{i}.ffn2_b", fb2.astype(np.float32))

    pw, pb, _ = pg.conv_wb("/enc_p/proj/Conv")
    wtr.add("enc_p.proj_w", pw[:, :, 0].astype(np.float32))
    wtr.add("enc_p.proj_b", pb.astype(np.float32))
    return {
        "vocab_size": vocab_size,
        "hidden_dim": D,
        "n_enc_layers": n_enc_layers,
        "n_heads": D // head_dim,
        "head_dim": head_dim,
        "window_size": (int(emb_rel_k0.shape[1]) - 1) // 2,
        "ffn_ch": int(ffn0_w1.shape[0]),
        "ffn_k": int(ffn0_w1.shape[2]),
    }


def _pack_piper_dds(
    wtr: TfwWriter, pg: _PiperGraph, node_prefix: str, init_prefix: str, key_prefix: str
) -> int:
    nl = 0
    while f"{node_prefix}/convs_sep.{nl}/Conv" in pg.node_by_name:
        ws, bs, _ = pg.conv_wb(f"{node_prefix}/convs_sep.{nl}/Conv")
        w1, b1, _ = pg.conv_wb(f"{node_prefix}/convs_1x1.{nl}/Conv")
        wtr.add(f"{key_prefix}.l{nl}.sep_w", ws[:, 0, :].astype(np.float32))
        wtr.add(f"{key_prefix}.l{nl}.sep_b", bs.astype(np.float32))
        wtr.add(f"{key_prefix}.l{nl}.ln1_w", pg.inits[f"{init_prefix}.norms_1.{nl}.gamma"].astype(np.float32))
        wtr.add(f"{key_prefix}.l{nl}.ln1_b", pg.inits[f"{init_prefix}.norms_1.{nl}.beta"].astype(np.float32))
        wtr.add(f"{key_prefix}.l{nl}.c1_w", w1[:, :, 0].astype(np.float32))
        wtr.add(f"{key_prefix}.l{nl}.c1_b", b1.astype(np.float32))
        wtr.add(f"{key_prefix}.l{nl}.ln2_w", pg.inits[f"{init_prefix}.norms_2.{nl}.gamma"].astype(np.float32))
        wtr.add(f"{key_prefix}.l{nl}.ln2_b", pg.inits[f"{init_prefix}.norms_2.{nl}.beta"].astype(np.float32))
        nl += 1
    return nl


def _pack_piper_dp(
    wtr: TfwWriter, pg: _PiperGraph, cfg: dict[str, Any], hidden_dim: int
) -> dict[str, Any]:
    if "/dp/pre/Conv" not in pg.node_by_name:
        raise ValueError("Expected StochasticDurationPredictor (/dp/pre/Conv)")
    dp_pre_w, dp_pre_b, _ = pg.conv_wb("/dp/pre/Conv")
    wtr.add("dp.pre_w", dp_pre_w[:, :, 0].astype(np.float32))
    wtr.add("dp.pre_b", dp_pre_b.astype(np.float32))
    dp_dds_layers = _pack_piper_dds(wtr, pg, "/dp/convs", "dp.convs", "dp.dds")
    dp_proj_w, dp_proj_b, _ = pg.conv_wb("/dp/proj/Conv")
    wtr.add("dp.proj_w", dp_proj_w[:, :, 0].astype(np.float32))
    wtr.add("dp.proj_b", dp_proj_b.astype(np.float32))

    has_speakers = "/dp/cond/Conv" in pg.node_by_name
    num_speakers, gin_channels = int(cfg.get("num_speakers", 1)), 0
    if has_speakers:
        emb_g = pg.inits[pg.node_by_name["/emb_g/Gather"].input[0]]
        num_speakers, gin_channels = int(emb_g.shape[0]), int(emb_g.shape[1])
        wtr.add("emb_g", emb_g.astype(np.float32))
        cw, cb, _ = pg.conv_wb_opt("/dp/cond/Conv")
        wtr.add("dp.cond_w", cw[:, :, 0].astype(np.float32))
        wtr.add("dp.cond_b", cb.astype(np.float32) if cb is not None else np.zeros(hidden_dim, dtype=np.float32))

    dp_conv_flows = [
        int(m.group(1))
        for n in pg.g.node
        if (m := re.fullmatch(r"/dp/flows\.(\d+)/pre/Conv", n.name))
    ]
    if not dp_conv_flows:
        raise ValueError("No /dp/flows.*/pre/Conv found")

    dp_num_bins = 10
    for idx_f, orig_f in enumerate(dp_conv_flows):
        fpw, fpb, _ = pg.conv_wb(f"/dp/flows.{orig_f}/pre/Conv")
        wtr.add(f"dp.flow{idx_f}.pre_w", fpw[:, 0, 0].astype(np.float32))
        wtr.add(f"dp.flow{idx_f}.pre_b", fpb.astype(np.float32))
        _pack_piper_dds(wtr, pg, f"/dp/flows.{orig_f}/convs", f"dp.flows.{orig_f}.convs", f"dp.flow{idx_f}.dds")
        fjw, fjb, _ = pg.conv_wb(f"/dp/flows.{orig_f}/proj/Conv")
        dp_num_bins = (int(fjw.shape[0]) + 1) // 3
        wtr.add(f"dp.flow{idx_f}.proj_w", fjw[:, :, 0].astype(np.float32))
        wtr.add(f"dp.flow{idx_f}.proj_b", fjb.astype(np.float32))

    wtr.add("dp.aff_m", pg.inits["dp.flows.0.m"].reshape(-1).astype(np.float32))
    wtr.add("dp.aff_scale", pg.constant(pg.node_by_name["/dp/flows.0/Mul"].input[1]).reshape(-1).astype(np.float32))
    return {
        "dp_dds_layers": dp_dds_layers,
        "dp_n_flows": len(dp_conv_flows),
        "dp_num_bins": dp_num_bins,
        "dp_tail_bound": 5.0,
        "has_speakers": has_speakers,
        "num_speakers": num_speakers,
        "gin_channels": gin_channels,
    }


def _pack_piper_flow(
    wtr: TfwWriter, pg: _PiperGraph, gen_dt: Any, has_speakers: bool
) -> dict[str, Any]:
    flow_indices = [
        int(m.group(1))
        for n in pg.g.node
        if (m := re.fullmatch(r"/flow/flows\.(\d+)/pre/Conv", n.name))
    ]
    if not flow_indices:
        raise ValueError("No /flow/flows.*/pre/Conv found")
    wn_n_layers, wn_k = 0, 5
    for idx_f, orig_f in enumerate(flow_indices):
        pre_w, pre_b, _ = pg.conv_wb(f"/flow/flows.{orig_f}/pre/Conv")
        wtr.add(f"flow.f{idx_f}.pre_w", pre_w[:, :, 0].astype(gen_dt))
        wtr.add(f"flow.f{idx_f}.pre_b", pre_b.astype(np.float32))
        nl = 0
        while f"/flow/flows.{orig_f}/enc/in_layers.{nl}/Conv" in pg.node_by_name:
            iw, ib, _ = pg.conv_wb(f"/flow/flows.{orig_f}/enc/in_layers.{nl}/Conv")
            rw, rb, _ = pg.conv_wb(f"/flow/flows.{orig_f}/enc/res_skip_layers.{nl}/Conv")
            wn_k = int(iw.shape[2])
            wtr.add(f"flow.f{idx_f}.l{nl}.in_w", _pack_conv1d(iw, dtype=gen_dt))
            wtr.add(f"flow.f{idx_f}.l{nl}.in_b", ib.astype(np.float32))
            wtr.add(f"flow.f{idx_f}.l{nl}.rs_w", rw[:, :, 0].astype(gen_dt))
            wtr.add(f"flow.f{idx_f}.l{nl}.rs_b", rb.astype(np.float32))
            nl += 1
        wn_n_layers = nl
        if has_speakers and f"/flow/flows.{orig_f}/enc/cond_layer/Conv" in pg.node_by_name:
            cw, cb, _ = pg.conv_wb(f"/flow/flows.{orig_f}/enc/cond_layer/Conv")
            wtr.add(f"flow.f{idx_f}.cond_w", cw[:, :, 0].astype(np.float32))
            wtr.add(f"flow.f{idx_f}.cond_b", cb.astype(np.float32))
        post_w, post_b, _ = pg.conv_wb(f"/flow/flows.{orig_f}/post/Conv")
        wtr.add(f"flow.f{idx_f}.post_w", post_w[:, :, 0].astype(gen_dt))
        wtr.add(f"flow.f{idx_f}.post_b", post_b.astype(np.float32))
    return {"flow_n_blocks": len(flow_indices), "flow_wn_layers": wn_n_layers, "flow_wn_k": wn_k}


def _pack_piper_resblock(
    wtr: TfwWriter, pg: _PiperGraph, rb: int, gen_dt: Any
) -> dict[str, Any]:
    is_rb1 = f"/dec/resblocks.{rb}/convs1.0/Conv" in pg.node_by_name
    steps: list[dict[str, Any]] = []
    j = 0
    if is_rb1:
        while f"/dec/resblocks.{rb}/convs1.{j}/Conv" in pg.node_by_name:
            w1, b1, a1 = pg.conv_wb(f"/dec/resblocks.{rb}/convs1.{j}/Conv")
            w2, b2, a2 = pg.conv_wb(f"/dec/resblocks.{rb}/convs2.{j}/Conv")
            wtr.add(f"dec.rb{rb}.c1_{j}.w", _pack_conv1d(w1, dtype=gen_dt))
            wtr.add(f"dec.rb{rb}.c1_{j}.b", b1.astype(np.float32))
            wtr.add(f"dec.rb{rb}.c2_{j}.w", _pack_conv1d(w2, dtype=gen_dt))
            wtr.add(f"dec.rb{rb}.c2_{j}.b", b2.astype(np.float32))
            steps.append({
                "k": int(w1.shape[2]), "d1": int(a1["dilations"][0]), "p1": int(a1["pads"][0]),
                "d2": int(a2["dilations"][0]), "p2": int(a2["pads"][0]), "has_c2": True,
            })
            j += 1
    else:
        while f"/dec/resblocks.{rb}/convs.{j}/Conv" in pg.node_by_name:
            w1, b1, a1 = pg.conv_wb(f"/dec/resblocks.{rb}/convs.{j}/Conv")
            wtr.add(f"dec.rb{rb}.c1_{j}.w", _pack_conv1d(w1, dtype=gen_dt))
            wtr.add(f"dec.rb{rb}.c1_{j}.b", b1.astype(np.float32))
            steps.append({
                "k": int(w1.shape[2]), "d1": int(a1["dilations"][0]), "p1": int(a1["pads"][0]),
                "d2": 1, "p2": 0, "has_c2": False,
            })
            j += 1
    return {"is_rb1": is_rb1, "steps": steps}


def _pack_piper_dec(
    wtr: TfwWriter, pg: _PiperGraph, gen_dt: Any, has_speakers: bool
) -> dict[str, Any]:
    cp_w, cp_b, _ = pg.conv_wb("/dec/conv_pre/Conv")
    c_init, conv_pre_k = int(cp_w.shape[0]), int(cp_w.shape[2])
    wtr.add("dec.conv_pre_w", _pack_conv1d(cp_w, dtype=gen_dt))
    wtr.add("dec.conv_pre_b", cp_b.astype(np.float32))
    if has_speakers and "/dec/cond/Conv" in pg.node_by_name:
        cw, cb, _ = pg.conv_wb_opt("/dec/cond/Conv")
        wtr.add("dec.cond_w", cw[:, :, 0].astype(np.float32))
        wtr.add("dec.cond_b", cb.astype(np.float32) if cb is not None else np.zeros(c_init, dtype=np.float32))

    ups_meta: list[dict[str, Any]] = []
    u = 0
    while f"/dec/ups.{u}/ConvTranspose" in pg.node_by_name:
        uw, ub, uattr = pg.conv_wb(f"/dec/ups.{u}/ConvTranspose")
        wtr.add(f"dec.up{u}.w", _pack_conv_transpose1d(uw, dtype=gen_dt))
        wtr.add(f"dec.up{u}.b", ub.astype(np.float32))
        ups_meta.append({
            "c_in": int(uw.shape[0]), "c_out": int(uw.shape[1]), "k": int(uw.shape[2]),
            "stride": int(uattr["strides"][0]), "pad": int(uattr["pads"][0]),
        })
        u += 1
    if not ups_meta:
        raise ValueError("No /dec/ups.*/ConvTranspose found")

    rb_ids = {int(m.group(1)) for n in pg.g.node if (m := re.match(r"/dec/resblocks\.(\d+)/", n.name))}
    n_resblocks_total = len(rb_ids)
    n_kernels = n_resblocks_total // len(ups_meta)
    if n_resblocks_total != len(ups_meta) * n_kernels:
        raise ValueError("check failed: n_resblocks_total == n_ups * n_kernels")
    resblocks_meta = [_pack_piper_resblock(wtr, pg, rb, gen_dt) for rb in range(n_resblocks_total)]

    cpost_w, cpost_b, _ = pg.conv_wb_opt("/dec/conv_post/Conv")
    wtr.add("dec.conv_post_w", np.transpose(cpost_w[0], (1, 0)).astype(np.float32))
    wtr.add("dec.conv_post_b", cpost_b.astype(np.float32) if cpost_b is not None else np.zeros(1, dtype=np.float32))

    post_lrelu_slope = 0.01
    post_conv = pg.node_by_name.get("/dec/conv_post/Conv")
    if post_conv is not None:
        pred = pg.producers.get(post_conv.input[0])
        if pred is not None and pred.op_type == "LeakyRelu":
            post_lrelu_slope = float(_get_attrs(pred).get("alpha", 0.01))

    hop_length = 1
    for um in ups_meta:
        hop_length *= um["stride"]
    return {
        "dec_c_init": c_init,
        "dec_conv_pre_k": conv_pre_k,
        "dec_ups": ups_meta,
        "dec_n_kernels": n_kernels,
        "dec_resblocks": resblocks_meta,
        "dec_c_last": int(cpost_w.shape[1]),
        "dec_conv_post_k": int(cpost_w.shape[2]),
        "dec_lrelu_slope": 0.1,
        "dec_post_lrelu_slope": post_lrelu_slope,
        "hop_length": hop_length,
    }


def _tensor_external_location(message: Any) -> str | None:
    for number, _, value in _onnx_pb.iter_fields(message):
        if number == 13:
            key = entry = ""
            for kn, _, kv in _onnx_pb.iter_fields(value):
                if kn == 1:
                    key = bytes(kv).decode("utf-8", errors="replace")
                elif kn == 2:
                    entry = bytes(kv).decode("utf-8", errors="replace")
            if key == "location" and entry:
                return entry
    return None


def _node_external_locations(node_msg: Any, found: set[str]) -> None:
    for number, _, attr_msg in _onnx_pb.iter_fields(node_msg):
        if number != 5:
            continue
        for an, _, av in _onnx_pb.iter_fields(attr_msg):
            if an in (5, 10):
                loc = _tensor_external_location(av)
                if loc:
                    found.add(loc)


def _onnx_external_data_locations(onnx_path: pathlib.Path) -> list[str]:
    found: set[str] = set()
    try:
        raw = onnx_path.read_bytes()
        for mn, _, graph_msg in _onnx_pb.iter_fields(raw):
            if mn != 7:
                continue
            for gn, _, gv in _onnx_pb.iter_fields(graph_msg):
                if gn == 5:
                    loc = _tensor_external_location(gv)
                    if loc:
                        found.add(loc)
                elif gn == 1:
                    _node_external_locations(gv, found)
    except (OSError, ValueError, IndexError):
        return []
    return sorted(found)


def _file_sha256(path: pathlib.Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _piper_cache_signature(
    onnx_path: pathlib.Path,
    cfg_part: str,
    pack_version: str | None = None,
) -> str:
    st = onnx_path.stat()
    parts = [
        str(onnx_path.resolve()),
        str(st.st_size),
        str(st.st_mtime_ns),
        pack_version or PACK_VERSION,
        _file_sha256(onnx_path),
    ]
    for loc in _onnx_external_data_locations(onnx_path):
        ext_path = onnx_path.parent / loc
        digest = _file_sha256(ext_path) if ext_path.is_file() else "missing"
        parts.append(f"ext={loc}:{digest}")
    return hashlib.sha256(f"{':'.join(parts)}{cfg_part}".encode()).hexdigest()[:16]


def _piper_config_info(
    config_path: pathlib.Path,
) -> tuple[str, dict[str, Any], int | None]:
    if not config_path.is_file():
        return "", {}, None
    cfg_bytes = config_path.read_bytes()
    cfg = json.loads(cfg_bytes.decode("utf-8"))
    if not isinstance(cfg, dict):
        raise TypeError(f"Piper config must be a JSON object: {config_path}")
    audio = cfg.get("audio")
    sr = int(audio.get("sample_rate", 22050)) if isinstance(audio, dict) else 22050
    cfg_digest = hashlib.sha256(cfg_bytes).hexdigest()[:16]
    return f":cfg={cfg_digest}", cfg, sr


def _piper_offsets_in_bounds(meta: dict[str, Any], total_bytes: int) -> bool:
    offsets = meta.get("offsets")
    return (
        isinstance(offsets, dict)
        and bool(offsets)
        and all(
            type(off) is int and 0 <= off < total_bytes for off in offsets.values()
        )
    )


def _piper_cache_is_fresh(
    out_path: pathlib.Path,
    json_path: pathlib.Path,
    sig: str,
    expected_sample_rate: int | None,
) -> bool:
    if not (out_path.is_file() and json_path.is_file()):
        return False
    try:
        old = json.loads(json_path.read_text(encoding="utf-8"))
        if not isinstance(old, dict) or old.get("signature") != sig:
            return False
        if (
            expected_sample_rate is not None
            and old.get("sample_rate") != expected_sample_rate
        ):
            return False
        file_size = out_path.stat().st_size
        tb = old.get("total_bytes")
        return (
            type(tb) is int
            and 0 < tb <= file_size
            and _piper_offsets_in_bounds(old, tb)
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def pack_piper_weights(
    onnx_path: str | pathlib.Path,
    out_path: str | pathlib.Path,
    config_path: str | pathlib.Path | None = None,
    force: bool = False,
    *,
    fp32_generator: bool = True,
    pack_version: str | None = None,
) -> pathlib.Path:
    onnx_path = pathlib.Path(onnx_path)
    out_path = pathlib.Path(out_path)
    config_path = (
        pathlib.Path(str(onnx_path) + ".json")
        if config_path is None
        else pathlib.Path(config_path)
    )

    cfg_part, cfg, expected_sr = _piper_config_info(config_path)
    sig = _piper_cache_signature(onnx_path, cfg_part, pack_version)
    json_path = pathlib.Path(str(out_path) + ".json")
    if not force and _piper_cache_is_fresh(out_path, json_path, sig, expected_sr):
        return out_path

    pg = _PiperGraph(_onnx_pb.load_graph(onnx_path))
    gen_dt = np.float32 if fp32_generator else np.float16
    wtr = TfwWriter()

    enc_meta = _pack_piper_enc_p(wtr, pg)
    dp_meta = _pack_piper_dp(wtr, pg, cfg, enc_meta["hidden_dim"])
    flow_meta = _pack_piper_flow(wtr, pg, gen_dt, dp_meta["has_speakers"])
    dec_meta = _pack_piper_dec(wtr, pg, gen_dt, dp_meta["has_speakers"])

    audio_cfg = cfg.get("audio")
    inf_cfg = cfg.get("inference")
    sample_rate = (
        int(audio_cfg.get("sample_rate", 22050))
        if isinstance(audio_cfg, dict)
        else 22050
    )
    inf_map = inf_cfg if isinstance(inf_cfg, dict) else {}
    meta = {
        "format": "tinyfused_piper_v1",
        **({"fp32_generator": True} if fp32_generator else {}),
        "signature": sig,
        "source_onnx": str(onnx_path.name),
        "sample_rate": sample_rate,
        **enc_meta,
        "dp_dds_layers": dp_meta["dp_dds_layers"],
        "dp_n_flows": dp_meta["dp_n_flows"],
        "dp_num_bins": dp_meta["dp_num_bins"],
        "dp_tail_bound": dp_meta["dp_tail_bound"],
        **flow_meta,
        **dec_meta,
        "has_speakers": dp_meta["has_speakers"],
        "num_speakers": dp_meta["num_speakers"],
        "gin_channels": dp_meta["gin_channels"],
        "default_noise_scale": float(inf_map.get("noise_scale", 0.667)),
        "default_length_scale": float(inf_map.get("length_scale", 1.0)),
        "default_noise_w": float(inf_map.get("noise_w", 0.8)),
    }
    wtr.write(out_path, meta)
    return out_path


def main(pack_fn: Any = None) -> None:
    import sys

    if len(sys.argv) < 3:
        print("Usage: python pack_piper_weights.py <voice.onnx> <out.tfw>")
        sys.exit(2)
    packer = pack_piper_weights if pack_fn is None else pack_fn
    out = packer(sys.argv[1], sys.argv[2], force=True)
    meta = json.loads(pathlib.Path(str(out) + ".json").read_text(encoding="utf-8"))
    print(
        f"Packed {out} ({meta['total_bytes'] / 1e6:.2f} MB, {len(meta['offsets'])} tensors)"
    )
    print(
        f"  D={meta['hidden_dim']}, enc={meta['n_enc_layers']}L/{meta['n_heads']}H, dp_flows={meta['dp_n_flows']}, flow={meta['flow_n_blocks']}x{meta['flow_wn_layers']}L"
    )
    print(
        f"  dec ups={[(u['c_in'], u['c_out'], u['k'], u['stride']) for u in meta['dec_ups']]}, hop={meta['hop_length']}, rb1={meta['dec_resblocks'][0]['is_rb1']}, post_lrelu={meta['dec_post_lrelu_slope']}"
    )


if __name__ == "__main__":
    main()
