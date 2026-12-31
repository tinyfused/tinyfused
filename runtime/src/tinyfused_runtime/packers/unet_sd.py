# SPDX-License-Identifier: MIT
"""Weight packers for TinyFused UNet (SD 1.5, SDXL, ControlNet) & VAE Decoder (Package 6)."""

from __future__ import annotations

import hashlib
import json
import pathlib
from typing import TYPE_CHECKING, Any

import numpy as np  # type: ignore[import-not-found]

if TYPE_CHECKING:
    from torch import nn  # type: ignore[import-not-found]

from ._p90_tfw import _pad_rows_8, _TfwWriter, mark_module_params as _mark_params
from ._tfw import atomic_write_text

PACK_VERSION = "unet_sd_tfw_v2"


def _conv_w(c: nn.Conv2d, pad8: bool = False) -> np.ndarray[Any, Any]:
    w = c.weight.detach().cpu().float().numpy()  # [Co, Ci, Kh, Kw]
    co, ci, kh, kw = w.shape
    w2 = np.ascontiguousarray(w.transpose(0, 2, 3, 1).reshape(co, kh * kw * ci))
    if pad8:
        w2, _, _ = _pad_rows_8(w2)
    return w2


def _b(m: Any) -> np.ndarray[Any, Any]:
    return np.asarray(m.bias.detach().cpu().float().numpy(), dtype=np.float32)


def _w(m: Any) -> np.ndarray[Any, Any]:
    return np.asarray(m.weight.detach().cpu().float().numpy(), dtype=np.float32)


def _lin_w(m: Any) -> np.ndarray[Any, Any]:
    w = _w(m)
    if w.ndim == 4:
        return np.ascontiguousarray(w.reshape(w.shape[0], w.shape[1]))
    return w


def _module_sig_hash(h: Any, model: Any, config: dict[str, Any]) -> str:
    h.update(json.dumps(config, sort_keys=True).encode("utf-8"))
    for name, p in model.named_parameters():
        h.update(name.encode("utf-8"))
        h.update(str(tuple(p.shape)).encode("utf-8"))
        flat = p.detach().reshape(-1)
        if flat.numel():
            h.update(f"{float(flat[0].item()):.6g}:{float(flat[-1].item()):.6g}".encode())
    return str(h.hexdigest()[:24])


def _module_sig(model: Any, config: dict[str, Any]) -> str:
    return _module_sig_hash(hashlib.sha256(PACK_VERSION.encode("utf-8")), model, config)


def _pack_resblock(w: _TfwWriter, pfx: str, rb: Any, has_temb: bool) -> None:
    w.add_f32(f"{pfx}gn1.w", _w(rb.gn1))
    w.add_f32(f"{pfx}gn1.b", _b(rb.gn1))
    w.add_f16(f"{pfx}c1.w", _conv_w(rb.c1))
    w.add_f32(f"{pfx}c1.b", _b(rb.c1))
    if has_temb:
        w.add_f16(f"{pfx}t.w", _lin_w(rb.t_proj))
        w.add_f32(f"{pfx}t.b", _b(rb.t_proj))
    w.add_f32(f"{pfx}gn2.w", _w(rb.gn2))
    w.add_f32(f"{pfx}gn2.b", _b(rb.gn2))
    w.add_f16(f"{pfx}c2.w", _conv_w(rb.c2))
    w.add_f32(f"{pfx}c2.b", _b(rb.c2))
    if rb.skip is not None:
        w.add_f16(f"{pfx}sk.w", _conv_w(rb.skip))
        w.add_f32(f"{pfx}sk.b", _b(rb.skip))


def _pack_spatial_tf(w: _TfwWriter, pfx: str, stf: Any) -> None:
    w.add_f32(f"{pfx}gn.w", _w(stf.gn))
    w.add_f32(f"{pfx}gn.b", _b(stf.gn))
    w.add_f16(f"{pfx}pin.w", _lin_w(stf.proj_in))
    w.add_f32(f"{pfx}pin.b", _b(stf.proj_in))
    w.add_f16(f"{pfx}pout.w", _lin_w(stf.proj_out))
    w.add_f32(f"{pfx}pout.b", _b(stf.proj_out))
    for i, blk in enumerate(stf.blocks):
        bp = f"{pfx}B{i}."
        w.add_f32(f"{bp}ln1.w", _w(blk.ln1))
        w.add_f32(f"{bp}ln1.b", _b(blk.ln1))
        w.add_f16(f"{bp}sa.q", _lin_w(blk.sa_q))
        w.add_f16(f"{bp}sa.k", _lin_w(blk.sa_k))
        w.add_f16(f"{bp}sa.v", _lin_w(blk.sa_v))
        w.add_f16(f"{bp}sa.o", _lin_w(blk.sa_o))
        w.add_f32(f"{bp}sa.ob", _b(blk.sa_o))
        w.add_f32(f"{bp}ln2.w", _w(blk.ln2))
        w.add_f32(f"{bp}ln2.b", _b(blk.ln2))
        w.add_f16(f"{bp}xa.q", _lin_w(blk.xa_q))
        w.add_f16(f"{bp}xa.k", _lin_w(blk.xa_k))
        w.add_f16(f"{bp}xa.v", _lin_w(blk.xa_v))
        w.add_f16(f"{bp}xa.o", _lin_w(blk.xa_o))
        w.add_f32(f"{bp}xa.ob", _b(blk.xa_o))
        w.add_f32(f"{bp}ln3.w", _w(blk.ln3))
        w.add_f32(f"{bp}ln3.b", _b(blk.ln3))
        w.add_f16(f"{bp}ff1.w", _lin_w(blk.ff1))
        w.add_f32(f"{bp}ff1.b", _b(blk.ff1))
        w.add_f16(f"{bp}ff2.w", _lin_w(blk.ff2))
        w.add_f32(f"{bp}ff2.b", _b(blk.ff2))


def pack_unet_sd_from_module(
    model: Any, config: dict[str, Any], tfw_path: str | pathlib.Path
) -> pathlib.Path:
    out_path = pathlib.Path(tfw_path)
    cfg = dict(config)
    cfg.setdefault("tf_gn_eps", float(cfg.get("gn_eps", 1e-5)))
    w = _TfwWriter(out_path)
    w.add_f16("cin.w", _conv_w(model.conv_in))
    w.add_f32("cin.b", _b(model.conv_in))
    w.add_f16("te1.w", _lin_w(model.te1))
    w.add_f32("te1.b", _b(model.te1))
    w.add_f16("te2.w", _lin_w(model.te2))
    w.add_f32("te2.b", _b(model.te2))
    if getattr(model, "ae1", None) is not None:
        w.add_f16("ae1.w", _lin_w(model.ae1))
        w.add_f32("ae1.b", _b(model.ae1))
        w.add_f16("ae2.w", _lin_w(model.ae2))
        w.add_f32("ae2.b", _b(model.ae2))

    for s, stage in enumerate(model.down_stages):
        for r, rb in enumerate(stage.res):
            _pack_resblock(w, f"D{s}.R{r}.", rb, True)
        if stage.attns is not None:
            for r, stf in enumerate(stage.attns):
                _pack_spatial_tf(w, f"D{s}.A{r}.", stf)
        if stage.down is not None:
            w.add_f16(f"D{s}.dn.w", _conv_w(stage.down))
            w.add_f32(f"D{s}.dn.b", _b(stage.down))

    if cfg.get("has_mid", 1):
        _pack_resblock(w, "M.R0.", model.mid_r1, True)
        _pack_spatial_tf(w, "M.A0.", model.mid_tf)
        _pack_resblock(w, "M.R1.", model.mid_r2, True)

    for s, stage in enumerate(model.up_stages):
        for r, rb in enumerate(stage.res):
            _pack_resblock(w, f"U{s}.R{r}.", rb, True)
        if stage.attns is not None:
            for r, stf in enumerate(stage.attns):
                _pack_spatial_tf(w, f"U{s}.A{r}.", stf)
        if stage.up is not None:
            w.add_f16(f"U{s}.up.w", _conv_w(stage.up))
            w.add_f32(f"U{s}.up.b", _b(stage.up))

    w.add_f32("cout.gn.w", _w(model.out_gn))
    w.add_f32("cout.gn.b", _b(model.out_gn))
    w.add_f16("cout.w", _conv_w(model.conv_out, pad8=True))
    w.add_f32("cout.b", _b(model.conv_out))

    total_bytes = w.finish()
    meta = {
        "version": 2,
        "arch": "unet_sd",
        "total_bytes": total_bytes,
        "config": cfg,
        "tensors": w.tensors,
    }
    atomic_write_text(pathlib.Path(f"{out_path}.json"), json.dumps(meta, indent=2))
    return out_path


def pack_vae_decode_from_module(
    model: Any, config: dict[str, Any], tfw_path: str | pathlib.Path
) -> pathlib.Path:
    out_path = pathlib.Path(tfw_path)
    w = _TfwWriter(out_path)
    if getattr(model, "post_quant_conv", None) is not None:
        w.add_f16("pq.w", _conv_w(model.post_quant_conv, pad8=True))
        w.add_f32("pq.b", _b(model.post_quant_conv))
    w.add_f16("cin.w", _conv_w(model.conv_in))
    w.add_f32("cin.b", _b(model.conv_in))
    _pack_resblock(w, "M.R0.", model.mid_r1, False)
    w.add_f32("M.A.gn.w", _w(model.mid_attn.gn))
    w.add_f32("M.A.gn.b", _b(model.mid_attn.gn))
    w.add_f16("M.A.q", _lin_w(model.mid_attn.q))
    w.add_f32("M.A.qb", _b(model.mid_attn.q))
    w.add_f16("M.A.k", _lin_w(model.mid_attn.k))
    w.add_f32("M.A.kb", _b(model.mid_attn.k))
    w.add_f16("M.A.v", _lin_w(model.mid_attn.v))
    w.add_f32("M.A.vb", _b(model.mid_attn.v))
    w.add_f16("M.A.o", _lin_w(model.mid_attn.o))
    w.add_f32("M.A.ob", _b(model.mid_attn.o))
    _pack_resblock(w, "M.R1.", model.mid_r2, False)

    for s, stage in enumerate(model.up_stages):
        for r, rb in enumerate(stage.res):
            _pack_resblock(w, f"U{s}.R{r}.", rb, False)
        if stage.up is not None:
            w.add_f16(f"U{s}.up.w", _conv_w(stage.up))
            w.add_f32(f"U{s}.up.b", _b(stage.up))

    w.add_f32("cout.gn.w", _w(model.out_gn))
    w.add_f32("cout.gn.b", _b(model.out_gn))
    w.add_f16("cout.w", _conv_w(model.conv_out, pad8=True))
    w.add_f32("cout.b", _b(model.conv_out))

    total_bytes = w.finish()
    meta = {
        "version": 2,
        "arch": "vae_sd",
        "total_bytes": total_bytes,
        "config": config,
        "tensors": w.tensors,
    }
    atomic_write_text(pathlib.Path(f"{out_path}.json"), json.dumps(meta, indent=2))
    return out_path


# =========================================================================
# Real Hugging Face `diffusers` Packers (UNet2DConditionModel & AutoencoderKL)
# =========================================================================


def _check_unet_blocks(cfg: Any) -> str | None:
    down = tuple(getattr(cfg, "down_block_types", ()))
    up = tuple(getattr(cfg, "up_block_types", ()))
    chans = tuple(getattr(cfg, "block_out_channels", ()))
    if not down or len(down) != len(up) or len(down) != len(chans):
        return "mismatched down/up block counts"
    if not all(b in ("CrossAttnDownBlock2D", "DownBlock2D") for b in down):
        return f"unsupported down_block_types={down}"
    for d_blk, u_blk in zip(down, reversed(up), strict=True):
        want = "CrossAttnUpBlock2D" if d_blk == "CrossAttnDownBlock2D" else "UpBlock2D"
        if u_blk != want:
            return f"asymmetric up_block_types={up} for down_block_types={down}"
    if getattr(cfg, "mid_block_type", "UNetMidBlock2DCrossAttn") not in (
        None,
        "UNetMidBlock2DCrossAttn",
    ):
        return f"unsupported mid_block_type={getattr(cfg, 'mid_block_type', None)!r}"
    return None


def validate_diffusers_unet_config(cfg: Any) -> str | None:
    """Return an error reason if a diffusers UNet2DConditionModel config is unsupported (W6)."""
    if err := _check_unet_blocks(cfg):
        return err
    checks = (
        ("act_fn", getattr(cfg, "act_fn", "silu") != "silu"),
        (
            "resnet_time_scale_shift",
            getattr(cfg, "resnet_time_scale_shift", "default") != "default",
        ),
        (
            "time_embedding_type",
            getattr(cfg, "time_embedding_type", "positional") != "positional",
        ),
        ("flip_sin_to_cos", not bool(getattr(cfg, "flip_sin_to_cos", True))),
        ("freq_shift", float(getattr(cfg, "freq_shift", 0)) != 0.0),
        ("center_input_sample", bool(getattr(cfg, "center_input_sample", False))),
        ("only_cross_attention", bool(getattr(cfg, "only_cross_attention", False))),
        ("dual_cross_attention", bool(getattr(cfg, "dual_cross_attention", False))),
        ("class_embed_type", getattr(cfg, "class_embed_type", None) is not None),
        (
            "addition_embed_type",
            getattr(cfg, "addition_embed_type", None) not in (None, "text_time"),
        ),
        ("time_cond_proj_dim", getattr(cfg, "time_cond_proj_dim", None) is not None),
        ("conv_in_kernel", int(getattr(cfg, "conv_in_kernel", 3)) != 3),
        ("conv_out_kernel", int(getattr(cfg, "conv_out_kernel", 3)) != 3),
        ("downsample_padding", int(getattr(cfg, "downsample_padding", 1)) != 1),
        ("upsample_type", getattr(cfg, "upsample_type", "conv") != "conv"),
        ("downsample_type", getattr(cfg, "downsample_type", "conv") != "conv"),
        ("upcast_attention", bool(getattr(cfg, "upcast_attention", False))),
        (
            "cross_attention_dim",
            not isinstance(getattr(cfg, "cross_attention_dim", None), int),
        ),
    )
    return next((f"unsupported {name}" for name, bad in checks if bad), None)


def validate_diffusers_vae_config(cfg: Any) -> str | None:
    """Return an error reason if a diffusers AutoencoderKL decoder config is unsupported (W6)."""
    up = tuple(getattr(cfg, "up_block_types", ()))
    chans = tuple(getattr(cfg, "block_out_channels", ()))
    if not up or len(up) != len(chans):
        return "mismatched up_block_types and block_out_channels"
    if not all(b == "UpDecoderBlock2D" for b in up):
        return f"unsupported up_block_types={up}"
    if getattr(cfg, "act_fn", "silu") != "silu":
        return f"unsupported act_fn={getattr(cfg, 'act_fn', None)!r}"
    if not bool(getattr(cfg, "mid_block_add_attention", True)):
        return "mid_block_add_attention=False is unsupported"
    if getattr(cfg, "norm_num_groups", 32) <= 0:
        return "invalid norm_num_groups"
    return None


def _verify_params(
    model: Any,
    used: set[int],
    arch: str,
    *,
    ignore_prefixes: tuple[str, ...] = (),
) -> None:
    extra = [
        name
        for name, p in model.named_parameters()
        if id(p) not in used and not name.startswith(ignore_prefixes)
    ]
    if extra:
        raise ValueError(f"{arch} model has unsupported extra parameters: {extra[:4]}")


def _pack_df_resblock(
    w: _TfwWriter, pfx: str, rb: Any, has_temb: bool, used: set[int]
) -> None:
    if getattr(rb, "use_in_shortcut", False) and getattr(rb, "conv_shortcut", None) is None:
        raise ValueError(f"ResnetBlock {pfx} expects conv_shortcut")
    _mark_params(used, rb.norm1, rb.conv1, rb.norm2, rb.conv2)
    w.add_f32(f"{pfx}gn1.w", _w(rb.norm1))
    w.add_f32(f"{pfx}gn1.b", _b(rb.norm1))
    w.add_f16(f"{pfx}c1.w", _conv_w(rb.conv1))
    w.add_f32(f"{pfx}c1.b", _b(rb.conv1))
    if has_temb:
        _mark_params(used, rb.time_emb_proj)
        w.add_f16(f"{pfx}t.w", _lin_w(rb.time_emb_proj))
        w.add_f32(f"{pfx}t.b", _b(rb.time_emb_proj))
    w.add_f32(f"{pfx}gn2.w", _w(rb.norm2))
    w.add_f32(f"{pfx}gn2.b", _b(rb.norm2))
    w.add_f16(f"{pfx}c2.w", _conv_w(rb.conv2))
    w.add_f32(f"{pfx}c2.b", _b(rb.conv2))
    if getattr(rb, "conv_shortcut", None) is not None:
        _mark_params(used, rb.conv_shortcut)
        w.add_f16(f"{pfx}sk.w", _conv_w(rb.conv_shortcut))
        w.add_f32(f"{pfx}sk.b", _b(rb.conv_shortcut))


def _pack_df_spatial_tf(
    w: _TfwWriter, pfx: str, stf: Any, used: set[int]
) -> tuple[int, int]:
    _mark_params(used, stf.norm, stf.proj_in, stf.proj_out)
    w.add_f32(f"{pfx}gn.w", _w(stf.norm))
    w.add_f32(f"{pfx}gn.b", _b(stf.norm))
    w.add_f16(f"{pfx}pin.w", _lin_w(stf.proj_in))
    w.add_f32(f"{pfx}pin.b", _b(stf.proj_in))
    w.add_f16(f"{pfx}pout.w", _lin_w(stf.proj_out))
    w.add_f32(f"{pfx}pout.b", _b(stf.proj_out))
    heads = int(stf.transformer_blocks[0].attn1.heads)
    for i, blk in enumerate(stf.transformer_blocks):
        _mark_params(
            used,
            blk.norm1,
            blk.attn1.to_q,
            blk.attn1.to_k,
            blk.attn1.to_v,
            blk.attn1.to_out[0],
            blk.norm2,
            blk.attn2.to_q,
            blk.attn2.to_k,
            blk.attn2.to_v,
            blk.attn2.to_out[0],
            blk.norm3,
            blk.ff.net[0].proj,
            blk.ff.net[2],
        )
        bp = f"{pfx}B{i}."
        w.add_f32(f"{bp}ln1.w", _w(blk.norm1))
        w.add_f32(f"{bp}ln1.b", _b(blk.norm1))
        w.add_f16(f"{bp}sa.q", _lin_w(blk.attn1.to_q))
        w.add_f16(f"{bp}sa.k", _lin_w(blk.attn1.to_k))
        w.add_f16(f"{bp}sa.v", _lin_w(blk.attn1.to_v))
        w.add_f16(f"{bp}sa.o", _lin_w(blk.attn1.to_out[0]))
        w.add_f32(f"{bp}sa.ob", _b(blk.attn1.to_out[0]))
        w.add_f32(f"{bp}ln2.w", _w(blk.norm2))
        w.add_f32(f"{bp}ln2.b", _b(blk.norm2))
        w.add_f16(f"{bp}xa.q", _lin_w(blk.attn2.to_q))
        w.add_f16(f"{bp}xa.k", _lin_w(blk.attn2.to_k))
        w.add_f16(f"{bp}xa.v", _lin_w(blk.attn2.to_v))
        w.add_f16(f"{bp}xa.o", _lin_w(blk.attn2.to_out[0]))
        w.add_f32(f"{bp}xa.ob", _b(blk.attn2.to_out[0]))
        w.add_f32(f"{bp}ln3.w", _w(blk.norm3))
        w.add_f32(f"{bp}ln3.b", _b(blk.norm3))
        w.add_f16(f"{bp}ff1.w", _lin_w(blk.ff.net[0].proj))
        w.add_f32(f"{bp}ff1.b", _b(blk.ff.net[0].proj))
        w.add_f16(f"{bp}ff2.w", _lin_w(blk.ff.net[2]))
        w.add_f32(f"{bp}ff2.b", _b(blk.ff.net[2]))
    return heads, len(stf.transformer_blocks)


def _extract_unet_stages(model: Any) -> tuple[list[dict[str, Any]], float]:
    stages: list[dict[str, Any]] = []
    tf_eps = 1e-6
    for s, blk in enumerate(model.down_blocks):
        attns = getattr(blk, "attentions", None)
        has_attn = int(attns is not None and len(attns) > 0)
        if attns is not None and len(attns) > 0:
            tf_eps = float(getattr(attns[0].norm, "eps", 1e-6))
            heads = int(attns[0].transformer_blocks[0].attn1.heads)
            depth = len(attns[0].transformer_blocks)
        else:
            heads, depth = 1, 0
        c = int(model.config.block_out_channels[s])
        has_down = int(getattr(blk, "downsamplers", None) is not None)
        stages.append(
            {
                "c": c,
                "num_res": len(blk.resnets),
                "has_attn": has_attn,
                "attn_depth": depth,
                "attn_heads": heads,
                "has_down": has_down,
                "has_up": 0,
            }
        )
    return stages, tf_eps


def _pack_unet_body(w: _TfwWriter, model: Any, has_mid: int, used: set[int]) -> None:
    for s, blk in enumerate(model.down_blocks):
        for r, rb in enumerate(blk.resnets):
            _pack_df_resblock(w, f"D{s}.R{r}.", rb, True, used)
        if getattr(blk, "attentions", None) is not None:
            for r, stf in enumerate(blk.attentions):
                _pack_df_spatial_tf(w, f"D{s}.A{r}.", stf, used)
        if getattr(blk, "downsamplers", None) is not None:
            dn = blk.downsamplers[0].conv
            _mark_params(used, dn)
            w.add_f16(f"D{s}.dn.w", _conv_w(dn))
            w.add_f32(f"D{s}.dn.b", _b(dn))
    if has_mid:
        _pack_df_resblock(w, "M.R0.", model.mid_block.resnets[0], True, used)
        _pack_df_spatial_tf(w, "M.A0.", model.mid_block.attentions[0], used)
        _pack_df_resblock(w, "M.R1.", model.mid_block.resnets[1], True, used)
    for s, blk in enumerate(model.up_blocks):
        for r, rb in enumerate(blk.resnets):
            _pack_df_resblock(w, f"U{s}.R{r}.", rb, True, used)
        if getattr(blk, "attentions", None) is not None:
            for r, stf in enumerate(blk.attentions):
                _pack_df_spatial_tf(w, f"U{s}.A{r}.", stf, used)
        if getattr(blk, "upsamplers", None) is not None:
            up = blk.upsamplers[0].conv
            _mark_params(used, up)
            w.add_f16(f"U{s}.up.w", _conv_w(up))
            w.add_f32(f"U{s}.up.b", _b(up))


def pack_diffusers_unet(
    model: Any, tfw_path: str | pathlib.Path, *, force: bool = False
) -> pathlib.Path:
    """Pack a real diffusers UNet2DConditionModel (SD 1.5, tiny-sd, SDXL) into `.tfw`."""
    err = validate_diffusers_unet_config(model.config)
    if err is not None:
        raise ValueError(f"Unsupported diffusers UNet config: {err}")
    if len(model.down_blocks) != len(model.config.down_block_types) or len(model.up_blocks) != len(model.config.up_block_types):
        raise ValueError("diffusers UNet down_blocks/up_blocks length does not match config")
    out_path = pathlib.Path(tfw_path)
    meta_path = pathlib.Path(f"{out_path}.json")
    stages, tf_eps = _extract_unet_stages(model)
    has_mid = int(getattr(model, "mid_block", None) is not None)
    if has_mid:
        mid_stf = model.mid_block.attentions[0]
        mid_heads = int(mid_stf.transformer_blocks[0].attn1.heads)
        mid_depth = len(mid_stf.transformer_blocks)
        tf_eps = float(getattr(mid_stf.norm, "eps", tf_eps))
    else:
        mid_heads, mid_depth = 1, 0

    add_emb_in = (
        int(model.add_embedding.linear_1.in_features)
        if getattr(model, "add_embedding", None) is not None
        else 0
    )
    out_c = int(model.config.out_channels)
    cfg: dict[str, Any] = {
        "mode": 0,
        "in_c": int(model.config.in_channels),
        "out_c": out_c,
        "out_c_pad": ((out_c + 7) // 8) * 8,
        "ctx_dim": int(model.config.cross_attention_dim),
        "temb_in_dim": int(model.time_embedding.linear_1.in_features),
        "temb_dim": int(model.time_embedding.linear_2.out_features),
        "add_emb_in_dim": add_emb_in,
        "gn_groups": int(model.config.norm_num_groups),
        "gn_eps": float(getattr(model.config, "norm_eps", 1e-5)),
        "tf_gn_eps": tf_eps,
        "has_mid": has_mid,
        "mid_attn_heads": mid_heads,
        "mid_attn_depth": mid_depth,
        "stages": stages,
    }
    sig = _module_sig(model, cfg)
    if not force and out_path.is_file() and meta_path.is_file():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if old.get("sig") == sig:
            return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    w = _TfwWriter(out_path)
    used: set[int] = set()
    _mark_params(used, model.conv_in, model.time_embedding.linear_1, model.time_embedding.linear_2)
    w.add_f16("cin.w", _conv_w(model.conv_in))
    w.add_f32("cin.b", _b(model.conv_in))
    w.add_f16("te1.w", _lin_w(model.time_embedding.linear_1))
    w.add_f32("te1.b", _b(model.time_embedding.linear_1))
    w.add_f16("te2.w", _lin_w(model.time_embedding.linear_2))
    w.add_f32("te2.b", _b(model.time_embedding.linear_2))
    if add_emb_in > 0:
        _mark_params(used, model.add_embedding.linear_1, model.add_embedding.linear_2)
        w.add_f16("ae1.w", _lin_w(model.add_embedding.linear_1))
        w.add_f32("ae1.b", _b(model.add_embedding.linear_1))
        w.add_f16("ae2.w", _lin_w(model.add_embedding.linear_2))
        w.add_f32("ae2.b", _b(model.add_embedding.linear_2))

    _pack_unet_body(w, model, has_mid, used)

    _mark_params(used, model.conv_norm_out, model.conv_out)
    w.add_f32("cout.gn.w", _w(model.conv_norm_out))
    w.add_f32("cout.gn.b", _b(model.conv_norm_out))
    w.add_f16("cout.w", _conv_w(model.conv_out, pad8=True))
    w.add_f32("cout.b", _b(model.conv_out))
    _verify_params(model, used, "diffusers UNet")

    total_bytes = w.finish()
    meta = {
        "version": 2,
        "sig": sig,
        "arch": "unet_sd",
        "total_bytes": total_bytes,
        "config": cfg,
        "tensors": w.tensors,
    }
    atomic_write_text(meta_path, json.dumps(meta, indent=2))
    return out_path


def pack_diffusers_vae_decode(
    model: Any, tfw_path: str | pathlib.Path, *, force: bool = False
) -> pathlib.Path:
    """Pack a real diffusers AutoencoderKL decoder (SD 1.5 / SDXL VAE) into `.tfw`."""
    err = validate_diffusers_vae_config(model.config)
    if err is not None:
        raise ValueError(f"Unsupported diffusers AutoencoderKL config: {err}")
    dec = model.decoder
    if len(dec.up_blocks) != len(model.config.up_block_types):
        raise ValueError("diffusers AutoencoderKL decoder up_blocks length does not match config")
    out_path = pathlib.Path(tfw_path)
    meta_path = pathlib.Path(f"{out_path}.json")
    rev_chans = list(reversed(model.config.block_out_channels))
    stages = [
        {
            "c": int(rev_chans[s]),
            "num_res": len(blk.resnets),
            "has_up": int(getattr(blk, "upsamplers", None) is not None),
        }
        for s, blk in enumerate(dec.up_blocks)
    ]
    out_c = int(model.config.out_channels)
    cfg: dict[str, Any] = {
        "mode": 1,
        "in_c": int(model.config.latent_channels),
        "out_c": out_c,
        "out_c_pad": ((out_c + 7) // 8) * 8,
        "gn_groups": int(model.config.norm_num_groups),
        "gn_eps": float(getattr(dec.conv_norm_out, "eps", 1e-6)),
        "stages": stages,
    }
    sig = _module_sig(model, cfg)
    if not force and out_path.is_file() and meta_path.is_file():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if old.get("sig") == sig:
            return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    w = _TfwWriter(out_path)
    used: set[int] = set()
    if getattr(model, "post_quant_conv", None) is not None:
        _mark_params(used, model.post_quant_conv)
        w.add_f16("pq.w", _conv_w(model.post_quant_conv, pad8=True))
        w.add_f32("pq.b", _b(model.post_quant_conv))
    _mark_params(used, dec.conv_in)
    w.add_f16("cin.w", _conv_w(dec.conv_in))
    w.add_f32("cin.b", _b(dec.conv_in))
    _pack_df_resblock(w, "M.R0.", dec.mid_block.resnets[0], False, used)
    attn = dec.mid_block.attentions[0]
    _mark_params(used, attn.group_norm, attn.to_q, attn.to_k, attn.to_v, attn.to_out[0])
    w.add_f32("M.A.gn.w", _w(attn.group_norm))
    w.add_f32("M.A.gn.b", _b(attn.group_norm))
    w.add_f16("M.A.q", _lin_w(attn.to_q))
    w.add_f32("M.A.qb", _b(attn.to_q))
    w.add_f16("M.A.k", _lin_w(attn.to_k))
    w.add_f32("M.A.kb", _b(attn.to_k))
    w.add_f16("M.A.v", _lin_w(attn.to_v))
    w.add_f32("M.A.vb", _b(attn.to_v))
    w.add_f16("M.A.o", _lin_w(attn.to_out[0]))
    w.add_f32("M.A.ob", _b(attn.to_out[0]))
    _pack_df_resblock(w, "M.R1.", dec.mid_block.resnets[1], False, used)

    for s, blk in enumerate(dec.up_blocks):
        for r, rb in enumerate(blk.resnets):
            _pack_df_resblock(w, f"U{s}.R{r}.", rb, False, used)
        if getattr(blk, "upsamplers", None) is not None:
            up = blk.upsamplers[0].conv
            _mark_params(used, up)
            w.add_f16(f"U{s}.up.w", _conv_w(up))
            w.add_f32(f"U{s}.up.b", _b(up))

    _mark_params(used, dec.conv_norm_out, dec.conv_out)
    w.add_f32("cout.gn.w", _w(dec.conv_norm_out))
    w.add_f32("cout.gn.b", _b(dec.conv_norm_out))
    w.add_f16("cout.w", _conv_w(dec.conv_out, pad8=True))
    w.add_f32("cout.b", _b(dec.conv_out))
    _verify_params(
        model,
        used,
        "diffusers AutoencoderKL decoder",
        ignore_prefixes=("encoder.", "quant_conv."),
    )

    total_bytes = w.finish()
    meta = {
        "version": 2,
        "sig": sig,
        "arch": "vae_sd",
        "total_bytes": total_bytes,
        "config": cfg,
        "tensors": w.tensors,
    }
    atomic_write_text(meta_path, json.dumps(meta, indent=2))
    return out_path
