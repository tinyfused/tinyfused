# SPDX-License-Identifier: MIT
"""Pack Kokoro weights without PyTorch for standalone use.

The KModel route additionally stores unmerged recurrent tensors and computes
the eight pitch convolutions' normalized weights with the SDK's CUDA math.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any, cast

import numpy as np  # type: ignore[import-not-found]

from ._common import write_aligned_tensor_records
from ._tfw import atomic_tfw_output, atomic_write_text, load_torch_zip


# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "kokoro_v3"

ALIGN = 256
PAGE_SIZE = 16384


def load_pth_numpy(pth_path: pathlib.Path) -> dict[str, dict[str, np.ndarray]]:
    """Load a PyTorch zip checkpoint (.pth) into numpy arrays without importing torch."""
    return cast(dict[str, dict[str, np.ndarray]], load_torch_zip(pth_path))


def _strip_mod(sd: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}


def _fold_weight_norm(sd: dict[str, np.ndarray], pfx: str) -> np.ndarray:
    g = sd[f"{pfx}.weight_g"].astype(np.float64)
    v = sd[f"{pfx}.weight_v"].astype(np.float64)
    axes = tuple(range(1, v.ndim))
    norm = np.sqrt(np.sum(v * v, axis=axes, keepdims=True))
    return (g * (v / norm)).astype(np.float32)


def _pad_cin(w_k_co_ci: np.ndarray, mult: int = 32) -> np.ndarray:
    ci = w_k_co_ci.shape[-1]
    pad = (mult - (ci % mult)) % mult
    if pad == 0:
        return np.ascontiguousarray(w_k_co_ci)
    pad_width = [(0, 0)] * (w_k_co_ci.ndim - 1) + [(0, pad)]
    return np.ascontiguousarray(np.pad(w_k_co_ci, pad_width, mode="constant"))


def _add_kokoro_bilstm(add: Any, out_pfx: str, sd: dict[str, np.ndarray], src_pfx: str) -> None:
    wih_f = sd[f"{src_pfx}.weight_ih_l0"].astype(np.float32)
    wih_r = sd[f"{src_pfx}.weight_ih_l0_reverse"].astype(np.float32)
    whh_f = sd[f"{src_pfx}.weight_hh_l0"].astype(np.float32)
    whh_r = sd[f"{src_pfx}.weight_hh_l0_reverse"].astype(np.float32)
    b_f = (sd[f"{src_pfx}.bias_ih_l0"].astype(np.float64) + sd[f"{src_pfx}.bias_hh_l0"].astype(np.float64)).astype(np.float32)
    b_r = (sd[f"{src_pfx}.bias_ih_l0_reverse"].astype(np.float64) + sd[f"{src_pfx}.bias_hh_l0_reverse"].astype(np.float64)).astype(np.float32)
    add(f"{out_pfx}.w_ih", np.concatenate([wih_f, wih_r], axis=0))
    add(f"{out_pfx}.b", np.concatenate([b_f, b_r], axis=0))
    add(f"{out_pfx}.w_hh", np.stack([whh_f.T, whh_r.T], axis=0))
    add(f"{out_pfx}.w_hh_f16", np.stack([whh_f, whh_r], axis=0).astype(np.float16))


def _add_kokoro_adain_fc(add: Any, out_pfx: str, sd: dict[str, np.ndarray], src_pfx: str) -> None:
    add(f"{out_pfx}.fc_w", sd[f"{src_pfx}.fc.weight"].astype(np.float32))
    add(f"{out_pfx}.fc_b", sd[f"{src_pfx}.fc.bias"].astype(np.float32))


def _pack_kokoro_albert_and_tenc(
    add: Any, bert: dict[str, np.ndarray], bert_enc: dict[str, np.ndarray], tenc: dict[str, np.ndarray]
) -> None:
    add("bert.emb.word", bert["embeddings.word_embeddings.weight"].astype(np.float32))
    pos_folded = (
        bert["embeddings.position_embeddings.weight"].astype(np.float64)
        + bert["embeddings.token_type_embeddings.weight"][0:1].astype(np.float64)
    ).astype(np.float32)
    add("bert.emb.pos", pos_folded)
    add("bert.emb.ln_w", bert["embeddings.LayerNorm.weight"].astype(np.float32))
    add("bert.emb.ln_b", bert["embeddings.LayerNorm.bias"].astype(np.float32))
    add("bert.emb.map_w", bert["encoder.embedding_hidden_mapping_in.weight"].astype(np.float32))
    add("bert.emb.map_b", bert["encoder.embedding_hidden_mapping_in.bias"].astype(np.float32))
    lp = "encoder.albert_layer_groups.0.albert_layers.0"
    add("bert.layer.qkv_w", np.concatenate([bert[f"{lp}.attention.{x}.weight"] for x in ("query", "key", "value")], axis=0).astype(np.float32))
    add("bert.layer.qkv_b", np.concatenate([bert[f"{lp}.attention.{x}.bias"] for x in ("query", "key", "value")], axis=0).astype(np.float32))
    add("bert.layer.out_w", bert[f"{lp}.attention.dense.weight"].astype(np.float32))
    add("bert.layer.out_b", bert[f"{lp}.attention.dense.bias"].astype(np.float32))
    add("bert.layer.attn_ln_w", bert[f"{lp}.attention.LayerNorm.weight"].astype(np.float32))
    add("bert.layer.attn_ln_b", bert[f"{lp}.attention.LayerNorm.bias"].astype(np.float32))
    add("bert.layer.ffn_w", bert[f"{lp}.ffn.weight"].astype(np.float32))
    add("bert.layer.ffn_b", bert[f"{lp}.ffn.bias"].astype(np.float32))
    add("bert.layer.ffn_out_w", bert[f"{lp}.ffn_output.weight"].astype(np.float32))
    add("bert.layer.ffn_out_b", bert[f"{lp}.ffn_output.bias"].astype(np.float32))
    add("bert.layer.full_ln_w", bert[f"{lp}.full_layer_layer_norm.weight"].astype(np.float32))
    add("bert.layer.full_ln_b", bert[f"{lp}.full_layer_layer_norm.bias"].astype(np.float32))
    add("bert_enc.w", bert_enc["weight"].astype(np.float32))
    add("bert_enc.b", bert_enc["bias"].astype(np.float32))

    add("tenc.emb", tenc["embedding.weight"].astype(np.float32))
    for i in range(3):
        w = _fold_weight_norm(tenc, f"cnn.{i}.0")
        add(f"tenc.cnn.{i}.w", np.transpose(w, (2, 0, 1)))
        add(f"tenc.cnn.{i}.b", tenc[f"cnn.{i}.0.bias"].astype(np.float32))
        add(f"tenc.cnn.{i}.ln_g", tenc[f"cnn.{i}.1.gamma"].astype(np.float32))
        add(f"tenc.cnn.{i}.ln_b", tenc[f"cnn.{i}.1.beta"].astype(np.float32))
    _add_kokoro_bilstm(add, "tenc.lstm", tenc, "lstm")


def _pack_kokoro_predictor(
    add: Any, pred: dict[str, np.ndarray], bert: dict[str, np.ndarray], sdk: bool, sdk_mod: Any
) -> None:
    for i in range(3):
        _add_kokoro_bilstm(add, f"pred.dur_lstm.{i}", pred, f"text_encoder.lstms.{2 * i}")
        _add_kokoro_adain_fc(add, f"pred.dur_aln.{i}", pred, f"text_encoder.lstms.{2 * i + 1}")
    _add_kokoro_bilstm(add, "pred.lstm", pred, "lstm")
    add("pred.dur_proj.w", pred["duration_proj.linear_layer.weight"].astype(np.float32))
    add("pred.dur_proj.b", pred["duration_proj.linear_layer.bias"].astype(np.float32))
    _add_kokoro_bilstm(add, "pred.shared", pred, "shared")
    if sdk and sdk_mod is not None:
        add("sdk.embeddings", sdk_mod.embeddings(bert))
        add("sdk.shared", sdk_mod.recurrent(pred, "shared"))
        for i in range(3):
            add(f"sdk.duration.{i}", sdk_mod.recurrent(pred, f"text_encoder.lstms.{2 * i}"))
    for br_out, br_src in (("f0", "F0"), ("n", "N")):
        fold = sdk_mod.pitch_weight if sdk and br_src == "F0" else _fold_weight_norm
        for i in range(3):
            op, sp = f"pred.{br_out}.{i}", f"{br_src}.{i}"
            _add_kokoro_adain_fc(add, f"{op}.norm1", pred, f"{sp}.norm1")
            _add_kokoro_adain_fc(add, f"{op}.norm2", pred, f"{sp}.norm2")
            add(f"{op}.conv1.w", np.transpose(fold(pred, f"{sp}.conv1"), (2, 0, 1)))
            add(f"{op}.conv1.b", pred[f"{sp}.conv1.bias"].astype(np.float32))
            add(f"{op}.conv2.w", np.transpose(fold(pred, f"{sp}.conv2"), (2, 0, 1)))
            add(f"{op}.conv2.b", pred[f"{sp}.conv2.bias"].astype(np.float32))
            if i == 1:
                add(f"{op}.pool.w", fold(pred, f"{sp}.pool")[:, 0, :])
                add(f"{op}.pool.b", pred[f"{sp}.pool.bias"].astype(np.float32))
                add(f"{op}.sc.w", fold(pred, f"{sp}.conv1x1")[:, :, 0])
    add("pred.f0_proj.w", pred["F0_proj.weight"].reshape(1, 256).astype(np.float32))
    add("pred.f0_proj.b", pred["F0_proj.bias"].astype(np.float32))
    add("pred.n_proj.w", pred["N_proj.weight"].reshape(1, 256).astype(np.float32))
    add("pred.n_proj.b", pred["N_proj.bias"].astype(np.float32))


def _pack_kokoro_decoder_and_gen(
    add: Any, dec: dict[str, np.ndarray], dec_dtype: Any, conv_stream_fn: Any, include_conv_post_f16: bool
) -> None:
    add("dec.f0_conv.w", _fold_weight_norm(dec, "F0_conv").reshape(3))
    add("dec.f0_conv.b", dec["F0_conv.bias"].astype(np.float32))
    add("dec.n_conv.w", _fold_weight_norm(dec, "N_conv").reshape(3))
    add("dec.n_conv.b", dec["N_conv.bias"].astype(np.float32))
    add("dec.asr_res.w", _fold_weight_norm(dec, "asr_res.0").reshape(64, 512))
    add("dec.asr_res.b", dec["asr_res.0.bias"].astype(np.float32))
    for op, sp, has_pool in (
        ("dec.encode", "encode", False), ("dec.decode.0", "decode.0", False),
        ("dec.decode.1", "decode.1", False), ("dec.decode.2", "decode.2", False),
        ("dec.decode.3", "decode.3", True),
    ):
        _add_kokoro_adain_fc(add, f"{op}.norm1", dec, f"{sp}.norm1")
        _add_kokoro_adain_fc(add, f"{op}.norm2", dec, f"{sp}.norm2")
        w1 = np.transpose(_fold_weight_norm(dec, f"{sp}.conv1"), (2, 0, 1))
        w2 = np.transpose(_fold_weight_norm(dec, f"{sp}.conv2"), (2, 0, 1))
        add(f"{op}.conv1.w", _pad_cin(w1, 32).astype(dec_dtype))
        add(f"{op}.conv1.b", dec[f"{sp}.conv1.bias"].astype(np.float32))
        add(f"{op}.conv2.w", _pad_cin(w2, 32).astype(dec_dtype))
        add(f"{op}.conv2.b", dec[f"{sp}.conv2.bias"].astype(np.float32))
        add(f"{op}.sc.w", _pad_cin(_fold_weight_norm(dec, f"{sp}.conv1x1")[:, :, 0], 32).astype(dec_dtype))
        if has_pool:
            add(f"{op}.pool.w", _fold_weight_norm(dec, f"{sp}.pool")[:, 0, :].astype(np.float32))
            add(f"{op}.pool.b", dec[f"{sp}.pool.bias"].astype(np.float32))

    add("gen.m_source.w", dec["generator.m_source.l_linear.weight"].reshape(9).astype(np.float32))
    add("gen.m_source.b", dec["generator.m_source.l_linear.bias"].reshape(1).astype(np.float32))
    for i in range(2):
        wu = _fold_weight_norm(dec, f"generator.ups.{i}")
        ci, co, ksz = wu.shape
        add(f"gen.ups.{i}.w", np.transpose(wu, (2, 1, 0)).reshape(ksz * co, ci).astype(dec_dtype))
        add(f"gen.ups.{i}.b", dec[f"generator.ups.{i}.bias"].astype(np.float32))
    add("gen.noise_convs.0.w", np.transpose(dec["generator.noise_convs.0.weight"].astype(np.float32), (2, 0, 1)))
    add("gen.noise_convs.0.b", dec["generator.noise_convs.0.bias"].astype(np.float32))
    add("gen.noise_convs.1.w", dec["generator.noise_convs.1.weight"].astype(np.float32)[:, :, 0])
    add("gen.noise_convs.1.b", dec["generator.noise_convs.1.bias"].astype(np.float32))

    for op, sp in (
        *((f"gen.noise_res.{i}", f"generator.noise_res.{i}") for i in range(2)),
        *((f"gen.resblocks.{i}", f"generator.resblocks.{i}") for i in range(6)),
    ):
        for m in range(3):
            w1_raw = _fold_weight_norm(dec, f"{sp}.convs1.{m}")
            w2_raw = _fold_weight_norm(dec, f"{sp}.convs2.{m}")
            fmt = conv_stream_fn if conv_stream_fn is not None else (lambda a: np.transpose(a, (2, 0, 1)).astype(dec_dtype))
            add(f"{op}.c1.{m}.w", fmt(w1_raw))
            add(f"{op}.c1.{m}.b", dec[f"{sp}.convs1.{m}.bias"].astype(np.float32))
            add(f"{op}.c2.{m}.w", fmt(w2_raw))
            add(f"{op}.c2.{m}.b", dec[f"{sp}.convs2.{m}.bias"].astype(np.float32))
            _add_kokoro_adain_fc(add, f"{op}.a1.{m}", dec, f"{sp}.adain1.{m}")
            _add_kokoro_adain_fc(add, f"{op}.a2.{m}", dec, f"{sp}.adain2.{m}")
            add(f"{op}.alpha1.{m}", dec[f"{sp}.alpha1.{m}"].reshape(-1).astype(np.float32))
            add(f"{op}.alpha2.{m}", dec[f"{sp}.alpha2.{m}"].reshape(-1).astype(np.float32))

    w_post_t = np.transpose(_fold_weight_norm(dec, "generator.conv_post"), (2, 0, 1))
    add("gen.conv_post.w", w_post_t.astype(np.float32))
    if include_conv_post_f16:
        add("gen.conv_post.w_f16", w_post_t.astype(np.float16))
    add("gen.conv_post.b", dec["generator.conv_post.bias"].astype(np.float32))


def _write_kokoro_tfw(
    out_path: pathlib.Path, tensors: list[tuple[str, bytes, list[int], str]]
) -> tuple[dict[str, Any], int]:
    return write_aligned_tensor_records(
        out_path, tensors, align=ALIGN, page_size=PAGE_SIZE, atomic_output_fn=atomic_tfw_output
    )


def pack_kokoro_weights(
    model_dir: str | pathlib.Path,
    out_path: str | pathlib.Path,
    *,
    force: bool = False,
    sdk: bool = False,
    pack_version: str | None = None,
    dec_dtype: Any = np.float16,
    conv_stream_fn: Any = None,
    include_conv_post_f16: bool = True,
    sdk_mod: Any = None,
    metal_sig: bool = False,
) -> pathlib.Path:
    """Pack kokoro-v1_0.pth + config.json -> out_path (.tfw) + out_path.json."""
    model_dir, out_path = pathlib.Path(model_dir), pathlib.Path(out_path)
    pth_path, cfg_path = model_dir / "kokoro-v1_0.pth", model_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    st = pth_path.stat()
    ver = pack_version or PACK_VERSION
    if metal_sig:
        sig = hashlib.sha256(f"{pth_path.resolve()}:{st.st_size}:{st.st_mtime_ns}:kokoro_{ver}".encode()).hexdigest()[:16]
    else:
        identity = (pth_path.resolve(), st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, json.dumps(cfg, sort_keys=True), sdk, ver)
        sig = hashlib.sha256(repr(identity).encode()).hexdigest()
    meta_path = pathlib.Path(str(out_path) + ".json")
    if not force and out_path.exists() and meta_path.exists():
        try:
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                isinstance(old, dict)
                and old.get("sig") == sig
                and out_path.is_file()
                and type(tb := old.get("total_bytes", 1)) is int
                and 0 <= tb <= out_path.stat().st_size
            ):
                return out_path
        except (OSError, ValueError, KeyError, TypeError):
            pass

    raw = load_pth_numpy(pth_path)
    bert, bert_enc = _strip_mod(raw["bert"]), _strip_mod(raw["bert_encoder"])
    pred, dec, tenc = _strip_mod(raw["predictor"]), _strip_mod(raw["decoder"]), _strip_mod(raw["text_encoder"])

    tensors: list[tuple[str, bytes, list[int], str]] = []

    def add(name: str, arr: np.ndarray) -> None:
        arr = np.ascontiguousarray(arr)
        tensors.append((name, arr.tobytes(), list(arr.shape), str(arr.dtype)))

    _pack_kokoro_albert_and_tenc(add, bert, bert_enc, tenc)
    _pack_kokoro_predictor(add, pred, bert, sdk, sdk_mod)
    _pack_kokoro_decoder_and_gen(add, dec, dec_dtype, conv_stream_fn, include_conv_post_f16)
    index, offset = _write_kokoro_tfw(out_path, tensors)
    meta = {
        "sig": sig, "format": "kokoro_v1", "total_bytes": offset,
        "n_tensors": len(index), "config": cfg, "tensors": index,
    }
    atomic_write_text(meta_path, json.dumps(meta, indent=1))
    return out_path


def load_voice_pt_numpy(pt_path: pathlib.Path) -> np.ndarray:
    """Load a Kokoro voice .pt tensor [510, 1, 256] without importing torch."""
    return np.ascontiguousarray(load_torch_zip(pt_path), dtype=np.float32)


def main(pack_fn: Any = None) -> None:
    import sys
    import time

    if len(sys.argv) < 3:
        print("Usage: python pack_kokoro_weights.py <model_dir> <out.tfw>")
        sys.exit(2)
    packer = pack_kokoro_weights if pack_fn is None else pack_fn
    t0 = time.perf_counter()
    out = packer(sys.argv[1], sys.argv[2], force=True)
    dt = time.perf_counter() - t0
    meta = json.loads(pathlib.Path(str(out) + ".json").read_text(encoding="utf-8"))
    print(
        f"Packed {out} ({out.stat().st_size / 1e6:.2f} MB, {meta['n_tensors']} tensors) in {dt:.2f} s"
    )


if __name__ == "__main__":
    main()
