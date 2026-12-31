# SPDX-License-Identifier: MIT
"""Pack local Surya SegFormer heatmap checkpoints, folding the decoder BatchNorm."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ..tfw import TfwWriter, cache_is_fresh, source_signature, tfw_sidecar_path
from .idefics3_vlm import _TensorStore

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "1"

FORMAT = "tfw_surya_segformer"


def _configuration(raw: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "hidden_sizes",
        "depths",
        "mlp_ratios",
        "sr_ratios",
        "patch_sizes",
        "strides",
        "num_attention_heads",
    )
    stages = raw.get("num_encoder_blocks", 0)
    if (
        raw.get("model_type") != "segformer"
        or "SegformerForRegressionMask" not in raw.get("architectures", [])
        or raw.get("hidden_act") != "gelu"
        or raw.get("num_channels") != 3
        or not raw.get("reshape_last_stage")
        or not 1 <= stages <= 4
    ):
        raise ValueError("Expected a Surya SegFormer regression checkpoint")
    c = {key: raw[key] for key in keys}
    if any(
        len(values) != stages or any(type(v) is not int or v <= 0 for v in values)
        for values in c.values()
    ):
        raise ValueError("Invalid SegFormer stage dimensions")
    for width, h, window in zip(
        c["hidden_sizes"], c["num_attention_heads"], c["patch_sizes"]
    ):
        if width % h or width // h > 64 or window % 2 != 1:
            raise ValueError("Unsupported SegFormer attention or convolution geometry")
    c["projection"] = int(raw["decoder_layer_hidden_size"])
    c["decoder"] = int(raw["decoder_hidden_size"])
    c["labels"] = raw["id2label"]
    c["eps"] = float(raw["layer_norm_eps"])
    if not (
        c["projection"] > 0
        and c["decoder"] > 0
        and c["eps"] > 0
        and set(c["labels"]) == {str(i) for i in range(len(c["labels"]))}
        and c["labels"]
    ):
        raise ValueError("Invalid Surya decoder or label configuration")
    return c


def _tensors(store: _TensorStore, c: dict[str, Any]) -> Iterator[tuple[str, Any]]:
    def get(name: str, *shape: int) -> Any:
        return store.get(name, shape)

    def affine(name: str, output: int, *input_shape: int) -> tuple[Any, Any]:
        return get(name + ".weight", output, *input_shape), get(name + ".bias", output)

    def pair(name: str, tensors: Sequence[Any]) -> list[tuple[str, Any]]:
        return [(name + ".w", tensors[0]), (name + ".b", tensors[1])]

    encoder = "segformer.encoder."
    previous = 3
    for i, width in enumerate(c["hidden_sizes"]):
        stage = str(i)
        size = c["patch_sizes"][i]
        sr = c["sr_ratios"][i]
        ff = width * c["mlp_ratios"][i]
        pe = encoder + f"patch_embeddings.{i}."
        yield from pair(
            stage + ".embed", affine(pe + "proj", width, previous, size, size)
        )
        yield from pair(stage + ".initial", affine(pe + "layer_norm", width))
        yield from pair(stage + ".post", affine(encoder + f"layer_norm.{i}", width))
        yield from pair(
            stage + ".proj",
            affine(f"decode_head.linear_c.{i}.proj", c["projection"], width),
        )
        previous = width
        for j in range(c["depths"][i]):
            packed = f"{i}.{j}."
            prefix = encoder + f"block.{i}.{j}."
            att = prefix + "attention.self."
            mlp = prefix + "mlp."
            yield from pair(packed + "n1", affine(prefix + "layer_norm_1", width))
            yield from pair(packed + "n2", affine(prefix + "layer_norm_2", width))
            yield from pair(packed + "query", affine(att + "query", width, width))
            key = affine(att + "key", width, width)
            value = affine(att + "value", width, width)
            yield from pair(
                packed + "kv", tuple(np.concatenate((a, b)) for a, b in zip(key, value))
            )
            if sr > 1:
                yield from pair(
                    packed + "reduce", affine(att + "sr", width, width, sr, sr)
                )
                yield from pair(packed + "rn", affine(att + "layer_norm", width))
            yield from pair(
                packed + "out", affine(prefix + "attention.output.dense", width, width)
            )
            yield from pair(packed + "up", affine(mlp + "dense1", ff, width))
            yield from pair(packed + "dw", affine(mlp + "dwconv.dwconv", ff, 1, 3, 3))
            yield from pair(packed + "down", affine(mlp + "dense2", width, ff))
    width = c["decoder"]
    bn = "decode_head.batch_norm."
    gain = get(bn + "weight", width) / np.sqrt(
        get(bn + "running_var", width) + np.float32(1e-5)
    )
    w = get(
        "decode_head.linear_fuse.weight",
        width,
        c["projection"] * len(c["hidden_sizes"]),
        1,
        1,
    )
    yield from pair(
        "fuse",
        (
            w.reshape(width, -1) * gain[:, None],
            get(bn + "bias", width) - get(bn + "running_mean", width) * gain,
        ),
    )
    yield from pair(
        "classifier", affine("decode_head.classifier", len(c["labels"]), width, 1, 1)
    )


def pack_surya_detection_weights(
    checkpoint_dir: str | os.PathLike[str], out_path: str | os.PathLike[str]
) -> Path:
    """Pack caller-provided safetensors from a local surya_det2 or surya_layout2 directory."""
    model = Path(checkpoint_dir)
    out_path = Path(out_path)
    config_path = model / "config.json"
    files = sorted(model.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No safetensors in {model}")
    signature = source_signature(
        config_path, *files, version=f"surya-segformer-{PACK_VERSION}"
    )
    if cache_is_fresh(tfw_sidecar_path(out_path), signature, out_path):
        return out_path
    c = _configuration(json.loads(config_path.read_text(encoding="utf-8")))
    store = _TensorStore(model)
    writer = TfwWriter(out_path)
    try:
        for name, value in _tensors(store, c):
            writer.write_tensor(name, np.ascontiguousarray(value, dtype="<f4"))
    except BaseException as error:
        writer._out.__exit__(type(error), error, error.__traceback__)
        raise
    finally:
        store.close()
    return writer.finish({"format": FORMAT, "config": c, "source_signature": signature})


RECOGNITION_FORMAT = "tfw_surya_rec2"


def _int(value: Any, name: str, maximum: int = 131072) -> int:
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"Invalid Surya rec2 {name}")
    return value


def _positive(value: Any, name: str) -> float:
    if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid Surya rec2 {name}")
    return float(value)


def _stack(raw: dict[str, Any], causal: bool) -> dict[str, Any]:
    width, hidden, h, kv, d, memory, vocab, depth = (
        _int(raw.get(k), k)
        for k in (
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "encoder_hidden_size",
            "vocab_size",
            "num_hidden_layers",
        )
    )
    if (
        raw.get("causal") is not causal
        or raw.get("attention_bias") is not False
        or raw.get("hidden_activation") != "gelu_pytorch_tanh"
        or raw.get("rope_scaling") is not None
        or width != h * d
        or h % kv
        or d not in (32, 48, 64, 80, 96, 128)
        or depth > 64
    ):
        raise ValueError("Unsupported Surya rec2 attention or MLP geometry")

    def indices(name: str) -> set[int]:
        values = raw.get(name)
        if (
            not isinstance(values, list)
            or any(type(i) is not int or not 0 <= i < depth for i in values)
            or len(set(values)) != len(values)
        ):
            raise ValueError(f"Invalid Surya rec2 {name}")
        return set(values)

    self_layers, cross_layers = (
        indices("self_attn_layers"),
        indices("cross_attn_layers"),
    )
    return dict(
        width=width,
        ff=hidden,
        heads=h,
        kv=kv,
        dim=d,
        memory=memory,
        vocab=vocab,
        causal=causal,
        flags=[
            (int(i in self_layers) | 2 * int(i in cross_layers)) for i in range(depth)
        ],
        eps=_positive(raw.get("rms_norm_eps"), "rms_norm_eps"),
        theta=_positive(raw.get("rope_theta"), "rope_theta"),
    )


def _validate_surya_header(raw: Any) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    vision, learned, decoder = (raw.get(k) for k in ("encoder", "text_encoder", "decoder"))
    if (
        raw.get("model_type") != "vision-encoder-decoder"
        or "OCREncoderDecoderModel" not in raw.get("architectures", [])
        or not all(isinstance(s, dict) for s in (vision, learned, decoder))
        or vision.get("model_type") != "donut-swin"
        or vision.get("num_channels") != 3
        or vision.get("hidden_act") != "gelu"
        or vision.get("use_absolute_embeddings") is not True
        or vision.get("qkv_bias") not in (True, False)
    ):
        raise ValueError("Expected a Surya rec2 Donut-Swin encoder-decoder")
    return vision, learned, decoder


def _build_surya_stages(
    vision: dict[str, Any], height: int, width: int, patch: int, window: int, embed: int, ratio: float
) -> tuple[list[dict[str, Any]], int, int]:
    depth, heads, kv = (vision.get(k) for k in ("depths", "num_heads", "num_kv_heads"))
    if (
        not all(isinstance(a, list) for a in (depth, heads, kv))
        or not 1 <= len(depth) == len(heads) == len(kv) <= 5
    ):
        raise ValueError("Invalid Surya rec2 Swin stage lists")
    stages: list[dict[str, Any]] = []
    w, h = (width + patch - 1) // patch, (height + patch - 1) // patch
    for i, (n, q, k) in enumerate(zip(depth, heads, kv)):
        c = embed << i
        n, q, k = _int(n, "depths", 64), _int(q, "num_heads", 128), _int(k, "num_kv_heads", 128)
        d, ff = c // q, int(c * ratio)
        if min(w, h) < window or c % q or q % k or d > 128 or c * ratio != ff:
            raise ValueError("Unsupported Surya rec2 Swin geometry")
        stages.append(dict(width=w, height=h, channels=c, depth=n, heads=q, kv=k, dim=d, ff=ff))
        if i < len(depth) - 1:
            w, h = (w + 1) // 2, (h + 1) // 2
    return stages, w, h


def recognition_configuration(raw: Any) -> dict[str, Any]:
    """Validate the reference checkpoint architecture and derive dispatch shapes."""
    vision, learned, decoder = _validate_surya_header(raw)
    image = vision.get("image_size")
    if not isinstance(image, list) or len(image) != 2:
        raise ValueError("Expected Surya rec2 image_size [height, width]")
    height, width = [_int(x, "image_size", 2048) for x in image]
    patch = _int(vision.get("patch_size"), "patch_size", 16)
    window = _int(vision.get("window_size"), "window_size", 16)
    embed = _int(vision.get("embed_dim"), "embed_dim", 1024)
    pos = _int(vision.get("encoder_length"), "encoder_length")
    ratio = _positive(vision.get("mlp_ratio"), "mlp_ratio")
    if ratio > 16:
        raise ValueError("Unsupported Surya rec2 Swin MLP width")
    stages, w, h = _build_surya_stages(vision, height, width, patch, window, embed, ratio)
    vwidth = stages[-1]["channels"]
    text, language = _stack(learned, False), _stack(decoder, True)
    queries = _int(learned.get("query_token_count"), "query_token_count", 4096)
    if (
        vwidth != vision.get("hidden_size")
        or w * h > pos
        or text["memory"] != vwidth
        or language["memory"] != text["width"]
        or queries > text["vocab"]
    ):
        raise ValueError("Incompatible Surya rec2 stage widths or sequence lengths")
    return dict(
        width=width,
        height=height,
        patch=patch,
        window=window,
        embed=embed,
        positions=pos,
        eps=_positive(vision.get("layer_norm_eps"), "layer_norm_eps"),
        qkv_bias=bool(vision["qkv_bias"]),
        stages=stages,
        queries=queries,
        learned=text,
        decoder=language,
    )


def recognition_tensors(
    c: dict[str, Any],
) -> Iterator[tuple[str, bool, tuple[tuple[str, tuple[int, ...]], ...], bool]]:
    """Yield the packed name, FP32 flag, source shapes, and optional RMS gain shift."""

    def tensor(
        name: str, source: str, *shape: int, fp32: bool = False, gain: bool = False
    ) -> tuple[str, bool, tuple[tuple[str, tuple[int, ...]], ...], bool]:
        return name, fp32, ((source, shape),), gain

    def norm(
        name: str, source: str, width: int, rms: bool = False
    ) -> Iterator[tuple[str, bool, tuple[tuple[str, tuple[int, ...]], ...], bool]]:
        yield tensor(name, source + ".weight", width, fp32=True, gain=rms)
        if not rms:
            yield tensor(name + ".b", source + ".bias", width, fp32=True)

    def affine(
        name: str, source: str, output: int, *inputs: int, bias: bool = True
    ) -> Iterator[tuple[str, bool, tuple[tuple[str, tuple[int, ...]], ...], bool]]:
        yield tensor(name, source + ".weight", output, *inputs)
        if bias:
            yield tensor(name + ".b", source + ".bias", output, fp32=True)

    embed, patch, window = c["embed"], c["patch"], c["window"]
    first = c["stages"][0]
    yield from affine(
        "swin.patch",
        "encoder.embeddings.patch_embeddings.projection",
        embed,
        3,
        patch,
        patch,
    )
    yield from norm("swin.norm", "encoder.embeddings.norm", embed)
    yield tensor(
        "swin.pos",
        "encoder.embeddings.position_embeddings",
        1,
        first["width"] * first["height"] + 1,
        embed,
        fp32=True,
    )
    for i, stage in enumerate(c["stages"]):
        width, kw = stage["channels"], stage["kv"] * stage["dim"]
        base = f"encoder.encoder.layers.{i}."
        for j in range(stage["depth"]):
            p, src = f"swin.{i}.{j}.", base + f"blocks.{j}."
            att = src + "attention.self."
            yield from norm(p + "n1", src + "layernorm_before", width)
            yield from norm(p + "n2", src + "layernorm_after", width)
            qkv = (("query", width), ("key", kw), ("value", kw))
            yield (
                p + "qkv",
                False,
                tuple((att + n + ".weight", (d, width)) for n, d in qkv),
                False,
            )
            if c["qkv_bias"]:
                yield (
                    p + "qkv.b",
                    True,
                    tuple((att + n + ".bias", (d,)) for n, d in qkv),
                    False,
                )
            yield tensor(
                p + "relative",
                att + "relative_position_bias_table",
                (2 * window - 1) ** 2,
                stage["heads"],
                fp32=True,
            )
            yield from affine(p + "out", src + "attention.output.dense", width, width)
            yield from affine(p + "up", src + "intermediate.dense", stage["ff"], width)
            yield from affine(p + "down", src + "output.dense", width, stage["ff"])
        if i + 1 < len(c["stages"]):
            p = f"swin.{i}."
            yield from norm(p + "merge_norm", base + "downsample.norm", 4 * width)
            yield from affine(
                p + "merge",
                base + "downsample.reduction",
                2 * width,
                4 * width,
                bias=False,
            )
    yield tensor(
        "swin.final_pos",
        "encoder.position_embeddings",
        1,
        c["positions"],
        c["stages"][-1]["channels"],
        fp32=True,
    )

    for name, family, spec in (
        ("query", "text_encoder", c["learned"]),
        ("dec", "decoder", c["decoder"]),
    ):
        width, ff, kw = spec["width"], spec["ff"], spec["kv"] * spec["dim"]
        base = family + ".model."
        yield tensor(
            name + ".embed", base + "embed_tokens.weight", spec["vocab"], width
        )
        yield from norm(name + ".final", base + "final_norm", width, rms=True)
        for i, flags in enumerate(spec["flags"]):
            p, src = f"{name}.{i}.", base + f"layers.{i}."
            if flags & 2:
                att = src + "cross_attn_block."
                yield from norm(p + "cn", src + "cross_pre_norm", width, rms=True)
                yield tensor(p + "cq", att + "q_proj.weight", width, width)
                yield (
                    p + "ckv",
                    False,
                    tuple(
                        (att + n + "_proj.weight", (kw, spec["memory"])) for n in "kv"
                    ),
                    False,
                )
                yield from affine(p + "co", att + "o_proj", width, width)
            if flags & 1:
                att = src + "temporal_block."
                yield from norm(p + "sn", src + "temporal_pre_norm", width, rms=True)
                yield (
                    p + "qkv",
                    False,
                    tuple(
                        (att + n + "_proj.weight", (d, width))
                        for n, d in (("q", width), ("k", kw), ("v", kw))
                    ),
                    False,
                )
                yield from affine(p + "so", att + "o_proj", width, width)
            yield from norm(p + "rn", src + "channel_pre_norm", width, rms=True)
            yield (
                p + "gu",
                False,
                tuple(
                    (src + "mlp_block." + n + "_proj.weight", (ff, width))
                    for n in ("gate", "up")
                ),
                False,
            )
            yield tensor(p + "down", src + "mlp_block.down_proj.weight", width, ff)
    yield tensor(
        "dec.head",
        "decoder.lm_head.weight",
        c["decoder"]["vocab"],
        c["decoder"]["width"],
    )


def packed_shape(sources: Sequence[tuple[str, tuple[int, ...]]]) -> tuple[int, ...]:
    first = sources[0][1]
    return (sum(s[0] for _, s in sources), *first[1:]) if len(sources) > 1 else first


def pack_surya_recognition_weights(
    checkpoint_dir: str | os.PathLike[str], out_path: str | os.PathLike[str]
) -> Path:
    """Pack local Surya rec2 safetensors for either native backend."""
    model, path = Path(checkpoint_dir), Path(out_path)
    config_path = model / "config.json"
    files = sorted(model.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No safetensors in {model}")
    signature = source_signature(
        config_path, *files, version=f"surya-rec2-{PACK_VERSION}"
    )
    if cache_is_fresh(tfw_sidecar_path(path), signature, path):
        return path
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = recognition_configuration(raw)
    store = _TensorStore(model)
    extents: dict[str, dict[str, Any]] = {}
    writer = TfwWriter(path)
    try:
        for name, fp32, sources, gain in recognition_tensors(cfg):
            parts = [store.get(key, shape) for key, shape in sources]
            value = parts[0] if len(parts) == 1 else np.concatenate(parts)
            if gain:
                value = value + np.float32(1)
            dtype = "<f4" if fp32 else "<f2"
            value = np.ascontiguousarray(value, dtype=dtype)
            offset = writer.write_tensor(name, value)
            extents[name] = dict(
                offset=offset, nbytes=value.nbytes, shape=value.shape, dtype=dtype
            )
    except BaseException as error:
        writer._out.__exit__(type(error), error, error.__traceback__)
        raise
    finally:
        store.close()
    return writer.finish(
        dict(
            format=RECOGNITION_FORMAT,
            config=raw,
            tensors=extents,
            source_signature=signature,
        )
    )
