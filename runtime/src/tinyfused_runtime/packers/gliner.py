# SPDX-License-Identifier: Apache-2.0
"""Pack GLiNER markerV0 checkpoints into the portable FP16/FP32 TFW format."""

from __future__ import annotations

import argparse
import fcntl
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any

import numpy as np  # type: ignore[import-not-found]

from ._tfw import (
    TFW_PAGE_ALIGN,
    TFW_TENSOR_ALIGN,
    TorchZip,
    align_up,
    atomic_tfw_output,
    atomic_write_text,
    cache_is_fresh,
    default_cache_dir,
    source_signature,
    tfw_sidecar_path,
    validate_tfw,
)

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "gliner-1"

MODEL_ID = "urchade/gliner_small-v2.1"
PACKER_FORMAT = "tfw_gliner"
_BERT_MODEL_TYPES = {"bert", "roberta"}
_DEBERTA_MODEL_TYPES = {"deberta-v2", "deberta-v3"}
_TEXT = "token_rep_layer.bert_layer.model."
_LABEL = "token_rep_layer.labels_encoder.model."
Shape = tuple[int, ...]
Take = Callable[[str, Shape], np.ndarray]


class _Pack:
    def __init__(self, handle: IO[bytes], *, fp32: bool = False) -> None:
        self.handle = handle
        self.fp32 = fp32
        self.tensors: dict[str, Any] = {}

    def pad(self, alignment: int) -> int:
        offset = self.handle.tell()
        aligned = align_up(offset, alignment)
        self.handle.write(bytes(aligned - offset))
        return aligned

    def put(self, name: str, array: np.ndarray, dtype: str) -> None:
        if self.fp32:
            dtype = "f32"
        with np.errstate(over="ignore", invalid="ignore"):
            value = np.asarray(
                array, dtype="<f2" if dtype == "f16" else "<f4", order="C"
            )
        if not np.isfinite(value).all():
            raise ValueError(f"{name} contains values outside the packed dtype")
        offset = self.pad(TFW_TENSOR_ALIGN)
        self.handle.write(memoryview(value).cast("B"))
        self.tensors[name] = dict(
            offset=offset, nbytes=value.nbytes, dtype=dtype, shape=list(value.shape)
        )

    def linear(self, name: str, key: str, dims: tuple[int, int], take: Take) -> None:
        self.put(name + ".w", take(key + ".weight", dims), "f16")
        self.put(name + ".b", take(key + ".bias", (dims[0],)), "f32")

    def norm(self, name: str, key: str, dim: int, take: Take) -> None:
        self.put(name + ".w", take(key + ".weight", (dim,)), "f32")
        self.put(name + ".b", take(key + ".bias", (dim,)), "f32")


def _dimension(cfg: dict[str, Any], key: str, minimum: int, maximum: int) -> int:
    value = cfg.get(key)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"Invalid GLiNER dimension {key}: {value!r}")
    return value


def _parse_relative_pos(
    cfg: dict[str, Any], positions: int
) -> tuple[int, int, int, int]:
    kinds = cfg.get("pos_att_type", ("c2p", "p2c"))
    if isinstance(kinds, str):
        kinds = kinds.split("|")
    if (
        not cfg.get("relative_attention", True)
        or not cfg.get("share_att_key", True)
        or set(kinds) != {"c2p", "p2c"}
    ):
        raise ValueError("Expected DeBERTa-v3 shared c2p and p2c projections")
    rel_max = int(cfg.get("max_relative_positions", -1))
    rel_max = positions if rel_max < 1 else rel_max
    buckets = max(0, int(cfg.get("position_buckets", -1)))
    span = buckets or rel_max
    bad_buckets = bool(buckets) and (
        buckets < 4 or buckets % 2 != 0 or rel_max <= buckets // 2 + 1
    )
    if span > 2048 or not 2 <= rel_max <= 65536 or bad_buckets:
        raise ValueError("Unsupported GLiNER relative position geometry")
    if not cfg.get("position_biased_input", False):
        positions = 0
    return positions, span, buckets, rel_max


def _parse_encoder_config(cfg: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    architecture = cfg.get("model_type")
    relative = architecture in _DEBERTA_MODEL_TYPES
    if not relative and architecture not in _BERT_MODEL_TYPES:
        raise ValueError(f"Unsupported GLiNER encoder {architecture!r}")
    d = _dimension(cfg, "hidden_size", 1, 2048)
    heads = _dimension(cfg, "num_attention_heads", 1, d)
    if d % heads or cfg.get("attention_head_size", d // heads) != d // heads:
        raise ValueError("Invalid GLiNER attention head size")
    vocab = _dimension(cfg, "vocab_size", 1, 2_000_000)
    feed = _dimension(cfg, "intermediate_size", 1, 16384)
    layers = _dimension(cfg, "num_hidden_layers", 1, 64)
    positions = _dimension(cfg, "max_position_embeddings", 1, 8192)
    types = _dimension(
        {"types": cfg.get("type_vocab_size", 0 if relative else 2)}, "types", 0, 256
    )
    if cfg.get("embedding_size", d) != d or cfg.get("conv_kernel_size", 0):
        raise ValueError("Unsupported GLiNER embedding projection or convolution")
    eps = float(cfg.get("layer_norm_eps", 1e-7 if relative else 1e-12))
    act = cfg.get("hidden_act", "gelu")
    if (
        not np.isfinite(eps)
        or not np.isfinite(np.float32(eps))
        or np.float32(eps) <= 0
        or act not in ("gelu", "gelu_new")
    ):
        raise ValueError("Unsupported GLiNER normalization or activation")
    if relative:
        positions, span, buckets, rel_max = _parse_relative_pos(cfg, positions)
    else:
        if cfg.get("position_embedding_type", "absolute") != "absolute":
            raise ValueError("Expected absolute position embeddings")
        span = buckets = rel_max = 0
    pad_id = cfg.get("pad_token_id", 1 if architecture == "roberta" else 0)
    if type(pad_id) is not int or not 0 <= pad_id < vocab:
        raise ValueError("Invalid GLiNER pad token ID")
    values = dict(
        vocab=vocab,
        hidden=d,
        heads=heads,
        feed=feed,
        layers=layers,
        positions=positions,
        types=types,
        rel_span=span,
        buckets=buckets,
        rel_max=rel_max,
        eps=eps,
        gelu_tanh=int(act == "gelu_new"),
        architecture="deberta-v3" if relative else architecture,
        pad_id=pad_id,
    )
    return values, relative


def _encoder(
    pack: _Pack,
    meta: dict[str, Any],
    name: str,
    prefix: str,
    cfg: dict[str, Any],
    take: Take,
    output: int,
) -> None:
    values, relative = _parse_encoder_config(cfg)
    d, feed, layers = values["hidden"], values["feed"], values["layers"]
    vocab, positions, types, span = (
        values["vocab"],
        values["positions"],
        values["types"],
        values["rel_span"],
    )
    name += "."
    meta.update({name + key: value for key, value in values.items()})
    emb = prefix + "embeddings."
    pack.put(name + "embed", take(emb + "word_embeddings.weight", (vocab, d)), "f16")
    if positions:
        pack.put(
            name + "pos",
            take(emb + "position_embeddings.weight", (positions, d)),
            "f16",
        )
    if types:
        pack.put(
            name + "type", take(emb + "token_type_embeddings.weight", (types, d)), "f16"
        )
    pack.norm(name + "embed_norm", emb + "LayerNorm", d, take)
    if span:
        enc = prefix + "encoder."
        pack.put(
            name + "relative", take(enc + "rel_embeddings.weight", (2 * span, d)), "f16"
        )
        if "layer_norm" not in cfg.get("norm_rel_ebd", "layer_norm"):
            raise ValueError(
                "Expected normalized DeBERTa-v3 relative position embeddings"
            )
        pack.norm(name + "rel_norm", enc + "LayerNorm", d, take)
    for layer in range(layers):
        src = prefix + f"encoder.layer.{layer}."
        dst = name + f"layer.{layer}."
        qkv = [
            src + "attention.self." + k + ("_proj" if relative else "")
            for k in ("query", "key", "value")
        ]
        pack.put(
            dst + "qkv.w",
            np.concatenate([take(k + ".weight", (d, d)) for k in qkv]),
            "f16",
        )
        pack.put(
            dst + "qkv.b", np.concatenate([take(k + ".bias", (d,)) for k in qkv]), "f32"
        )
        pack.linear(dst + "out", src + "attention.output.dense", (d, d), take)
        pack.norm(dst + "attn_norm", src + "attention.output.LayerNorm", d, take)
        pack.linear(dst + "up", src + "intermediate.dense", (feed, d), take)
        pack.linear(dst + "down", src + "output.dense", (d, feed), take)
        pack.norm(dst + "ff_norm", src + "output.LayerNorm", d, take)
    if d != output:
        key = "projection" if name == "text." else "labels_projection"
        pack.linear(name + "project", "token_rep_layer." + key, (output, d), take)


def _head(pack: _Pack, meta: dict[str, Any], take: Take) -> None:
    d = meta["hidden"]
    span = "span_rep_layer.span_rep_layer."
    for name, prefix, k in (
        ("start", span + "project_start", d),
        ("end", span + "project_end", d),
        ("span", span + "out_project", 2 * d),
        ("prompt", "prompt_rep_layer", d),
    ):
        width = meta[name + ".width"]
        pack.linear(name + ".in", prefix + ".0", (width, k), take)
        pack.linear(name + ".out", prefix + ".3", (d, width), take)
    if meta["rnn"]:
        base = "rnn.lstm."
        input_w, recurrent, bias = [], [], []
        for tail in ("_l0", "_l0_reverse"):
            input_w.append(take(base + "weight_ih" + tail, (2 * d, d)))
            recurrent.append(take(base + "weight_hh" + tail, (2 * d, d // 2)))
            bias.append(
                take(base + "bias_ih" + tail, (2 * d,)).astype(np.float32)
                + take(base + "bias_hh" + tail, (2 * d,)).astype(np.float32)
            )
        pack.put("lstm.in.w", np.concatenate(input_w), "f16")
        pack.put("lstm.in.b", np.concatenate(bias), "f32")
        pack.put("lstm.rec", np.concatenate(recurrent).T, "f16")


def _metadata(hidden: int, max_width: int, bi: bool, rnn: int) -> dict[str, Any]:
    if (
        not 1 <= hidden <= 2048
        or not 1 <= max_width <= 64
        or (rnn and (hidden % 2 or hidden > 1024))
    ):
        raise ValueError("Unsupported GLiNER span or LSTM geometry")
    return dict(
        format=PACKER_FORMAT,
        version=1,
        hidden=hidden,
        max_width=max_width,
        bi_encoder=int(bi),
        rnn=rnn,
        **{name + ".width": 4 * hidden for name in ("start", "end", "span", "prompt")},
    )


@contextmanager
def _checkpoint(path: Path) -> Iterator[tuple[set[str], Callable[[str], np.ndarray]]]:
    if path.suffix == ".safetensors":
        from safetensors import safe_open  # type: ignore[import-not-found]

        with safe_open(str(path), framework="np") as handle:
            yield set(handle.keys()), handle.get_tensor
    else:
        with TorchZip(path) as reader:
            state = reader.load()
            if "state_dict" in state:
                state = state["state_dict"]
            yield set(state), lambda key: reader.array(state[key])


def _resolve(model: str | Path) -> Path:
    directory = Path(model).expanduser()
    if directory.is_dir():
        return directory
    if isinstance(model, Path) or directory.is_absolute():
        raise FileNotFoundError(directory)
    from huggingface_hub import hf_hub_download, list_repo_files  # type: ignore[import-not-found]

    files = set(list_repo_files(model))
    weights = next(
        (name for name in ("model.safetensors", "pytorch_model.bin") if name in files),
        None,
    )
    if weights is None:
        raise ValueError("GLiNER repository has no supported checkpoint")
    hf_hub_download(model, "gliner_config.json")
    for name in ("config.json", "encoder_config.json", "labels_encoder_config.json"):
        if name in files:
            hf_hub_download(model, name)
    return Path(hf_hub_download(model, weights)).parent


def _config(
    directory: Path, model: dict[str, Any], *, label: bool
) -> tuple[dict[str, Any], Path | None]:
    field = "labels_encoder_config" if label else "encoder_config"
    embedded = model.get(field)
    if isinstance(embedded, dict):
        return embedded.copy(), None
    local = [directory / (field + ".json")]
    if not label:
        local.append(directory / "config.json")
    for candidate in local:
        if candidate.is_file():
            cfg = json.loads(candidate.read_text(encoding="utf-8"))
            if cfg.get("model_type") in _BERT_MODEL_TYPES | _DEBERTA_MODEL_TYPES:
                return cfg, candidate
    base = model.get("labels_encoder" if label else "model_name")
    if not isinstance(base, str):
        raise ValueError(f"Missing GLiNER {field}")
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(base, "config.json"))
    return json.loads(path.read_text(encoding="utf-8")), path


def _write(output: Path, meta: dict[str, Any], fill: Callable[[_Pack], None]) -> Path:
    with atomic_tfw_output(output) as handle:
        pack = _Pack(handle, fp32=meta.get("precision") == "fp32")
        fill(pack)
        meta["total_bytes"] = pack.pad(TFW_PAGE_ALIGN)
        meta["tensors"] = pack.tensors
    atomic_write_text(tfw_sidecar_path(output), json.dumps(meta, indent=2) + "\n")
    return output


def _validate_gliner_source(
    directory: Path,
) -> tuple[dict[str, Any], Path, Path, bool]:
    config_path = directory / "gliner_config.json"
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if (
        cfg.get("span_mode", "markerV0") != "markerV0"
        or cfg.get("subtoken_pooling", "first") != "first"
    ):
        raise ValueError("Expected GLiNER markerV0 with first-subword pooling")
    if any(cfg.get(k) for k in ("post_fusion_schema", "labels_decoder", "fuse_layers")):
        raise ValueError("Unsupported GLiNER fusion or decoder")
    weights = next(
        (directory / f for f in ("model.safetensors", "pytorch_model.bin") if (directory / f).is_file()),
        None,
    )
    if weights is None:
        raise FileNotFoundError(f"No supported GLiNER checkpoint in {directory}")
    bi = bool(cfg.get("labels_encoder") or cfg.get("labels_encoder_config"))
    return cfg, config_path, weights, bi


def _build_gliner_meta(
    cfg: dict[str, Any],
    keys: Any,
    read: Callable[[str], np.ndarray],
    root: str,
    bi: bool,
    fp32: bool,
    signature: str,
) -> dict[str, Any]:
    has_rnn = not bi and (
        cfg.get("has_rnn") or any(key.startswith(root + "rnn.lstm.") for key in keys)
    )
    if has_rnn and (root + "rnn.lstm.weight_ih_l1") in keys:
        raise ValueError("Expected a single GLiNER LSTM layer")
    rnn = (1 if cfg.get("rnn_residual", False) else 2) if has_rnn else 0
    meta = _metadata(
        _dimension(cfg, "hidden_size", 1, 2048),
        _dimension(cfg, "max_width", 1, 64),
        bi,
        rnn,
    )
    if fp32:
        meta["precision"] = "fp32"
    meta["source_signature"] = signature
    for key, prefix in (
        ("start", "project_start"),
        ("end", "project_end"),
        ("span", "out_project"),
        ("prompt", ""),
    ):
        base = "span_rep_layer.span_rep_layer." + prefix if prefix else "prompt_rep_layer"
        tensor = root + base + ".0.weight"
        if tensor not in keys or not 1 <= read(tensor).shape[0] <= 16384:
            raise ValueError(f"Invalid GLiNER checkpoint projection {base}")
        meta[key + ".width"] = read(tensor).shape[0]
    return meta


def _make_gliner_take(
    keys: Any, read: Callable[[str], np.ndarray], root: str
) -> Callable[[str, Shape], np.ndarray]:
    def take(key: str, size: Shape) -> np.ndarray:
        if root + key not in keys:
            raise ValueError(f"Missing GLiNER checkpoint tensor {key}")
        value = read(root + key)
        if value.shape != size or value.dtype.kind != "f":
            raise ValueError(f"Invalid GLiNER checkpoint tensor {key}: expected {size}")
        return value

    return take


def _fill_gliner_pack(
    pack: _Pack,
    meta: dict[str, Any],
    keys: Any,
    read: Callable[[str], np.ndarray],
    root: str,
    bi: bool,
    text_cfg: dict[str, Any],
    label_cfg: dict[str, Any],
) -> None:
    take = _make_gliner_take(keys, read, root)
    encoders = [("text", _TEXT, text_cfg)]
    if bi:
        encoders.append(("label", _LABEL, label_cfg))
    for name, prefix, enc in encoders:
        key = root + prefix + "embeddings.word_embeddings.weight"
        if key not in keys:
            raise ValueError(f"Missing GLiNER {name} embeddings")
        enc["vocab_size"] = read(key).shape[0]
        _encoder(pack, meta, name, prefix, enc, take, meta["hidden"])
    _head(pack, meta, take)


def pack_gliner_weights(
    model_id_or_dir: str | Path,
    out_tfw_path: str | Path,
    *,
    force: bool = False,
    fp32: bool = False,
) -> Path:
    """Pack a local or Hub markerV0 checkpoint with supported text/label backbones."""
    directory = _resolve(model_id_or_dir)
    cfg, config_path, weights, bi = _validate_gliner_source(directory)
    text_cfg, text_path = _config(directory, cfg, label=False)
    label_cfg, label_path = _config(directory, cfg, label=True) if bi else ({}, None)
    paths = [weights, config_path, *(p for p in (text_path, label_path) if p is not None)]
    signature = source_signature(*paths, version=PACK_VERSION + ("-fp32" if fp32 else ""))
    output = Path(out_tfw_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(output.suffix + ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not force and cache_is_fresh(tfw_sidecar_path(output), signature, output):
            try:
                validate_tfw(output)
                return output
            except (OSError, ValueError):
                pass
        with _checkpoint(weights) as (keys, read):
            root = "" if _TEXT + "embeddings.word_embeddings.weight" in keys else "model."
            meta = _build_gliner_meta(cfg, keys, read, root, bi, fp32, signature)
            return _write(
                output,
                meta,
                lambda pack: _fill_gliner_pack(pack, meta, keys, read, root, bi, text_cfg, label_cfg),
            )


def pack_gliner_synthetic(
    out_tfw_path: str | Path,
    *,
    seed: int = 0,
    architecture: str = "deberta-v3",
    bi_encoder: bool = False,
    label_architecture: str = "bert",
    rnn: bool = True,
    hidden: int = 32,
    encoder_hidden: int = 48,
    heads: int = 4,
    layers: int = 2,
    max_width: int = 4,
) -> Path:
    """Write deterministic weights with nonzero biases, embedding projections and position terms."""
    meta = _metadata(hidden, max_width, bi_encoder, int(rnn))
    rng = np.random.default_rng(seed)

    def take(key: str, shape: Shape) -> np.ndarray:
        if key.endswith("LayerNorm.weight"):
            return 1 + rng.normal(0, 0.04, shape)
        scale = 0.35 / np.sqrt(shape[-1]) if len(shape) > 1 else 0.035
        return rng.normal(0, scale, shape).astype(np.float32)

    def config(kind: str) -> dict[str, Any]:
        return dict(
            model_type=kind,
            hidden_size=encoder_hidden,
            num_attention_heads=heads,
            intermediate_size=encoder_hidden * 2,
            num_hidden_layers=layers,
            type_vocab_size=2,
            vocab_size=256,
            max_position_embeddings=256,
            position_buckets=16,
            layer_norm_eps=1e-5,
        )

    def fill(pack: _Pack) -> None:
        _encoder(pack, meta, "text", _TEXT, config(architecture), take, hidden)
        if bi_encoder:
            _encoder(
                pack, meta, "label", _LABEL, config(label_architecture), take, hidden
            )
        _head(pack, meta, take)

    return _write(Path(out_tfw_path), meta, fill)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default=MODEL_ID)
    parser.add_argument("-o", "--out", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    default_name = Path(args.model).name + ".tfw"
    print(
        pack_gliner_weights(
            args.model,
            args.out or default_cache_dir("gliner") / default_name,
            force=args.force,
        )
    )


if __name__ == "__main__":
    main()
