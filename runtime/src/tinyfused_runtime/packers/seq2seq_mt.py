# SPDX-License-Identifier: MIT
"""Pack local Marian and M2M100-family checkpoints into the shared GPU format."""

from __future__ import annotations

import json
import zipfile
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._tfw import (
    TFW_PAGE_ALIGN,
    TFW_TENSOR_ALIGN,
    TorchZip,
    atomic_tfw_output,
    atomic_write_text,
    tfw_sidecar_path,
)

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "2"

ReadTensor = Callable[[str], np.ndarray]


def _config(config: dict[str, Any], decoder_quant: str) -> dict[str, Any]:
    model_type = config["model_type"]
    if model_type not in {"marian", "m2m_100"}:
        raise ValueError(f"Unsupported translation model_type {model_type!r}")
    if decoder_quant not in {"fp16", "bf12", "q8", "q4"}:
        raise ValueError("decoder_quant must be 'fp16', 'bf12', 'q8' or 'q4'")
    marian = model_type == "marian"
    activation = config.get("activation_function", "gelu" if marian else "relu")
    if activation == "swish":
        activation = "silu"
    if activation not in ({"silu", "gelu"} if marian else {"relu"}):
        raise ValueError(f"Unsupported activation {activation!r}")
    if marian and (
        config.get("normalize_before")
        or config.get("normalize_embedding")
        or config.get("add_final_layer_norm")
        or not config.get("static_position_embeddings", True)
    ):
        raise ValueError(
            "Unsupported Marian normalization or positional embedding layout"
        )
    vocab = config["vocab_size"]
    if config.get("decoder_vocab_size") not in (None, vocab):
        raise ValueError("Different source and target vocabulary sizes are unsupported")
    pad = config["pad_token_id"]
    if not marian and pad != 1:
        raise ValueError("M2M100-family padding index must be 1")
    return {
        "format": "tfw_seq2seq_mt",
        "version": 1,
        "arch": "marian" if marian else "nllb",
        "decoder_quant": decoder_quant,
        "activation": activation,
        "d_model": config["d_model"],
        "vocab_size": vocab,
        "enc_heads": config["encoder_attention_heads"],
        "dec_heads": config["decoder_attention_heads"],
        "enc_layers": config["encoder_layers"],
        "dec_layers": config["decoder_layers"],
        "enc_ffn_dim": config["encoder_ffn_dim"],
        "dec_ffn_dim": config["decoder_ffn_dim"],
        "max_positions": config["max_position_embeddings"],
        "pad_token_id": pad,
        "decoder_start_token_id": config["decoder_start_token_id"],
        "eos_token_id": config["eos_token_id"],
        "suppress_token_id_plus_one": pad + 1 if marian else 0,
        "scale_embedding": config.get("scale_embedding", not marian),
        "layer_norm_eps": config.get("layer_norm_eps", 1e-5),
        "shared_embeddings": config.get("share_encoder_decoder_embeddings", True),
        "tied_head": config.get("tie_word_embeddings", True),
    }


def _first(read: ReadTensor, *keys: str) -> np.ndarray:
    for key in keys:
        try:
            return read(key)
        except KeyError:
            continue
    raise KeyError(f"Checkpoint has none of {keys}")


def _positions(meta: dict[str, Any]) -> np.ndarray:
    d, count = meta["d_model"], meta["max_positions"]
    pre = meta["arch"] == "nllb"
    if d < 8 or d % 8:
        raise ValueError("d_model must be a positive multiple of eight")
    base = np.arange(d // 2, dtype=np.float64) / (d // 2 - int(pre))
    phase = np.arange(count + 2 * int(pre))[:, None] * np.power(10000.0, -base)
    table = np.concatenate((np.sin(phase), np.cos(phase)), axis=1)
    if pre:
        table[meta["pad_token_id"]] = 0
    return table


class _Seq2SeqWriter:
    def __init__(self, output: Any, read: ReadTensor, d_model: int, decoder_quant: str) -> None:
        self.output = output
        self.read = read
        self.d = d_model
        self.decoder_quant = decoder_quant
        self.tensors: dict[str, dict[str, int]] = {}

    def put(self, name: str, array: np.ndarray, shape: tuple[int, ...], dtype: str) -> None:
        value = np.asarray(array, dtype=dtype, order="C")
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid tensor {name}, expected finite values of shape {shape}")
        self.output.write(bytes(-self.output.tell() % TFW_TENSOR_ALIGN))
        self.tensors[name] = {"offset": self.output.tell(), "nbytes": value.nbytes}
        self.output.write(memoryview(value).cast("B"))

    def _matrix_q4(self, name: str, value: np.ndarray, n: int, k: int) -> None:
        groups = (k + 31) // 32
        packed4 = np.empty((n, k // 2), dtype=np.uint8)
        scales4 = np.empty((n, groups), dtype=np.float32)
        for start in range(0, n, 2048):
            stop = min(start + 2048, n)
            rows = value[start:stop].astype(np.float32)
            if not np.isfinite(rows).all():
                raise ValueError(f"Non-finite matrix {name}")
            blocks = np.pad(rows, ((0, 0), (0, groups * 32 - k))).reshape(stop - start, groups, 32)
            scale = np.max(np.abs(blocks), axis=2) / 7
            scale[scale == 0] = 1
            scales4[start:stop] = scale
            codes = (np.clip(np.rint(blocks / scale[..., None]), -7, 7) + 8).reshape(stop - start, groups * 32)[:, :k].astype(np.uint8)
            packed4[start:stop] = codes[:, ::2] | (codes[:, 1::2] << 4)
        self.put(name + ".q4", packed4, (n, k // 2), "u1")
        self.put(name + ".scale", scales4, (n, groups), "<f4")

    def _matrix_q8(self, name: str, value: np.ndarray, n: int, k: int) -> None:
        packed = np.empty((n, k), dtype=np.int8)
        scales = np.empty(n, dtype=np.float32)
        for start in range(0, n, 2048):
            stop = min(start + 2048, n)
            rows = value[start:stop].astype(np.float32)
            if not np.isfinite(rows).all():
                raise ValueError(f"Non-finite matrix {name}")
            scale = np.max(np.abs(rows), axis=1) / 127
            scale[scale == 0] = 1
            scales[start:stop] = scale
            packed[start:stop] = np.clip(np.rint(rows / scale[:, None]), -127, 127)
        self.put(name + ".q8", packed, (n, k), "i1")
        self.put(name + ".scale", scales, (n,), "<f4")

    def matrix(self, name: str, value: np.ndarray, n: int, k: int, quantized: bool) -> None:
        if value.shape != (n, k):
            raise ValueError(f"Invalid matrix shape for {name}, expected {(n, k)}")
        if not quantized:
            self.put(name + ".weight", value, (n, k), "<f2")
        elif self.decoder_quant == "q4":
            self._matrix_q4(name, value, n, k)
        else:
            self._matrix_q8(name, value, n, k)

    def linear(self, name: str, sources: list[str], n: int, k: int, quantized: bool) -> None:
        w_vals = [self.read(s + ".weight") for s in sources]
        b_vals = [self.read(s + ".bias") for s in sources]
        self.matrix(name, w_vals[0] if len(w_vals) == 1 else np.concatenate(w_vals), n, k, quantized)
        self.put(name + ".bias", b_vals[0] if len(b_vals) == 1 else np.concatenate(b_vals), (n,), "<f4")

    def norm(self, name: str, source: str) -> None:
        for suffix in (".weight", ".bias"):
            self.put(name + suffix, self.read(source + suffix), (self.d,), "<f4")


def _write_embeddings(w: _Seq2SeqWriter, meta: dict[str, Any], quant: bool, marian: bool) -> None:
    d, vocab = meta["d_model"], meta["vocab_size"]
    source_keys: tuple[str, ...] = ("model.shared.weight", "model.encoder.embed_tokens.weight")
    if meta["shared_embeddings"]:
        source_keys += ("model.decoder.embed_tokens.weight",)
        if meta["tied_head"]:
            source_keys += ("lm_head.weight",)
    source = _first(w.read, *source_keys)
    w.put("shared.weight", source, (vocab, d), "<f2")
    target = source
    if not meta["shared_embeddings"]:
        target = (
            _first(w.read, "model.decoder.embed_tokens.weight", "lm_head.weight")
            if meta["tied_head"]
            else w.read("model.decoder.embed_tokens.weight")
        )
        w.put("target.weight", target, (vocab, d), "<f2")
    if quant or not meta["tied_head"]:
        w.matrix("head", target if meta["tied_head"] else w.read("lm_head.weight"), vocab, d, quant)
    del source, target
    bias = w.read("final_logits_bias").reshape(-1) if marian else np.zeros(vocab)
    w.put("head.bias", bias, (vocab,), "<f4")
    w.put("positions", _positions(meta), (meta["max_positions"] + (0 if marian else 2), d), "<f4")


def _write_stacks(w: _Seq2SeqWriter, meta: dict[str, Any], quant: bool, marian: bool) -> None:
    d = meta["d_model"]
    for short, full in (("enc", "encoder"), ("dec", "decoder")):
        root = f"model.{full}"
        decoder = short == "dec"
        quantized = decoder and quant
        ff = meta[f"{short}_ffn_dim"]
        for i in range(meta[f"{short}_layers"]):
            name, layer = f"{short}.{i}", f"{root}.layers.{i}"
            self_attn = layer + ".self_attn"
            w.linear(name + ".qkv", [f"{self_attn}.{x}_proj" for x in "qkv"], 3 * d, d, quantized)
            w.linear(name + ".out", [self_attn + ".out_proj"], d, d, quantized)
            w.linear(name + ".fc1", [layer + ".fc1"], ff, d, quantized)
            w.linear(name + ".fc2", [layer + ".fc2"], d, ff, quantized)
            w.norm(name + ".self_norm", layer + ".self_attn_layer_norm")
            w.norm(name + ".ffn_norm", layer + ".final_layer_norm")
            if decoder:
                cross = layer + ".encoder_attn"
                w.linear(name + ".query", [cross + ".q_proj"], d, d, quantized)
                w.linear(name + ".cross_kv", [f"{cross}.{x}_proj" for x in "kv"], 2 * d, d, False)
                w.linear(name + ".cross_out", [cross + ".out_proj"], d, d, quantized)
                w.norm(name + ".cross_norm", layer + ".encoder_attn_layer_norm")
        if not marian:
            w.norm(short + ".norm", root + ".layer_norm")


def _write(path: Path, meta: dict[str, Any], read: ReadTensor) -> Path:
    quant = meta["decoder_quant"] in {"q8", "q4"}
    marian = meta["arch"] == "marian"
    with atomic_tfw_output(path) as output:
        w = _Seq2SeqWriter(output, read, meta["d_model"], meta["decoder_quant"])
        _write_embeddings(w, meta, quant, marian)
        _write_stacks(w, meta, quant, marian)
        output.write(bytes(-output.tell() % TFW_PAGE_ALIGN))
        total_bytes = output.tell()
    atomic_write_text(
        tfw_sidecar_path(path),
        json.dumps(dict(meta, tensors=w.tensors, total_bytes=total_bytes), indent=2, allow_nan=False),
    )
    return path


@contextmanager
def _reader(path: Path) -> Iterator[ReadTensor]:
    if path.suffix == ".safetensors":
        from safetensors import safe_open  # type: ignore[import-not-found]

        with safe_open(str(path), framework="np") as handle:
            keys = frozenset(handle.keys())

            def read(name: str) -> np.ndarray:
                if name not in keys:
                    raise KeyError(name)
                return handle.get_tensor(name)

            yield read
    elif zipfile.is_zipfile(path):
        with TorchZip(path) as handle:
            weights = handle.load()
            yield lambda name: handle.array(weights[name])
    else:
        # Some older checkpoints use the original non-ZIP PyTorch serialization.
        try:
            import torch  # type: ignore[import-not-found]
        except ImportError as error:
            raise RuntimeError(
                "Packing a legacy PyTorch .bin file requires torch"
            ) from error

        weights = torch.load(path, map_location="cpu", weights_only=True)
        yield lambda name: weights[name].float().numpy()


def _checkpoint_files(source: Path) -> tuple[Path, dict[str, Path] | None]:
    if source.is_file():
        return source, None
    for name in ("model.safetensors", "pytorch_model.bin"):
        candidate = source / name
        if candidate.is_file():
            return candidate, None
        index = source / (name + ".index.json")
        if index.is_file():
            entries = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            if any(
                not isinstance(file, str) or Path(file).name != file
                for file in entries.values()
            ):
                raise ValueError("Invalid checkpoint shard path")
            return candidate, {key: source / file for key, file in entries.items()}
    raise FileNotFoundError(f"No supported checkpoint weights in {source}")


def pack_seq2seq_mt_weights(
    source: str | Path,
    destination: str | Path,
    *,
    decoder_quant: str = "fp16",
) -> Path:
    """Pack a Hugging Face checkpoint directory or a weight file beside its config.json.

    ZIP checkpoints use the built-in tensor reader. Legacy non-ZIP PyTorch
    weights use CPU-only, weights-only loading during packing.
    """
    source = Path(source)
    root = source if source.is_dir() else source.parent
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    meta = _config(config, decoder_quant)
    file, index = _checkpoint_files(source)
    with ExitStack() as stack:
        if index is None:
            read = stack.enter_context(_reader(file))
        else:
            readers = {p: stack.enter_context(_reader(p)) for p in set(index.values())}

            def read(name: str) -> np.ndarray:
                return readers[index[name]](name)

        return _write(Path(destination), meta, read)


def pack_synthetic_seq2seq_mt(
    destination: str | Path,
    *,
    arch: str = "marian",
    decoder_quant: str = "fp16",
    seed: int = 0,
    activation: str | None = None,
    d_model: int = 64,
    vocab_size: int = 193,
    layers: int = 2,
    max_positions: int = 128,
    eos_token_id: int = 2,
    decoder_heads: int = 2,
    decoder_ffn_dim: int | None = None,
    scale_embedding: bool | None = True,
) -> Path:
    """Generate deterministic, nontrivial translation weights without a download."""
    if arch not in {"marian", "nllb"}:
        raise ValueError("arch must be 'marian' or 'nllb'")
    pre = arch == "nllb"
    config = {
        "model_type": "m2m_100" if pre else "marian",
        "activation_function": activation or ("relu" if pre else "silu"),
        "d_model": d_model,
        **({"scale_embedding": scale_embedding} if scale_embedding is not None else {}),
        "vocab_size": vocab_size,
        "encoder_attention_heads": 4,
        "decoder_attention_heads": decoder_heads,
        "encoder_ffn_dim": 2 * d_model,
        "decoder_ffn_dim": decoder_ffn_dim or 3 * d_model,
        "encoder_layers": layers,
        "decoder_layers": layers + 1,
        "max_position_embeddings": max_positions,
        "pad_token_id": 1,
        "decoder_start_token_id": 2 if pre else 1,
        "eos_token_id": eos_token_id,
    }
    meta = _config(config, decoder_quant)
    rng = np.random.default_rng(seed)

    def read(name: str) -> np.ndarray:
        d = d_model
        if name == "model.shared.weight":
            return rng.normal(0, 0.16, (vocab_size, d))
        if name == "final_logits_bias":
            return rng.normal(0, 0.05, vocab_size)
        ff = meta["enc_ffn_dim" if ".encoder." in name else "dec_ffn_dim"]
        rows = ff if ".fc1." in name else d
        cols = ff if ".fc2." in name else d
        if "norm.weight" in name:
            return rng.normal(1, 0.06, d)
        if name.endswith(".bias"):
            return rng.normal(0, 0.04, rows)
        return rng.normal(0, 0.24 / np.sqrt(cols), (rows, cols))

    return _write(Path(destination), meta, read)
