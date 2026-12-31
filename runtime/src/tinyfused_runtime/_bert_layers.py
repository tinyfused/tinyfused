# SPDX-License-Identifier: MIT
"""The layers of BERT and its relatives as both text packers write them, with the constant part taken out of the inputs of the products."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np  # type: ignore[import-not-found]

# The query, key, value and output products of a layer, its first norm, its two dense layers and its second norm.
_BERT = ("attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense", "attention.output.LayerNorm",
         "intermediate.dense", "output.dense", "output.LayerNorm")  # fmt: skip
_LAYERS = {
    **dict.fromkeys(("bert", "roberta", "xlm-roberta", "electra"), ("encoder.layer", _BERT)),
    "mpnet": ("encoder.layer", ("attention.attn.q", "attention.attn.k", "attention.attn.v", "attention.attn.o", "attention.LayerNorm",
                                "intermediate.dense", "output.dense", "output.LayerNorm")),
    "distilbert": ("transformer.layer", ("attention.q_lin", "attention.k_lin", "attention.v_lin", "attention.out_lin", "sa_layer_norm",
                                         "ffn.lin1", "ffn.lin2", "output_layer_norm")),
}  # fmt: skip
# The token in front of a text, the one behind it, and the first word of the vocabulary, which has the frequent words first.
_FRAMES = {
    **dict.fromkeys(("bert", "electra", "distilbert"), (101, 102, 1996)),
    **dict.fromkeys(("roberta", "xlm-roberta"), (0, 2, 5)),
    "mpnet": (0, 2, 2000),
}


def _frame(model_type: str, vocabulary: int) -> tuple[int, int, int]:
    """Some models have the layers of BERT and the vocabulary of XLM-RoBERTa, the only one with 250,000 tokens."""
    return _FRAMES["xlm-roberta" if vocabulary >= 250_000 else model_type]


def _dense(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """``x @ weight.T + bias`` as one product.

    NumPy would make one for every text of ``x``, and each of them wakes all threads of its library. Where other programs or
    a container leave fewer processors than there are threads, the products wait for each other.
    """
    return (x.reshape(-1, x.shape[-1]) @ weight.T).reshape(*x.shape[:-1], -1) + bias


class Probe:
    """Runs an encoder layer by layer on token ids that mean nothing, to learn the size of its activations."""

    TOKENS = 128

    def __init__(self, eps: float, act: str) -> None:
        self.eps, self.act = eps, act

    @staticmethod
    def _ids(vocabulary: int, count: int) -> np.ndarray:
        return (np.arange(count) * 397 % max(vocabulary // 4, 1) + 3) % vocabulary

    def _norm(self, x: np.ndarray, norm: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        x = x - x.mean(-1, keepdims=True)
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + self.eps) * norm[0] + norm[1]

    def _activation(self, x: np.ndarray) -> np.ndarray:
        if self.act == "relu":
            return np.maximum(x, 0)
        if self.act in ("silu", "swish"):
            return x / (1 + np.exp(-np.clip(x, -80, 80)))
        return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


class CentredInputs(Probe):
    """Takes the constant part out of the inputs of every product of a BERT and puts it into the biases.

    After a layer norm much of the energy of a vector is often in a few channels that are nearly the same for every token.
    FP16 spends its bits on it: rounding those inputs is the largest part of the error of an embedding. With
    ``c`` the mean over some tokens, ``W x + b = W (x - c) + (b + W c)``. So the norm that writes ``x`` gets the bias
    ``- c``, the product that reads it the bias ``+ W c``, and the sum after that product the bias ``+ c``. The keys also
    lose their mean: it adds the same number to every score of a query, and the softmax does not see it.

    This is the same function for any ``c``. The mean does not have to be exact, therefore words in a senseless order will
    do, and it is kept to 1/64 so that every machine packs the same bytes. The biases are FP32 and the engine adds them anyway.

    Only channels with a mean of ``LARGE_MEAN`` times their spread have a ``c``. In the others the mean of senseless texts
    says little about real ones, and taking it out made contriever and bge-large less accurate. For the same reason the texts
    begin and end like real ones: the token at the end often lacks what the words share, and a mean without it is too large.
    """

    TEXTS, LENGTH = 32, 32  # many short texts, since a real text is seldom longer and the first positions matter most
    LARGE_MEAN = 2.0

    def __init__(
        self, word_emb: np.ndarray, pos_emb: np.ndarray | None, type_emb: np.ndarray | None,
        norm: tuple[np.ndarray, np.ndarray], eps: float, act: str, frame: tuple[int, int, int],
    ) -> None:  # fmt: skip
        super().__init__(eps, act)
        x = word_emb[self._texts(len(word_emb), frame)].astype(np.float32)
        if pos_emb is not None:
            places = pos_emb[: self.LENGTH].astype(np.float32)
            x = x[:, : len(places)] + places  # a table can be shorter than the text
        if type_emb is not None:
            x = x + type_emb[0].astype(np.float32)
        self.x = self._norm(x, norm)
        self.shift = self._mean(self.x)

    def _texts(self, vocabulary: int, frame: tuple[int, int, int]) -> np.ndarray:
        """The token ids of frequent words between the tokens for the start and the end of a text."""
        start, end, word = frame
        words = vocabulary // 10 - word
        shape = (self.TEXTS, self.LENGTH)
        if words < self.LENGTH:  # not the vocabulary that such a model has
            return self._ids(vocabulary, math.prod(shape)).reshape(shape)
        ids = (np.arange(math.prod(shape)) * 397 % words + word).reshape(shape)
        ids[:, 0], ids[:, -1] = start, end
        return ids

    def _mean(self, x: np.ndarray) -> np.ndarray:
        mean = np.round(x.mean((0, 1), dtype=np.float64) * 64) / 64
        return np.where(np.abs(mean) > self.LARGE_MEAN * x.std((0, 1), dtype=np.float64), mean, 0.0)

    def layer(self, w: dict[str, np.ndarray], heads: int, last: bool) -> dict[str, np.ndarray]:
        """Runs one layer (its true weights and biases in ``w``) and returns the biases to pack."""

        def product(name: str, c: np.ndarray) -> np.ndarray:
            return w[f"{name}_w"].astype(np.float64) @ c

        texts, n, width = self.x.shape
        projected = {name: _dense(self.x, w[f"{name}_w"], w[f"{name}_b"]) for name in "qkv"}
        q, k, v = (projected[name].reshape(texts, n, heads, -1).transpose(0, 2, 1, 3) for name in "qkv")
        score = q @ k.transpose(0, 1, 3, 2) / math.sqrt(q.shape[-1])
        share = np.exp(score - score.max(-1, keepdims=True))
        out = (share / share.sum(-1, keepdims=True) @ v).transpose(0, 2, 1, 3).reshape(texts, n, width)
        before = self.shift
        biases = {f"{name}_b": w[f"{name}_b"] + product(name, before) for name in "qkv"}
        biases["k_b"] = biases["k_b"] - self._mean(projected["k"])
        biases["o_b"] = w["o_b"] + before
        x = self._norm(self.x + _dense(out, w["o_w"], w["o_b"]), (w["ln1_w"], w["ln1_b"]))
        middle = self._mean(x)
        biases["ln1_b"] = w["ln1_b"] - middle
        biases["fc1_b"] = w["fc1_b"] + product("fc1", middle)
        biases["fc2_b"] = w["fc2_b"] + middle
        f = self._activation(_dense(x, w["fc1_w"], w["fc1_b"]))
        self.x = self._norm(x + _dense(f, w["fc2_w"], w["fc2_b"]), (w["ln2_w"], w["ln2_b"]))
        self.shift = np.zeros_like(middle) if last else self._mean(self.x)
        biases["ln2_b"] = w["ln2_b"] - self.shift
        return biases


def centred_inputs(
    model_type: str, word_emb: np.ndarray, pos_emb: np.ndarray | None, type_emb: np.ndarray | None,
    norm: tuple[np.ndarray, np.ndarray], eps: float, cfg: dict[str, Any],
) -> CentredInputs | None:  # fmt: skip
    """The centring of a model that has these layers. Its embeddings must be as wide as they are."""
    if model_type not in _LAYERS:
        return None
    act = str(cfg.get("hidden_act") or cfg.get("activation") or "gelu")
    return CentredInputs(word_emb, pos_emb, type_emb, norm, eps, act, _frame(model_type, len(word_emb)))


def write_layer(
    ld: Any, pick: Callable[..., str], write: Callable[[str, np.ndarray, Any], None],
    place: tuple[str, str, int, int], heads: int, centred: CentredInputs | None,
) -> None:  # fmt: skip
    """Write layer ``i`` of ``count``, for the ``place`` (model type, prefix of its names, i, count)."""
    model_type, prefix, i, count = place
    folder, source = _LAYERS.get(model_type, _LAYERS["bert"])
    w = {}
    for dst, src in zip(("q", "k", "v", "o", "ln1", "fc1", "fc2", "ln2"), source, strict=True):
        name = f"{prefix}{folder}.{i}.{src}"
        w[f"{dst}_w"] = ld.get(pick(f"{name}.weight", f"{name}.gamma"))
        w[f"{dst}_b"] = ld.get(pick(f"{name}.bias", f"{name}.beta"))
    if centred is not None:
        w |= centred.layer(w, heads, last=i + 1 == count)
    w["qkv_w"], w["qkv_b"] = (np.concatenate([w[f"{n}_{part}"] for n in "qkv"]) for part in "wb")
    for dst in ("qkv", "o", "ln1", "fc1", "fc2", "ln2"):
        write(f"l{i}.{dst}_w", w[f"{dst}_w"], np.float32 if dst.startswith("ln") else np.float16)
        write(f"l{i}.{dst}_b", w[f"{dst}_b"], np.float32)
