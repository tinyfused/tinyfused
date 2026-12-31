# SPDX-License-Identifier: MIT
"""Fixed-shape voice/pose/face execution plans and aligned checkpoint packing."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime._rotary import stated_theta

from ._onnx_pb import load_graph
from ._tfw import atomic_tfw_output, atomic_write_text, tfw_sidecar_path


OPS = (
    "turn_mean",
    "udp",
    "l2",
    "linear",
    "norm",
    "add",
    "activation",
    "conv",
    "resize",
    "attention",
    "rope",
    "embedding",
    "slice",
    "softmax",
    "pool",
    "to_nchw",
    "affine",
    "last",
    "time_norm",
    "to_nhwc",
    "concat",
    "token_probability",
    "max_pool",
    "qkv_attention",
    "audio_length",
    "mask_tail",
)
FORMAT = "tinyfused-v02-plan"
ALIGNMENT = 256


def align(n: int, alignment: int = ALIGNMENT) -> int:
    return (n + alignment - 1) // alignment * alignment


def _sig_conv(count: int, p: tuple[int, ...]) -> tuple[tuple[int, ...], int] | None:
    m, d, c, e = p[:4]
    ci, co, kh, kw, sy, sx, _py, _px, groups, transpose = p[4:14]
    ok = (
        all((m, d, c, e, ci, co, kh, kw, sy, sx, groups))
        and not ci % groups
        and not co % groups
        and transpose in (0, 1)
        and count == c * e * co
    )
    return ((m * d * ci, co * kh * kw * (ci // groups), co), count) if ok else None


def _sig_attention(count: int, p: tuple[int, ...]) -> tuple[tuple[int, ...], int] | None:
    m, d, c, e = p[:4]
    valid = (
        bool(e)
        and c % e == 0
        and p[5] in (0, 1)
        and p[6] in (0, 1)
        and (not p[5] or m == d)
        and count == m * c * p[4]
    )
    if not valid:
        return None
    inputs = (count, d * e * p[4], d * e * p[4])
    return inputs + ((1,) if p[6] else ()), count


def _sig_qkv_attention(
    count: int, p: tuple[int, ...]
) -> tuple[tuple[int, ...], int] | None:
    m, d, c, e = p[:4]
    valid = (
        m == d
        and bool(e)
        and c % e == 0
        and 1 <= p[4] <= 128
        and p[5] in (0, 1)
        and 0 < p[6] <= p[4]
        and p[6] % 2 == 0
        and count == m * c * p[4]
    )
    return ((m * (c + 2 * e) * p[4], m * p[6]), count) if valid else None


def _sig_activation(count: int, p: tuple[int, ...]) -> tuple[tuple[int, ...], int] | None:
    m, d = p[0], p[1]
    if not (0 <= m <= 5 and (m != 3 or (d and count % d == 0))):
        return None
    if m == 2:
        return (count, count), count
    return ((count, d) if m == 3 else (count,)), count


def _sig_norm(count: int, p: tuple[int, ...]) -> tuple[tuple[int, ...], int] | None:
    m, d, c, e = p[:4]
    if not (count == m * d and c in (0, 1) and e in (0, 1) and p[4]):
        return None
    return ((count, d, d, count) if e else (count, d, d)), count


def _sig_audio_length(
    count: int, p: tuple[int, ...]
) -> tuple[tuple[int, ...], int] | None:
    m, d, c = p[:3]
    ok = count == 1 and ((m == 0 and bool(d) and bool(c)) or (m == 1 and all(p[2:16])))
    return ((1,), 1) if ok else None


def _sig_simple(
    op: str, count: int, p: tuple[int, ...]
) -> tuple[tuple[int, ...], int] | None:
    m, d, c, e = p[:4]
    table: dict[str, tuple[bool, tuple[int, ...], int]] = {
        "turn_mean": (count == 1, (m * d, d, 1), 1),
        "udp": (count == c, (m * d * c,), c * 3),
        "l2": (count == m, (m,), m),
        "linear": (count == m * c, (m * d, c * d, c), count),
        "add": (bool(m) and count % m == 0, (count, m), count),
        "resize": (p[5] <= 2 and count == c * e * p[4], (m * d * p[4],), count),
        "rope": (count == m * d * c and 0 < e <= c and e % 2 == 0, (count, m * e), count),
        "embedding": (count == m * d, (m, d * c), count),
        "slice": (count == m * d and e + d <= c, (m * c,), count),
        "softmax": (bool(m) and count % m == 0, (count,), count),
        "pool": (count == d and c in (0, 1), (m * d, m) if c else (m * d,), count),
        "to_nchw": (count == m * d * c, (count,), count),
        "to_nhwc": (count == m * d * c, (count,), count),
        "affine": (bool(m) and count % m == 0, (count, m, m), count),
        "last": (count == d, (m * d,), count),
        "time_norm": (count == m * d, (count, d, d), count),
        "concat": (count == m + d, (m, d), count),
        "token_probability": (count == 1 and 0 <= d < m, (m,), 1),
        "max_pool": (all(p[:9]) and count == c * e * p[4], (m * d * p[4],), count),
        "mask_tail": (bool(m) and count % m == 0 and d in (0, 1), (count, 1), count),
    }
    entry = table.get(op)
    if entry is None or not entry[0]:
        return None
    return entry[1], entry[2]


_COMPLEX_SIGS = {
    "norm": _sig_norm,
    "activation": _sig_activation,
    "conv": _sig_conv,
    "attention": _sig_attention,
    "qkv_attention": _sig_qkv_attention,
    "audio_length": _sig_audio_length,
}


def signature(
    op: str, count: int, params: Sequence[int]
) -> tuple[tuple[int, ...], int]:
    """Return exact input lengths and number of elements written."""
    if op not in OPS or type(count) is not int or not 1 <= count <= 2**29 or len(params) > 16:
        raise ValueError(f"Invalid operation shape for {op}")
    if any(type(n) is not int or not 0 <= n < 2**31 for n in params):
        raise ValueError(f"Invalid operation parameters for {op}")
    p = tuple(params) + (0,) * (16 - len(params))
    handler = _COMPLEX_SIGS.get(op)
    result = handler(count, p) if handler is not None else _sig_simple(op, count, p)
    if result is None:
        raise ValueError(f"Invalid operation shape for {op}: {count}, {params}")
    return result


@dataclass(frozen=True)
class Value:
    count: int
    index: int
    data: np.ndarray | None = None


class Graph:
    def __init__(self, input_shape: Sequence[int]) -> None:
        self.input_shape = tuple(input_shape)
        self.input = Value(int(np.prod(input_shape)), -1)
        self.nodes: list[tuple[str, int, Sequence[int], tuple[Value, ...], Value]] = []

    def weight(self, data: Any) -> Value:
        data = np.asarray(data, dtype="<f4", order="C")
        return Value(data.size, -1, data)

    def op(self, op: str, count: int, params: Sequence[int], *src: Value) -> Value:
        sizes, output = signature(op, count, params)
        if tuple(x.count for x in src) != sizes or not all(sizes):
            raise ValueError(f"{op} expects {sizes}, got {tuple(x.count for x in src)}")
        value = Value(output, len(self.nodes))
        self.nodes.append((op, count, params, src, value))
        return value

    def add(self, x: Value, y: Value) -> Value:
        return self.op("add", x.count, [y.count], x, y)

    def activation(self, x: Value, mode: int, w: Value | None = None) -> Value:
        return self.op(
            "activation", x.count, [mode, w.count if w else 0], x, *([w] if w else [])
        )

    def linear(self, x: Value, w: Any, b: Any = None) -> Value:
        n, d = w.shape
        m = x.count // d
        if b is None:
            b = np.zeros(n, dtype=np.float32)
        return self.op("linear", m * n, [m, d, n], x, self.weight(w), self.weight(b))

    def norm(
        self,
        x: Value,
        w: Any,
        b: Any = None,
        *,
        eps: float = 1e-5,
        rms: bool = False,
        residual: Value | None = None,
    ) -> Value:
        if b is None:
            b = np.zeros_like(w)
        d = w.size
        return self.op(
            "norm",
            x.count,
            [
                x.count // d,
                d,
                int(rms),
                int(residual is not None),
                struct.unpack("<i", struct.pack("<f", eps))[0],
            ],
            x,
            self.weight(w),
            self.weight(b),
            *([residual] if residual else []),
        )

    def conv(
        self,
        x: Value,
        shape: Sequence[int],
        w: Any,
        b: Any,
        stride: Sequence[int] = (1, 1),
        padding: Sequence[int] = (0, 0),
        groups: int = 1,
        transposed: bool = False,
        output_padding: Sequence[int] = (0, 0),
        *,
        padding_end: Sequence[int] | None = None,
    ) -> tuple[Value, tuple[int, int, int]]:
        h, width, ci = shape
        co, kh, kw, _ = w.shape
        sy, sx = stride
        py, px = padding
        if transposed:
            oh = (h - 1) * sy - 2 * py + kh + output_padding[0]
            ow = (width - 1) * sx - 2 * px + kw + output_padding[1]
        else:
            end_y, end_x = padding if padding_end is None else padding_end
            oh = (h + py + end_y - kh) // sy + 1
            ow = (width + px + end_x - kw) // sx + 1
        params = [
            h,
            width,
            oh,
            ow,
            ci,
            co,
            kh,
            kw,
            sy,
            sx,
            py,
            px,
            groups,
            int(transposed),
        ]
        if b is None:
            b = np.zeros(co, dtype=np.float32)
        y = self.op("conv", oh * ow * co, params, x, self.weight(w), self.weight(b))
        return y, (oh, ow, co)

    def write(
        self,
        path: str | os.PathLike[str],
        *,
        engine: str,
        variant: str,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Write one portable plan. Activation slots are reused after their last read."""
        if not self.nodes:
            raise ValueError("An execution plan requires an output operation")
        last_use = {
            source.index: step
            for step, node in enumerate(self.nodes)
            for source in node[3]
            if source.index >= 0
        }
        releases: dict[int, list[int]] = {}
        for index, last in last_use.items():
            releases.setdefault(last, []).append(index)
        slots = {-1: (0, False)}
        free: dict[int, list[int]] = {}
        arena = align(self.input.count * 4)
        offsets, weights, steps = {}, {}, []
        offset = 0
        path = Path(path)
        with atomic_tfw_output(path) as file:
            for index, (op, count, params, sources, result) in enumerate(self.nodes):
                refs = []
                for item in sources:
                    if item.data is None:
                        refs.append(slots[item.index])
                        continue
                    key = id(item.data)
                    if key not in offsets:
                        aligned = align(offset)
                        file.write(bytes(aligned - offset))
                        file.write(memoryview(item.data).cast("B"))
                        offsets[key] = aligned
                        weights[str(aligned)] = {
                            "offset": aligned,
                            "nbytes": item.count * 4,
                        }
                        offset = aligned + item.count * 4
                    refs.append((offsets[key], True))
                size = align(result.count * 4)
                bucket = free.setdefault(size, [])
                if bucket:
                    dest = bucket.pop()
                else:
                    dest = arena
                    arena += size
                slots[index] = (dest, False)
                steps.append([op, count, list(params), refs, dest])
                for old in releases.get(index, ()):
                    old_size = align(self.nodes[old][4].count * 4)
                    free.setdefault(old_size, []).append(slots[old][0])
                if index not in last_use and index + 1 < len(self.nodes):
                    bucket.append(dest)
            end = align(max(1, offset), 16384)
            file.write(bytes(end - offset))
        manifest = {
            "format": FORMAT,
            "version": 1,
            "engine": engine,
            "variant": variant,
            "input_shape": self.input_shape,
            "output_count": self.nodes[-1][4].count,
            "arena_bytes": arena,
            "steps": steps,
            "tensors": weights,
            "total_bytes": end,
            "config": metadata or {},
        }
        atomic_write_text(tfw_sidecar_path(path), json.dumps(manifest))
        return path


@contextmanager
def checkpoint(
    directory: str | os.PathLike[str],
) -> Iterator[tuple[dict[str, Any], Any]]:
    from tinyfused_runtime.packers._tfw import load_backend_module

    _WeightLoader = load_backend_module("packers.text_enc")._WeightLoader

    class Weights(_WeightLoader):
        get_f32 = _WeightLoader.get

    directory = Path(directory)
    with (directory / "config.json").open() as file:
        config = json.load(file)
    with Weights(directory) as store:
        yield config, store


def project(graph: Graph, x: Value, weights: Any, prefix: str) -> Value:
    return graph.linear(
        x,
        weights.get_f32(prefix + ".weight"),
        weights.get_f32(prefix + ".bias") if weights.has(prefix + ".bias") else None,
    )


def normalize(
    graph: Graph,
    x: Value,
    weights: Any,
    prefix: str,
    eps: float = 1e-5,
    *,
    rms: bool = False,
) -> Value:
    return graph.norm(
        x,
        weights.get_f32(prefix + ".weight"),
        weights.get_f32(prefix + ".bias") if weights.has(prefix + ".bias") else None,
        eps=eps,
        rms=rms,
    )


def attention(
    graph: Graph,
    q: Value,
    k: Value,
    v: Value,
    seq: int,
    heads: int,
    kv_heads: int,
    dim: int,
    *,
    length: Value | None = None,
) -> Value:
    operands = [q, k, v]
    if length is not None:
        operands.append(length)
    return graph.op(
        "attention",
        q.count,
        [seq, seq, heads, kv_heads, dim, 0, int(length is not None)],
        *operands,
    )


def _livekit(directory: str | os.PathLike[str], seq: int, eou_id: int | None) -> Graph:
    with checkpoint(directory) as (config, weights):
        return _livekit_graph(config, weights, seq, eou_id)


def _livekit_graph(
    config: dict[str, Any], weights: Any, seq: int, eou_id: int | None
) -> Graph:
    if (
        config["model_type"] not in ("llama", "qwen2")
        or config.get("use_sliding_window")
        or config.get("hidden_act") != "silu"
    ):
        raise ValueError("Expected LiveKit's unscaled Llama or Qwen2 GQA checkpoint")
    if type(seq) is not int or not 1 <= seq <= config["max_position_embeddings"]:
        raise ValueError("Invalid LiveKit sequence length")
    graph = Graph((seq,))
    vocab, hidden = config["vocab_size"], config["hidden_size"]
    heads = config["num_attention_heads"]
    kv_heads = config.get("num_key_value_heads", heads)
    dim = config.get("head_dim", hidden // heads)
    if hidden != heads * dim or heads % kv_heads or not 1 <= dim <= 128:
        raise ValueError("Unsupported LiveKit head layout")
    theta = stated_theta(config)
    rotated = dim // 2 * 2
    frequency = theta ** (-np.arange(0, rotated, 2, dtype=np.float64) / rotated)
    angle = np.arange(seq)[:, None] * frequency[None, :]
    rope = graph.weight(np.stack([np.cos(angle), np.sin(angle)], axis=-1))
    embedding = weights.get_f32("model.embed_tokens.weight")
    x = graph.op(
        "embedding",
        seq * hidden,
        [seq, hidden, vocab],
        graph.input,
        graph.weight(embedding),
    )
    eps = config["rms_norm_eps"]
    for i in range(config["num_hidden_layers"]):
        layer = f"model.layers.{i}."
        h = normalize(graph, x, weights, layer + "input_layernorm", eps, rms=True)
        a = layer + "self_attn."
        stems = [a + name + "_proj" for name in "qkv"]
        matrices = [weights.get_f32(stem + ".weight") for stem in stems]
        biases = [
            weights.get_f32(stem + ".bias")
            if weights.has(stem + ".bias")
            else np.zeros(matrix.shape[0], dtype=np.float32)
            for stem, matrix in zip(stems, matrices)
        ]
        qkv = graph.linear(h, np.concatenate(matrices), np.concatenate(biases))
        y = graph.op(
            "qkv_attention",
            seq * heads * dim,
            [seq, seq, heads, kv_heads, dim, 1, rotated],
            qkv,
            rope,
        )
        x = graph.add(x, project(graph, y, weights, a + "o_proj"))
        h = normalize(
            graph, x, weights, layer + "post_attention_layernorm", eps, rms=True
        )
        mlp = layer + "mlp."
        gate = project(graph, h, weights, mlp + "gate_proj")
        up = project(graph, h, weights, mlp + "up_proj")
        x = graph.add(
            x, project(graph, graph.activation(gate, 2, up), weights, mlp + "down_proj")
        )
    last = graph.op("last", hidden, [seq, hidden], x)
    last = normalize(graph, last, weights, "model.norm", eps, rms=True)
    vocab_weights = (
        weights.get_f32("lm_head.weight")
        if weights.has("lm_head.weight")
        else embedding
    )
    if eou_id is None:
        eou_id = config["eos_token_id"] if config["model_type"] == "qwen2" else 0
    if type(eou_id) is not int or not 0 <= eou_id < vocab:
        raise ValueError("Invalid EOU token ID")
    logits = graph.linear(last, vocab_weights)
    graph.op("token_probability", 1, [vocab, eou_id], logits)
    return graph


def _smart_mel(path: str | os.PathLike[str]) -> Graph:
    model = load_graph(path)
    initializers = dict(model.initializer)
    # The upstream FP32 GPU export names transposed matrices anonymously.
    # Their order is established by the constant-fed MatMul nodes in the graph.
    matrices = iter(
        initializers[node.input[1]].T
        for node in model.node
        if node.op_type == "MatMul" and node.input[1] in initializers
    )
    size = model.input[0].shape or ()
    if list(size[1:]) != [80, 800]:
        raise ValueError("Expected Smart-Turn v3 FP32 GPU export [batch, 80, 800]")
    graph = Graph((80, 800))

    def inner(name: str) -> Any:
        return initializers["inner." + name]

    graph_input = graph.op("to_nhwc", 64000, [1, 800, 80], graph.input)
    x, shape = graph_input, (1, 800, 80)
    for i in (1, 2):
        prefix = f"encoder.conv{i}"
        w = inner(prefix + ".weight").transpose(0, 2, 1)[:, None]
        x, shape = graph.conv(x, shape, w, inner(prefix + ".bias"), (1, i), (0, 1))
        x = graph.activation(x, 1)
    _, seq, hidden = shape
    positions = inner("encoder.embed_positions.weight")
    if positions.shape != (seq, hidden):
        raise ValueError(
            f"Expected Smart-Turn v3 position shape {(seq, hidden)}, got {positions.shape}"
        )
    x = graph.add(x, graph.weight(positions))
    for index in range(4):
        layer = f"encoder.layers.{index}."
        n = layer + "self_attn_layer_norm"
        h = graph.norm(x, inner(n + ".weight"), inner(n + ".bias"))
        attn = layer + "self_attn."
        q = graph.linear(h, next(matrices), inner(attn + "q_proj.bias"))
        k = graph.linear(h, next(matrices))
        v = graph.linear(h, next(matrices), inner(attn + "v_proj.bias"))
        y = attention(graph, q, k, v, seq, 6, 6, hidden // 6)
        x = graph.add(x, graph.linear(y, next(matrices), inner(attn + "out_proj.bias")))
        n = layer + "final_layer_norm"
        h = graph.norm(x, inner(n + ".weight"), inner(n + ".bias"))
        h = graph.activation(
            graph.linear(h, next(matrices), inner(layer + "fc1.bias")), 1
        )
        x = graph.add(x, graph.linear(h, next(matrices), inner(layer + "fc2.bias")))
    x = graph.norm(
        x, inner("encoder.layer_norm.weight"), inner("encoder.layer_norm.bias")
    )
    scores = graph.activation(
        graph.linear(x, next(matrices), inner("pool_attention.0.bias")), 4
    )
    scores = graph.linear(scores, next(matrices), inner("pool_attention.2.bias"))
    if next(matrices, None) is not None:
        raise ValueError("Unexpected Smart-Turn v3 GPU export projection layout")
    scores = graph.op("softmax", seq, [seq], scores)
    x = graph.op("pool", hidden, [seq, hidden, 1], x, scores)
    x = graph.linear(x, inner("classifier.0.weight"), inner("classifier.0.bias"))
    x = graph.activation(
        graph.norm(x, inner("classifier.1.weight"), inner("classifier.1.bias")), 1
    )
    x = graph.activation(
        graph.linear(x, inner("classifier.4.weight"), inner("classifier.4.bias")), 1
    )
    graph.activation(
        graph.linear(x, inner("classifier.6.weight"), inner("classifier.6.bias")), 5
    )
    return graph


def _smart_waveform(directory: str | os.PathLike[str], samples: int) -> Graph:
    with checkpoint(directory) as (config, weights):
        return _smart_waveform_graph(config, weights, samples)


def _smart_waveform_graph(config: dict[str, Any], weights: Any, samples: int) -> Graph:
    if config["model_type"] != "wav2vec2" or config.get("feat_extract_norm") != "group":
        raise ValueError("Expected the public Smart-Turn v2 Wav2Vec2 checkpoint")
    if type(samples) is not int or not 400 <= samples <= 256000:
        raise ValueError("Smart-Turn v2 expects 400–256000 samples at 16 kHz")
    kernels, strides = config["conv_kernel"], config["conv_stride"]
    if len(kernels) != 7 or len(strides) != 7:
        raise ValueError("Expected the seven-stage Smart-Turn v2 audio stem")
    graph = Graph((samples + 1,))
    x = graph.op("slice", samples, [1, samples, samples + 1, 0], graph.input)
    raw_length = graph.op("slice", 1, [1, 1, samples + 1, samples], graph.input)
    feature_length = graph.op("audio_length", 1, [1, 0, *kernels, *strides], raw_length)
    shape = (1, samples, 1)
    for i, stride in enumerate(config["conv_stride"]):
        prefix = f"wav2vec2.feature_extractor.conv_layers.{i}"
        w = weights.get_f32(prefix + ".conv.weight").transpose(0, 2, 1)[:, None]
        x, shape = graph.conv(x, shape, w, None, stride=(1, stride))
        if i == 0:
            _, seq, width = shape
            n = prefix + ".layer_norm"
            x = graph.op(
                "time_norm",
                seq * width,
                [seq, width],
                x,
                graph.weight(weights.get_f32(n + ".weight")),
                graph.weight(weights.get_f32(n + ".bias")),
            )
        x = graph.activation(x, 1)
    x = normalize(graph, x, weights, "wav2vec2.feature_projection.layer_norm")
    x = project(graph, x, weights, "wav2vec2.feature_projection.projection")
    _, seq, _ = shape
    x = graph.op("mask_tail", x.count, [x.count // seq, 0], x, feature_length)
    hidden, heads = config["hidden_size"], config["num_attention_heads"]
    prefix = "wav2vec2.encoder.pos_conv_embed.conv"
    v = weights.get_f32(prefix + ".parametrizations.weight.original1")
    g = weights.get_f32(prefix + ".parametrizations.weight.original0")
    w = (v * (g / np.sqrt(np.square(v).sum(axis=(0, 1), keepdims=True)))).transpose(
        0, 2, 1
    )[:, None]
    pos, (_, aligned_seq, _) = graph.conv(
        x,
        (1, seq, hidden),
        w,
        weights.get_f32(prefix + ".bias"),
        padding=(0, w.shape[2] // 2),
        groups=config["num_conv_pos_embedding_groups"],
    )
    pos = graph.op("slice", x.count, [1, x.count, aligned_seq * hidden, 0], pos)
    x = normalize(
        graph,
        graph.add(x, graph.activation(pos, 1)),
        weights,
        "wav2vec2.encoder.layer_norm",
    )
    for i in range(config["num_hidden_layers"]):
        layer = f"wav2vec2.encoder.layers.{i}."
        q, k, v = (
            project(graph, x, weights, layer + "attention." + name + "_proj")
            for name in "qkv"
        )
        h = attention(
            graph, q, k, v, seq, heads, heads, hidden // heads, length=feature_length
        )
        x = graph.add(x, project(graph, h, weights, layer + "attention.out_proj"))
        x = normalize(graph, x, weights, layer + "layer_norm")
        h = graph.activation(
            project(graph, x, weights, layer + "feed_forward.intermediate_dense"), 1
        )
        x = graph.add(
            x, project(graph, h, weights, layer + "feed_forward.output_dense")
        )
        x = normalize(graph, x, weights, layer + "final_layer_norm")
    scores = project(
        graph,
        graph.activation(project(graph, x, weights, "pool_attention.0"), 4),
        weights,
        "pool_attention.2",
    )
    pool_length = graph.op("audio_length", 1, [0, samples, seq], raw_length)
    scores = graph.op("mask_tail", seq, [1, 1], scores, pool_length)
    scores = graph.op("softmax", seq, [seq], scores)
    x = graph.op("pool", hidden, [seq, hidden, 1], x, scores)
    x = project(graph, x, weights, "classifier.0")
    x = normalize(graph, x, weights, "classifier.1")
    x = project(graph, graph.activation(x, 1), weights, "classifier.4")
    graph.activation(project(graph, graph.activation(x, 1), weights, "classifier.6"), 5)
    return graph


def pack_turn_detect_weights(
    source: str | os.PathLike[str],
    output: str | os.PathLike[str],
    *,
    variant: str,
    sequence: int = 128,
    samples: int = 256000,
    eou_id: int | None = None,
) -> Path:
    """Pack a local LiveKit checkpoint, Smart-Turn v2 checkpoint, or v3 FP32 ONNX export."""
    if variant == "livekit":
        graph = _livekit(source, sequence, eou_id)
    elif variant == "smart-turn-v2":
        graph = _smart_waveform(source, samples)
    elif variant == "smart-turn-v3":
        graph = _smart_mel(source)
    else:
        raise ValueError(f"Unknown turn detector variant: {variant}")
    return graph.write(output, engine="turn_detect", variant=variant)
