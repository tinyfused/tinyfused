# SPDX-License-Identifier: MIT
"""Lower inference-only SCRFD and ArcFace ONNX checkpoints into a native plan."""

import hashlib
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._onnx_pb import _graph, iter_fields, load_graph
from .turn_detect import Graph
from .vitpose import fold_batchnorm


def _load_attributes(node: Any) -> dict[str, Any]:
    return dict(node.attrs)


def _spatial(attributes: dict[str, Any], prefix: str) -> tuple[int, ...]:
    pairs = tuple(attributes.get(prefix, (0, 0, 0, 0)))
    if len(pairs) != 4 or pairs[:2] != pairs[2:]:
        raise ValueError("Only symmetric InsightFace padding is supported")
    return pairs[:2]


def _conv_padding(
    attributes: dict[str, Any],
    shape: Sequence[int],
    kernel: Sequence[int],
    stride: Sequence[int],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    mode = attributes.get("auto_pad", b"NOTSET")
    if mode == b"NOTSET":
        padding = _spatial(attributes, "pads")
        return padding, padding
    if "pads" in attributes or mode not in (b"VALID", b"SAME_UPPER", b"SAME_LOWER"):
        raise ValueError("Invalid InsightFace Conv auto_pad")
    if mode == b"VALID":
        return (0, 0), (0, 0)
    total = tuple(
        max(0, ((size - 1) // step) * step + window - size)
        for size, window, step in zip(shape, kernel, stride)
    )
    before = tuple((pad + (mode == b"SAME_LOWER")) // 2 for pad in total)
    return before, tuple(pad - lead for pad, lead in zip(total, before))


def _prelu_slope(slope: Any, channels: int, layout: str) -> Any:
    # ONNX broadcasts from the right. Only the channel axis may vary.
    axis, rank = {"NCHW": (1, 4), "NHWC": (3, 4), "HWNC": (3, 4), "NC": (1, 2)}.get(
        layout, (0, 0)
    )
    padded = (1,) * (rank - slope.ndim) + slope.shape
    channel = tuple(channels if i == axis else 1 for i in range(rank))
    if not rank or len(padded) != rank or padded not in ((1,) * rank, channel):
        raise ValueError(
            f"Unsupported InsightFace PRelu slope shape {slope.shape} for {layout}"
        )
    return slope.reshape(-1)


def _onnx_shape(dims: Sequence[int], layout: str) -> tuple[int, ...]:
    h, w, c = dims
    return {
        "NCHW": (1, c, h, w),
        "NHWC": (1, h, w, c),
        "HWNC": (h, w, 1, c),
        "NC": (1, c),
    }[layout]


def _reshape(shape: Sequence[int], target: Any, allowzero: int) -> tuple[int, ...]:
    output = [
        shape[i] if n == 0 and not allowzero and i < len(shape) else n
        for i, n in enumerate(map(int, target))
    ]
    count = int(np.prod(shape))
    if not output or any(n < -1 or n == 0 for n in output) or output.count(-1) > 1:
        raise ValueError("Unexpected InsightFace reshape")
    known = int(np.prod([n for n in output if n > 0], dtype=object))
    if -1 in output and known and count % known == 0:
        output[output.index(-1)] = count // known
    elif known != count or -1 in output:
        raise ValueError("Unexpected InsightFace reshape")
    return tuple(output)


def _try_lower_constant(
    op: str,
    target: str,
    args: list[str],
    attributes: dict[str, Any],
    constants: dict[str, Any],
    values: dict[str, Any],
) -> bool:
    if op == "Constant":
        constants[target] = attributes["value"]
        return True
    first = args[0]
    if op == "Shape":
        _, dims, layout = values[first]
        constants[target] = np.array(_onnx_shape(dims, layout))
        return True
    if op == "Gather":
        constants[target] = np.take(
            constants[first], constants[args[1]], axis=attributes.get("axis", 0)
        )
        return True
    if op == "Unsqueeze":
        axes = constants[args[1]] if len(args) > 1 else attributes["axes"]
        constants[target] = np.expand_dims(constants[first], tuple(axes))
        return True
    if op == "Slice" and first in constants:
        starts, ends = map(constants.__getitem__, args[1:3])
        axes = constants[args[3]] if len(args) > 3 else range(len(starts))
        steps = constants[args[4]] if len(args) > 4 else [1] * len(starts)
        slicing = [slice(None)] * constants[first].ndim
        for axis, start, end, step in zip(axes, starts, ends, steps):
            slicing[axis] = slice(start, end, step)
        constants[target] = constants[first][tuple(slicing)]
        return True
    if op == "Concat" and all(name in constants for name in args):
        constants[target] = np.concatenate(
            [constants[name] for name in args], axis=attributes["axis"]
        )
        return True
    return False


def _lower_conv_or_gemm(
    op: str,
    target: str,
    args: list[str],
    attributes: dict[str, Any],
    x: Any,
    dims: tuple[int, int, int],
    layout: str,
    constants: dict[str, Any],
    uses: dict[str, list[Any]],
    skip: set[str],
    graph: Graph,
) -> tuple[str, Any, tuple[int, int, int], str]:
    w = constants[args[1]]
    b = constants[args[2]].reshape(-1) if len(args) > 2 else None
    if op == "Conv":
        if attributes.get("dilations", [1, 1]) != [1, 1]:
            raise ValueError("Dilated InsightFace convolution is unsupported")
        w = w.transpose(0, 2, 3, 1)
    else:
        if attributes.get("transA", 0):
            raise ValueError("Unexpected transposed ArcFace activation")
        w = (w if attributes.get("transB", 0) else w.T) * attributes.get("alpha", 1)
        b = b * attributes.get("beta", 1) if b is not None else None
    users = uses.get(target, [])
    if len(users) == 1 and users[0].op_type == "BatchNormalization":
        bn = users[0]
        w, b = fold_batchnorm(  # type: ignore[misc]
            w,
            b,
            *(constants[name] for name in bn.input[1:5]),
            eps=_load_attributes(bn).get("epsilon", 1e-5),
        )
        skip.add(bn.output[0])
        target = bn.output[0]
    if op == "Conv":
        stride = tuple(attributes.get("strides", (1, 1)))
        before, after = _conv_padding(attributes, dims[:2], w.shape[1:3], stride)
        x, dims = graph.conv(
            x, dims, w, b, stride, before, attributes.get("group", 1), padding_end=after
        )
    else:
        x = graph.linear(x, w, b)
        dims, layout = (1, 1, x.count), "NC"
    return target, x, dims, layout


def _lower_resize(
    args: list[str],
    attributes: dict[str, Any],
    x: Any,
    dims: tuple[int, int, int],
    constants: dict[str, Any],
    graph: Graph,
) -> tuple[Any, tuple[int, int, int]]:
    h, w, channels = dims
    if (
        attributes.get("mode") != b"nearest"
        or attributes.get("coordinate_transformation_mode") != b"asymmetric"
        or attributes.get("nearest_mode") != b"floor"
    ):
        raise ValueError("Expected SCRFD nearest-neighbor FPN upsample")
    if len(args) > 3 and args[3]:
        _, _, oh, ow = map(int, constants[args[3]])
    else:
        _, _, sh, sw = constants[args[2]]
        oh, ow = int(h * sh), int(w * sw)
    return graph.op("resize", oh * ow * channels, [h, w, oh, ow, channels, 2], x), (
        oh,
        ow,
        channels,
    )


def _lower_max_pool(
    attributes: dict[str, Any],
    x: Any,
    dims: tuple[int, int, int],
    graph: Graph,
) -> tuple[Any, tuple[int, int, int]]:
    h, w, channels = dims
    kh, kw = attributes["kernel_shape"]
    sy, sx = attributes.get("strides", (1, 1))
    py, px = _spatial(attributes, "pads")
    if attributes.get("ceil_mode") or attributes.get("dilations", [1, 1]) != [1, 1]:
        raise ValueError("Unexpected InsightFace max pooling")
    oh, ow = (h + 2 * py - kh) // sy + 1, (w + 2 * px - kw) // sx + 1
    out = graph.op(
        "max_pool",
        oh * ow * channels,
        [h, w, oh, ow, channels, kh, kw, sy, sx, py, px],
        x,
    )
    return out, (oh, ow, channels)


def _lower_flatten_or_reshape(
    op: str,
    args: list[str],
    attributes: dict[str, Any],
    x: Any,
    dims: tuple[int, int, int],
    layout: str,
    constants: dict[str, Any],
    graph: Graph,
) -> tuple[Any, tuple[int, int, int], str]:
    if op == "Flatten":
        if attributes.get("axis", 1) != 1:
            raise ValueError("Unexpected ArcFace flatten axis")
        target_shape: tuple[int, ...] = (1, x.count)
    else:
        target_shape = _reshape(
            _onnx_shape(dims, layout),
            constants[args[1]].reshape(-1),
            attributes.get("allowzero", 0),
        )
    if layout == "NCHW" and target_shape == (1, x.count):
        x = graph.op("to_nchw", x.count, list(dims), x)
        return x, (1, 1, x.count), "NC"
    if layout == "NCHW" and target_shape != _onnx_shape(dims, layout):
        raise ValueError("Unsupported NCHW InsightFace reshape")
    return x, dims, layout


def _lower_graph_op(
    op: str,
    args: list[str],
    attributes: dict[str, Any],
    x: Any,
    dims: tuple[int, int, int],
    layout: str,
    constants: dict[str, Any],
    values: dict[str, Any],
    graph: Graph,
) -> tuple[Any, tuple[int, int, int], str]:
    if op == "BatchNormalization":
        gamma, beta, mean, var = (constants[name] for name in args[1:5])
        scale = gamma / np.sqrt(var + attributes.get("epsilon", 1e-5))
        x = graph.op(
            "affine",
            x.count,
            [scale.size],
            x,
            graph.weight(scale),
            graph.weight(beta - mean * scale),
        )
    elif op == "PRelu":
        slope = _prelu_slope(constants[args[1]], dims[-1], layout)
        x = graph.activation(x, 3, graph.weight(slope))
    elif op in ("Relu", "Sigmoid"):
        x = graph.activation(x, 0 if op == "Relu" else 5)
    elif op == "Add":
        y, other, other_layout = values[args[1]]
        if dims != other or layout != other_layout:
            raise ValueError("Mismatched InsightFace residual shapes")
        x = graph.add(x, y)
    elif op == "Resize":
        x, dims = _lower_resize(args, attributes, x, dims, constants, graph)
    elif op == "MaxPool":
        x, dims = _lower_max_pool(attributes, x, dims, graph)
    elif op in ("Flatten", "Reshape"):
        x, dims, layout = _lower_flatten_or_reshape(
            op, args, attributes, x, dims, layout, constants, graph
        )
    elif op == "Transpose":
        perm = attributes.get("perm")
        if layout != "NCHW" or perm not in ([0, 2, 3, 1], [2, 3, 0, 1]):
            raise ValueError("Unexpected SCRFD transpose")
        layout = "NHWC" if perm == [0, 2, 3, 1] else "HWNC"
    elif op != "Identity":
        raise ValueError(f"Unsupported InsightFace ONNX operation {op}")
    return x, dims, layout


def _lower(model: Any, graph: Graph, shape: tuple[int, int, int]) -> list[Any]:
    constants = dict(model.initializer)
    values = {model.input[0].name: (graph.input, shape, "NCHW")}
    tasks = list(model.node)
    uses: dict[str, list[Any]] = {}
    for task in tasks:
        for name in task.input:
            uses.setdefault(name, []).append(task)
    skip: set[str] = set()
    for node in tasks:
        op, target = node.op_type, node.output[0]
        if target in skip:
            continue
        attributes, args = _load_attributes(node), list(node.input)
        if _try_lower_constant(op, target, args, attributes, constants, values):
            continue
        first = args[0]
        if first not in values:
            raise ValueError(f"Unsupported InsightFace input {first} for {op}")
        x, dims, layout = values[first]
        if op in ("Conv", "Gemm"):
            target, x, dims, layout = _lower_conv_or_gemm(
                op, target, args, attributes, x, dims, layout, constants, uses, skip, graph
            )
        else:
            x, dims, layout = _lower_graph_op(
                op, args, attributes, x, dims, layout, constants, values, graph
            )
        values[target] = (x, dims, layout)
    return [values[value.name][:2] for value in model.output]


def pack_insightface_weights(
    source: str | os.PathLike[str],
    output: str | os.PathLike[str],
    *,
    variant: str,
    image_size: Sequence[int] | None = None,
) -> Path:
    """Pack a three-level SCRFD+landmarks or IResNet/MobileFaceNet ArcFace ONNX export."""
    return _pack(load_graph(source), output, variant, image_size, normalize=True)


def pack_buffalo_raw(snapshot: bytes, output: Path) -> Path:
    """Write the raw 512 SDK coordinates from the verified in-memory model."""
    if (
        hashlib.sha256(snapshot).hexdigest()
        != "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43"
    ):
        raise ValueError("Unsupported Buffalo L checkpoint")
    graph = next(data for number, _, data in iter_fields(snapshot) if number == 7)
    return _pack(_graph(graph, Path()), output, "iresnet50", None, normalize=False)


def _validate_insightface_variant(
    model: Any, variant: str, image_size: Sequence[int] | None
) -> tuple[int, int]:
    if variant == "scrfd":
        h, w = image_size or (640, 640)
        if h < 32 or w < 32 or h % 32 or w % 32 or len(model.output) != 9:
            raise ValueError(
                "Expected nine SCRFD outputs and an image size divisible by 32"
            )
        return h, w
    if variant in ("iresnet50", "iresnet100", "mobilefacenet"):
        h, w = image_size or (112, 112)
        if (h, w) != (112, 112) or len(model.output) != 1:
            raise ValueError(
                "ArcFace expects a 112×112 aligned crop and a single embedding"
            )
        return h, w
    raise ValueError(f"Unknown InsightFace variant: {variant}")


def _attach_scrfd_head(
    graph: Graph, outputs: list[Any], h: int, w: int
) -> dict[str, Any]:
    anchors = []
    for i, stride in enumerate((8, 16, 32)):
        cells = (h // stride) * (w // stride)
        score_count = outputs[i][0].count
        n, remainder = divmod(score_count, cells)
        if (
            not n
            or remainder
            or outputs[i + 3][0].count != score_count * 4
            or outputs[i + 6][0].count != score_count * 10
        ):
            raise ValueError("Unexpected SCRFD score, box, or landmark layout")
        anchors.append(n)
    x = outputs[0][0]
    for y, _ in outputs[1:]:
        x = graph.op("concat", x.count + y.count, [x.count, y.count], x, y)
    return {"anchors": anchors}


def _attach_arcface_head(
    graph: Graph, outputs: list[Any], normalize: bool
) -> dict[str, Any]:
    x = outputs[0][0]
    if x.count != 512:
        raise ValueError("ArcFace export does not return a 512-dimensional embedding")
    if normalize:
        graph.op("l2", 512, [512], x)
        return {}
    return {"raw_embedding": True}


def _pack(
    model: Any,
    output: str | os.PathLike[str],
    variant: str,
    image_size: Sequence[int] | None,
    *,
    normalize: bool,
) -> Path:
    h, w = _validate_insightface_variant(model, variant, image_size)
    shape = (h, w, 3)
    graph = Graph(shape)
    outputs = _lower(model, graph, shape)
    metadata = (
        _attach_scrfd_head(graph, outputs, h, w)
        if variant == "scrfd"
        else _attach_arcface_head(graph, outputs, normalize)
    )
    return graph.write(output, engine="insightface", variant=variant, metadata=metadata)
