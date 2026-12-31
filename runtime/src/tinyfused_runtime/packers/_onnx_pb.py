# SPDX-License-Identifier: MIT
"""Pure-Python ONNX reader, so packers do not need the ``onnx`` package at runtime.

``load_graph(path)`` decodes the protobuf wire format directly and returns the main
graph: initializers as NumPy arrays (equal to ``onnx.numpy_helper.to_array``), nodes
in file order with decoded attributes, and the graph inputs/outputs with their shapes.
Large files are memory-mapped, and raw or external tensor data is returned as
read-only zero-copy views, as ``to_array`` returns for ``raw_data``.

This module is byte-identical in the Metal and CUDA suites and must not import
either of them.
"""

from __future__ import annotations

import mmap
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]

# AttributeProto.AttributeType
UNDEFINED, FLOAT, INT, STRING, TENSOR, GRAPH = 0, 1, 2, 3, 4, 5
FLOATS, INTS, STRINGS, TENSORS, GRAPHS = 6, 7, 8, 9, 10

# TensorProto.DataType -> little-endian NumPy dtype of the decoded array.
_DTYPES = {
    1: "<f4",  # FLOAT
    2: "u1",  # UINT8
    3: "i1",  # INT8
    4: "<u2",  # UINT16
    5: "<i2",  # INT16
    6: "<i4",  # INT32
    7: "<i8",  # INT64
    9: "?",  # BOOL
    10: "<f2",  # FLOAT16
    11: "<f8",  # DOUBLE
    12: "<u4",  # UINT32
    13: "<u8",  # UINT64
    14: "<c8",  # COMPLEX64
    15: "<c16",  # COMPLEX128
    16: "<u2",  # BFLOAT16 (bit pattern; ml_dtypes.bfloat16 view when installed)
}
_STRING = 8
_BFLOAT16 = 16
# Types whose int32_data entries hold a bit pattern of at most 16 bits.
_BITS16 = {4, 5, 10, 16}
_BITS8 = {2, 3, 9}

# AttributeProto field number -> (attribute type, repeated)
_ATTR_FIELDS = {
    2: (FLOAT, False),
    3: (INT, False),
    4: (STRING, False),
    5: (TENSOR, False),
    6: (GRAPH, False),
    7: (FLOATS, True),
    8: (INTS, True),
    9: (STRINGS, True),
    10: (TENSORS, True),
    11: (GRAPHS, True),
}
_EMPTY: dict[int, Any] = {FLOAT: 0.0, INT: 0, STRING: b""}


@dataclass
class ValueInfo:
    """A graph input or output: name, element type, and shape.

    ``shape`` is ``None`` for a non-tensor or unknown-rank value; each entry is the
    ``dim_value`` (int), the ``dim_param`` (str), or ``None`` when neither is set.
    """

    name: str
    elem_type: int = 0
    shape: tuple[int | str | None, ...] | None = None


@dataclass
class Attribute:
    """A node attribute with its ``AttributeProto.AttributeType`` and decoded value.

    Values follow ``onnx.helper.get_attribute_value`` except that tensors are
    NumPy arrays and graphs are ``Graph`` objects.
    """

    name: str
    type: int
    value: Any


@dataclass
class Node:
    """A NodeProto: inputs, outputs, name, op type, domain, and attributes in order."""

    input: list[str] = field(default_factory=list)
    output: list[str] = field(default_factory=list)
    name: str = ""
    op_type: str = ""
    domain: str = ""
    attribute: list[Attribute] = field(default_factory=list)

    @property
    def attrs(self) -> dict[str, Any]:
        """Attribute values by name."""
        return {a.name: a.value for a in self.attribute}


@dataclass
class Graph:
    """A GraphProto: initializers by name (file order), nodes, inputs, and outputs."""

    name: str = ""
    initializer: dict[str, np.ndarray] = field(default_factory=dict)
    node: list[Node] = field(default_factory=list)
    input: list[ValueInfo] = field(default_factory=list)
    output: list[ValueInfo] = field(default_factory=list)


def read_varint(buf: bytes | memoryview, pos: int) -> tuple[int, int]:
    """Decode one base-128 varint at ``pos``; return ``(value, next_pos)``."""
    val = 0
    shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        val |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return val, pos
        shift += 7


def iter_fields(
    buf: bytes | memoryview | mmap.mmap,
) -> Iterator[tuple[int, int, Any]]:
    """Yield ``(field_number, wire_type, value)`` for each field in a message.

    Varints are ints; fixed64, fixed32 and length-delimited payloads are
    zero-copy memoryview slices of ``buf``.
    """
    view = memoryview(buf)
    value: Any
    pos = 0
    end = len(view)
    while pos < end:
        tag, pos = read_varint(view, pos)
        number, wire = tag >> 3, tag & 7
        if wire == 0:
            value, pos = read_varint(view, pos)
        elif wire == 2:
            size, pos = read_varint(view, pos)
            value, pos = view[pos : pos + size], pos + size
        elif wire in (1, 5):
            size = 8 if wire == 1 else 4
            value, pos = view[pos : pos + size], pos + size
        else:
            raise ValueError(f"Unsupported protobuf wire type: {wire}")
        if pos > end:
            raise ValueError("Truncated protobuf message")
        yield number, wire, value


def _signed64(value: int) -> int:
    return value - (1 << 64) if value >= 1 << 63 else value


def _varints(wire: int, value: Any, signed: bool = True) -> list[int]:
    """Decode a packed (wire 2) or single (wire 0) repeated varint.

    Values are int64 (two's complement) unless ``signed`` is false (uint64).
    """
    if wire == 0:
        items = [value]
    else:
        items = []
        pos = 0
        while pos < len(value):
            item, pos = read_varint(value, pos)
            items.append(item)
    return [_signed64(v) for v in items] if signed else items


def _fixed(value: Any, fmt: str) -> list[Any]:
    """Decode a packed or single fixed-width float/double field."""
    return list(np.frombuffer(value, dtype=fmt))


def _text(value: Any) -> str:
    return bytes(value).decode("utf-8")


class _TensorFields:
    """The TensorProto fields gathered in one pass over the message."""

    def __init__(self, message: Any) -> None:
        self.dims: list[int] = []
        self.data_type = 0
        self.name = ""
        self.raw: Any = None
        self.external: dict[str, str] = {}
        self.location = 0
        self.lists: dict[int, list[Any]] = {}
        self.strings: list[bytes] = []
        for number, wire, value in iter_fields(message):
            self._take(number, wire, value)

    def _take(self, number: int, wire: int, value: Any) -> None:
        if number == 1:
            self.dims += _varints(wire, value)
        elif number == 2:
            self.data_type = value
        elif number == 3:
            raise ValueError("Segmented ONNX tensors are not supported")
        elif number in (4, 10):
            fmt = "<f4" if number == 4 else "<f8"
            self.lists.setdefault(number, []).extend(_fixed(value, fmt))
        elif number in (5, 7, 11):
            values = _varints(wire, value, signed=number != 11)
            self.lists.setdefault(number, []).extend(values)
        elif number == 6:
            self.strings.append(bytes(value))
        elif number == 8:
            self.name = _text(value)
        elif number == 9:
            self.raw = value
        elif number == 13:
            key, entry = _string_entry(value)
            self.external[key] = entry
        elif number == 14:
            self.location = value


def _string_entry(message: Any) -> tuple[str, str]:
    key = entry = ""
    for number, _, value in iter_fields(message):
        if number == 1:
            key = _text(value)
        elif number == 2:
            entry = _text(value)
    return key, entry


def _bf16_view(arr: np.ndarray) -> np.ndarray:
    try:
        import ml_dtypes  # type: ignore[import-not-found]
    except ImportError:
        return arr
    return arr.view(ml_dtypes.bfloat16)


def _from_lists(t: _TensorFields, dtype: np.dtype) -> np.ndarray:
    """Decode the typed repeated fields (no raw_data) like ``to_array`` does."""
    if t.data_type in (1, 14):
        values = np.array(t.lists.get(4, []), dtype="<f4")
        return values.view(dtype) if t.data_type == 14 else values
    if t.data_type in (11, 15):
        values = np.array(t.lists.get(10, []), dtype="<f8")
        return values.view(dtype) if t.data_type == 15 else values
    if t.data_type == 7:
        return np.array(t.lists.get(7, []), dtype="<i8")
    if t.data_type in (12, 13):
        return np.array(t.lists.get(11, []), dtype="<u8").astype(dtype)
    bits = np.array(t.lists.get(5, []), dtype="<i8").astype("<i4").view("<u4")
    if t.data_type in _BITS16:
        return bits.astype("<u2").view(dtype)
    if t.data_type in _BITS8:
        return bits.astype("u1").view(dtype)
    return bits.view("<i4")


def _external_bytes(t: _TensorFields, base: Path) -> memoryview:
    path = base / t.external["location"]
    offset = int(t.external.get("offset", 0))
    with path.open("rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    length = int(t.external.get("length", len(mm) - offset))
    return memoryview(mm)[offset : offset + length]


def parse_tensor(message: Any, base: str | Path = "") -> tuple[str, np.ndarray]:
    """Decode a serialized TensorProto into ``(name, array)``.

    ``base`` is the directory external data locations are relative to.
    """
    t = _TensorFields(message)
    shape = tuple(t.dims)
    if t.data_type == _STRING:
        values = [s.decode("utf-8") for s in t.strings]
        return t.name, np.asarray(values).astype(object).reshape(shape)
    if t.data_type not in _DTYPES:
        raise NotImplementedError(f"ONNX tensor data type {t.data_type} ({t.name!r})")
    dtype = np.dtype(_DTYPES[t.data_type])
    if t.location == 1 or t.external:
        arr = np.frombuffer(_external_bytes(t, Path(base)), dtype=dtype)
    elif t.raw is not None:
        arr = np.frombuffer(t.raw, dtype=dtype)
    else:
        arr = _from_lists(t, dtype)
    arr = arr.reshape(shape)
    return t.name, _bf16_view(arr) if t.data_type == _BFLOAT16 else arr


def _attribute(message: Any, base: Path) -> Attribute:
    name = ""
    declared = UNDEFINED
    seen = UNDEFINED
    scalar: Any = None
    items: list[Any] = []
    for number, wire, value in iter_fields(message):
        if number == 1:
            name = _text(value)
        elif number == 20:
            declared = value
        elif number == 21:
            raise ValueError(f"Reference attribute {name!r} has no value")
        elif number in _ATTR_FIELDS:
            seen, repeated = _ATTR_FIELDS[number]
            decoded = _attr_value(seen, wire, value, base)
            if repeated:
                items.extend(decoded)
            else:
                scalar = decoded[0]
    kind = declared or seen
    if kind in (FLOATS, INTS, STRINGS, TENSORS, GRAPHS):
        return Attribute(name, kind, items)
    if scalar is None:
        scalar = _EMPTY.get(kind)
    return Attribute(name, kind, scalar)


def _attr_value(kind: int, wire: int, value: Any, base: Path) -> list[Any]:
    """Decode one attribute field occurrence into a list of values."""
    if kind in (FLOAT, FLOATS):
        return [float(v) for v in _fixed(value, "<f4")]
    if kind in (INT, INTS):
        return _varints(wire, value)
    if kind in (STRING, STRINGS):
        return [bytes(value)]
    if kind in (TENSOR, TENSORS):
        return [parse_tensor(value, base)[1]]
    return [_graph(value, base)]


def _value_info(message: Any) -> ValueInfo:
    info = ValueInfo("")
    for number, _, value in iter_fields(message):
        if number == 1:
            info.name = _text(value)
        elif number == 2:
            for kind, _, tensor_type in iter_fields(value):
                if kind == 1:  # TypeProto.tensor_type
                    info.elem_type, info.shape = _tensor_type(tensor_type)
    return info


def _tensor_type(message: Any) -> tuple[int, tuple[int | str | None, ...] | None]:
    elem_type = 0
    shape: tuple[int | str | None, ...] | None = None
    for number, _, value in iter_fields(message):
        if number == 1:
            elem_type = value
        elif number == 2:
            shape = tuple(_dimension(dim) for n, _, dim in iter_fields(value) if n == 1)
    return elem_type, shape


def _dimension(message: Any) -> int | str | None:
    dim: int | str | None = None
    for number, _, value in iter_fields(message):
        if number == 1:
            dim = _signed64(value)
        elif number == 2:
            dim = _text(value)
    return dim


def _node(message: Any, base: Path) -> Node:
    node = Node()
    for number, _, value in iter_fields(message):
        if number == 1:
            node.input.append(_text(value))
        elif number == 2:
            node.output.append(_text(value))
        elif number == 3:
            node.name = _text(value)
        elif number == 4:
            node.op_type = _text(value)
        elif number == 5:
            node.attribute.append(_attribute(value, base))
        elif number == 7:
            node.domain = _text(value)
    return node


def _graph(message: Any, base: Path) -> Graph:
    graph = Graph()
    for number, _, value in iter_fields(message):
        if number == 1:
            graph.node.append(_node(value, base))
        elif number == 2:
            graph.name = _text(value)
        elif number == 5:
            name, arr = parse_tensor(value, base)
            graph.initializer[name] = arr
        elif number == 11:
            graph.input.append(_value_info(value))
        elif number == 12:
            graph.output.append(_value_info(value))
    return graph


def load_graph(path: str | os.PathLike[str]) -> Graph:
    """Read the main graph of an ``.onnx`` file without the ``onnx`` package.

    Initializer arrays equal ``onnx.numpy_helper.to_array`` of ``onnx.load(path)``
    bit for bit, including tensors stored as external data next to the model.
    Raw and external tensors are read-only views of a private memory map that
    stays open while any of them is alive.
    """
    source = Path(path)
    with source.open("rb") as fh:
        if not fh.seek(0, 2):
            raise ValueError(f"ONNX file is empty: {source}")
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    graphs = [value for number, _, value in iter_fields(mm) if number == 7]
    if not graphs:
        raise ValueError(f"ONNX file has no graph: {source}")
    return _graph(graphs[-1], source.parent)


__all__ = [
    "Attribute",
    "Graph",
    "Node",
    "ValueInfo",
    "iter_fields",
    "load_graph",
    "parse_tensor",
    "read_varint",
]
