# SPDX-License-Identifier: MIT
"""Shared Surya SegFormer detector & REC2 recognizer planning and ctypes engine logic."""

from __future__ import annotations

import ctypes as C
import math
import os
import sys
from collections.abc import Callable
from contextlib import nullcontext
from typing import Any, NamedTuple

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import CTypesABI, native_call, native_close

_POINTER = C.POINTER(C.c_float)


class _Op(C.Structure):
    _fields_ = [
        (name, C.c_int32)
        for name in (
            "code count dst x r weight bias rows channels inner width height "
            "out_width out_height window stride padding mode"
        ).split()
    ] + [("eps", C.c_float)]


_ROWS, _COL, _NORM, _LINEAR, _EPILOGUE, _ATTENTION, _DEPTHWISE, _RESIZE_JOIN, _HEATMAP = range(9)


class _Plan:
    def __init__(self, manifest: dict[str, Any], width: int, height: int) -> None:
        cfg = manifest["config"]
        self.offsets: dict[str, Any] = manifest["offsets"]
        self.file_elements: int = manifest["total_bytes"] // 4
        self.ops: list[_Op] = []
        self.end = self.capacity = 0
        stages = []
        wi, hi = width, height
        for stride, sr in zip(cfg["strides"], cfg["sr_ratios"]):
            w, h = (wi + stride - 1) // stride, (hi + stride - 1) // stride
            if min(w, h) < sr:
                raise ValueError("Image is smaller than the SegFormer attention reduction")
            stages.append((w, h))
            wi, hi = w, h
        wo, ho = stages[0]
        self.shape = len(cfg["labels"]), ho, wo
        self.input = self.slot(3 * width * height)
        self.output = self.slot(wo * ho * self.shape[0])
        self.rows = self.slot(
            max(3 * width * height, *(w * h * c for (w, h), c in zip(stages, cfg["hidden_sizes"])))
        )
        self.add(_ROWS, width * height * 3, self.rows, self.input, rows=width * height, channels=3)
        p, total = cfg["projection"], wo * ho
        joined_width = p * len(stages)
        joined = self.slot(total * joined_width)
        mark, previous = self.end, 3
        for i, (w, h) in enumerate(stages):
            self.stage(cfg, i, width, height, w, h, previous, joined, wo, ho)
            width, height, previous = w, h, cfg["hidden_sizes"][i]
            self.end = mark
        fused, logits = self.slot(total * cfg["decoder"]), self.slot(total * self.shape[0])
        self.mm("fuse", joined, fused, total, cfg["decoder"], joined_width, mode=1)
        self.mm("classifier", fused, logits, total, self.shape[0], cfg["decoder"])
        self.add(_HEATMAP, total * self.shape[0], self.output, logits, rows=total, channels=self.shape[0])
        self.commands = (_Op * len(self.ops))(*self.ops)

    def slot(self, count: int) -> int:
        start = (self.end + 63) & ~63
        self.end = start + count
        self.capacity = max(self.capacity, self.end)
        if not 0 < count or self.capacity > (1 << 29):
            raise ValueError("Surya scratch size exceeds the supported range")
        return start

    def add(self, code: int, count: int, dst: int, x: int, **parameters: Any) -> None:
        self.ops.append(_Op(code=code, count=count, dst=dst, x=x, **parameters))

    def tensor(self, key: str, size: int) -> int:
        loc = self.offsets.get(key)
        if type(loc) is not int or loc < 0 or loc % 256 or loc // 4 + size > self.file_elements:
            raise ValueError(f"Invalid Surya weight range for {key}")
        return loc // 4

    def mm(
        self, name: str, x: int, dst: int, rows: int, out: int, k: int, residual: int = -1, mode: int = 0
    ) -> None:
        self.add(_LINEAR, rows * out, dst, x, rows=rows, channels=out, inner=k, weight=self.tensor(name + ".w", out * k))
        self.add(_EPILOGUE, rows * out, dst, dst, channels=out, r=residual, mode=mode, bias=self.tensor(name + ".b", out))

    def norm(self, name: str, x: int, dst: int, rows: int, channels: int, eps: float) -> None:
        self.add(
            _NORM, rows, dst, x, channels=channels, eps=eps,
            weight=self.tensor(name + ".w", channels), bias=self.tensor(name + ".b", channels),
        )

    def conv(
        self, name: str, x: int, col: int, dst: int, wi: int, hi: int, wo: int, ho: int,
        inp: int, out: int, k: int, stride: int, pad: int,
    ) -> None:
        inner = inp * k * k
        self.add(
            _COL, wo * ho * inner, col, x, inner=inner, channels=inp,
            width=wi, height=hi, out_width=wo, window=k, stride=stride, padding=pad,
        )
        self.mm(name, col, dst, wo * ho, out, inner)

    def stage(
        self, cfg: dict[str, Any], i: int, wi: int, hi: int, w: int, h: int,
        previous: int, joined: int, wo: int, ho: int,
    ) -> None:
        width, heads, sr, window = cfg["hidden_sizes"][i], cfg["num_attention_heads"][i], cfg["sr_ratios"][i], cfg["patch_sizes"][i]
        ff, eps = width * cfg["mlp_ratios"][i], cfg["eps"]
        kw, kh = w // sr, h // sr
        count, kv_count = w * h, kw * kh
        n = count * width
        col = self.slot(max(count * previous * window**2, kv_count * width * sr**2))
        a, b, norm, q, attention = (self.slot(n) for _ in range(5))
        kv, z = self.slot(2 * kv_count * width), self.slot(kv_count * width)
        up, act = self.slot(count * ff), self.slot(count * ff)
        patch = str(i)
        self.conv(patch + ".embed", self.rows, col, b, wi, hi, w, h, previous, width, window, cfg["strides"][i], window // 2)
        self.norm(patch + ".initial", b, a, count, width, eps)
        for j in range(cfg["depths"][i]):
            base = f"{i}.{j}."
            self.norm(base + "n1", a, norm, count, width, eps)
            self.mm(base + "query", norm, q, count, width, width)
            if sr != 1:
                self.conv(base + "reduce", norm, col, z, w, h, kw, kh, width, width, sr, sr, 0)
                self.norm(base + "rn", z, norm, kv_count, width, eps)
            self.mm(base + "kv", norm, kv, kv_count, 2 * width, width)
            self.add(_ATTENTION, count * heads, attention, q, rows=count, channels=width, inner=kv_count, r=kv, window=width // heads, mode=heads)
            self.mm(base + "out", attention, b, count, width, width, residual=a)
            self.norm(base + "n2", b, norm, count, width, eps)
            self.mm(base + "up", norm, up, count, ff, width)
            self.add(_DEPTHWISE, count * ff, act, up, width=w, height=h, channels=ff, weight=self.tensor(base + "dw.w", ff * 9), bias=self.tensor(base + "dw.b", ff))
            self.mm(base + "down", act, a, count, width, ff, residual=b)
        self.norm(patch + ".post", a, self.rows, count, width, eps)
        p = cfg["projection"]
        projection = self.slot(count * p)
        self.mm(patch + ".proj", self.rows, projection, count, p, width)
        stages = len(cfg["hidden_sizes"])
        self.add(
            _RESIZE_JOIN, wo * ho * p, joined, projection, width=w, height=h,
            out_width=wo, out_height=ho, channels=p, inner=stages * p, mode=(stages - 1 - i) * p,
        )


class _RecOp(C.Structure):
    _fields_ = [
        (name, C.c_int)
        for name in "code count dst x r w b rows cols inner hq hkv dim width height window shift cap keys flags workspace batch".split()
    ] + [("alpha", C.c_float)]


class _RecIo(C.Structure):
    _fields_ = [
        (name, C.c_int)
        for name in "input input_count context context_count output output_count batch".split()
    ]


(
    _REC_PATCH, _REC_GEMM, _REC_LAYER_NORM, _REC_RMS, _REC_CAST, _REC_ADD, _REC_HALF_ADD,
    _REC_PARTITION, _REC_RESTORE, _REC_SWIN_ATTN, _REC_PATCH_MERGE, _REC_EMBED, _REC_GEGLU,
    _REC_SPLIT_Q, _REC_SPLIT_KV, _REC_SCATTER, _REC_ATTENTION, _REC_CAST_BIAS, _REC_LAST,
) = range(19)


_SURYA_OCR_ABI = CTypesABI(
    "tf_surya_ocr",
    {
        "create": (["s"], "v"),
        "destroy": (["v"], None),
        "last_error": ([], "s"),
        "configure": (["v", C.POINTER(_Op), "i", "i"], "i"),
        "detect": (["v", _POINTER, "i", "i", _POINTER, "i", "i"], "i"),
    },
)

_SURYA_REC_ABI = CTypesABI(
    "tf_surya_rec",
    {
        "create": (["s", "s", "z", "z", "i", "i", "i"], "v"),
        "forward": (["v", "i", C.POINTER(_RecOp), "i", C.POINTER(_RecIo), "v", _POINTER, _POINTER], "i"),
        "reserve": (["v", "z", "z"], "i"),
        "destroy": (["v"], None),
        "graph_active": (["v"], "i"),
    },
)


def bind_surya_ocr_lib(lib: C.CDLL) -> C.CDLL:
    return _SURYA_OCR_ABI.bind(lib)


def bind_surya_rec_lib(lib: C.CDLL) -> C.CDLL:
    return _SURYA_REC_ABI.bind(lib)


def recognition_tables(
    manifest: dict[str, Any], file_bytes: int, *, recognition_format: str, page_align: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    if manifest.get("format") != recognition_format:
        raise ValueError("Expected packed Surya rec2 weights")
    total = manifest.get("total_bytes")
    if type(total) is not int or total != file_bytes or total % page_align:
        raise ValueError("Invalid Surya rec2 total_bytes for the packed file")
    offsets, tensors = manifest.get("offsets"), manifest.get("tensors")
    if not isinstance(offsets, dict) or not isinstance(tensors, dict):
        raise ValueError("Missing Surya rec2 offsets or tensors table")
    return offsets, tensors


def recognition_weights(
    manifest: dict[str, Any],
    file_bytes: int,
    *,
    recognition_format: str,
    page_align: int,
    recognition_configuration: Callable[[dict[str, Any]], dict[str, Any]],
    recognition_tensors: Callable[[dict[str, Any]], Any],
    packed_shape: Callable[[Any], tuple[int, ...]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    offsets, tensors = recognition_tables(
        manifest, file_bytes, recognition_format=recognition_format, page_align=page_align
    )
    cfg = recognition_configuration(manifest["config"])
    end = 0
    for name, fp32, sources, _ in recognition_tensors(cfg):
        shape = packed_shape(sources)
        offset = offsets.get(name)
        dtype, size = ("<f4", 4) if fp32 else ("<f2", 2)
        nbytes = math.prod(shape) * size
        expected = dict(offset=offset, nbytes=nbytes, shape=list(shape), dtype=dtype)
        if (
            type(offset) is not int
            or offset < end
            or offset % 256
            or offset + nbytes > file_bytes
            or tensors.get(name) != expected
        ):
            raise ValueError(f"Invalid Surya rec2 tensor shape or byte extent for {name}")
        end = offset + nbytes
    return cfg, offsets


class _ArenaTooLarge(ValueError):
    """The native engine takes one scratch buffer of at most 1 GiB."""


class _RecStorage:
    """Place buffers for `batch` lines. Callers count what one line needs."""

    def __init__(self, base: int = 0, batch: int = 1) -> None:
        self.end = self.capacity = base
        self.zero = 0
        self.batch = batch

    def slot(self, count: int, size: int = 2) -> int:
        start = (self.end + 255) & ~255
        self.end = start + self.batch * count * size
        self.capacity = max(self.capacity, self.end)
        if count <= 0 or self.capacity > (1 << 30):
            raise _ArenaTooLarge("Surya rec2 scratch arena exceeds 1 GiB")
        return start

    def caches(
        self, spec: dict[str, Any], cross_rows: int, self_rows: int
    ) -> list[tuple[tuple[int, int] | None, tuple[int, int] | None]]:
        width = spec["kv"] * spec["dim"]
        pair = lambda rows: (self.slot(rows * width), self.slot(rows * width))
        return [
            (pair(self_rows) if flags & 1 else None, pair(cross_rows) if flags & 2 else None)
            for flags in spec["flags"]
        ]


class _RecPlan(_RecStorage):
    def __init__(self, base: int, weights: dict[str, Any], batch: int = 1) -> None:
        super().__init__(base, batch)
        self.weights = weights
        self.commands: list[_RecOp] = []

    def op(
        self, code: int, dst: int, x: int, rows: int, cols: int, count: int | None = None, **kw: Any
    ) -> int:
        self.commands.append(
            _RecOp(
                code=code, count=self.batch * (rows * cols if count is None else count),
                dst=dst, x=x, rows=rows, cols=cols, batch=self.batch, **kw,
            )
        )
        return dst

    def gemm(
        self, x: int, name: str, rows: int, cols: int, inner: int, *, fp32: bool = False, dst: int | None = None
    ) -> int:
        if dst is None:
            dst = self.slot(rows * cols, 4 if fp32 else 2)
        return self.op(_REC_GEMM, dst, x, rows, cols, inner=inner, w=self.weights[name], flags=int(fp32))

    def norm(self, x: int, name: str, rows: int, cols: int, eps: float, *, rms: bool = False) -> int:
        self.zero = max(self.zero, self.batch * rows * cols * 4)
        return self.op(
            _REC_RMS if rms else _REC_LAYER_NORM, self.slot(rows * cols), x, rows, cols,
            w=self.weights[name], b=-1 if rms else self.weights[name + ".b"], alpha=eps,
        )

    def cast(self, x: int, rows: int, cols: int) -> int:
        return self.op(_REC_CAST, self.slot(rows * cols), x, rows, cols)

    def add(
        self, x: int, rows: int, cols: int, *, residual: int = -1, bias: str | None = None,
        position: str | None = None, dst: int | None = None, half: bool = False,
    ) -> int:
        if dst is None:
            dst = self.slot(rows * cols, 4) if half else x
        return self.op(
            _REC_HALF_ADD if half else _REC_ADD, dst, x, rows, cols, r=residual,
            w=-1 if bias is None else self.weights[bias], b=-1 if position is None else self.weights[position],
        )

    def vision(self, c: dict[str, Any], pixels: int) -> tuple[int, int]:
        result, window = self._stem(c, pixels), c["window"]
        for i, stage in enumerate(c["stages"]):
            width, height, size = stage["width"], stage["height"], stage["channels"]
            rows = width * height
            other, mark = self.slot(rows * size, 4), self.end
            for j in range(stage["depth"]):
                shift = window // 2 if j % 2 and min(width, height) > window else 0
                self._swin_block(c, stage, f"swin.{i}.{j}.", shift, result, other)
                self.end = mark
                result, other = other, result
            if i + 1 < len(c["stages"]):
                exp_rows = ((width + 1) // 2) * ((height + 1) // 2)
                expanded = self.op(
                    _REC_PATCH_MERGE, self.slot(exp_rows * 4 * size, 4), result, exp_rows, size,
                    count=exp_rows * 4 * size, width=width, height=height, window=2,
                )
                normed = self.norm(expanded, f"swin.{i}.merge_norm", exp_rows, 4 * size, c["eps"])
                result = self.gemm(normed, f"swin.{i}.merge", exp_rows, 2 * size, 4 * size, fp32=True)
        return self.add(result, rows, size, position="swin.final_pos"), rows

    def _stem(self, c: dict[str, Any], pixels: int) -> int:
        first = c["stages"][0]
        rows, size, patch = first["width"] * first["height"], c["embed"], c["patch"]
        cols = 3 * patch * patch
        planes = self.op(
            _REC_PATCH, self.slot(rows * cols), pixels, rows, cols,
            width=c["width"], height=c["height"], cap=first["width"], window=patch,
        )
        x = self.gemm(planes, "swin.patch", rows, size, cols, fp32=True)
        self.add(x, rows, size, bias="swin.patch.b")
        return self.add(self.norm(x, "swin.norm", rows, size, c["eps"]), rows, size, position="swin.pos", half=True)

    def _swin_block(
        self, c: dict[str, Any], stage: dict[str, Any], name: str, shift: int, x: int, dest: int
    ) -> None:
        width, height, channels, heads, kv, dim, ff = (
            stage[k] for k in ("width", "height", "channels", "heads", "kv", "dim", "ff")
        )
        window, eps = c["window"], c["eps"]
        nw, nh = (width + window - 1) // window, (height + window - 1) // window
        m, rows, packed = nw * nh * window * window, width * height, channels + 2 * kv * dim
        shape = dict(width=width, height=height, window=window, shift=shift)
        windows = self.op(_REC_PARTITION, self.slot(m * channels), self.norm(x, name + "n1", rows, channels, eps), m, channels, **shape)
        qkv = self.gemm(windows, name + "qkv", m, packed, channels, fp32=c["qkv_bias"])
        if c["qkv_bias"]:
            qkv = self.op(_REC_CAST_BIAS, self.slot(m * packed), qkv, m, packed, w=self.weights[name + "qkv.b"])
        att = self.op(
            _REC_SWIN_ATTN, self.slot(m * channels), qkv, m, channels, count=m * heads,
            hq=heads, hkv=kv, dim=dim, width=nw, height=nh, window=window, shift=shift,
            w=self.weights[name + "relative"], alpha=dim**-0.5,
        )
        restored = self.op(_REC_RESTORE, self.slot(rows * channels), att, rows, channels, **shape)
        current = self.gemm(restored, name + "out", rows, channels, channels, fp32=True)
        self.add(current, rows, channels, residual=x, bias=name + "out.b")
        up = self.gemm(self.norm(current, name + "n2", rows, channels, eps), name + "up", rows, ff, channels, fp32=True)
        gelu = self.op(_REC_CAST_BIAS, self.slot(rows * ff), up, rows, ff, w=self.weights[name + "up.b"], flags=1)
        self.gemm(gelu, name + "down", rows, channels, ff, fp32=True, dst=dest)
        self.add(dest, rows, channels, residual=current, bias=name + "down.b")

    def attention(
        self, x: int, rows: int, shape: dict[str, Any], keys: int, cap: int, cache: tuple[int, int], causal: bool
    ) -> int:
        heads, kv, dim = shape["heads"], shape["kv"], shape["dim"]
        dst = self.slot(rows * heads * dim)
        workspace = self.slot(heads * ((cap + 127) // 128 + 1) * 66, 4) if rows == 1 and dim == 64 else 0
        return self.op(
            _REC_ATTENTION, dst, x, rows, heads * dim, count=rows * heads, hq=heads, hkv=kv,
            dim=dim, keys=keys, cap=cap, r=cache[0], b=cache[1], flags=int(causal),
            alpha=dim**-0.5, workspace=workspace,
        )

    def _cross(
        self, n: str, s: dict[str, Any], rows: int, x: int, cache: tuple[int, int], memory: int | None, cross_rows: int
    ) -> int:
        width, heads, kv, dim, eps = (s[k] for k in ("width", "heads", "kv", "dim", "eps"))
        shape, kw = dict(hq=heads, hkv=kv, dim=dim), kv * dim
        if memory is not None:
            packed = self.gemm(memory, n + "ckv", cross_rows, 2 * kw, s["memory"])
            self.op(_REC_SPLIT_KV, cache[0], packed, cross_rows, kw, r=cache[1], **shape)
        q_row = self.gemm(self.norm(x, n + "cn", rows, width, eps, rms=True), n + "cq", rows, width, width)
        q = q_row if (rows > 1 and s.get("flat_cross_queries")) else self.op(_REC_SPLIT_Q, self.slot(rows * width), q_row, rows, width, **shape)
        att = self.attention(q, rows, s, cross_rows, cross_rows, cache, False)
        return self.add(self.gemm(att, n + "co", rows, width, width, fp32=True), rows, width, residual=x, bias=n + "co.b")

    def _self(
        self, n: str, s: dict[str, Any], rows: int, current: int, original: int, cache: tuple[int, int], capacity: int
    ) -> int:
        width, heads, kv, dim, eps = (s[k] for k in ("width", "heads", "kv", "dim", "eps"))
        packed = self.gemm(self.norm(current, n + "sn", rows, width, eps, rms=True), n + "qkv", rows, width + 2 * kv * dim, width)
        q = self.op(
            _REC_SCATTER, self.slot(rows * width), packed, rows, width + 2 * kv * dim,
            hq=heads, hkv=kv, dim=dim, cap=capacity, r=cache[0], b=cache[1], alpha=math.log2(s["theta"]),
        )
        att = self.attention(q, rows, s, rows, capacity, cache, s["causal"])
        return self.add(self.gemm(att, n + "so", rows, width, width, fp32=True), rows, width, residual=original, bias=n + "so.b")

    def stack(
        self, name: str, s: dict[str, Any], rows: int, ids: int, memory: int | None,
        cross_rows: int, capacity: int, caches: list[tuple[tuple[int, int] | None, tuple[int, int] | None]],
        *, last: bool = False,
    ) -> int:
        width, ff, eps = s["width"], s["ff"], s["eps"]
        if memory is not None:
            memory = self.cast(memory, cross_rows, s["memory"])
        x = self.op(_REC_EMBED, self.slot(rows * width, 4), ids, rows, width, inner=s["vocab"], w=self.weights[name + ".embed"])
        other, mark = self.slot(rows * width, 4), self.end
        for i, (self_cache, cross_cache) in enumerate(caches):
            n, current = f"{name}.{i}.", x
            if cross_cache is not None:
                current = self._cross(n, s, rows, x, cross_cache, memory, cross_rows)
            if self_cache is not None:
                residual = current if s.get("residual_from_cross") else x
                current = self._self(n, s, rows, current, residual, self_cache, capacity)
            gu = self.gemm(self.norm(current, n + "rn", rows, width, eps, rms=True), n + "gu", rows, 2 * ff, width)
            active = self.op(_REC_GEGLU, self.slot(rows * ff), gu, rows, ff)
            self.gemm(active, n + "down", rows, width, ff, fp32=True, dst=other)
            self.add(other, rows, width, residual=current)
            self.end = mark
            x, other = other, x
        if last and self.batch == 1:
            x += (rows - 1) * width * 4
            rows = 1
        elif last:
            x = self.op(_REC_LAST, self.slot(width, 4), x, rows, width, count=width)
            rows = 1
        return self.norm(x, name + ".final", rows, width, eps, rms=True)

    def text(
        self, c: dict[str, Any], capacity: int,
        caches: list[tuple[tuple[int, int] | None, tuple[int, int] | None]], rows: int, refresh: bool,
    ) -> tuple[C.Array[_RecOp], _RecIo]:
        lang = c["decoder"]
        ids = self.slot(rows, 4)
        ctx_count = c["queries"] * c["learned"]["width"] if refresh else 0
        memory = self.slot(ctx_count, 4) if refresh else None
        h = self.stack("dec", lang, rows, ids, memory, c["queries"], capacity, caches, last=True)
        logits = self.gemm(h, "dec.head", 1, lang["vocab"], lang["width"], fp32=True)
        return self.finish(_RecIo(ids, rows, memory or 0, ctx_count, logits, lang["vocab"]))

    def line(
        self, c: dict[str, Any], caches: list[tuple[tuple[int, int] | None, tuple[int, int] | None]] | None
    ) -> tuple[C.Array[_RecOp], _RecIo]:
        pixel_count = 3 * c["width"] * c["height"]
        pixels = self.slot(pixel_count, 4)
        image, rows = self.vision(c, pixels)
        if caches is None:
            return self.finish(_RecIo(pixels, pixel_count, 0, 0, image, rows * c["stages"][-1]["channels"]))
        learned = c["learned"]
        n, width = c["queries"], learned["width"]
        h = self.stack("query", learned, n, -1, image, rows, n, caches)
        return self.finish(_RecIo(pixels, pixel_count, 0, 0, self.add(h, n, width, half=True), n * width))

    def finish(self, io: _RecIo) -> tuple[C.Array[_RecOp], _RecIo]:
        io.batch = self.batch
        for name in ("input_count", "context_count", "output_count"):
            setattr(io, name, self.batch * getattr(io, name))
        return (_RecOp * len(self.commands))(*self.commands), io


class _BatchDecoder(NamedTuple):
    """Decoder plans for a fixed number of lines with prompts of one length."""

    lines: int
    prompt: int
    prefill: tuple[C.Array[_RecOp], _RecIo]
    step: tuple[C.Array[_RecOp], _RecIo]
    arena: int
    zero: int

    @classmethod
    def build(
        cls, c: dict[str, Any], weights: dict[str, Any], base: int, capacity: int, lines: int, prompt: int
    ) -> _BatchDecoder:
        storage = _RecStorage(base, lines)
        caches = storage.caches(c["decoder"], c["queries"], capacity)
        plans = [_RecPlan(storage.end, weights, lines) for _ in range(2)]
        prefill = plans[0].text(c, capacity, caches, prompt, True)
        step = plans[1].text(c, capacity, caches, 1, False)
        arena, zero = (max(getattr(p, k) for p in plans) for k in ("capacity", "zero"))
        return cls(lines, prompt, prefill, step, arena, zero)


# ---------------------------------------------------------------------------
# Shared detector & recognizer methods
# ---------------------------------------------------------------------------


def _surya_check(self: Any, ok: bool, operation: str, prefix: str = "Surya") -> None:
    if not ok:
        message = self._lib.tf_surya_ocr_last_error()
        raise RuntimeError(f"{prefix} {operation}: {message.decode() if message else 'unknown error'}")


@native_call
def surya_ocr_detect(self: Any, pixels: Any) -> Any:
    """Return [classes, ceil(H / 4), ceil(W / 4)] probability heatmaps for normalized RGB."""
    if not self._handle:
        raise RuntimeError("Surya detector is closed")
    pixels = np.ascontiguousarray(pixels, dtype=np.float32)
    if pixels.ndim != 3 or pixels.shape[0] != 3 or not all(0 < n <= 2048 for n in pixels.shape[1:]):
        raise ValueError("Expected normalized [3, H, W] pixels with H and W at most 2048")
    shape = pixels.shape[1:]
    if self._shape != shape:
        plan = _Plan(self._manifest, shape[1], shape[0])
        self._check(
            self._lib.tf_surya_ocr_configure(self._handle, plan.commands, len(plan.ops), plan.capacity) == 0,
            "configure",
        )
        self._plan, self._shape = plan, shape
    plan = self._plan
    result = np.empty(plan.shape, np.float32)
    rc = self._lib.tf_surya_ocr_detect(
        self._handle, pixels.ctypes.data_as(_POINTER), pixels.size, plan.input,
        result.ctypes.data_as(_POINTER), result.size, plan.output,
    )
    self._check(rc == 0, "detect")
    return result


@native_close
def surya_ocr_close(self: Any) -> None:
    if self._handle:
        self._lib.tf_surya_ocr_destroy(self._handle)
        self._handle = None


@native_call
def _rec_forward(
    self: Any, mode: int, operations: tuple[C.Array[_RecOp], _RecIo],
    data: Any, context: Any, out: int | None = None,
) -> Any:
    plan, io = operations
    output = np.empty(io.output_count if out is None else 0, np.float32)
    rc = self._lib.tf_surya_rec_forward(
        self._handle, mode, plan, len(plan), C.byref(io), data.ctypes.data,
        context, C.cast(output.ctypes.data if out is None else out, _POINTER),
    )
    self._check(rc == 0, ["encode_line", "prefill", "step"][mode])
    return output


def _rec_pixels(self: Any, pixels: Any) -> Any:
    pixels = np.ascontiguousarray(pixels, dtype=np.float32)
    if pixels.shape != (3, self.config["height"], self.config["width"]):
        raise ValueError("Expected normalized Surya pixels in [3, height, width] order")
    return pixels


@native_call
def _rec_encode_vision(self: Any, pixels: Any) -> Any:
    stage = self.config["stages"][-1]
    return self._forward(0, self._plan().line(self.config, None), self._pixels(pixels), None).reshape(-1, stage["channels"])


@native_call
def _rec_encode_line(self: Any, pixels: Any) -> Any:
    return self._forward(0, self._line, self._pixels(pixels), None).reshape(self.context_shape)


@native_call
def _rec_reserve(self: Any, lines: int, prompt: int) -> str | None:
    if lines < 1 or not 1 <= prompt <= self.capacity:
        raise ValueError("Invalid Surya batch or prompt length")
    if self._batch and (self._batch.lines, self._batch.prompt) == (lines, prompt):
        return None
    try:
        batch = _BatchDecoder.build(self.config, self._weights, self._batch_base, self.capacity, lines, prompt)
    except _ArenaTooLarge:
        return f"a Surya batch of {lines} lines with prompts of {prompt} tokens needs more than 1 GiB"
    arena, zero = max(self._arena, batch.arena), max(self._zero, batch.zero)
    if (arena, zero) != (self._arena, self._zero):
        if self._lib.tf_surya_rec_reserve(self._handle, arena, zero):
            return f"no GPU memory for a Surya batch of {lines} lines"
        self._arena, self._zero = arena, zero
    self._batch = batch
    return None


@native_call
def _rec_prefill_batch(self: Any, ids: Any, contexts: Any, out: int | None = None) -> Any:
    ids, batch = np.asarray(ids), self._batch
    if batch is None or ids.shape != (batch.lines, batch.prompt):
        raise ValueError("Call reserve for this Surya batch and prompt length")
    contexts = np.ascontiguousarray(contexts, dtype=np.float32)
    if contexts.shape != (batch.lines, *self.context_shape):
        raise ValueError("Expected Surya learned query states for each line")
    logits = self._forward(1, batch.prefill, self._token_ids(ids), contexts.ctypes.data_as(_POINTER), out)
    return logits.reshape(batch.lines, -1) if out is None else None


@native_call
def _rec_step_batch(self: Any, tokens: Any, out: int | None = None) -> Any:
    tokens, batch = np.asarray(tokens), self._batch
    if batch is None or tokens.shape != (batch.lines,):
        raise ValueError("Expected one Surya token for each of the lines")
    logits = self._forward(2, batch.step, self._token_ids(tokens), None, out)
    return logits.reshape(batch.lines, -1) if out is None else None


def _rec_token_ids(self: Any, array: Any) -> Any:
    if array.dtype.kind not in "iu" or np.any(array < 0) or np.any(array >= self.config["decoder"]["vocab"]):
        raise ValueError("Invalid Surya token ID")
    return np.ascontiguousarray(array, dtype=np.int32)


def _rec_tokens(self: Any, ids: Any) -> Any:
    array = np.asarray(ids)
    if array.ndim != 1 or not 0 < array.size <= self.capacity:
        raise ValueError("Surya token count exceeds KV capacity")
    return self._token_ids(array)


@native_call
def _rec_prefill(self: Any, ids: Any, context: Any) -> Any:
    ids = self._tokens(ids)
    context = np.ascontiguousarray(context, dtype=np.float32)
    if context.shape != self.context_shape:
        raise ValueError("Expected Surya learned query states")
    if self._prefill_rows != ids.size:
        self._prefill = self._plan().text(self.config, self.capacity, self._decoder, ids.size, True)
        self._prefill_rows = ids.size
    return self._forward(1, self._prefill, ids, context.ctypes.data_as(_POINTER))


@native_call
def _rec_step(self: Any, token: int) -> Any:
    return self._forward(2, self._step, self._tokens([token]), None)


@native_call
def _rec_graph_active(self: Any) -> bool:
    return bool(self._lib.tf_surya_rec_graph_active(self._handle))


def make_surya_ocr_methods(pack_detection_fn: Callable[..., Any]) -> dict[str, Any]:
    @classmethod
    def from_checkpoint(
        cls: type[Any], checkpoint_dir: str | os.PathLike[str], tfw_path: str | os.PathLike[str], **options: Any
    ) -> Any:
        return cls(pack_detection_fn(checkpoint_dir, tfw_path), **options)

    return {
        "from_checkpoint": from_checkpoint,
        "_check": lambda self, ok, op: _surya_check(self, ok, op, "Surya"),
        "detect": surya_ocr_detect,
        "close": surya_ocr_close,
        "__del__": lambda self: self.close(),
    }


def make_surya_rec_methods(
    pack_recognition_fn: Callable[..., Any], *, is_cuda_fn: Callable[[], bool]
) -> dict[str, Any]:
    @classmethod
    def from_checkpoint(
        cls: type[Any], checkpoint_dir: str | os.PathLike[str], tfw_path: str | os.PathLike[str], **options: Any
    ) -> Any:
        return cls(pack_recognition_fn(checkpoint_dir, tfw_path), **options)

    @native_close
    def close(self: Any) -> None:
        if self._handle:
            cuda = getattr(sys.modules.get("torch"), "cuda", None)
            guard = cuda.device(0) if is_cuda_fn() and cuda is not None and cuda.is_initialized() else nullcontext()
            with guard:
                self._lib.tf_surya_rec_destroy(self._handle)
                self._handle = None

    return {
        "from_checkpoint": from_checkpoint,
        "_check": lambda self, ok, op: _surya_check(self, ok, op, "Surya rec2"),
        "_forward": _rec_forward,
        "_pixels": _rec_pixels,
        "_encode_vision": _rec_encode_vision,
        "encode_line": _rec_encode_line,
        "reserve": _rec_reserve,
        "prefill_batch": _rec_prefill_batch,
        "step_batch": _rec_step_batch,
        "_tokens": _rec_tokens,
        "_token_ids": _rec_token_ids,
        "prefill": _rec_prefill,
        "step": _rec_step,
        "graph_active": property(_rec_graph_active),
        "close": close,
        "__del__": lambda self: self.close(),
    }
