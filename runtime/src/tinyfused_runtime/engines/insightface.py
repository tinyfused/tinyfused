# SPDX-License-Identifier: MIT
"""Shared SCRFD decoding and InsightFace engine mixin for CUDA and Metal."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def _decode_scrfd_level(
    np: Any,
    raw: Any,
    offsets: Any,
    level: int,
    stride: int,
    count: int,
    anchor: int,
    width: int,
    threshold: float,
) -> Any:
    scores = raw[offsets[level] : offsets[level + 1]]
    keep = np.flatnonzero(scores >= threshold)
    cell = keep // anchor
    grid_w = width // stride
    x, y = cell % grid_w * stride, cell // grid_w * stride
    center = np.stack((x, y), axis=1)
    distance = (
        raw[offsets[level + 3] : offsets[level + 4]]
        .reshape(count, 4)[keep]
        .astype(np.float64)
        * stride
    )
    points = (
        raw[offsets[level + 6] : offsets[level + 7]]
        .reshape(count, 5, 2)[keep]
        .astype(np.float64)
        * stride
    )
    return np.column_stack(
        (
            center - distance[:, :2],
            center + distance[:, 2:],
            scores[keep],
            (points + center[:, None]).reshape(-1, 10),
        )
    )


def _nms_xyxy(np: Any, candidates: Any, iou_threshold: float) -> Any:
    x1, y1, x2, y2, scores = candidates[:, :5].astype(np.float64).T
    # InsightFace's NMS uses inclusive xyxy areas.
    area = np.maximum(0, x2 - x1 + 1) * np.maximum(0, y2 - y1 + 1)
    order = np.argsort(-scores, kind="stable")
    selected = []
    while order.size:
        top, remaining = order[0], order[1:]
        selected.append(top)
        iw = np.maximum(
            0,
            np.minimum(x2[top], x2[remaining]) - np.maximum(x1[top], x1[remaining]) + 1,
        )
        ih = np.maximum(
            0,
            np.minimum(y2[top], y2[remaining]) - np.maximum(y1[top], y1[remaining]) + 1,
        )
        overlap = iw * ih
        union = area[top] + area[remaining] - overlap
        order = remaining[overlap <= iou_threshold * union]
    return candidates[selected]


def _scrfd_layout(
    np: Any, image_size: Sequence[int], anchors: Sequence[int]
) -> tuple[tuple[int, int, int], list[int], Any]:
    h, w = image_size
    strides = (8, 16, 32)
    counts = [h // s * (w // s) * a for s, a in zip(strides, anchors)]
    offsets = np.cumsum([0, *counts, *(4 * n for n in counts), *(10 * n for n in counts)])
    return strides, counts, offsets


def decode_scrfd(
    raw: Any,
    image_size: Sequence[int],
    anchors: Sequence[int],
    threshold: float,
    iou_threshold: float,
) -> Any:
    import numpy as np  # type: ignore[import-not-found]

    if not 0 <= threshold <= 1 or not 0 <= iou_threshold <= 1:
        raise ValueError("SCRFD score and IoU thresholds must be probabilities")
    strides, counts, offsets = _scrfd_layout(np, image_size, anchors)
    if len(anchors) != 3 or len(raw) != offsets[-1]:
        raise ValueError("Invalid SCRFD output layout")
    w = image_size[1]
    rows = [
        _decode_scrfd_level(np, raw, offsets, i, stride, count, anchor, w, threshold)
        for i, (stride, count, anchor) in enumerate(zip(strides, counts, anchors))
    ]
    with np.errstate(over="ignore"):
        candidates = np.concatenate(rows).astype(np.float32)
    candidates = candidates[np.isfinite(candidates).all(axis=1)]
    return _nms_xyxy(np, candidates, iou_threshold)


class InsightFaceMixin:
    """Shared SCRFD detection and ArcFace embedding methods over ``TurnDetector``."""

    engine = "insightface"

    def __call__(self, value: Any) -> Any:
        return self.forward(value)  # type: ignore[attr-defined]

    def detect(
        self, image: Any, *, threshold: float = 0.5, iou_threshold: float = 0.4
    ) -> Any:
        """Return [x1, y1, x2, y2, score, five xy pairs] in input-image pixels."""
        if self.manifest["variant"] != "scrfd":  # type: ignore[attr-defined]
            raise ValueError("Detection requires a SCRFD pack")
        return decode_scrfd(
            self.forward(image),  # type: ignore[attr-defined]
            self.input_shape[:2],  # type: ignore[attr-defined]
            self.manifest["config"]["anchors"],  # type: ignore[attr-defined]
            threshold,
            iou_threshold,
        )

    def embed(self, crop: Any) -> Any:
        if self.manifest["variant"] == "scrfd":  # type: ignore[attr-defined]
            raise ValueError("Embedding requires an ArcFace pack")
        return self.forward(crop)  # type: ignore[attr-defined]
