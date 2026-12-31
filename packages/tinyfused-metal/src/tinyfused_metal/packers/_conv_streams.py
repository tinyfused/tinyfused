# SPDX-License-Identifier: MIT
"""Weights in the order in which the convolutions of tf_metal_conv1d.metal read them."""

import numpy as np  # type: ignore[import-not-found]


def stream(w: np.ndarray) -> np.ndarray:
    """W[C_out, C_in, K] or [C_out, C_in] in the order in which tf_products (tf_metal_conv1d.metal) reads it: 32 output columns
    after the other, and blocks of 8x8. Padded with zeros to 32 columns."""
    w = w.reshape(*w.shape[:2], -1)
    w = np.pad(w, [(0, -n % 32) for n in w.shape[:2]] + [(0, 0)])
    outputs, inputs, taps = w.shape
    w = w.reshape(outputs // 32, 4, 8, inputs // 32, 4, 8, taps)
    return np.ascontiguousarray(w.transpose(0, 3, 6, 4, 1, 5, 2))


# Weights of tf_toom_conv_f32: seven streams, one per point, of
# K / 4 (rounded up) taps, each a sum of four consecutive taps with these factors (TF_TOOM_IN has the rest).
_TOOM_TAPS = np.array(
    [
        [5, 0, 0, 0],
        [3 / 2, 3 / 2, 3 / 2, 3 / 2],
        [2 / 3, -2 / 3, 2 / 3, -2 / 3],
        [32 / 9, 16 / 9, 8 / 9, 4 / 9],
        [8 / 3, -4 / 3, 2 / 3, -1 / 3],
        [1 / 18, 1 / 9, 2 / 9, 4 / 9],
        [0, 0, 0, 5 / 2],
    ]
)


def _toom_streams(w: np.ndarray) -> np.ndarray:
    outputs, inputs, taps = w.shape
    w = np.pad(w, ((0, 0), (0, 0), (0, -taps % 4))).reshape(outputs, inputs, -1, 4)
    points = (w @ _TOOM_TAPS.T).astype(np.float32)
    return np.stack([stream(points[..., i]) for i in range(7)])


def conv_stream(w: np.ndarray) -> np.ndarray:
    """W[C_out, C_in, K] for tfmetal::ResidualConv, which takes tf_toom_conv_f32 from 7 taps on."""
    return _toom_streams(w) if w.shape[2] >= 7 else stream(w)
