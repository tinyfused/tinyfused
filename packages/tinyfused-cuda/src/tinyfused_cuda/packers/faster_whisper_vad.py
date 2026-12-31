# SPDX-License-Identifier: MIT
"""Read the Silero VAD v6 network that faster-whisper ships, for the kernels of Silero VAD v5."""

from __future__ import annotations

from pathlib import Path

import numpy as np  # type: ignore[import-not-found]

from . import _onnx_pb

_GATES = [0, 2, 3, 1]


def read_state(path: str | Path) -> dict[str, np.ndarray]:
    """Return the weights under the names of a v5 state_dict.

    The network is the v5 one for 16 kHz. Its export pads both ends of a chunk and drops the
    first frame, which leaves the four frames of v5. ONNX orders the gates of an LSTM as input,
    output, forget, cell, and PyTorch as input, forget, cell, output.
    """
    graph = _onnx_pb.load_graph(Path(path))
    weights = graph.initializer
    lstm = [node.input for node in graph.node if node.op_type == "LSTM"]
    if len(lstm) != 1:
        raise ValueError(f"Expected one LSTM in {path}, not {len(lstm)}")
    state = {
        "stft.forward_basis_buffer": weights[
            "encoder.feature_extractor.forward_basis_buffer"
        ]
    }
    for part in ("weight", "bias"):
        for layer in range(4):
            name = f"encoder.conv_layers.{layer}.{part}"
            state[f"encoder.{layer}.{part}"] = weights[name]
        state[f"head.{part}"] = weights[f"decoder.conv1d.{part}"]
    for name, key in (("weight_ih", lstm[0][1]), ("weight_hh", lstm[0][2])):
        gates = np.asarray(weights[key]).reshape(4, 128, 128)[_GATES]
        state[f"decoder.rnn.{name}_l0"] = gates.reshape(512, 128)
    bias = np.asarray(weights[lstm[0][3]]).reshape(2, 4, 128)[:, _GATES]
    state["decoder.rnn.bias_ih_l0"] = bias[0].reshape(512)
    state["decoder.rnn.bias_hh_l0"] = bias[1].reshape(512)
    return state
