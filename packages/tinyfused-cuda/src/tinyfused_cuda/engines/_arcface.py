# SPDX-License-Identifier: MIT
"""Run the raw Buffalo L projection through the CUDA plan engine."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from ..packers.insightface import pack_buffalo_raw
from .turn_detect import TurnDetector


# The native plan allocates its own workspace and uses a private stream.
# ORT 1.23.2 reports default options as strings, including SIZE_MAX.
_DEFAULT_RESOURCES = {
    "has_user_compute_stream": "0",
    "user_compute_stream": "0",
    "enable_cuda_graph": "0",
    "gpu_mem_limit": str(2**64 - 1),
    "gpu_external_alloc": "0",
    "gpu_external_free": "0",
    "gpu_external_empty_cache": "0",
}


PROVIDER = "CUDAExecutionProvider"


def refusal(session: Any) -> str | None:
    """Say why the engine cannot stand in for this session's CUDA provider.

    ``use_tf32`` is no reason. ONNX Runtime turns it on by default and the engine
    computes in FP32, so the vector of such a session gets more exact.
    """
    if "run" in vars(session):
        return "session.run was replaced"
    if session.get_providers() != [PROVIDER, "CPUExecutionProvider"]:
        return "the providers are not CUDA and then CPU"
    options = session.get_provider_options().get(PROVIDER, {})
    if options.get("device_id") != "0":
        return "the session is not on device 0"
    for key, default in _DEFAULT_RESOURCES.items():
        if options.get(key, default) != default:
            return f"the CUDA provider option {key} is set"
    return None


class RawPlan(TurnDetector):
    engine = "insightface"


class BuffaloL:
    """Own the GPU weights after discarding the temporary pack."""

    def __init__(self, read_checkpoint: Callable[[], bytes]) -> None:
        with TemporaryDirectory(prefix="tf-arcface-") as work:
            path = Path(work) / "raw.tfw"
            pack_buffalo_raw(read_checkpoint(), path)
            self.plan = RawPlan(path, precision="f32", device=0)

    def run(self, blob: np.ndarray) -> list[np.ndarray]:
        image = np.ascontiguousarray(blob[0].transpose(1, 2, 0))
        return [self.plan.forward(image).reshape(1, 512)]
