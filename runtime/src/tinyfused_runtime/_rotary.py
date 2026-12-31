# SPDX-License-Identifier: MIT
"""Read the rotary position settings that a checkpoint was saved with."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def unscaled_theta(config: Mapping[str, Any]) -> float:
    """Return the base of the rotary positions of a text model without scaling.

    Transformers 4 saves ``rope_theta`` beside ``rope_scaling``. Transformers 5 saves
    both inside ``rope_parameters``, also when it saves a model that came from 4.
    Neither key present means 10000, the default of Transformers itself.
    """
    rope = config.get("rope_parameters") or {}
    kinds = {
        part.get("rope_type", part.get("type", "default"))
        for part in (rope, config.get("rope_scaling") or {})
    }
    if kinds != {"default"}:
        raise ValueError(
            f"Only unscaled RoPE is supported, not {sorted(map(str, kinds))}"
        )
    return _base(rope.get("rope_theta", config.get("rope_theta", 10000.0)))


def stated_theta(config: Mapping[str, Any]) -> float:
    """Return the base like `unscaled_theta`, but refuse a file that does not name it.

    For a packer that only gets a folder: no loaded model shows that a default is wrong.
    """
    rope = config.get("rope_parameters") or {}
    if "rope_theta" not in rope and "rope_theta" not in config:
        raise ValueError("config.json has no rope_theta")
    return unscaled_theta(config)


def _base(value: Any) -> float:
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if not number or not 0 < value < float("inf"):
        raise ValueError(f"rope_theta must be a positive number, not {value!r}")
    return float(value)


def check_theta(live: Any, theta: float) -> None:
    """Refuse a pack whose base differs from that of the loaded model.

    Transformers 4 does not read ``rope_parameters``. It takes 10000 for a model that
    Transformers 5 saved, whatever the file says, and so answers with other positions.
    ``live`` holds the ``inv_freq`` of the model in ascending order of the channels.
    """
    channels = len(live)
    packed = theta ** -(np.arange(channels, dtype=np.float64) / channels)
    if not np.allclose(np.asarray(live, np.float64), packed, rtol=1e-4, atol=0):
        raise ValueError(f"the loaded model does not use the rope_theta {theta:g}")
