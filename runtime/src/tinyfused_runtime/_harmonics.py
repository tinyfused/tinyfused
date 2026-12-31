# SPDX-License-Identifier: MIT
"""Harmonic features of the StyleTTS2 generators in KittenML and Kokoro."""

from __future__ import annotations

from typing import Any


def harmonics(torch: Any, generator: Any, pitch: Any) -> Any:
    """Compute the first part of the original's ``Generator.forward``, one row per step.

    The network reads the angles of the transform. They jump by a full turn where a value
    crosses the negative real axis, and PyTorch's versions differ in the sign of a zero and
    in the rounding of the running phase. So the PyTorch in use computes both here, and it
    draws the noise in the original's order.
    """
    with torch.no_grad():
        steps = generator.f0_upsamp(pitch[:, None]).transpose(1, 2)
        source = generator.m_source(steps)[0].transpose(1, 2).squeeze(1)
        return torch.cat(generator.stft.transform(source), dim=1).transpose(1, 2)
