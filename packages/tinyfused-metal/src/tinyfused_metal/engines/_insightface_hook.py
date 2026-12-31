# SPDX-License-Identifier: MIT
"""Qualify Core ML session settings for ArcFace on Metal."""

from typing import Any

from tinyfused_runtime._insightface import RecognitionHook
from .. import _dropin
from ._arcface import BuffaloL


PROVIDER = "CoreMLExecutionProvider"
_OPTIONS = {
    "ModelFormat": "MLProgram",
    "MLComputeUnits": "CPUAndGPU",
    "AllowLowPrecisionAccumulationOnGPU": "0",
}


def _refusal(session: Any) -> str | None:
    """Say why the engine cannot stand in for this session's Core ML provider."""
    if "run" in vars(session):
        return "session.run was replaced"
    if session.get_providers() != [PROVIDER, "CPUExecutionProvider"]:
        return "the providers are not Core ML and then CPU"
    options: dict[str, str] = session.get_provider_options().get(PROVIDER, {})
    for key, value in _OPTIONS.items():
        if options.get(key) != value:
            return f"the engine needs the Core ML provider option {key}={value}"
    return None


hook = RecognitionHook(_dropin, BuffaloL, PROVIDER, _refusal, "onnxruntime", "1.32.0")
install = hook.install
uninstall = hook.uninstall
