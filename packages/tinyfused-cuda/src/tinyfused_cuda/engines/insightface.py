# SPDX-License-Identifier: MIT
"""Native SCRFD and ArcFace inference."""

from tinyfused_runtime._insightface import RecognitionHook
from tinyfused_runtime.engines.insightface import InsightFaceMixin, decode_scrfd

from .. import _dropin
from ._arcface import PROVIDER, BuffaloL, refusal
from .turn_detect import Operation as _Operation, TurnDetector

_hook = RecognitionHook(
    _dropin, BuffaloL, PROVIDER, refusal, "onnxruntime-gpu", "1.23.2"
)
install = _hook.install
uninstall = _hook.uninstall


class Operation(_Operation):
    engine = "insightface"


class InsightFace(InsightFaceMixin, TurnDetector):
    engine = "insightface"


__all__ = ["InsightFace", "Operation", "decode_scrfd", "install", "uninstall"]
