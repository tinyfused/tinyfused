# SPDX-License-Identifier: MIT
"""Native SCRFD and ArcFace inference."""

from tinyfused_runtime.engines.insightface import InsightFaceMixin, decode_scrfd

from ._insightface_hook import install as install, uninstall as uninstall
from .turn_detect import Operation as _Operation, TurnDetector


class Operation(_Operation):
    engine = "insightface"


class InsightFace(InsightFaceMixin, TurnDetector):
    engine = "insightface"


__all__ = ["InsightFace", "Operation", "decode_scrfd", "install", "uninstall"]
