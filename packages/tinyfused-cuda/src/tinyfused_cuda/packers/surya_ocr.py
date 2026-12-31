# SPDX-License-Identifier: MIT
"""Load the canonical Surya source in a checkout. Builds stage a standalone copy."""

import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path

_source = (
    Path(__file__).resolve().parents[4]
    / "tinyfused-metal"
    / "src"
    / "tinyfused_metal"
    / Path(__file__).parent.name
    / "surya_ocr.py"
)
SourceFileLoader(__name__, str(_source)).exec_module(sys.modules[__name__])
