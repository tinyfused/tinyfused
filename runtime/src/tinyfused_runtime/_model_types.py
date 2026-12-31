# SPDX-License-Identifier: MIT
"""One rule for models that the user loads in FP32, FP16 or BF16.

* An engine packs the checkpoint file, never the live model. The user's model is
  not converted. It is only compared with its state after loading.
* So the answer does not depend on the type of the model. It is the answer of the
  checkpoint in the precision of the engine, and the status names both types.
* The comparison of a family uses the original in FP32 as its reference, and also
  runs the original in the user's type. An engine in FP16 cannot repeat the
  rounding of BF16, so its text can differ from that of a BF16 original.
"""

from __future__ import annotations

from typing import Any

_NAMES = {"float32": "fp32", "float16": "fp16", "bfloat16": "bf16"}


def type_name(torch: Any, dtype: Any) -> str | None:
    """Return the short name of a type that a hook can accept, or None."""
    for name, short in _NAMES.items():
        if hasattr(torch, name) and dtype == getattr(torch, name):
            return short
    return None
